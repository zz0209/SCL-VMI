import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from . import flexict_text as base
from .context import ROOT, context, read_json, sha256, timestamp, write_json


CONFIG = ROOT / "configs/flexict_sentence_naming.json"
SMOKE = {"luna25": {"train": 16, "development": 16}, "lidc": {"discovery": 8, "confirmation": 8}}
ACQUISITION = ["noise_hu", "slice_spacing_mm", "pixel_spacing_mm"]
STORAGE_TOKENS = 4


def configuration():
    return read_json(CONFIG)


def run_root(smoke=False):
    root = Path(context()[0]["runs"]) / configuration()["run_id"]
    return root / "smoke" if smoke else root


def campaign_root():
    return Path(context()[0]["runs"]) / base.configuration()["sae_campaign"]


def identity():
    return {"config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False}


def deterministic():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# Sentence units: every (sentence, form) pair of the vocabulary, controls rendered once per form and findings header.

def render(form, sentence, header):
    if form == "caption":
        return sentence, "No " + sentence[0].lower() + sentence[1:]
    return f"{header}: {sentence.lower()}", f"{header}: no {sentence.lower()}"


def sentence_units():
    spec = configuration()["vocabulary"]
    rows = []
    headers = [key for key in spec if key not in ("control", "control_rule", "fissural_note")]
    for header in headers:
        for concept, sentences in spec[header].items():
            for number, sentence in enumerate(sentences):
                for form in ["caption", "findings"]:
                    present, absent = render(form, sentence, header)
                    rows.append({"unit": f"{concept}:{number}:{form}", "concept": concept, "group": header, "header": header, "form": form, "sentence": sentence,
                                 "present": present, "absent": absent, "bar_key": "caption" if form == "caption" else f"findings|{header}"})
    for number, sentence in enumerate(spec["control"]):
        present, absent = render("caption", sentence, "")
        rows.append({"unit": f"control_{number}:0:caption", "concept": f"control_{number}", "group": "control", "header": "", "form": "caption", "sentence": sentence,
                     "present": present, "absent": absent, "bar_key": "caption"})
        for header in headers:
            present, absent = render("findings", sentence, header)
            rows.append({"unit": f"control_{number}:0:findings|{header}", "concept": f"control_{number}", "group": "control", "header": header, "form": "findings", "sentence": sentence,
                         "present": present, "absent": absent, "bar_key": f"findings|{header}"})
    table = pd.DataFrame(rows)
    assert table.unit.is_unique and table.present.is_unique and table.absent.is_unique
    return table


def load_vocabulary(smoke=False):
    root = run_root(smoke)
    with np.load(root / "vocabulary.npz") as saved:
        words = {key: saved[key] for key in saved.files}
    table = pd.read_csv(root / "units.csv")
    assert (table.unit.to_numpy(dtype=str) == words["units"]).all()
    return table, words


@torch.inference_mode()
def vocabulary(smoke):
    from .vlm_text_check import load_model

    deterministic()
    output = run_root(smoke)
    output.mkdir(parents=True, exist_ok=True)
    table = sentence_units()
    model, ident = load_model()
    tower, tokenizer = model.model.text_model, model.tokenizer
    texts = table.present.tolist() + table.absent.tolist()
    eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    dynamic = tower.tokenize(texts)
    released = tokenizer(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=768)
    same = [dynamic["input_ids"][row][dynamic["attention_mask"][row].bool()].tolist() == released["input_ids"][row][released["attention_mask"][row].bool()].tolist() for row in range(len(texts))]
    assert all(same) and bool((dynamic["input_ids"][:, -1] == eos).all()), "prompt tokenisation differs from the released evaluation call"
    vectors = torch.cat([model.encode_text(texts[start:start + 16]).float() for start in range(0, len(texts), 16)]).cpu().numpy()
    released_vectors = []
    for start in range(0, 32, 8):
        batch = {key: value[start:start + 8].cuda() for key, value in released.items()}
        released_vectors.append(F.normalize(tower(**batch).float(), dim=-1).cpu().numpy())
    difference = float(np.abs(np.concatenate(released_vectors) - vectors[:32]).max())
    assert difference < 1e-4, difference
    present, absent = vectors[:len(table)], vectors[len(table):]
    direction = (present - absent).astype(np.float32)
    np.savez(output / "vocabulary.npz", units=table.unit.to_numpy(dtype=str), present=present, absent=absent, direction=direction)
    table.to_csv(output / "units.csv", index=False)
    cosine = (present * absent).sum(1)
    write_json(output / "vocabulary.json", {**ident, "units": len(table), "tested_units": int((table.group != "control").sum()), "control_units": int((table.group == "control").sum()),
                                           "concepts": int(table[table.group != "control"].concept.nunique()), "same_token_ids_as_released_call": True, "last_token_is_eos": True,
                                           "released_call_max_abs_difference_first_32": difference, "present_absent_cosine": {"min": float(cosine.min()), "median": float(np.median(cosine)), "max": float(cosine.max())},
                                           "example": table.iloc[[0, 1]][["present", "absent"]].to_dict("records"), "sha256": sha256(output / "vocabulary.npz"), **identity()})
    print(f"vocabulary: {len(table)} sentence units, present/absent cosine median {np.median(cosine):.3f}, released-call difference {difference:.1e}", flush=True)


# Patients: the members of run 20261023 with acquisition covariates and nodule location.

def smoke_members(patients):
    keep = []
    for dataset, splits in SMOKE.items():
        for split, count in splits.items():
            keep += patients[(patients.dataset == dataset) & (patients.split == split)].sort_values("identifier").index[:count].tolist()
    return patients.loc[sorted(keep)].reset_index(drop=True)


def location(tokens):
    centre = int(tokens["centre_token"])
    lung = tokens["lung_fraction"] >= 0.5
    if centre < 0 or not lung.any():
        return np.nan, np.nan, np.nan
    x = tokens["centres"][:, 0]
    middle = (x[lung].min() + x[lung].max()) / 2
    right_tokens = int((lung & (x > middle)).sum())
    return float(x[centre] > middle), float(tokens["height"][centre]), right_tokens / max(int(lung.sum()), 1)


def patients_stage(smoke):
    output = run_root(smoke)
    output.mkdir(parents=True, exist_ok=True)
    patients = pd.read_csv(base.run_root() / "calibration" / "patients.csv", dtype={"PatientID": str})
    if smoke:
        patients = smoke_members(patients)
    cases = base.luna_cases().set_index("identifier")
    lidc_members, lidc_nodules = base.lidc_tables()
    lidc_members = lidc_members.set_index("identifier")
    per_scan = lidc_nodules.groupby("scan_id").size()
    rows = []
    lookups = {dataset: base.window_lookup(dataset) for dataset in ["luna25", "lidc"]}
    for row in patients.itertuples():
        name, index = lookups[row.dataset][row.scan]
        with h5py.File(base.output_directory(row.dataset, "geometry", False) / name, "r") as handle:
            tokens = {key: handle[f"tokens/{key}"][index] for key in ["centre_token", "lung_fraction", "centres", "height"]}
        right, height, right_share = location(tokens)
        if row.dataset == "luna25":
            reader = sitk.ImageFileReader()
            reader.SetFileName(cases.loc[row.identifier, "scan"])
            reader.ReadImageInformation()
            spacing = reader.GetSpacing()
            values = {"slice_spacing_mm": float(spacing[2]), "pixel_spacing_mm": float(spacing[0]), "single_nodule": bool(row.nodule_count == 1)}
        else:
            member = lidc_members.loc[row.identifier]
            values = {"slice_spacing_mm": float(member.slice_spacing_mm), "pixel_spacing_mm": float(member.pixel_spacing_mm), "single_nodule": bool(per_scan[member.scan_id] == 1)}
        rows.append({**values, "noise_hu": row.noise, "nodule_right": right, "nodule_height": height, "right_lung_token_share": right_share, "window_batch": name, "window_index": int(index)})
    patients = pd.concat([patients, pd.DataFrame(rows)], axis=1)
    patients.loc[~patients.single_nodule, ["nodule_right", "nodule_height"]] = np.nan
    patients.to_csv(output / "patients.csv", index=False)
    check = {dataset: float(patients.loc[patients.dataset == dataset, "right_lung_token_share"].mean()) for dataset in ["luna25", "lidc"]}
    assert all(value > 0.5 for value in check.values()), ("the right side should hold more lung tokens", check)
    summary = {"patients": patients.groupby(["dataset", "split"]).size().to_dict(), "single_nodule": patients.groupby("dataset").single_nodule.sum().to_dict(),
               "right_lung_token_share_mean": check, "nodule_right_mean": patients.groupby("dataset").nodule_right.mean().to_dict(),
               "acquisition": {dataset: patients.loc[patients.dataset == dataset, ACQUISITION].describe().loc[["mean", "min", "max"]].to_dict() for dataset in ["luna25", "lidc"]}}
    write_json(output / "patients.json", {**{key: {str(k): v for k, v in value.items()} if isinstance(value, dict) else value for key, value in summary.items()}, **identity()})
    print("patients:", len(patients), "right-side lung share", check, flush=True)


def load_patients(smoke):
    return pd.read_csv(run_root(smoke) / "patients.csv", dtype={"PatientID": str})


def scan_embeddings(patients):
    # stored official image embeddings of run 20261023 (normalise(W [CLS, mean patch])), with CLS and mean patch for exact ablation
    values = {key: np.zeros((len(patients), size), dtype=np.float32) for key, size in [("embedding", 1024), ("cls", 864), ("mean", 864)]}
    for (dataset, name), rows in patients.groupby(["dataset", "window_batch"]):
        with h5py.File(base.output_directory(dataset, "encoded", False) / name, "r") as handle:
            for key in values:
                stored = handle[key]
                for row, index in zip(rows.index, rows.window_index):
                    values[key][row] = stored[index]
    return values


# Statistics: partial Spearman with acquisition covariates, ranks recomputed inside every bootstrap draw.

def tie_ranks(values):
    order = values.argsort(-1)
    ordered = values.gather(-1, order)
    count = values.shape[-1]
    start = torch.ones_like(ordered, dtype=torch.bool)
    start[..., 1:] = ordered[..., 1:] != ordered[..., :-1]
    group = start.long().cumsum(-1) - 1
    position = torch.arange(1, count + 1, dtype=values.dtype, device=values.device).expand_as(values).contiguous()
    sums = torch.zeros_like(values).scatter_add_(-1, group, position)
    counts = torch.zeros_like(values).scatter_add_(-1, group, torch.ones_like(values))
    return torch.empty_like(values).scatter_(-1, order, (sums / counts.clamp_min(1)).gather(-1, group))


def residual_ranks(values, covariates):
    # values (..., n, k) and covariates (..., n, c); ranks along n, least-squares residuals on [1, covariate ranks], unit-norm columns
    ranks = tie_ranks(values.transpose(-1, -2)).transpose(-1, -2)
    design = torch.cat([torch.ones_like(ranks[..., :1]), tie_ranks(covariates.transpose(-1, -2)).transpose(-1, -2)], -1)
    beta = torch.linalg.pinv(design.transpose(-1, -2) @ design) @ (design.transpose(-1, -2) @ ranks)
    residual = ranks - design @ beta
    return residual / residual.norm(dim=-2, keepdim=True).clamp_min(1e-12)


def partial_spearman(scores, proxy, covariates):
    # scores (n, k), proxy (n,), covariates (n, c) -> (k,)
    return (residual_ranks(scores, covariates) * residual_ranks(proxy[:, None], covariates)).sum(-2)


def bootstrap(scores, proxy, covariates, draws, chunk=100):
    # draws (B, n) patient indices -> (B, k)
    values = []
    for start in range(0, len(draws), chunk):
        index = draws[start:start + chunk]
        values.append((residual_ranks(scores[index], covariates[index]) * residual_ranks(proxy[index][..., None], covariates[index])).sum(-2))
    return torch.cat(values)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tensor(values):
    return torch.as_tensor(np.asarray(values, dtype=np.float64), device=device())


def covariate_matrix(patients, adjust):
    columns = ([adjust] if adjust else []) + ACQUISITION
    return patients[columns].to_numpy(dtype=float)


def selected_patients(patients, entry, dataset, split):
    chosen = (patients.dataset == dataset) & (patients.split == split) & np.isfinite(patients[entry["proxy"]].astype(float))
    chosen &= np.isfinite(covariate_matrix(patients, entry.get("adjust"))).all(1)
    if entry.get("members") == "single_nodule":
        chosen &= patients.single_nodule.astype(bool)
    return np.flatnonzero(chosen.to_numpy())


def tests_of(level):
    spec = configuration()["tests"]
    return spec["scan"] if level == "scan" else spec["field"]["entries"]


def calibrate(level, smoke):
    spec = configuration()
    output = run_root(smoke) / f"calibration_{level}"
    output.mkdir(parents=True, exist_ok=True)
    table, words = load_vocabulary(smoke)
    patients = load_patients(smoke)
    if level == "scan":
        embeddings = scan_embeddings(patients)["embedding"]
    else:
        with np.load(run_root(smoke) / "field" / "fields.npz") as saved:
            assert (saved["identifier"] == patients.identifier.to_numpy(dtype=str)).all()
            embeddings = saved["embedding"]
    scores = embeddings.astype(np.float64) @ words["direction"].astype(np.float64).T
    np.save(output / "scores.npy", scores.astype(np.float32))
    minimum = 8 if smoke else spec["calibration"]["minimum_patients"]
    generator = np.random.default_rng(spec["seed"])
    keys = table.bar_key.to_numpy()
    controls = {key: np.flatnonzero((table.group == "control").to_numpy() & (keys == key)) for key in np.unique(keys)}
    rows = []
    for number, entry in enumerate(tests_of(level)):
        for dataset in entry["datasets"]:
            for split in spec["calibration"]["splits"][dataset]:
                selected = selected_patients(patients, entry, dataset, split)
                units = np.flatnonzero(table.concept.isin(entry["concepts"]).to_numpy())
                base_row = {"level": level, "test": f"{level}_{number:02d}", "dataset": dataset, "split": split, "proxy": entry["proxy"], "adjust": entry.get("adjust"), "sign": entry["sign"], "patients": len(selected)}
                if len(selected) < minimum:
                    rows += [{**base_row, "unit": table.unit[unit], "concept": table.concept[unit], "passes": False, "note": "fewer than the minimum patients"} for unit in units]
                    continue
                columns = np.r_[units, np.concatenate(list(controls.values()))]
                score = tensor(scores[selected][:, columns])
                proxy = tensor(patients[entry["proxy"]].to_numpy(dtype=float)[selected])
                covariates = tensor(covariate_matrix(patients, entry.get("adjust"))[selected])
                statistic = partial_spearman(score, proxy, covariates).cpu().numpy()
                draws = torch.as_tensor(generator.integers(0, len(selected), (spec["calibration"]["bootstrap"], len(selected))), device=device())
                boot = bootstrap(score[:, :len(units)], proxy, covariates, draws).cpu().numpy()
                low, high = np.quantile(boot, [0.025, 0.975], axis=0)
                values = dict(zip(columns, statistic))
                for position, unit in enumerate(units):
                    bar = float(np.max(np.abs([values[index] for index in controls[keys[unit]]])))
                    value = float(statistic[position])
                    excludes = low[position] > 0 if entry["sign"] > 0 else high[position] < 0
                    rows.append({**base_row, "unit": table.unit[unit], "concept": table.concept[unit], "form": table.form[unit], "statistic": value, "ci_low": float(low[position]),
                                 "ci_high": float(high[position]), "aligned": entry["sign"] * value, "control_bar": bar, "margin": entry["sign"] * value - bar,
                                 "passes": bool(entry["sign"] * value > 0 and excludes and abs(value) > bar), "note": ""})
                passed = sum(row["passes"] for row in rows[-len(units):])
                print(f"{level} {base_row['test']} {entry['proxy']:22s} {dataset:6s} {split:12s} n {len(selected):4d}: {passed}/{len(units)} sentence units pass", flush=True)
    tests = pd.DataFrame(rows)
    tests.to_csv(output / "tests.csv", index=False)
    verdicts = tests.groupby(["test", "dataset", "unit"], sort=False).passes.all().reset_index()
    status = verdicts.groupby("unit").passes.agg(["all", "sum", "size"]).rename(columns={"all": "calibrated", "sum": "tests_passed", "size": "tests"})
    units = table[table.group != "control"][["unit", "concept", "form", "header", "present", "absent"]].set_index("unit").join(status)
    units["calibrated"] = units.calibrated.fillna(False).astype(bool)
    units["tests"] = units.tests.fillna(0).astype(int)
    units.to_csv(output / "units.csv")
    concepts = units.groupby("concept").agg(sentence_units=("calibrated", "size"), calibrated=("calibrated", "sum"), tested=("tests", lambda value: bool((value > 0).any())))
    concepts.to_csv(output / "concepts.csv")
    write_json(output / "summary.json", {"level": level, "calibrated_units": int(units.calibrated.sum()), "tested_units": int((units.tests > 0).sum()),
                                         "calibrated_concepts": concepts[concepts.calibrated > 0].calibrated.to_dict(), "pass_rule": spec["calibration"]["pass_rule"], **identity()})
    print(concepts.to_string(), flush=True)


# GPU: forward passes of the FlexiCT-3D-VLM image encoder with access to block 8.

def vlm_backbone():
    from .models import load_flexict

    model, _ = load_flexict("ct_3d_vlm.pth")
    return model.cuda()


def projection_matrix():
    from .models import published

    return torch.load(Path(published("flexict")["directory"]) / "ct_3d_vlm.pth", map_location="cpu", weights_only=True)["model"]["vlm_vision_projection.weight"].float()


def prepare(model, x):
    tokens, (depth, height, width) = model.prepare_tokens_with_masks(x)
    return tokens, model.rope_embed_3D(D=depth, H=height, W=width)


def run_blocks(model, tokens, rope, start, stop):
    for block in model.blocks[start:stop]:
        tokens = block(tokens, rope)
    return tokens


def embed_output(model, tokens, projection):
    normed = model.norm(tokens)
    joint = torch.cat([normed[:, 0], normed[:, STORAGE_TOKENS + 1:].mean(1)], -1) @ projection.T
    return F.normalize(joint, dim=-1), normed


def lidc_crop_paths():
    source = Path(context()[0]["preprocessed"]) / "lidc" / base.configuration()["lidc_run"]
    members = pd.read_csv(source / "members.csv", dtype={"PatientID": str})
    return {identifier: source / Path(path.replace("\\", "/")) for identifier, path in zip(members.identifier, members.image)}


def lidc_field(path):
    # the LUNA25 field rule of flexict_luna25.prepare_scan: 48^3 voxels at 40/48 mm around the crop centre, LPS axes, linear interpolation, -1024 outside
    from .frozen_features import physical_crop

    field = physical_crop(path, (48, 48, 48), [40 / 48] * 3, "LPS")[0].permute(2, 1, 0).numpy()
    rounded = field.astype(np.int16)
    assert np.array_equal(rounded, field), path
    return rounded


def dictionaries(group, seeds=None, device_name="cuda"):
    from .sae import SpatialDictionary

    root = campaign_root()
    if group.startswith("trained"):
        site = {"trained_flexict_vlm_w20_b16_e4_k64": "flexict_vlm:w20_b16", "trained_flexict_vlm_f40_b08_e4_k64_ft_w1_uniform_192k": "flexict_vlm:f40_b08"}[group]
        entries = sorted(read_json(root / "report" / "production.json")["sites"][site]["dictionaries"], key=lambda entry: entry["seed"])
        for entry in entries:
            assert sha256(root / entry["path"]) == entry["sha256"], entry["run_id"]
        paths = [root / entry["path"] for entry in entries]
    else:
        stem, suffix = {"random_flexict_vlm_w20_b16_e4_k64": ("random_flexict_vlm_w20_b16_e4_k64", ""), "random_flexict_vlm_f40_b08_e4_k64_uniform_192k": ("random_flexict_vlm_f40_b08_e4_k64", "_uniform_192k")}[group]
        paths = [root / "runs" / f"20261021_flexict_sae_{stem}_s{seed}{suffix}" / "dictionary.pt" for seed in range(2025, 2033)]
    chosen = range(len(paths)) if seeds is None else seeds
    return [SpatialDictionary(paths[index], device=device_name) for index in chosen]


def random_reference_check(random_model):
    from .flexict_luna25 import encode as forward, field_input, window_input

    reference = np.load(run_root() / "campaign_random_reference.npz")
    path = base.input_batches("luna25", False)[0]
    result = {}
    with h5py.File(path, "r") as handle:
        assert sha256(path) == str(reference["source"])
        group, scans = handle["w20"], handle["w20/scan"][:].astype(str)
        for number, scan in enumerate(reference["scan"].astype(str)):
            window = int(np.flatnonzero((scans == scan) & group["official"][:])[0])
            (patch, _), = forward(random_model, window_input(group["windows"][window], float(group["mean"][window]), float(group["std"][window])), [16])
            result[f"w20_{number}"] = float((patch.float().cpu().numpy()[reference["uniform_index"][number]] - reference["random_uniform"][number]).__abs__().max())
        identifiers = handle["identifier"][:].astype(str)
        for number, identifier in enumerate(reference["identifier"].astype(str)):
            (patch, _), = forward(random_model, field_input(handle["f40"][int(np.flatnonzero(identifiers == identifier)[0])]), [8])
            result[f"f40_{number}"] = float(np.abs(patch.float().cpu().numpy() - reference["random_f40"][number]).max())
    return result


@torch.inference_mode()
def random_w20(smoke):
    from .flexict_luna25 import encode as forward, window_input
    from .flexict_sae import random_backbone

    deterministic()
    output = run_root(smoke) / "random_w20"
    output.mkdir(parents=True, exist_ok=True)
    patients = load_patients(smoke)
    model = random_backbone().cuda()
    check = random_reference_check(model)
    print("random reference check", check, flush=True)
    assert max(check.values()) < 1e-4, check
    group = "random_flexict_vlm_w20_b16_e4_k64"
    coders = dictionaries(group)
    sums = np.zeros((len(patients), len(coders), 3456), dtype=np.float32)
    done_path = output / "partial.npz"
    done = np.zeros(len(patients), dtype=bool)
    if done_path.exists():
        with np.load(done_path) as saved:
            sums, done = saved["sums"], saved["done"]
    started, count = time.monotonic(), 0
    for (dataset, name), rows in patients.groupby(["dataset", "window_batch"]):
        rows = rows[~done[rows.index]]
        if not len(rows):
            continue
        source = (base.input_directory(dataset) if dataset == "luna25" else base.input_directory("lidc")) / name
        with h5py.File(source, "r") as handle:
            windows = handle["w20"]
            for row, index in zip(rows.index, rows.window_index):
                (patch, _), = forward(model, window_input(windows["windows"][index], float(windows["mean"][index]), float(windows["std"][index])), [16])
                patch = patch.float()
                sums[row] = torch.stack([coder.encode(patch).sum(0) for coder in coders]).cpu().numpy()
                done[row] = True
                count += 1
                if count % 50 == 0:
                    elapsed = time.monotonic() - started
                    print(f"random w20: {int(done.sum())}/{len(patients)} windows, {elapsed / count:.2f} s/window, eta {elapsed / count * (len(patients) - done.sum()) / 60:.1f} min", flush=True)
                    np.savez(done_path, sums=sums, done=done)
    assert done.all()
    np.savez(output / "window_sums.npz", sums=sums, identifier=patients.identifier.to_numpy(dtype=str))
    write_json(output / "summary.json", {"group": group, "windows": len(patients), "reference_check_max_abs_difference": check, **identity()})
    done_path.unlink(missing_ok=True)


@torch.inference_mode()
def field_stage(smoke):
    from .flexict_luna25 import encode as forward, field_input
    from .flexict_sae import random_backbone
    from .vlm_text_check import load_model

    deterministic()
    output = run_root(smoke) / "field"
    output.mkdir(parents=True, exist_ok=True)
    patients = load_patients(smoke)
    model, projection = vlm_backbone(), projection_matrix().cuda()
    random_model = random_backbone().cuda()
    trained = dictionaries("trained_flexict_vlm_f40_b08_e4_k64_ft_w1_uniform_192k")
    random_coder = dictionaries("random_flexict_vlm_f40_b08_e4_k64_uniform_192k", [0])[0]
    count = len(patients)
    values = {"embedding": np.zeros((count, 1024), np.float32), "maximum": np.zeros((count, 8, 3456), np.float32), "random_maximum": np.zeros((count, 3456), np.float32)}
    stored = h5py.File(base.run_root() / "fields" / "f40_b08.h5", "r")
    stored_index = {name: index for index, name in enumerate(stored["identifier"][:].astype(str))}
    checks, vlm = {"block8_vs_run_20261023": [], "embedding_vs_encode_image": []}, None
    inputs = {name: h5py.File(base.input_directory("luna25") / name, "r") for name in sorted({path.name for path in base.input_batches("luna25", False)})}
    input_index = {}
    for name, handle in inputs.items():
        for index, identifier in enumerate(handle["identifier"][:].astype(str)):
            input_index[identifier] = (name, index)
    crops = lidc_crop_paths()
    started = time.monotonic()
    for row in patients.itertuples():
        if row.dataset == "luna25":
            name, index = input_index[row.identifier]
            array = inputs[name]["f40"][index]
        else:
            array = lidc_field(crops[row.identifier])
        x = field_input(array).cuda()
        tokens, rope = prepare(model, x)
        middle = run_blocks(model, tokens, rope, 0, 8)
        block8 = model.norm(middle)[0, STORAGE_TOKENS + 1:]
        embedding, _ = embed_output(model, run_blocks(model, middle, rope, 8, 16), projection)
        values["embedding"][row.Index] = embedding[0].cpu().numpy()
        values["maximum"][row.Index] = torch.stack([coder.encode(block8).amax(0) for coder in trained]).cpu().numpy()
        (random_patch, _), = forward(random_model, x, [8])
        values["random_maximum"][row.Index] = random_coder.encode(random_patch.float()).amax(0).cpu().numpy()
        if row.dataset == "luna25" and len(checks["block8_vs_run_20261023"]) < 3:
            checks["block8_vs_run_20261023"].append(float(np.abs(block8.cpu().numpy() - stored["tokens"][stored_index[row.identifier]]).max()))
            (patch, _), = forward(model, x, [8])
            checks.setdefault("block8_vs_get_intermediate_layers", []).append(float((patch.float() - block8).abs().max()))
        if len(checks["embedding_vs_encode_image"]) < 3:
            if vlm is None:
                vlm, _ = load_model()
            checks["embedding_vs_encode_image"].append(float((vlm.encode_image(x).float()[0] - embedding[0]).abs().max()))
            if len(checks["embedding_vs_encode_image"]) == 3:
                vlm = None
                torch.cuda.empty_cache()
        if (row.Index + 1) % 100 == 0:
            elapsed = time.monotonic() - started
            print(f"field: {row.Index + 1}/{count} records, {elapsed / (row.Index + 1):.2f} s/record, eta {elapsed / (row.Index + 1) * (count - row.Index - 1) / 60:.1f} min", flush=True)
    stored.close()
    for handle in inputs.values():
        handle.close()
    print("field checks", checks, flush=True)
    assert max(checks["embedding_vs_encode_image"]) < 1e-4 and max(checks["block8_vs_get_intermediate_layers"]) < 1e-5 and max(checks["block8_vs_run_20261023"]) < 1e-3, checks
    np.savez(output / "fields.npz", identifier=patients.identifier.to_numpy(dtype=str), **values)
    write_json(output / "summary.json", {"records": count, "checks": checks, **identity()})


# Units: stable features and cross-seed families.

W20_TRAINED, W20_RANDOM = "trained_flexict_vlm_w20_b16_e4_k64", "random_flexict_vlm_w20_b16_e4_k64"
F40_TRAINED, F40_RANDOM = "trained_flexict_vlm_f40_b08_e4_k64_ft_w1_uniform_192k", "random_flexict_vlm_f40_b08_e4_k64_uniform_192k"


def stability(group):
    with np.load(campaign_root() / "stability" / group / "features.npz") as saved:
        return {key: saved[key] for key in saved.files}


def stable_mask(arrays, seed=0):
    return arrays["development_live"][seed] & (arrays["reappearance"][seed] >= 6)


def families(arrays, candidates, cosine=0.5, correlation=0.5, minimum=6):
    # w20_naming.units.family: decoder best match in each other seed, and features whose own best match in seed 0 is the reference
    best, matched = arrays["best_cosine"], arrays["matched"]
    linked = np.nan_to_num(arrays["matched_correlation"], nan=-1.0)
    seeds = best.shape[0]
    reverse = {}
    for seed in range(1, seeds):
        for feature in np.flatnonzero((best[seed, 0] >= cosine) & (linked[seed, 0] >= correlation)):
            reverse.setdefault((seed, int(matched[seed, 0, feature])), set()).add(int(feature))
    result = {}
    for feature in candidates:
        members = {0: [int(feature)]}
        for seed in range(1, seeds):
            items = set(reverse.get((seed, int(feature)), set()))
            if best[0, seed, feature] >= cosine and linked[0, seed, feature] >= correlation:
                items.add(int(matched[0, seed, feature]))
            if items:
                members[seed] = sorted(items)
        if len(members) - 1 >= minimum:
            result[int(feature)] = members
    return result


def family_activation(values, members, train):
    # values (n, seeds, features); mean over the seeds with members of the summed member activation standardised on LUNA25 train members
    parts = []
    for seed, items in members.items():
        summed = values[:, seed, items].astype(np.float64).sum(1)
        deviation = summed[train].std()
        parts.append((summed - summed[train].mean()) / deviation if deviation > 0 else np.zeros_like(summed))
    return np.mean(parts, 0)


def trained_w20_sums(patients):
    sums = np.zeros((len(patients), 8, 3456), dtype=np.float32)
    for (dataset, name), rows in patients.groupby(["dataset", "window_batch"]):
        with h5py.File(base.output_directory(dataset, "encoded", False) / name, "r") as handle:
            stored = handle["seed_sum"]
            for row, index in zip(rows.index, rows.window_index):
                sums[row] = stored[index]
    return sums


def calibrated_units(level, smoke):
    units = pd.read_csv(run_root(smoke) / f"calibration_{level}" / "units.csv")
    if smoke:
        # smoke inputs are too few for any unit to pass; every tested unit exercises the naming code path
        return units[units.tests > 0].reset_index(drop=True)
    return units[units.calibrated.astype(bool)].reset_index(drop=True)


def naming_design(concept, level):
    return tuple(sorted({entry["adjust"] for entry in tests_of(level) if concept in entry["concepts"] and entry.get("adjust")}))


def design_covariates(patients, design):
    return patients[list(design) + ACQUISITION].to_numpy(dtype=float)


def plain_associations(activation, scores, covariates):
    # activation (n, U), scores (n, S) -> (U, S)
    return residual_ranks(activation, covariates).T @ residual_ranks(scores, covariates)


def shuffle_bar(activation_residuals, score_residuals, generator, permutations=1000, chunk=50, quantile=0.95):
    # largest absolute association across units under patient permutations of the residualised score ranks
    count = score_residuals.shape[0]
    activation_residuals, score_residuals = activation_residuals.float(), score_residuals.float()
    maxima = []
    for _ in range(0, permutations, chunk):
        order = torch.stack([torch.randperm(count, generator=generator) for _ in range(chunk)]).to(score_residuals.device)
        maxima.append(torch.einsum("nu,cns->cus", activation_residuals, score_residuals[order]).abs().amax(1))
    return torch.quantile(torch.cat(maxima), quantile, dim=0).double()


def ablated_residuals(amount, write, scale, joint, direction, covariates):
    # amount (n, b) window sums of the removed features, write (b, 1024): exact scan scores after removal (float32 products), residualised ranks (b, n, S) in float64
    changed = joint.float()[None] - (amount.float().T[:, :, None] * scale / base.TOKENS) * write.float()[:, None, :]
    scores = (F.normalize(changed, dim=-1) @ direction.float().T).double()
    return residual_ranks(scores, covariates.expand(len(write), *covariates.shape))


# Local GPU: w20_b16 names at the scan level for stable features and cross-seed families.

@torch.inference_mode()
def name_w20(smoke):
    deterministic()
    spec = configuration()
    output = run_root(smoke) / "w20_naming"
    output.mkdir(parents=True, exist_ok=True)
    table, words = load_vocabulary(smoke)
    calibrated = calibrated_units("scan", smoke)
    patients = load_patients(smoke)
    train = ((patients.dataset == "luna25") & (patients.split == "train")).to_numpy()
    sums = trained_w20_sums(patients)
    with np.load(run_root(smoke) / "random_w20" / "window_sums.npz") as saved:
        assert (saved["identifier"] == patients.identifier.to_numpy(dtype=str)).all()
        random_sums = saved["sums"]
    embeddings = scan_embeddings(patients)
    projection = projection_matrix().double().cuda()
    joint_all = torch.as_tensor(np.c_[embeddings["cls"], embeddings["mean"]], dtype=torch.float64, device="cuda") @ projection.T
    direction_all = tensor(words["direction"])
    check = float((F.normalize(joint_all, dim=-1) - tensor(embeddings["embedding"])).abs().max())
    assert check < 1e-5, check
    coders = dictionaries(W20_TRAINED)
    writes = [(coder.weights["W_dec"].double() @ projection[:, 864:].T, float(coder.scale)) for coder in coders]
    trained, randomised = stability(W20_TRAINED), stability(W20_RANDOM)
    stable = [stable_mask(trained, seed) for seed in range(8)]
    live_train = (sums[train, 0] > 0).any(0)
    trained_families = families(trained, np.flatnonzero(live_train))
    random_live = [randomised["development_live"][seed] & (random_sums[train, seed] > 0).any(0) for seed in range(8)]
    random_families = families(randomised, np.flatnonzero(random_live[0]))
    reference = np.flatnonzero(stable[0])
    needed = [np.union1d(reference, np.array(sorted(trained_families), dtype=int))]
    for seed in range(1, 8):
        matches = trained["matched"][0, seed, reference][trained["best_cosine"][0, seed, reference] >= 0.7]
        needed.append(np.union1d(np.flatnonzero(stable[seed]), matches))
    activations = {"family": np.stack([family_activation(sums, trained_families[f], train) for f in sorted(trained_families)], 1),
                   "random_family": np.stack([family_activation(random_sums, random_families[f], train) for f in sorted(random_families)], 1)}
    family_ids, random_family_ids = np.array(sorted(trained_families)), np.array(sorted(random_families))
    controls = np.flatnonzero((table.group == "control").to_numpy())
    keys = table.bar_key.to_numpy()
    unit_index = {unit: index for index, unit in enumerate(table.unit)}
    designs = {}
    for row in calibrated.itertuples():
        designs.setdefault(naming_design(row.concept, "scan"), []).append(unit_index[row.unit])
    generator = torch.Generator().manual_seed(spec["seed"])
    results = {}
    started = time.monotonic()
    for split in ["train", "development"]:
        rows = np.flatnonzero(((patients.dataset == "luna25") & (patients.split == split)).to_numpy())
        joint = joint_all[rows]
        for design, tested in designs.items():
            columns = np.r_[tested, controls]
            covariates = tensor(design_covariates(patients.iloc[rows], design))
            assert torch.isfinite(covariates).all()
            direction = direction_all[columns]
            unablated = residual_ranks(F.normalize(joint, dim=-1) @ direction.T, covariates)
            entry = {"columns": columns}
            for seed in range(8):
                units = needed[seed]
                amount = tensor(sums[rows, seed][:, units])
                write, scale = writes[seed]
                ablated = torch.cat([ablated_residuals(amount[:, start:start + 32], write[units[start:start + 32]], scale, joint, direction, covariates) for start in range(0, len(units), 32)])
                activation = residual_ranks(amount, covariates)
                entry[f"feature_{seed}"] = (units, torch.einsum("bns,nb->bs", ablated, activation).cpu().numpy())
                stable_positions = np.flatnonzero(np.isin(units, np.flatnonzero(stable[seed])))
                entry[f"shuffle_feature_{seed}"] = shuffle_bar(activation[:, stable_positions], unablated, generator).cpu().numpy()
                live = np.flatnonzero(random_live[seed])
                random_activation = residual_ranks(tensor(random_sums[rows, seed][:, live]), covariates)
                entry[f"random_{seed}"] = (live, (random_activation.T @ unablated).cpu().numpy())
                entry[f"shuffle_random_{seed}"] = shuffle_bar(random_activation, unablated, generator).cpu().numpy()
                if seed == 0:
                    positions = np.searchsorted(units, family_ids)
                    family_activation_residuals = residual_ranks(tensor(activations["family"][rows]), covariates)
                    entry["family"] = (family_ids, torch.einsum("bns,nb->bs", ablated[positions], family_activation_residuals).cpu().numpy())
                    entry["shuffle_family"] = shuffle_bar(family_activation_residuals, unablated, generator).cpu().numpy()
                    random_family_residuals = residual_ranks(tensor(activations["random_family"][rows]), covariates)
                    entry["random_family"] = (random_family_ids, (random_family_residuals.T @ unablated).cpu().numpy())
                    entry["shuffle_random_family"] = shuffle_bar(random_family_residuals, unablated, generator).cpu().numpy()
                print(f"w20 naming: {split} design {design or 'acquisition only'} seed {seed}: {len(units)} trained, {len(live)} random units, {(time.monotonic() - started) / 60:.1f} min", flush=True)
            results[(split, design)] = entry
    np.savez_compressed(output / "associations.npz", **{f"{split}|{'+'.join(design)}|{key}|{part}": value for (split, design), entry in results.items()
                                                        for key, item in entry.items() for part, value in (zip(["units", "values"], item) if isinstance(item, tuple) else [("values", item)])})
    decide_w20(table, calibrated, designs, results, patients, sums, random_sums, activations, family_ids, random_family_ids, trained, randomised, writes, joint_all, direction_all, output, smoke)


def bars_for(entry, kind, seed, tested_position, columns, keys, controls_by_key, values, random_kind):
    column = columns[tested_position]
    control_positions = [int(np.flatnonzero(columns == index)[0]) for index in controls_by_key[keys[column]]]
    control_bar = np.abs(values[:, control_positions]).max(1)
    random_values = entry[random_kind][1][:, tested_position] if random_kind else None
    random_bar = np.quantile(np.abs(random_values), 0.99) if random_kind else -np.inf
    return control_bar, random_bar


def decide_w20(table, calibrated, designs, results, patients, sums, random_sums, activations, family_ids, random_family_ids, trained, randomised, writes, joint_all, direction_all, output, smoke):
    spec = configuration()
    keys = table.bar_key.to_numpy()
    controls_by_key = {key: np.flatnonzero((table.group == "control").to_numpy() & (keys == key)) for key in np.unique(keys)}
    generator = np.random.default_rng(spec["seed"])
    splits = ["train", "development"]
    rows_of = {split: np.flatnonzero(((patients.dataset == "luna25") & (patients.split == split)).to_numpy()) for split in splits}
    point_rows = []
    for design, tested in designs.items():
        for position, column in enumerate(tested):
            unit = table.unit[column]
            for kind, seeds, random_kind, shuffle_kind in [("feature", range(8), "random_{seed}", "shuffle_feature_{seed}"), ("family", [0], "random_family", "shuffle_family"),
                                                            ("random_feature", range(8), None, "shuffle_random_{seed}"), ("random_family", [0], None, "shuffle_random_family")]:
                for seed in seeds:
                    name = {"feature": f"feature_{seed}", "family": "family", "random_feature": f"random_{seed}", "random_family": "random_family"}[kind]
                    passes, values_by_split = None, {}
                    for split in splits:
                        entry = results[(split, design)]
                        units, values = entry[name]
                        control_bar, random_bar = bars_for(entry, kind, seed, position, entry["columns"], keys, controls_by_key, values, random_kind.format(seed=seed) if random_kind else None)
                        shuffle = entry[shuffle_kind.format(seed=seed)][position]
                        value = values[:, position]
                        ok = (value > 0) & (value > control_bar) & (value > random_bar) & (value > shuffle)
                        passes = ok if passes is None else passes & ok
                        values_by_split[split] = (value, control_bar, random_bar, shuffle)
                    for index in np.flatnonzero(passes):
                        point_rows.append({"kind": kind, "seed": seed, "unit_id": int(units[index]), "sentence_unit": unit, "concept": table.concept[column], "design": "+".join(design),
                                           **{f"{split}_{label}": float(np.broadcast_to(item, values_by_split[split][0].shape)[index]) for split in splits
                                              for label, item in zip(["association", "control_bar", "random_bar", "shuffle_bar"], values_by_split[split])}})
    point = pd.DataFrame(point_rows)
    point.to_csv(output / "point_passes.csv", index=False)
    print("w20 point passes:", point.groupby(["kind"]).size().to_dict() if len(point) else {}, flush=True)
    # bootstrap intervals for the seed-0 candidates (features with the exact ablation, families with the reference feature removed)
    final = []
    candidates = point[point.seed == 0] if len(point) else point
    for row in candidates.itertuples():
        column = int(np.flatnonzero(table.unit.to_numpy() == row.sentence_unit)[0])
        design = tuple(row.design.split("+")) if row.design else ()
        intervals = {}
        for split in splits:
            rows = rows_of[split]
            covariates = tensor(design_covariates(patients.iloc[rows], design))
            if row.kind in ("feature", "family"):
                write, scale = writes[0]
                amount = tensor(sums[rows, 0, row.unit_id])
                changed = joint_all[rows] - (amount[:, None] * scale / base.TOKENS) * write[row.unit_id][None]
                score = F.normalize(changed, dim=-1) @ direction_all[column]
                activation = amount if row.kind == "feature" else tensor(activations["family"][rows, int(np.flatnonzero(family_ids == row.unit_id)[0])])
            else:
                score = F.normalize(joint_all[rows], dim=-1) @ direction_all[column]
                activation = tensor(random_sums[rows, 0, row.unit_id]) if row.kind == "random_feature" else tensor(activations["random_family"][rows, int(np.flatnonzero(random_family_ids == row.unit_id)[0])])
            draws = torch.as_tensor(generator.integers(0, len(rows), (spec["calibration"]["bootstrap"], len(rows))), device=device())
            boot = bootstrap(score[:, None], activation, covariates, draws)[:, 0].cpu().numpy()
            intervals[split] = np.quantile(boot, [0.025, 0.975])
        excludes = all(intervals[split][0] > 0 for split in splits)
        cross = np.nan
        if row.kind in ("feature", "random_feature") and excludes:
            arrays = trained if row.kind == "feature" else randomised
            agreeing = 0
            for seed in range(1, 8):
                if arrays["best_cosine"][0, seed, row.unit_id] < 0.7:
                    continue
                match = int(arrays["matched"][0, seed, row.unit_id])
                agreeing += int(((point.kind == row.kind) & (point.seed == seed) & (point.unit_id == match) & (point.sentence_unit == row.sentence_unit)).any())
            cross = agreeing
        final.append({**row._asdict(), **{f"{split}_ci_low": float(intervals[split][0]) for split in splits}, **{f"{split}_ci_high": float(intervals[split][1]) for split in splits},
                      "interval_excludes_zero": bool(excludes), "seeds_agreeing": cross,
                      "passes": bool(excludes and (row.kind in ("family", "random_family") or cross >= 6))})
    final = pd.DataFrame(final)
    if len(final):
        final = final.drop(columns=["Index"])
    final.to_csv(output / "candidates.csv", index=False)
    names = []
    for kind, ids in [("feature", np.flatnonzero(stable_mask(trained))), ("family", family_ids), ("random_feature", np.flatnonzero(randomised["development_live"][0])), ("random_family", random_family_ids)]:
        passing = final[(final.kind == kind) & final.passes] if len(final) else final
        for unit_id in ids:
            chosen = passing[passing.unit_id == unit_id].sort_values("train_association", ascending=False) if len(passing) else passing
            names.append({"kind": kind, "unit_id": int(unit_id), "name": chosen.concept.iloc[0] if len(chosen) else "", "sentence_unit": chosen.sentence_unit.iloc[0] if len(chosen) else "",
                          "concepts": ";".join(dict.fromkeys(chosen.concept)) if len(chosen) else "", "sentence_units": int(len(chosen))})
    names = pd.DataFrame(names)
    names.to_csv(output / "names.csv", index=False)
    counts = {kind: {"units": int((names.kind == kind).sum()), "named": int(((names.kind == kind) & (names.name != "")).sum()),
                     "names": names[(names.kind == kind) & (names.name != "")].name.value_counts().to_dict()} for kind in names.kind.unique()}
    write_json(output / "summary.json", {"calibrated_scan_units": len(calibrated), "designs": {"+".join(key): len(value) for key, value in designs.items()}, "families": int(len(family_ids)),
                                         "random_families": int(len(random_family_ids)), "counts": counts, "rule": spec["w20_naming"]["rule"], **identity()})
    print("w20 names:", json.dumps(counts), flush=True)


# GPU: f40_b08 interventions at block 8 propagated through blocks 9-16.

def classifier_features(count=30):
    table = pd.read_csv(base.run_root() / "contributions" / "f40_b08_features.csv").sort_values("mean_absolute", ascending=False)
    return table.feature.to_numpy()[:count].astype(int)


def official_window(dataset, name, index):
    from .flexict_luna25 import window_input

    with h5py.File(base.input_directory(dataset) / name, "r") as handle:
        group = handle["w20"]
        return window_input(group["windows"][index], float(group["mean"][index]), float(group["std"][index]))


def nodule_tokens(dataset, name, index):
    with h5py.File(base.output_directory(dataset, "geometry", False) / name, "r") as handle:
        distance, centre = handle["tokens/distance_member"][index], int(handle["tokens/centre_token"][index])
    mask = distance <= 16.0
    if centre >= 0:
        mask[centre] = True
    return mask


def luna_fields():
    handles = {path.name: h5py.File(path, "r") for path in base.input_batches("luna25", False)}
    index = {}
    for name, handle in handles.items():
        for position, identifier in enumerate(handle["identifier"][:].astype(str)):
            index[identifier] = (name, position)
    return handles, index


@torch.inference_mode()
def gate(smoke):
    from .flexict_luna25 import field_input

    deterministic()
    spec = configuration()
    output = run_root(smoke) / "gate"
    output.mkdir(parents=True, exist_ok=True)
    patients = load_patients(smoke)
    development = patients[(patients.dataset == "luna25") & (patients.split == "development")]
    chosen = development.sample(n=min(8 if smoke else 200, len(development)), random_state=spec["seed"]).sort_index()
    model = vlm_backbone()
    coder = dictionaries(F40_TRAINED, [0])[0]
    handles, index = luna_fields()
    totals = {form: {"tokens": 0, "sum": torch.zeros(864, dtype=torch.float64, device="cuda"), "square": 0.0, "error": 0.0, "active": 0.0} for form in ["field", "official"]}

    def add(form, tokens):
        tokens = tokens.double()
        reconstruction = coder.reconstruct(tokens.float()).double()
        item = totals[form]
        item["tokens"] += len(tokens)
        item["sum"] += tokens.sum(0)
        item["square"] += float(tokens.square().sum())
        item["error"] += float((tokens - reconstruction).square().sum())
        item["active"] += float((coder.encode(tokens.float()) > 0).sum())

    for row in chosen.itertuples():
        name, position = index[row.identifier]
        x = field_input(handles[name]["f40"][position]).cuda()
        tokens, rope = prepare(model, x)
        add("field", model.norm(run_blocks(model, tokens, rope, 0, 8))[0, STORAGE_TOKENS + 1:])
        x = official_window("luna25", row.window_batch, row.window_index).cuda()
        tokens, rope = prepare(model, x)
        block8 = model.norm(run_blocks(model, tokens, rope, 0, 8))[0, STORAGE_TOKENS + 1:]
        add("official", block8[torch.from_numpy(nodule_tokens("luna25", row.window_batch, row.window_index)).cuda()])
    measures = {}
    for form, item in totals.items():
        variance = item["square"] - float(item["sum"].square().sum()) / item["tokens"]
        measures[form] = {"tokens": item["tokens"], "fvu": item["error"] / variance, "active_per_token": item["active"] / item["tokens"]}
    ratio = {"fvu": measures["official"]["fvu"] / measures["field"]["fvu"], "active": measures["official"]["active_per_token"] / measures["field"]["active_per_token"]}
    calibrated = {level: len(calibrated_units(level, smoke)) for level in ["scan", "field"]}
    forms = {"field": {"dictionary_gate": True, "text_gate": calibrated["field"] > 0, "calibrated_units": calibrated["field"]},
             "official": {"dictionary_gate": bool(ratio["fvu"] <= 1.5 and 0.5 <= ratio["active"] <= 2.0), "text_gate": calibrated["scan"] > 0, "calibrated_units": calibrated["scan"], "ratios": ratio}}
    for form in forms.values():
        form["use"] = bool(form["dictionary_gate"] and form["text_gate"])
    for handle in handles.values():
        handle.close()
    write_json(output / "gate.json", {"records": len(chosen), "measures": measures, "forms": forms, "rule": spec["f40_intervention"]["gates"], **identity()})
    print("gate:", json.dumps({"measures": measures, "forms": forms}), flush=True)


def intervention_units(form, smoke):
    spec = configuration()
    trained = stability(F40_TRAINED)
    randomised = stability(F40_RANDOM)
    top = classifier_features()
    stable = np.flatnonzero(stable_mask(trained))
    generator = np.random.default_rng(spec["seed"])
    units = [("feature", int(f)) for f in (top if form == "official" else np.union1d(top, stable))]
    family = families(trained, top) if form == "field" else {}
    live_random = np.flatnonzero(randomised["development_live"][0])
    count = 30 if form == "official" else 200
    sources = top if form == "official" else stable
    controls = list(zip(generator.choice(sources, count).tolist(), generator.choice(live_random, count).tolist()))
    return units, family, controls


@torch.inference_mode()
def intervene(form, smoke, shard=0, shards=1):
    from .flexict_luna25 import field_input

    deterministic()
    spec = configuration()
    output = run_root(smoke) / f"intervention_{form}"
    output.mkdir(parents=True, exist_ok=True)
    decision = read_json(run_root(smoke) / "gate" / "gate.json")["forms"][form]
    assert decision["use"], (form, decision)
    table, words = load_vocabulary(smoke)
    patients = load_patients(smoke)
    members = patients[patients.dataset == "luna25"]
    if form == "official":
        generator = np.random.default_rng(spec["seed"])
        members = pd.concat([part.loc[sorted(generator.choice(part.index, min(300, len(part)), replace=False))] for _, part in members.groupby("split")])
    units, family, controls = intervention_units(form, smoke)
    model, projection = vlm_backbone(), projection_matrix().cuda()
    direction = torch.from_numpy(words["direction"]).float().cuda()
    coders = dictionaries(F40_TRAINED)
    random_decoder = dictionaries(F40_RANDOM, [0])[0].weights["W_dec"]
    gamma, epsilon = model.norm.weight, model.norm.eps
    keys = [f"feature:{f}" for _, f in units] + [f"family:{f}:{seed}" for f, members_ in family.items() for seed in members_] + [f"control:{number}" for number in range(len(controls))]
    write_json(output / "units.json", {"keys": keys, "family_members": {str(f): {str(seed): items for seed, items in value.items()} for f, value in family.items()},
                                       "controls": [{"source_feature": a, "random_feature": b} for a, b in controls], "classifier_features": classifier_features().tolist()})
    key_index = {key: number for number, key in enumerate(keys)}
    handles, index = luna_fields()
    part_size = 50
    parts = [members.iloc[start:start + part_size] for start in range(0, len(members), part_size)]
    started, fidelity, processed, zero_check = time.monotonic(), [], 0, None
    for number, part in enumerate(parts):
        target = output / f"part_{number:03d}.npz"
        if target.exists() or number % shards != shard:
            continue
        pair_unit, pair_record, effects, base_scores = [], [], [], []
        for row in part.itertuples():
            if form == "field":
                name, position = index[row.identifier]
                x = field_input(handles[name]["f40"][position]).cuda()
                select = torch.ones(216, dtype=torch.bool, device="cuda")
            else:
                x = official_window("luna25", row.window_batch, row.window_index).cuda()
                select = torch.from_numpy(nodule_tokens("luna25", row.window_batch, row.window_index)).cuda()
            tokens, rope = prepare(model, x)
            middle = run_blocks(model, tokens, rope, 0, 8)
            patch = middle[0, STORAGE_TOKENS + 1:]
            sigma = torch.sqrt(patch.var(-1, unbiased=False) + epsilon)[select]
            normed = model.norm(middle)[0, STORAGE_TOKENS + 1:][select]
            codes = [coder.encode(normed) for coder in coders] if family else [coders[0].encode(normed)]
            embedding, _ = embed_output(model, run_blocks(model, middle, rope, 8, 16), projection)
            base_scores.append((embedding @ direction.T)[0].cpu().numpy())
            if zero_check is None:
                # an unchanged batch of two continues to the same embedding as the single forward
                repeated, _ = embed_output(model, run_blocks(model, middle.expand(2, -1, -1).clone(), rope, 8, 16), projection)
                zero_check = float((repeated - embedding).abs().max())
                assert zero_check < 1e-4, zero_check
            parts_to_apply = []
            for kind, f in units:
                if codes[0][:, f].any():
                    parts_to_apply.append((key_index[f"feature:{f}"], codes[0][:, f, None] * (coders[0].weights["W_dec"][f] * coders[0].scale)))
            for f, members_ in family.items():
                for seed, items in members_.items():
                    chosen = torch.tensor(items, device="cuda")
                    if codes[seed][:, chosen].any():
                        parts_to_apply.append((key_index[f"family:{f}:{seed}"], codes[seed][:, chosen] @ (coders[seed].weights["W_dec"][chosen] * coders[seed].scale)))
            for number_control, (source, other) in enumerate(controls):
                if codes[0][:, source].any():
                    unit_direction = random_decoder[other] / random_decoder[other].norm() * coders[0].weights["W_dec"][source].norm()
                    parts_to_apply.append((key_index[f"control:{number_control}"], codes[0][:, source, None] * (unit_direction * coders[0].scale)))
            chunk = 64 if form == "field" else 2
            positions = torch.nonzero(select).flatten() + STORAGE_TOKENS + 1
            for start in range(0, len(parts_to_apply), chunk):
                block = parts_to_apply[start:start + chunk]
                decoded = torch.stack([item[1] for item in block])
                change = sigma[None, :, None] * decoded / gamma
                batch = middle.expand(2 * len(block), -1, -1).clone()
                batch[:len(block), positions] -= change
                batch[len(block):, positions] += change
                if len(fidelity) < 500:
                    # removal of the first intervention of the chunk: realised change of LayerNorm(x) against the intended change -decoded
                    realised = (model.norm(batch[:1, positions])[0] - normed).flatten()
                    intended = -decoded[0].flatten()
                    fidelity.append((float((realised - intended).norm() / intended.norm().clamp_min(1e-12)), float(F.cosine_similarity(realised, intended, dim=0))))
                changed, _ = embed_output(model, run_blocks(model, batch, rope, 8, 16), projection)
                scores = changed @ direction.T
                effects.append(((scores[len(block):] - scores[:len(block)]) / 2).cpu().numpy())
                pair_unit += [item[0] for item in block]
                pair_record += [int(row.Index)] * len(block)
        np.savez(target, pair_unit=np.array(pair_unit, dtype=np.int32), pair_record=np.array(pair_record, dtype=np.int32), effect=np.concatenate(effects).astype(np.float32),
                 records=part.index.to_numpy(), base_scores=np.stack(base_scores).astype(np.float32))
        done = sum(len(item) for item in parts[:number + 1])
        processed += len(part)
        elapsed = time.monotonic() - started
        print(f"intervention {form}: part {number + 1}/{len(parts)}, {done}/{len(members)} records, {len(pair_unit)} interventions in this part, {elapsed / processed:.1f} s/record, "
              f"eta {elapsed / processed * (len(members) - done) / 60:.1f} min", flush=True)
        np.save(output / f"fidelity_shard{shard}.npy", np.array(fidelity, dtype=np.float32))
    for handle in handles.values():
        handle.close()
    if all((output / f"part_{number:03d}.npz").exists() for number in range(len(parts))):
        values = np.concatenate([np.load(path) for path in sorted(output.glob("fidelity_shard*.npy"))])
        write_json(output / "summary.json", {"form": form, "records": len(members), "parts": len(parts), "units": len(keys),
                                             "fidelity_relative_error_quantiles": np.quantile(values[:, 0], [0.1, 0.5, 0.9]).tolist(), "fidelity_cosine_quantiles": np.quantile(values[:, 1], [0.1, 0.5, 0.9]).tolist(),
                                             "fidelity_samples": len(values), "zero_intervention_max_abs_difference": zero_check, **identity()})


def intervention_effects(form, smoke):
    # per unit label (feature:f, family:f, control:j): records and effects (records x sentence units); family effects average the seeds that have members
    directory = run_root(smoke) / f"intervention_{form}"
    units = read_json(directory / "units.json")
    keys = units["keys"]
    pair_unit, pair_record, effect = [], [], []
    for path in sorted(directory.glob("part_*.npz")):
        with np.load(path) as saved:
            pair_unit.append(saved["pair_unit"])
            pair_record.append(saved["pair_record"])
            effect.append(saved["effect"])
    pair_unit, pair_record, effect = np.concatenate(pair_unit), np.concatenate(pair_record), np.concatenate(effect)
    grouped = {}
    for number in np.unique(pair_unit):
        chosen = pair_unit == number
        grouped[keys[number]] = (pair_record[chosen], effect[chosen])
    result = {}
    for key, (records, values) in grouped.items():
        if key.startswith("family:"):
            continue
        result[key] = (records, values)
    for feature, members in units["family_members"].items():
        seeds = [key for key in grouped if key.startswith(f"family:{feature}:")]
        records = np.unique(np.concatenate([grouped[key][0] for key in seeds]))
        total = np.zeros((len(records), effect.shape[1]), dtype=np.float64)
        for key in seeds:
            total[np.searchsorted(records, grouped[key][0])] += grouped[key][1]
        result[f"family:{feature}"] = (records, total / len(members))
    return result, units


def name_f40(form, smoke):
    spec = configuration()
    output = run_root(smoke) / f"f40_naming_{form}"
    output.mkdir(parents=True, exist_ok=True)
    table, words = load_vocabulary(smoke)
    level = "field" if form == "field" else "scan"
    calibrated = calibrated_units(level, smoke)
    patients = load_patients(smoke)
    scores = np.load(run_root(smoke) / f"calibration_{level}" / "scores.npy").astype(np.float64)
    train = ((patients.dataset == "luna25") & (patients.split == "train")).to_numpy()
    deviation = scores[train].std(0)
    effects, units = intervention_effects(form, smoke)
    keys = table.bar_key.to_numpy()
    controls_by_key = {key: np.flatnonzero((table.group == "control").to_numpy() & (keys == key)) for key in np.unique(keys)}
    columns = [int(np.flatnonzero(table.unit.to_numpy() == unit)[0]) for unit in calibrated.unit]
    split_of = patients.split.to_numpy()
    generator = np.random.default_rng(spec["seed"])
    means = {}
    for label, (records, values) in effects.items():
        standardised = values / deviation
        means[label] = {split: standardised[split_of[records] == split].mean(0) if (split_of[records] == split).any() else np.full(len(deviation), np.nan) for split in ["train", "development"]}
    control_labels = [label for label in effects if label.startswith("control:")]
    random_bar = {split: np.nanquantile(np.abs(np.stack([means[label][split] for label in control_labels])), 0.99, axis=0) for split in ["train", "development"]}
    top = set(units["classifier_features"])
    rows = []
    for label in [label for label in effects if not label.startswith("control:")]:
        records, values = effects[label]
        standardised = values / deviation
        for column in columns:
            passes, detail = True, {}
            for split in ["train", "development"]:
                value = means[label][split][column]
                control_bar = float(np.max(np.abs(means[label][split][controls_by_key[keys[column]]])))
                ok = bool(np.isfinite(value) and value > 0 and value > control_bar and value > random_bar[split][column])
                passes &= ok
                detail.update({f"{split}_effect": float(value), f"{split}_control_bar": control_bar, f"{split}_random_bar": float(random_bar[split][column]), f"{split}_records": int((split_of[records] == split).sum())})
            if passes:
                for split in ["train", "development"]:
                    part = standardised[split_of[records] == split][:, column]
                    draws = generator.integers(0, len(part), (spec["calibration"]["bootstrap"], len(part)))
                    low, high = np.quantile(part[draws].mean(1), [0.025, 0.975])
                    detail.update({f"{split}_ci_low": float(low), f"{split}_ci_high": float(high)})
                passes = all(detail[f"{split}_ci_low"] > 0 for split in ["train", "development"])
            kind, unit_id = label.split(":")
            rows.append({"kind": kind, "unit_id": int(unit_id), "classifier_top30": int(unit_id) in top, "sentence_unit": table.unit[column], "concept": table.concept[column], "passes": bool(passes), **detail})
    effects_table = pd.DataFrame(rows)
    effects_table.to_csv(output / "effects.csv", index=False)
    names = []
    for (kind, unit_id), part in effects_table.groupby(["kind", "unit_id"]):
        passing = part[part.passes].sort_values("train_effect", ascending=False)
        best = part.sort_values("train_effect", ascending=False).iloc[0]
        names.append({"kind": kind, "unit_id": int(unit_id), "classifier_top30": bool(part.classifier_top30.iloc[0]), "name": passing.concept.iloc[0] if len(passing) else "",
                      "sentence_unit": passing.sentence_unit.iloc[0] if len(passing) else "", "concepts": ";".join(dict.fromkeys(passing.concept)), "sentence_units": int(len(passing)),
                      "best_sentence_unit": best.sentence_unit, "best_train_effect": float(best.train_effect), "best_development_effect": float(best.development_effect)})
    names = pd.DataFrame(names)
    if form == "field":
        with np.load(run_root(smoke) / "field" / "fields.npz") as saved:
            maximum = saved["maximum"]
        association = []
        for row in names.itertuples():
            activation = maximum[:, 0, row.unit_id] if row.kind == "feature" else family_activation(maximum, {int(seed): items for seed, items in units["family_members"][str(row.unit_id)].items()}, train)
            column = int(np.flatnonzero(table.unit.to_numpy() == row.best_sentence_unit)[0])
            design = naming_design(table.concept[column], level)
            values = {}
            for split in ["train", "development"]:
                chosen = np.flatnonzero(((patients.dataset == "luna25") & (patients.split == split)).to_numpy())
                values[f"{split}_field_association"] = float(partial_spearman(tensor(scores[chosen][:, [column]]), tensor(activation[chosen]), tensor(design_covariates(patients.iloc[chosen], design)))[0])
            association.append(values)
        names = pd.concat([names, pd.DataFrame(association)], axis=1)
    names.to_csv(output / "names.csv", index=False)
    counts = {kind: {"units": int((names.kind == kind).sum()), "named": int(((names.kind == kind) & (names.name != "")).sum()),
                     "named_classifier_top30": int(((names.kind == kind) & (names.name != "") & names.classifier_top30).sum()),
                     "names": names[(names.kind == kind) & (names.name != "")].name.value_counts().to_dict()} for kind in names.kind.unique()}
    write_json(output / "summary.json", {"form": form, "calibrated_units": len(calibrated), "controls": len(control_labels), "counts": counts, "rule": spec["f40_intervention"]["rule"], **identity()})
    print(f"f40 names ({form}):", json.dumps(counts), flush=True)


# Validation: the unit itself against the measured properties behind the named concept.

def validation_units(site, smoke, patients):
    train = ((patients.dataset == "luna25") & (patients.split == "train")).to_numpy()
    if site == "w20":
        trained, randomised = stability(W20_TRAINED), stability(W20_RANDOM)
        sums = trained_w20_sums(patients)
        with np.load(run_root(smoke) / "random_w20" / "window_sums.npz") as saved:
            random_sums = saved["sums"]
        stable = np.flatnonzero(stable_mask(trained))
        trained_families = families(trained, np.flatnonzero((sums[train, 0] > 0).any(0)))
        random_live = np.flatnonzero(randomised["development_live"][0] & (random_sums[train, 0] > 0).any(0))
        random_families = families(randomised, random_live)
        return {"feature": (stable, sums[:, 0, stable]),
                "family": (np.array(sorted(trained_families)), np.stack([family_activation(sums, trained_families[f], train) for f in sorted(trained_families)], 1)),
                "random_feature": (random_live, random_sums[:, 0, random_live]),
                "random_family": (np.array(sorted(random_families)), np.stack([family_activation(random_sums, random_families[f], train) for f in sorted(random_families)], 1))}
    trained, randomised = stability(F40_TRAINED), stability(F40_RANDOM)
    with np.load(run_root(smoke) / "field" / "fields.npz") as saved:
        maximum, random_maximum = saved["maximum"], saved["random_maximum"]
    units = np.union1d(np.flatnonzero(stable_mask(trained)), classifier_features())
    trained_families = families(trained, classifier_features())
    random_live = np.flatnonzero(randomised["development_live"][0] & (random_maximum[train] > 0).any(0))
    return {"feature": (units, maximum[:, 0, units]),
            "family": (np.array(sorted(trained_families)), np.stack([family_activation(maximum, trained_families[f], train) for f in sorted(trained_families)], 1)),
            "random_feature": (random_live, random_maximum[:, random_live])}


def validate(smoke):
    spec = configuration()
    output = run_root(smoke) / "validation"
    output.mkdir(parents=True, exist_ok=True)
    patients = load_patients(smoke)
    generator, permuter = np.random.default_rng(spec["seed"]), torch.Generator().manual_seed(spec["seed"])
    minimum = 8 if smoke else spec["calibration"]["minimum_patients"]
    rows = []
    for site, level in [("w20", "scan"), ("f40", "field")]:
        units = validation_units(site, smoke, patients)
        concepts = sorted(set(calibrated_units(level, smoke).concept))
        for number, entry in enumerate(tests_of(level)):
            chosen_concepts = [concept for concept in entry["concepts"] if concept in concepts]
            if not chosen_concepts:
                continue
            for dataset in entry["datasets"]:
                for split in spec["calibration"]["splits"][dataset]:
                    selected = selected_patients(patients, entry, dataset, split)
                    if len(selected) < minimum:
                        continue
                    proxy = tensor(patients[entry["proxy"]].to_numpy(dtype=float)[selected])
                    covariates = tensor(covariate_matrix(patients, entry.get("adjust"))[selected])
                    proxy_residual = residual_ranks(proxy[:, None], covariates)
                    for kind in ["feature", "family"]:
                        ids, values = units[kind]
                        random_kind = "random_feature" if (site == "f40" or kind == "feature") else "random_family"
                        activation = residual_ranks(tensor(values[selected]), covariates)
                        statistic = (activation.T @ proxy_residual)[:, 0].cpu().numpy()
                        random_statistic = (residual_ranks(tensor(units[random_kind][1][selected]), covariates).T @ proxy_residual)[:, 0].cpu().numpy()
                        random_bar = float(np.quantile(np.abs(random_statistic), 0.99))
                        shuffle = float(shuffle_bar(activation, proxy_residual, permuter)[0])
                        point = (entry["sign"] * statistic > 0) & (np.abs(statistic) > random_bar) & (np.abs(statistic) > shuffle)
                        low = np.full(len(ids), np.nan)
                        high = np.full(len(ids), np.nan)
                        candidates = np.flatnonzero(point)
                        if len(candidates):
                            draws = torch.as_tensor(generator.integers(0, len(selected), (spec["calibration"]["bootstrap"], len(selected))), device=device())
                            boot = bootstrap(tensor(values[selected][:, candidates]), proxy, covariates, draws, chunk=max(1, 2000 // max(1, len(candidates)) * 4)).cpu().numpy()
                            low[candidates], high[candidates] = np.quantile(boot, [0.025, 0.975], axis=0)
                        excludes = (low > 0) if entry["sign"] > 0 else (high < 0)
                        for concept in chosen_concepts:
                            rows.append(pd.DataFrame({"site": site, "kind": kind, "unit_id": ids, "concept": concept, "test": f"{level}_{number:02d}", "proxy": entry["proxy"], "dataset": dataset, "split": split,
                                                      "statistic": statistic, "random_bar": random_bar, "shuffle_bar": shuffle, "ci_low": low, "ci_high": high,
                                                      "passes": point & np.nan_to_num(excludes, nan=0).astype(bool)}))
                    print(f"validation {site} {level}_{number:02d} {entry['proxy']} {dataset} {split}: n {len(selected)}", flush=True)
    tests = pd.concat(rows, ignore_index=True)
    tests.to_csv(output / "tests.csv.gz", index=False)
    per_test = tests.groupby(["site", "kind", "unit_id", "concept", "test", "dataset"]).passes.all().reset_index()
    validated = per_test.groupby(["site", "kind", "unit_id", "concept"]).passes.all().rename("validated").reset_index()
    names = pd.concat([pd.read_csv(run_root(smoke) / "w20_naming" / "names.csv").assign(site="w20")] +
                      [pd.read_csv(path).assign(site="f40", form=path.parent.name.split("_")[-1]) for path in sorted(run_root(smoke).glob("f40_naming_*/names.csv"))], ignore_index=True)
    names = names[names.kind.isin(["feature", "family"])].fillna({"name": ""})
    names = names.merge(validated.rename(columns={"concept": "name"}), on=["site", "kind", "unit_id", "name"], how="left")
    names["validated"] = names.validated.fillna(False).astype(bool)
    names["credible"] = (names.name != "") & names.validated
    names.to_csv(output / "credible.csv", index=False)
    named_pairs = set(zip(names.site, names.kind, names.unit_id, names.name))
    measured = validated[validated.validated].assign(named=lambda frame: [(site, kind, unit, concept) in named_pairs for site, kind, unit, concept in zip(frame.site, frame.kind, frame.unit_id, frame.concept)])
    summary = measured.groupby(["site", "kind", "concept"]).agg(validated_units=("unit_id", "size"), named_and_validated=("named", "sum")).reset_index()
    summary.to_csv(output / "measured_summary.csv", index=False)
    write_json(output / "summary.json", {"credible": names[names.credible][["site", "kind", "unit_id", "name"]].to_dict("records"),
                                         "named": int((names.name != "").sum()), "validated_named": int(names.credible.sum()), "measured_summary": summary.to_dict("records"), **identity()})
    print("credible names:", names[names.credible][["site", "kind", "unit_id", "name"]].to_string(), flush=True)


# Public summary: sentence calibration, gates, names and validation; no per-patient value leaves the run directory.

def calibration_figure(units, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e2dd"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": muted, "text.color": ink, "xtick.color": muted, "ytick.color": ink})
    columns = [("scan", "caption"), ("scan", "findings"), ("field", "caption"), ("field", "findings")]
    concepts = sorted(units.concept.unique())
    matrix = np.full((len(concepts), len(columns)), np.nan)
    labels = np.empty(matrix.shape, dtype=object)
    for row, concept in enumerate(concepts):
        for column, (level, form) in enumerate(columns):
            part = units[(units.concept == concept) & (units.level == level) & (units.form == form)]
            if len(part) and part.tests.max() > 0:
                matrix[row, column] = part.calibrated.mean()
                labels[row, column] = f"{int(part.calibrated.sum())}/{len(part)}"
            else:
                labels[row, column] = "no test"
    fig, axis = plt.subplots(figsize=(6.4, 0.26 * len(concepts) + 1.6), facecolor=surface)
    axis.imshow(np.nan_to_num(matrix, nan=-0.15), cmap="Blues", vmin=-0.15, vmax=1.0, aspect="auto")
    for row in range(len(concepts)):
        for column in range(len(columns)):
            value = matrix[row, column]
            axis.text(column, row, labels[row, column], ha="center", va="center", fontsize=7, color="white" if np.isfinite(value) and value > 0.6 else (muted if not np.isfinite(value) else ink))
    axis.set_xticks(range(len(columns)), ["whole CT\ncaption form", "whole CT\nfindings form", "40 mm field\ncaption form", "40 mm field\nfindings form"])
    axis.set_yticks(range(len(concepts)), [concept.replace("_", " ") for concept in concepts])
    axis.xaxis.tick_top()
    axis.set_title("Calibrated sentences per concept (calibrated / written)", loc="left", fontsize=9, pad=28)
    for side in axis.spines.values():
        side.set_visible(False)
    for suffix in ["png", "svg"]:
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=170, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


PLURAL = {"feature": "features", "family": "families", "random_feature": "random-weight features", "random_family": "random-weight families"}


def names_figure(names, measured, random_counts, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e2dd"
    colours = {"named": "#9cc3e4", "credible": "#2563a8", "measured": "#c2410c"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": muted, "text.color": ink, "xtick.color": muted, "ytick.color": ink})
    named = names[names.name != ""]
    groups = [(site, kind) for site, kind in [("w20", "feature"), ("w20", "family"), ("f40", "feature"), ("f40", "family")]]
    rows = []
    for site, kind in groups:
        part = named[(named.site == site) & (named.kind == kind)]
        for concept in sorted(set(part.name) | set(measured[(measured.site == site) & (measured.kind == kind)].concept)):
            chosen = part[part.name == concept]
            validated = measured[(measured.site == site) & (measured.kind == kind) & (measured.concept == concept)].validated_units
            rows.append((f"{site} {PLURAL[kind]}: {concept.replace('_', ' ')}", len(chosen), int(chosen.credible.sum()), int(validated.iloc[0]) if len(validated) else 0))
    fig, axis = plt.subplots(figsize=(7.2, 0.3 * len(rows) + 1.8), facecolor=surface)
    axis.set_facecolor(surface)
    for position, (label, count, credible, validated) in enumerate(rows):
        axis.barh(position - 0.25, count, height=0.25, color=colours["named"])
        axis.barh(position, credible, height=0.25, color=colours["credible"])
        axis.barh(position + 0.25, validated, height=0.25, color=colours["measured"])
        for offset, value in [(-0.25, count), (0, credible), (0.25, validated)]:
            axis.text(value + 0.4, position + offset, str(value), va="center", fontsize=6.5, color=muted)
    axis.set_yticks(range(len(rows)), [row[0] for row in rows])
    axis.set_ylim(len(rows) - 0.5, -0.6)
    axis.grid(axis="x", color=grid, lw=0.6)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    axis.set_xlabel("units", color=muted)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[key], label=label) for key, label in [("named", "named by the text rule"), ("credible", "named and validated by measured properties"),
                                                                                              ("measured", "validated by measured properties (named or not)")]]
    axis.legend(handles=handles, loc="lower right", frameon=False, fontsize=7)
    note = "; ".join(f"{PLURAL[kind]} {value['named']}/{value['units']}" for kind, value in random_counts.items())
    axis.set_title(f"FlexiCT feature names from calibrated report sentences\nrandom-weight units named under the control and shuffle bars: {note}", loc="left", fontsize=8.5)
    for suffix in ["png", "svg"]:
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=170, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


def export():
    spec = configuration()
    root = run_root()
    output = ROOT / "results" / spec["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    units = pd.concat([pd.read_csv(root / f"calibration_{level}" / "units.csv").assign(level=level) for level in ["scan", "field"]], ignore_index=True)
    units["calibrated"] = units.calibrated.astype(bool)
    units[["level", "unit", "concept", "form", "header", "present", "absent", "tests", "tests_passed", "calibrated"]].to_csv(output / "sentence_calibration.csv", index=False)
    tests = pd.concat([pd.read_csv(root / f"calibration_{level}" / "tests.csv") for level in ["scan", "field"]], ignore_index=True)
    tests = tests[tests.statistic.notna()]
    tests[["level", "test", "proxy", "adjust", "sign", "dataset", "split", "patients", "unit", "concept", "form", "statistic", "ci_low", "ci_high", "control_bar", "passes"]].round(4).to_csv(output / "sentence_tests.csv", index=False)
    calibration_figure(units, output / "sentence_calibration")
    gate_record = read_json(root / "gate" / "gate.json")
    write_json(output / "f40_input_forms.json", {key: gate_record[key] for key in ["records", "measures", "forms"]})
    names = pd.read_csv(root / "validation" / "credible.csv").fillna({"name": ""})
    names.to_csv(output / "names.csv", index=False)
    measured = pd.read_csv(root / "validation" / "measured_summary.csv")
    measured.to_csv(output / "measured_validation.csv", index=False)
    w20_counts = read_json(root / "w20_naming" / "summary.json")["counts"]
    names_figure(names, measured, {kind: w20_counts[kind] for kind in ["random_feature", "random_family"]}, output / "names")
    summary = {"run": spec["run_id"], "calibrated_sentence_units": units.groupby("level").calibrated.sum().astype(int).to_dict(),
               "written_sentence_units": int((units.level == "scan").sum()), "w20": read_json(root / "w20_naming" / "summary.json")["counts"],
               "f40": {path.parent.name: read_json(path)["counts"] for path in sorted(root.glob("f40_naming_*/summary.json"))},
               "credible": names[names.credible.astype(bool)][["site", "kind", "unit_id", "name"]].to_dict("records"), "test_used": False}
    write_json(output / "summary.json", summary)
    stages = {"vocabulary": "vocabulary.json", "patients": "patients.json", "calibration_scan": "calibration_scan/summary.json", "calibration_field": "calibration_field/summary.json",
              "field": "field/summary.json", "random_w20": "random_w20/summary.json", "gate": "gate/gate.json", "w20_naming": "w20_naming/summary.json",
              "intervention_field": "intervention_field/summary.json", "f40_naming_field": "f40_naming_field/summary.json", "validation": "validation/summary.json"}
    sources = {}
    for stage, relative in stages.items():
        record = read_json(root / relative)
        sources[stage] = {key: record[key] for key in ["created_at", "code_sha256", "config_sha256"]}
    sources["intervention_field"].update({key: read_json(root / stages["intervention_field"])[key] for key in ["fidelity_cosine_quantiles", "fidelity_relative_error_quantiles", "zero_intervention_max_abs_difference"]})
    sources["random_w20"]["reference_check_max_abs_difference"] = read_json(root / stages["random_w20"])["reference_check_max_abs_difference"]
    sources["field"]["checks"] = read_json(root / stages["field"])["checks"]
    write_json(output / "provenance.json", {"run": spec["run_id"], "rows": {path.name: int(len(pd.read_csv(path))) for path in sorted(output.glob("*.csv"))}, "sources": sources,
                                            "compute": "local RTX 5070 Ti (vocabulary, patients, calibration, field, gate, naming, validation); Mayo workstation RTX 6000 Ada (random-weight whole-window tokens, field interventions)",
                                            "export_config_sha256": sha256(CONFIG), "export_code_sha256": sha256(Path(__file__)), "exported_at": timestamp(), "test_used": False})
    print(json.dumps(summary, indent=1), flush=True)


STAGES = {"vocabulary": vocabulary, "patients": patients_stage, "random_w20": random_w20, "field": field_stage, "name_w20": name_w20, "gate": gate, "validate": validate}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=[*STAGES, "calibrate", "intervene", "name_f40", "export"], required=True)
    parser.add_argument("--level", choices=["scan", "field"], default="scan")
    parser.add_argument("--form", choices=["field", "official"], default="field")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "calibrate":
        calibrate(args.level, args.smoke)
    elif args.stage == "intervene":
        intervene(args.form, args.smoke, args.shard, args.shards)
    elif args.stage == "name_f40":
        name_f40(args.form, args.smoke)
    elif args.stage == "export":
        export()
    else:
        STAGES[args.stage](args.smoke)


if __name__ == "__main__":
    main()
