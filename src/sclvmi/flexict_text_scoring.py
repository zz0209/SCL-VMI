import argparse
import json
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import flexict_text as base
from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .flexict_text import BLOCK, TOKENS, ablated_scores, correlation, evaluate, feature_rule, token_statistics, usability


CONFIG = ROOT / "configs/flexict_text_scoring.json"
METHODS = ["present_minus_absent", "present_only", "present_minus_neighbours", "merlin_prompt_ensemble", "paper_template", "absent_only"]
CANDIDATES = ["present_only", "present_minus_neighbours", "merlin_prompt_ensemble", "paper_template"]
STATISTICS = ["nodule_mean", "contrast_nodule_tokens", "within_token_laa", "within_token_haa", "within_height", "within_medial", "within_boundary", "contrast_metal_tokens"]
SPLITS = ["train", "development"]


def configuration():
    return read_json(CONFIG)


def run_root():
    return Path(context()[0]["runs"]) / configuration()["run_id"]


def stage_directory(dataset, smoke):
    return run_root() / ("smoke" if smoke else "") / dataset / "tokens"


def load_vocabulary():
    with np.load(run_root() / "vocabulary.npz") as saved:
        return {key: saved[key] for key in saved.files}


def method_columns(method, concepts=44):
    start = METHODS.index(method) * concepts
    return np.arange(start, start + concepts)


# Text: concept directions of every method.

def neighbour_sets(concepts, groups):
    tied = {concept: {concept} for concept in concepts}
    for entries in base.configuration()["tests"].values():
        for entry in entries:
            if "proxy" in entry:
                for concept in entry["concepts"]:
                    tied[concept] |= set(entry["concepts"])
    return {concept: [other for other in concepts if groups[other] == groups[concept] and other not in tied[concept]] for concept in concepts}


def prompts(spec, table):
    methods = spec["methods"]
    rows = []
    for concept, phrase in zip(table.concept, table.phrase):
        rows.append((concept, "present", methods["present_only"]["present"].format(phrase)))
        rows.append((concept, "absent", methods["present_minus_absent"]["absent"].format(phrase)))
        rows.append((concept, "paper_present", methods["paper_template"]["present"].format(phrase)))
        rows += [(concept, "merlin_positive", template.format(phrase)) for template in methods["merlin_prompt_ensemble"]["positive_templates"]]
        rows += [(concept, "merlin_negative", template.format(phrase)) for template in methods["merlin_prompt_ensemble"]["negative_templates"]]
    assert methods["paper_template"]["absent"] == methods["present_minus_absent"]["absent"] and methods["absent_only"]["absent"] == methods["present_minus_absent"]["absent"]
    assert methods["present_minus_absent"]["present"] == methods["present_only"]["present"] == methods["present_minus_neighbours"]["present"]
    return pd.DataFrame(rows, columns=["concept", "kind", "text"])


@torch.inference_mode()
def vocabulary():
    from .vlm_text_check import load_model

    spec = configuration()
    output = run_root()
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, identity = load_model()
    table = base.concept_rows(base.configuration())
    concepts = list(dict.fromkeys(table.concept))
    groups = {concept: table.group[table.concept == concept].iloc[0] for concept in concepts}
    rows = prompts(spec, table)
    unique = list(dict.fromkeys(rows.text))
    started = time.monotonic()
    vectors = []
    for start in range(0, len(unique), 64):
        vectors.append(model.encode_text(unique[start:start + 64]).float().cpu().numpy())
        if (start // 64) % 20 == 0:
            print(f"vocabulary: {start + 64}/{len(unique)} prompts, {time.monotonic() - started:.0f} s", flush=True)
    vectors = np.concatenate(vectors)
    lookup = dict(zip(unique, range(len(unique))))
    embedding = vectors[[lookup[text] for text in rows.text]]

    def mean(concept, kind):
        return embedding[((rows.concept == concept) & (rows.kind == kind)).to_numpy()].mean(0)

    def paired(concept, first, second):
        return (embedding[((rows.concept == concept) & (rows.kind == first)).to_numpy()] - embedding[((rows.concept == concept) & (rows.kind == second)).to_numpy()]).mean(0)

    neighbours = neighbour_sets(concepts, groups)
    present = {concept: mean(concept, "present") for concept in concepts}
    directions = {
        "present_minus_absent": [paired(concept, "present", "absent") for concept in concepts],
        "present_only": [present[concept] for concept in concepts],
        "present_minus_neighbours": [present[concept] - np.mean([present[other] for other in neighbours[concept]], 0) for concept in concepts],
        "merlin_prompt_ensemble": [mean(concept, "merlin_positive") - mean(concept, "merlin_negative") for concept in concepts],
        "paper_template": [paired(concept, "paper_present", "absent") for concept in concepts],
        "absent_only": [mean(concept, "absent") for concept in concepts],
    }
    direction = np.stack([np.stack(directions[method]) for method in METHODS]).astype(np.float32)
    old = base.load_vocabulary()
    assert list(old["concepts"]) == concepts
    reference_difference = float(np.abs(direction[0] - old["direction"]).max())
    assert reference_difference < 1e-5, reference_difference
    phrase_present = embedding[(rows.kind == "present").to_numpy()]
    phrase_absent = embedding[(rows.kind == "absent").to_numpy()]
    np.savez(output / "vocabulary.npz", methods=np.array(METHODS), concepts=np.array(concepts), groups=np.array([groups[concept] for concept in concepts]), direction=direction,
             phrases=table.phrase.to_numpy(dtype=str), phrase_concepts=table.concept.to_numpy(dtype=str), present=phrase_present, absent=phrase_absent,
             paper_present=embedding[(rows.kind == "paper_present").to_numpy()])
    write_json(output / "vocabulary.json", {**identity, "prompts": len(rows), "unique_prompts": len(unique), "methods": METHODS, "neighbours": neighbours,
                                           "reference_direction_max_abs_difference_to_20261023": reference_difference,
                                           "sha256": sha256(output / "vocabulary.npz"), "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp()})
    print(f"vocabulary: {len(unique)} unique prompts, reference direction difference {reference_difference:.2e}", flush=True)


@torch.inference_mode()
def audit():
    from transformers import AutoModel

    from .models import published
    from .vlm_text_check import load_model

    output = run_root()
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, identity = load_model()
    tower = model.model.text_model
    tokenizer = model.tokenizer
    words = load_vocabulary()
    template = configuration()["methods"]["present_minus_absent"]
    texts = [template["present"].format(phrase) for phrase in words["phrases"]] + [template["absent"].format(phrase) for phrase in words["phrases"]]
    eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    dynamic = tower.tokenize(texts)
    official = tokenizer(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=768)
    same_ids = all(dynamic["input_ids"][row][dynamic["attention_mask"][row].bool()].tolist() == official["input_ids"][row][official["attention_mask"][row].bool()].tolist() for row in range(len(texts)))
    ours = torch.cat([model.encode_text(texts[start:start + 32]).float() for start in range(0, len(texts), 32)])
    released, released_half = [], []
    for start in range(0, len(texts), 8):
        batch = {key: value[start:start + 8].cuda() for key, value in official.items()}
        released.append(F.normalize(tower(**batch).float(), dim=-1))
        with torch.autocast("cuda", dtype=torch.float16):
            released_half.append(F.normalize(tower(**batch).float(), dim=-1))
    released, released_half = torch.cat(released), torch.cat(released_half)
    example = tokenizer.convert_ids_to_tokens(dynamic["input_ids"][0][dynamic["attention_mask"][0].bool()])
    qwen = published("qwen3_embedding")
    pretrained = AutoModel.from_pretrained(qwen["directory"], torch_dtype=torch.float32).state_dict()
    trained = {key.removeprefix("model.text_model.backbone."): value for key, value in model.state_dict().items() if key.startswith("model.text_model.backbone.")}
    assert set(trained) == set(pretrained), (sorted(set(trained) ^ set(pretrained))[:5])
    changes = {key: float((trained[key].float().cpu() - pretrained[key].float()).norm() / pretrained[key].float().norm().clamp_min(1e-12)) for key in pretrained}
    values = np.array(list(changes.values()))
    result = {**identity, "prompts": len(texts), "eos_token_id": int(eos),
              "last_token_is_eos_dynamic": bool((dynamic["input_ids"][:, -1] == eos).all()), "last_token_is_eos_released_call": bool((official["input_ids"][:, -1] == eos).all()),
              "example_tokens": example, "same_token_ids": bool(same_ids),
              "embedding_max_abs_difference_released_call_float32": float((ours - released).abs().max()),
              "embedding_max_abs_difference_released_call_autocast_float16": float((ours - released_half).abs().max()),
              "text_backbone_tensors": len(values), "text_backbone_relative_change": {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())},
              "text_backbone_tensors_unchanged": int((values < 1e-6).sum()), "largest_changes": dict(sorted(changes.items(), key=lambda item: -item[1])[:5]),
              "text_projection": type(model.model.text_model.projection).__name__, "qwen_revision": qwen["revision"],
              "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp()}
    write_json(output / "audit.json", result)
    print(json.dumps(result, indent=1), flush=True)


# Local GPU: token scores of all method directions on the member official windows.

def member_windows(dataset, smoke):
    patients = pd.read_csv(Path(context()[0]["runs"]) / configuration()["base_run"] / "calibration" / "patients.csv", dtype={"PatientID": str})
    lookup = base.window_lookup(dataset)
    chosen = patients[patients.dataset == dataset]
    plan = {}
    for identifier, scan, split in zip(chosen.identifier, chosen.scan, chosen.split):
        name, index = lookup[scan]
        plan.setdefault(name, []).append((int(index), identifier, split))
    plan = {name: sorted(items) for name, items in sorted(plan.items())}
    if smoke:
        first = next(iter(plan))
        plan = {first: plan[first][:3]}
    return plan


@torch.inference_mode()
def encode(dataset, smoke):
    from .flexict_luna25 import encode as forward, window_input
    from .models import load_flexict, published
    from .sae import SpatialDictionary

    output = stage_directory(dataset, smoke)
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = Path(published("flexict")["directory"]) / "ct_3d_vlm.pth"
    model, _ = load_flexict("ct_3d_vlm.pth")
    model.cuda()
    projection = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]["vlm_vision_projection.weight"].float().cuda()
    words = load_vocabulary()
    direction = torch.from_numpy(words["direction"].reshape(-1, words["direction"].shape[-1])).cuda()
    token_matrix = projection[:, 864:].T @ direction.T
    columns = direction.shape[0]
    reference = torch.from_numpy(method_columns("present_minus_absent")).cuda()
    dictionaries = []
    if dataset == "luna25":
        sae_root, entries = base.production_dictionaries()
        dictionaries = [SpatialDictionary(sae_root / entry["path"]) for entry in entries]
    identity = {"vocabulary_sha256": sha256(run_root() / "vocabulary.npz"), "checkpoint_sha256": sha256(checkpoint), "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__))}
    plan = member_windows(dataset, smoke)
    total, done, started, worst = sum(len(items) for items in plan.values()), 0, time.monotonic(), {"token": 0.0, "local": 0.0, "codes": 0.0}
    for name, items in plan.items():
        target = output / name
        if target.exists():
            done += len(items)
            continue
        source = base.input_directory(dataset) / name
        old_path = base.output_directory(dataset, "encoded", False) / name
        weighted = {split: torch.zeros((len(dictionaries), dictionaries[0].weights["W_enc"].shape[1], columns), dtype=torch.float64, device="cuda") for split in SPLITS} if dictionaries else {}
        temporary = target.with_suffix(".tmp")
        with h5py.File(source, "r") as handle, h5py.File(old_path, "r") as old, h5py.File(temporary, "w") as out:
            assert old.attrs["source_sha256"] == sha256(source), name
            group = handle["w20"]
            out.attrs.update({**identity, "source_sha256": old.attrs["source_sha256"], "created_at": timestamp()})
            out.create_dataset("window", data=np.array([item[0] for item in items]))
            out.create_dataset("identifier", data=np.array([item[1] for item in items], dtype="S"))
            out.create_dataset("split", data=np.array([item[2] for item in items], dtype="S"))
            local_store = out.create_dataset("local", (len(items), TOKENS, columns), "f2", chunks=(1, TOKENS, columns))
            moments = np.zeros((len(items), 2, columns))
            for position, (window, identifier, split) in enumerate(items):
                x = window_input(group["windows"][window], float(group["mean"][window]), float(group["std"][window]))
                (patch, cls), = forward(model, x, [BLOCK])
                patch, cls = patch.float(), cls.float()
                worst["token"] = max(worst["token"], float(np.abs(cls.cpu().numpy() - old["cls"][window]).max()), float(np.abs(patch.mean(0).cpu().numpy() - old["mean"][window]).max()))
                local = patch @ token_matrix
                stored = torch.from_numpy(old["local"][window].astype(np.float32)).cuda()
                worst["local"] = max(worst["local"], float((local[:, reference] - stored).abs().max()))
                assert worst["token"] < 1e-4 and worst["local"] < 2e-2, (name, window, worst)
                local_store[position] = local.half().cpu().numpy()
                moments[position] = [local.double().sum(0).cpu().numpy(), local.double().square().sum(0).cpu().numpy()]
                for seed, dictionary in enumerate(dictionaries):
                    codes = dictionary.encode(patch)
                    summed = codes.sum(0)
                    stored_sum = torch.from_numpy(old["seed_sum"][window][seed]).cuda()
                    worst["codes"] = max(worst["codes"], float(((summed - stored_sum).abs() / stored_sum.abs().clamp_min(1.0)).max()))
                    assert worst["codes"] < 1e-3, (name, window, seed, worst)
                    weighted[split][seed] += (codes.T @ local).double()
                done += 1
                if done % 25 == 0 or done == total:
                    elapsed = time.monotonic() - started
                    print(f"encode {dataset}: {name} {position + 1}/{len(items)}, {done}/{total} windows, {elapsed / max(done, 1):.2f} s/window, eta {elapsed / max(done, 1) * (total - done) / 60:.1f} min, "
                          f"worst token {worst['token']:.1e} local {worst['local']:.1e} codes {worst['codes']:.1e}", flush=True)
            out.create_dataset("local_sum", data=moments[:, 0])
            out.create_dataset("local_square", data=moments[:, 1])
            for split, value in weighted.items():
                out.create_dataset(f"weighted_{split}", data=value.cpu().numpy())
            out.create_dataset("windows_per_split", data=np.array([sum(item[2] == split for item in items) for split in SPLITS]))
        temporary.replace(target)
    write_json(output / f"encode_{dataset}.json", {"windows": total, "worst": worst, "batches": {path.name: sha256(path) for path in sorted(output.glob("batch_*.h5"))}, "created_at": timestamp(), **identity})
    print(f"encode {dataset}: complete, {total} windows, worst {worst}", flush=True)


# Local CPU: token statistics of every method column, primary and specific.

def specific_local(local, words):
    concepts = len(words["concepts"])
    controls = np.flatnonzero(words["groups"] == "control")
    parts = []
    for method in METHODS:
        values = local[:, method_columns(method, concepts)]
        parts.append(values - values[:, controls].mean(1, keepdims=True))
    return np.concatenate(parts, 1)


def statistics(smoke):
    words = load_vocabulary()
    patients = pd.read_csv(Path(context()[0]["runs"]) / configuration()["base_run"] / "calibration" / "patients.csv", dtype={"PatientID": str})
    columns = words["direction"].shape[0] * words["direction"].shape[1]
    values = {name: np.full((len(patients), 2 * columns), np.nan) for name in STATISTICS}
    row_of = {(dataset, identifier): row for row, (dataset, identifier) in enumerate(zip(patients.dataset, patients.identifier))}
    started, done = time.monotonic(), 0
    for dataset in ["luna25", "lidc"]:
        directory = stage_directory(dataset, smoke)
        for path in sorted(directory.glob("batch_*.h5")):
            with h5py.File(path, "r") as tokens_file, h5py.File(base.output_directory(dataset, "geometry", False) / path.name, "r") as geometry:
                assert tokens_file.attrs["source_sha256"] == geometry.attrs["source_sha256"], path.name
                scalars = pd.DataFrame({key: geometry[f"windows/{key}"][:] for key in geometry["windows"]})
                for position, (window, identifier) in enumerate(zip(tokens_file["window"][:], tokens_file["identifier"][:].astype(str))):
                    local = tokens_file["local"][position].astype(np.float32)
                    local = np.concatenate([local, specific_local(local, words)], 1)
                    token_values = {key: geometry[f"tokens/{key}"][window] for key in geometry["tokens"]}
                    result, _ = token_statistics(local, token_values, scalars.iloc[window].to_dict())
                    row = row_of[(dataset, identifier)]
                    for key, value in result.items():
                        values[key][row] = value
                    done += 1
                    if done % 200 == 0:
                        print(f"statistics: {done} windows, {(time.monotonic() - started) / 60:.1f} min", flush=True)
    output = run_root() / ("smoke" if smoke else "") / "token_statistics.npz"
    np.savez(output, identifiers=patients.identifier.to_numpy(dtype=str), datasets=patients.dataset.to_numpy(dtype=str), **values)
    print(f"statistics: {done} windows written to {output}", flush=True)


def scan_scores(patients, words):
    # official image embeddings stored by the base run, projected on every method direction
    embeddings = np.full((len(patients), words["direction"].shape[-1]), np.nan, dtype=np.float32)
    for dataset in ["luna25", "lidc"]:
        lookup = base.window_lookup(dataset)
        chosen = patients.index[patients.dataset == dataset]
        for name in sorted({lookup[scan][0] for scan in patients.loc[chosen, "scan"]}):
            with h5py.File(base.output_directory(dataset, "encoded", False) / name, "r") as handle:
                stored = handle["embedding"][:]
                for row in [row for row in chosen if lookup[patients.loc[row, "scan"]][0] == name]:
                    embeddings[row] = stored[lookup[patients.loc[row, "scan"]][1]]
    assert np.isfinite(embeddings).all()
    return embeddings, embeddings @ words["direction"].reshape(-1, embeddings.shape[1]).T


def calibrate(smoke):
    spec = configuration()
    words = load_vocabulary()
    concepts = len(words["concepts"])
    controls = np.flatnonzero(words["groups"] == "control")
    root = run_root() / ("smoke" if smoke else "")
    patients = pd.read_csv(Path(context()[0]["runs"]) / spec["base_run"] / "calibration" / "patients.csv", dtype={"PatientID": str})
    with np.load(root / "token_statistics.npz") as saved:
        assert (saved["identifiers"] == patients.identifier.to_numpy(dtype=str)).all()
        token = {name: saved[name] for name in STATISTICS}
    _, scores = scan_scores(patients, words)
    summary = {}
    for method in METHODS:
        columns = method_columns(method, concepts)
        method_scores = scores[:, columns]
        for variant in ["primary", "specific"]:
            output = root / "calibration" / method / variant
            output.mkdir(parents=True, exist_ok=True)
            offset = 0 if variant == "primary" else words["direction"].shape[0] * concepts
            chosen_scores = method_scores - method_scores[:, controls].mean(1, keepdims=True) if variant == "specific" else method_scores
            chosen_token = {name: value[:, offset + columns] for name, value in token.items()}
            table = evaluate(patients, chosen_scores, chosen_token, {"concepts": words["concepts"], "groups": words["groups"]})
            table.to_csv(output / "tests.csv", index=False)
            tests, usable = usability(table, {"concepts": words["concepts"], "groups": words["groups"]})
            tests.to_csv(output / "test_verdicts.csv", index=False)
            usable.to_csv(output / "concepts.csv", index=False)
            summary[f"{method}/{variant}"] = {level: usable.loc[usable[level] == "usable", "concept"].tolist() for level in ["scan", "token"]}
            np.save(output / "scan_scores.npy", chosen_scores.astype(np.float32))
            print(f"calibrate {method} {variant}:", summary[f"{method}/{variant}"], flush=True)
    write_json(root / "calibration" / "summary.json", {"usable": summary, "patients": int(len(patients)), "config_sha256": sha256(CONFIG), "base_config_sha256": sha256(base.CONFIG),
                                                     "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})


# Local: step 2 naming with a selected method's directions and usable concepts.

def split_summaries(patients, split, method, words):
    concepts = len(words["concepts"])
    columns = method_columns(method, concepts)
    direction = words["direction"][METHODS.index(method)].astype(np.float64)
    lookup = base.window_lookup("luna25")
    chosen = patients[(patients.dataset == "luna25") & (patients.split == split)]
    by_file = {}
    for row, scan in zip(chosen.index, chosen.scan):
        by_file.setdefault(lookup[scan][0], []).append((row, lookup[scan][1]))
    totals = {"sum": 0, "square": 0, "weighted": 0, "active": 0}
    window_sums, embeddings, joints, moments, order = [], [], [], np.zeros((2, concepts)), []
    for name, items in sorted(by_file.items()):
        with h5py.File(base.output_directory("luna25", "encoded", False) / name, "r") as handle, h5py.File(stage_directory("luna25", False) / name, "r") as new:
            positions = {int(window): position for position, window in enumerate(new["window"][:])}
            totals["weighted"] = totals["weighted"] + new[f"weighted_{split}"][:, :, columns]
            assert int(new["windows_per_split"][SPLITS.index(split)]) == sum(1 for _, index in items if new["split"][positions[index]].decode() == split)
            for row, index in items:
                position = positions[index]
                assert new["split"][position].decode() == split
                summed = handle["seed_sum"][index].astype(np.float64)
                totals["sum"] = totals["sum"] + summed
                totals["square"] = totals["square"] + handle["seed_square"][index].astype(np.float64)
                totals["active"] = totals["active"] + (handle["seed_count"][index] > 0)
                moments += [new["local_sum"][position][columns], new["local_square"][position][columns]]
                window_sums.append(summed.astype(np.float32))
                embeddings.append(handle["embedding"][index])
                joints.append(np.concatenate([handle["cls"][index], handle["mean"][index]]))
                order.append(row)
    count = len(order) * TOKENS
    mean = moments[0] / count
    return {"totals": totals, "window_sums": np.stack(window_sums), "scores": np.stack(embeddings).astype(np.float64) @ direction.T, "joints": np.stack(joints), "rows": np.array(order),
            "token_mean": mean, "token_std": np.sqrt(moments[1] / count - mean ** 2), "windows": len(order)}


def name_features(method):
    from .models import published
    from .sae import SpatialDictionary

    spec = base.configuration()
    output = run_root() / "naming" / method
    output.mkdir(parents=True, exist_ok=True)
    words = load_vocabulary()
    concepts, groups = list(words["concepts"]), list(words["groups"])
    controls = [index for index, group in enumerate(groups) if group == "control"]
    usable = pd.read_csv(run_root() / "calibration" / method / "primary" / "concepts.csv")
    token_concepts = usable.concept[usable.token == "usable"].tolist()
    scan_concepts = usable.concept[(usable.scan == "usable") & (usable.token != "usable")].tolist()
    sae_root, entries = base.production_dictionaries()
    with np.load(sae_root / "stability" / spec["sae"]["group"] / "features.npz") as saved:
        stability = {key: saved[key] for key in saved.files}
    assert stability["seeds"].tolist() == [entry["seed"] for entry in entries]
    stable = stability["development_live"][0] & (stability["reappearance"][0] >= 6)
    projection = torch.load(Path(published("flexict")["directory"]) / "ct_3d_vlm.pth", map_location="cpu", weights_only=True)["model"]["vlm_vision_projection.weight"].double().numpy()
    direction = words["direction"][METHODS.index(method)].astype(np.float64)
    seeds = []
    for entry in entries:
        dictionary = SpatialDictionary(sae_root / entry["path"], device="cpu")
        write = dictionary.weights["W_dec"].double().numpy() @ projection[:, 864:].T
        scale = float(dictionary.scale)
        cosine = (write / np.linalg.norm(write, axis=1, keepdims=True)) @ (direction / np.linalg.norm(direction, axis=1, keepdims=True)).T
        seeds.append({"write": write, "scale": scale, "D": cosine, "g": scale * write @ direction.T})
    patients = pd.read_csv(Path(context()[0]["runs"]) / configuration()["base_run"] / "calibration" / "patients.csv", dtype={"PatientID": str})
    splits = {split: split_summaries(patients, split, method, words) for split in SPLITS}
    print(f"naming {method}: windows", {split: value["windows"] for split, value in splits.items()}, "token", token_concepts, "scan", scan_concepts, flush=True)
    colocation, active = [], []
    for seed, item in enumerate(seeds):
        values, counts = [], []
        for split, summary in splits.items():
            totals = summary["totals"]
            with np.errstate(invalid="ignore", divide="ignore"):
                located = (totals["weighted"][seed] - item["g"] * totals["square"][seed][:, None]) / totals["sum"][seed][:, None]
            values.append(np.nan_to_num((located - summary["token_mean"]) / summary["token_std"], nan=-np.inf))
            counts.append(totals["active"][seed])
        colocation.append(values)
        active.append(counts)
    train_live = [splits["train"]["totals"]["sum"][seed] > 0 for seed in range(len(seeds))]
    percentiles = [np.percentile(item["D"][train_live[seed]], 99, axis=0) for seed, item in enumerate(seeds)]
    passed = {}
    for concept in token_concepts:
        column = concepts.index(concept)
        passed[concept] = [feature_rule(item["D"], colocation[seed], active[seed], controls, column, percentiles[seed][column]) for seed, item in enumerate(seeds)]
    for concept in scan_concepts:
        column = concepts.index(concept)
        result = []
        for seed, item in enumerate(seeds):
            direction_ok = (item["D"][:, column] >= percentiles[seed][column]) & (item["D"][:, column] > item["D"][:, controls].max(1)) & np.all([count >= 30 for count in active[seed]], 0)
            ok = np.zeros(len(direction_ok), dtype=bool)
            for feature in np.flatnonzero(direction_ok):
                checks = []
                for split, summary in splits.items():
                    sums = summary["window_sums"][:, seed, feature]
                    ablated = ablated_scores(summary["joints"], projection, direction, sums[:, None], item["write"][[feature]], item["scale"])[:, 0]
                    association = correlation(sums, ablated[:, column])
                    control_bar = max(abs(correlation(sums, ablated[:, index])) for index in controls)
                    checks.append(association > 0 and association > control_bar)
                ok[feature] = all(checks)
            result.append(ok)
        passed[concept] = result
        print(f"naming {method}: scan route {concept}, reference seed passes {int(result[0][stable].sum())}", flush=True)
    matched, cosine = stability["matched"][0], stability["best_cosine"][0]
    rows = []
    train = splits["train"]
    reference = seeds[0]
    deviation = train["scores"].std(0)
    for feature in np.flatnonzero(stable):
        names, routes, agreement = [], [], {}
        for concept, results in passed.items():
            others = [cosine[seed, feature] >= 0.7 and bool(results[seed][matched[seed, feature]]) for seed in range(1, len(seeds))]
            agreement[concept] = int(sum(others))
            if results[0][feature] and sum(others) >= 6:
                names.append(concept)
                routes.append("token" if concept in token_concepts else "scan")
        best = int(np.argmax(np.where(np.isin(np.arange(len(concepts)), controls), -np.inf, reference["D"][feature])))
        sums = train["window_sums"][:, 0, feature]
        on = sums > 0
        effect = ((ablated_scores(train["joints"][on], projection, direction, sums[on, None], reference["write"][[feature]], reference["scale"])[:, 0] - train["scores"][on]).mean(0) / deviation) if on.any() else np.full(len(concepts), np.nan)
        order = sorted(names, key=lambda concept: -reference["D"][feature, concepts.index(concept)])
        rows.append({"feature": int(feature), "name": order[0] if order else "", "names": ";".join(order), "routes": ";".join(routes[names.index(concept)] for concept in order),
                     "best_direction_concept": concepts[best], "best_direction": float(reference["D"][feature, best]), "control_direction_max": float(reference["D"][feature, controls].max()),
                     "train_windows_active": int(active[0][0][feature]), "development_windows_active": int(active[0][1][feature]),
                     **{f"direction_{concept}": float(reference["D"][feature, concepts.index(concept)]) for concept in passed},
                     **{f"colocation_train_{concept}": float(colocation[0][0][feature, concepts.index(concept)]) for concept in token_concepts},
                     **{f"colocation_development_{concept}": float(colocation[0][1][feature, concepts.index(concept)]) for concept in token_concepts},
                     **{f"seeds_agreeing_{concept}": agreement[concept] for concept in passed},
                     **{f"causal_{concept}": float(effect[concepts.index(concept)]) for concept in passed}})
    table = pd.DataFrame(rows)
    table.to_csv(output / "features.csv", index=False)
    named = table[table.name != ""]
    write_json(output / "summary.json", {"run": configuration()["run_id"], "method": method, "group": spec["sae"]["group"], "stable_features": int(stable.sum()), "token_concepts": token_concepts,
                                         "scan_concepts": scan_concepts, "named_features": len(named), "names": named.name.value_counts().to_dict(),
                                         "reference_passing_before_cross_seed": {concept: int(results[0][stable].sum()) for concept, results in passed.items()},
                                         "best_direction_quantiles": {str(q): float(table.best_direction.quantile(q)) for q in [0.5, 0.9, 1.0]},
                                         "windows": {split: value["windows"] for split, value in splits.items()}, "rule": spec["naming"],
                                         "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
    print(f"naming {method}: {len(named)} of {int(stable.sum())} stable features named", named.name.value_counts().to_dict(), flush=True)


# Local: comparison tables, diagnostics and figures.

LABELS = {"present_minus_absent": "'X .' minus 'No X.'\n(Oct 23 run, released\nCT-RATE code)", "present_only": "'X .' only", "present_minus_neighbours": "'X .' minus similar\ndescriptions without X",
          "merlin_prompt_ensemble": "33 positive minus 15\nnegative prompts\n(released Merlin code)", "paper_template": "'X.' minus 'No X.'\n(paper wording)", "absent_only": "'No X.' only\n(diagnostic)"}
STATUS = {"usable": 3, "partial": 2, "not usable": 1, "untested": 0}


def concept_status(verdicts, concepts, groups):
    rows = []
    for concept, group in zip(concepts, groups):
        if group == "control":
            continue
        for level in ["scan", "token"]:
            chosen = verdicts[(verdicts.concept == concept) & (verdicts.level == level)]
            status = "untested" if not len(chosen) else ("usable" if chosen.passes.all() else ("partial" if chosen.passes.any() else "not usable"))
            rows.append({"concept": concept, "group": group, "level": level, "status": status, "tests": len(chosen), "passed": int(chosen.passes.sum())})
    return pd.DataFrame(rows)


def text_diagnostics(words):
    concepts, groups = words["concepts"], words["groups"]
    present, absent = words["present"], words["absent"]
    controls = np.flatnonzero(groups == "control")
    tested = np.flatnonzero(groups != "control")
    pair = (present * absent).sum(1)
    ranks = (absent @ present.T > (absent * present).sum(1, keepdims=True)).sum(1) + 1
    off = ~np.eye(len(present), dtype=bool)
    rows = []
    for method_index, method in enumerate(METHODS):
        direction = words["direction"][method_index].astype(np.float64)
        unit = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        shared = unit[controls].mean(0)
        shared /= np.linalg.norm(shared)
        cosine = unit @ unit.T
        rows.append({"method": method, "direction_pairwise_cosine_mean": float(cosine[~np.eye(len(unit), dtype=bool)].mean()),
                     "shared_component_share_median": float(np.median((unit[tested] @ shared) ** 2)), "direction_norm_median": float(np.median(np.linalg.norm(direction[tested], axis=1)))})
    phrases = pd.DataFrame({"phrase": words["phrases"], "concept": words["phrase_concepts"], "cos_present_absent": pair, "own_present_rank_from_absent": ranks})
    summary = {"phrases": len(pair), "cos_present_absent_median": float(np.median(pair)), "cos_present_absent_range": [float(pair.min()), float(pair.max())],
               "own_present_nearest_fraction": float((ranks == 1).mean()), "own_present_rank_median": float(np.median(ranks)),
               "present_pairwise_cosine_mean": float((present @ present.T)[off].mean()), "absent_pairwise_cosine_mean": float((absent @ absent.T)[off].mean())}
    return phrases, pd.DataFrame(rows), summary


def matrix_figure(status, methods, path, title):
    from matplotlib.colors import ListedColormap

    concepts = list(dict.fromkeys(status.concept))
    colours = ["#f2f1ed", "#d6d3cc", "#f2c38b", "#2f7d4f"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 0.24 * len(concepts) + 2.6), facecolor="#fcfcfb", sharey=True)
    for axis, level in zip(axes, ["scan", "token"]):
        grid = np.array([[STATUS[status[(status.method == method) & (status.concept == concept) & (status.level == level)].status.iloc[0]] for method in methods] for concept in concepts])
        axis.imshow(grid, cmap=ListedColormap(colours), vmin=0, vmax=3, aspect="auto")
        for row, concept in enumerate(concepts):
            for column, method in enumerate(methods):
                entry = status[(status.method == method) & (status.concept == concept) & (status.level == level)].iloc[0]
                if entry.tests:
                    axis.text(column, row, f"{entry.passed}/{entry.tests}", ha="center", va="center", fontsize=6.5, color="white" if entry.status == "usable" else "#3b3a37")
        axis.set_xticks(range(len(methods)), [LABELS[method].replace("\n", " ") for method in methods], fontsize=7, rotation=35, ha="left", rotation_mode="anchor")
        axis.xaxis.tick_top()
        axis.set_yticks(range(len(concepts)), [concept.replace("_", " ") for concept in concepts], fontsize=7.5)
        axis.set_title({"scan": "Whole-scan embedding", "token": "Single tokens (16 mm blocks)"}[level], fontsize=9, pad=150)
        axis.set_xticks(np.arange(len(methods)) - 0.5, minor=True)
        axis.set_yticks(np.arange(len(concepts)) - 0.5, minor=True)
        axis.grid(which="minor", color="white", lw=1.2)
        axis.tick_params(which="minor", length=0)
        for side in axis.spines.values():
            side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in colours[::-1]]
    fig.legend(handles, ["usable: every test passes on both halves", "some tests pass", "no test passes", "no test at this level"], loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    for suffix in ["png", "svg"]:
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=170, facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)


def summary_figure(counts, phrases, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor="#fcfcfb", gridspec_kw={"width_ratios": [2.2, 1]})
    axis = axes[0]
    methods = METHODS
    width = 0.2
    bars = [("primary", "scan", "#2563a8", "whole scan"), ("primary", "token", "#c2410c", "tokens"),
            ("specific", "scan", "#93b4d8", "whole scan, shared part removed"), ("specific", "token", "#eba57e", "tokens, shared part removed")]
    for offset, (variant, level, colour, label) in enumerate(bars):
        values = [int(counts[(counts.method == method) & (counts.variant == variant)][f"{level}_usable"].iloc[0]) for method in methods]
        positions = np.arange(len(methods)) + (offset - 1.5) * width
        axis.bar(positions, values, width, color=colour, label=label)
        for position, value in zip(positions, values):
            axis.text(position, value + 0.1, str(value), ha="center", va="bottom", fontsize=7)
    axis.set_xticks(range(len(methods)), [LABELS[method] for method in methods], fontsize=7)
    axis.set_ylabel("usable concepts (of 36 tested)")
    axis.legend(frameon=False, fontsize=7.5, loc="upper right")
    axis.set_title("Concepts the text space reads, by scoring method", loc="left", fontsize=9)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    axis = axes[1]
    axis.hist(phrases.cos_present_absent, bins=20, color="#52514e")
    axis.set_xlabel("cosine between the embeddings of 'X .' and 'No X.'")
    axis.set_ylabel("phrasings (132)")
    nearest = (phrases.own_present_rank_from_absent == 1).mean()
    axis.set_title(f"'No X.' sits next to 'X .': its nearest affirmative\nphrase is its own for {nearest:.0%} of phrasings", loc="left", fontsize=9)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    fig.tight_layout()
    for suffix in ["png", "svg"]:
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=170, facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)


def report():
    spec = configuration()
    words = load_vocabulary()
    root = run_root()
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    concepts, groups = words["concepts"], words["groups"]
    patients = pd.read_csv(Path(context()[0]["runs"]) / spec["base_run"] / "calibration" / "patients.csv", dtype={"PatientID": str})
    train = ((patients.dataset == "luna25") & (patients.split == "train")).to_numpy()
    tested = np.flatnonzero(groups != "control")
    tables, statuses, counts = [], [], []
    for method in METHODS:
        for variant in ["primary", "specific"]:
            directory = root / "calibration" / method / variant
            table = pd.read_csv(directory / "tests.csv").assign(method=method, variant=variant)
            verdicts = pd.read_csv(directory / "test_verdicts.csv")
            usable = pd.read_csv(directory / "concepts.csv")
            status = concept_status(verdicts, concepts, groups).assign(method=method, variant=variant)
            scores = np.load(directory / "scan_scores.npy")[train][:, tested]
            ranked = pd.DataFrame(scores).rank().to_numpy()
            pairwise = np.corrcoef(ranked.T)[np.triu_indices(len(tested), 1)]
            rows = table[(table.group != "control") & table.statistic.notna()]
            margin = rows.aligned - rows.control_bar
            counts.append({"method": method, "variant": variant, "scan_usable": int((usable.scan == "usable").sum() - ((usable.group == "control") & (usable.scan == "usable")).sum()),
                           "token_usable": int((usable.token == "usable").sum() - ((usable.group == "control") & (usable.token == "usable")).sum()),
                           "scan_concepts": ";".join(usable.concept[(usable.scan == "usable") & (usable.group != "control")]),
                           "token_concepts": ";".join(usable.concept[(usable.token == "usable") & (usable.group != "control")]),
                           "tests_passing_both_halves": int(verdicts[verdicts.concept.isin(concepts[tested])].passes.sum()), "tests": int(verdicts.concept.isin(concepts[tested]).sum()),
                           "scan_margin_median": float(margin[rows.level == "scan"].median()), "token_margin_median": float(margin[rows.level == "token"].median()),
                           "scan_control_bar_median": float(rows.control_bar[rows.level == "scan"].median()), "token_control_bar_median": float(rows.control_bar[rows.level == "token"].median()),
                           "scan_score_pairwise_spearman_mean_luna25_train": float(pairwise.mean())})
            tables.append(table)
            statuses.append(status)
    counts = pd.DataFrame(counts)
    counts["usable_any_level"] = [len(set(filter(None, scan.split(";"))) | set(filter(None, token.split(";")))) for scan, token in zip(counts.scan_concepts, counts.token_concepts)]
    tables, statuses = pd.concat(tables, ignore_index=True), pd.concat(statuses, ignore_index=True)
    phrases, directions, text_summary = text_diagnostics(words)
    reference = counts[(counts.method == "present_minus_absent") & (counts.variant == "primary")].usable_any_level.iloc[0]
    selected = [method for method in CANDIDATES if counts[(counts.method == method) & (counts.variant == "primary")].usable_any_level.iloc[0] > reference]
    old = pd.read_csv(Path(context()[0]["runs"]) / spec["base_run"] / "calibration" / "tests.csv")
    new = tables[(tables.method == "present_minus_absent") & (tables.variant == "primary")].reset_index(drop=True)
    reproduction = {"scan_max_abs_difference": float(np.nanmax(np.abs(old.statistic[old.level == "scan"].to_numpy() - new.statistic[new.level == "scan"].to_numpy()))),
                    "token_max_abs_difference": float(np.nanmax(np.abs(old.statistic[old.level == "token"].to_numpy() - new.statistic[new.level == "token"].to_numpy()))),
                    "same_verdicts": bool((old.passes.to_numpy() == new.passes.to_numpy()).all())}
    tables.to_csv(output / "tests_all_methods.csv", index=False)
    statuses.to_csv(output / "concept_status.csv", index=False)
    counts.to_csv(output / "method_summary.csv", index=False)
    phrases.to_csv(output / "text_phrases.csv", index=False)
    directions.to_csv(output / "text_directions.csv", index=False)
    for variant, title in [("primary", "Which concepts each scoring method reads (cell: tests passing on both halves / tests)"),
                           ("specific", "The same after removing the part shared by all text directions (score minus the mean of 8 unrelated control concepts)")]:
        matrix_figure(statuses[statuses.variant == variant], METHODS, output / f"concept_matrix_{variant}", title)
    summary_figure(counts, phrases, output / "method_summary")
    write_json(output / "summary.json", {"run": spec["run_id"], "reference_reproduction": reproduction, "text": text_summary, "naming_selected_methods": selected,
                                         "counts": counts.to_dict("records"), "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
    print(counts[["method", "variant", "scan_usable", "token_usable", "usable_any_level", "tests_passing_both_halves", "scan_margin_median", "token_margin_median"]].to_string(index=False), flush=True)
    print("reproduction", reproduction, "naming selected", selected, flush=True)
    print("text", text_summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["vocabulary", "audit", "encode", "statistics", "calibrate", "name", "report"], required=True)
    parser.add_argument("--dataset", choices=["luna25", "lidc"])
    parser.add_argument("--method", choices=CANDIDATES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "vocabulary":
        vocabulary()
    elif args.stage == "audit":
        audit()
    elif args.stage == "encode":
        encode(args.dataset, args.smoke)
    elif args.stage == "statistics":
        statistics(args.smoke)
    elif args.stage == "calibrate":
        calibrate(args.smoke)
    elif args.stage == "report":
        report()
    else:
        name_features(args.method)


if __name__ == "__main__":
    main()
