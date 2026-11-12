import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from . import flexict_text as text_run
from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .flexict_luna25 import cut_window, encode as forward, official_volume, window_input


CONFIG = ROOT / "configs/flexict_modality_gap.json"
WINDOW, TOKENS, BLOCK = 160, 8000, 16
NEW_GROUPS = ["petwb_chest", "petwb_abdomen", "petwb_pelvis", "shuffled", "noise"]
IMAGE_GROUPS = ["luna25_chest", "lidc_chest"] + NEW_GROUPS
TEXT_GROUPS = ["present", "absent", "irrelevant"]


def configuration():
    return read_json(CONFIG)


def run_root(smoke):
    return Path(context()[0]["runs"]) / configuration()["run_id"] / ("smoke" if smoke else "")


def petwb_root(smoke):
    return Path(context()[0]["preprocessed"]) / configuration()["run_id"] / ("petwb_smoke" if smoke else "petwb")


def normalise(values):
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


# Text directions: the stored vocabulary of run 20261023_flexict_text, original and centred.

def text_vectors():
    spec = configuration()
    path = text_run.run_root() / "vocabulary.npz"
    assert sha256(path) == spec["vocabulary"]["sha256"]
    words = text_run.load_vocabulary()
    concepts, phrase_concepts = list(words["concepts"]), words["phrase_concepts"]
    present, absent = words["present"].astype(np.float64), words["absent"].astype(np.float64)
    original = np.stack([(present - absent)[phrase_concepts == concept].mean(0) for concept in concepts])
    assert np.abs(original - words["direction"]).max() < 1e-6
    mu_text = np.concatenate([present, absent]).mean(0)
    p, a = normalise(present - mu_text), normalise(absent - mu_text)
    centred = np.stack([(p - a)[phrase_concepts == concept].mean(0) for concept in concepts])
    groups = dict(zip(concepts, words["groups"]))
    control = np.array([groups[concept] == "control" for concept in phrase_concepts])
    texts = np.concatenate([present[~control], absent[~control], present[control], absent[control]])
    labels = ["present"] * int((~control).sum()) + ["absent"] * int((~control).sum()) + ["irrelevant"] * int(2 * control.sum())
    phrases = np.concatenate([words["phrases"][~control], words["phrases"][~control], words["phrases"][control], words["phrases"][control]])
    forms = ["present"] * int((~control).sum()) + ["absent"] * int((~control).sum()) + ["present"] * int(control.sum()) + ["absent"] * int(control.sum())
    table = pd.DataFrame({"group": labels, "phrase": phrases, "form": forms})
    return {"words": words, "concepts": concepts, "groups": [groups[concept] for concept in concepts], "original": original, "centred": centred, "mu_text": mu_text, "texts": texts, "text_table": table}


# Local CPU: PETWB chest, abdomen and pelvis windows with the official preprocessing.

def petwb_cases(smoke):
    spec = configuration()
    dataset = context()[2].parent / "Dataset061_PETWB_Lung"
    cases = sorted(path.name.removesuffix("_0000.nii.gz") for path in (dataset / "imagesTr").glob("*_0000.nii.gz"))
    assert len(cases) == 490, len(cases)
    chosen = sorted(np.random.default_rng(spec["seed"]).choice(cases, 200, replace=False).tolist())
    return dataset, chosen[:3] if smoke else chosen


def petwb_scan(dataset, case):
    image = sitk.ReadImage(str(dataset / "imagesTr" / f"{case}_0000.nii.gz"))
    mask = sitk.ReadImage(str(dataset / "labelsTr" / f"{case}.nii.gz"))
    assert np.allclose(image.GetOrigin(), mask.GetOrigin()) and np.allclose(image.GetSpacing(), mask.GetSpacing()) and np.allclose(image.GetDirection(), mask.GetDirection()), case
    # superior-inferior index must grow superiorly so that "below the lung" is a lower slice index
    assert np.allclose(np.asarray(image.GetDirection()).reshape(3, 3)[2], [0, 0, 1]), case
    resampled, clamped, mean, std = official_volume(image, 2.0)
    lung = sitk.GetArrayFromImage(sitk.Resample(mask, resampled, sitk.Transform(), sitk.sitkNearestNeighbor, 0, mask.GetPixelID())) == 1
    assert lung.shape == clamped.shape
    slices = np.flatnonzero(lung.any((1, 2)))
    windows = []
    if not len(slices):
        return case, windows, mean, std, clamped.shape
    low, high = int(slices[0]), int(slices[-1])
    depth = clamped.shape[0]
    starts = {"petwb_chest": int(np.clip(round((low + high) / 2 - WINDOW / 2), 0, depth - WINDOW)), "petwb_abdomen": low - WINDOW}
    # the pelvis window ends at the scan's last (most inferior) slice, index 0
    if WINDOW <= low - 50:
        starts["petwb_pelvis"] = 0
    for region, start_z in starts.items():
        inside = max(0, min(start_z + WINDOW, depth) - max(start_z, 0))
        if inside < 0.75 * WINDOW:
            continue
        body = (clamped[max(start_z, 0):start_z + WINDOW] > -500).sum(0)
        centre = np.array([(body.sum(1) * np.arange(body.shape[0])).sum(), (body.sum(0) * np.arange(body.shape[1])).sum()]) / body.sum()
        start_yx = np.clip(np.rint(centre - WINDOW / 2).astype(int), 0, np.asarray(clamped.shape[1:]) - WINDOW)
        start = np.array([start_z, *start_yx])
        window = cut_window(clamped, start, np.zeros(3, dtype=int), np.array([WINDOW] * 3), int(clamped.min()))
        lung_window = cut_window(lung.astype(np.int16), start, np.zeros(3, dtype=int), np.array([WINDOW] * 3), 0)
        abdomen = starts["petwb_abdomen"]
        overlap = max(0, min(start_z, abdomen) + WINDOW - max(start_z, abdomen)) if region == "petwb_pelvis" else 0
        windows.append({"region": region, "start": start, "window": window, "lung_voxels": int(lung_window.sum()), "slices_inside": inside,
                        "lung_low": low, "lung_high": high, "abdomen_overlap_slices": overlap})
    return case, windows, mean, std, clamped.shape


def petwb_prepare(workers, smoke):
    dataset, cases = petwb_cases(smoke)
    output = petwb_root(smoke)
    output.mkdir(parents=True, exist_ok=True)
    batches = [cases[start:start + 50] for start in range(0, len(cases), 50)]
    started, done = time.monotonic(), 0
    with ProcessPoolExecutor(workers) as pool:
        for number, batch in enumerate(batches):
            target = output / f"batch_{number:03d}.h5"
            if not target.exists():
                results = list(pool.map(petwb_scan, [dataset] * len(batch), batch))
                rows = [(case, item, mean, std, shape) for case, items, mean, std, shape in results for item in items]
                temporary = target.with_suffix(".tmp")
                with h5py.File(temporary, "w") as handle:
                    handle.attrs.update({"config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp()})
                    handle.create_dataset("windows", data=np.stack([item["window"] for _, item, _, _, _ in rows]), chunks=(1, WINDOW, WINDOW, WINDOW), compression="gzip", compression_opts=4, shuffle=True)
                    for key, value in {"case": np.array([case for case, *_ in rows], dtype="S"), "region": np.array([item["region"] for _, item, *_ in rows], dtype="S"),
                                       "start": np.stack([item["start"] for _, item, *_ in rows]), "mean": np.array([row[2] for row in rows]), "std": np.array([row[3] for row in rows]),
                                       "lung_voxels": np.array([item["lung_voxels"] for _, item, *_ in rows]), "slices_inside": np.array([item["slices_inside"] for _, item, *_ in rows]),
                                       "lung_low": np.array([item["lung_low"] for _, item, *_ in rows]), "lung_high": np.array([item["lung_high"] for _, item, *_ in rows]),
                                       "abdomen_overlap_slices": np.array([item["abdomen_overlap_slices"] for _, item, *_ in rows]),
                                       "volume_shape": np.stack([np.asarray(row[4]) for row in rows])}.items():
                        handle.create_dataset(key, data=value)
                    handle.create_dataset("cases_without_lung", data=np.array([case for case, items, *_ in results if not items], dtype="S"))
                temporary.replace(target)
            done += len(batch)
            elapsed = time.monotonic() - started
            print(f"petwb: batch {number + 1}/{len(batches)}, {done}/{len(cases)} scans, {elapsed / 60:.1f} min, eta {elapsed / done * (len(cases) - done) / 60:.1f} min", flush=True)
    rows = []
    for path in sorted(output.glob("batch_*.h5")):
        with h5py.File(path, "r") as handle:
            rows += [{"case": case, "region": region, "lung_voxels": int(lung), "slices_inside": int(inside), "abdomen_overlap_slices": int(overlap)} for case, region, lung, inside, overlap in
                     zip(handle["case"][:].astype(str), handle["region"][:].astype(str), handle["lung_voxels"][:], handle["slices_inside"][:], handle["abdomen_overlap_slices"][:])]
    table = pd.DataFrame(rows)
    # abdomen and pelvis windows are outside the chest by construction: no lung voxel of the provider mask
    assert (table.loc[table.region != "petwb_chest", "lung_voxels"] == 0).all()
    sources = [{"case": case, "image_bytes": (dataset / "imagesTr" / f"{case}_0000.nii.gz").stat().st_size, "image_sha256": sha256(dataset / "imagesTr" / f"{case}_0000.nii.gz"),
                "mask_sha256": sha256(dataset / "labelsTr" / f"{case}.nii.gz")} for case in cases]
    write_json(output / "inputs.json", {"cases": len(cases), "windows": table.region.value_counts().to_dict(), "chest_lung_voxels_median": float(table.loc[table.region == "petwb_chest", "lung_voxels"].median()),
                                        "pelvis_abdomen_overlap_mm": {key: float(value) * 2.0 for key, value in table.loc[table.region == "petwb_pelvis", "abdomen_overlap_slices"].describe()[["min", "50%", "max"]].items()},
                                        "sources": sources, "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "created_at": timestamp()})
    print(table.region.value_counts().to_string(), flush=True)


# Local GPU: embeddings of the new groups, and centred token scores of the member windows.

def members(smoke):
    patients = text_run.patient_table()
    patients["row"] = np.arange(len(patients))
    if smoke:
        patients = pd.concat([patients[patients.dataset == dataset].head(6) for dataset in ["luna25", "lidc"]])
    lookups = {dataset: text_run.window_lookup(dataset) for dataset in ["luna25", "lidc"]}
    patients["batch"] = [lookups[dataset][scan][0] for dataset, scan in zip(patients.dataset, patients.scan)]
    patients["index"] = [lookups[dataset][scan][1] for dataset, scan in zip(patients.dataset, patients.scan)]
    return patients


def shuffled_window(window, row):
    order = np.random.default_rng([configuration()["seed"], int(row)]).permutation(window.size)
    return window.reshape(-1)[order].reshape(window.shape)


def noise_input(number):
    values = np.random.default_rng(configuration()["seed"] + number).standard_normal((WINDOW,) * 3, dtype=np.float32)
    return torch.from_numpy(values)[None, None].contiguous()


def embed(model, projection, x):
    (patch, cls), = forward(model, x, [BLOCK])
    patch, cls = patch.float(), cls.float()
    mean = patch.mean(0)
    return patch, cls, mean, F.normalize(torch.cat([cls, mean]) @ projection.T, dim=-1)


def official_checks(model, projection, inputs, output):
    from .vlm_text_check import load_model

    vlm, _ = load_model()
    checks = {}
    for name, x in inputs.items():
        official = vlm.encode_image(x.cuda()).float()[0]
        checks[name] = float((official - embed(model, projection, x)[3]).abs().max())
        print(f"check {name}: max |embedding - encode_image| {checks[name]:.2e}", flush=True)
    assert max(checks.values()) < 1e-4, checks
    write_json(output / "official_checks.json", {"max_abs_difference": checks, "created_at": timestamp()})
    del vlm
    torch.cuda.empty_cache()


def write_group(target, arrays, attrs):
    temporary = target.with_suffix(".tmp")
    with h5py.File(temporary, "w") as handle:
        handle.attrs.update(attrs)
        for key, value in arrays.items():
            handle.create_dataset(key, data=value, chunks=(1, *value.shape[1:]) if key == "local_centred" else None)
    temporary.replace(target)


@torch.inference_mode()
def encode(smoke):
    from .models import load_flexict, published

    output = run_root(smoke) / "encoded"
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = Path(published("flexict")["directory"]) / "ct_3d_vlm.pth"
    model, _ = load_flexict("ct_3d_vlm.pth")
    model.cuda()
    projection = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]["vlm_vision_projection.weight"].float().cuda()
    vectors = text_vectors()
    token_original = projection[:, 864:].T @ torch.from_numpy(vectors["original"]).float().cuda().T
    token_centred = projection[:, 864:].T @ torch.from_numpy(vectors["centred"]).float().cuda().T
    attrs = {"checkpoint_sha256": sha256(checkpoint), "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__))}
    table = members(smoke)
    petwb_files = sorted(petwb_root(smoke).glob("batch_*.h5"))
    petwb_windows = 0
    for path in petwb_files:
        with h5py.File(path, "r") as handle:
            petwb_windows += len(handle["case"])
    noise_count = 6 if smoke else configuration()["negative_controls"]["noise"]["count"]
    total = 2 * len(table) + noise_count + petwb_windows

    if not (output / "official_checks.json").exists():
        first = table.iloc[0]
        with h5py.File(text_run.input_directory(first.dataset) / first.batch, "r") as handle:
            group = handle["w20"]
            window, mean, std = group["windows"][first["index"]], float(group["mean"][first["index"]]), float(group["std"][first["index"]])
        inputs = {"noise_0": noise_input(0), "noise_1": noise_input(1), "shuffled_0": window_input(shuffled_window(window, first.row), mean, std)}
        with h5py.File(petwb_files[0], "r") as handle:
            for position in range(2):
                inputs[f"petwb_{position}"] = window_input(handle["windows"][position], float(handle["mean"][position]), float(handle["std"][position]))
        official_checks(model, projection, inputs, output)

    started, done = time.monotonic(), 0

    def progress(label):
        elapsed = time.monotonic() - started
        print(f"encode: {label}, {done}/{total} windows, {elapsed / max(done, 1):.2f} s/window, eta {elapsed / max(done, 1) * (total - done) / 60:.1f} min", flush=True)

    for (dataset, batch), rows in table.groupby(["dataset", "batch"], sort=False):
        target = output / f"members_{dataset}_{batch}"
        if target.exists():
            done += 2 * len(rows)
            continue
        arrays = {key: [] for key in ["cls", "mean", "embedding", "shuffled_cls", "shuffled_mean", "shuffled_embedding", "local_centred"]}
        differences = {"embedding": [], "local": []}
        with h5py.File(text_run.input_directory(dataset) / batch, "r") as source, h5py.File(text_run.output_directory(dataset, "encoded", False) / batch, "r") as stored:
            group = source["w20"]
            for _, row in rows.iterrows():
                index = int(row["index"])
                assert group["scan"][index].decode() == row.scan == stored["scan"][index].decode() and bool(stored["official"][index]), (dataset, batch, index)
                window, mean, std = group["windows"][index], float(group["mean"][index]), float(group["std"][index])
                patch, cls, centre, embedding = embed(model, projection, window_input(window, mean, std))
                local = patch @ token_original
                reference = torch.from_numpy(stored["local"][index].astype(np.float32)).cuda()
                differences["embedding"].append(float((embedding - torch.from_numpy(stored["embedding"][index]).cuda()).abs().max()))
                differences["local"].append(float(((local - reference).abs() - 2 ** -9 * reference.abs()).max()))
                arrays["cls"].append(cls.cpu().numpy())
                arrays["mean"].append(centre.cpu().numpy())
                arrays["embedding"].append(embedding.cpu().numpy())
                arrays["local_centred"].append((patch @ token_centred).half().cpu().numpy())
                _, cls, centre, embedding = embed(model, projection, window_input(shuffled_window(window, row.row), mean, std))
                arrays["shuffled_cls"].append(cls.cpu().numpy())
                arrays["shuffled_mean"].append(centre.cpu().numpy())
                arrays["shuffled_embedding"].append(embedding.cpu().numpy())
                done += 2
                if done % 50 == 0:
                    progress(f"members {dataset} {batch}")
        # the re-encoded unshuffled window reproduces run 20261023_flexict_text: embedding within 1e-4, token scores within 4 float16 steps
        assert max(differences["embedding"]) < 1e-4 and max(differences["local"]) < 1e-4, (dataset, batch, max(differences["embedding"]), max(differences["local"]))
        write_group(target, {**{key: np.stack(value) for key, value in arrays.items()}, "row": rows.row.to_numpy(), "identifier": rows.identifier.to_numpy(dtype="S"),
                             "scan": rows.scan.to_numpy(dtype="S"), "embedding_difference": np.array(differences["embedding"]), "local_excess": np.array(differences["local"])},
                    {**attrs, "dataset": dataset, "batch": batch, "created_at": timestamp()})
        progress(f"members {dataset} {batch} written")

    for chunk in range(0, noise_count, 50):
        target = output / f"noise_{chunk // 50:03d}"
        numbers = list(range(chunk, min(chunk + 50, noise_count)))
        if target.exists():
            done += len(numbers)
            continue
        arrays = {key: [] for key in ["cls", "mean", "embedding"]}
        for number in numbers:
            _, cls, centre, embedding = embed(model, projection, noise_input(number))
            for key, value in zip(arrays, [cls, centre, embedding]):
                arrays[key].append(value.cpu().numpy())
            done += 1
        write_group(target, {**{key: np.stack(value) for key, value in arrays.items()}, "number": np.array(numbers)}, {**attrs, "created_at": timestamp()})
        progress(f"noise {target.name} written")

    for path in petwb_files:
        target = output / f"petwb_{path.stem}"
        with h5py.File(path, "r") as handle:
            count = len(handle["case"])
            if target.exists():
                done += count
                continue
            arrays = {key: [] for key in ["cls", "mean", "embedding"]}
            for index in range(count):
                _, cls, centre, embedding = embed(model, projection, window_input(handle["windows"][index], float(handle["mean"][index]), float(handle["std"][index])))
                for key, value in zip(arrays, [cls, centre, embedding]):
                    arrays[key].append(value.cpu().numpy())
                done += 1
            write_group(target, {**{key: np.stack(value) for key, value in arrays.items()}, "case": handle["case"][:], "region": handle["region"][:]},
                        {**attrs, "source_sha256": sha256(path), "created_at": timestamp()})
        progress(f"petwb {target.name} written")


# Local CPU: geometry of the two modalities.

def stored_chest():
    cases = pd.read_csv(text_run.input_directory("luna25") / "cases.csv")
    split = cases[cases.split != "test"].groupby("SeriesInstanceUID").split.agg(lambda values: values.unique().item())
    frames, vectors = [], []
    for dataset, name in [("luna25", "luna25_chest"), ("lidc", "lidc_chest")]:
        for path in sorted(text_run.output_directory(dataset, "encoded", False).glob("batch_*.h5")):
            with h5py.File(path, "r") as handle:
                official = handle["official"][:]
                vectors.append(handle["embedding"][:][official])
                scans = handle["scan"][:].astype(str)[official]
                frames.append(pd.DataFrame({"group": name, "scan": scans, "split": split.loc[scans].to_numpy() if dataset == "luna25" else "lidc"}))
    return pd.concat(frames, ignore_index=True), np.concatenate(vectors).astype(np.float64)


def new_groups(smoke):
    output = run_root(smoke) / "encoded"
    frames, vectors, shuffled = [], [], []
    for path in sorted(output.glob("members_*")):
        with h5py.File(path, "r") as handle:
            vectors.append(handle["shuffled_embedding"][:])
            frames.append(pd.DataFrame({"group": "shuffled", "scan": handle["scan"][:].astype(str), "row": handle["row"][:]}))
    for path in sorted(output.glob("noise_*")):
        with h5py.File(path, "r") as handle:
            vectors.append(handle["embedding"][:])
            frames.append(pd.DataFrame({"group": "noise", "scan": [f"noise_{number}" for number in handle["number"][:]]}))
    for path in sorted(output.glob("petwb_*")):
        with h5py.File(path, "r") as handle:
            vectors.append(handle["embedding"][:])
            frames.append(pd.DataFrame({"group": handle["region"][:].astype(str), "scan": handle["case"][:].astype(str)}))
    return pd.concat(frames, ignore_index=True), np.concatenate(vectors).astype(np.float64)


def quantiles(values):
    points = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    return {**{f"q{int(point * 100):02d}": float(value) for point, value in zip(points, np.quantile(values, points))}, "mean": float(values.mean()), "n_pairs": int(values.size)}


def auroc(positive, negative):
    return float(roc_auc_score(np.r_[np.ones(len(positive)), np.zeros(len(negative))], np.r_[positive, negative]))


def geometry_tables(images, image_vectors, vectors):
    texts, text_table = vectors["texts"], vectors["text_table"]
    groups = [name for name in IMAGE_GROUPS if (images.group == name).any()]
    image_means = {name: image_vectors[(images.group == name).to_numpy()].mean(0) for name in groups}
    text_means = {name: texts[(text_table.group == name).to_numpy()].mean(0) for name in TEXT_GROUPS}
    text_means["all_text"] = texts.mean(0)
    rows = []
    for name, mu in {**image_means, **text_means}.items():
        row = {"group": name, "modality": "text" if name in text_means else "image", "n": int((images.group == name).sum()) if name in image_means else int(len(texts) if name == "all_text" else (text_table.group == name).sum()),
               "mean_vector_norm": float(np.linalg.norm(mu))}
        for other, nu in {**image_means, **text_means}.items():
            row[f"cos_mean_{other}"] = float(mu @ nu / np.linalg.norm(mu) / np.linalg.norm(nu))
        row["distance_to_all_text_mean"] = float(np.linalg.norm(mu - text_means["all_text"]))
        row["distance_to_luna25_chest_mean"] = float(np.linalg.norm(mu - image_means["luna25_chest"]))
        rows.append(row)
    centroids = pd.DataFrame(rows)

    chest = image_vectors[(images.group == "luna25_chest").to_numpy()]
    upper = np.triu_indices(len(chest), 1)
    pairs = [("luna25_chest x luna25_chest", (chest @ chest.T)[upper]), ("text x text", (texts @ texts.T)[np.triu_indices(len(texts), 1)])]
    pairs += [(f"{name} x text", (image_vectors[(images.group == name).to_numpy()] @ texts.T).ravel()) for name in groups]
    pairs += [(f"luna25_chest x {name}", (chest @ texts[(text_table.group == name).to_numpy()].T).ravel()) for name in TEXT_GROUPS]
    cosines = pd.DataFrame([{"pairs": label, **quantiles(values)} for label, values in pairs])

    gap = normalise(image_means["luna25_chest"] - text_means["all_text"])
    projections = {name: image_vectors[(images.group == name).to_numpy()] @ gap for name in groups}
    projections.update({name: texts[(text_table.group == name).to_numpy()] @ gap for name in TEXT_GROUPS})
    text_projection = texts @ gap
    separation = pd.DataFrame([{"group": name, "modality": "text" if name in TEXT_GROUPS else "image", "min": float(values.min()), "median": float(np.median(values)), "max": float(values.max()),
                                "fraction_of_pairs_above_text": float((values[:, None] > text_projection[None]).mean()) if name not in TEXT_GROUPS else np.nan} for name, values in projections.items()])

    to_groups = pd.DataFrame({name: (texts @ image_vectors[(images.group == name).to_numpy()].T).mean(1) for name in groups})
    to_groups = pd.concat([text_table, to_groups], axis=1)
    return centroids, cosines, separation, to_groups, gap, projections


def concept_tables(images, image_vectors, vectors, gap):
    scores = image_vectors @ vectors["original"].T
    concepts, kinds = vectors["concepts"], vectors["groups"]
    groups = [name for name in IMAGE_GROUPS if (images.group == name).any()]
    chest = scores[(images.group == "luna25_chest").to_numpy()]
    rows = []
    for column, (concept, kind) in enumerate(zip(concepts, kinds)):
        for name in groups:
            values = scores[(images.group == name).to_numpy(), column]
            rows.append({"concept": concept, "concept_group": kind, "image_group": name, "n": len(values), "mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                         "standardised_difference": float((values.mean() - chest[:, column].mean()) / chest[:, column].std(ddof=1)),
                         "sd_ratio": float(values.std(ddof=1) / chest[:, column].std(ddof=1)) if len(values) > 1 else np.nan,
                         "auroc_luna25_chest_vs_group": auroc(chest[:, column], values) if name != "luna25_chest" else np.nan})
    by_group = pd.DataFrame(rows)
    anatomy = ["upper_lobe", "lower_lobe", "lung_apex", "lung_base", "mediastinum", "chest_wall", "pleura", "lung_nodule"]
    expectation = []
    for concept in anatomy:
        column = concepts.index(concept)
        values = {name: scores[(images.group == name).to_numpy(), column] for name in groups}
        row = {"concept": concept}
        for first, second in [("petwb_chest", "petwb_abdomen"), ("petwb_chest", "petwb_pelvis"), ("luna25_chest", "shuffled"), ("luna25_chest", "noise")]:
            if first in values and second in values and len(values[first]) and len(values[second]):
                row[f"auroc_{first}_vs_{second}"] = auroc(values[first], values[second])
        expectation.append(row)
    controls = [index for index, kind in enumerate(kinds) if kind == "control"]
    tested = [index for index, kind in enumerate(kinds) if kind != "control"]
    shared = []
    for name in groups:
        values = scores[(images.group == name).to_numpy()]
        if len(values) < 5:
            continue
        pca = PCA(1).fit(values)
        shared.append({"image_group": name, "n": len(values), "first_pc_variance_share": float(pca.explained_variance_ratio_[0]),
                       "spearman_mean_control_vs_mean_tested": float(spearmanr(values[:, controls].mean(1), values[:, tested].mean(1)).statistic),
                       "total_score_variance": float(values.var(0, ddof=1).sum())})
    negation = normalise(vectors["original"][controls].mean(0))
    direction_rows = [{"concept": concept, "concept_group": kind, "cos_with_mean_control_direction": float(normalise(vectors["original"][index]) @ negation),
                       "cos_with_gap_direction": float(normalise(vectors["original"][index]) @ gap), "direction_norm": float(np.linalg.norm(vectors["original"][index]))}
                      for index, (concept, kind) in enumerate(zip(concepts, kinds))]
    luna = image_vectors[(images.group == "luna25_chest").to_numpy()]
    negation_summary = {"cos_mean_control_direction_with_gap": float(negation @ gap),
                        "spearman_luna25_projection_gap_vs_mean_control_direction": float(spearmanr(luna @ gap, luna @ negation).statistic)}
    return scores, by_group, pd.DataFrame(expectation), pd.DataFrame(shared), pd.DataFrame(direction_rows), negation_summary


def paired_shuffle(smoke, vectors):
    output = run_root(smoke) / "encoded"
    rows = []
    for path in sorted(output.glob("members_*")):
        with h5py.File(path, "r") as handle:
            rows.append((handle["embedding"][:].astype(np.float64), handle["shuffled_embedding"][:].astype(np.float64)))
    original = np.concatenate([item[0] for item in rows]) @ vectors["original"].T
    shuffled = np.concatenate([item[1] for item in rows]) @ vectors["original"].T
    return pd.DataFrame([{"concept": concept, "concept_group": kind, "spearman_shuffled_vs_original": float(spearmanr(shuffled[:, column], original[:, column]).statistic) if len(original) > 2 else np.nan,
                          "n": len(original)} for column, (concept, kind) in enumerate(zip(vectors["concepts"], vectors["groups"]))])


def maps(images, image_vectors, vectors, output):
    import umap

    spec = configuration()["geometry"]["maps"]["umap"]
    points = np.concatenate([image_vectors, vectors["texts"]])
    labels = np.concatenate([images.group.to_numpy(dtype=str), vectors["text_table"].group.to_numpy(dtype=str)])
    reducer = umap.UMAP(n_neighbors=spec["n_neighbors"], min_dist=spec["min_dist"], metric=spec["metric"], n_components=spec["n_components"], random_state=spec["random_state"])
    embedded = reducer.fit_transform(points)
    pca = PCA(2).fit(points)
    principal = pca.transform(points)
    np.savez(output / "maps.npz", umap=embedded, pca=principal, labels=labels, pca_variance=pca.explained_variance_ratio_)
    return embedded, principal, labels, pca.explained_variance_ratio_


# Local CPU: step 1 of run 20261023_flexict_text with the modality means removed, and on shuffled windows.

def stored_calibration():
    directory = text_run.run_root() / "calibration"
    patients = pd.read_csv(directory / "patients.csv", dtype={"PatientID": str})
    with np.load(directory / "patients.npz") as saved:
        scores = saved["scores"]
        statistics = {key: saved[key] for key in saved.files if key not in ["scores", "identifiers", "concepts"]}
        assert (saved["identifiers"] == patients.identifier.to_numpy(dtype=str)).all()
    return patients, scores, statistics, pd.read_csv(directory / "tests.csv")


def member_embeddings(patients):
    lookups = {dataset: text_run.window_lookup(dataset) for dataset in ["luna25", "lidc"]}
    embeddings = np.full((len(patients), 1024), np.nan)
    batches = pd.Series([lookups[dataset][scan][0] for dataset, scan in zip(patients.dataset, patients.scan)], index=patients.index)
    for (dataset, name), rows in patients.groupby([patients.dataset, batches]):
        with h5py.File(text_run.output_directory(dataset, "encoded", False) / name, "r") as handle:
            stored = handle["embedding"][:]
            for row, scan in zip(rows.index, rows.scan):
                embeddings[row] = stored[lookups[dataset][scan][1]]
    assert np.isfinite(embeddings).all()
    return embeddings


def centred_token_statistics(patients, smoke):
    concepts = 44
    statistics = {name: np.full((len(patients), concepts), np.nan) for name in ["nodule_mean", "contrast_nodule_tokens", "within_token_laa", "within_token_haa", "within_height", "within_medial", "within_boundary", "contrast_metal_tokens"]}
    output = run_root(smoke) / "encoded"
    lookups = {dataset: text_run.window_lookup(dataset) for dataset in ["luna25", "lidc"]}
    for path in sorted(output.glob("members_*")):
        with h5py.File(path, "r") as encoded:
            dataset, name = encoded.attrs["dataset"], encoded.attrs["batch"]
            with h5py.File(text_run.output_directory(dataset, "encoded", False) / name, "r") as stored, h5py.File(text_run.output_directory(dataset, "geometry", False) / name, "r") as geometry:
                assert stored.attrs["source_sha256"] == geometry.attrs["source_sha256"], name
                window_scalars = pd.DataFrame({key: geometry[f"windows/{key}"][:] for key in geometry["windows"]})
                for position, (row, scan) in enumerate(zip(encoded["row"][:], encoded["scan"][:].astype(str))):
                    assert patients.scan.iloc[row] == scan
                    index = lookups[dataset][scan][1]
                    tokens = {key: geometry[f"tokens/{key}"][index] for key in geometry["tokens"]}
                    values, _ = text_run.token_statistics(encoded["local_centred"][position].astype(np.float32), tokens, window_scalars.iloc[index].to_dict())
                    for key, value in values.items():
                        statistics[key][row] = value
    return statistics


def shuffled_scores(patients, smoke, direction):
    scores = np.full((len(patients), direction.shape[0]), np.nan)
    for path in sorted((run_root(smoke) / "encoded").glob("members_*")):
        with h5py.File(path, "r") as handle:
            scores[handle["row"][:]] = handle["shuffled_embedding"][:].astype(np.float64) @ direction.T
    return scores


def verdicts(table, words, level=None):
    if level is not None:
        table = table[table.level == level]
    _, concepts = text_run.usability(table, words)
    return concepts


def step1(smoke, vectors, images, image_vectors, output):
    words = vectors["words"]
    patients, scores, statistics, primary_tests = stored_calibration()
    assert (patients.identifier.to_numpy() == text_run.patient_table().identifier.to_numpy()).all()
    embeddings = member_embeddings(patients)
    reproduced = embeddings @ vectors["original"].T
    assert np.abs(reproduced - scores).max() < 1e-5, np.abs(reproduced - scores).max()

    # analytic check: subtracting the modality means without re-normalising leaves every statistic unchanged
    mu_image = image_vectors[((images.group == "luna25_chest") & (images.split == "train")).to_numpy()].mean(0)
    mean_patch = []
    for path in sorted(text_run.output_directory("luna25", "encoded", False).glob("batch_*.h5")):
        with h5py.File(path, "r") as handle:
            mean_patch.append(handle["mean"][:][handle["official"][:]])
    from .models import published

    projection = torch.load(Path(published("flexict")["directory"]) / "ct_3d_vlm.pth", map_location="cpu", weights_only=True)["model"]["vlm_vision_projection.weight"].double().numpy()
    token_shift = np.concatenate(mean_patch).astype(np.float64).mean(0) @ projection[:, 864:].T @ vectors["original"].T
    shifted = dict(statistics, nodule_mean=statistics["nodule_mean"] - token_shift)
    analytic = text_run.evaluate(patients, scores - mu_image @ vectors["original"].T, shifted, words)
    merged = analytic.merge(primary_tests, on=["level", "test", "concept", "dataset", "split"], suffixes=("", "_primary"))
    assert len(merged) == len(primary_tests) == len(analytic)
    analytic_summary = {"max_abs_statistic_difference": float((merged.statistic - merged.statistic_primary).abs().max()), "max_abs_bar_difference": float((merged.control_bar - merged.control_bar_primary).abs().max()),
                        "verdicts_identical": bool((merged.passes == merged.passes_primary).all())}

    centred_scores = normalise(embeddings - mu_image) @ vectors["centred"].T
    centred_statistics = centred_token_statistics(patients, smoke)
    centred = text_run.evaluate(patients, centred_scores, centred_statistics, words)
    shuffled = text_run.evaluate(patients, shuffled_scores(patients, smoke, vectors["original"]), {key: np.full_like(value, np.nan) for key, value in statistics.items()}, words)
    shuffled = shuffled[shuffled.level == "scan"]
    tables = {"primary": primary_tests, "centred": centred, "shuffled": shuffled}
    for name, table in tables.items():
        table.to_csv(output / f"step1_tests_{name}.csv", index=False)
    usable = verdicts(primary_tests, words)[["concept", "group", "scan", "token"]].rename(columns={"scan": "scan_primary", "token": "token_primary"})
    usable = usable.merge(verdicts(centred, words)[["concept", "scan", "token"]].rename(columns={"scan": "scan_centred", "token": "token_centred"}), on="concept")
    usable = usable.merge(verdicts(shuffled, words, "scan")[["concept", "scan"]].rename(columns={"scan": "scan_shuffled"}), on="concept")
    usable.to_csv(output / "step1_usable.csv", index=False)
    test_level = []
    for name, table in tables.items():
        tests, _ = text_run.usability(table, words)
        test_level.append(tests.assign(variant=name))
    test_level = pd.concat(test_level, ignore_index=True)
    test_level.to_csv(output / "step1_test_verdicts.csv", index=False)
    summary = {"analytic_check": analytic_summary, "mu_image_windows": int(((images.group == "luna25_chest") & (images.split == "train")).sum()),
               "usable": {column: usable.loc[usable[column] == "usable", "concept"].tolist() for column in ["scan_primary", "scan_centred", "scan_shuffled", "token_primary", "token_centred"]},
               "tests_passed": {name: int(test_level[test_level.variant == name].passes.sum()) for name in tables}, "tests_total": {name: int((test_level.variant == name).sum()) for name in tables}}
    print(usable.to_string(index=False), flush=True)
    return summary


def analyse(smoke):
    output = run_root(smoke) / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    vectors = text_vectors()
    chest, chest_vectors = stored_chest()
    added, added_vectors = new_groups(smoke)
    images = pd.concat([chest, added], ignore_index=True)
    image_vectors = np.concatenate([chest_vectors, added_vectors])
    assert np.allclose(np.linalg.norm(image_vectors, axis=1), 1, atol=1e-4) and np.allclose(np.linalg.norm(vectors["texts"], axis=1), 1, atol=1e-4)
    images.to_csv(output / "images.csv", index=False)
    centroids, cosines, separation, to_groups, gap, projections = geometry_tables(images, image_vectors, vectors)
    scores, by_group, expectation, shared, directions, negation = concept_tables(images, image_vectors, vectors, gap)
    paired = paired_shuffle(smoke, vectors)
    for name, table in {"centroids": centroids, "cosines": cosines, "gap_projection": separation, "text_to_groups": to_groups, "concept_scores_by_group": by_group,
                        "anatomy_expectation": expectation, "shared_component": shared, "concept_directions": directions, "shuffled_vs_original": paired}.items():
        table.to_csv(output / f"{name}.csv", index=False)
    np.savez(output / "projections.npz", **{name: values for name, values in projections.items()})
    embedded, principal, labels, variance = maps(images, image_vectors, vectors, output)
    summary = {"groups": images.group.value_counts().to_dict(), "texts": vectors["text_table"].group.value_counts().to_dict(), "negation_direction": negation}
    summary["step1"] = step1(smoke, vectors, images, image_vectors, output)
    write_json(output / "summary.json", {**summary, "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)), "text_code_sha256": sha256(Path(text_run.__file__)), "created_at": timestamp(), "test_used": False})
    print(centroids[["group", "n", "mean_vector_norm", "cos_mean_all_text", "distance_to_all_text_mean", "distance_to_luna25_chest_mean"]].to_string(index=False), flush=True)
    print(separation.to_string(index=False), flush=True)


PUBLIC_TABLES = ["centroids", "cosines", "gap_projection", "text_to_groups", "concept_scores_by_group", "anatomy_expectation", "shared_component", "concept_directions",
                 "shuffled_vs_original", "step1_usable", "step1_test_verdicts", "step1_tests_primary", "step1_tests_centred", "step1_tests_shuffled"]


def export():
    import shutil

    spec = configuration()
    analysis = run_root(False) / "analysis"
    output = ROOT / "results" / spec["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    for name in PUBLIC_TABLES:
        shutil.copyfile(analysis / f"{name}.csv", output / f"{name}.csv")
    for path in sorted((analysis / "figures").iterdir()):
        shutil.copyfile(path, output / path.name)
    summary = read_json(analysis / "summary.json")
    petwb = read_json(petwb_root(False) / "inputs.json")
    write_json(output / "provenance.json", {"run_id": spec["run_id"], "config": "configs/flexict_modality_gap.json", "config_sha256": sha256(CONFIG), "code_sha256": sha256(Path(__file__)),
                                            "figures_code_sha256": sha256(Path(__file__).with_name("flexict_modality_gap_figures.py")), "text_run": spec["text_run"],
                                            "vocabulary_sha256": spec["vocabulary"]["sha256"], "groups": summary["groups"], "texts": summary["texts"],
                                            "petwb": {"cases": petwb["cases"], "windows": petwb["windows"], "pelvis_abdomen_overlap_mm": petwb["pelvis_abdomen_overlap_mm"],
                                                      "source": "FLARE-AutoMSC Dataset061_PETWB_Lung, snapshot ce5ea76cde8870805c37614d7ea9b08319b3575e, CC BY 4.0"},
                                            "step1": summary["step1"], "negation_direction": summary["negation_direction"], "test_used": False, "exported_at": timestamp()})
    print(sorted(path.name for path in output.iterdir()), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["petwb", "encode", "analyse", "figures", "export"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "petwb":
        petwb_prepare(args.workers, args.smoke)
    elif args.stage == "encode":
        encode(args.smoke)
    elif args.stage == "analyse":
        analyse(args.smoke)
    elif args.stage == "export":
        export()
    else:
        from .flexict_modality_gap_figures import figures

        figures(run_root(args.smoke) / "analysis")


if __name__ == "__main__":
    main()
