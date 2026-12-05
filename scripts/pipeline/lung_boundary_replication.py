import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from compare_tissue_channels import SEED as PRIOR_SEED, TISSUE, assets, digest, readout, write
from sclvmi.context import ROOT, context
from sclvmi.sae import SpatialDictionary
from sclvmi.sae_concepts import dictionaries, paths
from tissue_gap_20261129 import matched_pairs, partial


CONFIG = ROOT/"configs/lung_boundary_replication_20261203.json"
SITES = {"fmcib": "layer2", "vista": "stage2"}
SEED = 20261203
RUNS = Path(context()[0]["runs"])
PREPROCESSED = Path(context()[0]["preprocessed"])
OUT = RUNS/"20261203_lung_boundary_replication"
PRIOR = RUNS/"20261129_sae_tissue_gap_anatomical"
CHANNELS = RUNS/"20261129_sae_raw_channel_tissue"
LIDC = RUNS/"20261019_sae_lidc"


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def luna_members():
    frame = pd.read_csv(PRIOR/"members.csv", dtype={"identifier": str})
    assert frame.identifier.is_unique and frame.split.value_counts().to_dict() == {"train": 1264, "development": 422}
    return frame


def lidc_members():
    table = pd.read_csv(PREPROCESSED/"lidc/20261019_sae_lidc/members.csv", dtype={"PatientID": str})
    assert len(table) == 582 and table.PatientID.is_unique and table.identifier.is_unique
    rows = []
    for name in table.identifier:
        geometry = json.loads((LIDC/"cases/fmcib"/(name+".json")).read_text())
        assert geometry["identifier"] == name
        rows.append({"identifier": name, "volume_mm3": geometry["references"]["volume_mm3"], "hu_mean": geometry["references"]["hu_mean"]})
    frame = table[["identifier", "PatientID", "split", "malignancy", "contact_margin_0_4mm_outside_lung_fraction"]].merge(pd.DataFrame(rows), validate="one_to_one")
    frame = frame.rename(columns={"contact_margin_0_4mm_outside_lung_fraction": TISSUE, "split": "lidc_half"})
    assert np.isfinite(frame[["volume_mm3", "hu_mean", TISSUE]]).all().all() and frame.volume_mm3.min() > 0
    return frame


def stage_pairs():
    OUT.mkdir(parents=True, exist_ok=True)
    luna, lidc = luna_members(), lidc_members()
    train = luna[luna.split == "train"][["identifier", "split", "volume_mm3", "hu_mean", TISSUE]]
    combined = pd.concat([train, lidc.assign(split="development")[["identifier", "split", "volume_mm3", "hu_mean", TISSUE]]], ignore_index=True)
    pairs, match = matched_pairs(combined, TISSUE, True)
    assert set(pairs.to_numpy().flatten()) <= set(lidc.identifier)
    lidc.to_csv(OUT/"lidc_members.csv", index=False)
    pairs.rename(columns={"high": "in_lung", "low": "boundary"}).to_csv(OUT/"lidc_pairs.csv", index=False)
    rating = lidc.set_index("identifier").malignancy
    match["median_malignancy_rating"] = {"in_lung": float(rating[pairs.high].mean()), "boundary": float(rating[pairs.low].mean())}
    match["lidc_halves"] = lidc.set_index("identifier").lidc_half[pairs.to_numpy().flatten()].value_counts().to_dict()
    write(OUT/"lidc_pairs.json", {**match, "luna25_cutoff_source": "median nonzero training fraction of the LUNA25 members", "code_sha256": digest(Path(__file__)), "config_sha256": digest(CONFIG)})
    print("LIDC pairs", match["pairs"], "eligible in-lung/boundary", match["eligible_high_low"], "cutoffs", match["cutoffs"], flush=True)


def training_values(model):
    luna = luna_members()
    train = luna[luna.split == "train"].reset_index(drop=True)
    blocks, sums = [], []
    for start in range(0, len(train), 64):
        with np.load(CHANNELS/model/f"train_{start:04}.npz") as b:
            assert np.array_equal(b["identifiers"], train.identifier.iloc[start:start+64].to_numpy(dtype=str))
            blocks.append(b["values"])
            sums.append(b["global_sum"])
    return train, np.concatenate(blocks), np.sum(sums, axis=0)/len(train)


def sae_assets(model):
    weight, locations = assets(SimpleNamespace(model=model), SITES[model])
    assert digest(weight) == json.loads((CHANNELS/model/"inputs.json").read_text())["dictionary"], model
    return weight, locations, SpatialDictionary(weight)


def stage_dense(model):
    train, values, means = training_values(model)
    weight, _, dictionary = sae_assets(model)
    width = dictionary.weights["W_dec"].shape[0]
    raw, mean = values[:, width:].astype(np.float64), means[width:]
    covariates = np.column_stack([np.ones(len(train)), np.log(train.volume_mm3), train.hu_mean])
    q = np.linalg.qr(covariates)[0]
    residual = raw - q@(q.T@raw)
    y = train[TISSUE].to_numpy(np.float64)
    y = y - q@(q.T@y)
    sigma = residual.std(0)
    kept = sigma >= 1e-8
    z = residual[:, kept]/sigma[kept]
    folds = KFold(5, shuffle=True, random_state=SEED)
    ridge = RidgeCV(alphas=10**np.linspace(-2, 5, 71), cv=folds, scoring="r2").fit(z, y)
    beta = np.zeros(raw.shape[1])
    beta[kept] = ridge.coef_/sigma[kept]
    u = beta/np.linalg.norm(beta)
    predicted = np.zeros(len(y))
    for fit, held in folds.split(z):
        predicted[held] = RidgeCV(alphas=[ridge.alpha_]).fit(z[fit], y[fit]).predict(z[held])
    cv_r2 = 1 - np.square(y - predicted).sum()/np.square(y - y.mean()).sum()
    projection = raw@u
    cov = np.column_stack([np.log(train.volume_mm3), train.hu_mean])
    target = train[TISSUE].to_numpy()
    halves = np.array_split(np.random.default_rng(PRIOR_SEED).permutation(len(train)), 2)
    decoder = (dictionary.weights["W_dec"]*dictionary.scale).double().cpu().numpy()
    features = config()["components"][model]["sae_features"]
    record = {"model": model, "alpha": float(ridge.alpha_), "kept_channels": int(kept.sum()), "channels": int(raw.shape[1]), "cv_r2": float(cv_r2),
              "training_partial_spearman": float(partial(projection[:, None], target, cov)[0]),
              "training_half_partial_spearman": [float(partial(projection[h][:, None], target[h], cov[h])[0]) for h in halves],
              "cosine_with_decoder": {str(f): float(u@decoder[f]/np.linalg.norm(decoder[f])) for f in features},
              "mean_projection": float(mean@u), "dictionary_sha256": digest(weight), "code_sha256": digest(Path(__file__)), "config_sha256": digest(CONFIG)}
    np.savez(OUT/f"dense_{model}.npz", direction=u, mean=mean, kept=kept)
    write(OUT/f"dense_{model}.json", record)
    print(model, record, flush=True)


def load_case(cohort, model, name, locations):
    site = SITES[model]
    if cohort == "lidc":
        with np.load(LIDC/"cases"/model/(name+".npz")) as a:
            activation, distance, prob = a[site], a[site+"_distance"], None
    else:
        activation_dir, distance_dir = locations
        with np.load(activation_dir/(name+".npz")) as a, np.load(distance_dir/(name+".npz")) as b:
            activation, distance, prob = a[site], b[site+"_distance"], float(a["probability"][0])
    x = torch.as_tensor(activation, device="cuda", dtype=torch.float32)
    mask = torch.as_tensor(distance.reshape(-1) <= 4, device="cuda")
    assert mask.any()
    return x.flatten(1).T.contiguous(), mask, tuple(x.shape), prob


def rms(delta):
    return delta.square().sum(-1).mean(-1).sqrt()


def random_ids(model, dictionary):
    if model == "fmcib":
        report = json.loads((RUNS/"20261129_sae_tissue_gap/dose_control/anatomical.json").read_text())
        return report["control_feature_decoder_ids"]
    entry = dictionaries(paths()[2], model, SITES[model], 2025)[0]
    with np.load(paths()[2]/"stability"/entry["stability_group"]/"features.npz") as s:
        pool = np.flatnonzero(s["reappearance"][0] >= 6)
    pool = pool[~np.isin(pool, config()["components"][model]["sae_features"])]
    return np.random.default_rng(SEED).choice(pool, 32, replace=False).tolist()


def edits(model, x, dictionary, dense, controls):
    component = config()["components"][model]
    features, channel, primary = component["sae_features"], component["raw_channel"], component["primary_feature"]
    decoder = dictionary.weights["W_dec"]*dictionary.scale
    codes = dictionary.encode(x)
    u = torch.as_tensor(dense["direction"], device="cuda", dtype=torch.float32)
    m = torch.as_tensor(dense["mean"], device="cuda", dtype=torch.float32)
    named = {}
    for f in features:
        named[f"sae_zero_{f}"] = codes[:, f, None]*decoder[f]
    raw = torch.zeros_like(x)
    raw[:, channel] = x[:, channel]
    named["raw_zero"] = raw
    p = x@u
    named["dense_mean"] = (p - m@u)[:, None]*u
    named["dense_zero"] = p[:, None]*u
    e = decoder[primary]/decoder[primary].norm()
    named["decoder_mean"] = (x@e - m@e)[:, None]*e
    norms = {key: rms(delta).item() for key, delta in named.items()}
    sae = named[f"sae_zero_{primary}"]
    for other in ("raw_zero", "dense_mean"):
        a, b = norms[f"sae_zero_{primary}"], norms[other]
        target = min(a, b)
        scaled = (sae*(target/a if a else 0.), named[other]*(target/b if b else 0.))
        realised = torch.stack([rms(d) for d in scaled])
        assert torch.allclose(realised, torch.full_like(realised, target), rtol=2e-5, atol=1e-6), (realised, target)
        named[f"equal_{other}_sae"], named[f"equal_{other}_other"] = scaled
    unit = decoder[primary].norm()
    for k in controls:
        named[f"random_{k}"] = codes[:, primary, None]*(decoder[k]*(unit/decoder[k].norm()))
    roi = {f"sae_{f}": codes[:, f] for f in features} | {"raw": x[:, channel], "dense": p}
    return named, norms, roi


@torch.inference_mode()
def stage_score(model, cohort, smoke):
    settings = config()
    weight, locations, dictionary = sae_assets(model)
    forward, _ = readout(model, SITES[model], locations)
    dense = dict(np.load(OUT/f"dense_{model}.npz"))
    controls = random_ids(model, dictionary)
    if cohort == "lidc":
        pairs = pd.read_csv(OUT/"lidc_pairs.csv").to_numpy(dtype=str)
    else:
        with np.load(PRIOR/model/"pairs.npz") as prior:
            pairs = prior["identifiers"].astype(str)
    if smoke:
        pairs = pairs[:3]
    dest = OUT/(f"{model}_{cohort}"+("_smoke" if smoke else ""))
    (dest/"patients").mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((digest(Path(__file__))+digest(CONFIG)+digest(weight)+digest(OUT/f"dense_{model}.npz")).encode()).hexdigest()[:12]
    names, started = pairs.reshape(-1), time.monotonic()
    for i, name in enumerate(names, 1):
        path = dest/"patients"/f"{key}_{name}.npz"
        if not path.exists():
            x, mask, shape, prob = load_case(cohort, model, name, locations)
            named, norms, roi = edits(model, x, dictionary, dense, controls)
            keys = list(named)
            logits = [forward(x[None], shape).flatten()]
            stack = torch.stack([x - named[k] for k in keys])
            for chunk in stack.split(8):
                logits.append(forward(chunk, shape).flatten())
            logits = torch.cat(logits).double().cpu().numpy()
            assert np.isfinite(logits).all(), name
            error = abs(float(expit(logits[0])) - prob) if prob is not None else float("nan")
            assert prob is None or error <= 5e-3, (name, error)
            temporary = path.with_suffix(".partial.npz")
            np.savez(temporary, keys=np.asarray(["baseline", *keys]), logits=logits, norms=np.asarray([norms[k] for k in norms]), norm_keys=np.asarray(list(norms)),
                     roi=np.asarray([v[mask].mean().item() for v in roi.values()]), roi_keys=np.asarray(list(roi)), probability_error=error)
            temporary.replace(path)
        if i % 20 == 0 or i == len(names):
            print(model, cohort, i, "/", len(names), "patients,", round(time.monotonic()-started), "s", flush=True)
    records = [dict(np.load(dest/"patients"/f"{key}_{n}.npz")) for n in names]
    order = records[0]["keys"]
    assert all(np.array_equal(r["keys"], order) for r in records)
    logits = np.stack([r["logits"] for r in records]).reshape(len(pairs), 2, -1)
    differences = logits[:, 0] - logits[:, 1]
    checks = {}
    if cohort == "development":
        with np.load(PRIOR/model/"pairs.npz") as prior:
            saved = prior["paired_differences"]
            columns = list(prior["features"])
        checks["baseline_replay"] = float(np.abs(differences[:, 0] - saved[:len(pairs), 0]).max())
        assert checks["baseline_replay"] < 5e-4, checks
        primary = settings["components"][model]["primary_feature"]
        if primary in columns:
            column = 1 + columns.index(primary)
            checks["sae_zero_replay"] = float(np.abs(differences[:, list(order).index(f"sae_zero_{primary}")] - saved[:len(pairs), column]).max())
            assert checks["sae_zero_replay"] < 5e-4, checks
        with np.load(CHANNELS/model/"paired.npz") as channel:
            assert np.array_equal(channel["identifiers"][:len(pairs)], pairs)
            outputs = channel["outputs"][:len(pairs)]
        checks["raw_zero_replay"] = float(np.abs(differences[:, list(order).index("raw_zero")] - (outputs[:, 0, 2] - outputs[:, 1, 2])).max())
        assert checks["raw_zero_replay"] < 5e-3, checks
        checks["max_probability_error"] = float(max(r["probability_error"] for r in records))
    np.savez_compressed(dest/"paired.npz", identifiers=pairs, keys=order, logits=logits,
                        norms=np.stack([r["norms"] for r in records]).reshape(len(pairs), 2, -1), norm_keys=records[0]["norm_keys"],
                        roi=np.stack([r["roi"] for r in records]).reshape(len(pairs), 2, -1), roi_keys=records[0]["roi_keys"])
    write(dest/"scoring.json", {"model": model, "cohort": cohort, "pairs": len(pairs), "smoke": smoke, "random_direction_ids": controls, "checks": checks,
                                "dictionary_sha256": digest(weight), "dense_sha256": digest(OUT/f"dense_{model}.npz"), "code_sha256": digest(Path(__file__)),
                                "config_sha256": digest(CONFIG), "seconds": time.monotonic()-started, "test_used": False,
                                "environment": [platform.node(), platform.python_version(), torch.__version__, np.__version__, scipy.__version__, sklearn.__version__, torch.cuda.get_device_name(0)]})


def interval(values):
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def stage_analyze(model, cohort, smoke):
    settings = config()
    dest = OUT/(f"{model}_{cohort}"+("_smoke" if smoke else ""))
    saved = np.load(dest/"paired.npz")
    keys = list(saved["keys"])
    d = saved["logits"][:, 0] - saved["logits"][:, 1]
    draws = np.random.default_rng(SEED).integers(len(d), size=(settings["bootstrap"], len(d)))
    component = settings["components"][model]
    primary = component["primary_feature"]
    randoms = [i for i, k in enumerate(keys) if k.startswith("random_")]

    def measures(mean):
        base = np.abs(mean[..., 0])
        shrink = {k: base - np.abs(mean[..., i]) for i, k in enumerate(keys) if i}
        out = {"baseline_gap": mean[..., 0], **{f"shrink_{k}": v for k, v in shrink.items() if not k.startswith("random_")}}
        out["random_median_shrink"] = np.median(np.stack([shrink[keys[i]] for i in randoms], -1), -1)
        out["random_excess"] = shrink[f"sae_zero_{primary}"] - out["random_median_shrink"]
        out["equal_sae_minus_raw"] = shrink["equal_raw_zero_sae"] - shrink["equal_raw_zero_other"]
        out["equal_sae_minus_dense"] = shrink["equal_dense_mean_sae"] - shrink["equal_dense_mean_other"]
        out["sae_minus_raw_full"] = shrink[f"sae_zero_{primary}"] - shrink["raw_zero"]
        out["sae_minus_dense_full"] = shrink[f"sae_zero_{primary}"] - shrink["dense_mean"]
        return out

    point = measures(d.mean(0))
    boot = measures(d[draws].mean(1))
    stats = {k: {"value": float(v), "ci95": interval(boot[k])} for k, v in point.items()}
    roi = saved["roi"]
    ordering = {}
    for i, k in enumerate(saved["roi_keys"]):
        diff = roi[:, 1, i] - roi[:, 0, i]
        ordering[str(k)] = {"boundary_higher": float(((diff > 0) + .5*(diff == 0)).mean()), "boundary_lower": float(((diff < 0) + .5*(diff == 0)).mean())}
    norms = dict(zip(saved["norm_keys"], saved["norms"].mean((0, 1)).tolist()))
    result = {"model": model, "cohort": cohort, "pairs": len(d), "primary_feature": primary, "stats": stats,
              "relative_shrinkage_primary": float(point[f"shrink_sae_zero_{primary}"]/abs(point["baseline_gap"])),
              "roi_ordering": ordering, "mean_edit_rms": norms, "smoke": smoke, "seed": SEED, "test_used": False}
    if cohort == "lidc":
        pairs = saved["identifiers"]
        rating = pd.read_csv(OUT/"lidc_members.csv").set_index("identifier").malignancy
        rd = rating[pairs[:, 0]].to_numpy() - rating[pairs[:, 1]].to_numpy()
        index = keys.index(f"sae_zero_{primary}")
        result["rating_context"] = {"mean_rating_in_lung": float(rating[pairs[:, 0]].mean()), "mean_rating_boundary": float(rating[pairs[:, 1]].mean()),
                                    "rating_difference": {"value": float(rd.mean()), "ci95": interval(rd[draws].mean(1))},
                                    "spearman_score_vs_rating_difference_baseline": float(spearmanr(d[:, 0], rd).statistic),
                                    "spearman_score_vs_rating_difference_after_removal": float(spearmanr(d[:, index], rd).statistic)}
        if not smoke:
            endpoints = {"P1": stats["baseline_gap"]["ci95"][0] > 0, "P2": stats[f"shrink_sae_zero_{primary}"]["ci95"][0] > 0,
                         "P3": stats["equal_sae_minus_raw"]["ci95"][0] > 0, "P4": stats["random_excess"]["ci95"][0] > 0}
            result["endpoints"] = endpoints
            if len(d) < 20 or not endpoints["P1"]:
                result["verdict"] = "not_testable"
            elif all(endpoints.values()):
                result["verdict"] = "replication_holds"
            elif not (endpoints["P2"] and endpoints["P3"]):
                result["verdict"] = "replication_fails"
            else:
                result["verdict"] = "partial"
    write(dest/"analysis.json", result)
    print(model, cohort, json.dumps({k: stats[k] for k in ["baseline_gap", f"shrink_sae_zero_{primary}", "shrink_raw_zero", "shrink_dense_mean", "equal_sae_minus_raw", "equal_sae_minus_dense", "random_excess"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["pairs", "dense", "score", "analyze"])
    parser.add_argument("--model", choices=SITES)
    parser.add_argument("--cohort", choices=["development", "lidc"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == "pairs":
        stage_pairs()
    elif args.stage == "dense":
        stage_dense(args.model)
    elif args.stage == "score":
        stage_score(args.model, args.cohort, args.smoke)
    else:
        stage_analyze(args.model, args.cohort, args.smoke)
