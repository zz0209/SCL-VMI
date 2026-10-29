import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control, rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .sae import SpatialDictionary
from .sae_interp_candidates import correlate, p_values, partial, ranks
from .sae_interp_profiles import load_case, profile_members


CONFIG_PATH = ROOT / "configs/sae_label_location.json"
ENCODERS = ["trained", "random"]
CATEGORIES = ["nodule_only", "both", "far_only", "rare"]
FEATURE_SETS = ["sae_all", "sae_stable", "random_all", "random_stable", "raw_trained", "raw_random", "sae_all_measurements"]
REFERENCES = ["log_volume", "volume_measurements"]


def setup(config_path, smoke):
    config = read_json(config_path)
    storage, _, _ = context()
    runs = Path(storage["runs"])
    root = runs / config["inputs"]["campaign"]
    previous = Path(storage["activations"]) / config["inputs"]["previous_suite"]
    output = runs / (config["run_id"] + (f"_smoke{smoke}" if smoke else ""))
    members = profile_members(root)
    if smoke:
        members = members.groupby("split", sort=False).head(smoke).reset_index(drop=True)
    references = pd.read_csv(root / "nodule_references.csv", dtype={"PatientID": str}).set_index("identifier").loc[members.identifier].reset_index()
    return config, runs, root, previous, output, members, references


@torch.inference_mode()
def summaries(dataset, rules, runs, root, previous, members):
    dictionaries = {}
    for encoder in ENCODERS:
        path = runs / dataset[encoder]["dictionary"]
        assert sha256(path) == dataset[encoder]["dictionary_sha256"], path
        dictionaries[encoder] = SpatialDictionary(path)
    near_mm = rules["case_value"]["near_mm"]
    regions = rules["location"]["regions"]
    count = len(members)
    arrays = {name: np.zeros(count, dtype=np.int32) for name in ["valid_positions", "near_positions", "nodule_positions", "far_positions"]}
    for encoder, dictionary in dictionaries.items():
        channels, features = dictionary.weights["W_enc"].shape
        arrays[f"{encoder}_case"] = np.zeros((count, features), dtype=np.float32)
        arrays[f"{encoder}_raw"] = np.zeros((count, channels), dtype=np.float32)
        arrays[f"{encoder}_nodule_frequency"] = np.full((count, features), np.nan, dtype=np.float32)
        arrays[f"{encoder}_far_frequency"] = np.full((count, features), np.nan, dtype=np.float32)
        arrays[f"{encoder}_active_per_position"] = np.zeros(count, dtype=np.float64)
    started = time.monotonic()
    for index, row in enumerate(members.itertuples()):
        trained, random, distance, _, valid = load_case(root, previous, dataset["model"], dataset["site"], row.identifier)
        flat_valid = valid.reshape(-1)
        flat_distance = distance.reshape(-1)[flat_valid]
        assert len(flat_distance) > 0, row.identifier
        near = flat_distance <= near_mm
        masks = {"nodule": flat_distance < regions["nodule_below_mm"], "far": flat_distance >= regions["far_from_mm"]}
        arrays["valid_positions"][index] = len(flat_distance)
        arrays["near_positions"][index] = near.sum()
        for region, mask in masks.items():
            arrays[f"{region}_positions"][index] = mask.sum()
        raw_positions = torch.from_numpy(near if near.any() else flat_distance == flat_distance.min()).cuda()
        near_torch = torch.from_numpy(near).cuda()
        for encoder, values in [("trained", trained), ("random", random)]:
            tokens = torch.from_numpy(values.reshape(values.shape[0], -1).T[flat_valid]).cuda()
            activations = dictionaries[encoder].encode(tokens)
            active = (activations > 0).float()
            arrays[f"{encoder}_raw"][index] = tokens[raw_positions].amax(0).cpu().numpy()
            if near.any():
                arrays[f"{encoder}_case"][index] = activations[near_torch].amax(0).cpu().numpy()
            for region, mask in masks.items():
                if mask.any():
                    arrays[f"{encoder}_{region}_frequency"][index] = active[torch.from_numpy(mask).cuda()].mean(0).cpu().numpy()
            arrays[f"{encoder}_active_per_position"][index] = active.sum(1).mean().item()
        if (index + 1) % 100 == 0 or index + 1 == count:
            elapsed = time.monotonic() - started
            rate = (index + 1) / elapsed
            print(f"{dataset['name']} summaries {index + 1}/{count} patients, {elapsed:.0f} s, {rate:.1f} patients/s, about {(count - index - 1) / rate:.0f} s left", flush=True)
    return arrays


def stability(spec, runs, rules):
    with np.load(runs / spec["stability"]) as saved:
        seeds = [int(seed) for seed in saved["seeds"]]
        position = seeds.index(spec["seed"])
        live = saved["development_live"][position]
        reappearance = saved["reappearance"][position].astype(int)
    return live, reappearance, live & (reappearance >= rules["stable"]["minimum_reappearance"])


def spearman(values, labels):
    ranked = ranks(values)
    target = ranks(labels.astype(np.float64))
    return correlate(ranked - ranked.mean(0), (target - target.mean())[:, None])[:, 0]


def auroc_matrix(scores, labels):
    ranked = rankdata(scores, axis=0)
    positive = labels == 1
    count = positive.sum()
    return (ranked[positive].sum(0) - count * (count + 1) / 2) / (count * (len(labels) - count))


def confirm(train_values, development_values, stable, threshold, rate, count, covariates):
    selected = stable & (np.nan_to_num(np.abs(train_values), nan=-1.0) >= threshold)
    p = p_values(development_values, count, covariates)
    q = np.full(len(selected), np.nan)
    if selected.any():
        # A feature without confirmation variance has no evidence and enters the correction with p = 1.
        q[selected] = false_discovery_control(np.nan_to_num(p[selected], nan=1.0))
    confirmed = selected & (np.sign(development_values) == np.sign(train_values)) & (np.nan_to_num(q, nan=1.0) < rate)
    return selected, p, q, confirmed


def random_threshold(values, percentile):
    return float(np.percentile(np.abs(values[np.isfinite(values)]), percentile))


def categorize(nodule, far, bar, ratio):
    nodule_on, far_on = nodule >= bar, far >= bar
    result = np.full(len(nodule), "rare", dtype=object)
    result[nodule_on & far_on] = "both"
    result[nodule_on & (~far_on | (nodule >= ratio * far))] = "nodule_only"
    result[far_on & (~nodule_on | (far >= ratio * nodule))] = "far_only"
    return result


def l1_pipeline(c):
    return make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", solver="liblinear", C=c, max_iter=20000))


def fold_auroc(x, labels, fit_index, score_index, c):
    model = l1_pipeline(c).fit(x[fit_index], labels[fit_index])
    return auroc_matrix(model.decision_function(x[score_index])[:, None], labels[score_index])[0]


def l1_model(matrix, labels, train, development, settings, jobs, c=None):
    keep = matrix[train].std(0) > 0
    x_train, x_development, y_train = matrix[train][:, keep], matrix[development][:, keep], labels[train]
    curve = None
    if c is None:
        folds = list(StratifiedKFold(settings["folds"], shuffle=True, random_state=settings["fold_seed"]).split(x_train, y_train))
        tasks = [(c_value, fit_index, score_index) for c_value in settings["c_grid"] for fit_index, score_index in folds]
        values = Parallel(n_jobs=jobs)(delayed(fold_auroc)(x_train, y_train, fit_index, score_index, c_value) for c_value, fit_index, score_index in tasks)
        curve = np.asarray(values).reshape(len(settings["c_grid"]), len(folds)).mean(1)
        c = settings["c_grid"][int(np.argmax(curve))]
    model = l1_pipeline(c).fit(x_train, y_train)
    coefficients = np.zeros(matrix.shape[1])
    coefficients[keep] = model[-1].coef_[0]
    return {"scores": model.decision_function(x_development), "coefficients": coefficients, "c": float(c), "curve": None if curve is None else curve.tolist(),
            "columns": int(keep.sum()), "nonzero": int((coefficients != 0).sum())}


def reference_scores(matrix, labels, train, development):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(matrix[train], labels[train]).decision_function(matrix[development])


def embedding(x, fit_rows, settings):
    quantile = QuantileTransformer(n_quantiles=min(1000, len(fit_rows)), output_distribution="normal").fit(x[fit_rows])
    transformed = quantile.transform(x[fit_rows])
    pca = PCA(n_components=min(settings["pca_components"], transformed.shape[1], len(fit_rows)), svd_solver="full").fit(transformed)
    return lambda rows: pca.transform(quantile.transform(x[rows]))


def knn_scores(coordinates_fit, labels_fit, coordinates_query, ks):
    neighbours = NearestNeighbors(n_neighbors=max(ks)).fit(coordinates_fit).kneighbors(coordinates_query, return_distance=False)
    return {k: labels_fit[neighbours[:, :k]].mean(1) for k in ks}


def knn_space(matrix, labels, train, development, settings):
    keep = matrix[train].std(0) > 0
    x = matrix[:, keep]
    train_rows, development_rows = np.flatnonzero(train), np.flatnonzero(development)
    folds = list(StratifiedKFold(settings["logistic_folds"], shuffle=True, random_state=settings["fold_seed"]).split(train_rows, labels[train_rows]))
    ks = [k for k in settings["k_grid"] if k <= min(len(fit_index) for fit_index, _ in folds)]
    totals = {k: [] for k in ks}
    for fit_index, score_index in folds:
        fit_rows, score_rows = train_rows[fit_index], train_rows[score_index]
        project = embedding(x, fit_rows, settings)
        scores = knn_scores(project(fit_rows), labels[fit_rows], project(score_rows), ks)
        for k in ks:
            totals[k].append(auroc_matrix(scores[k][:, None], labels[score_rows])[0])
    curve = {k: float(np.mean(values)) for k, values in totals.items()}
    best = max(ks, key=lambda k: (curve[k], -k))
    project = embedding(x, train_rows, settings)
    coordinates = project(np.arange(len(labels)))
    scores = knn_scores(coordinates[train_rows], labels[train_rows], coordinates[development_rows], [best])[best]
    return {"scores": scores, "k": int(best), "curve": curve, "columns": int(keep.sum()), "coordinates": coordinates}


def bootstrap_samples(target, count, seed):
    generator = np.random.default_rng(seed)
    samples = [generator.integers(0, len(target), len(target)) for _ in range(count)]
    return [sample for sample in samples if target[sample].min() != target[sample].max()]


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def model_table(scores, target, samples, references):
    names = list(scores)
    matrix = np.column_stack([scores[name] for name in names])
    point = auroc_matrix(matrix, target)
    draws = np.stack([auroc_matrix(matrix[sample], target[sample]) for sample in samples])
    rows = []
    for index, name in enumerate(names):
        row = {"model": name, "auroc": float(point[index]), "auroc_low": interval(draws[:, index])[0], "auroc_high": interval(draws[:, index])[1]}
        for reference in references:
            other = names.index(reference)
            row[f"delta_{reference}"] = float(point[index] - point[other])
            row[f"delta_{reference}_low"], row[f"delta_{reference}_high"] = interval(draws[:, index] - draws[:, other])
        rows.append(row)
    return pd.DataFrame(rows), draws, names


def feature_frame(encoder, arrays, stable_info, labels, train, development, size, settings, thresholds):
    rules = settings["rules"]
    live, reappearance, stable = stable_info
    values = arrays[f"{encoder}_case"].astype(np.float64)
    frame = pd.DataFrame({"feature": np.arange(values.shape[1]), "live": live, "reappearance": reappearance, "stable": stable})
    frame["case_active_train"] = (values[train] > 0).mean(0)
    frame["rho_train"] = spearman(values[train], labels[train])
    frame["rho_development"] = spearman(values[development], labels[development])
    frame["auroc_train"] = auroc_matrix(values[train], labels[train])
    frame["auroc_development"] = auroc_matrix(values[development], labels[development])
    rate = rules["label_association"]["false_discovery_rate"]
    selected, p, q, confirmed = confirm(frame.rho_train.to_numpy(), frame.rho_development.to_numpy(), stable, thresholds["unadjusted"], rate, development.sum(), 0)
    frame["selected"], frame["p_development"], frame["q_development"], frame["confirmed"] = selected, p, q, confirmed
    frame["partial_train"] = partial(values[train], labels[train], size[train, None])
    frame["partial_development"] = partial(values[development], labels[development], size[development, None])
    selected, p, q, confirmed = confirm(frame.partial_train.to_numpy(), frame.partial_development.to_numpy(), stable, thresholds["size_adjusted"], rate, development.sum(), 1)
    frame["adjusted_selected"], frame["adjusted_p_development"], frame["adjusted_q_development"], frame["adjusted_confirmed"] = selected, p, q, confirmed
    location = rules["location"]
    bar = location["bar_multiplier"] * thresholds["bar"][encoder]
    for split, rows, suffix in [("train", train, ""), ("development", development, "_development")]:
        nodule = np.nanmean(arrays[f"{encoder}_nodule_frequency"][rows], 0)
        far = np.nanmean(arrays[f"{encoder}_far_frequency"][rows], 0)
        frame[f"nodule_frequency{suffix}"], frame[f"far_frequency{suffix}"] = nodule, far
        frame[f"category{suffix}"] = categorize(nodule, far, bar, location["ratio"])
    frame["nodule_far_ratio"] = np.divide(frame.nodule_frequency.to_numpy(), frame.far_frequency.to_numpy(), out=np.full(len(frame), np.inf), where=frame.far_frequency.to_numpy() > 0)
    return frame


def related(values, train, feature):
    ranked = ranks(values[train].astype(np.float64))
    centered = ranked - ranked.mean(0)
    return correlate(centered, centered[:, [feature]])[:, 0]


def representative_check(feature, frame, values, train, development, labels, settings, models, samples, jobs):
    check = settings["rules"]["combined"]["representative_check"]
    stable = frame.stable.to_numpy()
    correlation = related(values, train, feature)
    others = np.arange(len(frame)) != feature
    stable_rows = frame[frame.stable]

    def rank_of(column, rows=stable_rows):
        order = rows[column].abs().rank(ascending=False, method="min")
        return int(order.loc[feature]) if feature in order.index else None

    coefficient_frame = pd.DataFrame({"all": models["sae_all"]["coefficients"], "stable": models["sae_stable"]["coefficients"]})
    group = (correlation >= check["related_correlation"]) | ~others
    matrix = np.log1p(values)
    target = labels[development]
    full = models["sae_all"]
    ablations = {}
    for name, removed in [("without_feature", ~others), ("without_related", group)]:
        keep = ~removed
        refit = l1_model(matrix[:, keep], labels, train, development, settings["rules"]["logistic"], jobs, c=full["c"])
        point = auroc_matrix(np.column_stack([refit["scores"], full["scores"]]), target)
        draws = np.stack([auroc_matrix(np.column_stack([refit["scores"], full["scores"]])[sample], target[sample]) for sample in samples])
        low, high = interval(draws[:, 0] - draws[:, 1])
        ablations[name] = {"removed": int(removed.sum()), "auroc": float(point[0]), "delta": float(point[0] - point[1]), "delta_low": low, "delta_high": high}
    related_stable = stable & others & (correlation >= check["related_correlation"])
    family_stable = stable & others & (correlation >= check["family_correlation"])
    listing = frame.loc[related_stable, ["feature", "reappearance", "category", "rho_train", "rho_development", "confirmed", "partial_train", "adjusted_confirmed"]].assign(correlation=correlation[related_stable])
    summary = {
        "feature": int(feature), "stable": bool(stable[feature]), "category": frame.category[feature], "category_development": frame.category_development[feature],
        "nodule_frequency": float(frame.nodule_frequency[feature]), "far_frequency": float(frame.far_frequency[feature]),
        "rho_train": float(frame.rho_train[feature]), "rho_development": float(frame.rho_development[feature]), "auroc_development": float(frame.auroc_development[feature]),
        "confirmed": bool(frame.confirmed[feature]), "adjusted_confirmed": bool(frame.adjusted_confirmed[feature]),
        "rank_unadjusted": rank_of("rho_train"), "rank_size_adjusted": rank_of("partial_train"),
        "rank_coefficient_all": int(coefficient_frame["all"].abs().rank(ascending=False, method="min")[feature]) if coefficient_frame["all"][feature] != 0 else None,
        "rank_coefficient_stable": int(coefficient_frame.loc[stable, "stable"].abs().rank(ascending=False, method="min")[feature]) if coefficient_frame["stable"][feature] != 0 else None,
        "coefficient_all": float(coefficient_frame["all"][feature]), "coefficient_stable": float(coefficient_frame["stable"][feature]),
        "stable_related": int(related_stable.sum()), "stable_family": int(family_stable.sum()), "stable_features": int(stable.sum()),
        "related_categories": {category: int((frame.category[related_stable] == category).sum()) for category in CATEGORIES},
        "related_confirmed": int(frame.confirmed[related_stable].sum()), "related_adjusted_confirmed": int(frame.adjusted_confirmed[related_stable].sum()),
        "stable_confirmed_nodule_only": int((frame.stable & frame.confirmed & (frame.category == "nodule_only")).sum()),
        "related_confirmed_nodule_only": int((related_stable & frame.confirmed & (frame.category == "nodule_only")).sum()),
        "stable_correlation_quantiles": np.nanpercentile(correlation[stable & others], [50, 90, 99]).tolist(),
        "ablations": ablations,
    }
    return summary, listing.sort_values("correlation", ascending=False)


def analyse(dataset, settings, output, members, references, jobs, smoke):
    rules = settings["rules"]
    runs = Path(context()[0]["runs"])
    destination = output / dataset["name"]
    with np.load(destination / "arrays.npz") as saved:
        arrays = {key: saved[key] for key in saved.files}
    identity = read_json(destination / "arrays.json")
    assert identity["members"] == members.identifier.tolist()
    labels = members.label.to_numpy()
    train = (members.split == rules["splits"]["selection"]).to_numpy()
    development = (members.split == rules["splits"]["confirmation"]).to_numpy()
    assert (train | development).all() and not (train & development).any()
    size = np.log(references.volume_mm3.to_numpy())
    measurements = np.column_stack([size, references[rules["logistic"]["measurements"]].to_numpy()])
    stable_info = {encoder: stability(dataset[encoder], runs, rules) for encoder in ENCODERS}
    checks = {"no_case_position": int((arrays["near_positions"] == 0).sum()), "no_nodule_position": int((arrays["nodule_positions"] == 0).sum()), "no_far_position": int((arrays["far_positions"] == 0).sum())}
    if dataset.get("stored_case_values"):
        stored = runs / dataset["stored_case_values"]
        stored_identity = read_json(stored / "summaries.json")
        assert stored_identity["near_mm"] == rules["case_value"]["near_mm"]
        position = pd.Series(np.arange(len(stored_identity["members"])), index=stored_identity["members"]).loc[members.identifier].to_numpy()
        with np.load(stored / "summaries.npz") as saved:
            for encoder in ENCODERS:
                assert stored_identity[encoder]["dictionary_sha256"] == dataset[encoder]["dictionary_sha256"], encoder
                difference = float(np.abs(saved[encoder][position] - arrays[f"{encoder}_case"]).max())
                assert difference < 1e-4, (dataset["name"], encoder, difference)
                checks[f"{encoder}_case_value_maximum_difference"] = difference
    if dataset.get("stored_profiles") and not smoke:
        with np.load(runs / dataset["stored_profiles"]) as saved:
            for encoder in ENCODERS:
                recomputed = partial(arrays[f"{encoder}_case"][train].astype(np.float64), labels[train], size[train, None])
                stored = saved[f"{encoder}_{dataset[encoder]['seed']}_partial_train"]
                finite = np.isfinite(recomputed)
                difference = float(np.abs(recomputed[finite] - stored[finite]).max())
                assert difference < 1e-4, (dataset["name"], encoder, difference)
                checks[f"{encoder}_partial_maximum_difference"] = difference
    percentile = rules["label_association"]["random_percentile"]
    random_values = arrays["random_case"].astype(np.float64)
    thresholds = {
        "unadjusted": random_threshold(spearman(random_values[train], labels[train]), percentile),
        "size_adjusted": random_threshold(partial(random_values[train], labels[train], size[train, None]), percentile),
        "bar": {encoder: float(arrays[f"{encoder}_active_per_position"][train].mean() / arrays[f"{encoder}_case"].shape[1]) for encoder in ENCODERS},
    }
    frames = {encoder: feature_frame(encoder, arrays, stable_info[encoder], labels, train, development, size, settings, thresholds) for encoder in ENCODERS}
    print(dataset["name"], "label and location tables done", flush=True)
    matrices = {
        "sae_all": np.log1p(arrays["trained_case"].astype(np.float64)), "sae_stable": np.log1p(arrays["trained_case"][:, stable_info["trained"][2]].astype(np.float64)),
        "random_all": np.log1p(arrays["random_case"].astype(np.float64)), "random_stable": np.log1p(arrays["random_case"][:, stable_info["random"][2]].astype(np.float64)),
        "raw_trained": arrays["trained_raw"].astype(np.float64), "raw_random": arrays["random_raw"].astype(np.float64),
    }
    matrices["sae_all_measurements"] = np.column_stack([matrices["sae_all"], measurements])
    logistic = rules["logistic"]
    models = {}
    for name in FEATURE_SETS:
        started = time.monotonic()
        models[name] = l1_model(matrices[name], labels, train, development, logistic, jobs)
        print(dataset["name"], "logistic", name, f"C {models[name]['c']}, {models[name]['nonzero']} nonzero, {time.monotonic() - started:.0f} s", flush=True)
    for encoder, all_name, stable_name in [("trained", "sae_all", "sae_stable"), ("random", "random_all", "random_stable")]:
        frames[encoder]["coefficient_all"] = models[all_name]["coefficients"]
        coefficients = np.zeros(len(frames[encoder]))
        coefficients[stable_info[encoder][2]] = models[stable_name]["coefficients"]
        frames[encoder]["coefficient_stable"] = coefficients
        models[stable_name]["coefficients"] = coefficients
    scores = {name: models[name]["scores"] for name in FEATURE_SETS}
    scores["log_volume"] = reference_scores(size[:, None], labels, train, development)
    scores["volume_measurements"] = reference_scores(measurements, labels, train, development)
    target = labels[development]
    samples = bootstrap_samples(target, logistic["bootstrap"], logistic["bootstrap_seed"])
    logistic_table, _, _ = model_table(scores, target, samples, REFERENCES)
    logistic_table["c"] = [models[name]["c"] if name in models else np.nan for name in logistic_table.model]
    logistic_table["columns"] = [models[name]["columns"] if name in models else (1 if name == "log_volume" else measurements.shape[1]) for name in logistic_table.model]
    logistic_table["nonzero"] = [models[name]["nonzero"] if name in models else np.nan for name in logistic_table.model]
    logistic_table["cv_auroc"] = [max(models[name]["curve"]) if name in models else np.nan for name in logistic_table.model]
    separability = rules["separability"]
    knn_settings = {**separability, "logistic_folds": logistic["folds"], "fold_seed": logistic["fold_seed"]}
    spaces = {**matrices, "log_volume": size[:, None], "volume_measurements": measurements}
    knn = {}
    for name in separability["spaces"]:
        started = time.monotonic()
        knn[name] = knn_space(spaces[name], labels, train, development, knn_settings)
        print(dataset["name"], "knn", name, f"k {knn[name]['k']}, {time.monotonic() - started:.0f} s", flush=True)
    knn_table, _, _ = model_table({name: value["scores"] for name, value in knn.items()}, target, samples, REFERENCES)
    knn_table["k"] = [knn[name]["k"] for name in knn_table.model]
    knn_table["columns"] = [knn[name]["columns"] for name in knn_table.model]
    knn_table["cv_auroc"] = [knn[name]["curve"][knn[name]["k"]] for name in knn_table.model]
    tsne = separability["tsne"]
    embeddings = {}
    for name in tsne["spaces"]:
        coordinates = knn[name]["coordinates"]
        embeddings[name] = TSNE(n_components=2, perplexity=tsne["perplexity"], init=tsne["init"], random_state=tsne["random_state"]).fit_transform(coordinates)
    print(dataset["name"], "t-SNE done", flush=True)
    representatives, listings = [], []
    for feature in dataset.get("representatives", []):
        summary, listing = representative_check(feature, frames["trained"], arrays["trained_case"].astype(np.float64), train, development, labels, settings, models, samples, jobs)
        representatives.append(summary)
        listings.append(listing.assign(representative=feature))
    location = rules["location"]
    sensitivity = []
    for encoder in ENCODERS:
        frame = frames[encoder]
        for multiplier in location["sensitivity"]["bar_multiplier"]:
            for ratio in location["sensitivity"]["ratio"]:
                categories = categorize(frame.nodule_frequency.to_numpy(), frame.far_frequency.to_numpy(), multiplier * thresholds["bar"][encoder], ratio)
                for population, mask in [("stable", frame.stable.to_numpy()), ("live", frame.live.to_numpy())]:
                    sensitivity.append({"encoder": encoder, "population": population, "bar_multiplier": multiplier, "ratio": ratio, "features": int(mask.sum()),
                                        **{category: int((categories[mask] == category).sum()) for category in CATEGORIES}})
    for encoder, frame in frames.items():
        frame.to_csv(destination / f"{encoder}_features.csv", index=False)
    logistic_table.to_csv(destination / "logistic.csv", index=False)
    knn_table.to_csv(destination / "separability.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(destination / "location_sensitivity.csv", index=False)
    if listings:
        pd.concat(listings).to_csv(destination / "representative_related.csv", index=False)
    np.savez_compressed(destination / "analysis.npz", development_rows=np.flatnonzero(development),
                        **{f"logistic_{name}": value for name, value in scores.items()}, **{f"knn_{name}": value["scores"] for name, value in knn.items()},
                        **{f"tsne_{name}": value for name, value in embeddings.items()}, **{f"coefficients_{name}": models[name]["coefficients"] for name in FEATURE_SETS})
    agreement = {encoder: float((frame.category[frame.stable] == frame.category_development[frame.stable]).mean()) for encoder, frame in frames.items()}
    result = {
        "name": dataset["name"], "checks": checks, "thresholds": thresholds, "category_agreement_development": agreement, "bootstrap_samples": len(samples),
        "stable": {encoder: int(frame.stable.sum()) for encoder, frame in frames.items()},
        "label": {encoder: {"selected": int(frame.selected.sum()), "confirmed": int(frame.confirmed.sum()), "confirmed_malignant": int((frame.confirmed & (frame.rho_train > 0)).sum()),
                            "confirmed_benign": int((frame.confirmed & (frame.rho_train < 0)).sum()), "adjusted_selected": int(frame.adjusted_selected.sum()),
                            "adjusted_confirmed": int(frame.adjusted_confirmed.sum())} for encoder, frame in frames.items()},
        "location": {encoder: {category: int((frame.category[frame.stable] == category).sum()) for category in CATEGORIES} for encoder, frame in frames.items()},
        "logistic_curves": {name: {"c_grid": logistic["c_grid"], "cv_auroc": models[name]["curve"]} for name in FEATURE_SETS},
        "knn_curves": {name: value["curve"] for name, value in knn.items()},
        "representatives": representatives, "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False,
    }
    write_json(destination / "analysis.json", result)
    return result


def evidence_tables():
    lidc = pd.read_csv(ROOT / "results/20261019_sae_lidc/associations.csv")
    lidc = lidc[(lidc.encoder == "trained") & lidc.confirmed]
    lidc_text = lidc.groupby(["site", "feature"]).apply(lambda rows: "; ".join(f"{row.rating} {row.confirmation_rho:+.2f}" for row in rows.itertuples()), include_groups=False).rename("lidc_confirmed_ratings")
    lidc_clear = lidc.groupby(["site", "feature"]).clear.any().rename("lidc_clear")
    reader = pd.read_csv(ROOT / "docs/research/sae_lidc_reader_review_20261020.csv").set_index(["site", "feature"])[["keep", "pattern"]].rename(columns={"keep": "reader_keep", "pattern": "reader_pattern"})
    radiomics = pd.read_csv(ROOT / "results/20261017_sae_radiomics/trained_features.csv")
    radiomics = radiomics[radiomics.encoder == "trained"].set_index(["site", "feature"])[["category", "development_r2", "effect_rank", "removal_logit_change_mean"]]
    radiomics = radiomics.rename(columns={"category": "radiomics_category", "development_r2": "radiomics_development_r2", "effect_rank": "classifier_effect_rank", "removal_logit_change_mean": "classifier_removal_logit_change"})
    candidates = pd.read_csv(ROOT / "results/20261015_feature_candidates_nodule/confirmed_trained.csv")
    candidates = candidates.assign(site=candidates.site.str.replace("_", ":", n=1)).set_index(["site", "feature"])[["delta_auroc", "delta_auroc_low", "delta_auroc_high"]]
    candidates = candidates.rename(columns=lambda name: "volume_" + name)
    return pd.concat([lidc_text, lidc_clear, reader, radiomics, candidates], axis=1)


LABEL_COLUMNS = ["feature", "reappearance", "case_active_train", "rho_train", "rho_development", "auroc_train", "auroc_development", "q_development", "confirmed",
                 "partial_train", "partial_development", "adjusted_confirmed", "nodule_frequency", "far_frequency", "nodule_far_ratio", "category", "category_development", "coefficient_all", "coefficient_stable"]
PALETTE = {"trained": "#2a78d6", "random": "#eb6834", "ink": "#0b0b0b", "muted": "#52514e", "surface": "#fcfcfb", "grid": "#e4e3df",
           "nodule_only": "#2a78d6", "both": "#8a5cc2", "far_only": "#2f9e74", "rare": "#b8b6b0", "malignant": "#d6452a", "benign": "#8c96a3"}
CATEGORY_NAMES = {"nodule_only": "nodule only", "both": "both regions", "far_only": "far only", "rare": "rarely active"}
MODEL_NAMES = {"fmcib": "FMCIB", "vista": "VISTA3D"}


def title_of(dataset):
    return dataset.get("title", f"{MODEL_NAMES[dataset['model']]} {dataset['site']}")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": PALETTE["muted"], "axes.labelcolor": PALETTE["ink"],
                         "xtick.color": PALETTE["muted"], "ytick.color": PALETTE["muted"], "text.color": PALETTE["ink"]})


def finish(axis, grid_axis="both"):
    axis.set_facecolor(PALETTE["surface"])
    axis.grid(axis=grid_axis, color=PALETTE["grid"], linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)


def save(fig, destination, name, tight=True):
    if tight:
        fig.tight_layout()
    for suffix in ["png", "svg"]:
        fig.savefig(destination / f"{name}.{suffix}", dpi=180, facecolor=PALETTE["surface"])
    plt.close(fig)


def label_location_figure(datasets, frames, analyses, highlights, destination):
    fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 5.2 * len(datasets) + 0.6), facecolor=PALETTE["surface"], squeeze=False, layout="constrained")
    for row, dataset in enumerate(datasets):
        for column, encoder in enumerate(ENCODERS):
            axis = axes[row, column]
            frame = frames[dataset["name"]][encoder]
            stable = frame[frame.stable]
            ratio = np.log10(np.clip(stable.nodule_frequency, 1e-4, None) / np.clip(stable.far_frequency, 1e-4, None))
            for category in CATEGORIES:
                mask = (stable.category == category).to_numpy()
                for confirmed, marker_face in [(False, "none"), (True, PALETTE[category])]:
                    chosen = mask & (stable.confirmed.to_numpy() == confirmed)
                    axis.scatter(stable.rho_train[chosen], ratio[chosen], s=14 if confirmed else 9, facecolors=marker_face, edgecolors=PALETTE[category], linewidths=0.7,
                                 label=f"{CATEGORY_NAMES[category]}" + (" (label-related)" if confirmed else "") if row == 0 and column == 0 else None)
            threshold = analyses[dataset["name"]]["thresholds"]["unadjusted"]
            for value in [-threshold, threshold]:
                axis.axvline(value, color=PALETTE["muted"], linewidth=0.7, linestyle="--")
            axis.axhline(0, color=PALETTE["muted"], linewidth=0.6)
            if encoder == "trained":
                for feature, text in highlights.get(dataset["name"], {}).items():
                    if feature in stable.index:
                        axis.annotate(text, (stable.rho_train[feature], ratio[feature]), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=PALETTE["ink"],
                                      arrowprops={"arrowstyle": "-", "color": PALETTE["muted"], "linewidth": 0.6})
            axis.set_xlabel("Spearman correlation with malignancy, training patients\n(no size adjustment; dashed: random-weight 95th percentile)")
            axis.set_ylabel("log10 (nodule-region / far-region\nactivation frequency)")
            axis.set_title(f"{title_of(dataset)} · {'trained' if encoder == 'trained' else 'random-weight'} encoder · {len(stable)} stable features", fontsize=9, loc="left")
            finish(axis)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="outside lower center", ncol=4)
    save(fig, destination, "label_location", tight=False)


def location_figure(datasets, frames, destination):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.2), facecolor=PALETTE["surface"], squeeze=False)
    positions = np.arange(len(CATEGORIES))
    for axis, dataset in zip(axes[0], datasets):
        for offset, encoder in [(-0.2, "trained"), (0.2, "random")]:
            frame = frames[dataset["name"]][encoder]
            stable = frame[frame.stable]
            counts = np.array([(stable.category == category).sum() for category in CATEGORIES])
            shares = counts / max(len(stable), 1)
            axis.bar(positions + offset, shares, width=0.38, color=PALETTE[encoder], edgecolor=PALETTE["surface"], label=f"{'trained' if encoder == 'trained' else 'random-weight'} encoder ({len(stable)} stable)")
            for position, share, count in zip(positions + offset, shares, counts):
                axis.text(position, share + 0.01, str(count), ha="center", va="bottom", fontsize=8)
        axis.set_xticks(positions, [CATEGORY_NAMES[category] for category in CATEGORIES])
        axis.set_ylabel("share of stable features")
        axis.set_title(f"{title_of(dataset)} · where stable features activate", fontsize=9, loc="left")
        axis.legend(frameon=False, fontsize=8)
        finish(axis, "y")
    save(fig, destination, "location_categories")


def models_figure(datasets, tables, destination):
    names = {"sae_all": "SAE, all features", "sae_stable": "SAE, stable features", "random_all": "random-weight SAE, all", "random_stable": "random-weight SAE, stable",
             "raw_trained": "raw channels", "raw_random": "random-weight raw channels", "sae_all_measurements": "SAE + volume + 8 measurements",
             "log_volume": "log volume", "volume_measurements": "volume + 8 measurements"}
    fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 4.4 * len(datasets)), facecolor=PALETTE["surface"], squeeze=False)
    for index, dataset in enumerate(datasets):
        for offset, kind, title in [(0, "logistic", "sparse logistic regression"), (1, "separability", "k-nearest neighbours")]:
            axis = axes[index, offset]
            table = tables[dataset["name"]][kind].iloc[::-1].reset_index(drop=True)
            rows = np.arange(len(table))
            colors = [PALETTE["random"] if name.startswith("random") or name == "raw_random" else PALETTE["muted"] if name in REFERENCES else PALETTE["trained"] for name in table.model]
            axis.hlines(rows, table.auroc_low, table.auroc_high, color=colors, linewidth=2)
            axis.scatter(table.auroc, rows, color=colors, s=28, zorder=3, edgecolors=PALETTE["surface"])
            axis.set_yticks(rows, [names[name] for name in table.model])
            axis.set_xlabel("development AUROC (95% patient bootstrap interval)")
            axis.set_title(f"{title_of(dataset)} · {title}", fontsize=9, loc="left")
            finish(axis, "x")
    save(fig, destination, "models")


def tsne_figure(datasets, output, members, references, settings, destination):
    spaces = settings["rules"]["separability"]["tsne"]["spaces"]
    titles = {"sae_all": "SAE features", "random_all": "random-weight SAE features", "raw_trained": "raw channels"}
    labels = members.label.to_numpy()
    size = np.log(references.volume_mm3.to_numpy())
    fig, axes = plt.subplots(2 * len(datasets), len(spaces), figsize=(4.2 * len(spaces) + 0.8, 4 * 2 * len(datasets)), facecolor=PALETTE["surface"], squeeze=False, layout="constrained")
    order = np.argsort(labels, kind="stable")
    for index, dataset in enumerate(datasets):
        with np.load(output / dataset["name"] / "analysis.npz") as saved:
            for column, space in enumerate(spaces):
                coordinates = saved[f"tsne_{space}"]
                axis = axes[2 * index, column]
                axis.scatter(coordinates[order, 0], coordinates[order, 1], s=4, c=[PALETTE["malignant"] if label else PALETTE["benign"] for label in labels[order]], linewidths=0)
                axis.set_title(f"{title_of(dataset)} · {titles[space]}\ncolour: malignant (red) / benign (grey)", fontsize=8, loc="left")
                axis = axes[2 * index + 1, column]
                points = axis.scatter(coordinates[:, 0], coordinates[:, 1], s=4, c=size, cmap="viridis", linewidths=0)
                axis.set_title(f"{title_of(dataset)} · {titles[space]}\ncolour: log nodule volume (mm³)", fontsize=8, loc="left")
            fig.colorbar(points, ax=axes[2 * index + 1, :], shrink=0.8, label="log nodule volume")
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_facecolor(PALETTE["surface"])
    save(fig, destination, "tsne", tight=False)


def export(datasets, settings, output, members, references, destination):
    destination.mkdir(parents=True, exist_ok=True)
    evidence = evidence_tables()
    frames, analyses, tables = {}, {}, {}
    label_rows, summary_rows, logistic_rows, knn_rows, coefficient_rows, combined_rows, location_rows, sensitivity_rows, representative_rows, related_rows = ([] for _ in range(10))
    count = settings["rules"]["label_association"]["ranking_export"]
    coefficient_count = settings["rules"]["logistic"]["coefficients_export"]
    train = (members.split == "train").to_numpy()
    for dataset in datasets:
        name = dataset["name"]
        source = output / name
        analyses[name] = read_json(source / "analysis.json")
        frames[name] = {encoder: pd.read_csv(source / f"{encoder}_features.csv") for encoder in ENCODERS}
        tables[name] = {"logistic": pd.read_csv(source / "logistic.csv"), "separability": pd.read_csv(source / "separability.csv")}
        logistic_rows.append(tables[name]["logistic"].assign(dictionary=name))
        knn_rows.append(tables[name]["separability"].assign(dictionary=name))
        sensitivity_rows.append(pd.read_csv(source / "location_sensitivity.csv").assign(dictionary=name))
        site_evidence = evidence.xs(dataset["evidence_site"], level="site") if dataset.get("evidence_site") else pd.DataFrame(index=pd.Index([], name="feature"))
        for encoder, frame in frames[name].items():
            stable = frame[frame.stable]
            for direction, ascending in [("malignant", False), ("benign", True)]:
                ranked = stable.sort_values("rho_train", ascending=ascending).head(count)
                label_rows.append(ranked[LABEL_COLUMNS].assign(dictionary=name, encoder=encoder, direction=direction, rank=np.arange(1, len(ranked) + 1)))
            summary_rows.append({"dictionary": name, "encoder": encoder, "stable": len(stable), "unadjusted_threshold": analyses[name]["thresholds"]["unadjusted"],
                                 "size_adjusted_threshold": analyses[name]["thresholds"]["size_adjusted"], **analyses[name]["label"][encoder]})
            location_rows.append({"dictionary": name, "encoder": encoder, "stable": len(stable), "activity_bar": analyses[name]["thresholds"]["bar"][encoder],
                                  **analyses[name]["location"][encoder], "development_agreement": analyses[name]["category_agreement_development"][encoder],
                                  "confirmed_nodule_only": int((stable.confirmed & (stable.category == "nodule_only")).sum()),
                                  **{f"confirmed_{category}": int((stable.confirmed & (stable.category == category)).sum()) for category in CATEGORIES if category != "nodule_only"}})
            confirmed = stable[stable.confirmed | stable.adjusted_confirmed]
            joined = confirmed[LABEL_COLUMNS].set_index("feature").join(site_evidence if encoder == "trained" else pd.DataFrame(index=confirmed.feature)).reset_index()
            combined_rows.append(joined.assign(dictionary=name, encoder=encoder, primary=(joined.category == "nodule_only") & joined.confirmed))
        for model, column in [("sae_all", "coefficient_all"), ("sae_stable", "coefficient_stable")]:
            frame = frames[name]["trained"]
            chosen = frame[frame[column] != 0].assign(magnitude=lambda table: table[column].abs()).sort_values("magnitude", ascending=False).head(coefficient_count)
            joined = chosen[LABEL_COLUMNS + ["stable"]].set_index("feature").join(site_evidence).reset_index()
            coefficient_rows.append(joined.assign(dictionary=name, model=model, coefficient=chosen[column].to_numpy()))
        for summary in analyses[name]["representatives"]:
            flat = {key: value for key, value in summary.items() if not isinstance(value, dict)}
            flat.update({f"related_{key}": value for key, value in summary["related_categories"].items()})
            for ablation, values in summary["ablations"].items():
                flat.update({f"{ablation}_{key}": value for key, value in values.items()})
            representative_rows.append({"dictionary": name, **flat})
        if (source / "representative_related.csv").exists():
            related_rows.append(pd.read_csv(source / "representative_related.csv").assign(dictionary=name))
    cross_rows = []
    cases = {}
    for dataset in datasets:
        with np.load(output / dataset["name"] / "arrays.npz") as saved:
            cases[dataset["name"]] = saved["trained_case"].astype(np.float64)
    for dataset in datasets:
        for feature in dataset.get("representatives", []):
            for other in datasets:
                if other["name"] == dataset["name"]:
                    continue
                stable = frames[other["name"]]["trained"].stable.to_numpy()
                combined = np.column_stack([cases[dataset["name"]][:, [feature]], cases[other["name"]]])
                correlation = related(combined, train, 0)[1:]
                order = np.argsort(-np.nan_to_num(np.where(stable, correlation, np.nan), nan=-2))[:5]
                cross_rows.append({"dictionary": dataset["name"], "feature": feature, "other_dictionary": other["name"],
                                   "other_stable_related": int((stable & (correlation >= settings["rules"]["combined"]["representative_check"]["related_correlation"])).sum()),
                                   "other_top_features": "; ".join(f"{index} {correlation[index]:.2f}" for index in order)})
    public = {
        "label_ranking.csv": pd.concat(label_rows), "label_summary.csv": pd.DataFrame(summary_rows), "logistic.csv": pd.concat(logistic_rows),
        "logistic_coefficients.csv": pd.concat(coefficient_rows), "separability.csv": pd.concat(knn_rows), "location_categories.csv": pd.DataFrame(location_rows),
        "location_sensitivity.csv": pd.concat(sensitivity_rows), "combined.csv": pd.concat(combined_rows), "representatives.csv": pd.DataFrame(representative_rows),
        "representative_cross_encoder.csv": pd.DataFrame(cross_rows),
    }
    if related_rows:
        public["representative_related.csv"] = pd.concat(related_rows)
    for filename, table in public.items():
        columns = ["dictionary"] + [column for column in table.columns if column != "dictionary"]
        table[columns].to_csv(destination / filename, index=False, float_format="%.6g")
    style()
    reader = pd.read_csv(ROOT / "docs/research/sae_lidc_reader_review_20261020.csv")
    highlights = {}
    for dataset in datasets:
        marks = {}
        if dataset.get("evidence_site"):
            for row in reader[(reader.site == dataset["evidence_site"]) & reader.keep].itertuples():
                marks[int(row.feature)] = str(row.feature)
        for feature in dataset.get("representatives", []):
            marks[feature] = f"{feature} (representative)"
        highlights[dataset["name"]] = marks
    frames_indexed = {name: {encoder: frame.set_index("feature", drop=False) for encoder, frame in value.items()} for name, value in frames.items()}
    label_location_figure(datasets, frames_indexed, analyses, highlights, destination)
    location_figure(datasets, frames, destination)
    models_figure(datasets, tables, destination)
    tsne_figure(datasets, output, members, references, settings, destination)
    write_json(destination / "provenance.json", {"run_id": settings["run_id"], "rules": settings["rules"], "dictionary_sets": datasets,
                                                 "request": read_json(output / "request.json"), "analyses": {name: {key: value for key, value in analysis.items() if key in ["checks", "thresholds", "code_sha256", "created_at", "bootstrap_samples"]} for name, analysis in analyses.items()},
                                                 "members": {"train": int(train.sum()), "development": int((~train).sum())}, "created_at": timestamp(), "test_used": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--stage", choices=["summaries", "analyse", "export", "all"], default="all")
    parser.add_argument("--sets", help="comma-separated dictionary set names (default: every set in the config)")
    parser.add_argument("--smoke", type=int, default=0, help="patients per split; output goes to <run_id>_smoke<N>")
    parser.add_argument("--export", help="public results directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    config_path = Path(args.config).resolve()
    settings, runs, root, previous, output, members, references = setup(config_path, args.smoke)
    datasets = [dataset for dataset in settings["dictionary_sets"] if not args.sets or dataset["name"] in args.sets.split(",")]
    assert datasets, args.sets
    request = {"run_id": output.name, "config": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path), "config_sha256": sha256(config_path),
               "members": len(members), "train": int((members.split == "train").sum()), "development": int((members.split == "development").sum()), "smoke": args.smoke, "test_used": False}
    if (output / "request.json").exists():
        saved = read_json(output / "request.json")
        assert {key: saved[key] for key in request} == request, "config or members changed after this run started; use a new run ID"
    else:
        write_json(output / "request.json", {**request, "created_at": timestamp(), "code_sha256": sha256(Path(__file__))})
    rules = settings["rules"]
    if args.stage in ["summaries", "all"]:
        for dataset in datasets:
            destination = output / dataset["name"]
            destination.mkdir(parents=True, exist_ok=True)
            identity = {"members": members.identifier.tolist(), "case_value": rules["case_value"], "regions": rules["location"]["regions"],
                        **{encoder: {key: dataset[encoder][key] for key in ["dictionary", "dictionary_sha256"]} for encoder in ENCODERS}}
            if (destination / "arrays.json").exists():
                saved = read_json(destination / "arrays.json")
                assert {key: saved[key] for key in identity} == identity, destination
                print(dataset["name"], "summaries already present", flush=True)
                continue
            started = time.monotonic()
            arrays = summaries(dataset, rules, runs, root, previous, members)
            np.savez_compressed(destination / "arrays.npz", **arrays)
            write_json(destination / "arrays.json", {**identity, "seconds": time.monotonic() - started, "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
    if args.stage in ["analyse", "all"]:
        for dataset in datasets:
            result = analyse(dataset, settings, output, members, references, args.jobs, args.smoke)
            print(dataset["name"], {key: result[key] for key in ["checks", "thresholds", "stable", "label", "location", "category_agreement_development"]}, flush=True)
    if args.stage in ["export", "all"] and args.export:
        export(datasets, settings, output, members, references, Path(args.export))


if __name__ == "__main__":
    main()
