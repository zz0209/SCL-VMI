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
from scipy.sparse.csgraph import connected_components
from scipy.stats import false_discovery_control, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .sae import SpatialDictionary
from .sae_interp_candidates import entries
from .sae_interp_profiles import load_case, profile_members
from .sae_label_location import auroc_matrix, bootstrap_samples, interval


CONFIG_PATH = ROOT / "configs/sae_added_value.json"
ENCODERS = ["trained", "random"]
REGIONS = ["nodule", "ring", "far"]


def setup(smoke):
    config = read_json(CONFIG_PATH)
    storage, _, _ = context()
    runs = Path(storage["runs"])
    root = runs / config["inputs"]["campaign"]
    previous = Path(storage["activations"]) / config["inputs"]["previous_suite"]
    output = runs / (config["run_id"] + (f"_smoke{smoke}" if smoke else ""))
    members = profile_members(root)
    if smoke:
        members = members.groupby("split", sort=False).head(smoke).reset_index(drop=True)
    return config, runs, root, previous, output, members


def site_name(site):
    return site.replace(":", "_")


def dictionaries(root, site, seed):
    model, name = site.split(":")
    rows = entries(root, model, name, seed)
    for row in rows.values():
        assert sha256(root / "runs" / row["run_id"] / "dictionary.pt") == row["dictionary_sha256"], row["run_id"]
    return model, name, rows


def region_masks(distance, regions):
    masks = []
    for name in REGIONS:
        low, high = regions[name]
        mask = np.ones(len(distance), dtype=bool)
        if low is not None:
            mask &= distance > low
        if high is not None:
            mask &= distance <= high
        masks.append(mask)
    return np.stack(masks)


@torch.inference_mode()
def site_values(root, previous, site, rows, members, settings):
    model, name = site.split(":")
    loaded = {encoder: SpatialDictionary(root / "runs" / row["run_id"] / "dictionary.pt") for encoder, row in rows.items()}
    count = len(members)
    arrays = {"region_positions": np.zeros((count, len(REGIONS)), dtype=np.int32)}
    for encoder, dictionary in loaded.items():
        features = dictionary.weights["W_enc"].shape[1]
        arrays[f"{encoder}_nodule"] = np.zeros((count, features), dtype=np.float32)
        arrays[f"{encoder}_surroundings"] = np.zeros((count, features), dtype=np.float32)
        arrays[f"{encoder}_region_mean"] = np.full((count, len(REGIONS), features), np.nan, dtype=np.float32)
    started = time.monotonic()
    for index, row in enumerate(members.itertuples()):
        trained, random, distance, _, valid = load_case(root, previous, model, name, row.identifier)
        flat_valid = valid.reshape(-1)
        flat_distance = distance.reshape(-1)[flat_valid]
        assert len(flat_distance) > 0, row.identifier
        nodule = flat_distance <= settings["nodule_mm"]
        assert (~nodule).any(), row.identifier
        masks = region_masks(flat_distance, settings["location_regions"])
        arrays["region_positions"][index] = masks.sum(1)
        mask_matrix = torch.from_numpy(masks.astype(np.float32)).cuda()
        present = masks.any(1)
        nodule_torch, surroundings_torch = torch.from_numpy(nodule).cuda(), torch.from_numpy(~nodule).cuda()
        for encoder, values in [("trained", trained), ("random", random)]:
            tokens = torch.from_numpy(values.reshape(values.shape[0], -1).T[flat_valid]).cuda()
            activations = loaded[encoder].encode(tokens)
            if nodule.any():
                arrays[f"{encoder}_nodule"][index] = activations[nodule_torch].amax(0).cpu().numpy()
            arrays[f"{encoder}_surroundings"][index] = activations[surroundings_torch].amax(0).cpu().numpy()
            means = (mask_matrix @ activations) / mask_matrix.sum(1, keepdim=True).clamp(min=1)
            arrays[f"{encoder}_region_mean"][index, present] = means.cpu().numpy()[present]
        if (index + 1) % 100 == 0 or index + 1 == count:
            elapsed = time.monotonic() - started
            rate = (index + 1) / elapsed
            print(f"{site} values {index + 1}/{count} patients, {elapsed:.0f} s, {rate:.1f} patients/s, about {(count - index - 1) / rate:.0f} s left", flush=True)
    return arrays


def check_values(arrays, site, rows, members, runs, root, config):
    stored_directory = runs / config["dictionaries"]["stored_case_values"][site]
    identity = read_json(stored_directory / "summaries.json")
    position = {value: index for index, value in enumerate(identity["members"])}
    order = [position[value] for value in members.identifier]
    checks = {}
    with np.load(stored_directory / "summaries.npz") as saved:
        for encoder, row in rows.items():
            assert identity[encoder]["run_id"] == row["run_id"], (site, encoder)
            difference = np.abs(saved[encoder][order] - arrays[f"{encoder}_nodule"]).max()
            assert difference < 1e-5, (site, encoder, difference)
            checks[f"{encoder}_nodule_vs_stored"] = float(difference)
    model, name = site.split(":")
    viewers = pd.read_csv(root / "viewer_members.csv", dtype={"PatientID": str})
    viewer_index = {value: index for index, value in enumerate(viewers.identifier)}
    chosen = [(index, viewer_index[value]) for index, value in enumerate(members.identifier) if value in viewer_index]
    with np.load(root / "profiles" / f"{model}_{name}" / "profiles.npz") as saved:
        for encoder, row in rows.items():
            stored = saved[f"{encoder}_{row['seed']}_viewer_maximum"]
            own = np.maximum(arrays[f"{encoder}_nodule"], arrays[f"{encoder}_surroundings"])
            difference = max((np.abs(own[mine] - stored[theirs]).max() for mine, theirs in chosen), default=0.0)
            assert difference < 1e-4, (site, encoder, difference)
            checks[f"{encoder}_window_maximum_vs_viewer"] = float(difference)
    checks["viewer_patients_checked"] = len(chosen)
    return checks


def values_stage(config, runs, root, previous, output, members, sites):
    for site in sites:
        destination = output / "values" / f"{site_name(site)}.npz"
        _, _, rows = dictionaries(root, site, config["dictionaries"]["seed"])
        identity = {"members": members.identifier.tolist(), "case_values": config["case_values"], **{encoder: {"run_id": row["run_id"], "dictionary_sha256": row["dictionary_sha256"]} for encoder, row in rows.items()}}
        if destination.with_suffix(".json").exists():
            assert read_json(destination.with_suffix(".json"))["identity"] == identity, destination
            print(f"{site} values present, reused", flush=True)
            continue
        started = time.monotonic()
        arrays = site_values(root, previous, site, rows, members, config["case_values"])
        checks = check_values(arrays, site, rows, members, runs, root, config)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez(destination, **arrays)
        write_json(destination.with_suffix(".json"), {"identity": identity, "checks": checks, "seconds": time.monotonic() - started, "created_at": timestamp()})
        print(site, checks, flush=True)


def baseline_raw(config, runs, root, members):
    references = pd.read_csv(root / "nodule_references.csv", dtype={"PatientID": str}).set_index("identifier").loc[members.identifier]
    radiomics = pd.read_csv(runs / config["inputs"]["radiomics_run"] / config["inputs"]["radiomics_table"]).set_index("identifier").loc[members.identifier]
    settings = config["baseline"]
    position = radiomics[settings["position"]].copy()
    for column in settings["log_columns"]:
        position[column] = np.log1p(position[column])
    other = np.column_stack([references[settings["measurements"]].to_numpy(dtype=np.float64), position.to_numpy(dtype=np.float64)])
    assert np.isfinite(other).all()
    return np.log(references.volume_mm3.to_numpy(dtype=np.float64)), other, references


def standardize(matrix, fit_rows):
    mean, scale = matrix[fit_rows].mean(0), matrix[fit_rows].std(0)
    return (matrix - mean) / np.where(scale > 0, scale, 1)


def baseline_design(log_volume, other, fit_rows):
    spline = SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False).fit(log_volume[fit_rows, None])
    return standardize(np.column_stack([spline.transform(log_volume[:, None]), other]), fit_rows)


def logistic(x, labels, fit_rows):
    return LogisticRegression(C=1.0, max_iter=5000).fit(x[fit_rows], labels[fit_rows])


def feature_task(columns, labels_train, train_rows, development_rows, labels, folds, designs, design_all):
    # columns: transformed case values of one feature for all patients (patients x 2)
    cv = []
    train_columns = columns[train_rows]
    for repeat, repeat_folds in enumerate(folds):
        oof = np.zeros(len(train_rows))
        for (fit_index, score_index), design in zip(repeat_folds, designs[repeat]):
            x = np.column_stack([design, standardize(train_columns, fit_index)])
            oof[score_index] = logistic(x, labels_train, fit_index).decision_function(x[score_index])
        cv.append(auroc_matrix(oof[:, None], labels_train)[0])
    x = np.column_stack([design_all, standardize(columns, train_rows)])
    model = logistic(x, labels, train_rows)
    coefficients = model.coef_[0][-2:]
    contribution = x[train_rows][:, -2:] @ coefficients
    return np.asarray(cv), model.decision_function(x[development_rows]), coefficients, contribution


def stable_mask(root, row, rules):
    with np.load(root / "stability" / row["stability_group"] / "features.npz") as saved:
        seeds = [int(seed) for seed in saved["seeds"]]
        position = seeds.index(row["seed"])
        live = saved["development_live"][position]
        reappearance = saved["reappearance"][position].astype(int)
    return live & (reappearance >= rules["minimum_reappearance"]), reappearance


def families(contributions, threshold):
    if contributions.shape[1] == 1:
        return np.zeros(1, dtype=int)
    correlation = np.corrcoef(rankdata(contributions, axis=0).T)
    _, labels = connected_components(correlation >= threshold, directed=False)
    return labels


def rank_stage(config, runs, root, output, members, sites, jobs):
    labels = members.label.to_numpy()
    train = (members.split == "train").to_numpy()
    train_rows, development_rows = np.flatnonzero(train), np.flatnonzero(~train)
    labels_train, target = labels[train_rows], labels[development_rows]
    log_volume, other, references = baseline_raw(config, runs, root, members)
    ranking = config["ranking"]
    folds = [list(StratifiedKFold(ranking["folds"], shuffle=True, random_state=ranking["fold_seed"] + repeat).split(train_rows, labels_train)) for repeat in range(ranking["repeats"])]
    # One array (repeats, folds, training patients, columns) so joblib shares it with the workers through a memory map.
    designs = np.stack([np.stack([baseline_design(log_volume[train_rows], other[train_rows], fit_index) for fit_index, _ in repeat_folds]) for repeat_folds in folds])
    design_all = baseline_design(log_volume, other, train_rows)
    base_cv = []
    for repeat, repeat_folds in enumerate(folds):
        oof = np.zeros(len(train_rows))
        for (fit_index, score_index), design in zip(repeat_folds, designs[repeat]):
            oof[score_index] = logistic(design, labels_train, fit_index).decision_function(design[score_index])
        base_cv.append(auroc_matrix(oof[:, None], labels_train)[0])
    base_cv = np.asarray(base_cv)
    reference_designs = {
        "log_volume": standardize(log_volume[:, None], train_rows),
        "volume_measurements": standardize(np.column_stack([log_volume, other[:, :len(config["baseline"]["measurements"])]]), train_rows),
        "baseline": design_all,
    }
    reference_scores = {name: logistic(design, labels, train_rows).decision_function(design[development_rows]) for name, design in reference_designs.items()}
    frames, development_scores, contributions = [], {}, {}
    for site in sites:
        model, name, rows = dictionaries(root, site, config["dictionaries"]["seed"])
        with np.load(output / "values" / f"{site_name(site)}.npz") as saved:
            arrays = {key: saved[key] for key in saved.files}
        for encoder, row in rows.items():
            stable, reappearance = stable_mask(root, row, config["stable"])
            chosen = np.flatnonzero(stable)
            started = time.monotonic()
            tasks = [np.column_stack([np.log1p(arrays[f"{encoder}_nodule"][:, feature].astype(np.float64)), np.log1p(arrays[f"{encoder}_surroundings"][:, feature].astype(np.float64))]) for feature in chosen]
            results = Parallel(n_jobs=jobs, batch_size=4)(delayed(feature_task)(columns, labels_train, train_rows, development_rows, labels, folds, designs, design_all) for columns in tasks)
            print(f"{site} {encoder}: {len(chosen)} stable features, {time.monotonic() - started:.0f} s", flush=True)
            region_mean = arrays[f"{encoder}_region_mean"][train_rows][:, :, chosen].astype(np.float64)
            location = np.nanmean(region_mean, axis=0)
            frame = pd.DataFrame({"site": site, "encoder": encoder, "feature": chosen, "reappearance": reappearance[chosen]})
            cv = np.stack([result[0] for result in results]) - base_cv[None, :]
            frame["cv_added_auroc"] = cv.mean(1)
            frame["cv_added_auroc_sd_repeats"] = cv.std(1)
            scores = np.stack([result[1] for result in results], 1)
            frame["development_added_auroc"] = auroc_matrix(scores, target) - auroc_matrix(reference_scores["baseline"][:, None], target)[0]
            frame["coefficient_nodule"] = [result[2][0] for result in results]
            frame["coefficient_surroundings"] = [result[2][1] for result in results]
            for index, region in enumerate(REGIONS):
                frame[f"mean_{region}"] = location[index]
            frame["active_nodule_train"] = (arrays[f"{encoder}_nodule"][train_rows][:, chosen] > 0).mean(0)
            frame["active_surroundings_train"] = (arrays[f"{encoder}_surroundings"][train_rows][:, chosen] > 0).mean(0)
            frame["single_auroc_nodule_train"] = auroc_matrix(arrays[f"{encoder}_nodule"][train_rows][:, chosen].astype(np.float64), labels_train)
            frame["rho_log_volume_nodule_train"] = np.corrcoef(rankdata(np.column_stack([log_volume[train_rows], arrays[f"{encoder}_nodule"][train_rows][:, chosen]]), axis=0).T)[0, 1:]
            frames.append(frame)
            development_scores[(site, encoder)] = scores
            contributions[(site, encoder)] = np.stack([result[3] for result in results], 1)
    table = pd.concat(frames, ignore_index=True)
    null = config["null"]
    random_values = table.loc[table.encoder == "random", "cv_added_auroc"].to_numpy()
    bar = float(np.percentile(random_values, null["percentile"]))
    table["above_bar"] = (table.encoder == "trained") & (table.cv_added_auroc >= bar)
    samples = bootstrap_samples(target, config["confirmation"]["bootstrap"], config["confirmation"]["bootstrap_seed"])
    base_draws = np.asarray([auroc_matrix(reference_scores["baseline"][sample][:, None], target[sample])[0] for sample in samples])
    for column in ["development_low", "development_high", "p_development", "q_development"]:
        table[column] = np.nan
    table["confirmed"] = False
    table["family"] = -1
    table["representative"] = False
    for site in sites:
        selected = table.index[(table.site == site) & table.above_bar]
        if not len(selected):
            continue
        position = table.loc[(table.site == site) & (table.encoder == "trained")].index
        columns = [list(position).index(index) for index in selected]
        scores = development_scores[(site, "trained")][:, columns]
        draws = np.stack([auroc_matrix(scores[sample], target[sample]) for sample in samples]) - base_draws[:, None]
        for offset, index in enumerate(selected):
            table.loc[index, ["development_low", "development_high"]] = interval(draws[:, offset])
            table.loc[index, "p_development"] = (1 + (draws[:, offset] <= 0).sum()) / (1 + len(samples))
        groups = families(contributions[(site, "trained")][:, columns], config["families"]["correlation"])
        table.loc[selected, "family"] = groups
        for group in np.unique(groups):
            members_of = selected[groups == group]
            table.loc[table.loc[members_of, "cv_added_auroc"].idxmax(), "representative"] = True
    tested = table.index[table.above_bar]
    if len(tested):
        table.loc[tested, "q_development"] = false_discovery_control(table.loc[tested, "p_development"].to_numpy())
        table.loc[tested, "confirmed"] = (table.loc[tested, "development_added_auroc"] > 0) & (table.loc[tested, "q_development"] < config["confirmation"]["false_discovery_rate"])
    table.to_csv(output / "features.csv", index=False)
    reference_draws = {name: np.asarray([auroc_matrix(scores[sample][:, None], target[sample])[0] for sample in samples]) for name, scores in reference_scores.items()}
    references_table = [{"model": name, "development_auroc": float(auroc_matrix(scores[:, None], target)[0]), "development_low": interval(reference_draws[name])[0], "development_high": interval(reference_draws[name])[1]} for name, scores in reference_scores.items()]
    per_site = {}
    for site in sites:
        random_site = table.loc[(table.site == site) & (table.encoder == "random"), "cv_added_auroc"].to_numpy()
        trained_site = table.loc[(table.site == site) & (table.encoder == "trained")]
        per_site[site] = {"trained_stable": int(len(trained_site)), "random_stable": int(len(random_site)),
                          "random_p95": float(np.percentile(random_site, 95)) if len(random_site) else None, "random_p99": float(np.percentile(random_site, 99)) if len(random_site) else None,
                          "above_bar": int(trained_site.above_bar.sum()), "families": int(trained_site.representative.sum()), "confirmed": int(trained_site.confirmed.sum()),
                          "best_cv_added_auroc": float(trained_site.cv_added_auroc.max()) if len(trained_site) else None}
    summary = {"bar": bar, "baseline_cv_auroc": base_cv.tolist(), "baseline_cv_auroc_mean": float(base_cv.mean()), "references": references_table, "sites": per_site,
               "bootstrap_samples": len(samples), "training_patients": int(train.sum()), "development_patients": int((~train).sum()), "baseline_columns": int(design_all.shape[1]),
               "random_stable_total": int(len(random_values)), "above_bar_total": int(table.above_bar.sum()), "confirmed_total": int(table.confirmed.sum()),
               "created_at": timestamp(), "code_sha256": sha256(Path(__file__)), "config_sha256": sha256(CONFIG_PATH), "test_used": False}
    write_json(output / "summary.json", summary)
    print({key: value for key, value in summary.items() if key not in ["sites", "references"]}, flush=True)
    print(pd.DataFrame(references_table).to_string(index=False), flush=True)
    print(pd.DataFrame(per_site).T.to_string(), flush=True)


def review_stage(config, root, output):
    table = pd.read_csv(output / "features.csv")
    settings = config["review"]
    viewers = pd.read_csv(root / "viewer_members.csv", dtype={"PatientID": str})
    sizes = pd.read_csv(root / "nodule_references.csv", dtype={"PatientID": str}).set_index("identifier")
    counters, labels_of = {"discovery": 0, "confirmation": 0}, []
    for row in viewers.itertuples():
        counters[row.viewer_split] += 1
        labels_of.append(f"{'D' if row.viewer_split == 'discovery' else 'C'}{counters[row.viewer_split]:03d}")
    trained = table[table.encoder == "trained"]
    chosen = []
    for site in config["dictionaries"]["sites"]:
        top = trained[(trained.site == site) & trained.representative].sort_values("cv_added_auroc", ascending=False).head(settings["shortlist_per_site"])
        chosen += [(site, int(feature), "ranked") for feature in top.feature]
    for name in settings["named"]:
        model, site_part, feature = name.split(":")
        key = (f"{model}:{site_part}", int(feature))
        if key not in [(site, feature_id) for site, feature_id, _ in chosen]:
            chosen.append((key[0], key[1], "named"))
    items = []
    for site, feature, reason in chosen:
        model, name = site.split(":")
        rows = entries(root, model, name, config["dictionaries"]["seed"])
        with np.load(root / "profiles" / f"{model}_{name}" / "profiles.npz") as saved:
            maxima = saved[f"trained_{config['dictionaries']['seed']}_viewer_maximum"][:, feature]
        order = np.argsort(-maxima, kind="stable")[:settings["review_cases"]]
        match = trained[(trained.site == site) & (trained.feature == feature)]
        record = match.iloc[0].to_dict() if len(match) else {"site": site, "feature": feature, "stable": False}
        cases = [{"case": int(index), "label": labels_of[index], "split": viewers.viewer_split.iloc[index], "malignant": int(viewers.label.iloc[index]),
                  "diameter_mm": round(float(sizes.loc[viewers.identifier.iloc[index], "maximum_diameter_mm"]), 1), "window_maximum": float(maxima[index])} for index in order]
        items.append({"site": site, "feature": feature, "reason": reason, "run_id": rows["trained"]["run_id"], "metrics": {key: (None if isinstance(value, float) and not np.isfinite(value) else value) for key, value in record.items()}, "cases": cases})
    write_json(output / "review" / "shortlist.json", {"items": items, "created_at": timestamp(), "test_used": False})
    print(f"shortlist: {len(items)} features", flush=True)


PALETTE = {"trained": "#2a78d6", "random": "#eb6834", "ink": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb", "confirmed": "#1f8a5b", "open": "#8c8b87"}
SITE_TITLES = {"fmcib:layer1_context": "FMCIB layer1 (84 mm context)", "fmcib:layer2": "FMCIB layer2", "vista:stage2": "VISTA3D stage2", "vista:stage3": "VISTA3D stage3"}


def finish(axis):
    axis.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color(PALETTE["muted"])
    axis.tick_params(colors=PALETTE["muted"], labelsize=8)
    axis.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)
    axis.set_axisbelow(True)


def export_stage(config, output, destination):
    table = pd.read_csv(output / "features.csv")
    summary = read_json(output / "summary.json")
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.facecolor": PALETTE["surface"], "figure.facecolor": PALETTE["surface"]})
    sites = config["dictionaries"]["sites"]
    fig, axes = plt.subplots(1, len(sites), figsize=(3.2 * len(sites), 2.9), sharey=False)
    low, high = table.cv_added_auroc.min(), table.cv_added_auroc.max()
    bins = np.linspace(low, high, 41)
    for axis, site in zip(axes, sites):
        for encoder in ENCODERS:
            values = table.loc[(table.site == site) & (table.encoder == encoder), "cv_added_auroc"]
            weights = np.full(len(values), 1 / max(len(values), 1))
            axis.hist(values, bins=bins, weights=weights, histtype="step", linewidth=1.6, color=PALETTE[encoder], label=f"{encoder} ({len(values)})")
        axis.axvline(summary["bar"], color=PALETTE["ink"], linewidth=1, linestyle="--")
        axis.set_title(SITE_TITLES[site], fontsize=9, color=PALETTE["ink"])
        axis.set_xlabel("added AUROC, training CV", fontsize=8, color=PALETTE["muted"])
        axis.legend(fontsize=7, frameon=False, title="stable features", title_fontsize=7)
        finish(axis)
    axes[0].set_ylabel("share of features", fontsize=8, color=PALETTE["muted"])
    fig.text(0.5, -0.04, f"Dashed line: 99th percentile of random-weight features ({summary['bar']:.4f}). Baseline: flexible log volume, 8 nodule measurements, 10 position measurements (training CV AUROC {summary['baseline_cv_auroc_mean']:.3f}).", ha="center", fontsize=7.5, color=PALETTE["muted"])
    fig.tight_layout()
    for suffix in ["png", "svg"]:
        fig.savefig(destination / f"added_value_distribution.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    selected = table[table.above_bar].sort_values(["site", "cv_added_auroc"], ascending=[True, False])
    if len(selected):
        fig, axis = plt.subplots(figsize=(7.2, 0.24 * len(selected) + 1.2))
        labels = [f"{SITE_TITLES[row.site]} · {row.feature}" for row in selected.itertuples()]
        positions = np.arange(len(selected))[::-1]
        colours = [PALETTE["confirmed"] if value else PALETTE["open"] for value in selected.confirmed]
        axis.hlines(positions, selected.development_low, selected.development_high, color=colours, linewidth=1.6)
        axis.scatter(selected.development_added_auroc, positions, color=colours, s=22, zorder=3)
        axis.scatter(selected.cv_added_auroc, positions, facecolors="none", edgecolors=PALETTE["ink"], s=22, zorder=4, linewidths=0.8)
        axis.axvline(0, color=PALETTE["muted"], linewidth=0.8)
        axis.set_yticks(positions, labels, fontsize=7)
        axis.set_xlabel("added AUROC over the obvious-property baseline", fontsize=8, color=PALETTE["muted"])
        axis.set_title("Features above the random-weight bar: development (filled, 95% bootstrap) and training CV (open)", fontsize=8.5, color=PALETTE["ink"])
        finish(axis)
        axis.grid(axis="x", color=PALETTE["grid"], linewidth=0.6)
        fig.tight_layout()
        for suffix in ["png", "svg"]:
            fig.savefig(destination / f"added_value_features.{suffix}", dpi=200, bbox_inches="tight")
        plt.close(fig)
    columns = ["site", "feature", "reappearance", "cv_added_auroc", "cv_added_auroc_sd_repeats", "development_added_auroc", "development_low", "development_high", "p_development", "q_development", "confirmed",
               "family", "representative", "coefficient_nodule", "coefficient_surroundings", "mean_nodule", "mean_ring", "mean_far", "single_auroc_nodule_train", "rho_log_volume_nodule_train"]
    selected[columns].to_csv(destination / "features_above_bar.csv", index=False)
    site_rows = [{"site": site, **values} for site, values in summary["sites"].items()]
    pd.DataFrame(site_rows).to_csv(destination / "site_summary.csv", index=False)
    pd.DataFrame(summary["references"]).to_csv(destination / "reference_models.csv", index=False)
    write_json(destination / "provenance.json", {"run_id": config["run_id"], "bar": summary["bar"], "baseline_cv_auroc_mean": summary["baseline_cv_auroc_mean"], "code_sha256": summary["code_sha256"], "config_sha256": summary["config_sha256"],
                                                 "training_patients": summary["training_patients"], "development_patients": summary["development_patients"], "bootstrap_samples": summary["bootstrap_samples"], "test_used": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["values", "rank", "review", "export", "all"], default="all")
    parser.add_argument("--sites")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--export", help="public results directory")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    config, runs, root, previous, output, members = setup(args.smoke)
    sites = args.sites.split(",") if args.sites else config["dictionaries"]["sites"]
    write_json(output / "request.json", {"run_id": output.name, "config": config, "sites": sites, "members": len(members), "smoke": args.smoke, "code_sha256": sha256(Path(__file__)), "config_sha256": sha256(CONFIG_PATH), "created_at": timestamp(), "test_used": False})
    if args.stage in ["values", "all"]:
        values_stage(config, runs, root, previous, output, members, sites)
    if args.stage in ["rank", "all"]:
        rank_stage(config, runs, root, output, members, sites, args.jobs)
    if args.stage in ["review", "all"]:
        review_stage(config, root, output)
    if args.stage in ["export", "all"] and args.export:
        export_stage(config, output, Path(args.export))


if __name__ == "__main__":
    main()
