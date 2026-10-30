import argparse
import platform
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sclvmi.context import ROOT, read_json, sha256, timestamp, write_json
from sclvmi.sae_nodule_only import CONFIG_PATH, SETS, run_ids, settings, variant_of


LABEL_LOCATION_CONFIG = ROOT / "configs/sae_label_location_nodule_only.json"
SITE_TITLES = {"fmcib:layer2": "FMCIB layer2", "vista:stage2": "VISTA3D stage2"}
SET_LABELS = {"formal": "Nodule-interpretation dictionaries", "nodule_only": "Nodule-only training"}
COLORS = {"formal": "#2a78d6", "nodule_only": "#eb6834"}
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
REGIONS = [("nodule_0_4mm", "nodule and ≤ 4 mm"), ("near_4_10mm", "4–10 mm"), ("far_over_10mm", "> 10 mm")]
BANDS = [("inside", "inside"), ("margin_0_4mm", "0–4 mm"), ("near_4_10mm", "4–10 mm")]
SOURCE_PATHS = ["src/sclvmi/sae_nodule_only.py", "src/sclvmi/sae_campaign_train.py", "src/sclvmi/sae_interp_queue.py", "src/sclvmi/sae_interp_stability.py", "src/sclvmi/sae_interp_coverage.py",
                "src/sclvmi/sae_interp_profiles.py", "src/sclvmi/sae_interp_candidates.py", "src/sclvmi/sae_interp_evaluate.py", "src/sclvmi/sae_label_location.py",
                "configs/sae_nodule_only.json", "configs/sae_interpretation.json", "configs/sae_label_location_nodule_only.json"]


def style(axis):
    axis.set_facecolor(SURFACE)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)


def bars(axis, comparison, site, column, title):
    rows = comparison[comparison.site == site].set_index(["set", "encoder"])
    positions, heights, colors, hatches = [], [], [], []
    for index, (set_name, encoder) in enumerate([(set_name, encoder) for encoder in ["trained", "random"] for set_name in SETS]):
        positions.append(index + (0.6 if encoder == "random" else 0))
        heights.append(rows.loc[(set_name, encoder), column])
        colors.append(COLORS[set_name])
        hatches.append("////" if encoder == "random" else "")
    container = axis.bar(positions, heights, width=0.8, color=colors, hatch=hatches, edgecolor=SURFACE, linewidth=2)
    # Random-weight controls: outline and hatch in the set's colour on the surface.
    for patch, color, hatch in zip(container, colors, hatches):
        if hatch:
            patch.set_facecolor(SURFACE)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.2)
    for position, height in zip(positions, heights):
        axis.text(position, height, f"{height:g}", ha="center", va="bottom", fontsize=8, color=INK)
    axis.set_xticks([0.5, 2.6], ["trained encoder", "random-weight\nencoder"])
    axis.set_title(title, fontsize=9, loc="left", color=INK)
    style(axis)


def overview(comparison, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    metrics = [("stable_reference", "Stable features (seed 2025)"), ("stable_nodule_enriched_3", "Stable features with\nnodule enrichment ≥ 3"), ("confirmed", "Confirmed size-adjusted\nmalignancy candidates")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    for row, site in enumerate(SITE_TITLES):
        for column, (metric, title) in enumerate(metrics):
            bars(axes[row, column], comparison, site, metric, title)
        axis = axes[row, 3]
        rows = comparison[(comparison.site == site) & (comparison.encoder == "trained")].set_index("set")
        positions = np.arange(len(REGIONS))
        for offset, set_name in zip([-0.18, 0.18], SETS):
            values = [rows.loc[set_name, f"stable_ev_{region}"] for region, _ in REGIONS]
            axis.plot(positions + offset, values, "o", color=COLORS[set_name], markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            for position, value in zip(positions + offset, values):
                axis.text(position, value, f" {value:.2f}", ha="left", va="center", fontsize=8, color=INK)
        axis.axhline(0, color=MUTED, linewidth=0.8)
        axis.set_xticks(positions, [label for _, label in REGIONS])
        axis.set_xlim(-0.6, len(REGIONS) - 0.2)
        axis.set_title("Variance explained by stable features\n(trained encoder, development patients)", fontsize=9, loc="left")
        style(axis)
        axes[row, 0].set_ylabel(SITE_TITLES[site], fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[set_name]) for set_name in SETS] + [plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=MUTED, hatch="////")]
    fig.legend(handles, [SET_LABELS["formal"] + " (FMCIB 75%, VISTA3D 50% nodule-region tokens)", SET_LABELS["nodule_only"] + " (100%)", "random-weight encoder control (hatched)"], loc="upper left", bbox_to_anchor=(0.005, 0.965), frameon=False, ncol=3)
    fig.suptitle("Nodule-only SAE training against the nodule-interpretation dictionaries (stable = reappears in ≥ 6 of 7 other seeds)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ["png", "svg"]:
        fig.savefig(destination / f"overview.{suffix}", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def reconstruction(regions_frame, classifier_frame, destination):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.3, 1, 1.1]})
    for row, site in enumerate(SITE_TITLES):
        axis = axes[row, 0]
        selected = regions_frame[(regions_frame.site == site) & (regions_frame.encoder == "trained")]
        for band_index, (band, label) in enumerate(BANDS):
            for offset, set_name in zip([-0.2, 0.2], SETS):
                for token_set, marker in [("training_pool", "o"), ("development", "D")]:
                    values = selected[(selected.set == set_name) & (selected.region == band) & (selected.tokens_from == token_set)].fvu.to_numpy()
                    shift = -0.06 if token_set == "training_pool" else 0.06
                    axis.plot(np.full(len(values), band_index + offset + shift), values, marker, color=COLORS[set_name], markersize=5, alpha=0.85, markerfacecolor=COLORS[set_name] if token_set == "development" else SURFACE, markeredgewidth=1.2, linestyle="none")
        axis.set_xticks(range(len(BANDS)), [label for _, label in BANDS])
        axis.set_title("Reconstruction FVU: training-pool tokens (open)\nagainst development-patient tokens (filled), 8 seeds", fontsize=9, loc="left")
        axis.set_ylabel(SITE_TITLES[site], fontsize=10)
        style(axis)
        axis = axes[row, 1]
        selected = regions_frame[(regions_frame.site == site) & (regions_frame.encoder == "trained") & (regions_frame.tokens_from == "development") & (regions_frame.seed == 2025)]
        regions = ["inside", "margin_0_4mm", "near_4_10mm", "far_over_10mm"]
        for offset, set_name in zip([-0.18, 0.18], SETS):
            values = [selected[(selected.set == set_name) & (selected.region == region)].l0_mean.item() for region in regions]
            axis.bar(np.arange(len(regions)) + offset, values, width=0.36, color=COLORS[set_name], edgecolor=SURFACE, linewidth=2)
        axis.set_xticks(range(len(regions)), ["inside", "0–4 mm", "4–10 mm", "> 10 mm"])
        axis.set_title("Active features per token\n(seed 2025, development patients)", fontsize=9, loc="left")
        style(axis)
        axis = axes[row, 2]
        selected = classifier_frame[classifier_frame.site == site]
        groups = [("formal", "local"), ("nodule_only", "local"), ("nodule_only", "full")]
        for index, (set_name, replacement) in enumerate(groups):
            values = selected[(selected.set == set_name) & (selected.replacement == replacement)].probability_mae.to_numpy()
            axis.plot(np.full(len(values), index), values, "o" if replacement == "local" else "s", color=COLORS[set_name], markersize=6, markerfacecolor=COLORS[set_name] if replacement == "local" else SURFACE, markeredgewidth=1.4, linestyle="none")
        axis.axhline(0.025, color=MUTED, linewidth=1, linestyle="--")
        axis.text(-0.3, 0.025, "limit 0.025", ha="left", va="bottom", fontsize=8, color=MUTED)
        axis.set_xticks(range(len(groups)), ["nodule-interpretation,\n≤ 10 mm replaced", "nodule-only,\n≤ 10 mm replaced", "nodule-only,\nwhole map replaced"])
        axis.set_title("Fixed-classifier probability MAE\n(8 seeds, 1,285 development records)", fontsize=9, loc="left")
        style(axis)
    handles = [plt.Line2D([], [], marker="o", color=COLORS[set_name], linestyle="none", markersize=7) for set_name in SETS]
    fig.legend(handles, [SET_LABELS[set_name] for set_name in SETS], loc="upper left", bbox_to_anchor=(0.005, 0.965), frameon=False, ncol=2)
    fig.suptitle("Reconstruction, sparsity and the fixed-classifier check (trained encoder)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ["png", "svg"]:
        fig.savefig(destination / f"reconstruction.{suffix}", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="export the smoke outputs to a scratch directory to check the exporter")
    args = parser.parse_args()
    config, source, root, output, _ = settings()
    directory = output / "smoke" if args.smoke else output
    destination = args.output
    destination.mkdir(parents=True, exist_ok=args.smoke)
    comparison = pd.read_csv(directory / "comparison.csv")
    classifier_frame = pd.read_csv(directory / "classifier.csv")
    regions_frame = pd.read_csv(directory / "regions.csv").drop(columns="run_id")
    memorization_frame = pd.read_csv(directory / "memorization.csv")
    summary = read_json(directory / "summary.json")
    comparison.round(6).to_csv(destination / "comparison.csv", index=False)
    classifier_frame.round(6).to_csv(destination / "classifier.csv", index=False)
    regions_frame.round(6).to_csv(destination / "regions.csv", index=False)
    memorization_frame.round(6).to_csv(destination / "memorization.csv", index=False)
    confirmed = []
    for site in config["sites"]:
        model, name = site.split(":")
        for set_name in ["nodule_only"] if args.smoke else SETS:
            for encoder in config["encoders"]:
                frame = pd.read_csv(directory / "candidates" / set_name / f"{model}_{name}" / f"{encoder}_features.csv")
                confirmed.append(frame[frame.confirmed].assign(site=site, set=set_name, encoder=encoder))
    columns = ["site", "set", "encoder", "feature", "family", "reappearance", "frequency", "nodule_enrichment", "enrichment_percentile", "region_inside", "region_margin_0_4mm", "region_near_4_10mm", "region_far_over_10mm",
               "image_r2", "size_rho", "partial_discovery", "partial_confirmation", "q_confirmation", "beyond_morphology", "top_reference", "top_reference_partial_rho", "seed_agreement", "matched_seeds", "size_only_auroc", "size_feature_auroc", "delta_auroc", "delta_auroc_low", "delta_auroc_high"]
    pd.concat(confirmed)[columns].round(6).to_csv(destination / "confirmed_features.csv", index=False)
    if not args.smoke:
        pd.read_csv(directory / "candidate_overlap.csv").round(6).to_csv(destination / "candidate_overlap.csv", index=False)
        overview(comparison, destination)
        reconstruction(regions_frame, classifier_frame, destination)
        label_location = output.parent / read_json(LABEL_LOCATION_CONFIG)["run_id"] / "public"
        (destination / "label_location").mkdir()
        # The t-SNE maps plot single patients and are not part of this comparison.
        for path in sorted(label_location.iterdir()):
            if not path.name.startswith("tsne."):
                shutil.copyfile(path, destination / "label_location" / path.name)
    write_json(destination / "summary.json", {"run_id": config["run_id"], "local_replacement_gate": summary["local_replacement_gate"], "memorization": summary["memorization"], "comparison": summary["comparison"],
                                              "candidate_overlap": summary.get("candidate_overlap", {}), "test_used": False})
    dictionaries = {}
    for site in config["sites"]:
        for set_name in SETS:
            for encoder in config["encoders"]:
                for run in run_ids(config, source, site, encoder, variant_of(config, site, set_name, False), config["seeds"]):
                    path = root / "runs" / run / "result.json"
                    if path.exists():
                        dictionaries[run] = read_json(path)["dictionary_sha256"]
    write_json(destination / "provenance.json", {"run_id": config["run_id"], "config_sha256": sha256(CONFIG_PATH), "sources": {path: sha256(ROOT / path) for path in SOURCE_PATHS}, "dictionaries": dictionaries,
                                                 "python": platform.python_version(), "exported_at": timestamp(), "independent_test_set": "unused"})
    print("EXPORTED", destination, sorted(path.name for path in destination.iterdir()), flush=True)


if __name__ == "__main__":
    main()
