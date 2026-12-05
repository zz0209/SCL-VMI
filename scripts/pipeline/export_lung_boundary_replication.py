import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from lung_boundary_replication import CONFIG, OUT, digest
from sclvmi.context import ROOT


DEST = ROOT/"results/20261203_lung_boundary_replication"
COHORTS = {"development": "LUNA25 development", "lidc": "LIDC-IDRI"}
MODELS = {"fmcib": "FMCIB layer2", "vista": "VISTA3D stage2"}
COLORS = {"sae": "#E64B35", "raw": "#00A087", "dense": "#3B66B8", "random": "#8C8C8C"}
INK, MUTED, GRID = "#222222", "#5A5A5A", "#E3E3E3"


def load():
    analyses = {(m, c): json.loads((OUT/f"{m}_{c}/analysis.json").read_text()) for m in MODELS for c in COHORTS}
    dense = {m: json.loads((OUT/f"dense_{m}.json").read_text()) for m in MODELS}
    scoring = {(m, c): json.loads((OUT/f"{m}_{c}/scoring.json").read_text()) for m in MODELS for c in COHORTS}
    return analyses, dense, scoring, json.loads((OUT/"lidc_pairs.json").read_text())


def rows(model):
    config = json.loads(CONFIG.read_text())["components"][model]
    out = [(f"shrink_sae_zero_{f}", f"SAE feature {f}", "sae") for f in config["sae_features"]]
    out += [("shrink_raw_zero", f"Native channel {config['raw_channel']}", "raw"), ("shrink_dense_mean", "Dense boundary direction", "dense"),
            ("random_median_shrink", f"32 random directions (median, dose of {config['primary_feature']})", "random")]
    return out


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color=MUTED, linewidth=1)


def shrinkage_figure(analyses):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [4, 5]})
    for i, model in enumerate(MODELS):
        for j, cohort in enumerate(COHORTS):
            ax, result = axes[i, j], analyses[(model, cohort)]
            stats, items = result["stats"], rows(model)
            for k, (key, label, kind) in enumerate(items):
                value, (low, high) = stats[key]["value"], stats[key]["ci95"]
                ax.plot([low, high], [k, k], color=COLORS[kind], linewidth=2, solid_capstyle="round")
                ax.plot(value, k, marker="D" if kind == "random" else "o", markersize=8, color=COLORS[kind], markeredgecolor="white", markeredgewidth=1.5)
            ax.set_yticks(range(len(items)), [label for _, label, _ in items] if j == 0 else [""]*len(items), color=INK)
            ax.set_ylim(len(items)-0.5, -0.5)
            style(ax)
            gap = stats["baseline_gap"]
            ax.set_title(f"{MODELS[model]} · {COHORTS[cohort]}, {result['pairs']} pairs\nscore gap {gap['value']:.2f} [{gap['ci95'][0]:.2f}, {gap['ci95'][1]:.2f}] logit",
                         fontsize=10, color=INK, loc="left")
    fig.supxlabel("Shrinkage of the in-lung minus boundary score gap after removing one component (logit, 95% interval)", fontsize=9, color=MUTED)
    fig.tight_layout()
    return fig


def equal_figure(analyses):
    items = [("equal_sae_minus_raw", "SAE feature minus native channel"), ("equal_sae_minus_dense", "SAE feature minus dense direction")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    labels = [f"{MODELS[m]} · {COHORTS[c]}" for m in MODELS for c in COHORTS]
    for ax, (key, title) in zip(axes, items):
        for k, (model, cohort) in enumerate((m, c) for m in MODELS for c in COHORTS):
            stat = analyses[(model, cohort)]["stats"][key]
            ax.plot(stat["ci95"], [k, k], color=COLORS["sae"], linewidth=2, solid_capstyle="round")
            ax.plot(stat["value"], k, marker="o", markersize=8, color=COLORS["sae"], markeredgecolor="white", markeredgewidth=1.5)
        ax.set_yticks(range(len(labels)), labels, color=INK)
        ax.set_ylim(len(labels)-0.5, -0.5)
        style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.supxlabel("Difference in gap shrinkage at equal edit size per patient (logit, 95% interval); SAE feature: FMCIB 3015, VISTA3D 202", fontsize=9, color=MUTED)
    fig.tight_layout()
    return fig


def public_scoring(scoring):
    # The run's environment starts with the host name, which stays in the private run record.
    kept = {k: v for k, v in scoring.items() if k not in ("random_direction_ids", "environment")}
    return {**kept, "environment": dict(zip(["python", "torch", "numpy", "scipy", "sklearn", "gpu"], scoring["environment"][1:], strict=True))}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    analyses, dense, scoring, pairs = load()
    table = []
    for (model, cohort), result in analyses.items():
        for key, stat in result["stats"].items():
            table.append({"model": model, "cohort": cohort, "pairs": result["pairs"], "quantity": key, "value": stat["value"], "ci95_low": stat["ci95"][0], "ci95_high": stat["ci95"][1]})
        table.append({"model": model, "cohort": cohort, "pairs": result["pairs"], "quantity": "relative_shrinkage_primary", "value": result["relative_shrinkage_primary"], "ci95_low": None, "ci95_high": None})
    pd.DataFrame(table).to_csv(DEST/"summary.csv", index=False)
    pd.DataFrame([{"model": m, **{k: v for k, v in d.items() if not k.endswith("sha256")}} for m, d in dense.items()]).to_csv(DEST/"dense_direction.csv", index=False)
    extra = {f"{m}_{c}": {k: analyses[(m, c)][k] for k in ("roi_ordering", "mean_edit_rms", "rating_context", "endpoints", "verdict") if k in analyses[(m, c)]} for m in MODELS for c in COHORTS}
    (DEST/"details.json").write_text(json.dumps({"lidc_pairs": {k: pairs[k] for k in ("cutoffs", "eligible_high_low", "pairs", "balance", "median_malignancy_rating", "lidc_halves")}, **extra}, indent=2), encoding="utf-8")
    for name, fig in [("gap_shrinkage", shrinkage_figure(analyses)), ("equal_size", equal_figure(analyses))]:
        for suffix in ("png", "svg"):
            fig.savefig(DEST/f"{name}.{suffix}", dpi=200, facecolor="white")
        plt.close(fig)
    provenance = {"run": "20261203_lung_boundary_replication", "config_sha256": digest(CONFIG), "analysis_code_sha256": digest(Path(__file__).with_name("lung_boundary_replication.py")),
                  "export_code_sha256": digest(Path(__file__)), "scoring": {f"{m}_{c}": public_scoring(s) for (m, c), s in scoring.items()},
                  "random_direction_ids": {m: scoring[(m, "lidc")]["random_direction_ids"] for m in MODELS}, "test_used": False}
    (DEST/"provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("exported", sorted(p.name for p in DEST.iterdir()), hashlib.sha256((DEST/"summary.csv").read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
