import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap


INK, SECONDARY, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
ROLE = {"chest": "#2a78d6", "control": "#eb6834", "text": "#1baf7a"}
GROUPS = {
    "luna25_chest": ("LUNA25 chest CT", "chest", "o"),
    "lidc_chest": ("LIDC-IDRI chest CT", "chest", "s"),
    "petwb_chest": ("PET/CT chest (PETWB)", "chest", "D"),
    "petwb_abdomen": ("PET/CT abdomen (PETWB)", "control", "^"),
    "petwb_pelvis": ("PET/CT pelvis (PETWB)", "control", "v"),
    "shuffled": ("Voxel-shuffled chest CT", "control", "X"),
    "noise": ("Gaussian noise input", "control", "P"),
    "present": ("Text: 'X .' (36 chest concepts)", "text", "o"),
    "absent": ("Text: 'No X.' (36 chest concepts)", "text", "s"),
    "irrelevant": ("Text: 8 unrelated concepts", "text", "D"),
}
IMAGE_ORDER = ["luna25_chest", "lidc_chest", "petwb_chest", "petwb_abdomen", "petwb_pelvis", "shuffled", "noise"]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": SECONDARY, "text.color": INK,
                         "xtick.color": SECONDARY, "ytick.color": SECONDARY, "axes.titlecolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def save(fig, output, name):
    for suffix in ["png", "svg"]:
        fig.savefig(output / f"{name}.{suffix}", dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def clean(axis):
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)


def scatter_panel(axis, points, labels, counts, title, xlabel, ylabel, label_groups=True):
    order = ["shuffled", "luna25_chest", "lidc_chest", "petwb_chest", "petwb_abdomen", "petwb_pelvis", "noise", "present", "absent", "irrelevant"]
    for group in order:
        chosen = labels == group
        if not chosen.any():
            continue
        name, role, marker = GROUPS[group]
        size = 14 if role == "text" else 5
        axis.scatter(points[chosen, 0], points[chosen, 1], s=size, marker=marker, color=ROLE[role], alpha=0.85 if role == "text" else 0.35, linewidths=0,
                     label=f"{name} (n = {counts[group]:,})", rasterized=True)
    if label_groups:
        # labels at group medians, moved down in steps of 4% of the y range until no earlier label lies within the step
        span = np.ptp(points, 0)
        placed = []
        for group in order:
            chosen = labels == group
            if not chosen.any():
                continue
            centre = np.median(points[chosen], 0).astype(float)
            while any(abs(centre[1] - y) < 0.04 * span[1] and abs(centre[0] - x) < 0.22 * span[0] for x, y in placed):
                centre[1] -= 0.04 * span[1]
            placed.append(tuple(centre))
            axis.annotate(GROUPS[group][0].split(" (")[0], centre, fontsize=6.5, color=INK, ha="center", va="center",
                          bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8})
    axis.set_title(title, loc="left", fontsize=9)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_xticks([])
    axis.set_yticks([])
    clean(axis)


def embedding_maps(analysis, output):
    saved = np.load(analysis / "maps.npz", allow_pickle=False)
    labels = saved["labels"].astype(str)
    counts = pd.Series(labels).value_counts().to_dict()
    variance = saved["pca_variance"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    scatter_panel(axes[0], saved["umap"], labels, counts, "UMAP (cosine, 30 neighbours, min_dist 0.3, seed 20261112)", "UMAP 1", "UMAP 2")
    scatter_panel(axes[1], saved["pca"], labels, counts, "PCA of the same vectors", f"PC 1 ({variance[0]:.0%} of variance)", f"PC 2 ({variance[1]:.0%} of variance)")
    handles, names = axes[0].get_legend_handles_labels()
    for handle in handles:
        handle.set_alpha(1)
        handle.set_sizes([30])
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("FlexiCT-3D-VLM: image embeddings (blue: chest CT, orange: negative controls) and text embeddings (green) in the shared 1,024-d space",
                 x=0.01, ha="left", fontsize=10)
    fig.text(0.01, 0.925, "UMAP keeps neighbourhoods, not distances: the noise and shuffled embeddings are nearly identical vectors (mean-vector norm 0.994-0.9998), "
             "which PCA shows as one tight spot. Distances are read from the cosine figure.", fontsize=7.5, color=SECONDARY)
    save(fig, output, "embedding_map")

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
    for axis, group in zip(axes.ravel(), IMAGE_ORDER + ["present", "absent", "irrelevant"]):
        name, role, marker = GROUPS[group]
        axis.scatter(saved["umap"][:, 0], saved["umap"][:, 1], s=2, color=GRID, linewidths=0, rasterized=True)
        chosen = labels == group
        axis.scatter(saved["umap"][chosen, 0], saved["umap"][chosen, 1], s=10 if role == "text" else 4, marker=marker, color=ROLE[role], linewidths=0, rasterized=True)
        axis.set_title(f"{name}\nn = {int(chosen.sum()):,}", fontsize=8, loc="left")
        axis.set_xticks([])
        axis.set_yticks([])
        clean(axis)
    fig.suptitle("Each group highlighted on the same UMAP (grey: all other points)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, output, "embedding_map_groups")


def gap_and_cosines(analysis, output):
    projections = np.load(analysis / "projections.npz")
    cosines = pd.read_csv(analysis / "cosines.csv").set_index("pairs")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    axis = axes[0]
    rows = [group for group in IMAGE_ORDER + ["present", "absent", "irrelevant"] if group in projections.files]
    for position, group in enumerate(rows):
        values = projections[group]
        role = GROUPS[group][1]
        low, q1, median, q3, high = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
        axis.plot([low, high], [position, position], color=ROLE[role], lw=1)
        axis.plot([q1, q3], [position, position], color=ROLE[role], lw=5, solid_capstyle="butt")
        axis.scatter([median], [position], s=22, color=SURFACE, edgecolor=ROLE[role], zorder=3, lw=1.2)
    axis.set_yticks(range(len(rows)), [f"{GROUPS[group][0]} (n = {len(projections[group]):,})" for group in rows])
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.axvline(0, color=MUTED, lw=0.6)
    axis.grid(axis="x", color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    axis.set_xlabel("projection on the gap direction g = normalise(mean LUNA25 image - mean text)")
    axis.set_title("a  Position along the line joining the two modality means\n(line: full range, bar: middle 50%, circle: median)", loc="left", fontsize=9)
    clean(axis)

    axis = axes[1]
    labels = [("luna25_chest x luna25_chest", "LUNA25 image - LUNA25 image", "chest"), ("text x text", "text - text", "text")]
    labels += [(f"{group} x text", f"{GROUPS[group][0]} - text", GROUPS[group][1]) for group in IMAGE_ORDER if f"{group} x text" in cosines.index]
    for position, (key, name, role) in enumerate(labels):
        row = cosines.loc[key]
        axis.plot([row.q01, row.q99], [position, position], color=ROLE[role], lw=1)
        axis.plot([row.q25, row.q75], [position, position], color=ROLE[role], lw=5, solid_capstyle="butt")
        axis.scatter([row.q50], [position], s=22, color=SURFACE, edgecolor=ROLE[role], zorder=3, lw=1.2)
        axis.annotate(f"{row.q50:.2f}", (row.q99, position), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=SECONDARY)
    axis.set_yticks(range(len(labels)), [name for _, name, _ in labels])
    axis.set_ylim(len(labels) - 0.5, -0.5)
    axis.set_xlim(-0.2, 1.05)
    axis.grid(axis="x", color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    axis.set_xlabel("cosine similarity between unit embeddings (all pairs)")
    axis.set_title("b  Cosine within and between modalities\n(line: 1st-99th percentile, bar: middle 50%, number: median)", loc="left", fontsize=9)
    clean(axis)
    fig.tight_layout()
    save(fig, output, "gap_and_cosines")


def concept_heatmap(analysis, output):
    table = pd.read_csv(analysis / "concept_scores_by_group.csv")
    groups = [group for group in IMAGE_ORDER[1:] if group in set(table.image_group)]
    order = list(dict.fromkeys(table.concept))
    kinds = table.drop_duplicates("concept").set_index("concept").concept_group
    matrix = table.pivot(index="concept", columns="image_group", values="standardised_difference").loc[order, groups]
    limit = float(np.nanmax(np.abs(matrix.to_numpy())))
    cmap = LinearSegmentedColormap.from_list("diverging", ["#1c5cab", "#86b6ef", "#f0efec", "#ec8f8f", "#b8302f"])
    fig, axis = plt.subplots(figsize=(7.4, 11))
    image = axis.imshow(matrix.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iat[row, column]
            axis.text(column, row, f"{value:+.1f}", ha="center", va="center", fontsize=6, color=INK if abs(value) < 0.6 * limit else "#ffffff")
    axis.set_xticks(range(len(groups)), [GROUPS[group][0] for group in groups], rotation=30, ha="right")
    axis.set_yticks(range(len(order)), [f"{concept} ({kinds[concept]})" for concept in order], fontsize=7)
    for boundary in np.flatnonzero(kinds.loc[order].to_numpy()[1:] != kinds.loc[order].to_numpy()[:-1]):
        axis.axhline(boundary + 0.5, color=INK, lw=0.8)
    colourbar = fig.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    colourbar.set_label("(group mean - LUNA25 mean) / LUNA25 SD of the scan score")
    axis.set_title("Concept scores <image, d_c> on each image group, relative to LUNA25 chest CT", loc="left", fontsize=9)
    save(fig, output, "concept_scores_by_group")


def step1_matrix(analysis, output):
    usable = pd.read_csv(analysis / "step1_usable.csv")
    columns = [("scan_primary", "scan level\n20261023"), ("scan_centred", "scan level\ncentred"), ("scan_shuffled", "scan level\nshuffled windows"),
               ("token_primary", "token level\n20261023"), ("token_centred", "token level\ncentred")]
    rows = usable[(usable.group != "control") & ((usable[[name for name, _ in columns]] != "untested").any(axis=1))].reset_index(drop=True)
    fig, axis = plt.subplots(figsize=(6.6, 0.26 * len(rows) + 1.6))
    for row_index, row in rows.iterrows():
        for column_index, (name, _) in enumerate(columns):
            value = row[name]
            if value == "untested" or (name == "scan_shuffled" and row.scan_primary == "untested"):
                continue
            axis.scatter([column_index], [row_index], s=60, marker="o", facecolor=ROLE["chest"] if value == "usable" else SURFACE, edgecolor=ROLE["chest"] if value == "usable" else MUTED, lw=1.1)
    axis.set_xticks(range(len(columns)), [label for _, label in columns])
    axis.xaxis.tick_top()
    axis.set_yticks(range(len(rows)), [f"{row.concept} ({row.group})" for _, row in rows.iterrows()])
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlim(-0.5, len(columns) - 0.5)
    axis.grid(color=GRID, lw=0.5)
    axis.set_axisbelow(True)
    clean(axis)
    axis.spines["bottom"].set_visible(False)
    axis.set_title("Step-1 usable concepts (filled: usable, open: tested, not usable; blank: untested)", loc="left", fontsize=9, pad=34)
    save(fig, output, "step1_variants")


def figures(analysis):
    style()
    output = analysis / "figures"
    output.mkdir(parents=True, exist_ok=True)
    embedding_maps(analysis, output)
    gap_and_cosines(analysis, output)
    concept_heatmap(analysis, output)
    step1_matrix(analysis, output)
    print(json.dumps(sorted(path.name for path in output.iterdir())), flush=True)
