import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import distance_transform_edt

import interpretation_api
from sclvmi.context import read_json


HEAT = LinearSegmentedColormap.from_list("heat", np.array([(21, 11, 55), (91, 28, 110), (170, 51, 91), (229, 107, 56), (251, 182, 26), (252, 255, 164)]) / 255)
WINDOWS = {"lung": (-1000, 400), "bone": (-500, 1500)}


def plane(volume, axis, index):
    # Same orientation as the browser viewer: axial anterior up, coronal and sagittal superior up.
    section = np.take(volume, index, axis=axis)
    return section.T[::-1]


def panel(axis_plot, ct, values, mask, spacing, axis, index, scale, window, overlay):
    others = [value for value in range(3) if value != axis]
    extent = [0, ct.shape[others[0]] * spacing[others[0]], 0, ct.shape[others[1]] * spacing[others[1]]]
    axis_plot.imshow(plane(ct, axis, index), cmap="gray", vmin=window[0], vmax=window[1], extent=extent, interpolation="nearest")
    if overlay:
        shown = plane(values, axis, index) / scale
        axis_plot.imshow(np.ma.masked_less_equal(shown, 0), cmap=HEAT, vmin=0, vmax=1, alpha=0.65, extent=extent, interpolation="nearest")
    section = plane(mask, axis, index)
    if section.any():
        axis_plot.contour(section, levels=[0.5], colors=["#74f08c"], linewidths=0.8, extent=extent, origin="upper")
    axis_plot.set_xticks([])
    axis_plot.set_yticks([])


def case_row(axes, spec, item, case, scale):
    source = interpretation_api.SOURCES[(spec["model"], spec["site"])]
    ct, mask, affine = interpretation_api.volume(source, case["case"])
    values, _ = interpretation_api.activity(spec["run_id"], case["case"], item["feature"], "spatial")
    spacing = nib.affines.voxel_sizes(affine)
    peak = np.unravel_index(values.argmax(), values.shape)
    distance = distance_transform_edt(mask < 0.5, sampling=spacing)
    total = values.sum()
    near_share = values[distance <= 4.0].sum() / total if total > 0 else np.nan
    panel(axes[0], ct, values, mask, spacing, 2, peak[2], scale, WINDOWS["lung"], False)
    panel(axes[1], ct, values, mask, spacing, 2, peak[2], scale, WINDOWS["lung"], True)
    panel(axes[2], ct, values, mask, spacing, 1, peak[1], scale, WINDOWS["lung"], True)
    panel(axes[3], ct, values, mask, spacing, 0, peak[0], scale, WINDOWS["lung"], True)
    panel(axes[4], ct, values, mask, spacing, 2, peak[2], scale, WINDOWS["bone"], False)
    centre = np.rint(np.argwhere(mask > 0.5).mean(0)).astype(int) if (mask > 0.5).any() else np.asarray(mask.shape) // 2
    panel(axes[5], ct, values, mask, spacing, 2, centre[2], scale, WINDOWS["lung"], True)
    label = "malignant" if case["malignant"] else "benign"
    group = {"high": "STRONG\n", "low": f"WEAK (pair of {case.get('partner_of')})\n"}.get(case.get("group"), "")
    axes[0].set_ylabel(f"{group}{case['label']} {label}\n{case['diameter_mm']} mm\npeak {distance[peak]:.0f} mm from nodule\nwithin 4 mm: {near_share:.0%}", fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
    return {"case": case["label"], "peak_distance_mm": float(distance[peak]), "share_within_4mm": float(near_share), "maximum": float(values.max())}


def sheet(item, destination, count):
    spec = interpretation_api.entry(item["run_id"])
    table, _, _, _ = interpretation_api.feature_table(item["run_id"])
    scale = max(float(table["maximum"][item["feature"]]), 1e-3)
    cases = item["cases"][:count]
    fig, axes = plt.subplots(len(cases), 6, figsize=(12, 2.1 * len(cases)), squeeze=False)
    rows = [case_row(axes[index], spec, item, case, scale) for index, case in enumerate(cases)]
    for index, title in enumerate(["axial CT at peak", "axial + response", "coronal + response", "sagittal + response", "axial at peak (bone window)", "axial at nodule centre"]):
        axes[0, index].set_title(title, fontsize=8)
    metrics = item["metrics"]
    added = metrics.get("cv_added_auroc")
    header = f"{spec['model']} {spec['site']} feature {item['feature']} ({item['reason']})"
    if added is not None:
        header += f"  |  added AUROC CV {added:.3f}, development {metrics['development_added_auroc']:.3f}"
    fig.suptitle(header, fontsize=9)
    fig.tight_layout()
    fig.savefig(destination / f"{spec['model']}_{spec['site']}_{item['feature']}.png", dpi=110)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--only", help="comma-separated model:site:feature keys")
    args = parser.parse_args()
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    chosen = set(args.only.split(",")) if args.only else None
    summary = {}
    for item in read_json(Path(args.shortlist))["items"]:
        key = f"{item['site']}:{item['feature']}"
        if chosen and key not in chosen:
            continue
        summary[key] = sheet(item, destination, args.cases)
        print(key, summary[key], flush=True)


if __name__ == "__main__":
    main()
