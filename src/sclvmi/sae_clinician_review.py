from pathlib import Path

import numpy as np
import pandas as pd

from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .sae_interp_candidates import entries
from .sae_interp_profiles import profile_members


CONFIG_PATH = ROOT / "configs/sae_clinician_review.json"
REGIONS = ["nodule", "ring", "far"]


def viewer_labels(viewers):
    counters, labels = {"discovery": 0, "confirmation": 0}, []
    for row in viewers.itertuples():
        counters[row.viewer_split] += 1
        labels.append(f"{'D' if row.viewer_split == 'discovery' else 'C'}{counters[row.viewer_split]:03d}")
    return labels


def target_values(arrays, feature, kind, rows, train):
    if kind == "window":
        return np.maximum(arrays["trained_nodule"][rows, feature], arrays["trained_surroundings"][rows, feature]).astype(np.float64), "window maximum"
    means = arrays["trained_region_mean"][:, :2, feature].astype(np.float64)
    region = int(np.argmax(np.nanmean(means[train], axis=0)))
    # A patient without a position in the region has no activation there.
    return np.nan_to_num(means[rows, region], nan=0.0), f"{REGIONS[region]} region mean"


def low_partners(target, log_volume, high, count, neighbours):
    used, partners = set(int(index) for index in high), []
    for index in high[:count]:
        candidates = np.asarray([value for value in range(len(target)) if value not in used])
        distance = np.abs(log_volume[candidates] - log_volume[index])
        nearest = candidates[np.argsort(distance, kind="stable")[:neighbours]]
        order = np.lexsort((np.abs(log_volume[nearest] - log_volume[index]), target[nearest]))
        chosen = int(nearest[order[0]])
        partners.append((chosen, int(index)))
        used.add(chosen)
    return partners


def main():
    config = read_json(CONFIG_PATH)
    seed = read_json(ROOT / "configs/sae_added_value.json")["dictionaries"]["seed"]
    storage, _, _ = context()
    runs = Path(storage["runs"])
    root = runs / config["inputs"]["campaign"]
    values_run = runs / config["inputs"]["values_run"]
    output = runs / config["run_id"]
    members = profile_members(root)
    position = {value: index for index, value in enumerate(members.identifier)}
    train = (members.split == "train").to_numpy()
    viewers = pd.read_csv(root / "viewer_members.csv", dtype={"PatientID": str})
    labels = viewer_labels(viewers)
    rows = np.asarray([position[value] for value in viewers.identifier])
    references = pd.read_csv(root / "nodule_references.csv", dtype={"PatientID": str}).set_index("identifier").loc[viewers.identifier]
    log_volume = np.log(references.volume_mm3.to_numpy(dtype=np.float64))
    added = pd.read_csv(values_run / "features.csv")
    added = added[added.encoder == "trained"].set_index(["site", "feature"])
    rules = config["cases"]
    items, loaded = [], {}
    for spec in config["features"]:
        model, site, feature = spec["key"].split(":")
        name, feature = f"{model}:{site}", int(feature)
        if name not in loaded:
            identity = read_json(values_run / "values" / f"{model}_{site}.json")["identity"]
            assert identity["members"] == members.identifier.tolist(), name
            with np.load(values_run / "values" / f"{model}_{site}.npz") as saved:
                loaded[name] = {key: saved[key] for key in ["trained_nodule", "trained_surroundings", "trained_region_mean"]}
        target, description = target_values(loaded[name], feature, spec["target"], rows, train)
        high = np.argsort(-target, kind="stable")[:rules["high"]]
        assert target[high].min() > 0, (spec["key"], target[high])
        partners = low_partners(target, log_volume, high, rules["low"], 10)

        def case(index, group, partner=None):
            row = viewers.iloc[index]
            entry = {"case": int(index), "label": labels[index], "split": row.viewer_split, "malignant": int(row.label), "group": group,
                     "diameter_mm": round(float(references.maximum_diameter_mm.iloc[index]), 1), "volume_mm3": round(float(references.volume_mm3.iloc[index]), 1), "target": float(target[index])}
            if partner is not None:
                entry["partner_of"] = labels[partner]
            return entry

        cases = [case(int(index), "high") for index in high] + [case(low, "low", partner) for low, partner in partners]
        metrics = added.loc[(name, feature)].to_dict() if (name, feature) in added.index else {}
        metrics = {key: (None if isinstance(value, float) and not np.isfinite(value) else value) for key, value in metrics.items()}
        items.append({"site": name, "feature": feature, "key": spec["key"], "group": spec["group"], "reason": spec["group"], "target": description, "evidence": spec["evidence"],
                      "run_id": entries(root, model, site, seed)["trained"]["run_id"], "metrics": metrics, "cases": cases})
        pairs = [(round(float(references.volume_mm3.iloc[partner])), round(float(references.volume_mm3.iloc[low]))) for low, partner in partners]
        print(f"{spec['key']}: {description}; high targets {target[high].min():.3f}-{target[high].max():.3f}; "
              f"low targets {[round(float(target[low]), 3) for low, _ in partners]}; volume pairs (high, low) mm3 {pairs}", flush=True)
    write_json(output / "cases.json", {"items": items, "created_at": timestamp(), "code_sha256": sha256(Path(__file__)), "config_sha256": sha256(CONFIG_PATH), "test_used": False})
    print(f"{len(items)} features written to {output / 'cases.json'}", flush=True)


if __name__ == "__main__":
    main()
