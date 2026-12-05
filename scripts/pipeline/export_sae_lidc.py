import argparse
import platform
import shutil
from pathlib import Path

import pandas as pd

from sclvmi.context import ROOT, context, read_json, sha256, timestamp, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(ROOT / "configs/sae_lidc.json")
    storage = context()[0]
    analysis = Path(storage["runs"]) / config["run_id"] / "analysis"
    nodules = read_json(Path(storage["preprocessed"]) / "lidc" / config["run_id"] / "nodules.json")
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    for name in ["associations.csv", "clear_features.csv", "clear_summary.csv", "prespecified.csv", "ceiling.csv", "ratings.png", "ratings.svg", "prespecified.png", "prespecified.svg"]:
        shutil.copyfile(analysis / name, destination / name)
    summary = read_json(analysis / "summary.json")
    associations = pd.read_csv(analysis / "associations.csv")
    ceiling = pd.read_csv(analysis / "ceiling.csv").set_index("rating")
    sites = []
    for site, item in summary["sites"].items():
        for encoder in ["trained", "random"]:
            sites.append({"site": site, "encoder": encoder, "nodules": item["nodules"], "stable_features": item["stable"][encoder], "analysed_features": item["active"][encoder],
                          "selected_pairs": item["selected_pairs"].get(encoder, 0), "confirmed_pairs": item["confirmed_pairs"].get(encoder, 0),
                          "confirmed_pairs_per_analysed_feature": round(item["confirmed_pairs_per_active_feature"][encoder], 3), "clear_features": len(item["clear_features"]) if encoder == "trained" else None})
    pd.DataFrame(sites).to_csv(destination / "site_summary.csv", index=False)
    ratings = []
    for (site, rating), group in associations.groupby(["site", "rating"], sort=False):
        row = {"site": site, "rating": rating, "radiologist_agreement": ceiling.loc[rating, "reader_vs_others_size_adjusted_rho"]}
        for encoder in ["trained", "random"]:
            confirmed = group[(group.encoder == encoder) & group.active & group.confirmed]
            row[f"{encoder}_confirmed"] = len(confirmed)
            row[f"{encoder}_largest_abs_rho"] = round(confirmed.confirmation_rho.abs().max(), 3) if len(confirmed) else None
        row["clear_pairs"] = int(group.clear.sum())
        ratings.append(row)
    pd.DataFrame(ratings).to_csv(destination / "rating_summary.csv", index=False)
    write_json(destination / "provenance.json", {"run_id": config["run_id"], "settings": {key: config[key] for key in ["question", "written_before_results", "sites", "reference_seed", "nodules", "crop", "ratings", "contact", "split", "activation", "association", "ceiling", "classifier_effect", "clear_feature", "prespecified"]},
                                                 "nodules": {key: nodules[key] for key in ["scans", "scans_with_eligible_nodules", "scans_excluded", "exclusion_reasons", "nodules", "patients", "members", "halves", "readers_per_member"]},
                                                 "sites": summary["sites"], "configuration_sha256": sha256(ROOT / "configs/sae_lidc.json"),
                                                 "source_sha256": {name: sha256(ROOT / "src/sclvmi" / name) for name in ["sae_lidc.py", "sae_context.py", "sae_concepts.py", "sae_interp_candidates.py", "nodule_context.py", "nodule_mask.py"]},
                                                 "exporter_sha256": sha256(Path(__file__)), "python": platform.python_version(), "created_at": timestamp(), "test_used": False})
    print("EXPORTED", destination, flush=True)


if __name__ == "__main__":
    main()
