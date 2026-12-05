import argparse
import platform
import shutil
from pathlib import Path

from sclvmi.context import ROOT, context, read_json, sha256, timestamp, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(ROOT / "configs/sae_radiomics.json")
    run = Path(context()[0]["runs"]) / config["run_id"]
    analysis = run / "analysis"
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    for name in ["categories.csv", "explanations.csv", "trained_features.csv", "review_list.csv", "radiomics_groups.csv", "explained_variance.png", "explained_variance.svg", "review.png", "review.svg"]:
        shutil.copyfile(analysis / name, destination / name)
    summary, review = read_json(analysis / "summary.json"), read_json(analysis / "review.json")
    effects = {site: read_json(run / f"effects_{site.replace(':', '_')}.json") for site in config["sites"]}
    write_json(destination / "provenance.json", {"run_id": config["run_id"], "campaign": config["campaign"], "candidate_run": config["candidate_run"], "members": config["members"],
                                                 "settings": {key: config[key] for key in ["spacing_mm", "regions", "region_rule", "pyradiomics", "classes", "contact", "sites", "reference_seed", "activation_statistics", "activation_rule", "analysis", "review", "effects"]},
                                                 "radiomics_features": summary["radiomics_features"], "radiomics_groups": summary["radiomics_groups"], "null_thresholds": summary["null"], "review_counts": review["counts"],
                                                 "effects": {site: {key: value for key, value in item.items() if key in ["dictionary", "patients", "stable_features", "top", "first_order_vs_exact_correlation", "max_probability_difference_torch_vs_classifier"]} for site, item in effects.items()},
                                                 "configuration_sha256": sha256(ROOT / "configs/sae_radiomics.json"), "source_sha256": {name: sha256(ROOT / "src/sclvmi" / name) for name in ["sae_radiomics.py", "nodule_context.py", "nodule_mask.py", "sae_concepts.py", "sae_sites.py"]},
                                                 "exporter_sha256": sha256(Path(__file__)), "python": platform.python_version(), "created_at": timestamp(), "test_used": False})
    print("EXPORTED", destination, flush=True)


if __name__ == "__main__":
    main()
