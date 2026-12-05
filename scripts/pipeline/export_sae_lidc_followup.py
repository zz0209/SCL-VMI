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
    config = read_json(ROOT / "configs/sae_lidc_followup.json")
    run = Path(context()[0]["runs"]) / config["run_id"]
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    for name in ["resolution.csv", "probe.csv", "associations_extra_sites.csv", "resolution.png", "resolution.svg", "probe.png", "probe.svg"]:
        shutil.copyfile(run / "analysis" / name, destination / name)
    shutil.copyfile(run / "pages/consistency.csv", destination / "consistency.csv")
    pd.read_csv(ROOT / config["task"]["reader_review"]).to_csv(destination / "reader_decisions.csv", index=False)
    write_json(destination / "provenance.json", {"run_id": config["run_id"], "source_run": config["source_run"], "settings": {key: config[key] for key in ["questions", "written_before_results", "extra_sites", "extra_site_rules", "probe", "pages", "task"]},
                                                 "summary": read_json(run / "analysis/summary.json")["extra_sites"], "configuration_sha256": sha256(ROOT / "configs/sae_lidc_followup.json"),
                                                 "source_sha256": {name: sha256(ROOT / "src/sclvmi" / name) for name in ["sae_lidc_followup.py", "sae_lidc.py", "sae_context.py", "sae_concepts.py", "sae_interp_candidates.py"]},
                                                 "exporter_sha256": sha256(Path(__file__)), "python": platform.python_version(), "created_at": timestamp(), "test_used": False})
    print("EXPORTED", destination, flush=True)


if __name__ == "__main__":
    main()
