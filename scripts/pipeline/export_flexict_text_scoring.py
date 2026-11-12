import argparse
import shutil
from pathlib import Path

import pandas as pd

from sclvmi.context import ROOT, context, read_json, sha256, timestamp, write_json


def table(source, destination):
    frame = pd.read_csv(source)
    assert not frame.astype(str).apply(lambda column: column.str.contains(r":\\|^/", regex=True)).any().any(), source
    assert not {"identifier", "PatientID", "SeriesInstanceUID", "record"} & set(frame.columns), source
    frame.to_csv(destination, index=False)
    return len(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/20261112_flexict_text_scoring")
    args = parser.parse_args()
    config = read_json(ROOT / "configs/flexict_text_scoring.json")
    run = Path(context()[0]["runs"]) / config["run_id"]
    args.output.mkdir(parents=True, exist_ok=True)
    report, audit = read_json(run / "report/summary.json"), read_json(run / "audit.json")
    assert not report["test_used"]
    rows = {name: table(run / "report" / name, args.output / name)
            for name in ["method_summary.csv", "concept_status.csv", "tests_all_methods.csv", "text_phrases.csv", "text_directions.csv"]}
    for stem in ["method_summary", "concept_matrix_primary", "concept_matrix_specific"]:
        for extension in ["png", "svg"]:
            shutil.copyfile(run / "report" / f"{stem}.{extension}", args.output / f"{stem}.{extension}")
    naming = {}
    for method in report["naming_selected_methods"]:
        summary = read_json(run / "naming" / method / "summary.json")
        rows[f"w20_naming_{method}.csv"] = table(run / "naming" / method / "features.csv", args.output / f"w20_naming_{method}.csv")
        naming[method] = {key: summary[key] for key in ["stable_features", "token_concepts", "scan_concepts", "named_features", "names", "reference_passing_before_cross_seed", "best_direction_quantiles"]}
    write_json(args.output / "summary.json", {
        "run": config["run_id"], "base_run": config["base_run"], "methods": list(config["methods"]), "reference_reproduction": report["reference_reproduction"], "text": report["text"],
        "audit": {key: audit[key] for key in ["eos_token_id", "last_token_is_eos_dynamic", "last_token_is_eos_released_call", "example_tokens", "same_token_ids",
                                               "embedding_max_abs_difference_released_call_float32", "embedding_max_abs_difference_released_call_autocast_float16",
                                               "text_backbone_tensors", "text_backbone_relative_change", "text_backbone_tensors_unchanged", "text_projection", "qwen_revision"]},
        "counts": report["counts"], "naming_selected_methods": report["naming_selected_methods"], "naming": naming,
        "rules": {key: config[key] for key in ["methods", "variants", "naming_rerun", "unchanged_from_base"]}, "test_used": False})
    write_json(args.output / "provenance.json", {"run": config["run_id"], "base_run": config["base_run"], "rows": rows,
                                                 "sources": {"report": {"created_at": report["created_at"], "code_sha256": report["code_sha256"], "config_sha256": report["config_sha256"]},
                                                             "audit": {"created_at": audit["created_at"], "code_sha256": audit["code_sha256"], "config_sha256": audit["config_sha256"]}},
                                                 "export_config_sha256": sha256(ROOT / "configs/flexict_text_scoring.json"), "exported_at": timestamp(), "test_used": False})
    print("EXPORTED", args.output, rows, flush=True)


if __name__ == "__main__":
    main()
