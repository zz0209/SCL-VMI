import argparse
import base64
import gzip
import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import interpretation_api
import review_api
from sclvmi.context import timestamp


# The same thread count as server.py, so that the float32 encoder sums run in the same order and the stored responses equal the served ones bit for bit.
torch.set_num_threads(2)
HERE = Path(__file__).parent
STATIC = HERE / "static"
OFFLINE = HERE / "offline_review"
BUNDLES = review_api.REVIEW.parent / "offline_bundles"
REVIEW_SCRIPT = '  <script src="static/review.js" defer></script>\n'
OFFLINE_HEAD = '  <link rel="stylesheet" href="static/offline.css">\n  <script src="static/offline.js"></script>\n  <script src="data/content.js"></script>\n'
STATIC_FILES = {"static/review.js": STATIC / "review.js", "static/review.css": STATIC / "review.css", "static/whole-renderer.js": STATIC / "whole-renderer.js",
                "static/offline.js": OFFLINE / "offline.js", "static/offline.css": OFFLINE / "offline.css", "START_HERE.html": OFFLINE / "START_HERE.html", "README.txt": OFFLINE / "README.txt"}
SOURCES = [
    {"name": "The LUNA25 Challenge: Public Training and Development set - Imaging Data", "version": "1.0.0", "doi": "10.5281/zenodo.14223624", "license": "CC BY 4.0", "use": "CT images"},
    {"name": "The LUNA25 Challenge: Public Training and Development set - Annotation Data", "version": "1.0.0", "doi": "10.5281/zenodo.14673658", "license": "CC BY-NC 4.0", "use": "nodule positions and diagnoses"},
]


def packed(array, dtype):
    # Bytes in the order the review server sends them, gzip-compressed and base64-encoded so that a page opened from disk can read them through a script tag.
    return base64.b64encode(gzip.compress(np.ascontiguousarray(array, dtype=dtype).tobytes(), compresslevel=9, mtime=0)).decode("ascii")


def unpacked(text, dtype):
    return np.frombuffer(gzip.decompress(base64.b64decode(text)), dtype=dtype)


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_bytes(data)
    partial.replace(path)


def data_script(key, value):
    return f"REVIEW_BUNDLE.add({json.dumps(key)},{json.dumps(value, separators=(',', ':'))});\n".encode("utf-8")


def read_data_script(path):
    text = path.read_text(encoding="utf-8")
    prefix = "REVIEW_BUNDLE.add("
    assert text.startswith(prefix) and text.endswith(");\n"), path
    key, value = json.loads("[" + text[len(prefix):-3] + "]")
    return key, value


def crop_name(source, case):
    return f"{source}_{case:03d}"


def bundle_content(bundle_id, limit):
    content = review_api.content()
    features = content["features"][:limit] if limit else content["features"]
    keys = {item["key"] for item in features}
    listed = []
    for index, item in enumerate(features, 1):
        cases = [{**entry, "files": {"crop": f"data/crops/{crop_name(item['source'], entry['case'])}.js", "map": f"data/maps/f{index:02d}_c{entry['case']:03d}.js",
                                     "locator": f"data/locator/{crop_name(item['source'], entry['case'])}.png"}} for entry in item["cases"]]
        listed.append({**item, "cases": cases})
    whole = [key for key in review_api.SETTINGS["whole_scan_maps"]["features"] if key in keys]
    return {**content, "features": listed, "whole_scan_features": whole, "bundle": {"id": bundle_id, "review_run": review_api.SETTINGS["run_id"], "created_at": timestamp()}}


def build(output, bundle_id, limit):
    assert not output.exists(), f"{output} already exists"
    staging = output.with_name(output.name + ".partial")
    # A partial build is continued: finished data files are kept and only missing ones are written.
    staging.mkdir(parents=True, exist_ok=True)
    content = bundle_content(bundle_id, limit)
    whole = set(content["whole_scan_features"])
    crops = sorted({(item["source"], entry["case"]) for item in content["features"] for entry in item["cases"]})
    for number, (source, case) in enumerate(crops, 1):
        name = crop_name(source, case)
        script_path, locator_path = staging / "data/crops" / f"{name}.js", staging / "data/locator" / f"{name}.png"
        if not script_path.exists():
            ct, mask, _, _ = review_api.context_volume(source, case)
            write_atomic(script_path, data_script(f"data/crops/{name}.js", {"ct": packed(ct, "<i2"), "mask": packed(mask, "u1")}))
        if not locator_path.exists():
            write_atomic(locator_path, review_api.locator(source, case))
        print(f"crop {number}/{len(crops)} {name}: {script_path.stat().st_size / 2**20:.1f} MiB", flush=True)
    pairs = [(index, item, entry) for index, item in enumerate(content["features"], 1) for entry in item["cases"]]
    for number, (index, item, entry) in enumerate(pairs, 1):
        relative = entry["files"]["map"]
        path = staging / relative
        if not path.exists():
            run, case, feature = item["run_id"], entry["case"], item["feature"]
            values, _ = interpretation_api.activity(run, case, feature, "spatial")
            record = {"meta": review_api.context_meta(run, case, feature), "activity": packed(np.pad(values, 1), "<f4")}
            if item["key"] in whole:
                record["scan_meta"] = review_api.scan_map_meta(run, case, feature)
                record["scan"] = packed(review_api.scan_map(run, case, feature)[0], "<f4")
            write_atomic(path, data_script(relative, record))
        print(f"map {number}/{len(pairs)} feature {index} ({item['key']}) case {entry['case']}", flush=True)
    write_atomic(staging / "data/content.js", f"REVIEW_BUNDLE.setContent({json.dumps(content, ensure_ascii=False, separators=(',', ':'))});\n".encode("utf-8"))
    page = (STATIC / "review.html").read_text(encoding="utf-8")
    assert page.count(REVIEW_SCRIPT) == 1, "review.html no longer loads static/review.js in the expected line"
    write_atomic(staging / "review.html", page.replace(REVIEW_SCRIPT, OFFLINE_HEAD + REVIEW_SCRIPT).encode("utf-8"))
    for relative, source in STATIC_FILES.items():
        write_atomic(staging / relative, source.read_bytes())
    files = sorted(path for path in staging.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest = {"bundle": bundle_id, "review_run": review_api.SETTINGS["run_id"], "created_at": content["bundle"]["created_at"], "features": len(content["features"]),
                "case_slots": len(pairs), "crops": len(crops), "data_sources": SOURCES,
                "files": [{"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]}
    write_atomic(staging / "manifest.json", json.dumps(manifest, indent=1).encode("utf-8"))
    staging.rename(output)
    archive = output.with_suffix(".zip")
    partial = archive.with_name(archive.name + ".tmp")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in sorted(item for item in output.rglob("*") if item.is_file()):
            handle.write(path, f"{bundle_id}/{path.relative_to(output).as_posix()}")
    partial.replace(archive)
    total = sum(item["bytes"] for item in manifest["files"])
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"bundle {output}: {len(manifest['files']) + 1} files, {total / 2**20:.0f} MiB; archive {archive}: {archive.stat().st_size / 2**20:.0f} MiB, sha256 {digest}", flush=True)


def fetch(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def check(bundle, server):
    # Every stored array and metadata record must equal what the running review server returns for the same request.
    content = json.loads(read_text_payload(bundle / "data/content.js", "REVIEW_BUNDLE.setContent("))
    served = json.loads(fetch(f"{server}/api/review/content"))
    # Title, introduction, groups and the priority order; whole_scan_features is limited to the bundled features in a smoke build.
    assert {key: value for key, value in content.items() if key not in ("features", "whole_scan_features", "bundle")} == {key: value for key, value in served.items() if key not in ("features", "whole_scan_features")}
    for item, reference in zip(content["features"], served["features"]):
        assert {key: value for key, value in item.items() if key != "cases"} == {key: value for key, value in reference.items() if key != "cases"}, item["key"]
        assert [{key: value for key, value in entry.items() if key != "files"} for entry in item["cases"]] == reference["cases"][:len(item["cases"])], item["key"]
    checked = set()
    for item in content["features"]:
        for entry in item["cases"]:
            query = f"run={item['run_id']}&case={entry['case']}&feature={item['feature']}"
            if entry["files"]["crop"] not in checked:
                _, volume = read_data_script(bundle / entry["files"]["crop"])
                assert unpacked(volume["ct"], "<i2").tobytes() == fetch(f"{server}/api/review/context/ct/{item['source']}/{entry['case']}"), entry["files"]["crop"]
                assert unpacked(volume["mask"], "u1").tobytes() == fetch(f"{server}/api/review/context/mask/{item['source']}/{entry['case']}"), entry["files"]["crop"]
                assert (bundle / entry["files"]["locator"]).read_bytes() == fetch(f"{server}/api/review/locator/{item['source']}/{entry['case']}"), entry["files"]["locator"]
                checked.add(entry["files"]["crop"])
            _, record = read_data_script(bundle / entry["files"]["map"])
            assert record["meta"] == json.loads(fetch(f"{server}/api/review/context/meta?{query}")), entry["files"]["map"]
            assert unpacked(record["activity"], "<f4").tobytes() == fetch(f"{server}/api/review/context/activity?{query}"), entry["files"]["map"]
            if item["key"] in content["whole_scan_features"]:
                assert record["scan_meta"] == json.loads(fetch(f"{server}/api/review/context/scanmap/meta?{query}")), entry["files"]["map"]
                assert unpacked(record["scan"], "<f4").tobytes() == fetch(f"{server}/api/review/context/scanmap?{query}"), entry["files"]["map"]
            print(f"checked feature {item['key']} case {entry['case']}", flush=True)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        assert hashlib.sha256((bundle / item["path"]).read_bytes()).hexdigest() == item["sha256"], item["path"]
    print(f"bundle {bundle.name}: {len(checked)} crops and {sum(len(item['cases']) for item in content['features'])} case responses equal the server; {len(manifest['files'])} file hashes match", flush=True)


def read_text_payload(path, prefix):
    text = path.read_text(encoding="utf-8")
    assert text.startswith(prefix) and text.endswith(");\n"), path
    return text[len(prefix):-3]


def import_answers(path, target):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["review_run"] == review_api.SETTINGS["run_id"], f"answers belong to {data['review_run']}"
    known = {item["key"] for item in review_api.content()["features"]}
    existing = set()
    if target.exists():
        with open(target, encoding="utf-8") as handle:
            existing = {(record["reviewer"], record["feature"], record["saved_at"]) for record in map(json.loads, handle)}
    lines = []
    for record in data["records"]:
        assert record["feature"] in known, record["feature"]
        answer = review_api.Answer.model_validate({key: value for key, value in record.items() if key in review_api.Answer.model_fields})
        key = (answer.reviewer.strip(), answer.feature, record["saved_at"])
        if key in existing:
            continue
        existing.add(key)
        lines.append({**answer.model_dump(), "reviewer": key[0], "saved_at": record["saved_at"], "bundle": data["bundle"], "imported_at": timestamp()})
    with open(target, "a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{path.name}: {len(lines)} new answers appended to {target}, {len(data['records']) - len(lines)} already present", flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--output", type=Path)
    build_parser.add_argument("--features", type=int, default=0, help="first N features only (smoke test)")
    check_parser = commands.add_parser("check")
    check_parser.add_argument("bundle", type=Path)
    check_parser.add_argument("--server", default="http://127.0.0.1:8773")
    import_parser = commands.add_parser("import")
    import_parser.add_argument("answers", type=Path)
    import_parser.add_argument("--into", type=Path, default=review_api.REVIEW / "answers.jsonl", help="answers file to append to (default: the review run's answers.jsonl)")
    args = parser.parse_args()
    if args.command == "build":
        bundle_id = f"SCL-VMI_feature_review_{datetime.now().strftime('%Y%m%d')}" + (f"_smoke{args.features}" if args.features else "")
        build(args.output or BUNDLES / bundle_id, bundle_id, args.features)
    elif args.command == "check":
        check(args.bundle, args.server)
    else:
        import_answers(args.answers, args.into)


if __name__ == "__main__":
    main()
