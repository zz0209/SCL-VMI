import argparse
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

import interpretation_api
from interpretation_whole import CONFIG, SETTINGS, Encoders, Windows, dictionaries, geometry, orient, valid_positions
from sclvmi.context import ROOT, context, read_json, sha256, timestamp, write_json
from sclvmi.sae import SpatialDictionary


REVIEW = read_json(ROOT / "configs/sae_clinician_review.json")
OUTPUT = Path(context()[0]["runs"]) / REVIEW["run_id"] / "whole_maps"
SCANS = Path(context()[0]["luna25_root"]) / "images" / "luna25_images"


def load_scan(case):
    # RAS voxel grid of the official scan: index axes towards +x (right), +y (anterior), +z (superior) in RAS.
    series = interpretation_api.members().SeriesInstanceUID.iloc[case]
    scan = sitk.ReadImage(str(SCANS / f"{series}.mha"))
    assert np.allclose(scan.GetDirection(), np.eye(3).ravel()), series
    spacing, size, origin = np.asarray(scan.GetSpacing()), np.asarray(scan.GetSize()), np.asarray(scan.GetOrigin())
    volume = np.ascontiguousarray(sitk.GetArrayFromImage(scan).transpose(2, 1, 0)[::-1, ::-1, :].astype(np.float32))
    affine = np.diag(np.append(spacing, 1.0))
    affine[:3, 3] = [-(origin[0] + (size[0] - 1) * spacing[0]), -(origin[1] + (size[1] - 1) * spacing[1]), origin[2]]
    return volume, affine


def page_cases():
    content = read_json(OUTPUT.parent / "review" / "clinician_features.json")
    features = {item["key"]: item for item in content["features"]}
    return {key: (features[key]["run_id"], sorted({case["case"] for case in features[key]["cases"]})) for key in REVIEW["whole_scan_maps"]["features"]}


@torch.inference_mode()
def site_maps(model, site, features, cases, batch_size, page_run):
    spec = SETTINGS["sites"][f"{model}:{site}"]
    seed = read_json(ROOT / "configs/sae_added_value.json")["dictionaries"]["seed"]
    run = dictionaries(model, site, [seed], [])[0][1]
    assert run == page_run, (run, page_run)
    sae = SpatialDictionary(Path(context()[0]["runs"]) / CONFIG["campaign"] / "runs" / run / "dictionary.pt")
    encoders = Encoders(model, random=False)
    first, stop = spec["first"], spec["first"] + spec["count"]
    destination = OUTPUT / f"{model}_{site}"
    destination.mkdir(parents=True, exist_ok=True)
    for number, case in enumerate(cases):
        path = destination / f"case_{case:03d}.npz"
        if path.exists():
            continue
        started = time.monotonic()
        volume, affine = load_scan(case)
        value = geometry(model, site, volume.shape, affine)
        tiles, core = value["tiles"], value["core"]
        coordinates = np.asarray(np.unravel_index(np.arange(int(np.prod(tiles))), tiles)).T
        starts = coordinates * spec["step_mm"] + affine[:3, 3]
        loader = torch.utils.data.DataLoader(Windows(volume, affine, model, starts, spec["window"], spec["window_offset"]), batch_size=batch_size, num_workers=0)
        maps = np.zeros((len(features), *value["shape"]), dtype=np.float32)
        offset = 0
        for batch in loader:
            values = encoders.features("trained", batch.cuda(non_blocking=True))[site][:, :, first:stop, first:stop, first:stop]
            tokens = values.permute(0, 2, 3, 4, 1).reshape(-1, values.shape[1])
            encoded = sae.encode(tokens).reshape(len(batch), *values.shape[2:], -1).permute(0, 4, 1, 2, 3)
            encoded = orient(encoded, value["transform"])[:, features].float().cpu().numpy()
            for index, tile in enumerate(coordinates[offset:offset + len(batch)]):
                begin = tile * core
                lengths = np.minimum(core, value["shape"] - begin)
                maps[(slice(None), *(slice(int(b), int(b + l)) for b, l in zip(begin, lengths)))] = encoded[(index, slice(None), *(slice(0, int(l)) for l in lengths))]
            offset += len(batch)
        if "receptive_field" in spec:
            maps *= valid_positions(value, spec["receptive_field"])[None]
        np.savez_compressed(path, values=maps.astype(np.float16), features=np.asarray(features), origin=value["origin"], spacing=value["spacing"])
        write_json(path.with_suffix(".json"), {"run_id": run, "case": case, "features": features, "shape": value["shape"].tolist(), "origin": value["origin"].tolist(), "spacing": float(value["spacing"]),
                                               "windows": int(offset), "seconds": time.monotonic() - started, "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
        print(f"{model}:{site} case {case} ({number + 1}/{len(cases)}): {offset} windows, {time.monotonic() - started:.0f} s, maxima {maps.reshape(len(features), -1).max(1).round(2).tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="cases per site for a smoke run")
    args = parser.parse_args()
    by_site = {}
    for key, (run, cases) in page_cases().items():
        model, site, feature = key.split(":")
        entry = by_site.setdefault((model, site), {"features": [], "cases": set(), "run": run})
        assert entry["run"] == run
        entry["features"].append(int(feature))
        entry["cases"].update(cases)
    for (model, site), entry in by_site.items():
        cases = sorted(entry["cases"])[:args.limit] if args.limit else sorted(entry["cases"])
        site_maps(model, site, sorted(entry["features"]), cases, args.batch_size, entry["run"])


if __name__ == "__main__":
    main()
