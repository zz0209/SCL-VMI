import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import interpretation_api
import review_api
from sclvmi.context import ROOT, context, read_json, timestamp, write_json


CONFIG = read_json(ROOT / "configs/sae_model_review.json")
OUTPUT = Path(context()[0]["runs"]) / CONFIG["run_id"]
SETTINGS = CONFIG["images"]
STEP = review_api.CONTEXT_STEP
CLOSE_VOXELS = round(80 / STEP)
HEAT = np.asarray([(21, 11, 55), (91, 28, 110), (170, 51, 91), (229, 107, 56), (251, 182, 26), (252, 255, 164)], dtype=np.float64)
OPACITY = 0.65
PLAIN_SOURCE = "vista"
LETTERS = [("R", "A"), ("R", "S"), ("A", "S")]
FONT = ImageFont.load_default(size=15)


def heat(t):
    s = np.clip(t, 0.0, 0.99999) * 5.0
    index = np.floor(s).astype(int)
    fraction = (s - index)[..., None]
    return np.floor(HEAT[index] * (1 - fraction) + HEAT[index + 1] * fraction + 0.5)


def planes(volume, centre):
    # RAS index grid; radiological orientation as in sae_autointerp.planes and the review page.
    x, y, z = centre
    return [volume[:, :, z][::-1, ::-1].T, volume[:, y, :][::-1, ::-1].T, volume[x, :, :][::-1, ::-1].T]


def plane_points(points, centre, shape):
    # (x, y, z) context indices -> (row, column) per plane, matching planes().
    x, y, z = np.asarray(points, dtype=np.float64).T
    nx, ny, nz = shape
    return [np.stack([ny - 1 - y, nx - 1 - x], 1), np.stack([nz - 1 - z, nx - 1 - x], 1), np.stack([nz - 1 - z, ny - 1 - y], 1)]


def field(volume, centre, half, fill):
    padded = np.pad(volume, half, constant_values=fill)
    x, y, z = (np.asarray(centre) + half).tolist()
    return padded[x - half:x + half, y - half:y + half, z - half:z + half]


def grey(section, window):
    low, high = window
    return np.clip((section - low) / (high - low) * 255.0, 0, 255)


def annotate(image, letters, bar_mm, pixels_per_mm):
    draw = ImageDraw.Draw(image)
    size = image.height
    draw.rectangle([8, size - 12, 8 + bar_mm * pixels_per_mm, size - 9], fill=(255, 255, 255))
    draw.text((3, size // 2 - 8), letters[0], fill=(255, 220, 0), font=FONT)
    draw.text((size // 2 - 4, 2), letters[1], fill=(255, 220, 0), font=FONT)


def to_panel(rgb, size):
    return Image.fromarray(np.ascontiguousarray(rgb).astype(np.uint8)).resize((size, size), Image.NEAREST if rgb.shape[0] >= size else Image.BILINEAR)


def sheet(rows, size):
    gap = 4
    canvas = Image.new("RGB", (3 * size + 2 * gap, len(rows) * size + (len(rows) - 1) * gap), (70, 70, 70))
    for index, row in enumerate(rows):
        for column, panel in enumerate(row):
            canvas.paste(panel, (column * (size + gap), index * (size + gap)))
    return canvas


def nodule_centre(mask):
    # The cube is centred on the nodule centroid; a nodule of a few millimetres can vanish when its mask is mapped to the 1.25 mm grid.
    if not mask.any():
        return (review_api.CONTEXT_SIZE // 2,) * 3
    return tuple(int(value) for value in np.rint(np.argwhere(mask > 0).mean(0)))


def plain_image(case):
    ct, mask, _, _ = review_api.context_volume(PLAIN_SOURCE, case)
    size, windows = SETTINGS["panel_pixels"], SETTINGS["windows_hu"]
    centre = nodule_centre(mask)
    close = field(ct.astype(np.float32), centre, CLOSE_VOXELS // 2, review_api.OUTSIDE_SCAN_HU)
    middle = (CLOSE_VOXELS // 2,) * 3
    rows = []
    for window in ["lung", "tissue"]:
        row = []
        for section, letters in zip(planes(close, middle), LETTERS):
            panel = to_panel(np.repeat(grey(section, windows[window])[..., None], 3, 2), size)
            annotate(panel, letters, 10, size / 80)
            row.append(panel)
        rows.append(row)
    row = []
    for section, point, letters in zip(planes(ct.astype(np.float32), centre), plane_points([centre], centre, ct.shape), LETTERS):
        panel = to_panel(np.repeat(grey(section, windows["lung"])[..., None], 3, 2), size)
        scale = size / section.shape[0]
        radius = 12 / STEP * scale
        r, c = point[0] * scale + scale / 2
        ImageDraw.Draw(panel).ellipse([c - radius, r - radius, c + radius, r + radius], outline=(116, 240, 140), width=2)
        annotate(panel, letters, 50, size / (ct.shape[0] * STEP))
        row.append(panel)
    rows.append(row)
    return sheet(rows, size), centre


def response_on_context(run, case, feature, source):
    ct, mask, origin, affine = review_api.context_volume(source, case)
    values, _ = interpretation_api.activity(run, case, feature, "spatial")
    _, valid, native_affine = interpretation_api.feature_native(run, case, feature)
    grid = np.indices(ct.shape, dtype=np.float64).reshape(3, -1)
    context_affine = np.diag([STEP] * 3 + [1.0])
    context_affine[:3, 3] = origin
    to_crop = np.linalg.inv(affine) @ context_affine
    index = np.rint(to_crop[:3, :3] @ grid + to_crop[:3, 3:4]).astype(int)
    inside = np.all((index >= 0) & (index < np.asarray(values.shape)[:, None]), 0)
    mapped = np.zeros(index.shape[1], dtype=np.float32)
    mapped[inside] = values[tuple(index[:, inside])]
    positions = np.argwhere(valid)
    box = review_api.box_in_context(native_affine, positions.min(0) - 0.5, positions.max(0) + 0.5, origin)
    peak = np.clip(np.rint(((affine @ np.append(np.unravel_index(values.argmax(), values.shape), 1.0))[:3] - origin) / STEP), 0, review_api.CONTEXT_SIZE - 1).astype(int)
    return ct.astype(np.float32), mask, mapped.reshape(ct.shape), np.asarray(box), tuple(peak.tolist()), float(values.max())


def outline(panel_mask, scale):
    edge = panel_mask & ~(np.roll(panel_mask, 1, 0) & np.roll(panel_mask, -1, 0) & np.roll(panel_mask, 1, 1) & np.roll(panel_mask, -1, 1))
    return np.argwhere(edge) * scale + scale / 2


def overlay_panel(section, response, mask_section, box_rect, scale_value, threshold, size, letters, bar_mm, field_mm):
    base = np.repeat(grey(section, SETTINGS["windows_hu"]["lung"])[..., None], 3, 2)
    t = response / scale_value
    alpha = np.where((response > 0) & (t >= threshold), OPACITY, 0.0)[..., None]
    rgb = base * (1 - alpha) + heat(t) * alpha
    panel = to_panel(rgb, size)
    scale = size / section.shape[0]
    draw = ImageDraw.Draw(panel)
    for r, c in outline(mask_section > 0, scale):
        draw.rectangle([c - 1, r - 1, c + 1, r + 1], fill=(116, 240, 140))
    if box_rect is not None:
        (r0, c0), (r1, c1) = box_rect
        draw.rectangle([c0 * scale, r0 * scale, (c1 + 1) * scale, (r1 + 1) * scale], outline=(251, 182, 26), width=2)
    annotate(panel, letters, bar_mm, size / field_mm)
    return panel


def box_rects(box, point, shape):
    # Rectangle of the computed region in each plane through point, or None when the plane misses it.
    low, high = box
    rects = []
    corners = plane_points([low, high], point, shape)
    for axis, rc in zip([2, 1, 0], corners):
        if not (low[axis] - 0.5 <= point[axis] <= high[axis] + 0.5):
            rects.append(None)
            continue
        rects.append((rc.min(0), rc.max(0)))
    return rects


def overlay_image(item, case):
    ct, mask, response, box, peak, maximum = response_on_context(item["run_id"], case, item["feature"], item["source"])
    table, _, _, _ = interpretation_api.feature_table(item["run_id"])
    scale_value = max(float(table["maximum"][item["feature"]]), 1e-3)
    threshold = item["threshold"] or 0.0
    size = SETTINGS["panel_pixels"]
    centre = nodule_centre(mask)
    point = peak if maximum > 0 else centre
    row = [overlay_panel(section, part, mask_part, rect, scale_value, threshold, size, letters, 50, ct.shape[0] * STEP)
           for section, part, mask_part, rect, letters in zip(planes(ct, point), planes(response, point), planes(mask, point), box_rects(box, point, ct.shape), LETTERS)]
    half = CLOSE_VOXELS // 2
    close_ct, close_response = field(ct, centre, half, review_api.OUTSIDE_SCAN_HU), field(response, centre, half, 0.0)
    close_mask = field(mask, centre, half, 0)
    shifted = box - (np.asarray(centre) - half)
    middle = (half,) * 3
    close = [overlay_panel(section, part, mask_part, rect, scale_value, threshold, size, letters, 10, 80)
             for section, part, mask_part, rect, letters in zip(planes(close_ct, middle), planes(close_response, middle), planes(close_mask, middle), box_rects(shifted, middle, close_ct.shape), LETTERS)]
    return sheet([row, close], size), {"peak": list(peak), "centre": list(centre), "maximum": maximum, "scale": scale_value}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["plain", "overlay"], required=True)
    parser.add_argument("--cases", default="", help="comma-separated pool indices (smoke runs)")
    parser.add_argument("--keys", default="", help="comma-separated feature slugs (smoke runs)")
    args = parser.parse_args()
    cases = read_json(OUTPUT / "cases.json")
    started = time.monotonic()
    if args.kind == "plain":
        chosen = [int(value) for value in args.cases.split(",") if value] or list(range(cases["pool"]))
        destination = OUTPUT / "images" / "plain"
        destination.mkdir(parents=True, exist_ok=True)
        records = read_json(OUTPUT / "images" / "plain.json")["cases"] if (OUTPUT / "images" / "plain.json").exists() else {}
        for done, case in enumerate(chosen):
            path = destination / f"case_{case:03d}.png"
            if not path.exists():
                image, centre = plain_image(case)
                image.save(path)
                records[str(case)] = {"centre": list(centre)}
            elapsed = time.monotonic() - started
            print(f"PLAIN {done + 1}/{len(chosen)} case {case} {elapsed:.0f} s, eta {elapsed / (done + 1) * (len(chosen) - done - 1):.0f} s", flush=True)
        write_json(OUTPUT / "images" / "plain.json", {"cases": records, "source": PLAIN_SOURCE, "created_at": timestamp()})
        return
    keys = [value for value in args.keys.split(",") if value]
    jobs = [(item, condition, case["case"]) for item in cases["features"] if not keys or item["slug"] in keys for condition in ["real", "shuffled"] for case in item["cases"][condition]]
    records = read_json(OUTPUT / "images" / "overlay.json")["images"] if (OUTPUT / "images" / "overlay.json").exists() else {}
    for done, (item, condition, case) in enumerate(jobs):
        path = OUTPUT / "images" / "overlay" / item["slug"] / condition / f"case_{case:03d}.png"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            image, record = overlay_image(item, case)
            image.save(path)
            records[f"{item['slug']}/{condition}/{case}"] = record
        elapsed = time.monotonic() - started
        print(f"OVERLAY {done + 1}/{len(jobs)} {item['slug']} {condition} case {case} {elapsed:.0f} s, eta {elapsed / (done + 1) * (len(jobs) - done - 1):.0f} s", flush=True)
    write_json(OUTPUT / "images" / "overlay.json", {"images": records, "created_at": timestamp()})


if __name__ == "__main__":
    main()
