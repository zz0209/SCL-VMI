import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
import SimpleITK as sitk
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from scipy.ndimage import map_coordinates

import interpretation_api
from sclvmi.context import ROOT as PROJECT_ROOT, context, read_json, timestamp


router = APIRouter()
SETTINGS = read_json(PROJECT_ROOT / "configs/sae_clinician_review.json")
REVIEW = Path(context()[0]["runs"]) / SETTINGS["run_id"] / "review"
SCANS = Path(context()[0]["luna25_root"]) / "images" / "luna25_images"
WRITE_LOCK = Lock()
RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
PANEL_HEIGHT = 300
CONTEXT_STEP = 1.25
CONTEXT_SIZE = 192
OUTSIDE_SCAN_HU = -3000


@lru_cache(maxsize=8)
def context_volume(source, case):
    # A nodule-centred cube of the official scan on a RAS grid (index axes towards +x, +y, +z in RAS).
    _, mask, affine = interpretation_api.volume(source, case)
    assert np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3]))) and (np.diag(affine)[:3] > 0).all(), source
    inside = np.argwhere(mask > 0.5)
    centre = (affine @ np.append(inside.mean(0) if len(inside) else (np.asarray(mask.shape) - 1) / 2, 1.0))[:3]
    origin = centre - (CONTEXT_SIZE - 1) / 2 * CONTEXT_STEP
    series = interpretation_api.members().SeriesInstanceUID.iloc[case]
    scan = sitk.ReadImage(str(SCANS / f"{series}.mha"))
    reference = sitk.Image([CONTEXT_SIZE] * 3, sitk.sitkInt16)
    reference.SetSpacing([CONTEXT_STEP] * 3)
    reference.SetDirection([-1, 0, 0, 0, -1, 0, 0, 0, 1])
    reference.SetOrigin((RAS_TO_LPS[:3, :3] @ origin).tolist())
    resampled = sitk.Resample(scan, reference, sitk.Transform(), sitk.sitkLinear, float(OUTSIDE_SCAN_HU), sitk.sitkInt16)
    ct = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0).copy()
    grid = np.indices(ct.shape, dtype=np.float32).reshape(3, -1)
    context_affine = np.diag([CONTEXT_STEP] * 3 + [1.0])
    context_affine[:3, 3] = origin
    to_crop = np.linalg.inv(affine) @ context_affine
    crop_index = to_crop[:3, :3] @ grid + to_crop[:3, 3:4]
    nodule = map_coordinates(mask.astype(np.float32), crop_index, order=0, mode="constant", cval=0.0).reshape(ct.shape)
    return ct, (nodule > 0.5).astype(np.uint8), origin, affine


def box_in_context(index_affine, low, high, origin):
    corners = np.asarray([[a, b, c, 1.0] for a in (low[0], high[0]) for b in (low[1], high[1]) for c in (low[2], high[2])]) @ index_affine.T
    context_index = (corners[:, :3] - origin) / CONTEXT_STEP
    return [context_index.min(0).tolist(), context_index.max(0).tolist()]


@router.get("/api/review/context/meta")
def context_meta(run: str, case: int, feature: int):
    spec = interpretation_api.entry(run)
    source = interpretation_api.SOURCES[(spec["model"], spec["site"])]
    _, _, origin, affine = context_volume(source, case)
    values, _ = interpretation_api.activity(run, case, feature, "spatial")
    _, valid, native_affine = interpretation_api.feature_native(run, case, feature)
    spacing = np.diag(affine)[:3]
    peak = (affine @ np.append(np.unravel_index(values.argmax(), values.shape), 1.0))[:3]
    positions = np.argwhere(valid)
    table, _, _, _ = interpretation_api.feature_table(run)
    return {
        "shape": [CONTEXT_SIZE] * 3, "spacing": [CONTEXT_STEP] * 3, "origin": origin.tolist(),
        "map_shape": [size + 2 for size in values.shape], "map_origin": (affine[:3, 3] - spacing).tolist(), "map_spacing_mm": spacing.tolist(),
        "peak": np.clip(np.rint((peak - origin) / CONTEXT_STEP), 0, CONTEXT_SIZE - 1).astype(int).tolist(),
        "computed_box": box_in_context(native_affine, positions.min(0) - 0.5, positions.max(0) + 0.5, origin),
        "scale": max(float(table["maximum"][feature]), 1e-3), "maximum": float(values.max()),
    }


@router.get("/api/review/context/activity")
def context_activity(run: str, case: int, feature: int):
    values, _ = interpretation_api.activity(run, case, feature, "spatial")
    # A zero border: the viewer clamps lookups to the map edge, so the response is zero outside the computed window.
    return Response(np.pad(values, 1).astype("<f4").tobytes(), media_type="application/octet-stream")


@lru_cache(maxsize=16)
def scan_map(run, case, feature):
    spec = interpretation_api.entry(run)
    path = REVIEW.parent / "whole_maps" / f"{spec['model']}_{spec['site']}" / f"case_{case:03d}.npz"
    if not path.exists():
        raise HTTPException(404, "No whole-scan map for this feature and case")
    with np.load(path) as saved:
        features = saved["features"].tolist()
        if feature not in features:
            raise HTTPException(404, "No whole-scan map for this feature")
        return np.pad(saved["values"][features.index(feature)].astype(np.float32), 1), saved["origin"], float(saved["spacing"])


@router.get("/api/review/context/scanmap/meta")
def scan_map_meta(run: str, case: int, feature: int):
    values, origin, spacing = scan_map(run, case, feature)
    return {"map_shape": list(values.shape), "map_origin": (origin - spacing).tolist(), "map_spacing_mm": [spacing] * 3, "maximum": float(values.max())}


@router.get("/api/review/context/scanmap")
def scan_map_values(run: str, case: int, feature: int):
    return Response(scan_map(run, case, feature)[0].astype("<f4").tobytes(), media_type="application/octet-stream")


@router.get("/api/review/context/ct/{source}/{case}")
def context_ct(source: str, case: int):
    if source not in set(interpretation_api.SOURCES.values()):
        raise HTTPException(404, "Unknown image source")
    return Response(context_volume(source, case)[0].astype("<i2").tobytes(), media_type="application/octet-stream")


@router.get("/api/review/context/mask/{source}/{case}")
def context_mask(source: str, case: int):
    if source not in set(interpretation_api.SOURCES.values()):
        raise HTTPException(404, "Unknown image source")
    return Response(context_volume(source, case)[1].tobytes(), media_type="application/octet-stream")


def content():
    path = REVIEW / "clinician_features.json"
    if not path.exists():
        raise HTTPException(409, "The review material has not been prepared yet")
    return read_json(path)


def grey(section):
    return np.uint8(np.clip((section + 1000) / 1400, 0, 1) * 255)


def panel(section, row_mm, column_mm, box, centre):
    # section rows/columns in scan index order; box and centre as (row, column) in the same index space
    height = PANEL_HEIGHT
    width = max(1, round(height * section.shape[1] * column_mm / (section.shape[0] * row_mm)))
    image = Image.fromarray(grey(section)).convert("RGB").resize((width, height), Image.BILINEAR)
    sy, sx = height / section.shape[0], width / section.shape[1]
    draw = ImageDraw.Draw(image)
    draw.rectangle([box[0][1] * sx, box[0][0] * sy, box[1][1] * sx, box[1][0] * sy], outline=(251, 182, 26), width=2)
    radius = 5
    draw.ellipse([centre[1] * sx - radius, centre[0] * sy - radius, centre[1] * sx + radius, centre[0] * sy + radius], outline=(116, 240, 140), width=2)
    return image


@lru_cache(maxsize=48)
def locator(source, case):
    _, mask, affine = interpretation_api.volume(source, case)
    series = interpretation_api.members().SeriesInstanceUID.iloc[case]
    scan = sitk.ReadImage(str(SCANS / f"{series}.mha"))
    assert np.allclose(scan.GetDirection(), np.eye(3).ravel()), series
    spacing = np.asarray(scan.GetSpacing())
    volume = sitk.GetArrayFromImage(scan).astype(np.float32)  # z, y, x
    to_index = np.diag(np.append(1 / spacing, 1.0)) @ np.vstack([np.hstack([np.eye(3), -np.asarray(scan.GetOrigin())[:, None]]), [0, 0, 0, 1]]) @ RAS_TO_LPS @ affine
    inside = np.argwhere(mask > 0.5)
    centre = (to_index @ np.append(inside.mean(0) if len(inside) else np.asarray(mask.shape) / 2, 1.0))[:3]
    corners = np.asarray([[i, j, k, 1.0] for i in (0, mask.shape[0]) for j in (0, mask.shape[1]) for k in (0, mask.shape[2])]) @ to_index.T
    low, high = corners[:, :3].min(0), corners[:, :3].max(0)
    x, y, z = np.clip(np.rint(centre), 0, np.asarray(volume.shape[::-1]) - 1).astype(int)
    # LPS index order: x towards patient left and y towards posterior, so the axial slice is already in radiological orientation.
    axial = panel(volume[z], spacing[1], spacing[0], ((low[1], low[0]), (high[1], high[0])), (centre[1], centre[0]))
    flipped = volume.shape[0] - 1
    coronal = panel(volume[::-1, y, :], spacing[2], spacing[0], ((flipped - high[2], low[0]), (flipped - low[2], high[0])), (flipped - centre[2], centre[0]))
    sheet = Image.new("RGB", (axial.width + coronal.width + 8, PANEL_HEIGHT), (11, 21, 26))
    sheet.paste(axial, (0, 0))
    sheet.paste(coronal, (axial.width + 8, 0))
    buffer = BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue()


@router.get("/api/review/locator/{source}/{case}")
def review_locator(source: str, case: int):
    if source not in set(interpretation_api.SOURCES.values()):
        raise HTTPException(404, "Unknown image source")
    return Response(locator(source, case), media_type="image/png")


class Answer(BaseModel):
    reviewer: str = Field(min_length=1, max_length=80)
    feature: str = Field(min_length=1, max_length=80)
    blind: str = Field(default="", max_length=4000)
    matches: Literal["yes", "partly", "no", "unsure"] | None = None
    relevant: Literal["yes", "maybe", "no", "unsure"] | None = None
    note: str = Field(default="", max_length=4000)


@router.get("/review")
def review_page():
    return FileResponse(Path(__file__).parent / "static/review.html")


@router.get("/api/review/content")
def review_content():
    return {**content(), "whole_scan_features": SETTINGS["whole_scan_maps"]["features"]}


@router.post("/api/review/answers")
def save_answer(answer: Answer):
    if answer.feature not in {item["key"] for item in content()["features"]}:
        raise HTTPException(422, "Unknown feature")
    record = {**answer.model_dump(), "reviewer": answer.reviewer.strip(), "saved_at": timestamp()}
    with WRITE_LOCK, open(REVIEW / "answers.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"saved_at": record["saved_at"]}


@router.get("/api/review/answers")
def reviewer_answers(reviewer: str):
    path = REVIEW / "answers.jsonl"
    latest = {}
    if path.exists():
        with WRITE_LOCK, open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record["reviewer"] == reviewer.strip():
                    latest[record["feature"]] = record
    return {"answers": latest}
