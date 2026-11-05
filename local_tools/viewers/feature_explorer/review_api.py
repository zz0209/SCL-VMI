import json
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from sclvmi.context import ROOT as PROJECT_ROOT, context, read_json, timestamp


router = APIRouter()
SETTINGS = read_json(PROJECT_ROOT / "configs/sae_clinician_review.json")
REVIEW = Path(context()[0]["runs"]) / SETTINGS["run_id"] / "review"
WRITE_LOCK = Lock()


def content():
    path = REVIEW / "clinician_features.json"
    if not path.exists():
        raise HTTPException(409, "The review material has not been prepared yet")
    return read_json(path)


class Answer(BaseModel):
    reviewer: str = Field(min_length=1, max_length=80)
    feature: str = Field(min_length=1, max_length=80)
    matches: Literal["yes", "partly", "no", "unsure"] | None = None
    relevant: Literal["yes", "maybe", "no", "unsure"] | None = None
    note: str = Field(default="", max_length=4000)


@router.get("/review")
def review_page():
    return FileResponse(Path(__file__).parent / "static/review.html")


@router.get("/api/review/content")
def review_content():
    return content()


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
