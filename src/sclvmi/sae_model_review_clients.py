import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ValidationError

from .context import read_json, timestamp, write_json


class FirstTurn(BaseModel):
    answer: str
    label: str
    description: str
    supporting_cases: list[str]
    contradicting_cases: list[str]
    no_clear_pattern: bool
    uncertainties: str


class SecondTurn(BaseModel):
    matches: Literal["yes", "partly", "no", "unsure"]
    matches_reason: str
    relevant: Literal["yes", "maybe", "no", "unsure"]
    relevant_reason: str
    note: str


class Ranking(BaseModel):
    ranking: list[str]
    reason: str


class Rating(BaseModel):
    id: str
    score: int


class Ratings(BaseModel):
    ratings: list[Rating]


class Ledger:
    def __init__(self, output, name, settings):
        self.settings = settings
        self.lock = threading.Lock()
        directory = output / "calls" / name
        self.spent = sum(read_json(path)["cost_usd"] for path in directory.rglob("*.json")) if directory.exists() else 0.0
        self.reserved = 0.0

    def reserve(self, stage):
        prices = self.settings["price_per_million_usd"]
        amount = (self.settings["reserve_input_tokens"][stage] * prices["input"] + self.settings["max_output_tokens"][stage] * prices["output"]) / 1e6
        with self.lock:
            assert self.spent + self.reserved + amount <= self.settings["budget_usd"], f"budget {self.settings['budget_usd']} USD would be exceeded (spent {self.spent:.2f})"
            self.reserved += amount
        return amount

    def settle(self, amount, cost):
        with self.lock:
            self.reserved -= amount
            self.spent += cost


class OpenAIModel:
    local = False

    def __init__(self, output, settings):
        from openai import OpenAI
        self.settings = settings
        self.ledger = Ledger(output, "gpt", settings)
        self.client = OpenAI(api_key=os.environ[settings["api_key_environment"]], max_retries=settings["max_retries"], timeout=settings["timeout_seconds"])

    def content(self, parts):
        import base64
        converted = []
        for kind, value in parts:
            if kind == "text":
                converted.append({"type": "input_text", "text": value})
            else:
                converted.append({"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(value.read_bytes()).decode(), "detail": self.settings["detail"]})
        return converted

    def call(self, messages, stage, schema):
        amount = self.ledger.reserve(stage)
        started = time.monotonic()
        request = [{"role": "user", "content": self.content(message["parts"])} if message["role"] == "user" else {"role": "assistant", "content": message["text"]} for message in messages]
        response = self.client.responses.parse(model=self.settings["name"], input=request, text_format=schema, reasoning={"effort": self.settings["reasoning"][stage]},
                                               max_output_tokens=self.settings["max_output_tokens"][stage])
        assert response.status == "completed", f"status {response.status} {response.incomplete_details}"
        refusals = [part.refusal for item in response.output if item.type == "message" for part in item.content if part.type == "refusal"]
        assert not refusals, f"refusal {refusals}"
        usage = response.usage.model_dump()
        prices = self.settings["price_per_million_usd"]
        cached = usage["input_tokens_details"]["cached_tokens"]
        cost = ((usage["input_tokens"] - cached) * prices["input"] + cached * prices["cached_input"] + usage["output_tokens"] * prices["output"]) / 1e6
        self.ledger.settle(amount, cost)
        return {"parsed": response.output_parsed.model_dump(), "text": response.output_text, "status": "valid", "model": response.model, "response_id": response.id, "usage": usage,
                "cost_usd": cost, "seconds": time.monotonic() - started, "raw": response.model_dump(mode="json")}


class GeminiModel:
    local = False

    def __init__(self, output, settings):
        from google import genai
        from google.genai import types
        self.types = types
        self.settings = settings
        self.ledger = Ledger(output, "gemini", settings)
        self.client = genai.Client(api_key=os.environ[settings["api_key_environment"]],
                                   http_options=types.HttpOptions(timeout=settings["timeout_seconds"] * 1000, retry_options=types.HttpRetryOptions(attempts=settings["max_retries"])))

    def call(self, messages, stage, schema):
        types = self.types
        amount = self.ledger.reserve(stage)
        started = time.monotonic()
        contents = []
        for message in messages:
            if message["role"] == "user":
                parts = [types.Part.from_text(text=value) if kind == "text" else types.Part.from_bytes(data=value.read_bytes(), mime_type="image/png") for kind, value in message["parts"]]
                contents.append(types.Content(role="user", parts=parts))
            else:
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=message["text"])]))
        config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, max_output_tokens=self.settings["max_output_tokens"][stage],
                                             thinking_config=types.ThinkingConfig(thinking_level=self.settings["thinking_level"][stage]),
                                             media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH)
        response = self.client.models.generate_content(model=self.settings["name"], contents=contents, config=config)
        assert response.candidates and response.candidates[0].finish_reason.name == "STOP", f"finish {response.candidates[0].finish_reason if response.candidates else response.prompt_feedback}"
        assert response.parsed is not None, response.text
        usage = response.usage_metadata.model_dump()
        prices = self.settings["price_per_million_usd"]
        cached = usage["cached_content_token_count"] or 0
        output_tokens = (usage["candidates_token_count"] or 0) + (usage["thoughts_token_count"] or 0)
        cost = ((usage["prompt_token_count"] - cached) * prices["input"] + cached * prices["cached_input"] + output_tokens * prices["output"]) / 1e6
        self.ledger.settle(amount, cost)
        return {"parsed": response.parsed.model_dump(), "text": response.text, "status": "valid", "model": response.model_version, "response_id": response.response_id, "usage": usage,
                "cost_usd": cost, "seconds": time.monotonic() - started, "raw": response.model_dump(mode="json", exclude_none=True)}


class LocalModel:
    local = True

    def __init__(self, output, settings):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.settings = settings
        self.processor = AutoProcessor.from_pretrained(settings["name"])
        self.model = AutoModelForImageTextToText.from_pretrained(settings["name"], torch_dtype=torch.bfloat16, device_map="cuda").eval()
        self.lock = threading.Lock()

    def call(self, messages, stage, schema):
        started = time.monotonic()
        chat = []
        for message in messages:
            if message["role"] == "user":
                chat.append({"role": "user", "content": [{"type": "text", "text": value} if kind == "text" else {"type": "image", "image": Image.open(value).convert("RGB")} for kind, value in message["parts"]]})
            else:
                chat.append({"role": "assistant", "content": [{"type": "text", "text": message["text"]}]})
        with self.lock:
            inputs = self.processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(self.model.device, dtype=self.torch.bfloat16)
            length = inputs["input_ids"].shape[-1]
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, max_new_tokens=self.settings["max_new_tokens"][stage], do_sample=False)
        tokens = generated[0][length:]
        text = self.processor.decode(tokens, skip_special_tokens=True)
        parsed, status = parse_local(text, schema)
        return {"parsed": parsed, "text": text, "status": status, "model": self.settings["name"], "usage": {"input_tokens": int(length), "output_tokens": int(len(tokens))},
                "cost_usd": 0.0, "seconds": time.monotonic() - started}


def parse_local(text, schema):
    body = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", body, flags=re.DOTALL)
    if fence:
        body = fence.group(1).strip()
    try:
        return schema.model_validate(json.loads(body)).model_dump(), "valid"
    except (json.JSONDecodeError, ValidationError):
        return None, "invalid"


MODELS = {"gpt": OpenAIModel, "gemini": GeminiModel, "medgemma": LocalModel}


def build(config, output, name):
    return MODELS[name](output, config["models"][name])


def case_parts(config, cases, directory):
    parts = []
    for case in cases:
        group = "strong response" if case["group"] == "high" else "weak response, same nodule size"
        parts += [("text", config["prompts"]["case_label"].format(case_id=case["case_id"], group=group)), ("image", directory(case["case"]))]
    return parts


def local_format(config, schema):
    return config["prompts"]["local_format"].format(keys=", ".join(f"'{name}'" for name in schema.model_fields))


def review_one(config, output, model, name, item, condition):
    from .sae_model_review import review_turns
    destination = output / "calls" / name / "review" / condition / f"{item['slug']}.json"
    saved = read_json(destination) if destination.exists() else None
    if saved and len(saved["turns"]) == 2:
        return 0.0
    first, second, cases = review_turns(config, item, condition)
    if model.local:
        first, second = first + "\n" + local_format(config, FirstTurn), second + "\n" + local_format(config, SecondTurn)
    plain = case_parts(config, cases, lambda case: output / "images" / "plain" / f"case_{case:03d}.png")
    overlay = case_parts(config, cases, lambda case: output / "images" / "overlay" / item["slug"] / condition / f"case_{case:03d}.png")
    messages = [{"role": "user", "parts": [("text", first)] + plain}]
    record = {"key": item["key"], "condition": condition, "model_key": name, "cases": cases, "turns": [], "prompts": [first, second], "created_at": timestamp()}
    if saved:
        record = saved
    else:
        record["turns"].append(model.call(messages, "review", FirstTurn))
        record["cost_usd"] = sum(turn["cost_usd"] for turn in record["turns"])
        write_json(destination, record)
    turn = record["turns"][0]
    messages += [{"role": "assistant", "text": turn["text"]}, {"role": "user", "parts": [("text", second)] + overlay}]
    record["turns"].append(model.call(messages, "review", SecondTurn))
    record["cost_usd"] = sum(turn["cost_usd"] for turn in record["turns"])
    record["completed_at"] = timestamp()
    write_json(destination, record)
    return record["cost_usd"]


def run_reviews(config, output, cases, name, conditions, keys):
    model = build(config, output, name)
    jobs = [(item, condition) for condition in conditions for item in cases["features"] if not keys or item["slug"] in keys]
    print(f"REVIEW {name}: {len(jobs)} conversations", flush=True)
    workers = 1 if model.local else config["models"][name]["concurrency"]
    started, done = time.monotonic(), 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(review_one, config, output, model, name, item, condition): (item["slug"], condition) for item, condition in jobs}
        for future in as_completed(futures):
            future.result()
            done += 1
            elapsed = time.monotonic() - started
            spent = model.ledger.spent if not model.local else 0.0
            print(f"REVIEW {name} {done}/{len(jobs)} {futures[future]} {elapsed:.0f} s, eta {elapsed / done * (len(jobs) - done):.0f} s, spent {spent:.3f} USD", flush=True)


def match_one(config, output, model, name, set_name, entries, item):
    from .sae_model_review import match_prompt
    destination = output / "calls" / name / "match" / set_name / f"{item['slug']}.json"
    if destination.exists():
        return
    text, labels = match_prompt(config, entries, set_name, item["slug"])
    if model.local:
        text += "\n" + local_format(config, Ranking)
    plain = case_parts(config, item["cases"]["held_out"], lambda case: output / "images" / "plain" / f"case_{case:03d}.png")
    result = model.call([{"role": "user", "parts": [("text", text)] + plain}], "match", Ranking)
    ranking = None
    if result["parsed"] is not None:
        found = result["parsed"]["ranking"]
        complete = sorted(found) == sorted(labels)
        if model.local and not complete:
            result["status"] = "invalid"
        else:
            assert complete, (name, set_name, item["slug"], found)
            ranking = [labels[label] for label in found]
    write_json(destination, {"judge": name, "set": set_name, "feature": item["slug"], "labels": labels, "ranking": ranking, "prompt": text, **result, "created_at": timestamp()})


def run_matching(config, output, cases, name, sets, keys):
    model = build(config, output, name)
    jobs = [(set_name, entries, item) for set_name, entries in sets.items() for item in cases["features"] if item["slug"] in entries and (not keys or item["slug"] in keys)]
    print(f"MATCH {name}: {len(jobs)} calls over sets {list(sets)}", flush=True)
    run_jobs(model, name, "MATCH", [lambda set_name=set_name, entries=entries, item=item: match_one(config, output, model, name, set_name, entries, item) for set_name, entries, item in jobs],
             1 if model.local else config["models"][name]["concurrency"])


def agree_one(config, output, model, name, sources, cases, position):
    from .sae_model_review import agree_prompt, agreement_pairs
    item = cases["features"][position]
    destination = output / "calls" / name / "agree" / f"{item['slug']}.json"
    if destination.exists():
        return
    pairs = agreement_pairs(output, cases, sources, position)
    text, labels = agree_prompt(config, pairs, item["slug"])
    if model.local:
        text += "\n" + local_format(config, Ratings)
    result = model.call([{"role": "user", "parts": [("text", text)]}], "agree", Ratings)
    ratings = None
    if result["parsed"] is not None:
        found = {rating["id"]: rating["score"] for rating in result["parsed"]["ratings"]}
        complete = set(found) == set(labels) and all(0 <= value <= 10 for value in found.values())
        if model.local and not complete:
            result["status"] = "invalid"
        else:
            assert complete, (name, item["slug"], found)
            ratings = found
    write_json(destination, {"judge": name, "feature": item["slug"], "sources": sources, "labels": labels, "ratings": ratings, "prompt": text, **result, "created_at": timestamp()})


def run_agreement(config, output, cases, name, sources, keys):
    model = build(config, output, name)
    positions = [item["position"] for item in cases["features"] if not keys or item["slug"] in keys]
    print(f"AGREE {name}: {len(positions)} calls, descriptions of {sources}", flush=True)
    run_jobs(model, name, "AGREE", [lambda position=position: agree_one(config, output, model, name, sources, cases, position) for position in positions],
             1 if model.local else config["models"][name]["concurrency"])


def run_jobs(model, name, stage, jobs, workers):
    started, done = time.monotonic(), 0
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(job) for job in jobs]
        for future in as_completed(futures):
            future.result()
            done += 1
            elapsed = time.monotonic() - started
            spent = model.ledger.spent if not model.local else 0.0
            print(f"{stage} {name} {done}/{len(jobs)} {elapsed:.0f} s, eta {elapsed / done * (len(jobs) - done):.0f} s, spent {spent:.3f} USD", flush=True)
