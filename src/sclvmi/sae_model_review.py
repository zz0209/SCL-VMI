import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .sae_clinician_review import low_partners, target_values
from .sae_interp_profiles import profile_members


CONFIG_PATH = ROOT / "configs/sae_model_review.json"
OCTOBER_RUNS = ["20261015_autointerp_pilot", "20261016_autointerp_matched"]
OCTOBER_MATCH_RUN = "20261016_autointerp_matched"
CONDITIONS = ["real", "shuffled"]
MODELS = ["medgemma", "gpt", "gemini"]


def locations():
    config = read_json(CONFIG_PATH)
    runs = Path(context()[0]["runs"])
    return config, runs, runs / config["run_id"]


def slug(key):
    return key.replace(":", "_")


def ordered(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def case_ids(cases):
    strong = [case for case in cases if case["group"] == "high"]
    weak = [case for case in cases if case["group"] == "low"]
    assert len(strong) == 6 and len(weak) == 3
    return [{**case, "case_id": f"S{index + 1}"} for index, case in enumerate(strong)] + [{**case, "case_id": f"W{index + 1}"} for index, case in enumerate(weak)]


def held_out_cases(target, log_volume, excluded, high_count, low_count, neighbours):
    order = np.argsort(-target, kind="stable")
    high = [int(index) for index in order if int(index) not in excluded][:high_count]
    assert target[high].min() > 0, target[high]
    used, low = set(excluded) | set(high), []
    for index in high[:low_count]:
        candidates = np.asarray([value for value in range(len(target)) if value not in used])
        nearest = candidates[np.argsort(np.abs(log_volume[candidates] - log_volume[index]), kind="stable")[:neighbours]]
        chosen = int(nearest[np.lexsort((np.abs(log_volume[nearest] - log_volume[index]), target[nearest]))[0]])
        low.append(chosen)
        used.add(chosen)
    return high, low


def build_cases():
    config, runs, output = locations()
    page_config = read_json(ROOT / "configs/sae_clinician_review.json")
    page_run = runs / config["inputs"]["page_run"]
    root = runs / page_config["inputs"]["campaign"]
    values_run = runs / page_config["inputs"]["values_run"]
    content = read_json(page_run / "review" / "clinician_features.json")
    listed = {item["key"]: item for item in read_json(page_run / "cases.json")["items"]}
    specs = {item["key"]: item for item in page_config["features"]}
    members = profile_members(root)
    position = {value: index for index, value in enumerate(members.identifier)}
    train = (members.split == "train").to_numpy()
    viewers = pd.read_csv(root / "viewer_members.csv", dtype={"PatientID": str})
    rows = np.asarray([position[value] for value in viewers.identifier])
    references = pd.read_csv(root / "nodule_references.csv", dtype={"PatientID": str}).set_index("identifier").loc[viewers.identifier]
    log_volume = np.log(references.volume_mm3.to_numpy(dtype=np.float64))
    rules = page_config["cases"]

    def describe(index, group):
        return {"case": int(index), "group": group, "diagnosis": "malignant" if int(viewers.label.iloc[index]) else "benign", "diameter_mm": round(float(references.maximum_diameter_mm.iloc[index]), 1)}

    loaded, features, targets, permuted = {}, [], [], []
    for index, item in enumerate(content["features"]):
        model, site, feature = item["key"].split(":")
        name = f"{model}:{site}"
        if name not in loaded:
            with np.load(values_run / "values" / f"{model}_{site}.npz") as saved:
                loaded[name] = {key: saved[key] for key in ["trained_nodule", "trained_surroundings", "trained_region_mean"]}
        target, description = target_values(loaded[name], int(feature), specs[item["key"]]["target"], rows, train)
        high = np.argsort(-target, kind="stable")[:rules["high"]]
        # The page's case lists were computed by the same rule; this recomputation must reproduce them.
        assert [case["case"] for case in listed[item["key"]]["cases"] if case["group"] == "high"] == high.tolist(), item["key"]
        generator = np.random.default_rng([config["case_kinds"]["shuffled"]["seed"], index])
        shuffled = target[generator.permutation(len(target))]
        pseudo_high = np.argsort(-shuffled, kind="stable")[:rules["high"]]
        pseudo_low = [low for low, _ in low_partners(shuffled, log_volume, pseudo_high, rules["low"], 10)]
        excluded = {case["case"] for case in item["cases"]} | {case["case"] for case in listed[item["key"]]["cases"]}
        held_high, held_low = held_out_cases(target, log_volume, excluded, rules["high"], rules["low"], 10)
        page_cases = [{key: case[key] for key in ["case", "group", "diagnosis", "diameter_mm"]} for case in item["cases"]]
        features.append({"key": item["key"], "position": index, "slug": slug(item["key"]), "group": item["group"], "run_id": item["run_id"], "source": item["source"], "feature": item["feature"],
                         "target": description, "threshold": item.get("threshold"), "texts": {key: item.get(key) for key in ["name", "responds_to", "why_shown", "note", "question"]},
                         "cases": {"real": case_ids(page_cases), "shuffled": case_ids([describe(case, "high") for case in pseudo_high] + [describe(case, "low") for case in pseudo_low]),
                                   "held_out": case_ids([describe(case, "high") for case in held_high] + [describe(case, "low") for case in held_low])},
                         "held_out_targets": {"strong": [float(target[case]) for case in held_high], "weak": [float(target[case]) for case in held_low]}})
        targets.append(target)
        permuted.append(shuffled)
        volume_pairs = [(round(float(np.exp(log_volume[a]))), round(float(np.exp(log_volume[b])))) for a, b in zip(held_high, held_low)]
        print(f"{item['key']}: {description}; pseudo strong {pseudo_high.tolist()} weak {pseudo_low}; held-out strong {held_high} weak {held_low}, "
              f"targets {target[held_high].min():.3f}-{target[held_high].max():.3f} against {[round(float(target[case]), 3) for case in held_low]}, volume pairs mm3 {volume_pairs}", flush=True)
    october = []
    for run in OCTOBER_RUNS:
        table = pd.read_csv(runs / run / "results" / "validation.csv")
        table = table[(table.encoder == "trained") & (table.route == "direct") & ~table.no_clear_pattern.astype(bool)]
        for item in features:
            model, site, feature = item["key"].split(":")
            found = table[(table.site == f"{model}:{site}") & (table.feature == int(feature)) & (table.role != "shuffled")]
            assert len(found) <= 1, item["key"]
            for row in found.itertuples():
                october.append({"key": item["key"], "run": run, "label": row.candidate_label, "description": row.description})
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "targets.npz", real=np.asarray(targets), shuffled=np.asarray(permuted), log_volume=log_volume, malignant=viewers.label.to_numpy(dtype=np.int64),
             development=(viewers.split == "development").to_numpy())
    write_json(output / "cases.json", {"features": features, "october": october, "pool": len(viewers), "page_content_sha256": sha256(page_run / "review" / "clinician_features.json"),
                                       "config_sha256": sha256(CONFIG_PATH), "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
    print(f"{len(features)} features, {len(october)} October labels, pool {len(viewers)}", flush=True)


def review_turns(config, item, condition):
    prompts = config["prompts"]
    first = prompts["turn_1"].format(introduction=prompts["introduction"], plain_layout=prompts["plain_layout"])
    cases = item["cases"][condition]
    texts = item["texts"]
    note = f"\nReading note: {texts['note']}" if texts["note"] else ""
    diagnoses = ", ".join(f"{case['case_id']} {case['diagnosis']} ({case['diameter_mm']} mm)" for case in cases)
    second = prompts["turn_2"].format(overlay_layout=prompts["overlay_layout"], name=texts["name"], responds_to=texts["responds_to"], why_shown=texts["why_shown"], note=note,
                                      diagnoses=diagnoses, question=texts["question"])
    return first, second, cases


def first_turns(output, cases, model, condition):
    # Descriptions written by one review model; only the local model can return an answer that does not validate, which has nothing to compare.
    found = {}
    for item in cases["features"]:
        parsed = read_json(output / "calls" / model / "review" / condition / f"{item['slug']}.json")["turns"][0]["parsed"]
        if parsed is not None:
            found[item["slug"]] = f"{parsed['label']}. {parsed['description']}"
    return found


def description_sets(output, cases, models):
    sets = {"page": {item["slug"]: f"{item['texts']['name']}. {item['texts']['responds_to']}" for item in cases["features"]}}
    sets.update({model: first_turns(output, cases, model, "real") for model in models})
    sets["october"] = {slug(entry["key"]): f"{entry['label']}. {entry['description']}" for entry in cases["october"] if entry["run"] == OCTOBER_MATCH_RUN}
    return sets


def match_prompt(config, entries, set_name, feature):
    order = sorted(entries, key=lambda entry: ordered(f"{set_name}|{feature}|{entry}"))
    labels = {f"D{index + 1}": entry for index, entry in enumerate(order)}
    lines = "\n".join(f"{label}: {entries[entry]}" for label, entry in labels.items())
    return config["prompts"]["match"].format(plain_layout=config["prompts"]["plain_layout"], count=len(labels), descriptions=lines), labels


def agreement_pairs(output, cases, models, position):
    features = cases["features"]
    item, following = features[position], features[(position + 1) % len(features)]
    real = {model: first_turns(output, cases, model, "real") for model in models}
    shuffled = {model: first_turns(output, cases, model, "shuffled") for model in models}
    page = f"{item['texts']['name']}. {item['texts']['responds_to']}"
    pairs = []

    def add(kind, a, a_text, b, b_text):
        if a_text is not None and b_text is not None:
            pairs.append({"kind": kind, "a": a, "b": b, "a_text": a_text, "b_text": b_text})

    for first in range(len(models)):
        for second in range(first + 1, len(models)):
            one, two = models[first], models[second]
            add("same feature", f"{one}:{item['slug']}", real[one].get(item["slug"]), f"{two}:{item['slug']}", real[two].get(item["slug"]))
            add("shuffled", f"{one}:shuffled:{item['slug']}", shuffled[one].get(item["slug"]), f"{two}:shuffled:{item['slug']}", shuffled[two].get(item["slug"]))
            add("cross feature", f"{one}:{item['slug']}", real[one].get(item["slug"]), f"{two}:{following['slug']}", real[two].get(following["slug"]))
            add("cross feature", f"{two}:{item['slug']}", real[two].get(item["slug"]), f"{one}:{following['slug']}", real[one].get(following["slug"]))
    for model in models:
        add("model and page", f"{model}:{item['slug']}", real[model].get(item["slug"]), f"page:{item['slug']}", page)
        for entry in cases["october"]:
            if entry["key"] == item["key"]:
                add("model and October", f"{model}:{item['slug']}", real[model].get(item["slug"]), f"october:{entry['run']}", f"{entry['label']}. {entry['description']}")
    return pairs


def agree_prompt(config, pairs, feature):
    order = sorted(range(len(pairs)), key=lambda index: ordered(f"agree|{feature}|{pairs[index]['a']}|{pairs[index]['b']}"))
    labels = {f"P{index + 1}": pairs[position] for index, position in enumerate(order)}
    lines = "\n".join(f"{label}: A: {pair['a_text']} | B: {pair['b_text']}" for label, pair in labels.items())
    return config["prompts"]["agree"].format(pairs=lines), labels


def review_table(output, cases, models):
    rows = []
    for model in models:
        for condition in CONDITIONS:
            for item in cases["features"]:
                saved = read_json(output / "calls" / model / "review" / condition / f"{item['slug']}.json")
                first, second = saved["turns"][0], saved["turns"][1]
                one, two = first["parsed"] or {}, second["parsed"] or {}
                rows.append({"model": model, "condition": condition, "key": item["key"], "group": item["group"], "first_status": first["status"], "second_status": second["status"],
                             "answer": one.get("answer"), "label": one.get("label"), "description": one.get("description"), "no_clear_pattern": one.get("no_clear_pattern"),
                             "matches": two.get("matches"), "matches_reason": two.get("matches_reason"), "relevant": two.get("relevant"), "relevant_reason": two.get("relevant_reason"),
                             "note": two.get("note"), "cost_usd": saved["cost_usd"], "model_version": first["model"]})
    return pd.DataFrame(rows)


def analyze(models):
    config, _, output = locations()
    cases = read_json(output / "cases.json")
    keys = {item["slug"]: item["key"] for item in cases["features"]}
    reviews = review_table(output, cases, models)
    matching, agreement, costs = [], [], {}
    for judge in models:
        costs[judge] = {"review": float(reviews[reviews.model == judge].cost_usd.sum())}
        for stage in ["match", "agree"]:
            files = sorted((output / "calls" / judge / stage).rglob("*.json"))
            costs[judge][stage] = float(sum(read_json(path)["cost_usd"] for path in files))
            for path in files:
                saved = read_json(path)
                if stage == "match":
                    ranking = saved["ranking"]
                    matching.append({"judge": judge, "set": saved["set"], "key": keys[saved["feature"]], "candidates": len(saved["labels"]), "status": saved["status"],
                                     "own_rank": ranking.index(saved["feature"]) + 1 if ranking else np.nan, "first_choice": keys.get(ranking[0], ranking[0]) if ranking else None,
                                     "reason": (saved["parsed"] or {}).get("reason")})
                else:
                    for label, pair in saved["labels"].items():
                        agreement.append({"judge": judge, "key": keys[saved["feature"]], "kind": pair["kind"], "a": pair["a"], "b": pair["b"], "status": saved["status"],
                                          "score": saved["ratings"][label] if saved["ratings"] else np.nan})
    matching, agreement = pd.DataFrame(matching), pd.DataFrame(agreement)
    valid = matching[matching.status == "valid"]
    specificity = valid.groupby(["judge", "set"]).agg(features=("key", "count"), candidates=("candidates", "first"), own_first=("own_rank", lambda values: int((values == 1).sum())),
                                                       median_own_rank=("own_rank", "median")).reset_index()
    specificity["binomial_p"] = [float(binom.sf(row.own_first - 1, row.features, 1 / row.candidates)) for row in specificity.itertuples()]
    invalid_matching = matching[matching.status != "valid"].groupby(["judge", "set"]).size().rename("invalid").reset_index()
    rated = agreement[agreement.status == "valid"]
    by_judge = rated.groupby(["kind", "judge"]).score.agg(["count", "median", "mean"]).reset_index()
    pooled = rated.groupby("kind").score.agg(["count", "median", "mean"]).reset_index()
    answers = reviews.groupby(["model", "condition"]).agg(conversations=("key", "count"), first_invalid=("first_status", lambda values: int((values != "valid").sum())),
                                                          second_invalid=("second_status", lambda values: int((values != "valid").sum())),
                                                          no_clear_pattern=("no_clear_pattern", lambda values: int((values == True).sum()))).reset_index()
    for column in ["matches", "relevant"]:
        counts = reviews.pivot_table(index=["model", "condition"], columns=column, values="key", aggfunc="count", fill_value=0)
        counts.columns = [f"{column}_{value}" for value in counts.columns]
        answers = answers.merge(counts.reset_index(), on=["model", "condition"], how="left")
    destination = output / "results"
    destination.mkdir(exist_ok=True)
    reviews.to_csv(destination / "reviews.csv", index=False)
    answers.to_csv(destination / "review_answers.csv", index=False)
    matching.to_csv(destination / "matching.csv", index=False)
    specificity.to_csv(destination / "matching_summary.csv", index=False)
    agreement.to_csv(destination / "agreement.csv", index=False)
    by_judge.to_csv(destination / "agreement_by_judge.csv", index=False)
    pooled.to_csv(destination / "agreement_summary.csv", index=False)
    write_json(destination / "summary.json", {"answers": answers.to_dict(orient="records"), "matching": specificity.to_dict(orient="records"),
                                              "matching_invalid": invalid_matching.to_dict(orient="records"), "agreement": pooled.to_dict(orient="records"),
                                              "agreement_by_judge": by_judge.to_dict(orient="records"), "agreement_invalid_calls": int((agreement.status != "valid").sum()) if len(agreement) else 0,
                                              "cost_usd": costs, "models": models, "config_sha256": sha256(CONFIG_PATH), "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
    pd.set_option("display.width", 250)
    print(answers.to_string(index=False), flush=True)
    print(specificity.round(4).to_string(index=False), flush=True)
    print(pooled.round(2).to_string(index=False), flush=True)
    print(by_judge.round(2).to_string(index=False), flush=True)
    print("COST", costs, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["cases", "review", "match", "agree", "analyze"], required=True)
    parser.add_argument("--model", choices=MODELS, help="review model or judge")
    parser.add_argument("--sources", default="medgemma,gpt,gemini", help="review models whose descriptions are compared")
    parser.add_argument("--keys", default="", help="comma-separated feature slugs (smoke runs)")
    parser.add_argument("--conditions", default="real,shuffled")
    parser.add_argument("--sets", default="", help="comma-separated description sets for matching (smoke runs)")
    args = parser.parse_args()
    if args.stage == "cases":
        build_cases()
        return
    sources = [value for value in args.sources.split(",") if value]
    if args.stage == "analyze":
        analyze(sources)
        return
    from .sae_model_review_clients import run_agreement, run_matching, run_reviews
    config, _, output = locations()
    cases = read_json(output / "cases.json")
    keys = [value for value in args.keys.split(",") if value]
    if args.stage == "review":
        run_reviews(config, output, cases, args.model, [value for value in args.conditions.split(",") if value], keys)
    elif args.stage == "match":
        sets = description_sets(output, cases, sources)
        chosen = [value for value in args.sets.split(",") if value]
        run_matching(config, output, cases, args.model, {name: entries for name, entries in sets.items() if not chosen or name in chosen}, keys)
    else:
        run_agreement(config, output, cases, args.model, sources, keys)


if __name__ == "__main__":
    main()
