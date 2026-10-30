import argparse
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from .context import ROOT, context, read_json, sha256, timestamp, write_json
from .sae import SpatialDictionary
from .sae_campaign_evaluate import metrics
from .sae_interp_candidates import analyse, case_summaries, partial, site_summary
from .sae_interp_coverage import coverage, region_tokens
from .sae_interp_evaluate import evaluate as full_replacement
from .sae_interp_evaluate import reconstruct, record
from .sae_interp_profiles import BINS, SITE_KEYS, profile_members, profiles
from .sae_interp_queue import queue_name
from .sae_interp_queue import run_id as campaign_run_id
from .sae_interp_stability import analyze, save
from .sae_sites import SpatialEncoder


CONFIG_PATH = ROOT / "configs/sae_nodule_only.json"
SETS = ["formal", "nodule_only"]


def settings():
    config = read_json(CONFIG_PATH)
    source = read_json(ROOT / config["source_config"])
    assert source["campaign"] == config["source_campaign"]
    storage, _, _ = context()
    return config, source, Path(storage["runs"]) / config["source_campaign"], Path(storage["runs"]) / config["run_id"], Path(storage["activations"]) / source["previous_suite"]


def variant_of(config, site, set_name, smoke):
    if set_name == "formal":
        assert not smoke
        return config["sites"][site]["formal_variant"]
    return config["sites"][site]["variant"] + (config["smoke"]["variant_suffix"] if smoke else "")


def seeds_of(config, smoke):
    return config["smoke"]["seeds"] if smoke else config["seeds"]


def run_ids(config, source, site, encoder, variant, seeds):
    model, name = site.split(":")
    choice = config["sites"][site]
    return [f"{campaign_run_id(source['campaign'], encoder, model, name, choice['expansion'], choice['k'], seed)}_{variant}" for seed in seeds]


def group_name(config, site, encoder, variant):
    model, name = site.split(":")
    choice = config["sites"][site]
    return f"{encoder}_{model}_{name}_e{choice['expansion']}_k{choice['k']}_{variant}"


def output_directory(output, smoke):
    return output / "smoke" if smoke else output


def stability_directory(root, output, smoke):
    return output / "smoke" / "stability" if smoke else root / "stability"


def stability_settings(config, source, smoke):
    if not smoke:
        return source
    return {**source, "stability": {**source["stability"], "stable_minimum_reappearance": config["smoke"]["stable_minimum_reappearance"]}}


def jobs(config, source, smoke=False):
    reference = source["grid"]["reference_seed"]
    values = []
    for site, choice in config["sites"].items():
        model, name = site.split(":")
        training = dict(config["variants"][choice["variant"]])
        if smoke:
            training["steps"] = config["smoke"]["steps"]
        variant = variant_of(config, site, "nodule_only", smoke)
        for encoder in config["encoders"]:
            for seed, run in zip(seeds_of(config, smoke), run_ids(config, source, site, encoder, variant, seeds_of(config, smoke))):
                values.append({"run_id": run, "model": model, "site": name, "seed": seed, "k": choice["k"], "expansion": choice["expansion"], "encoder": encoder,
                               "matrix_directory": "matrices" if encoder == "trained" else "matrices_random",
                               # Claim order: trained before random, reference seed first, the longer VISTA3D runs before FMCIB.
                               "priority": [int(seed != reference), int(model != "vista")],
                               "variant": variant, "training": training, "inference": {"calibration_sampling": config["inference"]["calibration_sampling"]}})
    return values


def write_jobs(config, source, output, smoke):
    destination = output_directory(output, smoke) / "jobs"
    destination.mkdir(parents=True, exist_ok=True)
    for job in jobs(config, source, smoke):
        path = destination / queue_name(job)
        if path.exists():
            assert read_json(path) == job, path
        else:
            write_json(path, job)
    print("JOBS", len(list(destination.glob("*.json"))), destination, flush=True)


def train_smoke(config, source, root):
    os.environ["SCLVMI_SAE_CAMPAIGN_CONFIG"] = config["source_config"]
    from .sae_campaign_train import fit_job
    values = jobs(config, source, smoke=True)
    paused = fit_job(root, values[0], "local-smoke", stop_after=config["smoke"]["stop_after"])
    assert paused["state"] in {"paused", "completed"}, paused
    for job in values:
        result = fit_job(root, job, "local-smoke")
        print("SMOKE_TRAINED", job["run_id"], result["state"], result["development"]["fvu"], result["development"]["l0_mean"], result["request"]["inference"], flush=True)


def stability_smoke(config, source, root, output):
    restricted = stability_settings(config, source, True)
    groups = {}
    for job in jobs(config, source, smoke=True):
        groups.setdefault(group_name(config, f"{job['model']}:{job['site']}", job["encoder"], job["variant"]), []).append(job)
    for key, members in groups.items():
        started = time.monotonic()
        summary, arrays = analyze(root, members, restricted)
        save(stability_directory(root, output, True) / key, key, members, members, {**summary, "stable_rule": f"smoke: reappears in at least {restricted['stability']['stable_minimum_reappearance']} other seed"}, arrays, root, started)
        print("SMOKE_STABILITY", key, [item["stable_features"] for item in summary["seeds"]], flush=True)


def development_records(previous, model, config, smoke):
    members = pd.read_csv(previous / model / "full_members.csv", dtype={"PatientID": str}).query("split == 'development'").sort_values("identifier").reset_index(drop=True)
    if smoke:
        members = members.groupby("label", sort=True).head(config["smoke"]["classifier_records_per_label"]).sort_values("identifier").reset_index(drop=True)
    return members


@torch.inference_mode()
def local_replacement(config, source, root, previous, site, runs, destination, smoke, batch_size=8):
    model, name = site.split(":")
    rule = config["classifier_check"]
    deployed = source["models"][model][name]["deployed_site"]
    members = development_records(previous, model, config, smoke)
    encoder = SpatialEncoder(model)
    dictionaries = {run: SpatialDictionary(root / "runs" / run / "dictionary.pt") for run in runs}
    distance_key = SITE_KEYS[(model, name)]["distance"]
    rows = {run: [] for run in runs}
    replaced = []
    started = time.monotonic()
    for start in range(0, len(members), batch_size):
        batch = members.iloc[start:start + batch_size]
        features, masks, saved_probability = [], [], []
        for row in batch.itertuples():
            with np.load(io.BytesIO((previous / model / "cases" / f"{row.identifier}.npz").read_bytes())) as saved:
                features.append(torch.from_numpy(saved[deployed]))
                saved_probability.append(float(saved["probability"][0]))
            with np.load(root / "cases" / model / f"{row.identifier}.npz") as case:
                masks.append(torch.from_numpy(case[distance_key] < rule["near_mm"]))
        values = torch.stack(features).cuda()
        mask = torch.stack(masks).cuda()[:, None]
        assert mask.shape[2:] == values.shape[2:], (mask.shape, values.shape)
        np.testing.assert_allclose(encoder.probability(encoder.continue_from(deployed, values)), saved_probability, rtol=0, atol=1e-5)
        replaced.extend(mask.flatten(1).float().mean(1).cpu().tolist())
        for run, dictionary in dictionaries.items():
            probability = encoder.probability(encoder.continue_from(deployed, torch.where(mask, reconstruct(dictionary, values), values)))
            rows[run].extend(record(row, original, new) for row, original, new in zip(batch.itertuples(), saved_probability, probability))
        if (start // batch_size) % 40 == 0 or start + batch_size >= len(members):
            print(f"{site} local replacement {min(start + batch_size, len(members))}/{len(members)} records, {len(runs)} dictionaries, {time.monotonic() - started:.0f} s", flush=True)
    limits = rule["limits"]
    (destination / "predictions").mkdir(parents=True, exist_ok=True)
    for run in runs:
        frame = pd.DataFrame(rows[run])
        frame.to_csv(destination / "predictions" / f"{run}.csv", index=False)
        values = metrics(frame)
        checks = {"probability_mae": values["probability_mae"] <= limits["max_probability_mae"], "auroc": values["original_auroc"] - values["recovered_auroc"] <= limits["max_auroc_decrease"], "ap": values["original_ap"] - values["recovered_ap"] <= limits["max_ap_decrease"]}
        write_json(destination / f"{run}.json", {"run_id": run, "replacement": rule["primary"], "near_mm": rule["near_mm"], "metrics": values, "checks": checks, "checks_pass": all(checks.values()),
                                                 "replaced_fraction_mean": float(np.mean(replaced)), "replaced_fraction_range": [float(np.min(replaced)), float(np.max(replaced))],
                                                 "dictionary_sha256": sha256(root / "runs" / run / "dictionary.pt"), "code_sha256": sha256(Path(__file__)), "members": len(members), "created_at": timestamp(), "test_used": False})
        print("LOCAL", run, round(values["probability_mae"], 4), round(values["original_auroc"] - values["recovered_auroc"], 4), round(values["original_ap"] - values["recovered_ap"], 4), all(checks.values()), flush=True)


def classifier(config, source, root, output, previous, sites, sets, smoke):
    destination = output_directory(output, smoke) / "classifier"
    for site in sites:
        model, name = site.split(":")
        runs = [run for set_name in sets for run in run_ids(config, source, site, "trained", variant_of(config, site, set_name, smoke), seeds_of(config, smoke))]
        pending = [run for run in runs if not (destination / f"{run}.json").exists()]
        if pending:
            local_replacement(config, source, root, previous, site, pending, destination, smoke)
        if "nodule_only" in sets:
            full = [run for run in run_ids(config, source, site, "trained", variant_of(config, site, "nodule_only", smoke), seeds_of(config, smoke)) if not (root / "runs" / run / "downstream.json").exists()]
            if full:
                full_replacement(root, model, {name: full})


@torch.inference_mode()
def token_statistics(dictionary, tokens, chunk=16384):
    mean = ((tokens.double().mean(0) - dictionary.mean.double()) / dictionary.scale)
    residual = torch.zeros((), dtype=torch.float64, device=tokens.device)
    variance = torch.zeros_like(residual)
    active = torch.zeros_like(residual)
    for part in tokens.split(chunk):
        normalized = (part - dictionary.mean) / dictionary.scale
        codes = dictionary.encode(part)
        recovered = codes @ dictionary.weights["W_dec"] + dictionary.weights["b_dec"]
        residual += (recovered - normalized).double().square().sum()
        variance += (normalized.double() - mean).square().sum()
        active += (codes > 0).sum()
    return {"tokens": len(tokens), "fvu": float(residual / variance), "l0_mean": float(active / len(tokens))}


def stable_mask(directory, group, minimum, reference):
    with np.load(directory / group / "features.npz") as saved:
        assert int(saved["seeds"][0]) == reference, group
        return saved["development_live"][0] & (saved["reappearance"][0] >= minimum)


def regions(config, source, root, output, previous, sites, sets, smoke):
    destination = output_directory(output, smoke)
    (destination / "coverage").mkdir(parents=True, exist_ok=True)
    (destination / "regions").mkdir(parents=True, exist_ok=True)
    members = profile_members(root)
    identifiers = members.loc[members.split == "development", "identifier"].tolist()
    if smoke:
        identifiers = identifiers[:config["smoke"]["patients_per_split"]]
    settings_value = source["nodule_coverage"]
    reference = source["grid"]["reference_seed"]
    minimum = stability_settings(config, source, smoke)["stability"]["stable_minimum_reappearance"]
    for site in sites:
        model, name = site.split(":")
        rows = {set_name: [] for set_name in sets}
        for encoder in config["encoders"]:
            started = time.monotonic()
            development = region_tokens(root, previous, model, name, encoder, identifiers, BINS)
            pool = root / "nodule_pools" / encoder / model / name
            training = {band: torch.from_numpy(np.load(pool / f"band_{band}.npy")).cuda() for band in config["variants"][config["sites"][site]["variant"]]["nodule_pool"]["bands"]}
            nodule = [development["inside"], development["margin_0_4mm"]]
            covered = {"nodule_0_4mm": (torch.cat([item[0] for item in nodule]), torch.cat([item[1] for item in nodule])), "near_4_10mm": development["near_4_10mm"], "far_over_10mm": development["far_over_10mm"]}
            assert [region for region, _, _ in settings_value["regions"]] == list(covered)
            print(f"{site} {encoder} tokens loaded in {time.monotonic() - started:.0f} s: development " + ", ".join(f"{key} {len(value[0])}" for key, value in development.items()) + "; training " + ", ".join(f"{key} {len(value)}" for key, value in training.items()), flush=True)
            for set_name in sets:
                variant = variant_of(config, site, set_name, smoke)
                for seed, run in zip(seeds_of(config, smoke), run_ids(config, source, site, encoder, variant, seeds_of(config, smoke))):
                    dictionary = SpatialDictionary(root / "runs" / run / "dictionary.pt")
                    for token_set, values in [("training_pool", training), ("development", {region: value[0] for region, value in development.items()})]:
                        for region, tokens in values.items():
                            rows[set_name].append({"site": site, "set": set_name, "encoder": encoder, "seed": seed, "run_id": run, "tokens_from": token_set, "region": region, **token_statistics(dictionary, tokens)})
                    if seed == reference:
                        group = group_name(config, site, encoder, variant)
                        stable = stable_mask(stability_directory(root, output, smoke), group, minimum, reference)
                        regions_result, enriched, interval = coverage(dictionary, covered, stable, "nodule_0_4mm", settings_value["enrichment_thresholds"], len(identifiers), settings_value["bootstrap"], settings_value["bootstrap_seed"])
                        write_json(destination / "coverage" / f"{group}.json", {"group": group, "run_id": run, "set": set_name, "stable_rule": f"reappears in at least {minimum} other seeds", "stable_features": int(stable.sum()),
                                                                                "regions": regions_result, "nodule_enriched": enriched, "interval": interval, "patients": len(identifiers),
                                                                                "nodule_minus_far": regions_result["nodule_0_4mm"]["stable_explained_variance"] - regions_result["far_over_10mm"]["stable_explained_variance"],
                                                                                "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
                        print("COVERAGE", group, int(stable.sum()), {key: round(value["stable_explained_variance"], 3) for key, value in regions_result.items()}, enriched, flush=True)
                    del dictionary
                    torch.cuda.empty_cache()
            del development, training, covered
            torch.cuda.empty_cache()
        for set_name, values in rows.items():
            pd.DataFrame(values).to_csv(destination / "regions" / f"{set_name}_{model}_{name}.csv", index=False)


def build_profiles(config, source, root, output, sites, smoke):
    for site in sites:
        model, name = site.split(":")
        choice = config["sites"][site]
        destination = output_directory(output, smoke) / "profiles" / f"{model}_{name}"
        destination.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        variant = variant_of(config, site, "nodule_only", smoke)
        members, values, size_auroc = profiles(root, model, name, f"e{choice['expansion']}_k{choice['k']}", seeds_of(config, smoke), variant, smoke=config["smoke"]["patients_per_split"] if smoke else 0)
        np.savez_compressed(destination / "profiles.npz", **{f"{encoder}_{seed}_{key}": value for (encoder, seed), entry in values.items() for key, value in entry.items()})
        members.to_csv(destination / "members.csv", index=False)
        write_json(destination / "summary.json", {"model": model, "site": name, "group": f"e{choice['expansion']}_k{choice['k']}", "variant": variant, "seeds": seeds_of(config, smoke), "bins": [item[0] for item in BINS],
                                                  "members": len(members), "size_only_development_auroc": size_auroc, "rule": "sae_interp_profiles.profiles, unchanged",
                                                  "profiles_sha256": sha256(destination / "profiles.npz"), "code_sha256": sha256(Path(__file__)), "seconds": time.monotonic() - started, "created_at": timestamp(), "test_used": False})
        print("PROFILES", site, variant, len(members), size_auroc, flush=True)


def candidate_members(root, config, smoke):
    members = profile_members(root)
    if smoke:
        members = members.groupby("split", sort=False).head(config["smoke"]["patients_per_split"]).reset_index(drop=True)
    return members


def candidates(config, source, root, output, previous, sites, sets, smoke):
    settings_value = source["candidates"]
    reference = source["grid"]["reference_seed"]
    analysis_config = stability_settings(config, source, smoke)
    members = candidate_members(root, config, smoke)
    references = pd.read_csv(root / "nodule_references.csv", dtype={"PatientID": str}).set_index("identifier").loc[members.identifier].reset_index()
    train = (members.split == "train").to_numpy()
    shared = {"labels": members.label.to_numpy(), "size": np.log(references.volume_mm3.to_numpy()), "train": train, "development": ~train, "references": references}
    for site in sites:
        model, name = site.split(":")
        for set_name in sets:
            started = time.monotonic()
            variant = variant_of(config, site, set_name, smoke)
            destination = output_directory(output, smoke) / "candidates" / set_name / f"{model}_{name}"
            destination.mkdir(parents=True, exist_ok=True)
            rows = {encoder: {"run_id": run_ids(config, source, site, encoder, variant, [reference])[0], "seed": reference, "stability_group": group_name(config, site, encoder, variant)} for encoder in config["encoders"]}
            identity = {"near_mm": settings_value["near_mm"], "members": members.identifier.tolist(), **{encoder: {"run_id": row["run_id"], "dictionary_sha256": sha256(root / "runs" / row["run_id"] / "dictionary.pt")} for encoder, row in rows.items()}}
            if (destination / "summaries.json").exists():
                assert read_json(destination / "summaries.json") == identity, destination
                with np.load(destination / "summaries.npz") as saved:
                    values = {encoder: saved[encoder] for encoder in rows}
            else:
                values = case_summaries(root, previous, model, name, rows, members, settings_value["near_mm"])
                np.savez_compressed(destination / "summaries.npz", **values)
                write_json(destination / "summaries.json", identity)
            profile_root = root / "profiles" if set_name == "formal" else output_directory(output, smoke) / "profiles"
            profile_summary = read_json(profile_root / f"{model}_{name}" / "summary.json")
            assert profile_summary["variant"] == variant, (profile_summary["variant"], variant)
            assert pd.read_csv(profile_root / f"{model}_{name}" / "members.csv", dtype={"PatientID": str}).identifier.tolist() == members.identifier.tolist()
            with np.load(profile_root / f"{model}_{name}" / "profiles.npz") as saved:
                profile_values = {key: saved[key] for key in saved.files}
            checks = {}
            for encoder, row in rows.items():
                # The case summaries must reproduce the stored profile correlations.
                recomputed = partial(values[encoder][train], shared["labels"][train], shared["size"][train, None])
                stored = profile_values[f"{encoder}_{row['seed']}_partial_train"]
                constant = values[encoder][train].std(0) == 0
                assert (np.isnan(recomputed) == constant).all(), (site, set_name, encoder)
                difference = float(np.abs(recomputed[~constant] - stored[~constant]).max())
                assert difference < 1e-4, (site, set_name, encoder, difference)
                checks[encoder] = {"maximum_difference": difference, "constant_in_discovery": int(constant.sum())}
            random_partial = partial(values["random"][train], shared["labels"][train], shared["size"][train, None])
            threshold = float(np.percentile(np.abs(random_partial[np.isfinite(random_partial)]), settings_value["random_percentile"]))
            random_reference = {"nodule_enrichment": profile_values[f"random_{reference}_nodule_enrichment"]}
            context_data = {**shared, "whole": {encoder: {} for encoder in rows}}
            frames = {}
            for encoder, row in rows.items():
                with np.load(stability_directory(root, output, smoke) / row["stability_group"] / "features.npz") as saved:
                    stability = {key: saved[key] for key in saved.files}
                context_data["generator"] = np.random.default_rng(settings_value["bootstrap_seed"])
                frames[encoder] = analyse(encoder, values[encoder], row, analysis_config, settings_value, profile_values, stability, threshold, random_reference, context_data)
                frames[encoder].to_csv(destination / f"{encoder}_features.csv", index=False)
            confirmed = frames["trained"][frames["trained"].confirmed].assign(strength=lambda frame: frame.partial_discovery.abs()).sort_values(["family", "strength"], ascending=[True, False]).drop(columns="strength")
            confirmed.to_csv(destination / "candidates.csv", index=False)
            summary = {"set": set_name, "variant": variant, "threshold": threshold, "profile_consistency": checks,
                       **{encoder: {**site_summary(frame), "delta_auroc_interval_above_zero": int((frame.confirmed & (frame.delta_auroc_low > 0)).sum()), "max_delta_auroc": float(frame.loc[frame.confirmed, "delta_auroc"].max()) if frame.confirmed.any() else None} for encoder, frame in frames.items()},
                       "runs": {encoder: row["run_id"] for encoder, row in rows.items()}, "seconds": time.monotonic() - started, "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False}
            write_json(destination / "summary.json", summary)
            print("CANDIDATES", site, set_name, summary["trained"], summary["random"], flush=True)


def memorization(config, frame, sites, sets):
    rows = []
    for site in sites:
        for encoder in config["encoders"]:
            for band in config["variants"][config["sites"][site]["variant"]]["nodule_pool"]["bands"]:
                selected = frame[(frame.site == site) & (frame.encoder == encoder) & (frame.region == band)]
                table = selected.pivot_table(index="seed", columns=["set", "tokens_from"], values="fvu")
                gaps = {set_name: table[(set_name, "development")] - table[(set_name, "training_pool")] for set_name in sets}
                row = {"site": site, "encoder": encoder, "band": band, "seeds": len(table)}
                for set_name in sets:
                    row.update({f"{set_name}_training_fvu_median": float(table[(set_name, "training_pool")].median()), f"{set_name}_development_fvu_median": float(table[(set_name, "development")].median()), f"{set_name}_gap_median": float(gaps[set_name].median())})
                if set(SETS) <= set(sets):
                    row["gap_larger_all_seeds"] = bool((gaps["nodule_only"] > gaps["formal"]).all())
                    row["development_not_lower_seeds"] = int((table[("nodule_only", "development")] >= table[("formal", "development")]).sum())
                    row["memorization"] = row["gap_larger_all_seeds"] and row["development_not_lower_seeds"] > len(table) / 2
                rows.append(row)
    return pd.DataFrame(rows)


def candidate_overlap(directory, sites):
    # Descriptive, added after the comparison: best Spearman correlation of each confirmed candidate with the other set's confirmed candidates (training patients).
    members = pd.read_csv(directory / "profiles" / f"{sites[0].replace(':', '_')}" / "members.csv", dtype={"PatientID": str})
    train = (members.split == "train").to_numpy()
    rows = []
    for site in sites:
        values, confirmed = {}, {}
        for set_name in SETS:
            location = directory / "candidates" / set_name / site.replace(":", "_")
            assert read_json(location / "summaries.json")["members"] == members.identifier.tolist()
            with np.load(location / "summaries.npz") as saved:
                values[set_name] = rankdata(saved["trained"][train], axis=0)
            frame = pd.read_csv(location / "trained_features.csv")
            confirmed[set_name] = frame.loc[frame.confirmed, "feature"].to_numpy()
        for source_set, target_set in [("nodule_only", "formal"), ("formal", "nodule_only")]:
            left, right = values[source_set][:, confirmed[source_set]], values[target_set][:, confirmed[target_set]]
            correlation = np.corrcoef(left.T, right.T)[:left.shape[1], left.shape[1]:]
            for feature, row in zip(confirmed[source_set], correlation):
                rows.append({"site": site, "set": source_set, "feature": int(feature), "other_set": target_set, "best_feature": int(confirmed[target_set][row.argmax()]), "best_spearman": float(row.max())})
    return pd.DataFrame(rows)


def summary(config, source, root, output, sites, smoke):
    directory = output_directory(output, smoke)
    sets = ["nodule_only"] if smoke else SETS
    reference = source["grid"]["reference_seed"]
    classifier_rows = []
    for site in sites:
        for set_name in sets:
            for seed, run in zip(seeds_of(config, smoke), run_ids(config, source, site, "trained", variant_of(config, site, set_name, smoke), seeds_of(config, smoke))):
                local = read_json(directory / "classifier" / f"{run}.json")
                entries = [("local", local["metrics"], local["checks_pass"], local["replaced_fraction_mean"])]
                if set_name == "nodule_only":
                    full = read_json(root / "runs" / run / "downstream.json")
                    entries.append(("full", full["metrics"], full["checks_pass"], 1.0))
                for replacement, values, passed, fraction in entries:
                    classifier_rows.append({"site": site, "set": set_name, "seed": seed, "replacement": replacement, "replaced_fraction": fraction, "probability_mae": values["probability_mae"],
                                            "auroc_decrease": values["original_auroc"] - values["recovered_auroc"], "ap_decrease": values["original_ap"] - values["recovered_ap"],
                                            "recovered_auroc": values["recovered_auroc"], "recovered_ap": values["recovered_ap"], "passes": passed})
    classifier_frame = pd.DataFrame(classifier_rows)
    regions_frame = pd.concat([pd.read_csv(directory / "regions" / f"{set_name}_{site.replace(':', '_')}.csv") for site in sites for set_name in sets])
    memorization_frame = memorization(config, regions_frame, sites, sets)
    rows = []
    for site in sites:
        model, name = site.split(":")
        for set_name in sets:
            variant = variant_of(config, site, set_name, smoke)
            found = read_json(directory / "candidates" / set_name / f"{model}_{name}" / "summary.json")
            for encoder in config["encoders"]:
                group = group_name(config, site, encoder, variant)
                stability = read_json(stability_directory(root, output, smoke) / group / "summary.json")
                covered = read_json(directory / "coverage" / f"{group}.json")
                counts = [item["stable_features"] for item in stability["seeds"]]
                assert stability["seeds"][0]["seed"] == reference and counts[0] == covered["stable_features"], group
                sparsity = regions_frame[(regions_frame.site == site) & (regions_frame.set == set_name) & (regions_frame.encoder == encoder) & (regions_frame.seed == reference) & (regions_frame.tokens_from == "development")].set_index("region")
                rows.append({"site": site, "set": set_name, "variant": variant, "encoder": encoder,
                             "stable_reference": counts[0], "stable_min": min(counts), "stable_max": max(counts),
                             "stable_nodule_enriched_3": covered["nodule_enriched"]["3.0"]["stable"], "nodule_enriched_3": covered["nodule_enriched"]["3.0"]["features"],
                             **{f"stable_ev_{region}": covered["regions"][region]["stable_explained_variance"] for region in covered["regions"]},
                             **{f"ev_{region}": covered["regions"][region]["explained_variance"] for region in covered["regions"]},
                             "nodule_minus_far": covered["nodule_minus_far"], "nodule_minus_far_low": covered["interval"]["nodule_minus_far_low"], "nodule_minus_far_high": covered["interval"]["nodule_minus_far_high"],
                             **{f"l0_{region}": float(sparsity.loc[region, "l0_mean"]) for region in sparsity.index},
                             **{key: found[encoder][key] for key in ["discovery_selected", "confirmed", "confirmed_positive", "confirmed_negative", "beyond_morphology", "families", "stable_enrichment_above_random_95", "delta_auroc_interval_above_zero", "max_delta_auroc"]},
                             "discovery_threshold": found["threshold"]})
    comparison = pd.DataFrame(rows)
    gate = {site: bool(classifier_frame[(classifier_frame.site == site) & (classifier_frame.set == "nodule_only") & (classifier_frame.replacement == "local")].passes.all()) for site in sites}
    overlap = {}
    if not smoke:
        overlap_frame = candidate_overlap(directory, sites)
        overlap_frame.to_csv(directory / "candidate_overlap.csv", index=False)
        overlap = {f"{site} {set_name}": {"confirmed": int(len(group)), "best_spearman_median": float(group.best_spearman.median()), "at_least_0.5": int((group.best_spearman >= 0.5).sum()), "at_least_0.7": int((group.best_spearman >= 0.7).sum())}
                   for (site, set_name), group in overlap_frame.groupby(["site", "set"])}
    classifier_frame.to_csv(directory / "classifier.csv", index=False)
    memorization_frame.to_csv(directory / "memorization.csv", index=False)
    regions_frame.to_csv(directory / "regions.csv", index=False)
    comparison.to_csv(directory / "comparison.csv", index=False)
    write_json(directory / "summary.json", {"run_id": config["run_id"], "smoke": smoke, "local_replacement_gate": gate, "memorization": memorization_frame.to_dict("records"), "comparison": comparison.to_dict("records"), "candidate_overlap": overlap,
                                            "config_sha256": sha256(CONFIG_PATH), "code_sha256": sha256(Path(__file__)), "created_at": timestamp(), "test_used": False})
    print(comparison.to_string(), flush=True)
    print(classifier_frame.groupby(["site", "set", "replacement"])[["probability_mae", "auroc_decrease", "ap_decrease"]].agg(["min", "max"]).to_string(), flush=True)
    print(memorization_frame.to_string(), flush=True)
    print("OVERLAP", overlap, flush=True)
    print("GATE", gate, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["jobs", "train-smoke", "stability-smoke", "classifier", "regions", "profiles", "candidates", "summary"])
    parser.add_argument("--sites", help="comma-separated model:site; default all configured sites")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sets", help="comma-separated dictionary sets (formal, nodule_only); default both, or nodule_only for smoke")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    config, source, root, output, previous = settings()
    sites = args.sites.split(",") if args.sites else list(config["sites"])
    assert set(sites) <= set(config["sites"]), sites
    sets = args.sets.split(",") if args.sets else (["nodule_only"] if args.smoke else SETS)
    assert set(sets) <= set(SETS) and not (args.smoke and "formal" in sets), sets
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "jobs":
        write_jobs(config, source, output, args.smoke)
    elif args.stage == "train-smoke":
        train_smoke(config, source, root)
    elif args.stage == "stability-smoke":
        stability_smoke(config, source, root, output)
    elif args.stage == "classifier":
        classifier(config, source, root, output, previous, sites, sets, args.smoke)
    elif args.stage == "regions":
        regions(config, source, root, output, previous, sites, sets, args.smoke)
    elif args.stage == "profiles":
        build_profiles(config, source, root, output, sites, args.smoke)
    elif args.stage == "candidates":
        candidates(config, source, root, output, previous, sites, sets, args.smoke)
    else:
        summary(config, source, root, output, sites, args.smoke)


if __name__ == "__main__":
    main()
