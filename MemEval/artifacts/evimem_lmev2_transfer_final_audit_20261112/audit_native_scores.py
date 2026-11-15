#!/usr/bin/env python3
"""Replay original native metrics and cached judge replies without model calls."""
import gzip
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from audit_generation_traces import ARMS, OUT, ROOT, RUN, compare_usage, digest, file_digest, read, read_rows, require, sum_records

EVALUATION = RUN / "evaluation"
PRIMARY = ROOT / "artifacts/evimem_lmev2_transfer_primary_20261112/summary.json"
NATIVE_ROOT = Path("/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway")
NATIVE_FILE = NATIVE_ROOT / "evaluation/qa_eval_metrics.py"
NATIVE_HASH = "41a9e09c741578117459a2bbdf23be69cd493ceffd98931a3d4efafb9cfb475c"
LLM_NAMES = {"llm_abstention_checker", "llm_gotchas_checker"}
RULE_NAMES = {"norm_phrase_set_match", "norm_phrase_set_match_ordered", "mc_choice_match", "mc_choice_set_match"}


def native_module():
    require(file_digest(NATIVE_FILE) == NATIVE_HASH, "original native grader hash")
    sys.path.append(str(NATIVE_ROOT))
    spec = importlib.util.spec_from_file_location("independent_native_metrics_audit", NATIVE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def blocked_client(**kwargs):
        raise AssertionError("Live judge client creation is forbidden in this audit")
    module._create_openai_client = blocked_client
    return module


def accuracy(rows):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    return {"count": n, "correct": correct, "accuracy": correct / n if n else None}


def run_audit():
    native = native_module()
    gm, manifest, progress = read(RUN / "manifest.json"), read(EVALUATION / "manifest.json"), read(EVALUATION / "progress.json")
    identity, frozen = manifest["identity_sha256"], manifest["identity"]
    require(identity == digest(frozen), "score identity")
    require(frozen["generation_identity_sha256"] == gm["identity_sha256"], "generation binding")
    require(frozen["generation_results_sha256"] == file_digest(RUN / "results.jsonl"), "generation export binding")
    require(frozen["native_grader_sha256"] == NATIVE_HASH, "native rubric binding")
    for path, expected in frozen["source_sha256"].items():
        require(file_digest(ROOT / path) == expected, "frozen source identity")
    require(progress["identity_sha256"] == identity and progress["status"] == "complete" and progress["complete"] is True and progress["failures"] == [], "complete scoring")
    require(progress["results_scored_sha256"] == file_digest(EVALUATION / "results_scored.jsonl"), "score export binding")
    data = Path(gm["data"])
    require(file_digest(data / "targets.jsonl") == frozen["targets_sha256"], "target binding")
    target_rows = read_rows(data / "targets.jsonl")
    targets = {r["case_id"]: r for r in target_rows}
    case_ids = gm["identity"]["case_ids"]
    require(len(target_rows) == len(targets) == len(case_ids) == 451 and set(targets) == set(case_ids), "all native targets")
    rows, generated = read_rows(EVALUATION / "results_scored.jsonl"), read_rows(RUN / "results.jsonl")
    cells, original = {(r["case_id"], r["arm"]): r for r in rows}, {(r["case_id"], r["arm"]): r for r in generated}
    require(len(rows) == len(cells) == 3157 and set(cells) == {(c, a) for c in case_ids for a in ARMS}, "3157 registered scored cells")
    jobs = {}
    for pair, row in cells.items():
        require(all(row[k] == value for k, value in original[pair].items()), "scoring preserves generated record")
        target = targets[row["case_id"]]
        require(row["scoring_identity_sha256"] == identity and type(row["correct"]) is bool, "binary scoring identity")
        for field in ("domain", "category", "eval_name", "is_abstention_problem"):
            require(row[field] == target[field], "target metadata")
        key = digest([identity, row["case_id"], row["answer"], target])
        require(key == row["score_key"], "per-case exact answer/target deduplication")
        jobs.setdefault(key, (row, target))
    require(progress["unique_answers"] == progress["unique_scores"] == len(jobs), "unique answer count")
    checkpoint_paths = {p.stem: p for p in (EVALUATION / "score_checkpoints").glob("*.json")}
    require(set(checkpoint_paths) == set(jobs), "complete exact unique score checkpoints")

    physical, logical, caches, stage_cache = {}, {}, {}, {}
    for directory, values, idfield in (("physical_traces", physical, "attempt_id"), ("logical_traces", logical, "cache_key_sha256")):
        for path in (EVALUATION / directory).rglob("*.json"):
            value = read(path)
            require(value["record_sha256"] == digest({k: v for k, v in value.items() if k != "record_sha256"}), "judge trace digest")
            require(value["identity_sha256"] == identity and value["status"] == "complete", "complete judge trace identity")
            require(value[idfield] not in values, "unique judge trace")
            require(value["model"] == "gpt-5.2" and value["metadata"]["expected_response_model"] == "gpt-5.2-2025-12-11", "judge model snapshot")
            require(path.relative_to(EVALUATION / directory).parts == (digest(value["metadata"]["case_id"]), digest(value["metadata"]["stage"]), value[idfield] + ".json"), "judge trace path binding")
            values[value[idfield]] = value
    for key, value in logical.items():
        origin = physical[value["source_physical_attempt_id"]]
        for field in ("identity_sha256", "cache_key_sha256", "request_sha256", "response_sha256", "metadata", "usage", "elapsed_seconds"):
            require(value[field] == origin[field], "judge logical/physical binding")
        require(origin["response_model"] == "gpt-5.2-2025-12-11" and origin["reasoning_effort"] == "medium" and origin["max_output_tokens"] == 2048, "judge physical settings")
        with gzip.open(EVALUATION / "request_traces" / (key + ".json.gz"), "rt") as stream:
            cache = json.load(stream)
        require(cache["identity_sha256"] == identity and cache["status"] == "complete", "judge cache identity")
        require(cache["request_sha256"] == digest([identity, cache["request"]]), "judge exact request digest")
        require(cache["cache_key_sha256"] == key == digest([cache["request_sha256"], cache["metadata"]]), "judge cache key")
        require(cache["response_sha256"] == digest(cache["response"]), "judge raw response digest")
        for field in ("metadata", "request_sha256", "response_sha256"):
            require(cache[field] == value[field], "judge cache/trace binding")
        response = cache["response"]
        require(response["model"] == "gpt-5.2-2025-12-11" and len(response["choices"]) == 1 and response["choices"][0]["finish_reason"] == "stop", "complete judge response")
        require(not response["choices"][0]["message"].get("refusal"), "no judge refusal")
        usage = response.get("usage") or {}
        expected_usage = {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"), "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}
        flags = {k: type(v) is int and v >= 0 for k, v in expected_usage.items()}
        expected_usage = {k: v if flags[k] else 0 for k, v in expected_usage.items()}
        expected_usage["usage_complete"] = all(flags.values())
        require(value["usage"] == expected_usage, "judge raw-response token usage")
        caches[key] = cache
        stage = (cache["metadata"]["case_id"], cache["metadata"]["stage"])
        require(stage not in stage_cache, "unique judge stage")
        stage_cache[stage] = cache
    require(len(physical) == len(logical) == len(caches), "judge calls have unique complete origins")
    require({v["source_physical_attempt_id"] for v in logical.values()} == set(physical), "all judge physical attempts used")
    require({p.name[:-8] for p in (EVALUATION / "request_traces").glob("*.json.gz")} == set(caches), "no orphan judge cache")

    rescored, seen_cache_keys = {}, set()
    score_counts, native_labels, attempts_histogram = Counter(), Counter(), Counter()
    for key, (row, target) in jobs.items():
        checkpoint = read(checkpoint_paths[key])
        require(checkpoint["status"] == "complete" and checkpoint["identity_sha256"] == identity and checkpoint["score_key"] == key, "score checkpoint identity")
        require(checkpoint["case_id"] == row["case_id"] and checkpoint["answer_sha256"] == digest(row["answer"]) and checkpoint["target_sha256"] == digest(target), "checkpoint inputs")
        require(checkpoint["result_sha256"] == digest(checkpoint["result"]), "checkpoint result digest")
        answer = row["answer"].strip()
        canonical = "\\boxed{" + answer + "}"
        name = native.eval_name(target["eval_function"])
        require(name in LLM_NAMES | RULE_NAMES, "registered native metric")
        result = {"native_grader_sha256": NATIVE_HASH, "eval_function": target["eval_function"], "eval_name": name, "is_unknown": native.is_unknown(answer), "answer": answer, "canonical_response": canonical}
        if name in RULE_NAMES:
            correct = native.score_to_bool(native.eval_from_spec(target["eval_function"], answer, target["answer_gold"]))
            result.update(correct=bool(correct and not result["is_unknown"]), judge_called=False, judge_attempts=0)
            score_counts["native_rule_jobs"] += 1
        else:
            prior = []
            for attempt in (1, 2):
                cache = stage_cache[row["case_id"], f"NATIVE_SCORE/{key}/attempt_{attempt}"]
                seen_cache_keys.add(cache["cache_key_sha256"])
                response = cache["response"]
                text = response["choices"][0]["message"]["content"]
                try:
                    label, _ = native._parse_llm_binary_judgement(text)
                except (ValueError, TypeError):
                    prior.append("unparseable_native_binary_judgment")
                    continue
                native_labels[label] += 1
                recorded_requests = []
                def offline_create(**request):
                    timeout = request.pop("timeout", None)
                    require(timeout == 43200.0, "native timeout retained outside request body")
                    require(request == cache["request"], "exact original native rubric and request parameters")
                    recorded_requests.append(request)
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
                offline = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=offline_create)), close=lambda: None)
                native._create_openai_client = lambda **kwargs: offline
                correct = native.score_to_bool(native.eval_from_spec(target["eval_function"], canonical, target["answer_gold"], question_item={"question": target["question"]}, parsed_prediction=answer, model_response=canonical, evaluator_model="gpt-5.2", evaluator_base_url="offline-recorded-audit", evaluator_reasoning_effort="medium", evaluator_max_completion_tokens=2048, evaluator_temperature=None, evaluator_top_p=None, evaluator_timeout_seconds=43200.0))
                require(len(recorded_requests) == 1 and correct == (label == 1), "native checker and original binary parser agree")
                result.update(correct=bool(correct and not result["is_unknown"]), judge_called=True, judge_attempts=attempt, prior_response_errors=prior)
                attempts_histogram[attempt] += 1
                break
            else:
                raise AssertionError("No usable recorded native judgement")
            score_counts["native_llm_jobs"] += 1
        require(result == checkpoint["result"], "independent native score equals saved checkpoint")
        rescored[key] = result
    require(seen_cache_keys == set(caches), "every model judgment independently parsed and used")
    for row in rows:
        require(row["correct"] == rescored[row["score_key"]]["correct"], "all exported labels match native replay")
    compare_usage(progress["physical_usage"], list(physical.values()), "judge physical totals")
    require(progress["physical_usage"]["successful_calls"] == len(physical) and progress["physical_usage"]["failed_calls"] == 0, "judge success/failure totals")

    empty_ids = set()
    with (data / "inputs.jsonl").open() as stream:
        for line in stream:
            packet = json.loads(line)
            if not packet["source_catalog"]:
                empty_ids.add(packet["case_id"])
    per_arm, contrasts = {}, {}
    for arm in ARMS:
        group = [cells[c, arm] for c in case_ids]
        per_arm[arm] = {**accuracy(group), "domain": {d: accuracy([r for r in group if r["domain"] == d]) for d in ("enterprise", "web")}, "empty_evidence": accuracy([r for r in group if r["case_id"] in empty_ids]), "unknown_count": sum(native.is_unknown(r["answer"]) for r in group)}
    for comparator in ARMS:
        if comparator == "SELECTIVE_PATCH":
            continue
        wins = [c for c in case_ids if cells[c, "SELECTIVE_PATCH"]["correct"] and not cells[c, comparator]["correct"]]
        losses = [c for c in case_ids if not cells[c, "SELECTIVE_PATCH"]["correct"] and cells[c, comparator]["correct"]]
        both_correct = sum(cells[c, "SELECTIVE_PATCH"]["correct"] and cells[c, comparator]["correct"] for c in case_ids)
        both_wrong = sum(not cells[c, "SELECTIVE_PATCH"]["correct"] and not cells[c, comparator]["correct"] for c in case_ids)
        require(len(wins) + len(losses) + both_correct + both_wrong == 451, "paired full denominator")
        contrasts[comparator] = {"paired_wins": len(wins), "paired_losses": len(losses), "net_correct": len(wins) - len(losses), "delta_accuracy": (len(wins) - len(losses)) / 451, "both_correct": both_correct, "both_wrong": both_wrong, "win_case_ids": wins, "loss_case_ids": losses}

    primary = read(PRIMARY)
    require(primary["scope"] == "primary_small451" and primary["case_count"] == 451 and primary["domain_counts"] == {"enterprise": 211, "web": 240}, "primary denominator")
    for arm, values in per_arm.items():
        reported = primary["operating_points"][arm]
        for field in ("count", "correct", "accuracy", "unknown_count"):
            require(reported[field] == values[field], "independent arm accuracy vs primary")
        for domain, metrics in values["domain"].items():
            require(all(reported["splits"]["domain"][domain][k] == v for k, v in metrics.items()), "independent domain accuracy vs primary")
        require(all(reported["splits"]["frozen_evidence"]["empty"][k] == v for k, v in values["empty_evidence"].items()), "independent empty denominator vs primary")
    for comparator, values in contrasts.items():
        reported = primary["paired_contrasts"][comparator]
        require(all(reported[k] == v for k, v in values.items() if not k.endswith("case_ids")), "independent paired results vs primary")
    generation_audit = read(OUT / "generation_trace_audit.json")
    for arm, costs in generation_audit["per_arm"].items():
        for scope in ("revision_only", "fresh_reader_plus_revision"):
            for field in ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "input_plus_output_tokens"):
                require(primary["operating_points"][arm]["cost"][scope][field] == costs[scope][field], "independent trace costs vs primary")
    mixtures = {}
    for family, family_arms in (("generic", ("BASE", "GENERIC_1", "GENERIC_2")), ("critique", ("BASE", "CRITIQUE_REWRITE"))):
        for budget in ("calls", "input_plus_output_tokens"):
            points = sorted((generation_audit["per_arm"][a]["fresh_reader_plus_revision"][budget] / 451, i, a) for i, a in enumerate(family_arms))
            target = generation_audit["per_arm"]["SELECTIVE_PATCH"]["fresh_reader_plus_revision"][budget] / 451
            match = next((a for cost, _, a in points if math.isclose(cost, target, rel_tol=1e-12, abs_tol=1e-12)), None)
            weights = {match: 1.0} if match is not None else None
            if weights is None:
                for (low, _, a), (high, _, b) in zip(points, points[1:]):
                    if low < target < high:
                        upper = (target - low) / (high - low)
                        weights = {a: 1 - upper, b: upper}
                        break
            require(weights is not None, "registered cost mixture bracket")
            expected_accuracy = sum(weight * per_arm[arm]["accuracy"] for arm, weight in weights.items())
            name = f"{family}_{budget}"
            reported = primary["expected_cost_mixtures"][name]
            require(reported["weights"] == weights and reported["accuracy"] == expected_accuracy and reported["main_minus_mixture"] == per_arm["SELECTIVE_PATCH"]["accuracy"] - expected_accuracy, "independent cost-only mixture point vs primary")
            mixtures[name] = {"weights": weights, "accuracy": expected_accuracy, "main_minus_mixture": per_arm["SELECTIVE_PATCH"]["accuracy"] - expected_accuracy}

    result = {"status": "pass", "scope": "Independent original-native rule replay, original-native cached-judgment parser and exact prompt replay, complete accuracy/paired-count/domain/cost point crosscheck. No API calls.", "run": str(RUN), "scoring_identity_sha256": identity, "results_scored_sha256": progress["results_scored_sha256"], "native_grader_sha256": NATIVE_HASH, "audit_script_sha256": file_digest(Path(__file__)), "primary_summary_sha256": file_digest(PRIMARY), "coverage": {"cases": 451, "rows": len(rows), "unique_scores": len(jobs), "native_rule_items": sum(native.eval_name(t["eval_function"]) in RULE_NAMES for t in targets.values()), "native_llm_items": sum(native.eval_name(t["eval_function"]) in LLM_NAMES for t in targets.values()), **score_counts, "judge_responses_parsed": len(seen_cache_keys), "judge_attempts_histogram": dict(attempts_histogram), "parsed_native_label_counts": dict(native_labels), "empty_evidence_cases": len(empty_ids)}, "physical_judge": sum_records(list(physical.values())), "per_arm": per_arm, "paired_contrasts": contrasts, "expected_cost_mixture_points": mixtures, "primary_comparison": "All arm accuracy points, six paired counts, domain counts/accuracies, empty-evidence denominators, independently traced arm costs, and four cost-only expected-mixture points match the primary analyzer. Bootstrap code was independently reviewed earlier; bootstrap draw values were not rerun here.", "interpretation": "The SELECTIVE_PATCH minus BASE point change is small and its registered exploratory interval includes zero. These fixed, previously exposed benchmark outputs do not establish unseen-source or generation-variance generalization. Native rubric and parser fidelity do not establish independent human judgment accuracy."}
    (OUT / "native_score_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Independent native scoring audit", "", f"PASS: all {len(rows):,} exported cells agree with independent native replay of {score_counts['native_rule_jobs']} deterministic unique scores and all {len(seen_cache_keys)} cached judge responses. No API calls.", "", "| Arm | Correct / 451 | Accuracy | Enterprise / 211 | Web / 240 |", "|---|---:|---:|---:|---:|"]
    for arm, values in per_arm.items():
        lines.append(f"| {arm} | {values['correct']} | {100 * values['accuracy']:.2f}% | {values['domain']['enterprise']['correct']} | {values['domain']['web']['correct']} |")
    lines.extend(["", "| SELECTIVE_PATCH comparator | Wins | Losses | Net correct |", "|---|---:|---:|---:|"])
    for arm, values in contrasts.items():
        lines.append(f"| {arm} | {values['paired_wins']} | {values['paired_losses']} | {values['net_correct']:+d} |")
    lines.extend(["", result["primary_comparison"], "", result["interpretation"], "", "Frozen source files and run outputs were read only. Exact target, scoring identity, request, response, checkpoint and physical-origin hashes were checked. Unknown token usage is preserved as null with observed partial sums; all observed Judge usage was complete.", ""])
    (OUT / "NATIVE_SCORE_AUDIT.md").write_text("\n".join(lines))
    print(json.dumps({"status": "pass", "coverage": result["coverage"], "per_arm": per_arm, "paired_contrasts": {a: {k: v for k, v in values.items() if not k.endswith("case_ids")} for a, values in contrasts.items()}, "physical_judge": result["physical_judge"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run_audit()
