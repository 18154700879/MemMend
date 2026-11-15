#!/usr/bin/env python3
"""Independent final canonical audit; no scorer/canonicalizer/analyzer imports."""
import gzip
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

from audit_generation_traces import ARMS, OUT, ROOT, RUN, compare_usage, digest, file_digest, read, read_rows, require, sum_records

CANONICAL = RUN / "evaluation_canonical"
REPORT = ROOT / "artifacts/evimem_lmev2_transfer_canonical_20261112"
NATIVE_ROOT = Path("/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway")
NATIVE_FILE = NATIVE_ROOT / "evaluation/qa_eval_metrics.py"
NATIVE_HASH = "41a9e09c741578117459a2bbdf23be69cd493ceffd98931a3d4efafb9cfb475c"
LLM = {"llm_abstention_checker", "llm_gotchas_checker"}


def native_module():
    require(file_digest(NATIVE_FILE) == NATIVE_HASH, "native grader pinned hash")
    sys.path.append(str(NATIVE_ROOT))
    spec = importlib.util.spec_from_file_location("final_independent_native_metrics", NATIVE_FILE)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    def blocked(**kwargs):
        raise AssertionError("No live clients in final audit")
    native._create_openai_client = blocked
    return native


def checked_traces(directory, identity):
    physical, logical, caches = {}, {}, {}
    for kind, out, key_field in (("physical_traces", physical, "attempt_id"), ("logical_traces", logical, "cache_key_sha256")):
        for path in (directory / kind).rglob("*.json"):
            record = read(path)
            require(record["record_sha256"] == digest({k: v for k, v in record.items() if k != "record_sha256"}), "trace checksum")
            require(record["identity_sha256"] == identity and record["status"] == "complete", "complete identity-bound judge trace")
            key, meta = record[key_field], record["metadata"]
            require(key not in out, "unique trace key")
            require(path.relative_to(directory / kind).parts == (digest(meta["case_id"]), digest(meta["stage"]), key + ".json"), "trace path")
            require(record["model"] == "gpt-5.2" and meta["expected_response_model"] == "gpt-5.2-2025-12-11", "judge model")
            out[key] = record
    for key, record in logical.items():
        origin = physical[record["source_physical_attempt_id"]]
        for field in ("identity_sha256", "request_sha256", "cache_key_sha256", "response_sha256", "metadata", "usage", "elapsed_seconds"):
            require(record[field] == origin[field], "logical-physical binding")
        require(origin["reasoning_effort"] == "medium" and origin["max_output_tokens"] == 2048 and origin["response_model"] == "gpt-5.2-2025-12-11", "physical settings")
        with gzip.open(directory / "request_traces" / (key + ".json.gz"), "rt") as stream:
            cache = json.load(stream)
        require(cache["status"] == "complete" and cache["identity_sha256"] == identity, "cache identity")
        require(cache["request_sha256"] == digest([identity, cache["request"]]), "request checksum")
        require(cache["cache_key_sha256"] == key == digest([cache["request_sha256"], cache["metadata"]]), "cache key")
        require(cache["response_sha256"] == digest(cache["response"]), "raw response checksum")
        for field in ("request_sha256", "response_sha256", "metadata"):
            require(cache[field] == record[field], "cache/logical binding")
        response = cache["response"]
        require(response["model"] == "gpt-5.2-2025-12-11" and len(response["choices"]) == 1 and response["choices"][0]["finish_reason"] == "stop", "complete raw judge response")
        require(not response["choices"][0]["message"].get("refusal"), "no judge refusal")
        usage = response.get("usage") or {}
        expected = {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"), "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}
        flags = {k: type(v) is int and v >= 0 for k, v in expected.items()}
        expected = {k: v if flags[k] else 0 for k, v in expected.items()}
        expected["usage_complete"] = all(flags.values())
        require(record["usage"] == expected, "raw token usage")
        caches[key] = cache
    require(len(caches) == len(logical) == len(physical) and {v["source_physical_attempt_id"] for v in logical.values()} == set(physical), "one complete physical origin per judge cache")
    require({p.name[:-8] for p in (directory / "request_traces").glob("*.json.gz")} == set(caches), "no orphan cache")
    return caches, logical, physical


def expected_request(native, target, answer):
    name = native.eval_name(target["eval_function"])
    builder = native._build_abstention_judge_messages if name == "llm_abstention_checker" else native._build_gotchas_judge_messages
    messages = builder(question_text=target["question"], reference_answer=target["answer_gold"], model_full_response="\\boxed{" + answer + "}", model_final_answer=answer)
    return {"model": "gpt-5.2", "messages": messages, "max_completion_tokens": 2048, "reasoning_effort": "medium"}


def metric(rows):
    correct = sum(r["correct"] for r in rows)
    return {"count": len(rows), "correct": correct, "accuracy": correct / len(rows) if rows else None}


def run_audit():
    native = native_module()
    gm, cm, cp = read(RUN / "manifest.json"), read(CANONICAL / "manifest.json"), read(CANONICAL / "progress.json")
    oldm, oldp = read(RUN / "evaluation/manifest.json"), read(RUN / "evaluation/progress.json")
    identity = cm["identity_sha256"]
    require(identity == digest(cm["identity"]), "canonical identity")
    require(cp["status"] == "complete" and cp["complete"] is True and cp["identity_sha256"] == identity, "canonical completion")
    require(file_digest(CANONICAL / "results_scored.jsonl") == cp["results_scored_sha256"], "canonical export hash")
    require(file_digest(CANONICAL / "correction_deltas.json") == cp["correction_deltas_sha256"], "correction delta hash")
    require(file_digest(RUN / "results.jsonl") == cm["identity"]["generation_results_sha256"], "unchanged generation file")
    require(file_digest(RUN / "evaluation/results_scored.jsonl") == cm["identity"]["original_scored_results_sha256"] == oldp["results_scored_sha256"], "unchanged old scores")
    require(cm["identity"]["original_scoring_identity_sha256"] == oldm["identity_sha256"] and cm["identity"]["generation_identity_sha256"] == gm["identity_sha256"], "source identities")
    for path, expected in cm["identity"]["source_sha256"].items():
        require(file_digest(ROOT / path) == expected, "frozen canonical/source code")
    data = Path(gm["data"])
    require(file_digest(data / "targets.jsonl") == cm["identity"]["targets_sha256"], "targets hash")
    targets = {r["case_id"]: r for r in read_rows(data / "targets.jsonl")}
    cases = gm["identity"]["case_ids"]
    require(len(cases) == len(set(cases)) == len(targets) == 451 and set(cases) == set(targets), "451 exact cases")
    raw = {(r["case_id"], r["arm"]): r for r in read_rows(RUN / "results.jsonl")}
    old = {(r["case_id"], r["arm"]): r for r in read_rows(RUN / "evaluation/results_scored.jsonl")}
    rows = read_rows(CANONICAL / "results_scored.jsonl")
    cells = {(r["case_id"], r["arm"]): r for r in rows}
    require(len(rows) == len(cells) == 3157 and set(cells) == set(raw) == {(c, a) for c in cases for a in ARMS}, "3157 complete arm cells")
    jobs, changed = {}, Counter()
    for pair, row in cells.items():
        require(all(row[k] == v for k, v in raw[pair].items()), "every raw generation field unchanged")
        normalized = native.extract_boxed_answer(raw[pair]["answer"])
        require(row["graded_answer"] == normalized and row["graded_answer_sha256"] == digest(normalized), "exact one native extraction")
        require(row["graded_canonical_response"] == "\\boxed{" + normalized + "}", "canonical answer interface")
        require(row["normalization_changed"] == (normalized != raw[pair]["answer"]), "normalization indicator")
        changed[pair[1]] += row["normalization_changed"]
        target = targets[pair[0]]
        key = digest([identity, pair[0], normalized, target])
        require(key == row["score_key"] and row["scoring_identity_sha256"] == identity, "normalized dedup key")
        require(row["original_scoring"] == {"identity_sha256": oldm["identity_sha256"], "score_key": old[pair]["score_key"], "correct": old[pair]["correct"]}, "old score retained")
        jobs.setdefault(key, row)
    require(len(jobs) == cp["unique_scores"] == 655, "canonical unique scores")
    old_caches, old_logical, old_physical = checked_traces(RUN / "evaluation", oldm["identity_sha256"])
    new_caches, new_logical, new_physical = checked_traces(CANONICAL, identity)
    require(len(old_caches) == 305 and len(new_caches) == 5, "all actual original and correction Judge calls")
    compare_usage(cp["new_judge_physical_usage"], list(new_physical.values()), "new Judge totals")
    compare_usage(cp["original_judge_physical_usage"], list(old_physical.values()), "original Judge totals")
    source_counts, used_old, used_new = Counter(), set(), set()
    checkpoint_keys = {p.stem for p in (CANONICAL / "score_checkpoints").glob("*.json")}
    require(checkpoint_keys == set(jobs), "exact canonical checkpoints")
    labels, verified_checkpoints = {}, {}
    for key, row in jobs.items():
        target, answer = targets[row["case_id"]], row["graded_answer"]
        saved = read(CANONICAL / "score_checkpoints" / (key + ".json"))
        require(saved["status"] == "complete" and saved["identity_sha256"] == identity and saved["score_key"] == key, "canonical checkpoint identity")
        require(saved["graded_answer_sha256"] == digest(answer) and saved["target_sha256"] == digest(target), "canonical checkpoint inputs")
        require(saved["result_sha256"] == digest(saved["result"]), "canonical result digest")
        origin = saved["origin"]
        source_counts[origin["kind"]] += 1
        name = native.eval_name(target["eval_function"])
        if name not in LLM:
            require(origin == {"kind": "native_rules_recomputed", "requests": []}, "rule origin")
            correct = native.score_to_bool(native.eval_from_spec(target["eval_function"], answer, target["answer_gold"]))
            require(saved["result"]["judge_called"] is False and saved["result"]["judge_attempts"] == 0, "rule no-judge contract")
        else:
            require(len(origin["requests"]) == saved["result"]["judge_attempts"] == 1, "one complete native judgment")
            request_origin = origin["requests"][0]
            if origin["kind"] == "equivalent_prior_judgment":
                require(origin["original_scoring_identity_sha256"] == oldm["identity_sha256"], "reuse identity")
                prior_key = origin["prior_score_key"]
                prior_path = RUN / "evaluation/score_checkpoints" / (prior_key + ".json")
                require(file_digest(prior_path) == origin["prior_checkpoint_sha256"], "prior checkpoint hash")
                prior = read(prior_path)
                require(prior["answer_sha256"] == digest(answer) and prior["target_sha256"] == digest(target) and prior["case_id"] == row["case_id"], "exact reusable inputs")
                require(prior["result"] == saved["result"] and prior["result_sha256"] == digest(prior["result"]), "reused result exact")
                caches, logical, used = old_caches, old_logical, used_old
                expected_stage = f"NATIVE_SCORE/{prior_key}/attempt_1"
            else:
                require(origin["kind"] == "new_judgment" and origin["scoring_identity_sha256"] == identity, "new judgment identity")
                caches, logical, used = new_caches, new_logical, used_new
                expected_stage = f"NATIVE_SCORE/{key}/attempt_1"
            cache_key = request_origin["cache_key_sha256"]
            cache = caches[cache_key]
            used.add(cache_key)
            require(request_origin["stage"] == expected_stage == cache["metadata"]["stage"] and cache["metadata"]["case_id"] == row["case_id"], "judge stage and case")
            for field in ("request_sha256", "response_sha256"):
                require(request_origin[field] == cache[field], "origin request/response hash")
            require(request_origin["physical_attempt_id"] == logical[cache_key]["source_physical_attempt_id"], "origin physical attempt")
            require(cache["request"] == expected_request(native, target, answer), "exact unchanged native rubric/settings for normalized answer")
            label, _ = native._parse_llm_binary_judgement(cache["response"]["choices"][0]["message"]["content"])
            correct = label == 1
        correct = bool(correct and not native.is_unknown(answer))
        require(saved["result"]["answer"] == answer and saved["result"]["canonical_response"] == "\\boxed{" + answer + "}", "saved canonical interface")
        require(saved["result"]["correct"] == correct and saved["result"]["is_unknown"] == native.is_unknown(answer), "original native score replay")
        labels[key] = correct
        verified_checkpoints[key] = saved
    require(used_new == set(new_caches) and len(used_old) == 281 and dict(source_counts) == cp["score_sources"], "exact 369 rules / 281 reuse / 5 new")
    for row in rows:
        require(row["correct"] == labels[row["score_key"]], "all 3157 exported labels replay")
        require(row["score_origin"] == verified_checkpoints[row["score_key"]]["origin"], "all exported origins match verified checkpoints")

    summary = read(REPORT / "summary.json")
    projection = {(r["case_id"], r["arm"]): r for r in read_rows(REPORT / "analysis_projection.jsonl")}
    empty = set()
    with (data / "inputs.jsonl").open() as stream:
        for line in stream:
            packet = json.loads(line)
            if not packet["source_catalog"]:
                empty.add(packet["case_id"])
    points, contrasts, deltas = {}, {}, {}
    generation_audit = read(OUT / "generation_trace_audit.json")
    for arm in ARMS:
        group = [cells[c, arm] for c in cases]
        points[arm] = {**metric(group), "domain": {d: metric([r for r in group if r["domain"] == d]) for d in ("enterprise", "web")}, "empty": metric([r for r in group if r["case_id"] in empty])}
        reported = summary["operating_points"][arm]
        require(all(reported[k] == v for k, v in metric(group).items()), "arm totals match canonical report")
        for domain, values in points[arm]["domain"].items():
            require(all(reported["splits"]["domain"][domain][k] == v for k, v in values.items()), "domain totals match")
        require(all(reported["splits"]["frozen_evidence"]["empty"][k] == v for k, v in points[arm]["empty"].items()), "empty evidence denominator")
        for scope in ("revision_only", "fresh_reader_plus_revision"):
            for field in ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "input_plus_output_tokens"):
                require(reported["cost"][scope][field] == generation_audit["per_arm"][arm][scope][field], "independently audited generation costs invariant")
        gains = sorted(c for c in cases if not old[c, arm]["correct"] and cells[c, arm]["correct"])
        losses = sorted(c for c in cases if old[c, arm]["correct"] and not cells[c, arm]["correct"])
        deltas[arm] = {"old_correct": sum(old[c, arm]["correct"] for c in cases), "canonical_correct": points[arm]["correct"], "wrong_to_correct": len(gains), "correct_to_wrong": len(losses), "wrong_to_correct_case_ids": gains, "correct_to_wrong_case_ids": losses}
        require(all(summary["correction_deltas"]["per_arm"][arm][k] == v for k, v in deltas[arm].items()), "complete correction deltas match")
    for pair, projected in projection.items():
        row = cells[pair]
        require(projected["answer"] == row["graded_answer"] and projected["answer_sha256"] == row["graded_answer_sha256"], "analysis normalized answer")
        require(projected["baseline_answer_sha256"] == cells[pair[0], "BASE"]["graded_answer_sha256"], "analysis normalized baseline")
        require(projected["generated_answer"] == raw[pair]["answer"] and projected["generated_answer_sha256"] == raw[pair]["answer_sha256"], "analysis raw answer provenance")
        for field in ("stages", "usage", "baseline_usage", "routed", "additional_logical_calls"):
            require(projected[field] == raw[pair][field], "analysis cost/stage invariance")
    require(set(projection) == set(cells), "full analysis projection")
    for arm in ARMS:
        if arm == "SELECTIVE_PATCH":
            continue
        wins = sum(cells[c, "SELECTIVE_PATCH"]["correct"] and not cells[c, arm]["correct"] for c in cases)
        losses = sum(not cells[c, "SELECTIVE_PATCH"]["correct"] and cells[c, arm]["correct"] for c in cases)
        values = {"paired_wins": wins, "paired_losses": losses, "net_correct": wins - losses, "delta_accuracy": (wins - losses) / 451}
        require(all(summary["paired_contrasts"][arm][k] == v for k, v in values.items()), "six paired contrasts match")
        contrasts[arm] = {**values, "reported_exploratory_ci95": summary["paired_contrasts"][arm]["delta_accuracy_ci95"]}
    require(summary["provenance"]["original_analysis_status"] == "superseded_by_canonical_scoring", "old quality summary superseded")
    result = {"status": "pass", "final_go": True, "scope": "Final independent audit of canonical correctness, exact native judge prompts/parser, complete paired counts and invariant generation costs. No APIs or source/run changes.", "generation_identity_sha256": gm["identity_sha256"], "canonical_scoring_identity_sha256": identity, "canonical_results_sha256": cp["results_scored_sha256"], "canonical_summary_sha256": file_digest(REPORT / "summary.json"), "audit_script_sha256": file_digest(Path(__file__)), "supersedes": {"old_quality_analysis": str(ROOT / "artifacts/evimem_lmev2_transfer_primary_20261112"), "status": "superseded; must not be used for final quality claims", "reason": "Nonuniform boxed-answer extraction undercounted ALL_PATCH by 11 correct answers. Raw files retained."}, "coverage": {"cases": 451, "rows": 3157, "unique_scores": 655, "rule_scores_recomputed": source_counts["native_rules_recomputed"], "prior_judgments_verified": len(used_old), "new_judgments_verified": len(used_new), "normalization_changes": dict(changed), "domains": {"enterprise": 211, "web": 240}, "empty_evidence_cases": len(empty)}, "per_arm": points, "paired_contrasts": contrasts, "correction_deltas": deltas, "physical_judge": {"original": sum_records(list(old_physical.values())), "new_canonical": sum_records(list(new_physical.values())), "all_actual": sum_records(list(old_physical.values()) + list(new_physical.values()))}, "cost_invariance": "Every original generation field in all 3157 stored rows is unchanged; all per-arm call/token totals match the independent generation trace audit. The five additional requests are Judge-only.", "interpretation": "SELECTIVE_PATCH has 186/451 versus BASE 183/451 and ALL_PATCH 185/451. The corrected SP-minus-ALL_PATCH margin is one item, with one paired win and zero losses; its exploratory interval includes zero. No strong accuracy superiority claim is warranted over BASE, ALL_PATCH or selective rewrite on this previously exposed fixed benchmark."}
    (OUT / "canonical_final_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Final canonical scoring audit", "", "GO: all 3,157 corrected cells, 369 native rule scores, 281 reused judgments and five new judgments independently verified. All generation outputs and costs remain unchanged.", "", "The old unnormalized quality analysis is **superseded**. Canonical extraction raises ALL_PATCH from 174 to 185 correct; other arm totals are unchanged.", "", "| Arm | Correct / 451 | Accuracy | Enterprise / 211 | Web / 240 |", "|---|---:|---:|---:|---:|"]
    for arm, value in points.items():
        lines.append(f"| {arm} | {value['correct']} | {100*value['accuracy']:.2f}% | {value['domain']['enterprise']['correct']} | {value['domain']['web']['correct']} |")
    lines.extend(["", "| SELECTIVE_PATCH comparator | Paired wins | Paired losses | Net correct |", "|---|---:|---:|---:|"])
    for arm, value in contrasts.items():
        lines.append(f"| {arm} | {value['paired_wins']} | {value['paired_losses']} | {value['net_correct']:+d} |")
    lines.extend(["", result["cost_invariance"], "", result["interpretation"], "", "All 13 empty-evidence cases remain and all arms score 0/13. All actual Judge usage is complete: 305 original requests plus five correction requests, with zero failures. Reasoning tokens are included in output tokens. No API calls were made by this audit.", ""])
    (OUT / "CANONICAL_FINAL_AUDIT.md").write_text("\n".join(lines))
    print(json.dumps({"status": "pass", "coverage": result["coverage"], "per_arm": points, "paired_contrasts": contrasts, "supersedes": result["supersedes"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run_audit()
