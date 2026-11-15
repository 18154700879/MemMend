#!/usr/bin/env python3
"""Independent read-only generation reconciliation; no study/runtime imports or APIs."""
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/evimem_lmev2_transfer_runs/sol_small451_20261112"
OUT = Path(__file__).resolve().parent
ARMS = ("BASE", "SELECTIVE_PATCH", "ALL_PATCH", "SELECTIVE_REWRITE", "GENERIC_1", "GENERIC_2", "CRITIQUE_REWRITE")
TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens")
PREFIX = "TRAJECTORY_TRANSFER/"


def require(value, label):
    if not value:
        raise AssertionError(label)


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sum_records(records):
    complete = all(r["usage"]["usage_complete"] for r in records)
    partial = {k: sum(r["usage"][k] for r in records) for k in TOKENS}
    return {
        "calls": len(records),
        **{k: v if complete else None for k, v in partial.items()},
        "input_plus_output_tokens": partial["input_tokens"] + partial["output_tokens"] if complete else None,
        "usage_complete": complete,
        "observed_partial_token_sums": partial,
        "summed_request_seconds": math.fsum(r["elapsed_seconds"] for r in records),
    }


def compare_usage(exported, records, label):
    expected = sum_records(records)
    for key in ("calls", *TOKENS, "usage_complete"):
        require(exported[key] == expected[key], f"{label}: {key}")
    require(math.isclose(exported["elapsed_seconds"], expected["summed_request_seconds"], rel_tol=1e-12, abs_tol=1e-8), f"{label}: elapsed")
    if not expected["usage_complete"]:
        require(exported["observed_partial_token_sums"] == expected["observed_partial_token_sums"], f"{label}: partial tokens")


def run_audit():
    manifest, progress = read(RUN / "manifest.json"), read(RUN / "progress.json")
    identity, frozen = manifest["identity_sha256"], manifest["identity"]
    require(identity == digest(frozen), "generation identity")
    require(progress["status"] == "complete" and progress["identity_sha256"] == identity, "complete generation")
    require(progress["missing_case_ids"] == [], "no missing cases")
    require(progress["results_sha256"] == file_digest(RUN / "results.jsonl"), "results digest")
    require(frozen["limit"] is None and frozen["preflight_case_ids"] is None, "full run")
    require(tuple(frozen["protocol"]["arms"]) == ARMS, "registered arms")
    cases = frozen["case_ids"]
    require(len(cases) == len(set(cases)) == 451, "451 unique frozen cases")
    data = Path(manifest["data"])
    require(file_digest(data / "manifest.json") == frozen["data_manifest_sha256"], "data manifest digest")
    require(file_digest(data / "inputs.jsonl") == frozen["inputs_sha256"], "inputs digest")
    inputs = {}
    with (data / "inputs.jsonl").open() as stream:
        for line in stream:
            packet = json.loads(line)
            cid = packet["case_id"]
            require(cid not in inputs, "unique inference case")
            require(digest(packet) == frozen["packet_sha256"][cid], "packet identity")
            inputs[cid] = {"domain": packet["domain"], "empty": not packet["source_catalog"]}
    require(set(inputs) == set(cases), "all inference cases retained")
    domain_counts = Counter(v["domain"] for v in inputs.values())
    require(domain_counts == {"enterprise": 211, "web": 240}, "domain denominator")
    rows = read_rows(RUN / "results.jsonl")
    cells = {(r["case_id"], r["arm"]): r for r in rows}
    require(len(rows) == len(cells) == 451 * 7, "3157 unique cells")
    require(set(cells) == {(c, a) for c in cases for a in ARMS}, "exact registered coverage")
    for (cid, _), row in cells.items():
        require(row["status"] == "complete" and row["identity_sha256"] == identity, "complete frozen cell")
        require(row["domain"] == inputs[cid]["domain"], "cell domain")
        require(row["packet_sha256"] == frozen["packet_sha256"][cid], "cell packet identity")
        require(row["answer_sha256"] == digest(row["answer"]), "answer identity")

    traces = {}
    for kind, idfield in (("physical_traces", "attempt_id"), ("logical_traces", "cache_key_sha256")):
        values = {}
        for path in sorted((RUN / kind).rglob("*.json")):
            value = read(path)
            require(value["record_sha256"] == digest({k: v for k, v in value.items() if k != "record_sha256"}), "trace record digest")
            require(value["identity_sha256"] == identity, "trace identity")
            require(value[idfield] not in values, "unique trace key")
            meta = value["metadata"]
            require(meta["case_id"] in inputs and meta["question_id"] == meta["case_id"], "trace case")
            require(meta["stage"].startswith(PREFIX), "generation stage namespace")
            require(meta["expected_response_model"] == "gpt-5.6-sol-2026-07-09", "trace snapshot")
            require(value["model"] == "gpt-5.6-sol", "trace model")
            require(path.relative_to(RUN / kind).parts == (digest(meta["case_id"]), digest(meta["stage"]), value[idfield] + ".json"), "trace path binding")
            for key in TOKENS:
                require(type(value["usage"][key]) is int and value["usage"][key] >= 0, "trace usage type")
            values[value[idfield]] = value
        traces[kind] = values
    physical, logical = traces["physical_traces"], traces["logical_traces"]
    for value in physical.values():
        require(value["status"] == "complete", "no physical generation failure")
        require(value["response_model"] == "gpt-5.6-sol-2026-07-09", "physical response snapshot")
        require(value["reasoning_effort"] == "low" and value["max_output_tokens"] == 2400, "physical settings")
    for key, value in logical.items():
        require(value["status"] == "complete", "complete logical request")
        origin = physical[value["source_physical_attempt_id"]]
        for field in ("identity_sha256", "cache_key_sha256", "request_sha256", "response_sha256", "metadata", "usage", "elapsed_seconds"):
            require(value[field] == origin[field], f"logical/physical binding: {field}")
        require(value["physical_latency_available"] is True, "known physical origin")
    require(len(physical) == len(logical), "one physical attempt per logical request")
    require({v["source_physical_attempt_id"] for v in logical.values()} == set(physical), "all physical attempts accounted")

    def check_cache(item):
        key, logical_row = item
        path = RUN / "request_traces" / (key + ".json.gz")
        with gzip.open(path, "rt") as stream:
            cache = json.load(stream)
        require(cache["status"] == "complete" and cache["identity_sha256"] == identity, "complete cache identity")
        request, response = cache["request"], cache["response"]
        request_sha = digest([identity, request])
        require(cache["request_sha256"] == request_sha, "cache request digest")
        require(cache["cache_key_sha256"] == key == digest([request_sha, cache["metadata"]]), "cache key digest")
        require(cache["response_sha256"] == digest(response), "cache response digest")
        for field in ("metadata", "request_sha256", "response_sha256"):
            require(cache[field] == logical_row[field], f"cache/logical binding: {field}")
        require(request["model"] == "gpt-5.6-sol" and request["reasoning_effort"] == "low" and request["max_completion_tokens"] == 2400, "exact cached settings")
        require(response["model"] == "gpt-5.6-sol-2026-07-09", "cached response snapshot")
        require(len(response["choices"]) == 1 and response["choices"][0]["finish_reason"] == "stop", "complete cached choice")
        usage = response.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        observed = {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"), "reasoning_tokens": details.get("reasoning_tokens")}
        valid = {k: type(v) is int and v >= 0 for k, v in observed.items()}
        expected = {k: observed[k] if valid[k] else 0 for k in TOKENS}
        expected["usage_complete"] = all(valid.values())
        require(logical_row["usage"] == expected, "raw response / trace token accounting")
        return key

    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = set(pool.map(check_cache, logical.items()))
    require(checked == set(logical), "all caches checked")
    require({p.name[:-8] for p in (RUN / "request_traces").glob("*.json.gz")} == checked, "no orphan response caches")
    print(json.dumps({"phase": "all_raw_caches_and_trace_bindings_verified", "requests": len(checked)}), flush=True)

    by_stage = defaultdict(list)
    for value in logical.values():
        by_stage[value["metadata"]["case_id"], value["metadata"]["stage"]].append(value)
    require(all(len(v) == 1 for v in by_stage.values()), "one exact request per stage")
    baseline_records, arm_revision, arm_total = [], defaultdict(list), defaultdict(list)
    observed_multiplicity, expected_multiplicity = Counter(), Counter()
    for cid in cases:
        group = {a: cells[cid, a] for a in ARMS}
        base = group["BASE"]
        basestages = base["baseline_stages"]
        require(basestages in ([PREFIX + "BASE/attempt_1"], [PREFIX + "BASE/attempt_1", PREFIX + "BASE/attempt_2"]), "declared baseline attempts")
        brecords = [by_stage[cid, stage][0] for stage in basestages]
        baseline_records.extend(brecords)
        require({stage for c, stage in by_stage if c == cid and stage.startswith(PREFIX + "BASE/")} == set(basestages), "all baseline work charged")
        for record in brecords:
            expected_multiplicity[record["cache_key_sha256"]] = 7
        for arm, row in group.items():
            stages = row["stages"]
            require(len(stages) == len(set(stages)) == row["additional_logical_calls"] <= 2, "unique bounded revision stages")
            require(row["baseline_stages"] == basestages and row["baseline_answer_sha256"] == base["answer_sha256"], "shared baseline")
            require(row["routed"] == base["routed"], "shared route")
            records = [by_stage[cid, stage][0] for stage in stages]
            compare_usage(row["usage"], records, f"{cid}/{arm}/revision")
            compare_usage(row["baseline_usage"], brecords, f"{cid}/{arm}/baseline")
            for export_key, selected in (("usage", records), ("baseline_usage", brecords)):
                exported = row[export_key]
                require(exported["successful_request_keys"] == sorted(v["cache_key_sha256"] for v in selected), "exact successful keys")
                require(exported["failed_attempts"] == 0, "no per-arm failure")
                compare_usage(exported["failed_attempt_usage"], [], "no failed usage")
                compare_usage(exported["observed_physical_usage"], selected, "physical per-arm usage")
            arm_revision[arm].extend(records)
            arm_total[arm].extend(brecords + records)
            observed_multiplicity.update(v["cache_key_sha256"] for v in brecords + records)
        require(group["BASE"]["stages"] == [], "BASE has no revision")
        if base["routed"]:
            require(group["SELECTIVE_PATCH"]["stages"] == group["ALL_PATCH"]["stages"] and group["SELECTIVE_PATCH"]["answer_sha256"] == group["ALL_PATCH"]["answer_sha256"], "shared routed patch")
        else:
            for arm in ("SELECTIVE_PATCH", "SELECTIVE_REWRITE"):
                require(group[arm]["stages"] == [] and group[arm]["answer_sha256"] == base["answer_sha256"], "unrouted retains BASE at zero revision cost")
        require(len(group["GENERIC_1"]["stages"]) == 1 and len(group["GENERIC_2"]["stages"]) == 2, "generic call counts")
        require(group["GENERIC_2"]["stages"][:1] == group["GENERIC_1"]["stages"], "GENERIC_1 exactly first GENERIC_2 stage")
        require(len(group["CRITIQUE_REWRITE"]["stages"]) == 2, "critique/rewrite call count")
        for (case, stage), records in by_stage.items():
            if case != cid or stage in basestages:
                continue
            count = 2 if stage in group["GENERIC_1"]["stages"] or (base["routed"] and stage in group["ALL_PATCH"]["stages"]) else 1
            expected_multiplicity[records[0]["cache_key_sha256"]] = count
    require(observed_multiplicity == expected_multiplicity, "standalone costs charge each shared request exactly once per applicable arm")
    require(set(observed_multiplicity) == set(logical), "no unused or uncharged generation requests")
    compare_usage(progress["physical_usage"], list(physical.values()), "physical progress totals")
    physical_totals = sum_records(list(physical.values()))
    require(progress["physical_usage"]["successful_calls"] == len(physical) and progress["physical_usage"]["failed_calls"] == 0, "physical success/failure counts")

    result = {
        "status": "pass",
        "scope": "Independent generation coverage, raw-response usage and standalone-arm cost reconciliation; no answer quality assessed.",
        "run": str(RUN),
        "generation_identity_sha256": identity,
        "results_sha256": progress["results_sha256"],
        "audit_script_sha256": file_digest(Path(__file__)),
        "coverage": {"cases": len(cases), "rows": len(rows), "arms": list(ARMS), "domains": dict(domain_counts), "empty_evidence_cases": sum(v["empty"] for v in inputs.values()), "routed_cases": sum(cells[c, "BASE"]["routed"] for c in cases)},
        "reconciliation": {"raw_caches_verified": len(checked), "logical_requests": len(logical), "physical_attempts": len(physical), "physical_failures": 0, "unused_physical_requests": 0, "mismatched_cells": 0, "standalone_request_charge_multiplicity": dict(sorted(Counter(observed_multiplicity.values()).items()))},
        "fresh_baseline_once": sum_records(baseline_records),
        "physical_reader": physical_totals,
        "per_arm": {arm: {"revision_only": sum_records(arm_revision[arm]), "fresh_reader_plus_revision": sum_records(arm_total[arm]), "revision_calls_histogram": dict(sorted(Counter(cells[c, arm]["additional_logical_calls"] for c in cases).items()))} for arm in ARMS},
        "interpretation": "Each standalone arm is charged its shared fresh BASE once. SELECTIVE_PATCH and ALL_PATCH share the same physical patch requests on routed cases, but each standalone arm pays those requests once. GENERIC_1 is the first actual GENERIC_2 request; GENERIC_2 pays that request once plus its second. Physical totals count every actual request once across all arms. Unknown token totals remain null with observed partial sums retained. Output tokens include reasoning tokens; reasoning is not added again. Historical retrieval cost is unavailable and excluded; request-time sums are not wall-clock latency.",
    }
    (OUT / "generation_trace_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Independent generation trace audit", "", "PASS: all 451 cases and 3,157 registered cells reconcile with all raw response caches, logical records, and physical origins.", "", f"Physical Reader calls: {len(physical):,}; failures: 0. Input tokens: {physical_totals['input_tokens']:,}; output tokens: {physical_totals['output_tokens']:,}; reasoning tokens (included in output): {physical_totals['reasoning_tokens']:,}.", "", "| Arm | Revision calls | Revision input | Revision output | Reader + revision calls | Reader + revision input | Reader + revision output |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, costs in result["per_arm"].items():
        rev, total = costs["revision_only"], costs["fresh_reader_plus_revision"]
        lines.append(f"| {arm} | {rev['calls']} | {rev['input_tokens']} | {rev['output_tokens']} | {total['calls']} | {total['input_tokens']} | {total['output_tokens']} |")
    lines.extend(["", result["interpretation"], "", "No inference/scoring implementation or run artifact was modified. No API calls were made. No correctness or quality conclusions are included.", ""])
    (OUT / "GENERATION_TRACE_AUDIT.md").write_text("\n".join(lines))
    print(json.dumps({"status": "pass", "coverage": result["coverage"], "physical_reader": physical_totals, "per_arm": result["per_arm"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run_audit()
