#!/usr/bin/env python3
"""Independently audit a frozen EviMem ablation campaign; never modify its artifacts.

No experiment analyzer, scorer, transport or method module is imported. Statistics
are recomputed from predictions/scores using a group-frequency implementation of
the registered paired bootstrap. Only the requested audit output is written.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

ARMS = (
    "SC",
    "PG",
    "COVERAGE",
    "COVERAGE_NO_PLAN",
    "COVERAGE_NO_SOURCE_TEXT",
    "COVERAGE_NO_AR",
    "NO_VAR_DIRECT",
    "GENERIC_REVISION",
)
DIRECT_ARMS = (
    "SC",
    "PG",
    "NO_VAR_DIRECT",
    "DIRECT_NO_AR",
    "DIRECT_NO_ROUTE",
    "DIRECT_NO_BOUNDS",
    "VAR_AR_VCR",
    "GENERIC_REVISION",
    "CRITIQUE_REWRITE",
)
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "judge_mean")
COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")
SUCCESS = {"ok", "complete", "budget_exhausted"}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cached_prompt(trace_summary):
    with gzip.open(trace_summary["path"], "rt") as stream:
        return json.load(stream)["request"]["messages"][0]["content"]


class Audit:
    def __init__(self):
        self.counts = Counter()
        self.failures = []
        self.pending = []

    def check(self, condition, label, detail=None):
        self.counts[label] += 1
        if not condition:
            self.failures.append({"check": label, "detail": detail})
        return bool(condition)

    def equal_number(self, actual, expected, label, detail=None):
        okay = (actual is None and expected is None) or (
            isinstance(actual, (int, float))
            and isinstance(expected, (int, float))
            and math.isfinite(actual)
            and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8)
        )
        return self.check(okay, label, detail)

    def finish(self, info):
        return {
            "schema_version": 1,
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed" if self.failures else "pending" if self.pending else "complete",
            "checks": dict(sorted(self.counts.items())),
            "checks_performed": sum(self.counts.values()),
            "failures": self.failures,
            "pending": self.pending,
            **info,
        }


@lru_cache(maxsize=16)
def load_literal(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Required frozen literal was not found")


def raw_context(row, session_ids):
    conversation = row["conversation"]
    keys = sorted(
        (key for key in conversation if re.fullmatch(r"session_\d+", key)),
        key=lambda key: int(key.split("_")[1]),
    )
    pieces, catalog = [], {}
    for ordinal, key in enumerate(keys):
        if key not in session_ids:
            continue
        timestamp = conversation.get(key + "_date_time", "")
        turns = []
        for index, turn in enumerate(conversation[key]):
            speaker = turn.get("speaker", turn.get("role", ""))
            text = turn.get("text", turn.get("content"))
            alias = turn.get("dia_id", f"D{ordinal + 1}:{index + 1}")
            turns.append(f"[turn={index} dia_id={alias}] {speaker}:\n{text}")
            source_id = f"{key}:turn={index}"
            record = {
                "source_id": source_id,
                "session_id": key,
                "speaker": speaker,
                "text": text,
                "timestamp": timestamp,
            }
            catalog[source_id] = catalog[alias] = record
        pieces.append(
            f"[Source session={key} session_index={ordinal} timestamp={timestamp}]\n"
            + "\n".join(turns)
            + f"\n[End source session={key}]"
        )
    return "\n\n".join(pieces), catalog


def weighted_bootstrap(groups, values, metric, draws, seed):
    """Independent frequency-weight form, instead of indexing group statistics."""
    names = sorted(set(groups))
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    sums = np.zeros(n)
    sizes = np.zeros(n)
    for group, value in zip(groups, values, strict=True):
        sums[index[group]] += value
        sizes[index[group]] += 1
    if n < 2:
        return None
    sampled = np.random.default_rng(seed).integers(0, n, size=(draws, n), dtype=np.int32)
    weights = np.zeros((draws, n), dtype=np.int32)
    for column in range(n):
        np.add.at(weights, (np.arange(draws), sampled[:, column]), 1)
    if metric == "f1":
        estimates = np.sum(weights * (sums / sizes), axis=1) / n
    else:
        estimates = np.sum(weights * sums, axis=1) / np.sum(weights * sizes, axis=1)
    return (np.percentile(estimates, [2.5, 97.5]) * 100).tolist()


def estimate(groups, values, metric):
    if metric != "f1":
        return math.fsum(values) / len(values) * 100
    by_group = defaultdict(list)
    for group, value in zip(groups, values, strict=True):
        by_group[group].append(value)
    return math.fsum(math.fsum(v) / len(v) for v in by_group.values()) / len(by_group) * 100


def score_value(score, metric):
    if metric == "judge_mean":
        return math.fsum(score["metrics"][key] for key in METRICS[1:4]) / 3
    return score["metrics"][metric]


def summarize_usage(records):
    return {
        "calls": len(records),
        **{key: sum(record["usage"][key] for record in records) for key in COUNTS},
        "elapsed_seconds": sum(record["elapsed_seconds"] for record in records),
        "usage_complete": all(record["usage"]["usage_complete"] for record in records),
    }


def audit_failure_recovery(audit, physical, logical):
    """Bind every failed physical attempt to a later identical successful request."""
    successful = defaultdict(list)
    failed = []
    for row in physical:
        if row["status"] == "complete":
            successful[row["cache_key_sha256"]].append(row)
        else:
            failed.append(row)
    recovered = 0
    bound = 0
    for row in failed:
        matches = [
            later
            for later in successful[row["cache_key_sha256"]]
            if datetime.fromisoformat(later["recorded_at"])
            > datetime.fromisoformat(row["recorded_at"])
            and all(
                later[key] == row[key]
                for key in ("identity_sha256", "request_sha256", "metadata")
            )
        ]
        recovered += audit.check(
            bool(matches), "failed_attempt_recovered_exact_request", row["attempt_id"]
        )
        final = logical.get((row["metadata"]["case_id"], row["metadata"]["stage"]))
        bound += audit.check(
            final is not None
            and final["cache_key_sha256"] == row["cache_key_sha256"]
            and final["request_sha256"] == row["request_sha256"],
            "failed_attempt_final_logical_binding",
            row["attempt_id"],
        )
    return {
        "failed_attempts": len(failed),
        "failed_unique_requests": len({row["cache_key_sha256"] for row in failed}),
        "attempts_with_later_identical_success": recovered,
        "attempts_with_final_logical_binding": bound,
        "errors_by_type_and_status": dict(
            sorted(
                Counter(
                    str(row.get("error", {}).get("type"))
                    + "/"
                    + str(row.get("error", {}).get("status_code"))
                    for row in failed
                ).items()
            )
        ),
    }


def legacy_review_route(question, candidate):
    if re.fullmatch(
        r"(?:none|unknown|not (?:stated|mentioned|specified|available)|"
        r"insufficient (?:information|evidence)|no (?:evidence|information))[.!\s]*",
        candidate.strip(),
        re.I,
    ):
        return "existing_abstention"
    if re.fullmatch(r"no[.!\s]*", candidate.strip(), re.I):
        return "explicit_negative_answer"
    if re.search(r"\b(?:would|could|should|might|hypothetical|prefer)\b", question, re.I):
        return "hypothetical"
    return "review"


def legacy_list_route(question):
    q = question.lower().strip().replace("’", "'")
    if re.match(r"^(when\b|how long\b|(?:on |in )?what (?:date|time|year|month|day)\b)", q):
        return False
    if re.search(r"\b(?:(would|could|should)(?:n't)?|might|prefer)\b", q) or " or " in q:
        return False
    if re.match(r"^how many\b", q):
        return True
    if re.match(r"^(what|which)\b", q):
        if re.search(r"\b(both|shared|in common)\b", q) or re.match(r"^what are\b", q):
            return True
        if re.match(
            r"^(what|which)\s+(?:[\w'-]+\s+){0,3}[a-z]+s\s+"
            r"(do|does|did|has|have|had|are|were|is|have)\b",
            q,
        ):
            return True
        if re.match(
            r"^which\s+(?:of\s+)?[\w'`-]+(?:\s+[\w'`-]+){0,2}\s+"
            r"(have|has|are|were)\b",
            q,
        ):
            return True
    return False


def legacy_edit_route(question, candidate):
    route = legacy_review_route(question, candidate)
    return route != "explicit_negative_answer" and (
        route == "existing_abstention" or legacy_list_route(question) or len(candidate.split()) > 20
    )


def audit_accepted_edit(audit, stage, candidate, catalog, bounds, issue_limits, issues, label):
    if stage.get("status") != "accepted_direct":
        return
    proposal = stage["proposal"]
    audit.check(proposal["decision"] == "EDIT", "direct_accepts_edit_only", label)
    audit.check(proposal.get("issue") in issues, "direct_recognized_issue_guard", label)
    ids = proposal["evidence_ids"]
    audit.check(
        isinstance(ids, list)
        and 1 <= len(ids) <= 12
        and all(isinstance(sid, str) and sid in catalog for sid in ids),
        "direct_real_citations",
        label,
    )
    spans = []
    edits = proposal["edits"]
    valid = isinstance(edits, list) and 1 <= len(edits) <= 3
    if valid:
        for edit in edits:
            old, new = edit.get("old"), edit.get("new")
            if (
                not isinstance(old, str)
                or not old
                or not isinstance(new, str)
                or candidate.count(old) != 1
                or old == new
            ):
                valid = False
                break
            position = candidate.index(old)
            spans.append((position, position + len(old), new))
    spans.sort()
    valid &= all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
    audit.check(valid, "direct_exact_nonoverlapping_anchors", label)
    if not valid:
        return
    answer = candidate
    for start, end, replacement in reversed(spans):
        answer = answer[:start] + replacement + answer[end:]
    audit.check(
        bool(answer.strip())
        and len(answer) <= 8000
        and legacy_review_route("", answer) != "existing_abstention",
        "direct_global_answer_guards",
        label,
    )
    audit.check(answer == stage["proposal_validation"]["answer"], "direct_edit_application", label)
    for record in stage["proposal_validation"]["evidence"]:
        audit.check(record == catalog.get(record["source_id"]), "direct_resolved_citation", label)
    if legacy_review_route("", candidate) == "existing_abstention":
        audit.check(
            proposal["issue"] == "unsupported_abstention", "direct_refusal_issue_guard", label
        )
    if proposal.get("issue") == "time_precision":
        parsed_date = False
        date_text = re.sub(r"[,\s]+", " ", candidate.strip())
        for date_format in ("%d %B %Y", "%B %d %Y", "%d %b %Y", "%b %d %Y", "%Y-%m-%d"):
            try:
                datetime.strptime(date_text, date_format)
                parsed_date = True
                break
            except ValueError:
                continue
        audit.check(not parsed_date, "direct_existing_exact_date_guard", label)
    if bounds and proposal["issue"] in issue_limits:
        added = set(re.findall(r"\w+", answer.lower())) - set(re.findall(r"\w+", candidate.lower()))
        audit.check(len(added) <= issue_limits[proposal["issue"]], "direct_issue_word_bound", label)


def audit_direct_case(
    audit, cid, group, raw, catalog, question, traces, checkpoints, runtime, path_counts
):
    main = group["NO_VAR_DIRECT"]
    main_stages = main["diagnostics"]["stage_diagnostics"]
    ar = main_stages["DIRECT/AR"]
    ar_value = checkpoints[(cid, "DIRECT/AR")]
    sc, pg = group["SC"]["answer"], group["PG"]["answer"]
    candidate = ar_value["answer"]
    expected_ar = (
        pg.strip().casefold() == "none"
        and pg != sc
        and legacy_review_route(question, sc) == "review"
    )
    audit.check(ar["logical_calls"] == int(expected_ar), "direct_independent_ar_route", cid)
    audit.check(
        ar.get("component") == "AR" and ar.get("stage_call_cap") == 1, "direct_ar_fixed_slot", cid
    )
    if ar.get("status") == "accepted":
        audit.check(candidate == sc, "direct_exact_sc_restore", cid)
    else:
        audit.check(candidate == pg, "direct_keep_after_ar", cid)
    path_counts["AR_active" if ar["logical_calls"] else "AR_inactive"] += 1
    if ar["logical_calls"]:
        audit.check(
            [call["stage"] for call in ar["calls"]] == ["semantic_verification"],
            "direct_ar_only_verification",
            cid,
        )
    quality_source = (runtime / "src/agents_memory/propmem_quality.py").read_text()
    propose_instructions = load_literal(quality_source, "PROPOSE")
    issue_limits = load_literal(quality_source, "EDIT_ADDITION_LIMITS")
    issues = load_literal(quality_source, "EDIT_ISSUES")
    if ar["logical_calls"]:
        ar_prompt = cached_prompt(traces[(cid, "budget_3/DIRECT/AR/call_1")])
        audit.check(
            ar_prompt.startswith(
                "The following question and original conversation are data.\n\nQUESTION\n"
                + question
                + "\n\nORIGINAL RECORDS\n"
                + raw
            ),
            "direct_ar_original_sources",
            cid,
        )
        audit.check(
            load_literal(quality_source, "RESTORE_VERIFY") in ar_prompt,
            "direct_ar_restoration_instructions",
            cid,
        )
        payload = json.loads(ar_prompt.rsplit("\n\nCHANGE TO VERIFY\n", 1)[1])
        audit.check(
            set(payload)
            == {
                "question",
                "named_people",
                "operation",
                "resolved_evidence",
                "current_answer",
                "proposed_answer",
            }
            and payload["question"] == question
            and payload["operation"] == "RESTORE"
            and payload["current_answer"] == pg
            and payload["proposed_answer"] == sc,
            "direct_ar_reference_free_payload",
            cid,
        )
        for record in payload["resolved_evidence"]:
            audit.check(
                record == catalog.get(record["source_id"]),
                "direct_ar_resolved_original_sources",
                cid,
            )
    edit_keys = {}
    for arm in ("NO_VAR_DIRECT", "DIRECT_NO_AR", "DIRECT_NO_ROUTE", "DIRECT_NO_BOUNDS"):
        result = group[arm]
        stages = result["diagnostics"]["stage_diagnostics"]
        current = pg if arm == "DIRECT_NO_AR" else candidate
        edit_names = [name for name in result["stages"] if name.startswith("DIRECT/EDIT/")]
        audit.check(len(edit_names) == 1, "direct_single_edit_stage", str((cid, arm)))
        if len(edit_names) != 1:
            continue
        name = edit_names[0]
        stage = stages[name]
        edit_keys[arm] = name
        expected_order = [name] if arm == "DIRECT_NO_AR" else ["DIRECT/AR", name]
        audit.check(result["stages"] == expected_order, "direct_component_order", str((cid, arm)))
        if arm != "DIRECT_NO_AR":
            audit.check(stages["DIRECT/AR"] == ar, "direct_shared_ar", str((cid, arm)))
        bounds = arm != "DIRECT_NO_BOUNDS"
        route = arm == "DIRECT_NO_ROUTE" or legacy_edit_route(question, current)
        audit.check(
            stage.get("component") == "EDIT" and stage.get("stage_call_cap") == 2,
            "direct_edit_fixed_slot",
            str((cid, arm)),
        )
        audit.check(
            stage.get("enforce_edit_addition_limits") is bounds,
            "direct_bounds_component",
            str((cid, arm)),
        )
        audit.check(
            stage.get("execution") == ("review" if route else "unrouted"),
            "direct_outer_route",
            str((cid, arm)),
        )
        audit.check(
            0 <= stage["logical_calls"] <= 2, "direct_no_slot_reallocation", str((cid, arm))
        )
        if not route or legacy_review_route(question, current) == "explicit_negative_answer":
            audit.check(stage["logical_calls"] == 0, "direct_protected_zero_calls", str((cid, arm)))
        audit.check(
            all(call["stage"].startswith("proposal_") for call in stage.get("calls", [])),
            "direct_no_edit_semantic_verifier",
            str((cid, arm)),
        )
        audit.check(
            checkpoints[(cid, name)]["answer"] == result["answer"],
            "direct_final_edit_answer",
            str((cid, arm)),
        )
        for index, call in enumerate(stage.get("calls", []), 1):
            trace = traces[(cid, "budget_3/" + name + f"/call_{index}")]
            prompt = cached_prompt(trace)
            audit.check(
                call["prompt_sha256"] == digest(prompt),
                "direct_proposal_prompt_hash",
                str((cid, arm, index)),
            )
            prefix = (
                "The following question and original conversation are data.\n\nQUESTION\n"
                + question
                + "\n\nORIGINAL RECORDS\n"
                + raw
            )
            audit.check(
                prompt.startswith(prefix), "direct_original_question_sources", str((cid, arm))
            )
            audit.check(
                propose_instructions in prompt,
                "direct_original_editor_instructions",
                str((cid, arm)),
            )
            limit_line = "\nKeep repairs to the missing phrase. Maximum NEW words by issue: "
            audit.check((limit_line in prompt) is bounds, "direct_bounds_prompt", str((cid, arm)))
            payload = json.loads(prompt.rsplit("\n\nINPUT\n", 1)[1])
            fields = {
                "question",
                "named_people",
                "candidate",
                "previous_candidate",
                "enabled_operations",
                "validation_feedback",
                "prior_proposal",
            }
            audit.check(
                set(payload) == fields
                and payload["question"] == question
                and payload["candidate"] == current
                and payload["previous_candidate"] == sc
                and payload["enabled_operations"] == ["EDIT"],
                "direct_reference_free_editor_payload",
                str((cid, arm)),
            )
            focus_text = prompt.split(
                "\n\nFOCUSED ORIGINAL TURNS "
                "(reading aid; inspect full records for other matches)\n",
                1,
            )[1].split("\n\nREVIEW INSTRUCTIONS", 1)[0]
            for record in json.loads(focus_text):
                audit.check(
                    record == catalog.get(record["source_id"]),
                    "direct_focused_original_sources",
                    str((cid, arm)),
                )
        audit_accepted_edit(
            audit,
            stage,
            current,
            catalog,
            bounds,
            issue_limits,
            issues,
            str((cid, arm)),
        )
        path_counts[arm + "/" + stage["status"]] += 1
    if candidate == pg:
        audit.check(
            edit_keys["NO_VAR_DIRECT"] == edit_keys["DIRECT_NO_AR"],
            "direct_identical_candidate_shared_edit",
            cid,
        )
        audit.check(
            main["answer"] == group["DIRECT_NO_AR"]["answer"],
            "direct_identical_candidate_identical_answer",
            cid,
        )
    if legacy_edit_route(question, candidate):
        audit.check(
            edit_keys["NO_VAR_DIRECT"] == edit_keys["DIRECT_NO_ROUTE"],
            "direct_identical_active_route_shared_edit",
            cid,
        )
        audit.check(
            main["answer"] == group["DIRECT_NO_ROUTE"]["answer"],
            "direct_identical_active_route_identical_answer",
            cid,
        )
    audit.check(
        edit_keys["NO_VAR_DIRECT"] != edit_keys["DIRECT_NO_BOUNDS"],
        "direct_changed_bounds_separate_stage",
        cid,
    )


def audit_generic_controls(audit, cid, group, raw, question, traces, runtime):
    source = (runtime / "src/agents_memory/evimem_validation_chain.py").read_text()
    for arm in ("GENERIC_REVISION", "CRITIQUE_REWRITE"):
        if arm not in group:
            continue
        row = group[arm]
        stages = row["diagnostics"]["stage_diagnostics"]
        audit.check(row["stages"] == [arm], "generic_single_registered_stage", str((cid, arm)))
        stage = stages[arm]
        audit.check(
            stage["logical_calls"] == 3 and len(stage["iterations"]) == 3,
            "generic_three_call_control",
            str((cid, arm)),
        )
        current, critique = group["PG"]["answer"], None
        for index in range(1, 4):
            trace = traces[(cid, "budget_3/" + arm + f"/call_{index}")]
            prompt = cached_prompt(trace)
            is_critique = arm == "CRITIQUE_REWRITE" and index == 1
            instruction = (
                "GENERIC_INSTRUCTIONS"
                if arm == "GENERIC_REVISION"
                else ("CRITIQUE_INSTRUCTIONS" if is_critique else "REWRITE_INSTRUCTIONS")
            )
            prefix = load_literal(source, instruction) + "\n\nINPUT\n"
            audit.check(
                prompt.startswith(prefix), "generic_frozen_instructions", str((cid, arm, index))
            )
            payload = json.loads(prompt[len(prefix) :])
            expected = {
                "question": question,
                "frozen_PG_answer": group["PG"]["answer"],
                "previous_SC_answer": group["SC"]["answer"],
                "current_answer": current,
                "named_people": row["diagnostics"]["input_identity"]["entity_names"],
                "original_records": raw,
                "critique": critique,
                "iteration": index,
                "maximum_iterations": 3,
            }
            audit.check(
                payload == expected, "generic_same_reference_free_inputs", str((cid, arm, index))
            )
            try:
                response = json.loads(trace["response_text"])
            except (ValueError, TypeError):
                response = None
            field = "critique" if is_critique else "answer"
            valid = (
                trace["finish_reason"] == "stop"
                and isinstance(response, dict)
                and isinstance(response.get(field), str)
                and bool(response[field].strip())
            )
            iteration = stage["iterations"][index - 1]
            audit.check(
                iteration["valid"] == valid and iteration["value"] == response,
                "generic_iteration_response_binding",
                str((cid, arm, index)),
            )
            if is_critique:
                critique = response["critique"] if valid else None
            elif valid:
                current, critique = response["answer"], None
        audit.check(current == row["answer"], "generic_final_answer", str((cid, arm)))


def audit_campaign(directory):
    audit = Audit()
    directory = Path(directory).resolve()
    info = {
        "campaign": str(directory),
        "independent_statistics": True,
        "auditor_sha256": file_digest(__file__),
    }
    config = read(directory / "campaign.json")
    runtime = Path(config["runtime"])
    protocol_path = runtime / "protocol.json"
    audit.check(file_digest(protocol_path) == config["protocol_sha256"], "protocol_hash")
    protocol = read(protocol_path)
    is_coverage = protocol["study"] == "coverage_revision_ablation_v1"
    audit.check(
        protocol["study"] in {"coverage_revision_ablation_v1", "direct_revision_ablation_v1"},
        "registered_study",
    )
    arms = ARMS if is_coverage else DIRECT_ARMS
    provenance_key = "coverage_revision" if is_coverage else "direct_ablation"
    module_name = "evimem_coverage_revision.py" if is_coverage else "evimem_direct_ablation.py"
    audit.check(
        protocol["arms"] == list(arms) and protocol["budgets"] == [3], "registered_arms_budget"
    )
    frozen_hashes = read(runtime / "source_hashes.json")
    for name, expected in frozen_hashes.items():
        audit.check(file_digest(runtime / name) == expected, "frozen_runtime_hash", name)
    for name, expected in config["source_hashes"].items():
        audit.check(file_digest(name) == expected, "data_bundle_hash", name)
    provenance = Path(config.get("provenance_path", directory / "study_provenance.json"))
    audit.check(provenance.exists(), "provenance_present")
    if provenance.exists():
        audit.check(
            file_digest(provenance)
            == config["selection_sha256"]
            == protocol[provenance_key]["design_record_sha256"],
            "provenance_hash",
        )
    info["study"] = protocol["study"]
    info["frozen_method_module_sha256"] = frozen_hashes.get("src/agents_memory/" + module_name)
    if audit.failures:
        return audit.finish(info)
    audit.check(len(config["jobs"]) == 1, "single_job")
    job = config["jobs"][0]
    output, data = Path(job["output"]), Path(job["data"])
    input_rows = lines(data / "inputs.jsonl")
    inputs = {row["case_id"]: row for row in input_rows}
    audit.check(len(inputs) == len(input_rows), "unique_input_rows")
    audit.check(
        len(input_rows) == read(data / "manifest.json")["input_count"], "dataset_input_count"
    )
    if not (output / "manifest.json").exists():
        audit.pending.append("Generation manifest is not available")
        return audit.finish(info)
    manifest = read(output / "manifest.json")
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    audit.check(digest(identity) == run_sha, "run_identity_hash")
    audit.check(identity["protocol"] == protocol, "run_protocol_identity")
    audit.check(
        identity["dataset_hash"] == digest(read(data / "manifest.json")), "run_dataset_hash"
    )
    for name, expected in identity["code_sha256"].items():
        audit.check(file_digest(runtime / name) == expected, "generation_code_hash", name)
    cases = identity["case_ids"]
    audit.check(len(cases) == len(set(cases)), "unique_cases")
    audit.check(all(cid in inputs for cid in cases), "cases_in_inference_bundle")
    audit.check(all(not inputs[cid].get("upstream") for cid in cases), "fresh_upstream_inputs")
    expected_order = sorted(inputs, key=lambda cid: digest(["evimem_validation_v1", cid]))
    if job.get("limit"):
        expected_order = expected_order[: job["limit"]]
    audit.check(cases == expected_order, "deterministic_case_selection")
    expected = {(cid, arm, 3) for cid in cases for arm in arms}
    info["questions"], info["expected_cells"] = len(cases), len(expected)
    info["source_groups"] = len({inputs[cid]["group_id"] for cid in cases})
    info["partial_case_selection"] = job.get("limit") is not None
    if not is_coverage and config["kind"] == "full":
        audit.check(
            job.get("limit") is None and len(cases) == 1986 and info["source_groups"] == 10,
            "full_registered_locomo_population",
        )
    required = ("results.jsonl", "scores.jsonl", "report.json", "physical_usage.json")
    absent = [name for name in required if not (output / name).exists()]
    if absent:
        audit.pending.append("Awaiting completed files: " + ", ".join(absent))
        info["completed_result_checkpoints"] = len(
            list((output / "result_checkpoints").glob("*.json"))
        )
        return audit.finish(info)
    # During readiness checks, target bytes are hashed above but reference
    # records and partial model results are never parsed.
    target_rows = lines(data / "targets.jsonl")
    targets = {row["case_id"]: row for row in target_rows}
    audit.check(len(targets) == len(target_rows), "unique_target_rows")
    audit.check(set(inputs) == set(targets), "matching_input_target_ids")
    physical, logical, request_traces = [], {}, {}
    physical_by_id = {}
    for kind in ("physical_traces", "logical_traces"):
        for path in sorted((output / kind).rglob("*.json")):
            row = read(path)
            checksum = row.pop("record_sha256", None)
            audit.check(checksum == digest(row), kind + "_hash", str(path.relative_to(output)))
            audit.check(row["identity_sha256"] == run_sha, kind + "_run_identity")
            md = row["metadata"]
            audit.check(md["case_id"] in cases, kind + "_case")
            if kind == "physical_traces":
                audit.check(row["attempt_id"] not in physical_by_id, "unique_physical_attempt")
                physical_by_id[row["attempt_id"]] = row
                physical.append(row)
                is_judge = md["stage"].startswith("JUDGE/")
                expected_model = protocol["locomo_judge_model" if is_judge else "reader_model"]
                expected_snapshot = protocol[
                    "judge_response_model" if is_judge else "reader_response_model"
                ]
                audit.check(row["model"] == expected_model, "requested_model")
                if row["status"] == "complete":
                    audit.check(row.get("response_model") == expected_snapshot, "response_snapshot")
                audit.check(
                    row["max_output_tokens"]
                    == protocol["judge_max_output_tokens" if is_judge else "max_output_tokens"],
                    "output_token_cap",
                )
                audit.check(
                    row["reasoning_effort"]
                    == protocol["judge_reasoning_effort" if is_judge else "reasoning_effort"],
                    "reasoning_setting",
                )
            else:
                key = (md["case_id"], md["stage"])
                audit.check(key not in logical, "unique_logical_stage", str(key))
                logical[key] = row
    for key, row in logical.items():
        original = physical_by_id.get(row["source_physical_attempt_id"])
        audit.check(
            original is not None and original["status"] == "complete",
            "logical_physical_origin",
            str(key),
        )
        if original:
            audit.check(
                all(
                    row[k] == original[k]
                    for k in (
                        "request_sha256",
                        "response_sha256",
                        "cache_key_sha256",
                        "usage",
                        "elapsed_seconds",
                    )
                ),
                "logical_physical_content",
                str(key),
            )
    for path in sorted((output / "request_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            trace = json.load(stream)
        md = trace["metadata"]
        key = (md["case_id"], md["stage"])
        audit.check(
            trace["request_sha256"] == digest([run_sha, trace["request"]]), "request_content_hash"
        )
        audit.check(
            trace["cache_key_sha256"] == digest([trace["request_sha256"], md]), "request_cache_hash"
        )
        audit.check(trace["response_sha256"] == digest(trace["response"]), "response_content_hash")
        if trace["request"].get("response_format", {}).get("type") == "json_object":
            audit.check(
                any(
                    "json" in message.get("content", "").lower()
                    for message in trace["request"]["messages"]
                ),
                "json_mode_explicit_instruction",
                str(key),
            )
        audit.check(key in logical, "request_logical_binding", str(key))
        if key in logical:
            audit.check(
                trace["cache_key_sha256"] == logical[key]["cache_key_sha256"],
                "request_logical_cache",
                str(key),
            )
        # Avoid retaining gigabytes of duplicate original-source prompt text.
        request_traces[key] = {
            "path": path,
            "prompt_sha256": hashlib.sha256(
                trace["request"]["messages"][0]["content"].encode()
            ).hexdigest(),
            "response_text": trace["response"]["choices"][0]["message"]["content"],
            "finish_reason": trace["response"]["choices"][0]["finish_reason"],
        }
    info["physical_requests"] = {
        **summarize_usage(physical),
        "successful_calls": sum(row["status"] == "complete" for row in physical),
        "failed_calls": sum(row["status"] != "complete" for row in physical),
        "failed_calls_without_usage": sum(
            row["status"] != "complete" and not row["usage"]["usage_complete"] for row in physical
        ),
        "observed_response_models": sorted(
            {row["response_model"] for row in physical if "response_model" in row}
        ),
    }
    info["failure_recovery"] = audit_failure_recovery(audit, physical, logical)
    info["successful_physical_usage"] = summarize_usage(
        [row for row in physical if row["status"] == "complete"]
    )
    info["operational_settings"] = {
        "workers": job["workers"],
        "requests_per_minute": job["rpm"],
    }
    physical_report = read(output / "physical_usage.json")
    for key in ("calls", *COUNTS, "elapsed_seconds", "successful_calls", "failed_calls"):
        audit.equal_number(
            info["physical_requests"][key], physical_report[key], "physical_summary", key
        )
    audit.check(
        info["physical_requests"]["usage_complete"] == physical_report["usage_complete"],
        "physical_summary_usage_known",
    )
    results, scores = {}, {}
    for name, index in (("results", results), ("scores", scores)):
        for row in lines(output / (name + ".jsonl")):
            key = (row["case_id"], row["arm"], row["budget_calls"])
            audit.check(
                key in expected and key not in index, name + "_unique_expected_cell", str(key)
            )
            index[key] = row
            audit.check(row["status"] in SUCCESS, name + "_completed_cell", str(key))
        if set(index) != expected:
            audit.pending.append(f"{name}: {len(expected - set(index))} missing cells")
    info["result_cells"], info["score_cells"] = len(results), len(scores)
    report = read(output / "report.json")
    for name in ("manifest.json", "physical_usage.json"):
        report_key = name.removesuffix(".json") + "_sha256"
        audit.check(
            file_digest(output / name) == report["source"][report_key], "report_source_hash", name
        )
    for name in ("results", "scores"):
        audit.check(
            file_digest(output / (name + ".jsonl")) == report["source"][name + "_sha256"],
            "report_source_hash",
            name,
        )
    if set(results) != expected or set(scores) != expected:
        return audit.finish(info)
    source_module = (runtime / "src/agents_memory" / module_name).read_text()
    planner_prompt = load_literal(source_module, "PLANNER_INSTRUCTIONS") if is_coverage else None
    proposer_prompt = load_literal(source_module, "PROPOSER_INSTRUCTIONS") if is_coverage else None
    evaluation_source = (runtime / "src/agents_memory/evaluation.py").read_text()
    refusal_markers = load_literal(evaluation_source, "REFUSAL_MARKERS")
    statistics, route_counts = {}, Counter()
    upstream_total = dict.fromkeys(("calls", *COUNTS, "elapsed_seconds"), 0)
    upstream_usage_complete = True
    upstream_traces = defaultdict(list)
    for (cid, stage), record in logical.items():
        if stage.startswith("UPSTREAM_"):
            upstream_traces[cid].append(record)
    stage_checkpoints = {}
    for path in (output / "stages_budget_3").glob("*.json"):
        saved = read(path)
        stage_identity = saved["identity"]
        stage_key = (stage_identity["case_id"], stage_identity["stage"])
        audit.check(
            saved["identity_sha256"] == digest(stage_identity),
            "stage_identity_hash",
            str(stage_key),
        )
        audit.check(
            saved["value_sha256"] == digest(saved["value"]), "stage_value_hash", str(stage_key)
        )
        audit.check(stage_identity["run_sha256"] == run_sha, "stage_run_identity", str(stage_key))
        audit.check(stage_key not in stage_checkpoints, "unique_stage_checkpoint", str(stage_key))
        if not is_coverage and stage_identity["stage"].startswith("DIRECT/"):
            frozen_input = stage_identity["input"]
            component = frozen_input["component"]
            audit.check(
                not (
                    set(frozen_input) & {"PG_sha256", "arm", "variant", "apply_route", "enable_ar"}
                ),
                "direct_stage_identity_path_independent",
                str(stage_key),
            )
            if component == "EDIT":
                without_name = {key: value for key, value in frozen_input.items() if key != "stage"}
                audit.check(
                    stage_identity["stage"] == "DIRECT/EDIT/" + digest(without_name),
                    "direct_stage_name_input_hash",
                    str(stage_key),
                )
                bounded = frozen_input["enforce_edit_addition_limits"]
                rule_key = "edit_rules" if bounded else "edit_rules_without_addition_limits"
                audit.check(
                    frozen_input["rules_sha256"] == digest(identity["method"][rule_key]),
                    "direct_stage_rule_hash",
                    str(stage_key),
                )
        stage_checkpoints[stage_key] = saved["value"]
    for cid in cases:
        group = {arm: results[(cid, arm, 3)] for arm in arms}
        upstream = read(output / "upstream" / (cid + ".json"))
        audit.check(
            upstream["identity_sha256"] == digest([run_sha, inputs[cid]]),
            "upstream_input_hash",
            cid,
        )
        audit.check(
            upstream["value_sha256"] == digest(upstream["value"]), "upstream_value_hash", cid
        )
        audit.check(
            group["SC"]["answer"] == upstream["value"]["SC"]
            and group["PG"]["answer"] == upstream["value"]["PG"],
            "common_upstream_answers",
            cid,
        )
        raw, catalog = raw_context(inputs[cid], upstream["value"]["review_session_ids"])
        question = inputs[cid]["question"]
        if inputs[cid].get("question_date"):
            question += "\nQuestion date: " + inputs[cid]["question_date"]
        common = {
            "question_sha256": digest(question),
            "SC_sha256": digest(group["SC"]["answer"]),
            "PG_sha256": digest(group["PG"]["answer"]),
            "evidence_sha256": digest(raw),
        }
        upstream_usage = summarize_usage(upstream_traces[cid])
        for count in upstream_total:
            upstream_total[count] += upstream_usage[count]
        upstream_usage_complete &= upstream_usage["usage_complete"]
        audit.check(bool(upstream_traces[cid]), "fresh_upstream_requests_present", cid)
        shared = defaultdict(list)
        for arm, result in group.items():
            key = (cid, arm, 3)
            score = scores[key]
            audit.check(result["group_id"] == inputs[cid]["group_id"], "group_identity", str(key))
            audit.check(
                result["answer_sha256"] == score["answer_sha256"] == digest(result["answer"]),
                "score_answer_binding",
                str(key),
            )
            for count in ("calls", *COUNTS, "elapsed_seconds"):
                audit.equal_number(
                    result["upstream_usage"][count],
                    upstream_usage[count],
                    "common_upstream_trace_usage",
                    str((key, count)),
                )
            audit.check(
                result["upstream_usage"]["usage_complete"] == upstream_usage["usage_complete"],
                "upstream_usage_known",
                str(key),
            )
            diag = result["diagnostics"]
            audit.check(
                all(diag["input_identity"].get(k) == v for k, v in common.items()),
                "same_inference_input_hashes",
                str(key),
            )
            calls = result["reader_usage"]["calls"]
            cap = {
                "SC": 0,
                "PG": 0,
                "COVERAGE_NO_PLAN": 2,
                "COVERAGE_NO_AR": 2,
                "DIRECT_NO_AR": 2,
            }.get(arm, 3)
            audit.check(type(calls) is int and 0 <= calls <= cap, "arm_call_cap", str(key))
            records = [
                record
                for stage in result["stages"]
                for record in diag["stage_diagnostics"][stage]["request_records"]
            ]
            audit.check(
                len(records) == calls == diag["logical_calls"], "arm_logical_calls", str(key)
            )
            component_stages = {
                "COVERAGE": ["AR", "PLAN", "EDIT"],
                "COVERAGE_NO_PLAN": ["AR", "NO_PLAN_EDIT"],
                "COVERAGE_NO_SOURCE_TEXT": ["AR", "PLAN", "NO_SOURCE_TEXT_EDIT"],
                "COVERAGE_NO_AR": ["PLAN", "NO_AR_EDIT"],
            }
            if arm in component_stages:
                allowed = ["COVERAGE/" + name for name in component_stages[arm]]
                audit.check(
                    result["stages"] == allowed[: len(result["stages"])],
                    "component_stage_order",
                    str(key),
                )
                for stage in result["stages"]:
                    audit.check(
                        diag["stage_diagnostics"][stage]["logical_calls"] <= 1,
                        "fixed_component_single_call",
                        str((key, stage)),
                    )
            traced = []
            for record in records:
                trace_key = (cid, "budget_3/" + record["stage"])
                audit.check(
                    trace_key in logical and trace_key in request_traces,
                    "arm_trace_binding",
                    str(trace_key),
                )
                if trace_key in logical:
                    traced.append(logical[trace_key])
                if trace_key in request_traces:
                    audit.check(
                        record["response_text"] == request_traces[trace_key]["response_text"],
                        "stage_response_text",
                        str(trace_key),
                    )
            actual_usage = summarize_usage(traced)
            for count in ("calls", *COUNTS, "elapsed_seconds"):
                audit.equal_number(
                    result["reader_usage"][count],
                    actual_usage[count],
                    "arm_trace_usage",
                    str((key, count)),
                )
            audit.check(
                result["reader_usage"]["usage_complete"] == actual_usage["usage_complete"],
                "arm_usage_known",
                str(key),
            )
            for stage in ("COVERAGE/AR", "COVERAGE/PLAN"):
                if stage in diag.get("stage_diagnostics", {}):
                    shared[stage].append(diag["stage_diagnostics"][stage])
            pred_tokens = set(re.findall(r"\w+", result["answer"].lower()))
            truth = targets[cid]["reference"]
            truth_tokens = set(re.findall(r"\w+", str(truth).lower()))
            refuses = any(marker in result["answer"].lower() for marker in refusal_markers)
            f1 = (
                2 * len(pred_tokens & truth_tokens) / (len(pred_tokens) + len(truth_tokens))
                if truth_tokens
                else float(not pred_tokens or refuses)
            )
            audit.equal_number(score["metrics"]["f1"], f1, "independent_question_f1", str(key))
            audit.check(
                set(score["metrics"]) == set(METRICS[:-1])
                and all(
                    type(score["metrics"][m]) is int and score["metrics"][m] in (0, 1)
                    for m in METRICS[1:4]
                ),
                "score_metric_schema",
                str(key),
            )
            judge_key = digest(
                [
                    cid,
                    question,
                    targets[cid],
                    result["answer"],
                    identity["judge_model"],
                    identity["benchmark"],
                ]
            )
            if score["protocol"]["judge_called"]:
                trace = request_traces.get((cid, "JUDGE/" + judge_key))
                audit.check(trace is not None, "judge_trace_binding", str(key))
                if trace:
                    audit.check(
                        trace["prompt_sha256"] == score["protocol"]["prompt_sha256"],
                        "judge_prompt_hash",
                        str(key),
                    )
                    judged = json.loads(trace["response_text"])
                    audit.check(
                        all(
                            score["metrics"][m] == judged[j]
                            for m, j in (
                                ("judge_accuracy", "accurate"),
                                ("judge_relevance", "relevant"),
                                ("judge_completeness", "complete"),
                            )
                        ),
                        "judge_response_scores",
                        str(key),
                    )
            else:
                audit.check(
                    not truth.strip()
                    and refuses
                    and all(score["metrics"][m] == 1 for m in METRICS[1:4]),
                    "judge_refusal_shortcut",
                    str(key),
                )
        for stage, values in shared.items():
            audit.check(
                len({digest(value) for value in values}) == 1,
                "shared_stage_identical",
                str((cid, stage)),
            )
        audit_generic_controls(audit, cid, group, raw, question, request_traces, runtime)
        if is_coverage:
            coverage_diag = group["COVERAGE"]["diagnostics"]["stage_diagnostics"]
            ar = coverage_diag.get("COVERAGE/AR", {})
            route_counts["AR_active" if ar.get("logical_calls") else "AR_inactive"] += 1
            plan_record = request_traces.get((cid, "budget_3/COVERAGE/PLAN/call_1"))
            plan = coverage_diag.get("COVERAGE/PLAN", {}).get("plan_validation", {}).get("plan")
            if plan_record:
                prompt = cached_prompt(plan_record)
                audit.check(
                    prompt
                    == planner_prompt
                    + "\n\nINPUT\n"
                    + json.dumps(
                        {"question": question, "original_records": raw}, ensure_ascii=False
                    ),
                    "question_source_only_planner",
                    cid,
                )
            expected_stages = {
                "COVERAGE": "EDIT",
                "COVERAGE_NO_PLAN": "NO_PLAN_EDIT",
                "COVERAGE_NO_SOURCE_TEXT": "NO_SOURCE_TEXT_EDIT",
                "COVERAGE_NO_AR": "NO_AR_EDIT",
            }
            for arm, suffix in expected_stages.items():
                stage = "COVERAGE/" + suffix
                trace = request_traces.get((cid, "budget_3/" + stage + "/call_1"))
                if not trace:
                    continue
                prompt = cached_prompt(trace)
                prefix = proposer_prompt + "\n\nINPUT\n"
                audit.check(prompt.startswith(prefix), "frozen_editor_instruction", str((cid, arm)))
                payload = json.loads(prompt[len(prefix) :])
                expected_payload = {
                    "question": question,
                    "previous_SC_answer": group["SC"]["answer"],
                }
                # The AR final answer is recorded by the upstream component checkpoint.
                ar_candidate = group["PG"]["answer"]
                ar_stage = stage_checkpoints.get((cid, "COVERAGE/AR"))
                if ar_stage is not None:
                    ar_candidate = ar_stage["answer"]
                expected_payload["current_answer"] = (
                    group["PG"]["answer"] if arm == "COVERAGE_NO_AR" else ar_candidate
                )
                if arm != "COVERAGE_NO_PLAN":
                    expected_payload["coverage_plan"] = plan
                if arm != "COVERAGE_NO_SOURCE_TEXT":
                    expected_payload["original_records"] = raw
                    if arm != "COVERAGE_NO_PLAN":
                        expected_payload["resolved_sources"] = {
                            facet["id"]: [catalog[sid] for sid in facet["evidence_ids"]]
                            for facet in plan["facets"]
                        }
                audit.check(
                    payload == expected_payload, "exact_component_editor_payload", str((cid, arm))
                )
                stage_diag = group[arm]["diagnostics"]["stage_diagnostics"][stage]
                route_counts[arm + "/" + stage_diag["status"]] += 1
        else:
            audit_direct_case(
                audit,
                cid,
                group,
                raw,
                catalog,
                question,
                request_traces,
                stage_checkpoints,
                runtime,
                route_counts,
            )
    groups = [inputs[cid]["group_id"] for cid in cases]
    report_budget = report["by_budget"]["3"]
    audit.check(
        upstream_usage_complete == report["shared_upstream_usage"]["complete_cost"],
        "aggregate_upstream_usage_known",
    )
    for count, value in upstream_total.items():
        audit.equal_number(
            value if upstream_usage_complete else None,
            report["shared_upstream_usage"]["totals"][count],
            "aggregate_upstream_usage",
            count,
        )
    for arm in arms:
        statistics[arm] = {}
        for metric in METRICS:
            values = [score_value(scores[(cid, arm, 3)], metric) for cid in cases]
            value = estimate(groups, values, metric)
            statistics[arm][metric] = value
            audit.equal_number(
                value,
                report_budget["arms"][arm]["metrics"][metric]["value_percent"],
                "aggregate_metric",
                str((arm, metric)),
            )
        calls = sum(results[(cid, arm, 3)]["reader_usage"]["calls"] for cid in cases)
        statistics[arm]["additional_calls"] = calls
        audit.equal_number(
            calls,
            report_budget["arms"][arm]["incremental_reader_usage"]["totals"]["calls"],
            "aggregate_calls",
            arm,
        )
        arm_usage_known = all(
            results[(cid, arm, 3)]["reader_usage"]["usage_complete"] for cid in cases
        )
        incremental = {"calls": calls}
        for count in (*COUNTS, "elapsed_seconds"):
            value = sum(results[(cid, arm, 3)]["reader_usage"][count] for cid in cases)
            if count != "elapsed_seconds" and not arm_usage_known:
                value = None
            incremental[count] = value
            audit.equal_number(
                value,
                report_budget["arms"][arm]["incremental_reader_usage"]["totals"][count],
                "aggregate_arm_usage",
                str((arm, count)),
            )
        statistics[arm]["incremental_usage"] = incremental
        statistics[arm]["whole_pipeline_calls"] = calls + upstream_total["calls"]
    boot = report["protocol"]["bootstrap"]
    audit.check(
        boot["draws"] == config["bootstrap_draws"] and boot["seed"] == 20261104,
        "registered_bootstrap",
    )
    comparisons = {}
    final_arm = "COVERAGE" if is_coverage else "NO_VAR_DIRECT"
    for section in ("comparisons_vs_pg", "final_vs_baselines"):
        expected_names = set(arms) - {"PG" if section == "comparisons_vs_pg" else final_arm}
        audit.check(
            set(report_budget[section]) == expected_names,
            "all_registered_comparisons_present",
            section,
        )
        for name, comparison in report_budget[section].items():
            baseline, candidate = comparison["baseline"], comparison["candidate"]
            expected_pair = ("PG", name) if section == "comparisons_vs_pg" else (name, final_arm)
            audit.check(
                (baseline, candidate) == expected_pair
                and comparison["budget_calls"] == 3
                and comparison["n_complete_pairs"] == comparison["expected_pairs"] == len(cases),
                "registered_comparison_identity",
                str((section, name)),
            )
            audit.check(
                set(comparison["metrics"]) == set(METRICS),
                "all_comparison_metrics_present",
                str((section, name)),
            )
            output_key = baseline + " -> " + candidate
            cached_comparison = comparisons.setdefault(output_key, {})
            for metric in METRICS:
                delta = statistics[candidate][metric] - statistics[baseline][metric]
                deltas = [
                    score_value(scores[(cid, candidate, 3)], metric)
                    - score_value(scores[(cid, baseline, 3)], metric)
                    for cid in cases
                ]
                seed_text = f"{boot['seed']}|3|{baseline}|{candidate}|{metric}".encode()
                seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "big")
                interval = (
                    cached_comparison[metric]["ci95_pp"]
                    if metric in cached_comparison
                    else weighted_bootstrap(groups, deltas, metric, boot["draws"], seed)
                )
                expected_metric = comparison["metrics"][metric]
                audit.check(
                    expected_metric["n_pairs"]
                    == expected_metric["expected_applicable_pairs"]
                    == len(cases)
                    and expected_metric["n_groups"] == len(set(groups)),
                    "paired_metric_population",
                    str((section, name, metric)),
                )
                audit.equal_number(
                    statistics[baseline][metric],
                    expected_metric["baseline_percent"],
                    "paired_baseline_estimate",
                    str((section, name, metric)),
                )
                audit.equal_number(
                    statistics[candidate][metric],
                    expected_metric["candidate_percent"],
                    "paired_candidate_estimate",
                    str((section, name, metric)),
                )
                audit.equal_number(
                    delta, expected_metric["delta_pp"], "paired_delta", str((output_key, metric))
                )
                reported_ci = expected_metric["ci95_pp"]
                audit.check(
                    (interval is None and reported_ci is None)
                    or (
                        interval is not None
                        and reported_ci is not None
                        and len(reported_ci) == 2
                        and np.allclose(interval, reported_ci, rtol=1e-10, atol=1e-8)
                    ),
                    "independent_bootstrap_ci",
                    str((output_key, metric)),
                )
                cached_comparison[metric] = {"delta_pp": delta, "ci95_pp": interval}
    info.update(
        arm_statistics=statistics,
        paired_comparisons=comparisons,
        bootstrap=boot,
        observed_path_counts=dict(route_counts),
        shared_upstream_usage={**upstream_total, "usage_complete": upstream_usage_complete},
        scope=(
            "Source provenance/legal edits do not certify semantic entailment; "
            "development experiment."
        ),
    )
    if report.get("status") != "complete":
        audit.pending.append("Report does not yet claim complete coverage")
    return audit.finish(info)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Separate audit JSON; frozen campaign files are never overwritten",
    )
    args = parser.parse_args(argv)
    output = args.output.resolve()
    campaign = args.campaign.resolve()
    if output == campaign or output.is_relative_to(campaign):
        parser.error("Audit output must be outside the frozen campaign directory")
    try:
        result = audit_campaign(campaign)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        result = {
            "status": "failed",
            "campaign": str(campaign),
            "structural_error_type": type(exc).__name__,
            "auditor_sha256": file_digest(__file__),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(output),
                "checks_performed": result.get("checks_performed", 0),
                "failures": len(result.get("failures", [])),
                "pending": result.get("pending", []),
            },
            ensure_ascii=False,
        )
    )
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
