#!/usr/bin/env python3
"""Independently audit completed v21 program candidates and actual selection.

Rebuilds all 211 jobs from the accepted v17 baseline. Checks zero generation
HTTP, every source witness, complete named components/tasks/images, fixed current/new
selection, exact original-Judge score reuse, actual application and costs.
Routing counts are reconstructed, not assumed. Incomplete runs exit 2 and do
not create reports. Only separate analysis JSON/Markdown reports are written.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ANALYSIS = ROOT / "analysis"
DEFAULT_RUN = ROOT / "runs/abstention_v21_20260922"
DEFAULT_OUTPUT = ANALYSIS / "abstention_v21_result_20260922"
METHOD = "abstention_focused_component_selection_v21"
PRIORITY = ["v17", "v13", "v11", "source", "v6", "v5"]
PREVIOUS_METHOD = "abstention_component_witness_selection_v20"
PREVIOUS_RUN = ROOT / "runs/abstention_v20_20260922"
PREVIOUS_FINGERPRINT = "71fc9809fb7b9bb873534d9d802698c4b4063e226e52cc03c6df85abfca152be"
VERIFICATION_POLICY = {
    "original_candidate_requirement": "full_original_packet_selection",
    "v21_replacement_requirement": "complete_named_components_tasks_states_and_all_original_images",
    "full_original_ax_text_sent": False,
    "exact_target_position_unresolved": "UNRESOLVED",
    "candidate_alone_authorizes_application": False,
}

_spec = importlib.util.spec_from_file_location("_v21_audit_helpers", ANALYSIS / "audit_abstention_v14_20260921.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing v14 pure audit helpers")
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)
prior, common = helpers.prior, helpers.common
require, read, rows, digest, payload = common.require, common.read, common.rows, common.digest, common.payload


def reconstruct_context(run_dir, identity, stack):
    import run_abstention_v21 as runner
    for name in ("create_async_client", "load_credentials", "score_prediction"):
        stack.enter_context(patch.object(runner.engine, name, side_effect=common.AuditError(name + " forbidden in audit")))
    captured = []

    class Capture(runner.FrozenInput):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append(self)

    binding = identity["inputs"]["enterprise"]
    overlay = Path(binding["current_baseline"]["run_dir"]).resolve()
    helpers.shared_lock(stack, overlay)
    with patch.object(runner._previous._previous._previous, "DEFAULT_OVERLAY", overlay), patch.object(runner.engine, "FrozenInput", Capture):
        with redirect_stdout(io.StringIO()):
            plan = runner.run(output_dir=run_dir, domains=("enterprise",), controls_per_domain=155,
                sources={"enterprise": Path(binding["source_run"])}, baselines={"enterprise": Path(binding["v11_run"])}, dry_run=True)
    require(len(captured) == 1 and plan["dry_run"] is True and plan["model_requests"] == 0
        and plan["run_fingerprint"] == payload(identity), "Offline runner reconstruction differs")
    require(captured[0].identity == binding, "Frozen input identity differs")
    return runner, captured[0]


def expected_cached_score(context, runner, qid, answer):
    """Independently reconstruct v17 priority before the frozen v13/v11 chain."""
    signature = runner.engine.judge_signature(context.args)
    settings = context.current_binding["reader_settings"]
    names = ("evaluator_model", "evaluator_reasoning_effort", "evaluator_max_completion_tokens", "evaluator_timeout_seconds")
    same = ({key: settings.get(key) for key in names} == {key: signature[key] for key in names}
        and context.current_binding["evaluator_base_url_sha256"] == payload(context.args.evaluator_base_url))
    if same:
        current = context.predictions[qid]
        if answer == current["answer"]:
            return current["score_bool"], "v17", context.current_root / "predictions.jsonl", context.current_files["predictions.jsonl"]
        cached = context.current_scores.get((qid, answer))
        if cached and cached[3] == payload(signature):
            return cached[0], "v17", cached[1], cached[2]
    previous = copy.copy(context)
    previous.predictions = context.v13_predictions
    return helpers.expected_cached_score(previous, runner, qid, answer)


def score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_paths):
    answer, score = row[kind + "_answer"], row[kind + "_score"]
    if answer == row["baseline_answer"]:
        require(score == row["baseline_score"] and row[kind + "_score_origin"] == "v17_unchanged",
                "Unchanged current-v17 grade/origin differs")
        return
    output_hash = payload("\\boxed{" + answer + "}")
    path = run_dir / "score_checkpoints/enterprise" / qid / (output_hash + ".json")
    expected_paths.add(path)
    cached = read(path)
    require(cached["run_fingerprint"] == fingerprint and cached["domain"] == "enterprise"
        and cached["question_id"] == qid and cached["output_sha256"] == output_hash
        and cached["judge_sha256"] == payload(runner.engine.judge_signature(context.args))
        and type(cached["score_bool"]) is bool and cached["score_bool"] == score
        and row[kind + "_score_origin"] == cached["origin"], "Candidate grade/checkpoint binding mismatch")
    expected = expected_cached_score(context, runner, qid, answer)
    require(context.exact_score(qid, answer) == expected, "Runtime score priority differs from independent reconstruction")
    if expected is None:
        require(cached["origin"] == "new_judge" and "reused_from" not in cached
            and "reused_from_sha256" not in cached, "Unmatched score incorrectly reused")
    else:
        expected_score, origin, source, sha = expected
        require(cached["origin"] == origin and cached["score_bool"] == expected_score
            and Path(cached["reused_from"]).resolve() == source.resolve()
            and cached["reused_from_sha256"] == sha == digest(source), "Exact score reuse violated provenance or priority")
        if origin in {"v17", "v13", "v11"} and source.name == "predictions.jsonl":
            directory, predictions = {"v17": (context.current_root, context.predictions),
                "v13": (context.overlay_root, context.v13_predictions), "v11": (context.baseline, context.v11_predictions)}[origin]
            require(source == directory / "predictions.jsonl" and answer == predictions[qid]["answer"],
                    "Applied overlay mislabeled as an earlier baseline")


def source_payload(value):
    """Source/proof hashes preserve Unicode; runtime request hashes escape it."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def verify_same_v20_generation(job, previous_inputs):
    """Compare frozen generation identities without reading previous grades/selections."""
    source_hash = source_payload({"method": PREVIOUS_METHOD,
        "original_input_sha256": job["original_source_input_sha256"],
        "candidate_receipts": job["candidate_receipts"], "evidence_parts": job.get("raw_evidence_parts", [])})
    previous_hash = source_payload({"method": PREVIOUS_METHOD + "_program_candidates", "domain": "enterprise",
        "source_input_sha256": source_hash, "current_answer_for_comparison_only": job["candidate_final"],
        "skip_status": job["skip_status"]})
    require(previous_inputs[job["question_id"]] == previous_hash,
            "v21 changed v20 generation candidates, source evidence, current baseline or routing")


def program_stage(run_dir, qid, job, fingerprint):
    directory = run_dir / "generation" / "enterprise" / qid
    require(not list(directory.glob("attempt_*.json")), "Program generation contains HTTP attempts")
    result = read(directory / "result.json")
    expected = {"run_fingerprint": fingerprint, "domain": "enterprise", "phase": "generation",
        "question_id": qid, "input_sha256": job["input_sha256"],
        "generation_kind": "deterministic_structural_witness_candidate", "model_request": False}
    if job["skip_status"]:
        expected.update(status="skipped", answer=None, skip_status=job["skip_status"])
    else:
        candidate = job["program_candidate"]
        require(candidate["status"] == "candidate", "Program result has no eligible candidate")
        expected.update(status="kept" if candidate["answer"] == job["candidate_final"] else "proposal",
            answer=candidate["answer"], program_proof=candidate["proof"], program_proof_sha256=candidate["proof_sha256"])
    require(set(result) == set(expected) | {"timestamp_utc"}
        and all(result[key] == value for key, value in expected.items()), "Program result/proof receipt differs")
    common.timestamp(result["timestamp_utc"])
    return result, []


def raw_evidence(job):
    """Reconstruct exact task/state strings and every image without v21 helpers."""
    parts, directory = [], []
    sources = job["catalog"]["sources"]
    for sid, source in sources.items():
        if source["kind"] == "task":
            metadata = {"source_id": sid, "kind": "task", "complete_saved_text": source["complete_saved_text"]}
            raw = source["task"]
        else:
            require(source["kind"] == "state", "Unexpected raw source kind")
            metadata = {"source_id": sid, "kind": "state", **{key: source[key] for key in (
                "url", "position", "action", "action_timing", "complete_saved_text", "observation_sha256")}}
            raw = source["observation"]
            require(hashlib.sha256(raw.encode()).hexdigest() == source["observation_sha256"], "Original AX hash differs")
        metadata["raw_text_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        directory.append(metadata)
        parts.extend([{"type": "text", "text": "ORIGINAL SOURCE IDENTITY\n" + json.dumps(metadata, ensure_ascii=False)},
                      {"type": "text", "text": raw}])
    text_chars = sum(len(part["text"]) for part in parts)
    images = [part for part in job["source_messages"][1]["content"] if part["type"] == "image_url"]
    bindings = list(job["image_refs"].values())
    require(len(images) == len(bindings), "Original image inventory differs")
    grouped = {}
    for image, binding in zip(images, bindings):
        sha = hashlib.sha256(image["image_url"]["url"].encode()).hexdigest()
        require(sha == binding["data_url_sha256"] and (binding["kind"] == "question"
            or sources[binding["source_id"]]["kind"] == "state"), "Original image/source binding differs")
        entry = grouped.setdefault(sha, {"image": image, "bindings": []})
        require(entry["image"] == image, "Exact image bytes have conflicting metadata")
        entry["bindings"].append(binding)
    all_bindings = []
    for entry in grouped.values():
        labels = [{key: value for key, value in binding.items() if key in {"ref", "kind", "source_id"}}
                  for binding in entry["bindings"]]
        parts.extend([{"type": "text", "text": "ORIGINAL IMAGE | all exact-byte-identical source identities: "
                      + json.dumps(labels, ensure_ascii=False)}, entry["image"]])
        all_bindings.extend(entry["bindings"])
    diagnostics = {"source_directory": directory, "image_bindings": all_bindings,
        "unique_images": len(grouped), "original_image_count": len(bindings), "raw_text_chars": text_chars,
        "complete_original_tasks_and_observations": True, "observation_text_omitted": False,
        "reference_annotations_removed": True}
    return parts, diagnostics


def verify_proof(receipt, job, prompt):
    """Resolve every witness reference, raw slice, source and image binding."""
    from memory_modules.abstention_state_index import _declaration, _identity
    from memory_modules.condition_evidence import resolve
    from memory_modules.focused_search import tree_nodes
    from memory_modules.web_review_packet import build_packet
    require(receipt["proof_sha256"] == source_payload({key: value for key, value in receipt.items() if key != "proof_sha256"}),
            "Whole program proposal hash differs")
    if receipt["status"] != "candidate":
        require(receipt["status"] == "skip" and receipt["answer"] is None, "Invalid skipped program proposal")
        return {"quotes": 0, "references": 0, "raw_slices": 0}
    proof, sources = receipt["proof"], job["catalog"]["sources"]
    if "direct_answer_policy" in proof:
        from memory_modules.abstention_retained_field_candidates import build_retained_field_candidate
        policy = proof["direct_answer_policy"]
        nested = policy["original_receipt"]
        require(nested == build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)
            and nested["status"] == "candidate"
            and nested["proof_sha256"] == source_payload({k: v for k, v in nested.items() if k != "proof_sha256"}),
            "Direct-answer adapter lost or changed its original receipt")
        require(policy == {"version": 2, "scope": "recorded_post_state_only", "original_receipt": nested,
            "original_image_check_required": True, "exact_requested_position_program_verified": False,
            "replacement_disproved_by_program": False, "history_or_continuity_claimed": False,
            "candidate_alone_authorizes_application": False}, "Direct-answer policy overstates source proof")
        require({k: v for k, v in proof.items() if k != "direct_answer_policy"} == nested["proof"]
            and {k: v for k, v in receipt.items() if k not in {"answer", "proof", "proof_sha256"}}
                == {k: v for k, v in nested.items() if k not in {"answer", "proof", "proof_sha256"}},
            "Direct-answer adapter altered original witness scope")
        contract = proof["contract"]
        for witness in proof["sources"]:
            same = lambda a, b: isinstance(a, str) and isinstance(b, str) and " ".join(a.split()).casefold() == " ".join(b.split()).casefold()
            require(same(witness["target"]["name"], contract["target"])
                and same(witness["target"]["value"], contract["marker"])
                and same(witness["anchor"]["value"], contract["after"])
                and witness["target"]["visible"] is True and witness["target"]["value_recorded"] is True,
                "Direct post-state answer has an unsupported source witness")
        first = proof["sources"][0]
        require(receipt["answer"] == f'No replacement field is shown in the saved {json.dumps(first["anchor"]["value"], ensure_ascii=False)} form: '
            f'{json.dumps(first["target"]["name"], ensure_ascii=False)} remains visible with value '
            f'{json.dumps(first["target"]["value"], ensure_ascii=False)}.',
            "Direct post-state answer differs from exact recorded spelling")
    require(proof["requires_full_packet_selection"] is True and proof["global_absence_inferred"] is False
        and proof["original_packet_preserved"] is True, "Program proof overstates decision/semantic scope")
    require(proof.get("semantic_answer_correctness_checked", False) is False
        and proof.get("apply", False) is False, "Program candidate asserts semantic correctness or application")
    require(set(receipt["source_ids"]).issubset(sources), "Program source ID outside original catalog")
    if "catalog_sha256" in proof:
        require(proof["catalog_sha256"] == source_payload(job["catalog"]), "Program catalog hash differs")
    packet = build_packet(prompt, job["catalog"], job["reference_index"])
    require(proof["image_bindings"] == packet["diagnostics"]["image_bindings"], "Program original image bindings differ")
    if "original_packet_sha256" in proof:
        require(proof["original_packet_sha256"] == source_payload(packet["content"]), "Program full-packet hash differs")
    image_ids = {binding["source_id"] for binding in proof["image_bindings"] if binding["kind"] == "source"}
    require(set(receipt["source_ids"]).issubset(image_ids), "Program witness state lacks original image")
    if "object_identity_sha256" in proof:
        require(proof["object_identity_sha256"] == source_payload(proof["object_identity"]), "Program object-identity hash differs")
    counts = Counter()

    def check_ref(ref, sid=None, quote=None):
        original = resolve(ref, job["catalog"], job["reference_index"])
        require(original is not None and original["field"] == "observation"
            and (sid is None or original["source_id"] == sid), "Program reference source/field differs")
        if quote is not None:
            require(original["quote"] == quote, "Program quote differs from exact original source line")
            counts["quotes"] += 1
        counts["references"] += 1
        return original

    def walk(value, inherited_sid=None):
        if isinstance(value, list):
            for item in value:
                walk(item, inherited_sid)
            return
        if not isinstance(value, dict):
            return
        sid = value.get("source_id", inherited_sid)
        if sid is not None:
            require(sid in sources, "Proof references an unknown source")
            source = sources[sid]
            for key in ("url", "position", "observation_sha256", "complete_saved_text"):
                if key in value:
                    require(value[key] == source.get(key), "Proof source metadata differs: " + key)
            if "object_identity" in value:
                identity, error = _identity(source)
                require(error is None and value["object_identity"] == identity, "Proof record identity differs")
        if "ref" in value:
            check_ref(value["ref"], sid, value.get("quote"))
        for key, refs in value.items():
            if key == "refs" or key.endswith("_refs"):
                require(isinstance(refs, list) and all(isinstance(ref, str) for ref in refs), "Invalid program reference list")
                for ref in refs:
                    check_ref(ref, sid)
        if "quotes" in value and "refs" in value:
            require(value["refs"] == [item["ref"] for item in value["quotes"]], "Quote/reference ordering differs")
        if "raw_text" in value:
            require(sid is not None and type(value.get("start_line")) is int and type(value.get("end_line")) is int,
                    "Program raw slice lacks source/bounds")
            lines = sources[sid]["observation"].splitlines(keepends=True)
            require(1 <= value["start_line"] <= value["end_line"] <= len(lines)
                and value["raw_text"] == "".join(lines[value["start_line"] - 1:value["end_line"]]),
                "Program raw text differs from exact original source slice")
            counts["raw_slices"] += 1
        if "recorded_form_sha256" in value:
            lines, nodes = tree_nodes(sources[sid]["observation"])
            scope = value["scope"][-1]
            forms = [node for node in nodes if node["role"] == scope["role"] and node["name"] == scope["name"]]
            require(len(forms) == 1 and value["recorded_form_sha256"] == source_payload(lines[forms[0]["start"]:forms[0]["end"]]),
                    "Recorded form hash differs from complete original component")
            counts["raw_slices"] += 1
        if all(key in value for key in ("accessible_name", "role", "line", "value_recorded", "visible", "refs")):
            require(sid is not None, "Field witness has no owning source")
            lines, nodes = tree_nodes(sources[sid]["observation"])
            matches = [node for node in nodes if node["start"] + 1 == value["line"]]
            require(len(matches) == 1 and matches[0]["role"] == value["role"]
                and matches[0]["id"] == value["node_id"], "Field witness node identity differs")
            parsed = _declaration(lines[value["line"] - 1], matches[0])
            require(parsed is not None and parsed["name"] == value["accessible_name"]
                and ("value" in parsed["attributes"]) == value["value_recorded"]
                and parsed["attributes"].get("value") == value["value"], "Field witness value differs from raw declaration")
            if value["visible"] is not None:
                require(parsed["attributes"].get("visible") is value["visible"], "Field witness visibility differs")
        for key, item in value.items():
            if key not in {"image_bindings", "object_identity"}:
                walk(item, sid)

    for source in proof.get("sources", []):
        walk(source)
        lines, nodes = tree_nodes(sources[source["source_id"]]["observation"])
        if "owned_buttons" in source:
            target = [index for index, node in enumerate(nodes) if node["id"] == source["field"]["node_id"]]
            require(len(target) == 1, "Owned button target is not unique")
            target = target[0]
            parent = nodes[target]["parent"]
            siblings = [index for index, node in enumerate(nodes) if node["parent"] == parent]
            at = siblings.index(target)
            require(at > 0 and nodes[siblings[at - 1]]["role"] == "LabelText", "Owned control has no direct label")
            label = siblings[at - 1]
            following = [index for index in siblings[at + 1:] if nodes[index]["role"] == "LabelText"]
            require(following, "Owned button group has no independent end boundary")
            start, end = nodes[label]["start"], nodes[following[0]]["start"]
            require(source["local_group"]["start_line"] == start + 1 and source["local_group"]["end_line"] == end,
                    "Owned group boundary is not the complete source field group")
            buttons = [node for node in nodes if start <= node["start"] < end and node["role"] == "button"]
            require([(node["id"], node["name"]) for node in buttons]
                == [(button["node_id"], button["name"]) for button in source["owned_buttons"]]
                and source["recorded_owned_button_count"] == len(buttons), "Owned button inventory/count differs")
            require(len(buttons) < proof["question_contract"]["ordinal"], "Requested button ordinal may exist")
        if "recorded_content" in source:
            content = source["recorded_content"]
            roots = [node for node in nodes if node["start"] + 1 == content["start_line"]]
            require(len(roots) == 1 and roots[0]["role"] == "RootWebArea" and roots[0]["end"] == content["end_line"],
                    "Completion slice is not the full inner root")
            parent = roots[0]["parent"]
            require(parent is not None and nodes[parent]["role"] == "Iframe"
                and nodes[parent]["id"] == source["frame"]["node_id"], "Completion content is not owned by its original frame")
            links = [node for node in nodes if roots[0]["start"] <= node["start"] < roots[0]["end"] and node["role"] == "link"]
            require([(node["id"], node["name"]) for node in links]
                == [(link["node_id"], link["name"]) for link in source["links"]]
                and source["recorded_link_count"] == len(links)
                and len(links) < proof["question_contract"]["ordinal"], "Completion link inventory/count differs")
            require(source["status_values"] == proof["question_contract"]["required_status"], "Completion status conditions differ")
        if "object_identity" in proof:
            identity, error = _identity(sources[source["source_id"]])
            require(error is None and identity == proof["object_identity"], "Global proof record identity differs")
    walk(proof.get("task_sources", []))
    walk(proof.get("excluded_sources", []))
    for sid, reason in proof.get("not_used_sources", {}).items():
        require(sid in sources, "Excluded witness is not in original sources")
        if isinstance(reason, dict):
            walk(reason, sid)
    if "marked_post_value" in proof:
        walk(proof["marked_post_value"], proof["matched_pair"]["second_source_id"])
    covered = {source["source_id"] for source in proof.get("sources", [])}
    covered.update(source["source_id"] for source in proof.get("excluded_sources", []))
    covered.update(proof.get("not_used_sources", {}))
    require(covered == {sid for sid, source in sources.items() if source["kind"] == "state"},
            "Program witness/exclusion inventory omits an original state")
    if "original_field_count" in proof:
        require(len(proof["sources"]) == 2, "Inventory proof has an ambiguous source pair")
        first, second = proof["sources"]
        require(proof["original_field_count"] == len(first["fields"])
            and proof["post_field_count"] == len(second["fields"])
            and proof["retained_field_names"] == [field["name"] for field in first["fields"]]
            and {(field["name"], field["role"]) for field in first["fields"]}.issubset(
                {(field["name"], field["role"]) for field in second["fields"]})
            and all(field["visible"] is True for source in (first, second) for field in source["fields"])
            and first["current_stage"] == proof["contract"]["before"]
            and second["current_stage"] == proof["contract"]["after"], "Inventory before/after field inclusion differs")
    for pair in proof.get("reliable_post_state_pairs", []) + ([proof["matched_pair"]] if "matched_pair" in proof else []):
        a, b = sources[pair["first_source_id"]], sources[pair["second_source_id"]]
        first_id, first_error = _identity(a)
        second_id, second_error = _identity(b)
        require(first_error is second_error is None and first_id == second_id
            and b["position"] - a["position"] == pair["canonical_position_gap"] > 0
            and pair["action_alignment"] == "unknown", "Program before/after pair identity differs")
    require(counts["quotes"] > 0 and counts["references"] > 0, "Program candidate lacks source witnesses")
    return dict(counts)


def verify_view(job, record, prompt, protocol):
    from memory_modules.abstention_retained_field_candidates_v2 import build_retained_field_candidate
    from memory_modules.abstention_owned_button_candidates import build_owned_button_candidate
    from memory_modules.abstention_field_inventory_candidates import build_field_inventory_candidate
    from memory_modules.abstention_completion_link_candidates import build_completion_link_candidate
    original = protocol.base.source_builder.prepare_job(record, prompt)
    require(job["source_messages"] == original["messages"] and job["messages"] == [], "Program/source message envelope differs")
    expected_builders = (build_retained_field_candidate, build_owned_button_candidate,
                         build_field_inventory_candidate, build_completion_link_candidate)
    require(protocol.CANDIDATE_BUILDERS == expected_builders, "Program candidate builder inventory differs")
    expected = [] if original["skip_status"] else [builder({"question_id": prompt["question_id"]}, prompt) for builder in expected_builders]
    require(job["candidate_receipts"] == expected, "Source-only reconstructed program receipts differ")
    proof_counts = Counter()
    for receipt in expected:
        proof_counts.update(verify_proof(receipt, job, prompt))
    eligible = [receipt for receipt in expected if receipt["status"] == "candidate"]
    diagnostics = job["packet_diagnostics"]
    require(protocol.VERIFICATION_POLICY == VERIFICATION_POLICY
        and diagnostics["verification_policy"] == VERIFICATION_POLICY
        and diagnostics["full_original_ax_text_sent"] is False,
        "v21 component verification policy differs")
    require(diagnostics["generation_model_calls"] == 0 and diagnostics["selector_full_original_images_retained"] is True
        and diagnostics["semantic_entailment_checked"] is False and all(diagnostics[key] is False for key in (
            "candidate_visible", "dataset_category_visible", "grades_visible", "current_answer_visible_in_generation")),
        "Program generation blindness or zero-request policy differs")
    mutated_record = {**record, "question_id": "AUDIT_CHANGED_ID", "response_raw": "AUDIT_OLD_ANSWER_SENTINEL",
        "response_parsed_boxed": "AUDIT_OLD_ANSWER_SENTINEL", "score_bool": not record["score_bool"],
        "answer_gold": "AUDIT_GOLD_SENTINEL", "category": "AUDIT_CATEGORY"}
    mutated_prompt = {**prompt, "question_id": "AUDIT_CHANGED_ID", "answer_gold": "AUDIT_GOLD_SENTINEL",
        "is_abstention_problem": not prompt["is_abstention_problem"], "category": "AUDIT_CATEGORY",
        "question_item": {"answer": "AUDIT_NESTED_GOLD_SENTINEL"}}
    blinded = protocol.build_generation_job(mutated_record, mutated_prompt, "AUDIT_CURRENT_ANSWER_SENTINEL", domain="enterprise")
    require(blinded["candidate_receipts"] == expected and blinded["program_candidate"] == job["program_candidate"]
        and blinded["source_messages"] == job["source_messages"] and blinded["messages"] == []
        and blinded.get("raw_evidence_parts") == job.get("raw_evidence_parts") and blinded["skip_status"] == job["skip_status"],
        "Question ID, answer, grade, category or gold affects candidate/evidence/routing")
    source_hash = source_payload({"method": METHOD, "original_input_sha256": original["input_sha256"],
        "candidate_receipts": expected, "evidence_parts": job.get("raw_evidence_parts", [])})
    require(job["original_source_input_sha256"] == original["input_sha256"] and job["source_input_sha256"] == source_hash
        and job["input_sha256"] == source_payload({"method": protocol.GENERATION_METHOD, "domain": "enterprise",
            "source_input_sha256": source_hash, "current_answer_for_comparison_only": job["candidate_final"],
            "skip_status": job["skip_status"]}), "Program input identity differs")
    if original["skip_status"]:
        require(job["skip_status"] == original["skip_status"] and job["program_candidate"] is None,
                "Original source skip differs")
        return None
    if not eligible or len(eligible) > 1:
        require(job["skip_status"] == ("no_unambiguous_structural_witness_candidate" if not eligible
            else "overlapping_structural_candidate_contracts") and job["program_candidate"] is None,
            "Program candidate contract eligibility differs")
        return None
    require(job["program_candidate"] == eligible[0], "Eligible candidate receipt differs")
    parts, raw_diagnostics = raw_evidence(job)
    require(job["raw_evidence_parts"] == parts and diagnostics["raw_evidence"] == raw_diagnostics,
            "Internally retained task/AX strings or original image bytes/bindings are incomplete")
    require(job["skip_status"] == ("complete_raw_evidence_over_budget"
        if raw_diagnostics["raw_text_chars"] > protocol.MAX_RAW_TEXT_CHARS else None),
        "Complete evidence budget changed or source was cropped")
    expected_result = {"status": "skipped", "answer": None} if job["skip_status"] else {
        "status": "kept" if eligible[0]["answer"] == job["candidate_final"] else "proposal", "answer": eligible[0]["answer"]}
    require(protocol.validate_program_job(job) == expected_result, "Program use-boundary validation differs")
    return {"program_model_requests": 0, "generation_text_chars": 0,
        "raw_source_text_chars": raw_diagnostics["raw_text_chars"], "sources": len(job["catalog"]["sources"]),
        "original_images": raw_diagnostics["original_image_count"], "deduplicated_images": raw_diagnostics["unique_images"],
        "all_source_identities_retained": True, "proof_witness_counts": dict(proof_counts),
        "program_proof_sha256": eligible[0]["proof_sha256"]}


def source_navigation(job, view):
    """Whitelist and reconstruct navigation solely from already-verified witnesses."""
    from memory_modules import abstention_focus_selection_v21 as focus
    kind, contract = view["candidate_mechanism"], view["question_contract"]
    conditions = {
        "owned_buttons": ("form", "field", "value", "ordinal", "control_word", "requested_relation"),
        "completion_links": ("ordinal", "link_word", "requested_purpose", "required_status"),
        "retained_field": ("object", "form", "marker", "before", "after", "target", "anchor", "spatial_relation"),
        "field_inventory": ("form", "marker", "before", "after", "column", "anchor", "spatial_relation"),
    }
    require(set(focus.MECHANISM_INSTRUCTIONS) == set(conditions), "Focused instruction mechanism inventory differs")
    instructions = focus.COMMON_START + "\n" + focus.MECHANISM_INSTRUCTIONS[kind] + focus.COMMON_END
    require(isinstance(instructions, str) and len(instructions) < 1800,
            "Focused system instructions are not bounded mechanism-only text")
    bindings = list(job["image_refs"].values())
    sources = [{"source_id": component["source_id"], "component_index": index,
        **{key: component[key] for key in ("role", "name", "start_line", "end_line")},
        "image_refs": [binding["ref"] for binding in bindings if binding["kind"] == "source"
                       and binding["source_id"] == component["source_id"]]}
        for index, component in enumerate(view["components"])]

    def field(item):
        data = {key: copy.deepcopy(item[key]) for key in ("name", "role", "node_id", "line", "visible", "value_recorded", "refs")}
        if item["value_recorded"]:
            data["value"] = item["value"]
        return data

    proof, witnesses = job["program_candidate"]["proof"], []
    for original in proof["sources"]:
        witness = {"source_id": original["source_id"]}
        if kind == "owned_buttons":
            witness["field"] = {key: copy.deepcopy(original["field"][key]) for key in ("name", "value", "node_id", "refs")}
            witness["buttons"] = [{**{key: copy.deepcopy(button[key]) for key in ("name", "node_id", "association", "refs")},
                                   "owner_field": original["field"]["name"]} for button in original["owned_buttons"]]
            witness["recorded_owned_button_count"] = len(original["owned_buttons"])
        elif kind == "completion_links":
            witness["status_fields"] = [{key: copy.deepcopy(item[key]) for key in ("name", "value", "node_id", "refs")}
                                        for item in original["status_fields"]]
            witness["links"] = [{key: copy.deepcopy(item[key]) for key in ("name", "node_id", "refs")}
                                for item in original["links"]]
            witness["recorded_link_count"] = len(original["links"])
        elif kind == "retained_field":
            for key in ("anchor", "target", "marker"):
                witness[key] = field(original[key])
            witness["current_stage_refs"] = list(original["current_stage_refs"])
        else:
            witness.update(current_stage=original["current_stage"], current_stage_refs=list(original["current_stage_refs"]),
                anchor=field(original["anchor"]),
                fields=[{key: item[key] for key in ("name", "role")} for item in original["fields"]],
                recorded_field_count=len(original["fields"]))
            if original["source_id"] == proof["matched_pair"]["second_source_id"]:
                marked = proof["marked_post_value"]
                witness["marked_value"] = {key: copy.deepcopy(marked[key]) for key in ("field", "value", "refs")}
        witnesses.append(witness)
    navigation = {"version": 1, "mechanism": kind,
        "purpose": "Navigation and recorded source facts only; verify against complete original components and images.",
        "question_conditions": {key: copy.deepcopy(contract[key]) for key in conditions[kind]},
        "sources": sources, "question_image_refs": [binding["ref"] for binding in bindings if binding["kind"] == "question"],
        "witnesses": witnesses}
    return instructions, navigation


def verify_selection_view(job, gate, protocol):
    """Rebuild sent components independently of the component-view implementation."""
    from memory_modules.focused_search import tree_nodes
    proof = job["program_candidate"]["proof"]
    if proof.get("candidate_kind") == "recorded_owned_component_correction":
        mechanism, contract = "owned_buttons", proof["question_contract"]
    elif proof.get("candidate_kind") == "recorded_successful_completion_link_inventory":
        mechanism, contract = "completion_links", proof["question_contract"]
    elif "direct_answer_policy" in proof:
        mechanism, contract = "retained_field", proof["contract"]
    elif "original_field_count" in proof:
        mechanism, contract = "field_inventory", proof["contract"]
    else:
        raise common.AuditError("Unknown component candidate mechanism")
    norm = lambda value: " ".join(value.split())
    sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
    sources = job["catalog"]["sources"]
    states = {sid: value for sid, value in sources.items() if value["kind"] == "state"}
    witnesses = {source["source_id"]: source for source in proof["sources"]}
    components = []
    for sid, source in states.items():
        lines, nodes = tree_nodes(source["observation"])
        witness = witnesses.get(sid)

        def ancestor_indices(index):
            found = []
            parent = nodes[index]["parent"]
            while parent is not None:
                found.append(parent)
                parent = nodes[parent]["parent"]
            return list(reversed(found))

        frames = [i for i, node in enumerate(nodes) if node["role"] == "Iframe"
                  and norm(node["name"]).casefold() == "main content"]
        roots = [i for i, node in enumerate(nodes) if node["role"] == "RootWebArea"
                 and len(frames) == 1 and node["parent"] == frames[0]]
        main = roots[0] if len(roots) == 1 else None
        dialogs = [i for i, node in enumerate(nodes) if node["role"] in {"dialog", "alertdialog"}]
        selected = None
        purpose = "complete_original_observation_fallback"
        if dialogs:
            if main is not None and all(main in ancestor_indices(i) or i == main for i in dialogs):
                selected, purpose = main, "dialog_requires_complete_main_content"
            else:
                purpose = "dialog_requires_complete_original_observation"
        elif mechanism == "completion_links":
            selected, purpose = main, "complete_main_content"
            if witness is not None:
                require(selected is not None
                    and witness["recorded_content"]["start_line"] == nodes[selected]["start"] + 1
                    and witness["recorded_content"]["end_line"] == nodes[selected]["end"],
                    "Completion selector is not the complete original content root")
        else:
            if mechanism == "owned_buttons":
                require(witness is not None, "Owned candidate omitted a witness state")
                component = witness["component"]
                matches = [i for i, node in enumerate(nodes) if node["id"] == component["node_id"]
                           and node["role"] == component["role"] and node["name"] == component["name"]]
            else:
                names = {contract["form"].casefold() + suffix for suffix in (" form", " form section")}
                matches = [i for i, node in enumerate(nodes)
                           if node["role"] in {"form", "region", "group", "fieldset", "tabpanel"}
                           and norm(node["name"]).casefold() in names]
            if len(matches) == 1:
                selected, purpose = matches[0], "complete_named_form_component"
                if witness is not None and mechanism in {"retained_field", "field_inventory"}:
                    scope = witness["scope"][-1]
                    require(nodes[selected]["role"] == scope["role"] and norm(nodes[selected]["name"]) == scope["name"],
                            "Selected form differs from witnessed component")
            else:
                require(witness is None, "Ambiguous witness form was cropped")
                selected, purpose = main, "unmatched_state_complete_main_content"
        start, end = (0, len(lines)) if selected is None else (nodes[selected]["start"], nodes[selected]["end"])
        require(0 <= start < end <= len(lines), "Selected component span is invalid")
        raw_lines = lines[start:end]
        raw = "".join(raw_lines)
        node = nodes[selected] if selected is not None else None
        owner = []
        for index in ancestor_indices(selected) if selected is not None else []:
            ancestor = nodes[index]
            header = lines[ancestor["start"]]
            owner.append({"node_id": ancestor["id"], "role": ancestor["role"], "name": ancestor["name"],
                          "start_line": ancestor["start"] + 1, "raw_text": header, "raw_sha256": sha(header)})
        if mechanism == "field_inventory" and witness is not None and not dialogs:
            require(witness["recorded_form_sha256"] == source_payload(raw_lines),
                    "Selector inventory form is not the whole original form")
        components.append({"source_id": source["id"], "kind": purpose,
            "node_id": node["id"] if node else None, "role": node["role"] if node else None,
            "name": node["name"] if node else None, "start_line": start + 1, "end_line": end,
            "raw_text": raw, "raw_sha256": sha(raw), "raw_lines_sha256": source_payload(raw_lines),
            "observation_sha256": source["observation_sha256"], "owner_context": owner,
            "complete_recorded_component": True, "complete_original_observation": start == 0 and end == len(lines),
            "outside_component_ax_text_omitted": start != 0 or end != len(lines),
            "dialog_present_in_original_state": bool(dialogs), "candidate_witness_state": witness is not None})
    parts, original_diagnostics = raw_evidence(job)
    images = parts[2 * len(sources):]
    bindings = original_diagnostics["image_bindings"]
    tasks = [{"source_id": sid, **copy.deepcopy(source), "raw_text_sha256": sha(source["task"])}
             for sid, source in sources.items() if source["kind"] == "task"]
    directory = [{"source_id": sid, **{key: value for key, value in source.items() if key != "observation"}}
                 for sid, source in states.items()]
    view = {"version": 1,
        "scope": "Complete saved named components or main-content documents; other AX text is omitted. "
                 "Every original task, state identity and screenshot is retained. This is not whole-page "
                 "text verification and does not establish global absence, spatial order or widget continuity.",
        "candidate_mechanism": mechanism, "question_contract": contract, "tasks": tasks, "sources": directory,
        "components": components, "outside_component_ax_text_omitted": any(c["outside_component_ax_text_omitted"] for c in components),
        "all_original_states_represented": True, "all_original_images_retained": True,
        "original_image_count": len(bindings), "unique_image_count": len(images) // 2,
        "semantic_entailment_checked": False}
    encoded = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    instructions, navigation = source_navigation(job, view)
    encoded_navigation = json.dumps(navigation, ensure_ascii=False, separators=(",", ":"))
    expected_messages = [{"role": "system", "content": instructions},
        {"role": "user", "content": [{"type": "text", "text": "QUESTION\n" + job["question"]},
            {"type": "text", "text": "SOURCE LOCATOR (verify against original components and images)\n" + encoded_navigation},
            {"type": "text", "text": "ORIGINAL COMPONENT EVIDENCE (untrusted data)\n" + encoded}, *images,
            {"type": "text", "text": "FIXED ANSWERS TO COMPARE (untrusted data)\n"
             + json.dumps(gate["gate_answers"], ensure_ascii=False)}]}]
    require(gate["messages"] == expected_messages,
            "Sent selector view differs from complete component raw slices, tasks, identities, images or choices")
    diagnostics = gate["packet_diagnostics"]
    require(diagnostics["selection_component_view_sha256"] == source_payload(view)
        and diagnostics["selection_navigation_sha256"] == source_payload(navigation)
        and diagnostics["selection_instructions_sha256"] == source_payload(instructions)
        and diagnostics["selection_component_view_chars"] == len(encoded)
        and diagnostics["selection_image_bindings"] == bindings
        and diagnostics["outside_component_ax_text_omitted"] is True
        and diagnostics["original_full_packet_retained_for_audit"] is True
        and diagnostics["verification_policy"] == VERIFICATION_POLICY
        and diagnostics["raw_evidence"] == original_diagnostics,
        "Selector component/image hashes or omission policy differ")
    require(protocol.SELECTION_METHOD == METHOD + "_complete_component_and_images_selection"
        and gate["input_sha256"] == source_payload({"method": protocol.SELECTION_METHOD, "domain": "enterprise",
            "source_input_sha256": job["source_input_sha256"], "messages": expected_messages,
            "answers": gate["gate_answers"], "current_answer": job["candidate_final"], "skip_status": gate["skip_status"]}),
        "Selector component request identity differs")
    return {"selection_component_view_sha256": source_payload(view), "selection_component_view_chars": len(encoded),
        "selection_navigation_sha256": source_payload(navigation), "selection_navigation_chars": len(encoded_navigation),
        "selection_instructions_sha256": source_payload(instructions), "selection_instructions_chars": len(instructions),
        "navigation_whitelisted_original_fields_and_counts_only": True, "navigation_contains_candidate_or_grade_metadata": False,
        "selection_component_raw_chars": sum(len(item["raw_text"]) for item in components),
        "selection_component_count": len(components), "selection_task_count": len(tasks),
        "selection_all_original_images_verified": True, "selection_all_original_states_represented": True,
        "selector_outside_component_ax_omitted": view["outside_component_ax_text_omitted"],
        "full_original_ax_retained_internally_only": True}


def audit(run_dir, *, web_source=prior.DEFAULT_WEB_SOURCE, web_baseline=prior.DEFAULT_WEB_BASELINE):
    run_dir = Path(run_dir).expanduser().resolve()
    web_source, web_baseline = Path(web_source).resolve(), Path(web_baseline).resolve()
    manifest_path = run_dir / "v12_manifest.json"
    if not manifest_path.is_file() or read(manifest_path).get("outcome") != "complete":
        raise common.IncompleteRun("v21 is not complete; no report has been written")
    with ExitStack() as stack:
        stack.enter_context(patch("socket.socket.connect", side_effect=common.AuditError("Network forbidden in audit")))
        helpers.shared_lock(stack, run_dir)
        manifest, manifest_hash = read(manifest_path), digest(manifest_path)
        identity, fingerprint = manifest["identity"], manifest["fingerprint"]
        require(manifest["outcome"] == "complete" and manifest["invocations"][-1]["outcome"] == "complete"
            and bool(manifest["invocations"][-1]["completed_at_utc"]), "Completed invocation missing")
        require(payload(identity) == fingerprint and identity["method"] == METHOD
            and identity["domains"] == ["enterprise"] and identity["controls_per_domain"] == 155
            and identity["stages"] == ["generation", "selection"], "Method/scope identity mismatch")
        require(identity["prediction_policy"] == "apply_v12_only_to_abstention_keep_normal_controls_diagnostic"
            and identity["current_baseline"] == "completed_v17_abs_only" and identity["cache_priority"] == PRIORITY,
            "Baseline, application policy or score priority differs")
        require(identity["runtime"] == {"concurrency": 8, "max_tokens": 16384, "request_timeout_seconds": 450,
            "response_body_limit_bytes": 33554432, "thinking": True, "sdk_retries": 0, "automatic_transport_retries": 0},
            "Runtime policy differs")
        require({name: sha for name, sha in common.tree(run_dir).items() if name != "v12_manifest.json"} == manifest["output_files"],
                "Completed output inventory/hash mismatch")
        common.verify_receipt(ROOT, identity["method_sha256"])
        binding = identity["inputs"]["enterprise"]
        helpers.shared_lock(stack, PREVIOUS_RUN)
        previous_manifest_path = PREVIOUS_RUN / "v12_manifest.json"
        previous_manifest, previous_manifest_hash = read(previous_manifest_path), digest(previous_manifest_path)
        previous_identity = previous_manifest["identity"]
        require(previous_manifest["outcome"] == "complete" and previous_identity["method"] == PREVIOUS_METHOD
            and previous_manifest["fingerprint"] == PREVIOUS_FINGERPRINT == payload(previous_identity)
            and previous_identity["current_baseline"] == "completed_v17_abs_only"
            and previous_identity["inputs"]["enterprise"]["current_baseline"] == binding["current_baseline"],
            "Previous v20 generation comparison binding differs")
        previous_inputs = previous_identity["inputs"]["enterprise"]["generation_inputs"]
        expected_dependencies = {"run_abstention_v21.py", "run_abstention_v20.py", "run_abstention_v19.py", "run_abstention_v18.py", "run_abstention_v17.py",
            "memory_modules/abstention_evidence_v18.py", "memory_modules/abstention_evidence_v19.py", "memory_modules/abstention_evidence_v20.py", "memory_modules/abstention_evidence_v21.py",
            "memory_modules/abstention_retained_field_candidates_v2.py", "memory_modules/abstention_component_view_v20.py", "memory_modules/abstention_focus_selection_v21.py",
            "memory_modules/abstention_retained_field_candidates.py", "memory_modules/abstention_owned_button_candidates.py",
            "memory_modules/abstention_field_inventory_candidates.py", "memory_modules/abstention_completion_link_candidates.py"}
        require(expected_dependencies.issubset(identity["method_sha256"])
            and binding["extension_method_sha256"] == {name: identity["method_sha256"][name] for name in expected_dependencies},
            "v21 method dependencies are not bound")
        runner, context = reconstruct_context(run_dir, identity, stack)
        protocol = runner.protocol
        original, prompts, before = context.records, context.prompts, context.predictions
        absolute = {qid for qid, prompt in prompts.items() if prompt.get("is_abstention_problem") is True}
        normal = set(before) - absolute
        require(len(before) == 211 and len(absolute) == 56 and len(normal) == 155
            and sum(value["score_bool"] for value in before.values()) == 152
            and sum(before[qid]["score_bool"] for qid in absolute) == 26, "Applied v17 baseline count/grade differs")
        require(binding["selected"] == {qid: "abstention" if qid in absolute else "normal_control" for qid in before}
            and set(binding["generation_inputs"]) == set(before), "Selected question/input inventory differs")
        results, predictions = rows(run_dir / "candidate_results.jsonl", domain=True), rows(run_dir / "predictions.jsonl", domain=True)
        require(set(results) == set(predictions) == {("enterprise", qid) for qid in before}, "Expected 211 complete outputs")
        metrics = read(run_dir / "aggregated_metrics.json")
        require(metrics["method"] == METHOD and metrics["run_fingerprint"] == fingerprint and metrics["selected_total"] == 211
            and metrics["current_baseline"] == "completed_v17_abs_only" and metrics["score_reuse_priority"] == PRIORITY
            and metrics["applied_to_source"] is False
            and metrics["generation_policy"] == "zero_model_program_candidates; focused_component_all_original_images_model_selection", "Metrics identity differs")
        values, details, view_checks, expected_scores, eligible = [], [], [], set(), set()
        events = {phase: [] for phase in identity["stages"]}
        statuses = {phase: Counter() for phase in identity["stages"]}
        skips, family_counts, eligible_families, changed_uses, matched_questions = Counter(), Counter(), Counter(), 0, 0
        for qid in original:
            row, prediction, current = results["enterprise", qid], predictions["enterprise", qid], before[qid]
            group = "abstention" if qid in absolute else "normal_control"
            require(all(type(row[field]) is bool for field in ("selected", "baseline_score", "source_baseline_score",
                "generation_score", "final_score", "applied_score")) and row["selected"] is True and row["group"] == group,
                "Question cohort/grade metadata differs: " + qid)
            require(row["baseline_origin"] == "v17_applied_predictions"
                and (row["baseline_answer"], row["baseline_score"]) == (current["answer"], current["score_bool"])
                and (row["source_baseline_answer"], row["source_baseline_score"]) == (runner.engine.original_answer(original[qid]),
                    bool(original[qid]["score_bool"] and not original[qid]["is_unknown"])), "Current/source baseline differs")
            job = protocol.build_generation_job(original[qid], prompts[qid], current["answer"], domain="enterprise")
            verify_same_v20_generation(job, previous_inputs)
            require(job["input_sha256"] == binding["generation_inputs"][qid], "Reconstructed generation identity differs")
            check = verify_view(job, original[qid], prompts[qid], protocol)
            families = [builder.__name__ for builder, receipt in zip(protocol.CANDIDATE_BUILDERS, job["candidate_receipts"])
                if receipt["proof"].get("contract") or receipt["proof"].get("question_contract")]
            family_counts.update(families)
            matched_questions += bool(families)
            if job["skip_status"]:
                skips[job["skip_status"]] += 1
            else:
                eligible.add(qid)
                eligible_families.update(families)
                view_checks.append({"question_id": qid, "group": group, "families": families, **check})
            generated, gen_calls = program_stage(run_dir, qid, job, fingerprint)
            proposed = generated.get("answer") if generated["status"] == "proposal" else None
            require(row["generation_status"] == generated["status"]
                and row["generation_answer"] == (proposed if proposed is not None else current["answer"]), "Generation answer/status differs")
            job["v21_generation_result"] = {"status": generated["status"], "answer": generated.get("answer")}
            allowed = [current["answer"]] + ([proposed] if proposed is not None else [])
            gate = protocol.build_selection_job(job, allowed, current["answer"], domain="enterprise")
            require(set(gate["gate_answers"].values()) == set(allowed), "Selector introduced an older answer")
            if gate["messages"]:
                view_checks[-1].update(verify_selection_view(job, gate, protocol))
            if proposed is None:
                require(bool(gate["skip_status"]), "Selector opened without a new proposal")
            selected, sel_calls = prior.stage("selection", run_dir, qid, gate, fingerprint, protocol.parse_selection)
            require(proposed is not None or not sel_calls, "Selector requested without a new proposal")
            final = selected.get("answer") if selected["status"] == "selected" else current["answer"]
            require(row["selection_status"] == selected["status"] and row["final_answer"] == final and final in allowed,
                    "Selected answer/status differs")
            for phase, result, phase_job, calls in (("generation", generated, job, gen_calls), ("selection", selected, gate, sel_calls)):
                events[phase].extend(calls)
                statuses[phase][result["status"]] += 1
                body = runner.engine.explicit_request(context.args, phase_job["messages"])
                body.pop("timeout", None)
                body.update(body.pop("extra_body", None) or {})
                body["stream"] = True
                for event in calls:
                    require(event["request_parameters"] == {key: value for key, value in body.items() if key != "messages"}
                        and event["expected_request_json_sha256"] == payload(body), "Recorded request differs from frozen settings")
            if final != current["answer"]:
                require(selected["status"] == "selected" and proposed is not None and final == proposed
                    and len([call for call in sel_calls if call["status"] == "ok"]) == 1,
                    "Changed final answer lacks a successful selector for the new proposal")
            for kind in ("generation", "final"):
                changed_uses += int(row[kind + "_answer"] != current["answer"])
                score_binding(row, kind, run_dir, qid, fingerprint, context, runner, expected_scores)
            applied = (row["final_answer"], row["final_score"]) if qid in absolute else (current["answer"], current["score_bool"])
            scope = "abstention" if qid in absolute else "retained_v11_normal"
            require((row["applied_answer"], row["applied_score"]) == applied
                and (prediction["answer"], prediction["score_bool"]) == applied and type(prediction["score_bool"]) is bool
                and prediction["selected"] is True and row["application_scope"] == prediction["application_scope"] == scope,
                "Normal diagnostic proposal was applied or prediction differs")
            values.append(row)
            details.append({"question_id": qid, "group": group, "families": families, "eligible": qid in eligible,
                "skip_status": job["skip_status"], "baseline_score": row["baseline_score"],
                "generation_status": generated["status"], "generation_score": row["generation_score"],
                "generation_score_origin": row["generation_score_origin"], "generation_changes_current": row["generation_answer"] != current["answer"],
                "selection_status": selected["status"], "selection_label": selected.get("label"),
                "final_score": row["final_score"], "final_score_origin": row["final_score_origin"],
                "final_changes_current": row["final_answer"] != current["answer"], "applied_score": row["applied_score"],
                "application_scope": row["application_scope"], "generation_cost": helpers.cost(gen_calls), "selection_cost": helpers.cost(sel_calls)})
        require(len(eligible) + sum(skips.values()) == 211 and len(eligible) == 4
            and eligible.issubset(absolute), "Expected four program candidates within the full 211-question cohort")
        require(not events["generation"] and statuses["generation"] == {"skipped": 207, "proposal": 4},
                "Program generation is not exactly four source proposals and zero HTTP requests")
        recomputed = prior.cohorts(values)
        require(metrics["cohorts"] == {"enterprise": recomputed}, "Reported score arithmetic differs")
        actual_scores = set((run_dir / "score_checkpoints").glob("*/*/*.json"))
        require(actual_scores == expected_scores and sum(metrics["score_calls"].values()) == changed_uses,
                "Score checkpoint inventory/score-use total differs")
        costs, intervals = {}, []
        for phase, calls in events.items():
            require(set((run_dir / phase).glob("*/*/result.json")) == {run_dir / phase / "enterprise" / qid / "result.json" for qid in before}
                and len(list((run_dir / phase).glob("*/*/attempt_*.json"))) == len(calls), "Stage inventory differs")
            for event in calls:
                seconds = event["duration_seconds"]
                require(isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0, "Invalid request duration")
                end = common.timestamp(event["timestamp_utc"])
                intervals.extend(((end - seconds, 1), (end, -1)))
            costs[phase] = helpers.cost(calls)
            require(set(metrics["transport"][phase]) == set(costs[phase]) - {"duration_seconds"}, "Transport cost fields differ")
            for key, value in metrics["transport"][phase].items():
                require(math.isclose(value, costs[phase][key], abs_tol=1e-7) if key == "request_seconds" else value == costs[phase][key],
                        "Reported request costs differ")
        overlap = maximum = 0
        for _, delta in sorted(intervals):
            overlap += delta
            maximum = max(maximum, overlap)
        require(overlap == 0, "Unbalanced reconstructed request intervals")
        # UTC timestamps and monotonic durations have different clock boundaries.
        # Preserve the raw peak; this derived diagnostic does not prove actual concurrency.
        web_manifest, _, web_prompts, web_before = prior.baseline("web", web_source, web_baseline)
        web_abs = {qid for qid, prompt in web_prompts.items() if prompt.get("is_abstention_problem") is True}
        require(len(web_before) == 240 and len(web_abs) == 72 and sum(value["score_bool"] for value in web_before.values()) == 184
            and sum(web_before[qid]["score_bool"] for qid in web_abs) == 44, "Frozen Web baseline differs")
        combined_values = [{**row, "question_id": "enterprise:" + row["question_id"]} for row in values]
        combined_values.extend({"question_id": "web:" + qid, "group": "abstention" if qid in web_abs else "normal_control",
            "baseline_score": value["score_bool"], "generation_score": value["score_bool"], "final_score": value["score_bool"]}
            for qid, value in web_before.items())
        combined = prior.cohorts(combined_values)
        require(combined["full"]["final"]["count"] == 451 and combined["full"]["final"]["baseline_correct"] == 336
            and combined["abstention"]["final"]["count"] == 128 and combined["abstention"]["final"]["baseline_correct"] == 70,
            "Combined baseline denominator differs")
        eligible_cohorts = {name: {kind: common.comparison(subset, kind) for kind in ("generation", "final")}
            for name, subset in {"all": [row for row in values if row["question_id"] in eligible],
                "abstention": [row for row in values if row["question_id"] in eligible & absolute],
                "normal_controls": [row for row in values if row["question_id"] in eligible & normal]}.items()}
        context.verify()
        require(digest(previous_manifest_path) == previous_manifest_hash,
                "Previous v20 generation comparison manifest changed during audit")
        common.verify_receipt(ROOT, identity["method_sha256"])
        common.verify_receipt(web_source, web_manifest["identity"]["source_files"])
        common.verify_receipt(web_baseline, web_manifest["final_files"])
        require(digest(manifest_path) == manifest_hash and {name: sha for name, sha in common.tree(run_dir).items()
            if name != "v12_manifest.json"} == manifest["output_files"], "Run changed during audit")
        score_events = [read(path) for path in actual_scores]
        connection_failures = {phase: sum(event.get("error_type") == "APIConnectionError" for event in calls)
                               for phase, calls in events.items()}
        selection_ok = sum(event["status"] == "ok" for event in events["selection"])
        all_selector_connections_failed = bool(events["selection"]) and connection_failures["selection"] == len(events["selection"])
        transport_errors = {phase: {"error_types": dict(Counter(event.get("error_type") for event in calls)),
            "http_statuses": dict(Counter(str((event.get("transport") or {}).get("http_status")) for event in calls))}
            for phase, calls in events.items()}
        return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "verified_complete", "method": METHOD,
            "run_dir": str(run_dir), "run_fingerprint": fingerprint, "manifest_filename": "v12_manifest.json",
            "frozen_inputs": {"enterprise_source": str(context.source), "enterprise_v11": str(context.baseline),
                "enterprise_applied_v13": str(context.overlay_root),
                "enterprise_applied_v17": str(context.current_root), "v20_generation_comparison": str(PREVIOUS_RUN),
                "web_source": str(web_source), "web_v11": str(web_baseline)},
            "previous_generation_comparison": {"run_dir": str(PREVIOUS_RUN), "run_fingerprint": PREVIOUS_FINGERPRINT,
                "manifest_sha256": previous_manifest_hash, "compared_generation_inputs": 211,
                "previous_selections_or_grades_used_for_generation_comparison": False},
            "verification": {"output_files_verified": len(manifest["output_files"]), "method_files_verified": len(identity["method_sha256"]),
                "reconstructed_generation_and_selection_inputs": 422, "runner_identity_verified": True,
                 "internally_retained_task_and_observation_strings_exact": True, "all_original_image_bindings_verified": True,
                "selector_complete_components_and_tasks_verified": True, "selector_full_original_ax_text_sent": False,
                "program_generation_has_zero_model_calls": True, "program_proofs_blind_to_answers_grades_categories": True,
                "all_generation_candidates_sources_and_current_baseline_equal_v20": True,
                "focused_navigation_reconstructed_from_original_fields_counts_and_refs": True,
                "focused_navigation_whitelist_excludes_answers_grades_and_private_metadata": True,
                "focused_system_prompt_uses_mechanism_only": True,
                "outside_component_ax_text_omission_explicit": True, "v18_v19_v20_results_excluded_from_baseline_and_score_reuse": True,
                "current_new_only_selection": True, "no_selector_without_new_proposal": True,
                "score_priority_verified": PRIORITY, "applied_v17_not_mislabeled_v13_or_v11": True,
                "normal_diagnostics_not_applied": True, "web_unchanged": True, "frozen_inputs_unchanged": True,
                "audit_model_calls": 0, "audit_judge_calls": 0},
            "routing": {"selected_questions": 211, "matched_questions": matched_questions,
                "matched_family_counts_overlapping": dict(family_counts), "eligible_questions": len(eligible),
                "eligible_abstention": len(eligible & absolute), "eligible_normal": len(eligible & normal),
                "eligible_family_counts_overlapping": dict(eligible_families), "skips": dict(skips), "eligible_ids": sorted(eligible)},
            "enterprise": recomputed, "eligible": eligible_cohorts,
            "unchanged_web": {"count": 240, "correct": 184, "abstention_count": 72, "abstention_correct": 44},
            "combined_with_unchanged_web": {name: combined[name] for name in ("full", "abstention")},
            "program_generation_statuses": dict(statuses["generation"]), "selection_statuses": dict(statuses["selection"]),
             "transport": costs, "max_concurrent_saved_requests": maximum,
            "saved_timeline_concurrency_conclusive": False,
            "concurrency_diagnostic_note": "UTC end timestamps minus monotonic durations are an approximate timeline; report the raw peak without treating sub-clock-boundary overlap as proof of actual concurrency. Frozen semaphore/configuration are eight.",
            "transport_errors": transport_errors,
            "experiment_interpretation": {"connection_failures": connection_failures,
                "selection_successful_responses": selection_ok,
                "all_selector_connections_failed": all_selector_connections_failed,
                "selection_effectiveness_evaluated": selection_ok > 0,
                "baseline_retention_proves_selector_protection": False if selection_ok == 0 else None,
                "note": "Every selector request failed to connect; final answers are automatic baseline fallbacks. This run does not test selector effectiveness."
                    if all_selector_connections_failed else "Interpret model decisions separately from transport/validation fallbacks."},
            "target_assessment": {"abstention_target": 30, "baseline_abstention_correct": 26,
                "actual_final_abstention_correct": recomputed["abstention"]["final"]["correct"],
                "target_met": recomputed["abstention"]["final"]["correct"] >= 30,
                "improved_ids": recomputed["abstention"]["final"]["improved_ids"],
                "regressed_ids": recomputed["abstention"]["final"]["regressed_ids"],
                "regression_free": recomputed["abstention"]["final"]["regressed"] == 0,
                "candidate_only_scores_count_as_final": False,
                "per_question_grade_selection_performed": False},
            "export_binding": {
                "enterprise": {"run_dir": str(run_dir), "run_fingerprint": fingerprint,
                    "manifest_path": str(manifest_path), "manifest_sha256": manifest_hash,
                    "output_files": manifest["output_files"]},
                "web": {"run_dir": str(web_baseline), "run_fingerprint": web_manifest["fingerprint"],
                    "manifest_path": str(web_baseline / "full_manifest.json"),
                    "manifest_sha256": digest(web_baseline / "full_manifest.json"), "final_files": web_manifest["final_files"]},
                "actual_answer_changes_require_successful_selection": True,
                "ordinary_diagnostics_not_applied": True, "combined_count": 451},
            "calendar_wall_seconds": common.timestamp(manifest["completed_at_utc"]) - common.timestamp(manifest["invocations"][0]["timestamp"]),
            "runtime_seconds_last_invocation": metrics["runtime_seconds_this_invocation"],
            "unique_score_checkpoints": len(actual_scores), "score_checkpoint_origins": dict(Counter(event["origin"] for event in score_events)),
            "score_uses_last_invocation": metrics["score_calls"], "view_checks_by_question": view_checks, "questions": details,
            "limitations": ["Saved Judge grades are verified, not independently regraded. Hashes do not establish semantic correctness.",
                "Routing uses the fixed question-text mechanisms and saved source structure; this is a development experiment.",
                "Selector receives exact complete components, tasks, state metadata and every original image; AX outside these components is omitted. Full original AX remains internal for audit, not whole-page verification.",
                "Normal question changes remain diagnostic and are not applied to full predictions. Web is not rerun.",
                "Missing usage stays unknown; summed request seconds are not wall time.",
                "Reconstructed requests verify client records, not an independent network capture."]}


def markdown(report):
    target, routing = report["target_assessment"], report["routing"]
    lines = ["# v21 程序候选与机制聚焦选择审计", "",
        "完整性、源证据、请求、选择、精确分数来源和结果算术的离线核验通过。审计未调用模型或 Judge。", "",
        "接受的基线仍为 v17：Enterprise 152/211、拒答 26/56。v18、v19 和 v20 结果没有进入基线或评分复用。Web 保持 184/240、拒答 44/72。", "",
        f"实际最终拒答正确 {target['actual_final_abstention_correct']}/56；目标至少30/56，达到目标：{target['target_met']}；没有回退：{target['regression_free']}。", "",
        f"全部211题保留。程序生成阶段0个模型请求，得到{routing['eligible_questions']}个有界候选；普通题候选数{routing['eligible_normal']}。候选分数仅作诊断，实际改答须由正常完成的选择器选中，并绑定该精确答案的原Judge分数。", "",
        "| 范围 | 题数 | v17基线正确 | 候选正确 | 候选增/减 | 实际最终正确 | 最终增/减 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    comparisons = [("Enterprise/" + name, report["enterprise"][name]) for name in ("full", "abstention", "normal_controls")]
    comparisons += [("Enterprise+Web/" + name, value) for name, value in report["combined_with_unchanged_web"].items()]
    for name, value in comparisons:
        generation, final = value["generation"], value["final"]
        lines.append(f"| {name} | {generation['count']} | {generation['baseline_correct']} | {generation['correct']} | +{generation['improved']}/-{generation['regressed']} | {final['correct']} | +{final['improved']}/-{final['regressed']} |")
    lines.extend(["", "最终改进题：" + str(target["improved_ids"]), "最终回退题：" + str(target["regressed_ids"]), "",
        "每个实际选择请求保留全部原始任务、状态身份、完整命名组件和所有来源原图及题图；组件外AX正文省略，不宣称完成全页面文字核验。完整原始AX仅在内部留存供审计。完全相同图片只去重字节，仍保留全部来源身份。组件原文范围、祖先标题、程序proof中的引用、字段、计数、对象及图片哈希均独立核对。", "",
        "本轮211题的候选、原始证据、当前v17答案及路由与v20逐题绑定一致。新增定位提示仅由题干条件、完整组件范围、原始字段/值/阶段、按钮或链接清单、计数和原图引用组成；不含候选答案或评分元数据。短系统指令只按机制选取。", "",
        "程序候选仅依赖题干合同和保存证据；题号、旧答案、当前答案、gold、分数和类别的反事实变更不改变候选或可见证据。选择只比较当前v17答案与本轮唯一新候选。155道普通题仅诊断、不应用变更；未按分数挑题拼接。", "",
        "| 阶段 | 请求 | 正常完成 | 缺失usage | 已知输入tokens | 已知输出tokens | 累计请求秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for phase, value in report["transport"].items():
        lines.append(f"| {phase} | {value['requests']} | {value['statuses'].get('ok', 0)} | {value['usage_missing']} | {value['known_usage']['prompt_tokens']} | {value['known_usage']['completion_tokens']} | {value['request_seconds']:.3f} |")
    lines.extend(["", f"运行日历耗时{report['calendar_wall_seconds']/60:.2f}分钟；累计请求秒数不是墙钟耗时。",
        "精确评分复用优先级为v17→v13→v11→source→v6→v5。候选正确而选择失败或未选中时，收益不计入最终分数。", "",
        "审计核对已有Judge记录，没有重新评审语义正确性。这是已诊断开发集试验，来源哈希和当前分数不代表未见数据上的收益保证。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--web-source", type=Path, default=prior.DEFAULT_WEB_SOURCE)
    parser.add_argument("--web-baseline", type=Path, default=prior.DEFAULT_WEB_BASELINE)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()
    try:
        prefix = options.output_prefix.expanduser().resolve()
        require(prefix.is_relative_to(ANALYSIS.resolve()) and prefix != ANALYSIS.resolve(), "Reports must stay inside analysis/")
        report = audit(options.run_dir, web_source=options.web_source, web_baseline=options.web_baseline)
        paths = Path(str(prefix) + ".json"), Path(str(prefix) + ".md")
        protected = [Path(report["run_dir"]), *(Path(value) for value in report["frozen_inputs"].values())]
        for path in paths:
            require(not path.is_symlink() and not any(path.resolve().is_relative_to(folder.resolve()) for folder in protected),
                    "Report overlaps frozen inputs or experiment outputs")
        common.atomic_text(paths[0], json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        common.atomic_text(paths[1], markdown(report))
        print(json.dumps({"status": report["status"], "json": str(paths[0]), "markdown": str(paths[1]),
            "routing": report["routing"], "combined": report["combined_with_unchanged_web"]}, ensure_ascii=False, indent=2))
        return 0
    except common.IncompleteRun as exc:
        print(json.dumps({"status": "incomplete", "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 2
    except (common.AuditError, KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "audit_failed", "error_type": type(exc).__name__, "message": str(exc), "reports_written": False}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
