#!/usr/bin/env python3
"""Freeze native LongMemEval-V2 Small Reader packets without model calls.

Only the allowlisted inference fields are exported. Native messages retain every
text/image block in order; reference answers and evaluation metadata live in a
separate targets file. The source catalogue resolves original trajectory/state
observations, never retrieval-agent analysis, to zero-based message coordinates.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


VERSION = 1
SPAN = re.compile(r"^### Trajectory span (\d+): ([A-Za-z0-9_-]+) states (\d+)-(\d+)\n")
STATE = re.compile(r"^State (\d+) \(step (\d+)\)\n")
CATEGORY = {
    "static-environment": "static", "static-environment-abs": "static-abs",
    "dynamic-environment": "dynamic", "dynamic-environment-abs": "dynamic-abs",
    "procedure": "procedure", "procedure-abs": "procedure-abs",
    "errors-gotchas": "gotchas",
}
SAFE_CONFIG_KEYS = (
    "model", "temperature", "top_p", "reasoning_effort", "max_completion_tokens",
    "memory_context_max_tokens", "evaluator_model", "evaluator_reasoning_effort",
    "evaluator_max_completion_tokens", "evaluator_temperature", "evaluator_top_p",
)
INFERENCE_KEYS = {
    "schema_version", "case_id", "question_id", "domain", "question", "messages",
    "native_messages_sha256", "source_catalog", "source_catalog_sha256",
    "memory_context", "question_image", "haystack_ids", "source_provenance",
    "historical_memory_context_token_count", "historical_memory_context_was_truncated",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_identity(block):
    require(block.get("type") == "image_url", "Native image block must use image_url")
    value = block.get("image_url")
    require(isinstance(value, dict) and isinstance(value.get("url"), str), "Malformed native image")
    url = value["url"]
    match = re.fullmatch(r"data:(image/(?:png|jpeg|jpg));base64,([A-Za-z0-9+/=\r\n]+)", url)
    require(match is not None, "Native image must be an embedded PNG/JPEG, not an external URL")
    try:
        data = base64.b64decode(match[2], validate=True)
    except (ValueError, base64.binascii.Error):
        raise ValueError("Invalid native base64 image") from None
    mime = match[1]
    signature_ok = data.startswith(b"\x89PNG\r\n\x1a\n") if mime == "image/png" else data.startswith(b"\xff\xd8\xff")
    require(signature_ok, "Native image bytes do not match MIME type")
    return {"sha256": hashlib.sha256(data).hexdigest(), "mime_type": mime, "byte_count": len(data)}


def export_row(row, domain, provenance):
    """Validate and project a saved packet into independent inference/target rows."""
    question_id = row.get("question_id")
    require(isinstance(question_id, str) and question_id, "Missing question ID")
    item = row.get("question_item")
    require(isinstance(item, dict), "Missing native question identity")
    require(item.get("id") == question_id and item.get("domain") == domain, "Question identity mismatch")
    question = row.get("question_text")
    native_question = item.get("question")
    if isinstance(native_question, dict):
        native_question = native_question.get("text")
    require(isinstance(question, str) and question and native_question == question, "Question text mismatch")
    messages = row.get("messages")
    require(isinstance(messages, list) and [m.get("role") for m in messages] == ["system", "user"], "Unexpected native message roles")
    require(isinstance(messages[0].get("content"), str), "Native system content must be text")
    blocks = messages[1].get("content")
    memory = row.get("memory_context")
    require(isinstance(memory, list) and isinstance(blocks, list), "Missing native memory or content blocks")
    has_query_image = bool(row.get("question_image"))
    require(len(blocks) == len(memory) + 2 + int(has_query_image), "Native memory/image block count mismatch")
    expected_intro = "### Memory context:\n" + ("" if memory else "(empty)")
    require(blocks[0] == {"type": "text", "text": expected_intro}, "Native memory introduction mismatch")
    require(blocks[len(memory) + 1] == {"type": "text", "text": "\n\n### Question to answer:\n" + question}, "Native question block mismatch")

    source_catalog = {}
    assets = []
    memory_export = []
    current_span = None
    previous_state = None
    for memory_index, value in enumerate(memory):
        content_index = memory_index + 1
        block = blocks[content_index]
        require(isinstance(value, dict) and value.get("type") in {"text", "image"}, "Unknown native memory item")
        require(isinstance(value.get("value"), str), "Native memory value must be text or an image path")
        projected = {"type": value["type"], "value": value["value"], "message_index": 1, "content_index": content_index}
        if value["type"] == "image":
            identity = image_identity(block)
            identity.update(case_id=f"{domain}:{question_id}", message_index=1, content_index=content_index, role="memory")
            assets.append(identity)
            projected["image_sha256"] = identity["sha256"]
            require(previous_state is not None, "Memory image is not attached to a native state")
            source_catalog[previous_state]["content_indices"].append(content_index)
            source_catalog[previous_state]["image_sha256s"].append(identity["sha256"])
            memory_export.append(projected)
            continue

        text = value["value"]
        require(block == {"type": "text", "text": text}, "Native memory text differs from request text")
        memory_export.append(projected)
        span_match = SPAN.match(text)
        state_match = STATE.match(text)
        previous_state = None
        if span_match:
            _, trajectory_id, start, end = span_match.groups()
            start, end = int(start), int(end)
            require(start <= end, "Invalid native span range")
            current_span = (trajectory_id, start, end)
            source_id = f"trajectory:{trajectory_id}:span={start}-{end}"
            entry = {"source_kind": "trajectory_span", "state_index": None, "step_index": None}
        elif state_match:
            require(current_span is not None, "Native state has no trajectory span")
            trajectory_id, start, end = current_span
            state_index, step_index = map(int, state_match.groups())
            require(start <= state_index <= end, "Native state lies outside its declared span")
            source_id = f"trajectory:{trajectory_id}:state={state_index}"
            entry = {"source_kind": "trajectory_state", "state_index": state_index, "step_index": step_index}
            previous_state = source_id
        else:
            # Navigation lists and retrieval-agent analyses remain in the exact
            # messages, but cannot acquire original-observation citation IDs.
            current_span = None
            continue
        require(source_id not in source_catalog, "Duplicate native source identity within one packet")
        source_catalog[source_id] = {
            **entry, "source_id": source_id, "trajectory_id": trajectory_id,
            "span_ranges": [[start, end]], "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "message_index": 1, "content_indices": [content_index], "image_sha256s": [],
        }

    query_image = None
    if has_query_image:
        content_index = len(blocks) - 1
        identity = image_identity(blocks[content_index])
        identity.update(case_id=f"{domain}:{question_id}", message_index=1, content_index=content_index, role="question")
        assets.append(identity)
        query_image = {"message_index": 1, "content_index": content_index, "image_sha256": identity["sha256"]}

    haystack_ids = row.get("haystack_ids")
    require(isinstance(haystack_ids, list) and all(isinstance(x, str) and x for x in haystack_ids), "Invalid haystack identities")
    require(len(set(haystack_ids)) == len(haystack_ids), "Duplicate haystack trajectory")
    require(all(x["trajectory_id"] in haystack_ids for x in source_catalog.values()), "Source trajectory is outside the native haystack")
    inference = {
        "schema_version": VERSION, "case_id": f"{domain}:{question_id}", "question_id": question_id,
        "domain": domain, "question": question, "messages": copy.deepcopy(messages),
        "native_messages_sha256": content_hash(messages), "source_catalog": source_catalog,
        "source_catalog_sha256": content_hash(source_catalog), "memory_context": memory_export,
        "question_image": query_image, "haystack_ids": copy.deepcopy(haystack_ids),
        "source_provenance": copy.deepcopy(provenance),
        "historical_memory_context_token_count": row.get("memory_context_token_count"),
        "historical_memory_context_was_truncated": bool(row.get("memory_context_was_truncated")),
    }
    require(set(inference) == INFERENCE_KEYS, "Unexpected inference fields")
    question_type = row.get("question_type")
    require(question_type in CATEGORY and row.get("category") == CATEGORY[question_type], "Invalid scoring category")
    eval_function = row.get("eval_function")
    require(isinstance(eval_function, str) and eval_function, "Missing evaluation function")
    eval_name = eval_function.split("|", 1)[0]
    require(bool(row.get("is_abstention_problem")) == (eval_name == "llm_abstention_checker"), "Abstention scoring metadata mismatch")
    require(item.get("question_type") == question_type and item.get("eval_function") == eval_function, "Question scoring identity mismatch")
    require(item.get("answer") == row.get("answer_gold") and isinstance(row.get("answer_gold"), str), "Reference answer identity mismatch")
    target = {
        "schema_version": VERSION, "case_id": inference["case_id"], "domain": domain,
        "question_id": question_id, "question": question, "answer_gold": row["answer_gold"],
        "question_type": question_type, "category": CATEGORY[question_type],
        "eval_function": eval_function, "eval_name": eval_name,
        "is_abstention_problem": eval_name == "llm_abstention_checker",
    }
    return inference, target, assets


def distribution(values):
    values = sorted(values)
    if not values:
        return {}
    return {"min": values[0], **{f"p{q}": values[max(0, math.ceil(q / 100 * len(values)) - 1)] for q in (50, 90, 95, 99)}, "max": values[-1], "sum": sum(values)}


def prepare(enterprise_run, web_run, output, *, expected_counts=None):
    expected_counts = expected_counts or {"enterprise": 211, "web": 240}
    output = Path(output).resolve()
    require(not output.exists(), "Output already exists; frozen exports are never overwritten")
    roots = {"enterprise": Path(enterprise_run).resolve(), "web": Path(web_run).resolve()}
    fingerprints = {}
    profiles = {}
    for domain, root in roots.items():
        paths = {name: root / name for name in ("prompt_rows.jsonl", "run_args.json")}
        require(all(path.is_file() for path in paths.values()), "Missing native prompt/config file")
        fingerprints[domain] = {name: {"path": str(path), "sha256": file_hash(path)} for name, path in paths.items()}
        args = json.loads(paths["run_args.json"].read_text())
        profiles[domain] = {key: args[key] for key in SAFE_CONFIG_KEYS if key in args}
        profiles[domain]["historical_retrieval_profile"] = (
            "semantic_top10_saved_focused_vision_20260912" if domain == "enterprise"
            else "web_prefilter_top10_20260901"
        )
    inputs, targets, all_assets = [], [], []
    summaries = {}
    seen = set()
    for domain, root in roots.items():
        domain_inputs, domain_targets = [], []
        with (root / "prompt_rows.jsonl").open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                provenance = {
                    "prompt_file_sha256": fingerprints[domain]["prompt_rows.jsonl"]["sha256"],
                    "run_args_sha256": fingerprints[domain]["run_args.json"]["sha256"],
                    "native_line_number": line_number,
                }
                inference, target, assets = export_row(json.loads(line), domain, provenance)
                require(inference["case_id"] not in seen, "Duplicate case identity")
                seen.add(inference["case_id"])
                require(len(inference["haystack_ids"]) == 100, "Expected Small native 100-trajectory haystack")
                inputs.append(inference); targets.append(target); all_assets.extend(assets)
                domain_inputs.append(inference); domain_targets.append(target)
        require(len(domain_inputs) == expected_counts[domain], f"Incomplete {domain} packet coverage")
        summaries[domain] = {
            "input_count": len(domain_inputs),
            "empty_context_count": sum(not x["memory_context"] for x in domain_inputs),
            "query_image_count": sum(x["question_image"] is not None for x in domain_inputs),
            "memory_image_count": sum(x["type"] == "image" for r in domain_inputs for x in r["memory_context"]),
            "historically_truncated_count": sum(x["historical_memory_context_was_truncated"] for x in domain_inputs),
            "unique_haystack_trajectories": len({t for r in domain_inputs for t in r["haystack_ids"]}),
            "source_catalog_entries": sum(len(r["source_catalog"]) for r in domain_inputs),
            "source_kind_counts": dict(Counter(v["source_kind"] for r in domain_inputs for v in r["source_catalog"].values())),
            "question_type_counts": dict(Counter(r["question_type"] for r in domain_targets)),
            "eval_name_counts": dict(Counter(r["eval_name"] for r in domain_targets)),
            "saved_memory_token_distribution": distribution([r["historical_memory_context_token_count"] for r in domain_inputs]),
            "memory_text_character_distribution": distribution([sum(len(v["value"]) for v in r["memory_context"] if v["type"] == "text") for r in domain_inputs]),
            "native_system_prompt_sha256s": sorted({content_hash(r["messages"][0]) for r in domain_inputs}),
        }
    assets_by_hash = {}
    for asset in all_assets:
        sha = asset["sha256"]
        if sha not in assets_by_hash:
            assets_by_hash[sha] = {k: asset[k] for k in ("sha256", "mime_type", "byte_count")}
            assets_by_hash[sha]["occurrences"] = []
        require(assets_by_hash[sha]["byte_count"] == asset["byte_count"], "Image digest metadata mismatch")
        assets_by_hash[sha]["occurrences"].append({k: asset[k] for k in ("case_id", "message_index", "content_index", "role")})
    # Do not accept an export assembled from files that changed while reading.
    for files in fingerprints.values():
        for record in files.values():
            require(file_hash(record["path"]) == record["sha256"], "Native input changed during export")
    text_size = lambda r: sum(len(v["value"]) for v in r["memory_context"] if v["type"] == "text")
    manifest = {
        "schema_version": VERSION, "status": "complete", "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "LongMemEval-V2", "tier": "small", "input_count": len(inputs), "target_count": len(targets),
        "inference_fields": sorted(INFERENCE_KEYS), "native_sources": fingerprints,
        "historical_profiles": profiles, "summary_by_domain": summaries,
        "coordinate_convention": "Zero-based messages[message_index].content[content_index]; all native evidence is in messages[1].",
        "source_catalog_policy": "Only exact native trajectory span headers/goal/action records and state observations; navigation lists and retrieval-agent analysis have no citation IDs.",
        "image_policy": "Original data URLs occur only in messages; memory_context, question_image, source_catalog and asset manifest refer to their digests and native block coordinates. No image removal, resize or recoding.",
        "native_messages_preserved": True, "reference_labels_in_inference": False,
        "freshness": "Previously exposed Small questions and fixed historical per-domain retrieval packets; cross-benchmark final-chain validation, not new data or fresh end-to-end retrieval.",
        "historical_predictions_used": False, "historical_scores_used": False,
        "raw_full_trajectory_corpus_available_locally": False,
        "empty_context_policy": "Retain all 13 native empty-context cases in the 451-question denominator; never exclude by answer correctness.",
        "image_occurrence_count": len(all_assets), "unique_image_count": len(assets_by_hash),
        "assets": [assets_by_hash[k] for k in sorted(assets_by_hash)],
        "smoke_candidates": {
            "largest_text": max(inputs, key=text_size)["case_id"],
            "largest_saved_tokens": max(inputs, key=lambda r: r["historical_memory_context_token_count"])["case_id"],
            "most_images": max(inputs, key=lambda r: sum(v["type"] == "image" for v in r["memory_context"]))["case_id"],
            "query_image": next(r["case_id"] for r in inputs if r["question_image"]),
            "empty_context": next(r["case_id"] for r in inputs if not r["memory_context"]),
        },
        "exporter_sha256": file_hash(__file__),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}_preparing_", dir=output.parent))
    try:
        for filename, records in (("inputs.jsonl", inputs), ("targets.jsonl", targets)):
            with (staging / filename).open("w", encoding="utf-8") as stream:
                for record in records:
                    stream.write(canonical(record) + "\n")
        manifest["inputs_sha256"] = file_hash(staging / "inputs.jsonl")
        manifest["targets_sha256"] = file_hash(staging / "targets.jsonl")
        manifest["case_ids_sha256"] = content_hash([r["case_id"] for r in inputs])
        manifest["manifest_sha256"] = content_hash(manifest)
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        require(not output.exists(), "Output appeared during preparation")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return manifest


def main(argv=None):
    project_root = Path(__file__).resolve().parents[2]
    upstream = project_root / "LongMemEval-V2-upstream-gateway"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enterprise-run", type=Path, default=upstream / "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050")
    parser.add_argument("--web-run", type=Path, default=upstream / "analysis/imported_web_full_v11_128k_c8_20260921/runs/upstream_gateway_web_prefilter_top10_20260901_130444")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/evimem_lmev2_revision_20261112/small451")
    args = parser.parse_args(argv)
    manifest = prepare(args.enterprise_run, args.web_run, args.output)
    print(json.dumps({k: manifest[k] for k in ("status", "input_count", "unique_image_count", "image_occurrence_count", "inputs_sha256", "targets_sha256", "smoke_candidates")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
