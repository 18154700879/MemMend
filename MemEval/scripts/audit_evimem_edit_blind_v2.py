#!/usr/bin/env python3
"""Uniform strict-structured blind audit V2 of all 300 frozen V1 packets.

No command opens targets or scores. Attach copies only the immutable sampling
and input artifacts; V1 judgments, caches, and physical records are never
imported. Native structured output constrains format and mechanical identity
fields; the unchanged V1 validator still checks semantic consistency.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import importlib.util
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
V1_SCRIPT = ROOT / "scripts/audit_evimem_edit_blind.py"
V1_SCRIPT_SHA256 = "00b30825c3d5f80b6610e46a23a1eaad2bf650e6e6b1cc0c56d6216d80d2ff57"
DEFAULT_PROTOCOL = ROOT / "experiments/evimem_blind_structured_v2_protocol_20261111.json"
RUN_STUDY = "source_edit_blind_audit_v2"
STAGE_PREFIX = "BLIND_AUDIT_V2/"


def _load_v1(name: str):
    spec = importlib.util.spec_from_file_location(name, V1_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = _load_v1("_frozen_blind_v1_for_v2")
STUDY = v1.STUDY  # Frozen sampling/order namespace, intentionally still V1.
LETTERS, BASELINE, FACTORIAL_ARMS = v1.LETTERS, v1.BASELINE, v1.FACTORIAL_ARMS
AuditResponseError = v1.AuditResponseError
file_sha, content_hash = v1.file_sha, v1.content_hash
atomic_write_json, read_jsonl = v1.atomic_write_json, v1.read_jsonl
bound_client, make_client = v1.bound_client, v1.make_client
write_physical_usage, usage_for_stages = v1.write_physical_usage, v1.usage_for_stages

# Keep every semantic-rubric sentence verbatim. Only the output-container
# instruction changes, followed by an explicit mechanical-identity clarification.
AUDIT_INSTRUCTIONS = v1.AUDIT_INSTRUCTIONS.replace(
    "Return ONLY one JSON object with exactly the key assessments. Its value is\n"
    "five objects, one per displayed label A-E, each with exactly these keys:",
    "Return ONLY one JSON object with exactly the key assessments. Its value is\n"
    "a JSON object with exactly five required keys A, B, C, D, E. Each key maps\n"
    "to its assessment object, whose label equals that key, with exactly these keys:",
) + """
MECHANICAL IDENTITY RULE: The marked baseline uses preservation baseline and
new_or_changed_claims []. A nonbaseline answer whose text is exactly identical
to the baseline uses preservation yes and new_or_changed_claims []. These are
mechanical identity fields, independent of whether any facts are supported.
They do not imply factual support or sufficiency. Judge factual_support and
answer_sufficiency independently for every answer; uncertain remains allowed.
For other nonbaseline answers preservation is yes, no, or uncertain, never baseline.
Follow the supplied strict JSON schema. The outer shape is
{"assessments":{"A":{...},"B":{...},"C":{...},"D":{...},"E":{...}}}.
"""


def protocol_record(path: Path = DEFAULT_PROTOCOL) -> tuple[dict[str, Any], str]:
    amendment = json.loads(Path(path).read_text(encoding="utf-8"))
    original, original_sha = v1.protocol_record()
    if (
        file_sha(V1_SCRIPT) != V1_SCRIPT_SHA256
        or amendment.get("study") != RUN_STUDY
        or amendment.get("schema_version") != 2
        or amendment.get("design_status")
        != "declared_after_v1_format_failures_before_aggregate_blind_outcomes"
        or amendment.get("source_protocol_sha256") != original_sha
        or amendment.get("source_script_sha256") != V1_SCRIPT_SHA256
        or amendment.get("uniform_rejudge", {}).get("packet_count") != 300
        or amendment.get("uniform_rejudge", {}).get("import_v1_judgments") is not False
        or amendment.get("judge") != {
            "model": "gpt-5.2", "expected_response_model": "gpt-5.2-2025-12-11",
            "reasoning_effort": "none", "temperature": None,
            "max_output_tokens": 4096, "max_schema_retries": 1,
            "response_format": "json_schema", "strict": True,
        }
    ):
        raise ValueError("V2 protocol differs from its declared uniform design")
    result = copy.deepcopy(original)
    result["v2_amendment"] = amendment
    result["judge"].update(amendment["judge"])
    result["judge"]["json_mode"] = False
    return result, file_sha(Path(path))


def render_prompt(packet: dict[str, Any]) -> str:
    original = v1.render_prompt(packet)
    assert original.startswith(v1.AUDIT_INSTRUCTIONS)
    return AUDIT_INSTRUCTIONS + original[len(v1.AUDIT_INSTRUCTIONS):]


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def response_schema(packet: dict[str, Any]) -> dict[str, Any]:
    answers = {row["label"]: row["text"] for row in packet["answers"]}
    baseline = packet["baseline_label"]
    if set(answers) != set(LETTERS) or len(packet["answers"]) != 5 or baseline not in answers:
        raise ValueError("V2 packet does not have exactly A-E and a baseline")

    def claim(novel: bool):
        return _object({
            "text": {"type": "string"},
            "verdict": {"type": "string", "enum": (
                ["supported", "unsupported", "uncertain"] if novel
                else ["unsupported", "uncertain"]
            )},
            "source_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
            "reason": {"type": "string"},
        })

    assessments = {}
    for label in LETTERS:
        is_baseline = label == baseline
        identical = answers[label] == answers[baseline]
        preservation = (["baseline"] if is_baseline else ["yes"] if identical
                        else ["yes", "no", "uncertain"])
        assessments[label] = _object({
            "label": {"type": "string", "enum": [label]},
            "factual_support": {"type": "string", "enum": [
                "supported", "unsupported", "uncertain", "no_factual_claim",
            ]},
            "answer_sufficiency": {"type": "string", "enum": [
                "sufficient", "insufficient", "uncertain",
            ]},
            "preserves_baseline_supported_information": {
                "type": "string", "enum": preservation,
            },
            "missing_required_information": {"type": "string"},
            "unsupported_or_uncertain_claims": {
                "type": "array", "items": claim(False), "maxItems": 80,
            },
            "new_or_changed_claims": {
                "type": "array", "items": claim(True),
                "maxItems": 0 if is_baseline or identical else 80,
            },
        })
    return _object({"assessments": _object(assessments)})


def build_request(packet: dict[str, Any], prompt: str, protocol: dict[str, Any]) -> dict[str, Any]:
    judge = protocol["judge"]
    request = v1.chat_completion_kwargs(
        model=judge["model"], messages=[{"role": "user", "content": prompt}],
        max_output_tokens=judge["max_output_tokens"],
        reasoning_effort=judge["reasoning_effort"],
    )
    request["response_format"] = {
        "type": "json_schema", "json_schema": {
            "name": "blind_assessments_v2", "strict": True, "schema": response_schema(packet),
        },
    }
    return request


def validate_judgment(text: str, packet: dict[str, Any], source_ids: set[str]) -> dict[str, Any]:
    """Normalize container only; never rewrite labels, identities, or verdicts."""
    try:
        value = json.loads(text, object_pairs_hook=v1._json_no_duplicates)
    except (TypeError, json.JSONDecodeError) as exc:
        raise AuditResponseError("judge_response_not_json") from exc
    if not isinstance(value, dict) or set(value) != {"assessments"}:
        raise AuditResponseError("judge_response_needs_assessments_only")
    entries = value["assessments"]
    if not isinstance(entries, dict) or set(entries) != set(LETTERS):
        raise AuditResponseError("v2_requires_assessment_keys_A_E")
    if any(not isinstance(entries[label], dict) or entries[label].get("label") != label
           for label in LETTERS):
        raise AuditResponseError("v2_assessment_key_label_mismatch")
    return v1.validate_judgment(
        json.dumps({"assessments": [entries[label] for label in LETTERS]}), packet, source_ids,
    )


def _identity(source_attachment, output, packets, protocol_sha):
    # Preserve the V1 protocol/sample bindings under their original field names.
    return {
        **source_attachment["identity"], "run_study": RUN_STUDY,
        "v2_protocol_sha256": protocol_sha,
        "v2_script_sha256": file_sha(Path(__file__)),
        "source_attachment_sha256": file_sha(output / "v1_attachment.json"),
        "source_identity_sha256": source_attachment["identity_sha256"],
        "structured_instructions_sha256": content_hash(AUDIT_INSTRUCTIONS),
        "structured_prompts_sha256": content_hash([
            [p["packet_id"], content_hash(render_prompt(p))] for p in packets
        ]),
        "structured_schemas_sha256": content_hash([
            [p["packet_id"], content_hash(response_schema(p))] for p in packets
        ]),
    }


def attach(source: Path, output: Path, protocol_path: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    """Freeze the same sample/evidence/answers/order, without importing outcomes."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("V2 output must be separate from the V1 artifact tree")
    protocol, protocol_sha = protocol_record(protocol_path)
    original, packets, _, _ = v1._load_attachment(source)
    expected = protocol["v2_amendment"]["source_artifacts"]
    for name, digest in expected.items():
        if file_sha(source / name) != digest:
            raise ValueError("V1 source artifact differs from the declared V2 sample")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (output / "attachment.json").exists() and any(
            (output / name).exists()
            for name in ("judge_checkpoints", "request_traces", "logical_traces", "physical_traces")
        ):
            raise ValueError("A fresh V2 attachment cannot import existing judgments or traces")
        for name in expected:
            destination = output / ("v1_attachment.json" if name == "attachment.json" else name)
            payload = (source / name).read_bytes()
            if destination.exists():
                if destination.read_bytes() != payload:
                    raise ValueError("V2 frozen copied artifact changed")
            else:
                destination.write_bytes(payload)
        identity = _identity(original, output, packets, protocol_sha)
        attached = {
            "schema_version": 2, "identity": identity, "identity_sha256": content_hash(identity),
            "status": "attached_no_model_calls", "main_questions": 250,
            "reverse_order_questions": 50, "packet_count": 300,
            "audit_type": "blinded_language_model_not_human", "uniform_rejudge": True,
            "imported_v1_judgments": 0,
        }
        path = output / "attachment.json"
        if path.exists() and json.loads(path.read_text()) != attached:
            raise ValueError("Existing V2 attachment differs from its frozen identity")
        if not path.exists():
            atomic_write_json(path, attached)
    _load_attachment(output, protocol_path)
    return {"status": attached["status"], "packet_count": 300,
            "attachment_sha256": file_sha(path), "identity_sha256": attached["identity_sha256"]}


def _load_attachment(output: Path, protocol_path: Path = DEFAULT_PROTOCOL):
    output = Path(output)
    protocol, protocol_sha = protocol_record(protocol_path)
    expected = protocol["v2_amendment"]["source_artifacts"]
    for name, digest in expected.items():
        local = "v1_attachment.json" if name == "attachment.json" else name
        if file_sha(output / local) != digest:
            raise ValueError("V2 sample or packet differs from the original frozen artifact")
    original = json.loads((output / "v1_attachment.json").read_text())
    if original.get("identity_sha256") != content_hash(original.get("identity")):
        raise ValueError("V2 original attachment identity changed")
    packets = read_jsonl(output / "blind_packets.jsonl")
    mappings = read_jsonl(output / "private_mapping.jsonl")
    if len(packets) != 300 or len(mappings) != 300:
        raise ValueError("V2 requires all original 300 packets")
    by_packet = {m["packet_id"]: m for m in mappings}
    if len(by_packet) != 300 or len({p["packet_id"] for p in packets}) != 300:
        raise ValueError("V2 packet identities are not unique")
    for packet in packets:
        mapping = by_packet[packet["packet_id"]]
        if (mapping["packet_sha256"] != content_hash(packet)
                or mapping["original_prompt_sha256"] != content_hash(v1.render_prompt(packet))):
            raise ValueError("V2 packet has lost its original mapping or prompt binding")
    attachment = json.loads((output / "attachment.json").read_text())
    identity = _identity(original, output, packets, protocol_sha)
    if (attachment.get("schema_version") != 2 or attachment.get("identity") != identity
            or attachment.get("identity_sha256") != content_hash(identity)
            or attachment.get("packet_count") != 300
            or attachment.get("uniform_rejudge") is not True
            or attachment.get("imported_v1_judgments") != 0):
        raise ValueError("V2 attachment, implementation, protocol, or structured prompts changed")
    return attachment, packets, by_packet, protocol


def _load_frozen_sample(data, output, protocol_path=DEFAULT_PROTOCOL):
    protocol_record(protocol_path)
    return v1._load_frozen_sample(data, output, v1.DEFAULT_PROTOCOL)


def _checked_cached_judge_text(output, attachment, packet, stage, prompt, protocol):
    """Bind exact strict request, cached response, logical trace, and physical origin."""
    judge, packet_id = protocol["judge"], packet["packet_id"]
    identity_sha = attachment["identity_sha256"]
    metadata = {"question_id": packet_id, "case_id": packet_id, "stage": stage,
                "expected_response_model": judge["expected_response_model"]}
    request = build_request(packet, prompt, protocol)
    request_sha = content_hash([identity_sha, request])
    cache_key = content_hash([request_sha, metadata])
    with gzip.open(Path(output) / "request_traces" / f"{cache_key}.json.gz", "rt") as stream:
        cached = json.load(stream)
    logical = json.loads((Path(output) / "logical_traces" / content_hash(packet_id)
                          / content_hash(stage) / f"{cache_key}.json").read_text())
    response = cached.get("response")
    if (cached.get("schema_version") != 1 or cached.get("status") != "complete"
            or cached.get("identity_sha256") != identity_sha
            or cached.get("request_sha256") != request_sha
            or cached.get("cache_key_sha256") != cache_key
            or cached.get("metadata") != metadata or cached.get("request") != request
            or not isinstance(response, dict)
            or cached.get("response_sha256") != content_hash(response)):
        raise ValueError("V2 cache differs from its exact strict request")
    common = {"status": "complete", "identity_sha256": identity_sha, "metadata": metadata,
              "model": judge["model"], "cache_key_sha256": cache_key,
              "request_sha256": request_sha, "response_sha256": cached["response_sha256"]}
    if (any(logical.get(k) != val for k, val in common.items())
            or logical.get("record_sha256") != content_hash({
                k: val for k, val in logical.items() if k != "record_sha256"
            }) or not isinstance(logical.get("source_physical_attempt_id"), str)):
        raise ValueError("V2 logical trace differs from its cache")
    physical = json.loads((Path(output) / "physical_traces" / content_hash(packet_id)
                           / content_hash(stage)
                           / f"{logical['source_physical_attempt_id']}.json").read_text())
    physical_expected = {
        **common, "attempt_id": logical["source_physical_attempt_id"],
        "response_model": judge["expected_response_model"],
        "reasoning_effort": judge["reasoning_effort"],
        "max_output_tokens": judge["max_output_tokens"],
        "usage": logical.get("usage"), "elapsed_seconds": logical.get("elapsed_seconds"),
    }
    if (any(physical.get(k) != val for k, val in physical_expected.items())
            or physical.get("record_sha256") != content_hash({
                k: val for k, val in physical.items() if k != "record_sha256"
            })):
        raise ValueError("V2 physical origin differs from cached response")
    choices = response.get("choices")
    if (response.get("model") != judge["expected_response_model"]
            or not isinstance(choices, list) or len(choices) != 1
            or not isinstance(choices[0], dict) or choices[0].get("finish_reason") != "stop"
            or not isinstance(choices[0].get("message"), dict)
            or choices[0]["message"].get("refusal")
            or not isinstance(choices[0]["message"].get("content"), str)):
        raise ValueError("V2 response is incomplete, refused, or from the wrong snapshot")
    return choices[0]["message"]["content"]


def _checked_judge_checkpoint_transport(saved, packet, mapping, attachment, protocol, output):
    attempt = saved.get("schema_attempt")
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("V2 checkpoint has invalid schema attempt")
    original = render_prompt(packet)
    prompt = original
    if attempt == 2:
        first = _checked_cached_judge_text(
            output, attachment, packet, STAGE_PREFIX + "attempt_1", original, protocol,
        )
        try:
            validate_judgment(first, packet, set(mapping["source_ids"]))
        except AuditResponseError as exc:
            prompt = v1._retry_prompt(original, str(exc))
        else:
            raise ValueError("V2 repeated a valid first judgment")
    text = _checked_cached_judge_text(
        output, attachment, packet, STAGE_PREFIX + f"attempt_{attempt}", prompt, protocol,
    )
    if (saved.get("prompt_sha256") != content_hash(prompt)
            or saved.get("response_sha256") != content_hash(text)
            or saved.get("response_schema_sha256") != content_hash(response_schema(packet))
            or saved.get("judgment") != validate_judgment(
                text, packet, set(mapping["source_ids"]))):
        raise ValueError("V2 checkpoint differs from its structured request or raw response")


def _checked_saved(saved, packet, mapping, attachment, protocol, output):
    if (saved.get("schema_version") != 2 or saved.get("study") != RUN_STUDY
            or saved.get("status") != "complete"
            or saved.get("audit_identity_sha256") != attachment["identity_sha256"]
            or saved.get("packet_id") != packet["packet_id"]
            or saved.get("packet_sha256") != content_hash(packet)
            or saved.get("mapping_sha256") != content_hash(mapping)
            or saved.get("judgment_sha256") != content_hash(saved.get("judgment"))):
        raise ValueError("V2 checkpoint identity or content changed; V1 pooling is prohibited")
    v1.validate_judgment(json.dumps(saved["judgment"]), packet, set(mapping["source_ids"]))
    _checked_judge_checkpoint_transport(saved, packet, mapping, attachment, protocol, output)


def _judge_one(packet, mapping, attachment, protocol, output, base_client):
    packet_id = packet["packet_id"]
    path = Path(output) / "judge_checkpoints" / f"{packet_id}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        _checked_saved(saved, packet, mapping, attachment, protocol, output)
        return saved
    judge, original, errors = protocol["judge"], render_prompt(packet), []
    for attempt in range(judge["max_schema_retries"] + 1):
        prompt = v1._retry_prompt(original, errors[-1]) if attempt else original
        stage = STAGE_PREFIX + f"attempt_{attempt + 1}"
        client = bound_client(
            base_client, output, attachment["identity_sha256"], packet_id, stage,
            judge["model"], judge["reasoning_effort"], judge["max_output_tokens"],
            response_model=judge["expected_response_model"],
        )
        response = client.chat.completions.create(**build_request(packet, prompt, protocol))
        try:
            text = v1._response_text(response)
            if getattr(response.choices[0].message, "refusal", None):
                raise AuditResponseError("v2_model_refusal")
            judgment = validate_judgment(text, packet, set(mapping["source_ids"]))
        except AuditResponseError as exc:
            errors.append(str(exc))
            continue
        saved = {
            "schema_version": 2, "study": RUN_STUDY, "status": "complete",
            "audit_identity_sha256": attachment["identity_sha256"], "packet_id": packet_id,
            "packet_sha256": content_hash(packet), "mapping_sha256": content_hash(mapping),
            "prompt_sha256": content_hash(prompt), "response_sha256": content_hash(text),
            "response_schema_sha256": content_hash(response_schema(packet)),
            "schema_attempt": attempt + 1, "judgment": judgment,
            "judgment_sha256": content_hash(judgment),
            "usage": usage_for_stages(output, packet_id, STAGE_PREFIX),
            "audit_type": "blinded_language_model_not_human",
        }
        _checked_saved(saved, packet, mapping, attachment, protocol, output)
        atomic_write_json(path, saved)
        return saved
    raise AuditResponseError("v2_schema_retry_exhausted:" + ",".join(errors))


def _checked_judge_results(output, attachment, packets, mappings, protocol):
    complete, missing = {}, []
    for packet in packets:
        packet_id = packet["packet_id"]
        path = Path(output) / "judge_checkpoints" / f"{packet_id}.json"
        if not path.exists():
            missing.append(packet_id)
            continue
        saved = json.loads(path.read_text())
        _checked_saved(saved, packet, mappings[packet_id], attachment, protocol, output)
        complete[packet_id] = saved
    return complete, missing


def run_judge(output, protocol_path=DEFAULT_PROTOCOL, *, workers=4,
              requests_per_minute=30, bootstrap_gateway=False):
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 to 16")
    if (type(requests_per_minute) not in (int, float)
            or not math.isfinite(requests_per_minute) or requests_per_minute <= 0):
        raise ValueError("requests_per_minute must be finite and positive")
    output = Path(output)
    attachment, packets, mappings, protocol = _load_attachment(output, protocol_path)
    with (output / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Validate every existing checkpoint before credentials or new requests.
        complete, pending = _checked_judge_results(output, attachment, packets, mappings, protocol)
        if pending and bootstrap_gateway:
            from evimem_gateway_runtime import bootstrap
            bootstrap()
        base = (make_client("evaluator", protocol["judge"]["model"], requests_per_minute)
                if pending else None)
        errors = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_judge_one, packet, mappings[packet["packet_id"]], attachment,
                            protocol, output, base): packet["packet_id"]
                for packet in packets if packet["packet_id"] not in complete
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    errors.append({"packet_id": futures[future], "error_type": type(exc).__name__})
        physical = write_physical_usage(output)
        complete, pending = _checked_judge_results(output, attachment, packets, mappings, protocol)
        progress = {
            "schema_version": 2, "study": RUN_STUDY,
            "status": "complete" if not pending and not errors else "pending",
            "audit_type": "blinded_language_model_not_human",
            "attachment_sha256": file_sha(output / "attachment.json"),
            "completed_packets": len(complete), "total_packets": 300,
            "error_types": sorted({e["error_type"] for e in errors}),
            "failed_packet_ids": sorted(e["packet_id"] for e in errors),
            "physical_calls": physical["calls"], "uniform_rejudge": True,
        }
        atomic_write_json(output / "judge_progress.json", progress)
    return progress


def synthetic_smoke_packet():
    packet = {
        "baseline_label": "A", "question": "What color is the square?",
        "records": "[Source session=session_1]\n[turn=0] Alice: The square is red.",
        "answers": [{"label": label, "text": text} for label, text in zip(
            LETTERS, ["Red", "Red", "Blue", "The square is red.", "None"], strict=True,
        )],
    }
    packet["packet_id"] = content_hash([RUN_STUDY, "synthetic_smoke", packet])
    mapping = {"packet_id": packet["packet_id"], "source_ids": ["session_1:turn=0"],
               "scope": "synthetic_nonstudy_packet"}
    return packet, mapping


def smoke(output, protocol_path=DEFAULT_PROTOCOL, *, bootstrap_gateway=False):
    """One synthetic packet, independently bound and fully physically accounted."""
    output = Path(output)
    protocol, protocol_sha = protocol_record(protocol_path)
    packet, mapping = synthetic_smoke_packet()
    identity = {
        "study": RUN_STUDY, "scope": "synthetic_native_schema_smoke_not_study",
        "v2_protocol_sha256": protocol_sha, "v2_script_sha256": file_sha(Path(__file__)),
        "packet_sha256": content_hash(packet), "mapping_sha256": content_hash(mapping),
        "prompt_sha256": content_hash(render_prompt(packet)),
        "response_schema_sha256": content_hash(response_schema(packet)),
    }
    attachment = {"identity": identity, "identity_sha256": content_hash(identity)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "attachment.json").exists():
            raise ValueError("Synthetic smoke cannot use a study output directory")
        manifest = output / "smoke_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != attachment:
            raise ValueError("Existing smoke identity or implementation changed")
        if not manifest.exists():
            if any((output / name).exists() for name in (
                "judge_checkpoints", "request_traces", "logical_traces", "physical_traces",
            )):
                raise ValueError("Synthetic smoke cannot import old judgments or traces")
            atomic_write_json(manifest, attachment)
        checkpoint = output / "judge_checkpoints" / f"{packet['packet_id']}.json"
        if checkpoint.exists():
            _checked_saved(json.loads(checkpoint.read_text()), packet, mapping,
                           attachment, protocol, output)
            base = None
        else:
            if bootstrap_gateway:
                from evimem_gateway_runtime import bootstrap
                bootstrap()
            base = make_client("evaluator", protocol["judge"]["model"], 30)
        try:
            _judge_one(packet, mapping, attachment, protocol, output, base)
        finally:
            write_physical_usage(output)
        result = {"status": "complete", "scope": identity["scope"],
                  "smoke_manifest_sha256": file_sha(manifest),
                  "identity_sha256": attachment["identity_sha256"],
                  "response_schema_sha256": identity["response_schema_sha256"],
                  "physical_calls": write_physical_usage(output)["calls"]}
        atomic_write_json(output / "smoke_result.json", result)
    return result


def summarize(output: Path, protocol_path: Path = DEFAULT_PROTOCOL):
    # Private module instance: reuse the exact frozen metric implementation,
    # replacing only input/checkpoint validation. The V1 module stays untouched.
    engine = _load_v1("_frozen_blind_v1_metrics_for_v2")
    engine._load_attachment = _load_attachment
    engine._checked_judge_results = _checked_judge_results
    result = engine.summarize(output, protocol_path)
    result.update(schema_version=2, study=RUN_STUDY, uniform_rejudge=True,
                  imported_v1_judgments=0)
    atomic_write_json(Path(output) / "audit_summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("attach", "smoke", "judge", "summarize"):
        command = sub.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
        if name == "attach":
            command.add_argument("--source", type=Path, required=True)
        if name == "judge":
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--rpm", type=float, default=30)
        if name in {"judge", "smoke"}:
            command.add_argument("--bootstrap-gateway", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "attach":
        result = attach(args.source, args.output, args.protocol)
    elif args.command == "smoke":
        result = smoke(args.output, args.protocol, bootstrap_gateway=args.bootstrap_gateway)
    elif args.command == "judge":
        result = run_judge(args.output, args.protocol, workers=args.workers,
                           requests_per_minute=args.rpm, bootstrap_gateway=args.bootstrap_gateway)
    else:
        result = summarize(args.output, args.protocol)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 2 if result["status"] == "pending" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}))
        raise SystemExit(1) from None
