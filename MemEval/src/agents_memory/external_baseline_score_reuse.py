"""Read-only, label-side reuse of certified exact-match Judge values.

Usage (only AFTER the external Reader has produced its answer)::

    cache = load_audited_score_cache()
    hit = cache.lookup(case_id=case_id, question=question, target=target,
                       answer=answer, protocol=judge_protocol())
    if hit is not None:
        value = hit["value"]          # score_answer's unchanged return schema
        provenance = hit["provenance"]
    else:
        value = score_answer(...)    # caller owns its new Judge call/checkpoint

``target`` is the COMPLETE original target row, including case_id, native_id,
category, and reference. Exact text is intentional: no strip, normalization,
cross-case matching, or reference-only matching. Imports are independent values
with provenance, never copied run-bound checkpoints. The module makes no model
requests and writes no files. Historical logical usage is preserved separately
from zero new physical cost. Identical reused judgments are not independent
Judge replications.

Recommended primary analysis: all 1,986 matched questions, conversation-macro
F1; also report question-mean Relevant, Complete, Accurate and their mean.
Compare arms within the same question and bootstrap original conversations
as clusters, retaining all questions per selected cluster. There are only ten
clusters, so uncertainty is substantial. Category/empty-reference strata are
diagnostics; do not select the primary subset after seeing scores. Native,
source-expanded, and edited arms need identical initial answers and declared
source access for the relevant paired comparison. Frozen extraction and new
ingestion are separately labeled. API failures remain incomplete observations,
not synthetic zero judgments or silently deleted cases.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

from agents_memory import evaluation, evimem_validation_scoring
from agents_memory.checkpoint import content_hash

ROOT = Path(__file__).resolve().parents[2]
AUDITED_RUN = ROOT / "data/evimem_direct_runs/sol_20261109_locomo1986/evaluation"
AUDITED_DATA = ROOT / "data/evimem_direct_validation_20261109/locomo_full1986"
AUDITED_RUN_ID = "3a0c24519fced387decaa4b6182dab10f927490a910a4309a9f393fede3e8180"
PINNED_RUN_FILES = {
    "manifest.json": "7a581b718859909ec157ef371eb821206b1505d05de5130fb13923e1a9edcef8",
    "results.jsonl": "4355f0965257b52e8b73647758abd66a547220d659c5962b0638ca9ab579f77e",
    "scores.jsonl": "e19165f84652de3c7460311f34615f92a8fd5be3f0e8aa462680be692e2f95cb",
}
PINNED_DATA_FILES = {
    "inputs.jsonl": "8e76d0819431c87419e6e56e222d9570a1967970c07b6fb83f536f4c3fd37b5a",
    "targets.jsonl": "0d0cb67d2dea14d128af6ee0c2d9bbd2ed0fdf1ee1cb414168ce90b00df96421",
}
PINNED_SCORING_FILES = {
    "src/agents_memory/evaluation.py": "58bd6b6d5314bb3e51feafe913056273996210c2b7c4e8e5c7c36b309519e8b5",
    "src/agents_memory/evimem_validation_scoring.py": "0f59a757502b425145fb63e914febd1851f5bc9ee820533bb3a71057e89d6b35",
    "src/agents_memory/gateway.py": "f052cc8611f5399420a69a20bddd6dc5c497a603d0e64685e8d89438f14c06a4",
    "src/agents_memory/checkpoint.py": "7a77e073a3d8397082bec05c6eba7c970e961a2b7f753b1f55b4187aca7ef92a",
}


class ScoreReuseError(ValueError):
    """Historical evidence failed verification; do not use its metric value."""


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path, expected):
    if _file_hash(path) != expected:
        raise ScoreReuseError(f"Audited file checksum mismatch: {Path(path).name}")


def _jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            yield json.loads(line)


def _read(path):
    return json.loads(Path(path).read_text())


def _sealed(path):
    row = _read(path)
    digest = row.pop("record_sha256", None)
    if digest != content_hash(row):
        raise ScoreReuseError("Historical transport trace integrity mismatch")
    return row


def judge_protocol(*, benchmark="locomo", judge_model="gpt-5.2",
                   judge_response_model="gpt-5.2-2025-12-11",
                   reasoning_effort="none", max_output_tokens=512):
    """The complete cache-visible scoring contract; different contracts miss.

    This importer certifies only the audited LoCoMo protocol. Additional model
    sampling settings or scoring changes must produce a different mapping and
    cannot reuse the old entries.
    """
    return {
        "schema_version": 1, "benchmark": benchmark,
        "judge_model": judge_model, "judge_response_model": judge_response_model,
        "reasoning_effort": reasoning_effort, "max_output_tokens": max_output_tokens,
        "prompt_template_sha256": hashlib.sha256(evaluation.JUDGE_PROMPT.encode()).hexdigest(),
        "response_format": {"type": "json_object"},
        "sampling_options": "no temperature, seed, top_p, or other sampling overrides",
        "output_rule": "strict JSON with three binary dimensions",
        "empty_reference_rule": "evaluation._is_refusal shortcut",
        "f1_definition": "evaluation.compute_f1 word-set F1",
        "scoring_source_sha256": {name: _file_hash(ROOT / name) for name in PINNED_SCORING_FILES},
    }


def reuse_key(*, case_id, question, target, answer, protocol):
    """Hash the complete comparison identity without normalizing any content."""
    if not isinstance(case_id, str) or not case_id or not isinstance(question, str) or not question:
        raise ValueError("case_id and question must be nonempty strings")
    if not isinstance(answer, str) or not isinstance(target, dict) or target.get("case_id") != case_id:
        raise ValueError("Answer must be a string and complete target must match case_id")
    return content_hash({
        "case_id": case_id, "question": question, "target": target,
        "answer": answer, "protocol": protocol,
    })


class _OfflineClient:
    def __init__(self, response=None, expected_request=None):
        self.response = response
        self.expected_request = expected_request
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        if self.expected_request is not None and request != self.expected_request:
            raise ScoreReuseError("Reconstructed Judge request differs from historical wire request")
        payload = self.response or {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "relevant": 0, "complete": 0, "accurate": 0, "explanation": "offline protocol capture",
            })}}],
        }
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=c.get("finish_reason"),
            message=SimpleNamespace(content=c.get("message", {}).get("content")),
        ) for c in payload.get("choices", [])])


def _score_offline(case_id, question, target, answer, client, protocol):
    return evimem_validation_scoring.score_answer(
        question, target["reference"], answer,
        benchmark=protocol["benchmark"], category=target["category"],
        native_id=target["native_id"], client=client,
        model=protocol["judge_model"], max_output_tokens=protocol["max_output_tokens"],
    )


def verify_score_entry(*, run_dir, run_identity_sha256, case_id, question, target,
                       answer, protocol):
    """Verify one checkpoint and its exact wire response; returns a portable hit.

    This low-level helper does not certify an arbitrary run manifest. Production
    callers should use load_audited_score_cache(), which verifies the pinned
    input/result/score manifests before invoking this helper.
    """
    run_dir = Path(run_dir)
    if protocol != judge_protocol() or protocol["scoring_source_sha256"] != PINNED_SCORING_FILES:
        raise ScoreReuseError("Scoring protocol/source differs from the audited Judge")
    key = content_hash([case_id, question, target, answer, protocol["judge_model"], protocol["benchmark"]])
    path = run_dir / "score_checkpoints" / f"{key}.json"
    checkpoint = _read(path)
    value = checkpoint.get("value")
    if (checkpoint.get("run_sha256") != run_identity_sha256
            or checkpoint.get("key") != key
            or checkpoint.get("value_sha256") != content_hash(value)):
        raise ScoreReuseError("Historical score checkpoint identity/content mismatch")
    capture = _OfflineClient()
    expected = _score_offline(case_id, question, target, answer, capture, protocol)
    if not isinstance(value, dict) or value.get("protocol") != expected["protocol"]:
        raise ScoreReuseError("Historical scoring rubric/settings mismatch")
    provenance = {
        "kind": "exact_previous_judgment", "source_run": str(run_dir.resolve()),
        "source_run_identity_sha256": run_identity_sha256,
        "source_score_key": key, "source_score_checkpoint": str(path.resolve()),
        "source_score_checkpoint_sha256": _file_hash(path),
        "source_value_sha256": checkpoint["value_sha256"],
        "new_physical_calls": 0, "new_physical_input_tokens": 0,
        "new_physical_output_tokens": 0,
    }
    if not capture.requests:
        if value != expected:
            raise ScoreReuseError("Historical refusal-shortcut score differs from native rule")
        provenance.update(
            score_origin="deterministic_empty_reference_refusal_shortcut",
            observed_judge_response_model=None,
            historical_logical_usage={"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                      "reasoning_tokens": 0, "elapsed_seconds": 0.0, "usage_complete": True},
        )
    else:
        if len(capture.requests) != 1:
            raise ScoreReuseError("Audited scorer must produce exactly one Judge request")
        request = capture.requests[0]
        stage = "JUDGE/" + key
        metadata = {"question_id": case_id, "case_id": case_id, "stage": stage,
                    "expected_response_model": protocol["judge_response_model"]}
        request_sha = content_hash([run_identity_sha256, request])
        cache_key = content_hash([request_sha, metadata])
        request_path = run_dir / "request_traces" / f"{cache_key}.json.gz"
        with gzip.open(request_path, "rt") as handle:
            saved = json.load(handle)
        if (saved.get("schema_version") != 1 or saved.get("status") != "complete"
                or saved.get("identity_sha256") != run_identity_sha256
                or saved.get("request_sha256") != request_sha
                or saved.get("cache_key_sha256") != cache_key
                or saved.get("metadata") != metadata or saved.get("request") != request
                or saved.get("response_sha256") != content_hash(saved.get("response"))):
            raise ScoreReuseError("Historical Judge request/response envelope mismatch")
        response = saved["response"]
        if response.get("model") != protocol["judge_response_model"]:
            raise ScoreReuseError("Historical Judge response snapshot mismatch")
        replay = _OfflineClient(response, request)
        if _score_offline(case_id, question, target, answer, replay, protocol) != value:
            raise ScoreReuseError("Historical score does not match its actual Judge response")
        logical_path = run_dir / "logical_traces" / content_hash(case_id) / content_hash(stage) / f"{cache_key}.json"
        logical = _sealed(logical_path)
        shared = {
            "schema_version": 1, "status": "complete", "identity_sha256": run_identity_sha256,
            "cache_key_sha256": cache_key, "request_sha256": request_sha,
            "response_sha256": saved["response_sha256"], "metadata": metadata,
            "model": protocol["judge_model"],
        }
        if any(logical.get(k) != v for k, v in shared.items()):
            raise ScoreReuseError("Historical logical usage belongs to a different Judge request")
        physical_id = logical.get("source_physical_attempt_id")
        if not isinstance(physical_id, str) or not physical_id.isalnum():
            raise ScoreReuseError("Historical Judge logical trace has no valid physical origin")
        physical_path = run_dir / "physical_traces" / content_hash(case_id) / content_hash(stage) / f"{physical_id}.json"
        physical = _sealed(physical_path)
        if (any(physical.get(k) != v for k, v in shared.items())
                or physical.get("attempt_id") != physical_id
                or physical.get("response_model") != protocol["judge_response_model"]
                or physical.get("reasoning_effort") != protocol["reasoning_effort"]
                or physical.get("max_output_tokens") != protocol["max_output_tokens"]
                or physical.get("usage") != logical.get("usage")
                or physical.get("elapsed_seconds") != logical.get("elapsed_seconds")):
            raise ScoreReuseError("Historical Judge physical provenance/settings mismatch")
        provenance.update(
            score_origin="verified_historical_judge_response",
            observed_judge_response_model=response["model"],
            source_request_cache=str(request_path.resolve()),
            source_request_cache_sha256=_file_hash(request_path),
            source_request_sha256=request_sha, source_response_sha256=saved["response_sha256"],
            source_logical_trace=str(logical_path.resolve()), source_logical_trace_sha256=_file_hash(logical_path),
            source_physical_trace=str(physical_path.resolve()), source_physical_trace_sha256=_file_hash(physical_path),
            historical_logical_usage={"calls": 1, **logical["usage"], "elapsed_seconds": logical["elapsed_seconds"]},
        )
    return {
        "reuse_key": reuse_key(case_id=case_id, question=question, target=target, answer=answer, protocol=protocol),
        "value": copy.deepcopy(value), "provenance": provenance,
    }


class ScoreReuseIndex:
    def __init__(self, entries, protocol, summary):
        self._entries = copy.deepcopy(entries)
        self.protocol = copy.deepcopy(protocol)
        self.summary = copy.deepcopy(summary)

    def __len__(self):
        return len(self._entries)

    def lookup(self, *, case_id, question, target, answer, protocol):
        """Return an independent value/provenance pair, or None on any mismatch."""
        if protocol != self.protocol:
            return None
        key = reuse_key(case_id=case_id, question=question, target=target, answer=answer, protocol=protocol)
        return copy.deepcopy(self._entries.get(key))


def load_audited_score_cache(run_dir=AUDITED_RUN, data_dir=AUDITED_DATA):
    """Fully verify the frozen 17,874 rows/4,158 unique scores; never write/cache.

    Relocated byte-identical copies are accepted. Other historical runs require
    their own explicit audit and are not silently trusted by this entrypoint.
    """
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    for name, digest in PINNED_RUN_FILES.items():
        _verify_file(run_dir / name, digest)
    for name, digest in PINNED_DATA_FILES.items():
        _verify_file(data_dir / name, digest)
    for name, digest in PINNED_SCORING_FILES.items():
        _verify_file(ROOT / name, digest)
    manifest = _read(run_dir / "manifest.json")
    identity = manifest["identity"]
    if (manifest.get("identity_sha256") != AUDITED_RUN_ID
            or content_hash(identity) != AUDITED_RUN_ID or manifest.get("status") != "judged"):
        raise ScoreReuseError("Audited run identity/status mismatch")
    protocol = judge_protocol()
    if (identity["judge_model"] != protocol["judge_model"]
            or identity["judge_response_model"] != protocol["judge_response_model"]
            or identity["protocol"]["judge_reasoning_effort"] != protocol["reasoning_effort"]
            or identity["protocol"]["judge_max_output_tokens"] != protocol["max_output_tokens"]):
        raise ScoreReuseError("Audited manifest Judge protocol mismatch")
    inputs = {row["case_id"]: {k: row[k] for k in ("case_id", "question", "group_id")} for row in _jsonl(data_dir / "inputs.jsonl")}
    targets = {row["case_id"]: row for row in _jsonl(data_dir / "targets.jsonl")}
    if len(inputs) != 1986 or set(inputs) != set(targets) or set(inputs) != set(identity["case_ids"]):
        raise ScoreReuseError("Audited scoring cohort mismatch")
    entries, old_keys, row_count = {}, {}, 0
    for result, score in zip_longest(_jsonl(run_dir / "results.jsonl"), _jsonl(run_dir / "scores.jsonl")):
        if result is None or score is None:
            raise ScoreReuseError("Audited result/score counts differ")
        cid = result["case_id"]
        answer = result["answer"]
        if (result["status"] not in {"ok", "budget_exhausted"} or score["status"] != "ok"
                or any(result[k] != score[k] for k in ("case_id", "arm", "budget_calls", "answer_sha256"))
                or result["answer_sha256"] != content_hash(answer)
                or result["group_id"] != inputs[cid]["group_id"]):
            raise ScoreReuseError("Audited result/score identity or answer mismatch")
        args = {"case_id": cid, "question": inputs[cid]["question"], "target": targets[cid], "answer": answer, "protocol": protocol}
        key = reuse_key(**args)
        if key not in entries:
            entry = verify_score_entry(run_dir=run_dir, run_identity_sha256=AUDITED_RUN_ID, **args)
            entry["provenance"].update(source_arms=[], source_group_id=inputs[cid]["group_id"])
            entries[key] = entry
            old_keys[entry["provenance"]["source_score_key"]] = key
        entry = entries[key]
        if any(score.get(k) != value for k, value in entry["value"].items()):
            raise ScoreReuseError("Audited score row differs from its verified checkpoint")
        entry["provenance"]["source_arms"].append({"arm": result["arm"], "budget_calls": result["budget_calls"]})
        row_count += 1
    if row_count != 17874 or len(entries) != 4158 or len(old_keys) != len(entries):
        raise ScoreReuseError("Audited score row/unique-key coverage mismatch")
    summary = {
        "status": "verified", "source_run_identity_sha256": AUDITED_RUN_ID,
        "source_rows": row_count, "unique_scores": len(entries), "cases": len(inputs),
        "groups": len({row["group_id"] for row in inputs.values()}),
        "judge_calls": sum(e["value"]["protocol"]["judge_called"] for e in entries.values()),
        "refusal_shortcuts": sum(not e["value"]["protocol"]["judge_called"] for e in entries.values()),
        "new_model_calls": 0,
    }
    return ScoreReuseIndex(entries, protocol, summary)
