#!/usr/bin/env python3
# ruff: noqa: E402
"""Independent native-answer EDIT follow-up; the 20261114 campaign stays read-only.

prepare freezes design without model calls. run requires the preceding complete
campaign, binds sanitized native inputs, and never reads target contents. score
and analyze require complete generation. All commands are resumable and locked.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import json
import os
import queue
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_external_baselines_20261114 as analysis
import notify_external_baselines_completion_20261114 as completion
import run_external_baselines_20261114 as old

from agents_memory.checkpoint import content_hash
from agents_memory.external_baseline_score_reuse import judge_protocol
from agents_memory.external_baseline_transport import ExternalGatewayError, SharedGateway
from agents_memory.native_editor_20261115 import (
    ARMS,
    StageIncomplete,
    policy_manifest,
    run_native_edit_arms,
)

SYSTEMS = old.SYSTEMS
DEFAULT_RUN = ROOT / "data/native_editor_runs/sol_20261115_locomo1986"
DEFAULT_SOURCE = old.DEFAULT_RUN
DESIGN = ROOT / "experiments/native_editor_design_20261115.json"
EXPECTED = 1986
EXPECTED_CONVERSATIONS = 10
EXPECTED_BINDINGS = EXPECTED * len(SYSTEMS) * len(ARMS)
CONTRASTS = (
    ("native", "native_selective_patch"),
    ("native", "native_ungated_patch"),
    ("native", "native_selective_rewrite"),
    ("native_ungated_patch", "native_selective_patch"),
    ("native_selective_rewrite", "native_selective_patch"),
)
READ = old.sealed_read
WRITE = old.sealed_write
SHA = old.file_sha
NOW = old.now
EMIT = old.emit
CONSECUTIVE_FAILURE_LIMIT = 3


class TransientStageFailure(StageIncomplete):
    """Exhausted retryable transport attempts, safe to leave missing and resume."""


def is_transient(exc):
    return (
        isinstance(exc, (TransientStageFailure, TimeoutError, ConnectionError))
        or isinstance(exc, ExternalGatewayError)
        and exc.retryable
    )


def process_sequence(items, operation, stop, on_error, *, recoverable=is_transient):
    """Fixed operational bound; unrelated to scores or generated answer quality."""
    consecutive = 0
    for item in items:
        if stop.is_set():
            return
        try:
            operation(item)
            consecutive = 0
        except Exception as exc:
            transient = recoverable(exc)
            consecutive += 1
            if not transient or consecutive >= CONSECUTIVE_FAILURE_LIMIT:
                stop.set()  # Publish before logging, so peers stop taking new work.
            on_error(item, exc, transient, consecutive)
            if stop.is_set():
                return


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def source_files():
    result = old.source_files()
    extra = [
        Path(__file__),
        DESIGN,
        ROOT / "src/agents_memory/native_editor_20261115.py",
        ROOT / "src/agents_memory/evimem_source_edit_factorial.py",
        ROOT / "src/agents_memory/gateway.py",
        ROOT / "src/agents_memory/cross_model_transport.py",
        ROOT / "src/agents_memory/evimem_validation_transport.py",
        ROOT / "scripts/evimem_gateway_runtime.py",
        Path(analysis.__file__),
        Path(completion.__file__),
        ROOT / "scripts/external_baselines_campaign_20261114.py",
    ]
    result.update({str(p.relative_to(ROOT)): SHA(p) for p in extra})
    return result


def _validate_cohort(protocol):
    rows = protocol["case_manifest"]
    if (
        len(rows) != EXPECTED
        or len({x["case_id"] for x in rows}) != EXPECTED
        or len({x["conversation_id"] for x in rows}) != EXPECTED_CONVERSATIONS
        or protocol["systems"] != list(SYSTEMS)
    ):
        raise ValueError("Native follow-up requires the exact complete 3-system/1986 cohort")
    for row in rows:
        if set(row) != {"case_id", "conversation_id", "group_id", "question"}:
            raise ValueError("Case manifest contains undeclared inference fields")
        for key in ("case_id", "conversation_id"):
            if not isinstance(row[key], str) or Path(row[key]).name != row[key]:
                raise ValueError("Case IDs must be safe path components")


def prepare(run, source=DEFAULT_SOURCE):
    run, source = Path(run).resolve(), Path(source).resolve()
    if run == source or source in run.parents or run in source.parents:
        raise ValueError("Follow-up output must be independent of the source campaign")
    with locked(run / ".lifecycle.lock"):
        if (run / "protocol.json").exists():
            protocol = load_protocol(run)
            if protocol["source_run"] != str(source):
                raise ValueError("Prepared run binds another source campaign")
            return {"prepared": True, "run_dir": str(run), "already_prepared": True}
        base = old.load_protocol(source)
        _validate_cohort(base)
        design = json.loads(DESIGN.read_text())
        protocol = {
            "version": 1,
            "study": "native_editor_20261115",
            "created_at": NOW(),
            "run_dir": str(run),
            "source_run": str(source),
            "source_protocol_sha256": SHA(source / "protocol.json"),
            "case_manifest": copy.deepcopy(base["case_manifest"]),
            "systems": list(SYSTEMS),
            "arms": list(ARMS),
            "transport": copy.deepcopy(base["transport"]),
            "target_path": str(old.TARGETS.resolve()),
            "target_sha256": base["target_sha256"],
            "input_sha256": base["input_sha256"],
            "conversation_sha256": copy.deepcopy(base["conversation_sha256"]),
            "code_sha256": source_files(),
            "design": design,
            "policy": policy_manifest(),
            "judge_protocol": judge_protocol(),
        }
        WRITE(run / "protocol.json", protocol)
    return {
        "prepared": True,
        "run_dir": str(run),
        "planned_cases": EXPECTED,
        "planned_bindings": EXPECTED_BINDINGS,
        "model_calls": 0,
    }


def load_protocol(run):
    protocol = READ(Path(run) / "protocol.json")
    _validate_cohort(protocol)
    if (
        protocol["run_dir"] != str(Path(run).resolve())
        or protocol["arms"] != list(ARMS)
        or protocol["code_sha256"] != source_files()
        or protocol["policy"] != policy_manifest()
        or protocol["design"] != json.loads(DESIGN.read_text())
        or protocol["judge_protocol"] != judge_protocol()
        or SHA(Path(protocol["source_run"]) / "protocol.json") != protocol["source_protocol_sha256"]
    ):
        raise ValueError("Frozen native-study source/design/protocol changed")
    return protocol


def require_base_complete(protocol):
    source = Path(protocol["source_run"])
    with completion.campaign_snapshot(source):
        evidence = completion.completion_evidence(source)
        if evidence is None:
            raise StageIncomplete("Existing campaign generation/Judge/analysis is not complete")
    return evidence


def _native_input(item, system, state, records, view):
    """Explicit allowlist: never copy source_reader or any score/target field."""
    if (
        state.get("status") != "complete"
        or state.get("system") != system
        or any(state.get(k) != v for k, v in item.items())
        or set(state.get("answers", {})) != set(old.ARMS)
    ):
        raise ValueError("Source native case does not bind the complete original case")
    native = state["answers"]["native"]["answer"]
    ids = state["original_source_ids"]
    if (
        not isinstance(native, str)
        or not native.strip()
        or not isinstance(ids, list)
        or any(not isinstance(x, str) for x in ids)
        or len(ids) != len(set(ids))
        or not set(ids) <= {r["source_id"] for r in records}
    ):
        raise ValueError("Native answer or source ancestry is malformed")
    restricted = old.restrict_sources(view, records, set(ids))
    evidence = restricted._serialize_raw_sessions(
        sorted(restricted.raw_sessions.values(), key=lambda s: s.session_index)
    )
    expanded = state["expanded_evidence"]
    if expanded != {
        "sha256": content_hash(evidence),
        "characters": len(evidence),
        "original_records": len(ids),
    }:
        raise ValueError("Native original lineage does not reproduce the frozen source pool")
    return {
        **item,
        "system": system,
        "native_answer": native,
        "native_answer_sha256": content_hash(native),
        "original_source_ids": list(ids),
        "evidence_sha256": content_hash(evidence),
        "evidence_characters": len(evidence),
    }


def bind_inputs(run, protocol):
    """Snapshot inference-only native inputs, only after preceding experiment completes."""
    evidence = require_base_complete(protocol)
    source, manifest = Path(protocol["source_run"]), protocol["case_manifest"]
    if (run / "binding.json").exists():
        binding = READ(run / "binding.json")
        if (
            binding["protocol_sha256"] != SHA(run / "protocol.json")
            or binding["base_completion"]["case_files_sha256"] != evidence["case_files_sha256"]
            or binding["base_completion"]["analysis_sha256"] != evidence["analysis_sha256"]
        ):
            raise ValueError("Previously bound source campaign changed")
        verify_binding(run, protocol)
        return binding
    by_conv = defaultdict(list)
    for item in manifest:
        by_conv[item["conversation_id"]].append(item)
    hashes = {}
    for cid, items in by_conv.items():
        original = READ(source / "inputs" / f"{cid}.json")
        conv = original["conversation"]
        if content_hash(conv) != protocol["conversation_sha256"][cid]:
            raise ValueError("Original conversation binding changed")
        # Source file has conversation only; strip unexpected top-level metadata.
        dest = run / "inputs" / f"{cid}.json"
        payload = {"conversation_id": cid, "conversation": conv}
        immutable_write(dest, payload)
        hashes[str(dest.relative_to(run))] = SHA(dest)
        view, records = old.build_system(conv, old.BEHAVIOR), old.records_from_conversation(conv)
        for system in SYSTEMS:
            for item in items:
                path = source / "cases" / system / f"{item['case_id']}.json"
                state = READ(path)
                payload = _native_input(item, system, state, records, view)
                payload.update(
                    source_case_path=str(path),
                    source_case_sha256=SHA(path),
                    source_protocol_sha256=protocol["source_protocol_sha256"],
                )
                dest = run / "native_inputs" / system / f"{item['case_id']}.json"
                immutable_write(dest, payload)
                hashes[str(dest.relative_to(run))] = SHA(dest)
    binding = {
        "version": 1,
        "created_at": NOW(),
        "protocol_sha256": SHA(run / "protocol.json"),
        "base_completion": evidence,
        "files": hashes,
        "native_cases": EXPECTED * 3,
        "data_boundary": "Only question/native answer/raw lineage records enter generation",
    }
    immutable_write(run / "binding.json", binding)
    return binding


def immutable_write(path, value):
    if path.exists():
        if READ(path) != value:
            raise ValueError("Refusing to overwrite a different immutable checkpoint")
    else:
        WRITE(path, value)


def verify_binding(run, protocol):
    binding = READ(run / "binding.json")
    expected = {f"inputs/{cid}.json" for cid in protocol["conversation_sha256"]}
    expected |= {
        f"native_inputs/{s}/{x['case_id']}.json" for s in SYSTEMS for x in protocol["case_manifest"]
    }
    if (
        binding["protocol_sha256"] != SHA(run / "protocol.json")
        or set(binding["files"]) != expected
        or binding["native_cases"] != EXPECTED * 3
    ):
        raise ValueError("Native binding manifest is incomplete")
    for relative, digest in binding["files"].items():
        if SHA(run / relative) != digest:
            raise ValueError("Frozen native input changed")
    return binding


def _view(run, protocol, cid):
    value = READ(run / "inputs" / f"{cid}.json")
    if (
        value["conversation_id"] != cid
        or content_hash(value["conversation"]) != protocol["conversation_sha256"][cid]
    ):
        raise ValueError("Frozen source conversation changed")
    return (
        old.build_system(value["conversation"], old.BEHAVIOR),
        old.records_from_conversation(value["conversation"]),
    )


def _load_input(run, item, system, original, records):
    path = run / "native_inputs" / system / f"{item['case_id']}.json"
    row = READ(path)
    if (
        any(row[k] != v for k, v in item.items())
        or row["system"] != system
        or row["native_answer_sha256"] != content_hash(row["native_answer"])
    ):
        raise ValueError("Native inference checkpoint identity mismatch")
    view = old.restrict_sources(original, records, set(row["original_source_ids"]))
    evidence = view._serialize_raw_sessions(
        sorted(view.raw_sessions.values(), key=lambda s: s.session_index)
    )
    if (
        content_hash(evidence) != row["evidence_sha256"]
        or len(evidence) != row["evidence_characters"]
    ):
        raise ValueError("Original source pool changed")
    return row, view


def stage_store(run, system, case_id, *, readonly=False):
    def store(name, identity, work):
        key = content_hash(identity)
        path = run / "stages" / system / case_id / f"{key}.json"
        if path.exists():
            saved = READ(path)
            if saved["identity"] != identity or saved["stage"] != name:
                raise ValueError("Stage checkpoint identity mismatch")
            return saved["value"]
        if readonly:
            raise ValueError("Completed arm is missing its stage checkpoint")
        result = work()
        if result["diagnostics"].get("status") in {"request_error", "budget_exhausted"}:
            WRITE(
                run / "failures" / system / case_id / f"stage_{time.time_ns()}.json",
                {"created_at": NOW(), "stage": name, "identity": identity, "value": result},
            )
            raise StageIncomplete("Editor request/budget failed; checkpoint remains incomplete")
        immutable_write(path, {"identity": identity, "stage": name, "value": result})
        return result

    return store


def _forbidden_client(stage):
    raise ValueError("Read-only verification cannot issue a model call")


def compute_case(run, protocol, system, item, original, records, gateway=None):
    row, view = _load_input(run, item, system, original, records)
    readonly = gateway is None
    clients, failures = {}, []

    def factory(stage):
        if stage not in clients:
            client = gateway.bound_client(item["case_id"], stage)

            def create(**kwargs):
                try:
                    return client.chat.completions.create(**kwargs)
                except Exception as exc:
                    failures.append(exc)
                    raise

            clients[stage] = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            )
        return clients[stage]

    try:
        result = run_native_edit_arms(
            view,
            item["question"],
            row["native_answer"],
            _forbidden_client if readonly else factory,
            protocol["transport"]["reader_model"],
            old.BEHAVIOR,
            stage_store=stage_store(run, system, item["case_id"], readonly=readonly),
        )
    except StageIncomplete:
        if failures:
            fatal = next((exc for exc in failures if not is_transient(exc)), None)
            if fatal is not None:
                raise fatal
            raise TransientStageFailure(
                "Retryable transport failure left this case incomplete"
            ) from None
        raise  # Budget exhaustion or unclassified editor failures fail closed.
    answers = {}
    for arm, value in result.items():
        ids = [
            f"bound/{item['case_id']}/{record['stage']}/call_0001"
            for diag in value["diagnostics"]["stage_diagnostics"].values()
            for record in diag["request_records"]
        ]
        answers[arm] = {"answer": value["answer"], "generation": value, "request_ids": ids}
    return {
        **item,
        "system": system,
        "status": "complete",
        "answers": answers,
        "native_input_sha256": SHA(run / "native_inputs" / system / f"{item['case_id']}.json"),
        "protocol_sha256": SHA(run / "protocol.json"),
        "native_answer_sha256": row["native_answer_sha256"],
        "evidence_sha256": row["evidence_sha256"],
    }


def run_generation(run, workers=6):
    protocol = load_protocol(run)
    bind_inputs(run, protocol)
    from evimem_gateway_runtime import bootstrap

    bootstrap()
    shared = SharedGateway(run / "transport", protocol["transport"])
    groups = defaultdict(list)
    for item in protocol["case_manifest"]:
        groups[item["conversation_id"]].append(item)
    stop = threading.Event()
    fatal_errors = []

    def group(system, cid, items):
        if stop.is_set():
            return
        try:
            original, records = _view(run, protocol, cid)
            gateway = shared.scoped(system, cid)
        except Exception:
            stop.set()
            raise

        def work(item):
            dest = run / "cases" / system / f"{item['case_id']}.json"
            value = compute_case(
                run, protocol, system, item, original, records, None if dest.exists() else gateway
            )
            immutable_write(dest, value)
            EMIT(status="complete", system=system, case_id=item["case_id"])

        def failed(item, exc, transient, consecutive):
            if not transient:
                fatal_errors.append(type(exc).__name__)
            WRITE(
                run / "failures" / system / item["case_id"] / f"case_{time.time_ns()}.json",
                {
                    "created_at": NOW(),
                    "error_type": type(exc).__name__,
                    "case_id": item["case_id"],
                    "transient": transient,
                    "consecutive_failures": consecutive,
                    "stop_new_work": stop.is_set(),
                },
            )
            EMIT(
                status="case_incomplete",
                system=system,
                case_id=item["case_id"],
                error_type=type(exc).__name__,
                stop_new_work=stop.is_set(),
            )

        process_sequence(items, work, stop, failed)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(group, s, cid, items) for s in SYSTEMS for cid, items in groups.items()
            ]
            for future in as_completed(futures):
                future.result()
    finally:
        WRITE(run / "usage.json", shared.usage_summary())
        shared.close()
    result = status(run)
    result["errors"].extend({"type": name, "stage": "generation_fatal"} for name in fatal_errors)
    result["operational_stop"] = stop.is_set()
    return result


def _read_gzip(path):
    with gzip.open(path, "rt") as handle:
        value = json.load(handle)
    digest = value.pop("record_sha256", None)
    if digest != content_hash(value):
        raise ValueError("Request envelope integrity failure")
    return value


def _offline_gateway(protocol):
    # The two pure helper methods require only protocol; no directory/client/auth I/O.
    gateway = object.__new__(SharedGateway)
    gateway.protocol = protocol
    return gateway


def read_wire_response(directory, transport, scope, request_id, request, *, role):
    """Verify current cache generation, exact wire payload, physical origin and snapshot."""
    slot = directory / "requests" / content_hash(scope) / content_hash(request_id)
    state = READ(slot / "state.json")
    identity = content_hash(transport)
    if (
        state["scope"] != scope
        or state["request_id"] != request_id
        or state["identity_sha256"] != identity
    ):
        raise ValueError("Transport request slot identity mismatch")
    paths = list((slot / f"generation_{state['generation']:04d}").glob("*.json.gz"))
    matches = []
    for path in paths:
        value = _read_gzip(path)
        if value.get("request") == request:
            matches.append((path, value))
    if len(matches) != 1:
        raise ValueError("Reuse needs exactly one current exact wire request")
    path, saved = matches[0]
    meta = saved["metadata"]
    logical_key = content_hash([identity, "completion", request, meta, state["generation"]])
    if (
        saved["identity_sha256"] != identity
        or saved["status"] != "complete"
        or saved["logical_key"] != logical_key
        or path.name != logical_key + ".json.gz"
        or saved["generation"] != state["generation"]
        or any(meta.get(k) != v for k, v in scope.items())
        or meta["request_id"] != request_id
        or saved["response_sha256"] != content_hash(saved["response"])
    ):
        raise ValueError("Transport response envelope mismatch")
    physical_path = directory / "physical_traces" / f"{saved['source_physical_attempt_id']}.json"
    physical = READ(physical_path)
    if (
        physical["metadata"] != meta
        or physical["status"] != "complete"
        or physical["attempt_id"] != saved["source_physical_attempt_id"]
        or physical["logical_key"] != logical_key
        or physical["request_sha256"] != content_hash(request)
        or physical["response_sha256"] != saved["response_sha256"]
        or physical["usage"] != saved["usage"]
        or physical["response_model"] != saved["response"]["model"]
    ):
        raise ValueError("Transport physical response provenance mismatch")
    response = _offline_gateway(transport)._validate("completion", saved["response"], request, role)
    return response, {
        "request_cache": str(path),
        "request_cache_sha256": SHA(path),
        "physical_trace": str(physical_path),
        "physical_trace_sha256": SHA(physical_path),
        "request_sha256": content_hash(request),
        "response_sha256": saved["response_sha256"],
    }


def score_identity(item, target, answer, protocol):
    return {
        "case_id": item["case_id"],
        "question": item["question"],
        "target": target,
        "answer": answer,
        "protocol": protocol["judge_protocol"],
    }


def _score(identity, client):
    from agents_memory.evimem_validation_scoring import score_answer

    target, p = identity["target"], identity["protocol"]
    return score_answer(
        identity["question"],
        target["reference"],
        identity["answer"],
        benchmark="locomo",
        category=target["category"],
        native_id=target["native_id"],
        client=client,
        model=p["judge_model"],
        max_output_tokens=512,
    )


def verify_local_judge(directory, protocol, identity, saved, cid):
    ids = saved["provenance"].get("request_ids", [])
    origins, calls = [], []

    def create(**kwargs):
        request, role = _offline_gateway(protocol["transport"])._completion_request(
            kwargs, "judge", 512
        )
        if len(ids) != 1 or calls:
            raise ValueError("Judge provenance does not have exactly one logical request")
        response, origin = read_wire_response(
            directory / "transport",
            protocol["transport"],
            {"system": "judge", "conversation_id": cid},
            ids[0],
            request,
            role=role,
        )
        calls.append(request)
        origins.append(origin)
        return response

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    replay = _score(identity, client)
    if replay != saved["score"] or (not calls and ids):
        raise ValueError("Score differs from its actual Judge response or refusal shortcut")
    return origins


class SourceScores:
    def __init__(self, protocol):
        self.protocol = protocol
        self.source = Path(protocol["source_run"])
        self.historical = None
        self.lock = threading.Lock()

    def lookup(self, identity, cid):
        key = content_hash([identity["case_id"], identity["answer"]])
        path = self.source / "score_cache" / f"{key}.json"
        if not path.exists():
            return None
        saved = READ(path)
        if saved.get("identity") != identity:
            return None  # No normalization, case-only or answer-only score reuse.
        kind = saved.get("provenance", {}).get("kind")
        if kind == "new_judge":
            origins = verify_local_judge(self.source, self.protocol, identity, saved, cid)
        elif kind == "exact_previous_judgment":
            with self.lock:
                if self.historical is None:
                    from agents_memory.external_baseline_score_reuse import load_audited_score_cache

                    self.historical = load_audited_score_cache()
            hit = self.historical.lookup(**identity)
            if (
                hit is None
                or hit["value"] != saved["score"]
                or hit["provenance"] != saved["provenance"]
            ):
                raise ValueError("Source score historical evidence mismatch")
            origins = [copy.deepcopy(hit["provenance"])]
        else:
            raise ValueError("Uncertified score provenance cannot be imported")
        return {
            "identity": identity,
            "score": saved["score"],
            "provenance": {
                "kind": "exact_completed_external_score",
                "source_score": str(path),
                "source_score_sha256": SHA(path),
                "source_identity_sha256": content_hash(identity),
                "source_provenance": copy.deepcopy(saved["provenance"]),
                "verified_origins": origins,
                "new_physical_calls": 0,
                "new_physical_input_tokens": 0,
                "new_physical_output_tokens": 0,
            },
        }


def load_targets(protocol):
    path = Path(protocol["target_path"])
    if SHA(path) != protocol["target_sha256"]:
        raise ValueError("Frozen scoring targets changed")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    targets = {x["case_id"]: x for x in rows}
    if len(rows) != EXPECTED or set(targets) != {x["case_id"] for x in protocol["case_manifest"]}:
        raise ValueError("Scoring target cohort changed")
    return targets


def answer_rows(run, protocol):
    for system in SYSTEMS:
        for item in protocol["case_manifest"]:
            case = READ(run / "cases" / system / f"{item['case_id']}.json")
            for arm in ARMS:
                answer = case["answers"][arm]["answer"]
                yield (
                    {
                        "system": system,
                        "case_id": item["case_id"],
                        "conversation_id": item["conversation_id"],
                        "arm": arm,
                        "answer": answer,
                        "answer_sha256": content_hash(answer),
                    },
                    item,
                )


def score_run(run, workers=6):
    protocol = load_protocol(run)
    current = status(run)
    if current["errors"] or not current["generation_complete"]:
        raise StageIncomplete("All native editor arms must complete before scoring")
    require_base_complete(protocol)
    targets = load_targets(protocol)
    source = SourceScores(protocol)
    rows, unique = [], {}
    for row, item in answer_rows(run, protocol):
        identity = score_identity(item, targets[item["case_id"]], row["answer"], protocol)
        key = content_hash(identity)
        rows.append({**row, "score_key": key})
        unique[key] = (identity, item["conversation_id"])
    from evimem_gateway_runtime import bootstrap

    from agents_memory.evimem_validation_scoring import JudgeResponseError

    bootstrap()
    shared = SharedGateway(run / "transport", protocol["transport"])

    def work(key, identity, cid):
        path = run / "score_cache" / f"{key}.json"
        if path.exists():
            value = READ(path)
            if value["identity"] != identity:
                raise ValueError("Score checkpoint identity mismatch")
            return value
        value = source.lookup(identity, cid)
        if value is None:
            gw = shared.scoped("judge", cid)
            for attempt in range(3):
                client = gw.bound_client(
                    identity["case_id"], f"judge/{key}", role="judge", max_output_tokens=512
                )
                try:
                    scored = _score(identity, client)
                    break
                except JudgeResponseError:
                    WRITE(
                        run / "failures" / "judge" / f"{key}_{time.time_ns()}.json",
                        {
                            "created_at": NOW(),
                            "key": key,
                            "attempt": attempt,
                            "error_type": "JudgeResponseError",
                            "request_ids": client.request_ids,
                        },
                    )
                    if client.request_ids:
                        gw.invalidate(client.request_ids)
                    if attempt == 2:
                        raise TransientStageFailure(
                            "Judge response schema attempts exhausted"
                        ) from None
            value = {
                "identity": identity,
                "score": scored,
                "provenance": {
                    "kind": "new_judge",
                    "request_ids": client.request_ids,
                    "snapshot": protocol["transport"]["judge_response_model"],
                },
            }
        immutable_write(path, value)
        return value

    results, stop, fatal_errors = {}, threading.Event(), []
    jobs = queue.Queue()
    for key, args in unique.items():
        jobs.put((key, args))

    def pending():
        while not stop.is_set():
            try:
                yield jobs.get_nowait()
            except queue.Empty:
                return

    def worker():
        def perform(item):
            key, args = item
            results[key] = work(key, *args)

        def failed(item, exc, transient, consecutive):
            key = item[0]
            if not transient:
                fatal_errors.append(type(exc).__name__)
            WRITE(
                run / "failures" / "judge" / f"{key}_{time.time_ns()}.json",
                {
                    "created_at": NOW(),
                    "key": key,
                    "error_type": type(exc).__name__,
                    "transient": transient,
                    "consecutive_failures": consecutive,
                    "stop_new_work": stop.is_set(),
                },
            )
            EMIT(
                status="score_incomplete",
                key=key,
                error_type=type(exc).__name__,
                stop_new_work=stop.is_set(),
            )

        process_sequence(
            pending(),
            perform,
            stop,
            failed,
            recoverable=is_transient,
        )

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker) for _ in range(workers)]
            for future in as_completed(futures):
                future.result()
        exported = [
            {
                **row,
                "score": results[row["score_key"]]["score"],
                "provenance": results[row["score_key"]]["provenance"],
            }
            for row in rows
            if row["score_key"] in results
        ]
        # Preserve every export snapshot; scores.jsonl is only the derived current index.
        export = run / "score_exports" / f"{time.time_ns()}.json"
        WRITE(export, {"rows": exported, "protocol_sha256": SHA(run / "protocol.json")})
        text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in exported)
        atomic_text(run / "scores.jsonl", text)
    finally:
        WRITE(run / "usage.json", shared.usage_summary())
        shared.close()
    result = status(run)
    result["errors"].extend({"type": name, "stage": "scoring_fatal"} for name in fatal_errors)
    result["operational_stop"] = stop.is_set()
    return result


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _verify_scores(run, protocol):
    targets, indexed, seen, cache = load_targets(protocol), {}, set(), {}
    for row, item in answer_rows(run, protocol):
        identity = score_identity(item, targets[item["case_id"]], row["answer"], protocol)
        key = content_hash(identity)
        indexed[(row["system"], row["case_id"], row["arm"])] = (row, identity, key)
    source = SourceScores(protocol)
    for line in (run / "scores.jsonl").read_text().splitlines():
        row = json.loads(line)
        binding = (row["system"], row["case_id"], row["arm"])
        if binding not in indexed or binding in seen:
            raise ValueError("Orphan/duplicate score binding")
        expected, identity, key = indexed[binding]
        if any(row.get(k) != v for k, v in expected.items()) or row["score_key"] != key:
            raise ValueError("Score export answer/identity mismatch")
        if key not in cache:
            saved = READ(run / "score_cache" / f"{key}.json")
            if saved["identity"] != identity:
                raise ValueError("Score cache binds another target/prompt/answer")
            if saved["provenance"]["kind"] == "new_judge":
                verify_local_judge(run, protocol, identity, saved, row["conversation_id"])
            elif saved["provenance"]["kind"] == "exact_completed_external_score":
                if source.lookup(identity, row["conversation_id"]) != saved:
                    raise ValueError("Imported exact score provenance changed")
            else:
                raise ValueError("Unknown scoring provenance")
            analysis.score_metrics(saved["score"], protocol)
            cache[key] = saved
        if row["score"] != cache[key]["score"] or row["provenance"] != cache[key]["provenance"]:
            raise ValueError("Score export is stale relative to checkpoint")
        seen.add(binding)
    return len(seen), content_hash(
        sorted((key, SHA(run / "score_cache" / f"{key}.json")) for key in cache)
    )


def status(run):
    """Read-only strict completion evidence for the queue; never initializes transport."""
    run = Path(run).resolve()
    result = {
        "prepared": False,
        "generation_complete": False,
        "scoring_complete": False,
        "analysis_complete": False,
        "run_dir": str(run),
        "counts": {},
        "errors": [],
    }
    if not (run / "protocol.json").exists():
        return result
    try:
        protocol = load_protocol(run)
        result["prepared"] = True
        result["protocol_sha256"] = SHA(run / "protocol.json")
        if not (run / "binding.json").exists():
            return result
        verify_binding(run, protocol)
        result["binding_sha256"] = SHA(run / "binding.json")
        views, hashes = {}, []
        for system in SYSTEMS:
            count = 0
            expected_paths = {
                run / "cases" / system / f"{x['case_id']}.json" for x in protocol["case_manifest"]
            }
            if set((run / "cases" / system).glob("*.json")) - expected_paths:
                raise ValueError("Generated cases outside fixed cohort")
            for item in protocol["case_manifest"]:
                path = run / "cases" / system / f"{item['case_id']}.json"
                if not path.exists():
                    continue
                cid = item["conversation_id"]
                if cid not in views:
                    views[cid] = _view(run, protocol, cid)
                expected = compute_case(run, protocol, system, item, *views[cid])
                if READ(path) != expected:
                    raise ValueError("Completed case differs from exact stage replay")
                count += 1
                hashes.append([str(path.relative_to(run)), SHA(path)])
            result["counts"][system] = {
                "complete": count,
                "expected": EXPECTED,
                "arms": dict.fromkeys(ARMS, count),
            }
        result["generation_complete"] = all(
            x["complete"] == EXPECTED for x in result["counts"].values()
        )
        result["case_files_sha256"] = content_hash(sorted(hashes))
        if not result["generation_complete"] or not (run / "scores.jsonl").exists():
            return result
        n_scores, cache_hash = _verify_scores(run, protocol)
        result.update(
            scored_bindings=n_scores,
            expected_bindings=EXPECTED_BINDINGS,
            scoring_complete=n_scores == EXPECTED_BINDINGS,
            scores_sha256=SHA(run / "scores.jsonl"),
            score_cache_sha256=cache_hash,
        )
        if result["scoring_complete"] and (run / "analysis/summary.json").exists():
            summary = READ(run / "analysis/summary.json")
            expected_binding = {
                k: result[k]
                for k in (
                    "protocol_sha256",
                    "binding_sha256",
                    "case_files_sha256",
                    "scores_sha256",
                    "score_cache_sha256",
                )
            }
            report = run / "analysis/SUMMARY.md"
            if (
                summary["status"] != "complete"
                or summary["input_binding"] != expected_binding
                or summary["run_dir"] != str(run)
                or summary["report_sha256"] != SHA(report)
                or set(summary["systems"]) != set(SYSTEMS)
            ):
                raise ValueError(
                    "Analysis does not bind the complete current generation and scores"
                )
            upstream = READ(run / "analysis/native_upstream_evidence.json")
            if summary["native_upstream_costs"]["evidence_sha256"] != SHA(
                run / "analysis/native_upstream_evidence.json"
            ):
                raise ValueError("Native upstream cost evidence index changed")
            for path, digest in upstream["source_files"].items():
                if SHA(Path(path)) != digest:
                    raise ValueError("Frozen native upstream cost evidence changed")
            result["analysis_complete"] = True
            result["analysis_sha256"] = SHA(run / "analysis/summary.json")
    except Exception as exc:
        # Fail closed and emit no raw exception body (may originate in SDK/helpers).
        result["errors"].append({"type": type(exc).__name__})
        result["analysis_complete"] = False
    return result


def native_upstream_costs(run, protocol):
    """Original native costs only; never charge source_reader or DIRECT editor stages."""
    source = Path(protocol["source_run"])
    base_analysis = source / "analysis/summary.json"
    summary = analysis.read_json(base_analysis)
    binding = READ(run / "binding.json")
    if SHA(base_analysis) != binding["base_completion"]["analysis_sha256"]:
        raise ValueError("Base analysis changed before native cost attribution")
    directory = source / "transport"
    manifest = READ(directory / "transport_manifest.json")
    if manifest["protocol"] != protocol["transport"]:
        raise ValueError("Native upstream transport protocol differs")
    paths = {
        str(base_analysis): SHA(base_analysis),
        str(directory / "transport_manifest.json"): SHA(directory / "transport_manifest.json"),
    }
    groups = defaultdict(lambda: {"physical": [], "logical": []})
    selected = {"physical": [], "logical": []}
    for kind in selected:
        for path in sorted((directory / f"{kind}_traces").glob("*.json")):
            row = READ(path)
            system, stage = row["metadata"]["system"], row["metadata"]["stage"]
            if system not in SYSTEMS or not stage.startswith(system + "/"):
                continue
            phase = "ingestion" if "/ingest" in stage or "/build" in stage else "native_qa"
            groups[system, phase][kind].append(row)
            selected[kind].append(row)
            paths[str(path)] = SHA(path)
    generations = {}

    def invalidated(row):
        meta = row["metadata"]
        scope = {key: meta[key] for key in ("system", "conversation_id")}
        path = (
            directory
            / "requests"
            / content_hash(scope)
            / content_hash(meta["request_id"])
            / "state.json"
        )
        if path not in generations:
            generations[path] = READ(path)["generation"]
            paths[str(path)] = SHA(path)
        return row["generation"] < generations[path]

    def totals(physical, logical):
        unique = {x["logical_key"]: x for x in logical if x["status"] == "complete"}
        return {
            "physical": analysis._totals(physical),
            "logical_invocations": analysis._totals(logical),
            "logical_unique_successes": analysis._totals(
                [x for x in unique.values() if not invalidated(x)]
            ),
            "logical_invalidated_successes": analysis._totals(
                [x for x in unique.values() if invalidated(x)]
            ),
            "cache_hits": sum(x.get("cache_hit", False) for x in logical),
        }

    data = {
        s: {phase: totals(**groups[s, phase]) for phase in ("ingestion", "native_qa")}
        for s in SYSTEMS
    }
    all_totals = totals(**selected)
    original_reference = copy.deepcopy(summary["frozen_propmem_ingestion"])
    if original_reference.get("status") != "recorded_cache_cost":
        raise ValueError("Frozen PropMem historical cost attribution is missing")
    # Retain the native-input request-ID index so an auditor can join a question
    # to its original native retrieval/answer calls without inspecting editor arms.
    requests = []
    for system in SYSTEMS:
        for item in protocol["case_manifest"]:
            path = source / "cases" / system / f"{item['case_id']}.json"
            row = READ(path)
            paths[str(path)] = SHA(path)
            requests.append(
                {
                    "system": system,
                    "case_id": item["case_id"],
                    "conversation_id": item["conversation_id"],
                    "request_ids": row["answers"]["native"]["request_ids"],
                }
            )
    evidence = {
        "source_run": str(source),
        "source_files": paths,
        "native_case_request_ids": requests,
        "selection": "metadata.system is a declared native system AND "
        "stage starts with that system + '/'",
        "phase_rule": "ingestion if stage contains /ingest or /build; otherwise native_qa",
        "excluded": ["source_reader", "DIRECT editor stages", "all Judge stages"],
        "scope": "All actual native-adapter transport attempts in the original campaign, "
        "including failures and abandoned/invalidated generations",
    }
    evidence_path = run / "analysis/native_upstream_evidence.json"
    immutable_write(evidence_path, evidence)
    return {
        "source_run": str(source),
        "status": "verified_native_adapter_attribution",
        "by_system": data,
        "total_observed_native": all_totals,
        "frozen_propmem_ingestion": original_reference,
        "evidence_sha256": SHA(evidence_path),
        "scope": "Original ingestion/retrieval/Reader cost is retained, "
        "not zeroed by answer reuse. "
        "These old-campaign costs are separate from new incremental editor/Judge costs. "
        "PropMem additionally used frozen GPT-4.1-mini extraction and cached embeddings; "
        "historical extraction audit is separate and historical embedding/failed-attempt "
        "usage is not certified. Do not sum per-arm allocated or replay costs "
        "as new physical usage.",
    }


def analyze_run(run):
    protocol = load_protocol(run)
    verified = status(run)
    if verified["errors"] or not verified["scoring_complete"]:
        raise StageIncomplete("Complete exact score bindings are required for final analysis")
    rows = [json.loads(x) for x in (run / "scores.jsonl").read_text().splitlines()]
    values = defaultdict(dict)
    for row in rows:
        values[row["system"], row["arm"]][row["case_id"]] = {
            "conversation_id": row["conversation_id"],
            "metrics": analysis.score_metrics(row["score"], protocol),
        }
    systems = {}
    lines = [
        "# Native-answer editor transfer, 2026-11-15",
        "",
        "Complete fixed cohort: three systems × 1,986 questions × four arms.",
        "Candidate and previous are each system's exact saved native answer. "
        "All editors use its same original lineage pool. No SC, PG, AR, retrieval "
        "or verifier calls.",
        "",
        "| System | Arm | F1 (%) | Judge (%) | Changed | Logical EDIT calls |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        arms, contrast, counts = {}, {}, {a: Counter() for a in ARMS}
        for item in protocol["case_manifest"]:
            case = READ(run / "cases" / system / f"{item['case_id']}.json")
            for arm in ARMS:
                answer = case["answers"][arm]
                diag = answer["generation"]["diagnostics"]
                counts[arm]["changed"] += answer["answer"] != case["answers"]["native"]["answer"]
                counts[arm]["logical_calls"] += diag["logical_calls"]
                for stage in diag["stage_diagnostics"].values():
                    counts[arm]["status/" + stage["status"]] += 1
        for arm in ARMS:
            metrics = analysis.summarize_metrics(values[system, arm])
            arms[arm] = {"n": EXPECTED, "metrics": metrics, "editing": dict(counts[arm])}
            lines.append(
                f"| {system} | {arm} | {metrics['f1']['value_percent']:.3f} | "
                f"{metrics['judge_mean']['value_percent']:.3f} | "
                f"{counts[arm]['changed']} | {counts[arm]['logical_calls']} |"
            )
        for left, right in CONTRASTS:
            key = right + "_minus_" + left
            contrast[key] = analysis.paired_metrics(
                values[system, left], values[system, right], draws=50000, seed=20261115
            )
        systems[system] = {"arms": arms, "contrasts": contrast}
    lines += [
        "",
        "F1 is the equal mean of 10 conversation means; Judge is the question mean "
        "of three binary dimensions. All five prespecified contrasts per system follow. "
        "Intervals are marginal paired-conversation 95% percentile intervals "
        "(50,000 draws, seed 20261115); they exclude model rerun variability "
        "and multiplicity adjustment.",
        "",
        "| System | Contrast | Δ F1 pp [95% CI] | Δ Judge pp [95% CI] |",
        "|---|---|---|---|",
    ]
    for system, data in systems.items():
        for key, contrast in data["contrasts"].items():

            def fmt(metric):
                r = contrast["metrics"][metric]
                return f"{r['delta_pp']:+.3f} [{r['ci95_pp'][0]:+.3f}, {r['ci95_pp'][1]:+.3f}]"

            lines.append(f"| {system} | {key} | {fmt('f1')} | {fmt('judge_mean')} |")
    costs = analysis.transport_costs(run / "transport")
    upstream_costs = native_upstream_costs(run, protocol)
    lines += [
        "",
        "Costs are incremental to frozen native generation. Per-arm logical allocations "
        "above share identical patch work and must not be summed as physical calls. "
        "Physical totals include failures and schema-invalidated generations; unknown "
        "usage makes tokens lower bounds. Reasoning tokens are included in output tokens.",
        "",
        "Source coordinates establish provenance, not entailment. Rewrite changes the "
        "existing factorial policy bundle (full answer and no patch word caps), "
        "so this is not a pure output-format effect. This follow-up was fixed after "
        "inspection of the external baseline results; every arm/result is retained.",
        "",
        f"Incremental physical attempts: {costs.get('physical', {}).get('calls', 'unavailable')}; "
        f"input tokens: {costs.get('physical', {}).get('input_tokens', 'unavailable')}; "
        f"output tokens: {costs.get('physical', {}).get('output_tokens', 'unavailable')}.",
    ]
    lines += [
        "",
        "Original native costs remain separate from incremental editing. "
        "The following counts select only native adapter stages from the completed "
        "source campaign and exclude its source Reader, editor and Judge calls.",
        "",
        "| System | Original phase | Physical attempts | Input tokens | Output tokens "
        "| Unknown-usage attempts |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for system, phases in upstream_costs["by_system"].items():
        for phase, value in phases.items():
            physical = value["physical"]
            lines.append(
                f"| {system} | {phase} | {physical['calls']} | {physical['input_tokens']} | "
                f"{physical['output_tokens']} | {physical['calls_with_unknown_usage']} |"
            )
    frozen = upstream_costs["frozen_propmem_ingestion"]
    lines += [
        "",
        "PropMem also uses frozen GPT-4.1-mini extraction and cached embeddings "
        "from its original memory. "
        f"The existing audit records {frozen.get('extraction_cached_calls')} "
        "successful extraction calls, "
        f"{frozen.get('input_tokens')} input and {frozen.get('output_tokens')} output tokens. "
        "Historical failed-attempt and embedding-token costs are not certified; "
        "they are unknown, not zero. "
        "The full source-file/request-ID index is in native_upstream_evidence.json.",
    ]
    report = run / "analysis/SUMMARY.md"
    text = "\n".join(lines) + "\n"
    summary = {
        "version": 1,
        "status": "complete",
        "run_dir": str(run),
        "systems": systems,
        "input_binding": {
            k: verified[k]
            for k in (
                "protocol_sha256",
                "binding_sha256",
                "case_files_sha256",
                "scores_sha256",
                "score_cache_sha256",
            )
        },
        "incremental_revision_and_judge_costs": costs,
        "native_upstream_costs": upstream_costs,
        "score_provenance": dict(Counter(r["provenance"]["kind"] for r in rows)),
        "design": protocol["design"],
        "report_sha256": __import__("hashlib").sha256(text.encode()).hexdigest(),
    }
    if report.exists() and report.read_text() != text:
        raise ValueError("Refusing to overwrite a different completed analysis report")
    atomic_text(report, text)
    immutable_write(run / "analysis/summary.json", summary)
    return {
        **verified,
        "analysis_complete": True,
        "analysis_sha256": SHA(run / "analysis/summary.json"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "score", "analyze", "status"))
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 10:
        parser.error("workers must be between 1 and 10; shared RPM is fixed at 100")
    run = args.run_dir.resolve()
    if args.action == "prepare":
        result = prepare(run, args.source_run)
    elif args.action == "status":
        result = status(run)
    else:
        with locked(run / ".lifecycle.lock"):
            result = (
                run_generation(run, args.workers)
                if args.action == "run"
                else score_run(run, args.workers)
                if args.action == "score"
                else analyze_run(run)
            )
    EMIT(**result)
    required = {
        "prepare": "prepared",
        "run": "generation_complete",
        "score": "scoring_complete",
        "analyze": "analysis_complete",
    }.get(args.action)
    return 0 if not result.get("errors") and (required is None or result.get(required)) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        EMIT(status="incomplete", error_type=type(exc).__name__)
        raise SystemExit(1)
