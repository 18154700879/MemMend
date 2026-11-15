"""Shared, auditable external-baseline gateway; importing performs no I/O.

The parent bootstraps private credentials. This module reuses make_client's
credential rotation and zero SDK retries, then gates *all* HTTP attempts through
one 100 RPM limiter shared by every model, endpoint, thread, and process using
the same output directory. API transport retries are separate physical attempts.

Cache identity includes the effective wire payload AND the caller's request_id.
Native retry iterations must supply distinct request IDs. Method-schema failures
can invalidate those IDs; successful envelopes are quarantined, never erased
from cost accounting, and the next request uses a new cache generation.
"""

from __future__ import annotations

import copy
import fcntl
import gzip
import json
import math
import os
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from openai import APIConnectionError
from openai.types import CreateEmbeddingResponse

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.cross_model_transport import (
    _atomic_gzip,
    _validate_response,
    _without_private_fields,
)
from agents_memory.evimem_validation_transport import make_client

DEFAULTS = {
    "reader_model": "gpt-5.6-sol",
    "reader_response_model": "gpt-5.6-sol-2026-07-09",
    "reasoning_effort": "low",
    "max_output_tokens": 2400,
    "ingestion_max_output_tokens": 8192,
    "judge_model": "gpt-5.2",
    "judge_response_model": "gpt-5.2-2025-12-11",
    "judge_reasoning_effort": "none",
    "judge_max_output_tokens": 512,
    "embedding_model": "text-embedding-3-small",
    "embedding_dimensions": 1536,
    "requests_per_minute": 100,
    "transport_retries": 3,
}
_REQUEST_FIELDS = {
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature",
    "response_format", "reasoning_effort", "seed", "top_p", "stop", "n", "service_tier",
    "presence_penalty", "frequency_penalty",
}
_COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")


class ExternalGatewayError(RuntimeError):
    """Safe public error. Never carries the underlying exception message/body."""

    def __init__(self, message, *, status_code=None, retryable=False, error_type=None,
                 request_id=None):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.error_type = error_type or type(self).__name__
        self.request_id = request_id


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sealed(value):
    result = copy.deepcopy(value)
    result["record_sha256"] = content_hash(result)
    return result


def _read(path):
    with Path(path).open() as handle:
        result = json.load(handle)
    digest = result.pop("record_sha256", None)
    if digest != content_hash(result):
        raise ExternalGatewayError("Transport record integrity check failed")
    return result


@contextmanager
def _locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _public_json(value):
    try:
        encoded = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError):
        raise ValueError("Request/protocol must be finite JSON data") from None
    if _without_private_fields(encoded) != encoded:
        raise ValueError("Private transport fields are not accepted in public request data")
    return encoded


def _usage(payload, kind, reasoning):
    raw = payload.get("usage") if isinstance(payload, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    details = raw.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    values = {
        "input_tokens": raw.get("prompt_tokens", raw.get("input_tokens")),
        "output_tokens": 0 if kind == "embedding" else raw.get("completion_tokens"),
        "reasoning_tokens": 0 if kind == "embedding" else details.get(
            "reasoning_tokens", 0 if reasoning == "none" else None),
    }
    result = {key: value if type(value) is int and value >= 0 else None
              for key, value in values.items()}
    result["usage_complete"] = all(result[key] is not None for key in _COUNTS)
    return result


def _safe_error(exc, request_id):
    if isinstance(exc, ExternalGatewayError):
        return ExternalGatewayError(str(exc), status_code=exc.status_code,
                                    retryable=exc.retryable, error_type=exc.error_type,
                                    request_id=request_id)
    status = getattr(exc, "status_code", None)
    status = status if type(status) is int and 100 <= status <= 599 else None
    retryable = (status in {408, 409, 429} or (status is not None and status >= 500)
                 or isinstance(exc, (APIConnectionError, ConnectionError, TimeoutError)))
    error_type = type(exc).__name__
    message = f"External gateway request failed ({error_type}"
    message += f", HTTP {status})" if status else ")"
    return ExternalGatewayError(message, status_code=status, retryable=retryable,
                                error_type=error_type, request_id=request_id)


class _GlobalPacer:
    def __init__(self, output):
        self.path = output / "global_pacer.json"
        self.lock_path = output / ".global_pacer.lock"
        self.local = threading.local()

    def wait(self):
        started = time.monotonic()
        with _locked(self.lock_path):
            previous = _read(self.path)["last_dispatch_epoch"] if self.path.exists() else 0.0
            delay = max(0.0, previous + 0.6 - time.time())
            if delay > 60:
                raise ExternalGatewayError("Shared request clock moved backwards")
            if delay:
                time.sleep(delay)
            atomic_write_json(self.path, _sealed({"last_dispatch_epoch": time.time()}))
        waited = max(0.0, time.monotonic() - started)
        self.local.wait_seconds = getattr(self.local, "wait_seconds", 0.0) + waited


class SharedGateway:
    def __init__(self, output_dir, protocol):
        public = _public_json(protocol)
        if not isinstance(public, dict):
            raise ValueError("Protocol must be a public JSON object")
        self.protocol = {**DEFAULTS, **public}
        for key, expected in DEFAULTS.items():
            if key != "transport_retries" and self.protocol[key] != expected:
                raise ValueError(f"External baseline protocol requires fixed {key}")
        if type(self.protocol["transport_retries"]) is not int or not (
            0 <= self.protocol["transport_retries"] <= 3
        ):
            raise ValueError("Transport retries must be between zero and three")
        self.identity = content_hash(self.protocol)
        self.output = Path(output_dir).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.pacer = _GlobalPacer(self.output)
        self._clients = {}
        self._client_lock = threading.Lock()
        with _locked(self.output / ".protocol.lock"):
            path = self.output / "transport_manifest.json"
            record = {"schema_version": 1, "protocol": self.protocol,
                      "identity_sha256": self.identity}
            if path.exists():
                if _read(path) != record:
                    raise ExternalGatewayError("Transport output already binds another protocol")
            else:
                atomic_write_json(path, _sealed(record))

    def scoped(self, system, conversation_id):
        if any(not isinstance(v, str) or not v.strip() for v in (system, conversation_id)):
            raise ValueError("System and conversation ID must be nonempty strings")
        return _ScopedGateway(self, {"system": system, "conversation_id": conversation_id})

    def bound_client(self, case_id, stage, role="reader", max_output_tokens=2400):
        return self.scoped("runner", case_id).bound_client(
            case_id, stage, role=role, max_output_tokens=max_output_tokens)

    def _client(self, role):
        role = "reader" if role == "reader" else "evaluator"
        with self._client_lock:
            if role not in self._clients:
                model = self.protocol["reader_model" if role == "reader" else "judge_model"]
                client = make_client(role, model, requests_per_minute=100)
                if getattr(client, "max_retries", 0) != 0:
                    raise ExternalGatewayError(
                        "SDK retries must be disabled for physical accounting")
                http = getattr(client, "_client", None)
                hooks = getattr(http, "event_hooks", None)
                uses_hook = isinstance(hooks, dict)
                if uses_hook:
                    # Runs after the existing per-role pacing/authentication hook.
                    # No request content or credentials are recorded by this hook.
                    hooks.setdefault("request", []).append(lambda request: self.pacer.wait())
                self._clients[role] = (client, uses_hook)
            return self._clients[role]

    def _completion_request(self, request, role, cap):
        role = "evaluator" if role in {"judge", "evaluation", "evaluator"} else role
        if role not in {"reader", "evaluator"}:
            raise ValueError("Unknown completion role")
        if set(request) - _REQUEST_FIELDS:
            raise ValueError("Unsupported/private completion options")
        expected = self.protocol["reader_model" if role == "reader" else "judge_model"]
        if request.get("model", expected) != expected:
            raise ValueError("Completion model differs from its frozen role")
        if type(cap) is not int or cap <= 0:
            raise ValueError("Invalid completion output cap")
        if role == "evaluator":
            cap = self.protocol["judge_max_output_tokens"]
        elif cap not in {self.protocol["max_output_tokens"],
                         self.protocol["ingestion_max_output_tokens"]}:
            raise ValueError("Reader output cap differs from the frozen protocol")
        effective = copy.deepcopy(request)
        effective["model"] = expected
        effective.pop("max_tokens", None)
        effective.pop("temperature", None)
        effective["max_completion_tokens"] = cap
        effective["reasoning_effort"] = self.protocol[
            "reasoning_effort" if role == "reader" else "judge_reasoning_effort"]
        if effective.get("response_format") is None:
            effective.pop("response_format", None)
        if effective.get("n", 1) != 1:
            raise ValueError("Exactly one completion choice is required")
        if not isinstance(effective.get("messages"), list) or not effective["messages"]:
            raise ValueError("Completion messages must be a nonempty list")
        return _public_json(effective), role

    def _validate(self, kind, payload, request, role):
        if kind == "completion":
            try:
                response = _validate_response(payload, request["model"])
            except Exception:
                raise ExternalGatewayError(
                    "Completion failed the final-content/stop contract") from None
            snapshot = self.protocol[
                "reader_response_model" if role == "reader" else "judge_response_model"]
            if response.model != snapshot:
                raise ExternalGatewayError("Completion model differs from the frozen snapshot")
            return response
        # Check original JSON values before Pydantic can coerce strings or booleans.
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(entries, list) or len(entries) != len(request["input"]):
            raise ExternalGatewayError("Embedding count/index differs from the input batch")
        if any(not isinstance(item, dict) or type(item.get("index")) is not int
               for item in entries) or sorted(item["index"] for item in entries) != list(
                   range(len(request["input"]))):
            raise ExternalGatewayError("Embedding count/index differs from the input batch")
        for item in entries:
            vector = item.get("embedding")
            if not isinstance(vector, list) or len(vector) != self.protocol[
                "embedding_dimensions"
            ] or not all(type(x) in (int, float) and math.isfinite(x) for x in vector):
                raise ExternalGatewayError("Embedding has invalid dimensions or nonfinite values")
        try:
            response = CreateEmbeddingResponse.model_validate(payload)
        except (ValueError, TypeError):
            raise ExternalGatewayError("Malformed embedding response") from None
        if response.model != self.protocol["embedding_model"]:
            raise ExternalGatewayError("Embedding model differs from the frozen model")
        return response

    def _slot(self, scope, request_id):
        return self.output / "requests" / content_hash(scope) / content_hash(request_id)

    def _perform(self, scope, kind, request, *, role, stage, request_id, case_id=None):
        if any(not isinstance(v, str) or not v.strip() for v in (stage, request_id)):
            raise ValueError("Stage and stable request ID must be nonempty strings")
        slot = self._slot(scope, request_id)
        metadata = {**scope, "stage": stage, "case_id": case_id, "request_id": request_id}
        with _locked(slot / ".lock"):
            state_path = slot / "state.json"
            if state_path.exists():
                state = _read(state_path)
                if (state["identity_sha256"] != self.identity or state["scope"] != scope
                        or state["request_id"] != request_id):
                    raise ExternalGatewayError("Request slot identity changed")
            else:
                state = {"identity_sha256": self.identity, "scope": scope,
                         "request_id": request_id, "generation": 0}
                atomic_write_json(state_path, _sealed(state))
            generation = state["generation"]
            logical_key = content_hash([self.identity, kind, request, metadata, generation])
            cache_path = slot / f"generation_{generation:04d}" / f"{logical_key}.json.gz"
            event_id = uuid4().hex
            logical = {"schema_version": 1, "event_id": event_id, "logical_key": logical_key,
                       "recorded_at": _now(), "metadata": metadata, "kind": kind,
                       "model": request["model"], "generation": generation,
                       "status": "in_flight", "cache_hit": False,
                       "request_sha256": content_hash(request), "physical_attempt_ids": []}
            logical_path = self.output / "logical_traces" / f"{event_id}.json"
            atomic_write_json(logical_path, _sealed(logical))
            try:
                if cache_path.exists():
                    with gzip.open(cache_path, "rt", encoding="utf-8") as handle:
                        cached = json.load(handle)
                    digest = cached.pop("record_sha256", None)
                    if (digest != content_hash(cached) or cached.get("logical_key") != logical_key
                            or cached.get("request") != request
                            or cached.get("metadata") != metadata
                            or cached.get("response_sha256") != content_hash(
                                cached.get("response"))):
                        raise ExternalGatewayError("Cached request/response integrity check failed")
                    response = self._validate(kind, cached["response"], request, role)
                    logical.update(status="complete", cache_hit=True, usage=cached["usage"],
                                   source_physical_attempt_id=cached["source_physical_attempt_id"],
                                   source_elapsed_seconds=cached["source_elapsed_seconds"],
                                   source_global_pacing_seconds=cached[
                                       "source_global_pacing_seconds"])
                    return response
                client, uses_hook = self._client(role)
                for index in range(self.protocol["transport_retries"] + 1):
                    attempt_id = uuid4().hex
                    logical["physical_attempt_ids"].append(attempt_id)
                    physical = {"schema_version": 1, "attempt_id": attempt_id,
                                "recorded_at": _now(), "metadata": metadata, "kind": kind,
                                "model": request["model"], "logical_key": logical_key,
                                "generation": generation, "attempt_index": index,
                                "status": "in_flight", "usage": _usage(None, kind, None),
                                "request_sha256": content_hash(request)}
                    physical_path = self.output / "physical_traces" / f"{attempt_id}.json"
                    atomic_write_json(physical_path, _sealed(physical))
                    payload = None
                    started = time.monotonic()
                    self.pacer.local.wait_seconds = 0.0
                    try:
                        if not uses_hook:
                            self.pacer.wait()
                        raw = (client.chat.completions.create(**request) if kind == "completion"
                               else client.embeddings.create(**request))
                        payload = raw.model_dump(mode="json") if hasattr(raw, "model_dump") else raw
                        payload = _without_private_fields(payload)
                        response = self._validate(kind, payload, request, role)
                        physical.update(status="complete", response_sha256=content_hash(payload))
                        break
                    except Exception as exc:
                        error = _safe_error(exc, request_id)
                        physical.update(status="error", error={
                            "type": error.error_type, "status_code": error.status_code,
                            "retryable": error.retryable})
                        _atomic_gzip(slot / "failed_attempts" / f"{attempt_id}.json.gz", _sealed({
                            "metadata": metadata, "request": request, "response": payload,
                            "error": physical["error"], "attempt_id": attempt_id,
                        }))
                        if not error.retryable or index == self.protocol["transport_retries"]:
                            raise error from None
                    finally:
                        physical["elapsed_seconds"] = max(0.0, time.monotonic() - started)
                        physical["global_pacing_seconds"] = getattr(
                            self.pacer.local, "wait_seconds", 0.0)
                        physical["usage"] = _usage(payload, kind, request.get("reasoning_effort"))
                        physical["response_model"] = (
                            payload.get("model") if isinstance(payload, dict) else None)
                        atomic_write_json(physical_path, _sealed(physical))
                    time.sleep(min(2.0, 0.5 * 2**index))
                cached = {"schema_version": 1, "status": "complete", "logical_key": logical_key,
                          "identity_sha256": self.identity, "metadata": metadata,
                          "generation": generation, "request": request, "response": payload,
                          "response_sha256": content_hash(payload), "usage": physical["usage"],
                          "source_physical_attempt_id": attempt_id,
                          "source_elapsed_seconds": physical["elapsed_seconds"],
                          "source_global_pacing_seconds": physical["global_pacing_seconds"]}
                _atomic_gzip(cache_path, _sealed(cached))
                logical.update(status="complete", usage=physical["usage"],
                               source_physical_attempt_id=attempt_id,
                               source_elapsed_seconds=physical["elapsed_seconds"],
                               source_global_pacing_seconds=physical["global_pacing_seconds"])
                return response
            except Exception as exc:
                error = _safe_error(exc, request_id)
                logical.update(status="error", error={"type": error.error_type,
                               "status_code": error.status_code, "retryable": error.retryable})
                raise error from None
            finally:
                atomic_write_json(logical_path, _sealed(logical))

    def invalidate(self, invalid_request_ids, *, system=None, conversation_id=None,
                   reason="schema_invalid"):
        if reason not in {"schema_invalid", "manual_validation_rejection"}:
            raise ValueError("Invalidation reason must be a public validation category")
        scope = None
        if system is not None or conversation_id is not None:
            scope = self.scoped(system, conversation_id).scope
        events = []
        for request_id in sorted(set(invalid_request_ids)):
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("Invalid request ID")
            candidates = ([self._slot(scope, request_id)] if scope else list(
                (self.output / "requests").glob(f"*/{content_hash(request_id)}")))
            candidates = [p for p in candidates if (p / "state.json").exists()]
            if len(candidates) != 1:
                raise ExternalGatewayError("Invalidation requires exactly one scoped request ID")
            slot = candidates[0]
            with _locked(slot / ".lock"):
                state = _read(slot / "state.json")
                old_generation = state["generation"]
                state["generation"] += 1
                # Publish the new generation first: even a crash before the
                # archive rename cannot replay the rejected old success.
                atomic_write_json(slot / "state.json", _sealed(state))
                old = slot / f"generation_{old_generation:04d}"
                archived = None
                if old.exists():
                    archive = slot / "quarantine" / (old.name + "_" + uuid4().hex)
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(old, archive)
                    archived = str(archive.relative_to(self.output))
                event = {"event_id": uuid4().hex, "recorded_at": _now(),
                         "request_id": request_id, "scope": state["scope"], "reason": reason,
                         "old_generation": old_generation, "new_generation": state["generation"],
                         "archived_cache": archived}
                atomic_write_json(self.output / "invalidations" / f"{event['event_id']}.json",
                                  _sealed(event))
                events.append(event)
        return events

    def usage_summary(self, *, system=None, conversation_id=None, case_id=None, stage_prefix=None,
                      request_ids=None):
        selected_ids = None if request_ids is None else set(request_ids)

        def selected(record):
            meta = record["metadata"]
            return (all(value is None or meta.get(key) == value for key, value in (
                ("system", system), ("conversation_id", conversation_id), ("case_id", case_id)))
                and (selected_ids is None or meta["request_id"] in selected_ids)
                and (stage_prefix is None or meta["stage"] == stage_prefix
                     or meta["stage"].startswith(stage_prefix + "/")))

        def records(kind):
            return [value for path in sorted((self.output / kind).glob("*.json"))
                    if selected(value := _read(path))]

        def totals(rows):
            return {"calls": len(rows), "complete": sum(r["status"] == "complete" for r in rows),
                    "errors": sum(r["status"] == "error" for r in rows),
                    "in_flight": sum(r["status"] == "in_flight" for r in rows),
                    **{key: sum((r.get("usage") or {}).get(key) or 0 for r in rows)
                       for key in _COUNTS},
                    "usage_complete": all((r.get("usage") or {}).get("usage_complete", False)
                                          for r in rows),
                    "calls_with_unknown_usage": sum(not (r.get("usage") or {}).get(
                        "usage_complete", False) for r in rows),
                    "elapsed_seconds": sum(r.get("elapsed_seconds", r.get(
                        "source_elapsed_seconds", 0.0)) for r in rows),
                    "global_pacing_seconds": sum(r.get("global_pacing_seconds", r.get(
                        "source_global_pacing_seconds", 0.0)) for r in rows)}

        physical, logical = records("physical_traces"), records("logical_traces")
        current_generations = {}

        def rejected(row):
            meta = row["metadata"]
            scope = {key: meta[key] for key in ("system", "conversation_id")}
            slot = self._slot(scope, meta["request_id"])
            if slot not in current_generations:
                current_generations[slot] = _read(slot / "state.json")["generation"]
            return row["generation"] < current_generations[slot]

        successful = {row["logical_key"]: row for row in logical if row["status"] == "complete"}
        unique = {key: row for key, row in successful.items() if not rejected(row)}
        rejected_unique = {key: row for key, row in successful.items() if rejected(row)}
        by_model = defaultdict(list)
        for row in physical:
            by_model[row["model"]].append(row)
        return {"physical": totals(physical), "logical_invocations": totals(logical),
                "logical_unique_successes": totals(list(unique.values())),
                "logical_invalidated_successes": totals(list(rejected_unique.values())),
                "cache_hits": sum(row.get("cache_hit", False) for row in logical),
                "by_model": {model: totals(rows) for model, rows in sorted(by_model.items())},
                "scope": "Physical totals include failures and invalidated generations; "
                         "unknown tokens are lower bounds. Logical latency uses the source "
                         "response attempt, including on cache hits."}

    def close(self):
        for client, _ in self._clients.values():
            close = getattr(client, "close", None)
            if close:
                close()


class _ScopedGateway:
    def __init__(self, parent, scope):
        self.parent, self.scope = parent, scope

    def complete(self, messages, *, stage, request_id, response_format=None,
                 max_output_tokens=None):
        request, role = self.parent._completion_request(
            {"messages": messages, "response_format": response_format}, "reader",
            self.parent.protocol["max_output_tokens"]
            if max_output_tokens is None else max_output_tokens)
        response = self.parent._perform(self.scope, "completion", request, role=role,
                                        stage=stage, request_id=request_id)
        return response.choices[0].message.content

    def embed(self, texts, *, stage, request_id):
        if not isinstance(texts, list) or not texts or any(not isinstance(x, str) for x in texts):
            raise ValueError("Embedding input must be a nonempty list of strings")
        request = {"model": self.parent.protocol["embedding_model"], "input": list(texts),
                   "dimensions": self.parent.protocol["embedding_dimensions"],
                   "encoding_format": "float"}
        response = self.parent._perform(self.scope, "embedding", request, role="reader",
                                        stage=stage, request_id=request_id)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def bound_client(self, case_id, stage, role="reader", max_output_tokens=2400):
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("Bound client needs a case ID")
        counter, lock = 0, threading.Lock()
        proxy = SimpleNamespace(request_ids=[], last_request_id=None)

        def create(**kwargs):
            nonlocal counter
            request, actual_role = self.parent._completion_request(kwargs, role, max_output_tokens)
            with lock:
                counter += 1
                request_id = f"bound/{case_id}/{stage}/call_{counter:04d}"
                proxy.request_ids.append(request_id)
                proxy.last_request_id = request_id
            return self.parent._perform(self.scope, "completion", request, role=actual_role,
                                        stage=stage, request_id=request_id, case_id=case_id)
        proxy.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        proxy.invalidate = self.invalidate
        return proxy

    def invalidate(self, invalid_request_ids, *, reason="schema_invalid"):
        return self.parent.invalidate(invalid_request_ids, reason=reason, **self.scope)

    def usage_summary(self, *, case_id=None, stage_prefix=None, request_ids=None):
        return self.parent.usage_summary(**self.scope, case_id=case_id, stage_prefix=stage_prefix,
                                         request_ids=request_ids)
