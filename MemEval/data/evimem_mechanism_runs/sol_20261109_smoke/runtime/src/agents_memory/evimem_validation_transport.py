"""Runtime-only clients, immutable response caches, and physical request costs.

Importing this module performs no environment lookup, network call, or write.
Successful logical requests are cached by the existing cross-model transport.
Physical traces contain allowlisted accounting fields, never credentials,
request/response text, headers, or exception messages.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.cross_model_transport import (
    CrossModelTransportError,
    _validate_response,
    _without_private_fields,
    bind_request_client,
)
from agents_memory.gateway import (
    GatewayConfigurationError,
    RoleConfig,
    create_openai_client,
    get_credential_pool,
    load_credentials,
    normalize_openai_base_url,
)

SCHEMA_VERSION = 1
COUNT_KEYS = ("input_tokens", "output_tokens", "reasoning_tokens")


def make_client(role, model, requests_per_minute=60):
    """Create a paced, zero-SDK-retry client only when execution is requested."""
    role = {"judge": "evaluator", "evaluation": "evaluator"}.get(role, role)
    if role not in {"reader", "evaluator"}:
        raise GatewayConfigurationError("Validation role must be reader or evaluator")
    if not isinstance(model, str) or not model.strip():
        raise GatewayConfigurationError("A nonempty model is required")
    if (type(requests_per_minute) not in (int, float)
            or not math.isfinite(requests_per_minute) or requests_per_minute <= 0):
        raise GatewayConfigurationError("Request rate must be finite and positive")
    prefix = role.upper()
    keys_env, single_env = f"{prefix}_API_KEYS", f"{prefix}_API_KEY"
    if not load_credentials(keys_env=keys_env, single_env=single_env):
        keys_env, single_env = "OPENAI_API_KEYS", "OPENAI_API_KEY"
    pool = get_credential_pool(keys_env=keys_env, single_env=single_env)
    base_url = (
        os.getenv(f"{prefix}_BASE_URL") or os.getenv("GATEWAY_BASE_URL")
        or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    )
    try:
        timeout = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "600"))
    except ValueError:
        raise GatewayConfigurationError("Invalid timeout setting") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise GatewayConfigurationError("Timeout must be finite and positive")
    config = RoleConfig(
        role=role, model=model, base_url=normalize_openai_base_url(base_url),
        keys_env=keys_env, single_env=single_env, timeout_seconds=timeout,
        max_retries=0, pool_size=pool.size, requests_per_minute=requests_per_minute,
    )
    return create_openai_client(config)


def _usage(response, reasoning_effort):
    usage = getattr(response, "usage", None) if response is not None else None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    values = {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }
    if values["reasoning_tokens"] is None and reasoning_effort in (None, "none"):
        values["reasoning_tokens"] = 0
    valid = {key: type(value) is int and value >= 0 for key, value in values.items()}
    return {
        **{key: values[key] if valid[key] else 0 for key in COUNT_KEYS},
        "usage_complete": all(valid.values()),
    }


def _validate_snapshot(model, response_model):
    if response_model is not None and (
        not isinstance(response_model, str)
        or re.fullmatch(re.escape(model) + r"(?:-\d{4}-\d{2}-\d{2})?", response_model) is None
    ):
        raise ValueError(
            "Expected response model must be the requested model or its dated snapshot"
        )


def bound_client(
    base, output_dir, identity_sha, case_id, stage, model, reasoning_effort,
    max_output_tokens, response_model=None,
):
    """Bind one case/stage to effective requests and an auditable disk cache.

    The cache includes the expected snapshot. Cache replays create no physical
    trace, so ``usage_for_stages`` recovers the original request latency.
    SDK retries must be disabled on ``base`` for physical attempt accounting.
    """
    if any(not isinstance(value, str) or not value.strip()
           for value in (identity_sha, case_id, stage, model)):
        raise ValueError("Identity, case, stage, and model must be nonempty strings")
    if getattr(base, "max_retries", 0) != 0:
        raise ValueError("Physical accounting requires SDK max_retries=0")
    _validate_snapshot(model, response_model)
    output = Path(output_dir)
    metadata = {"question_id": case_id, "case_id": case_id, "stage": stage,
                "expected_response_model": response_model}

    def physical_create(**request):
        request_sha = content_hash([identity_sha, request])
        cache_key = content_hash([request_sha, metadata])
        record = {
            "schema_version": SCHEMA_VERSION,
            "attempt_id": uuid4().hex,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "identity_sha256": identity_sha,
            "request_sha256": request_sha,
            "cache_key_sha256": cache_key,
            "metadata": metadata,
            "model": model,
            "reasoning_effort": request.get("reasoning_effort"),
            "max_output_tokens": request.get("max_completion_tokens", request.get("max_tokens")),
        }
        response = None
        started = time.monotonic()
        try:
            response = base.chat.completions.create(**request)
            payload = _without_private_fields(response.model_dump(mode="json"))
            _validate_response(payload, model)
            if response_model is not None and response.model != response_model:
                raise CrossModelTransportError("Response model differs from the frozen snapshot")
            record.update(status="complete", response_sha256=content_hash(payload))
            return response
        except Exception as exc:
            error = {"type": type(exc).__name__}
            status_code = getattr(exc, "status_code", None)
            if type(status_code) is int:
                error["status_code"] = status_code
            record.update(status="error", error=error)
            # Re-raise only structural information. The outer legacy cache may
            # include CrossModelTransportError.message; keep that message safe.
            raise CrossModelTransportError(
                f"Physical completion failed ({type(exc).__name__})"
            ) from None
        finally:
            record["elapsed_seconds"] = max(0.0, time.monotonic() - started)
            record["usage"] = _usage(response, request.get("reasoning_effort"))
            observed = getattr(response, "model", None)
            if isinstance(observed, str):
                record["response_model"] = observed
            record["record_sha256"] = content_hash(record)
            path = (
                output / "physical_traces" / content_hash(case_id) / content_hash(stage)
                / f"{record['attempt_id']}.json"
            )
            atomic_write_json(path, record)

    physical = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=physical_create))
    )
    cached = bind_request_client(
        physical, directory=output / "request_traces", metadata=metadata,
        identity_sha=identity_sha, model=model, reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
    )

    def create(**request):
        response = cached.chat.completions.create(**request)
        if response_model is not None and response.model != response_model:
            raise CrossModelTransportError("Cached response differs from the frozen snapshot")
        effective = json.loads(json.dumps(request))
        if model.lower().startswith("gpt-5"):
            effective.pop("temperature", None)
            if max_output_tokens is not None:
                effective["max_completion_tokens"] = max_output_tokens
                effective.pop("max_tokens", None)
            elif "max_tokens" in effective:
                effective["max_completion_tokens"] = effective.pop("max_tokens")
        elif max_output_tokens is not None:
            effective["max_tokens"] = max_output_tokens
            effective.pop("max_completion_tokens", None)
        if reasoning_effort is not None:
            effective["reasoning_effort"] = reasoning_effort
        request_sha = content_hash([identity_sha, effective])
        cache_key = content_hash([request_sha, metadata])
        response_sha = content_hash(_without_private_fields(response.model_dump(mode="json")))
        candidates = [
            row for row in _read_records(
                output / "physical_traces" / content_hash(case_id) / content_hash(stage)
            )
            if row["status"] == "complete" and row["cache_key_sha256"] == cache_key
            and row.get("response_sha256") == response_sha
        ]
        original = max(candidates, key=lambda row: row["recorded_at"]) if candidates else None
        usage = _usage(response, effective.get("reasoning_effort"))
        if original is None:
            # A response cache copied without physical traces preserves tokens,
            # but cannot establish its original latency or complete accounting.
            usage["usage_complete"] = False
        logical = {
            "schema_version": SCHEMA_VERSION, "status": "complete",
            "identity_sha256": identity_sha, "cache_key_sha256": cache_key,
            "request_sha256": request_sha, "response_sha256": response_sha,
            "metadata": metadata, "model": model, "usage": usage,
            "elapsed_seconds": original["elapsed_seconds"] if original else 0.0,
            "physical_latency_available": original is not None,
            "source_physical_attempt_id": original["attempt_id"] if original else None,
        }
        logical["record_sha256"] = content_hash(logical)
        atomic_write_json(
            output / "logical_traces" / content_hash(case_id) / content_hash(stage)
            / f"{cache_key}.json", logical,
        )
        return response

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _read_records(directory):
    rows = []
    attempt_ids = set()
    for path in sorted(directory.glob("**/*.json")):
        value = json.loads(path.read_text())
        digest = value.pop("record_sha256", None)
        if (value.get("schema_version") != SCHEMA_VERSION
                or value.get("status") not in {"complete", "error"}
                or digest != content_hash(value)):
            raise ValueError("Physical trace identity or content changed")
        if "attempt_id" in value:
            if value["attempt_id"] in attempt_ids:
                raise ValueError("Duplicate physical attempt record")
            attempt_ids.add(value["attempt_id"])
        rows.append(value)
    return rows


def _totals(rows):
    return {
        "calls": len(rows),
        **{key: sum(row["usage"][key] for row in rows) for key in COUNT_KEYS},
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
        "usage_complete": all(row["usage"]["usage_complete"] for row in rows),
    }


def _matches_prefix(stage, prefix):
    return (
        stage == prefix or stage.startswith(prefix + "/")
        or (prefix.endswith(("/", "_", ":")) and stage.startswith(prefix))
    )


def usage_for_stages(output, case_id, stage_prefixes):
    """Summarize cached logical success costs; retain failed attempts separately.

    ``calls`` counts each successful request key once, even after cache replay.
    Failed/retried attempts are in ``failed_attempt_usage`` and physical totals,
    rather than inflating the per-arm algorithmic call budget. Latency is the
    recorded physical request duration, including any pacing wait.
    """
    prefixes = (stage_prefixes,) if isinstance(stage_prefixes, str) else tuple(stage_prefixes)
    if (not isinstance(case_id, str) or not case_id
            or any(not isinstance(prefix, str) or not prefix for prefix in prefixes)):
        raise ValueError("Case and stage prefixes must be nonempty strings")
    def matching(kind):
        records = _read_records(Path(output) / kind / content_hash(case_id))
        return [
            row for row in records if row["metadata"]["case_id"] == case_id
            and any(_matches_prefix(row["metadata"]["stage"], prefix) for prefix in prefixes)
        ]

    rows = matching("physical_traces")
    logical = matching("logical_traces")
    successes = {row["cache_key_sha256"]: row for row in logical}
    failures = [row for row in rows if row["status"] == "error"]
    return {
        **_totals(list(successes.values())),
        "failed_attempts": len(failures),
        "failed_attempt_usage": _totals(failures),
        "observed_physical_usage": _totals(rows),
        "successful_request_keys": sorted(successes),
        "scope": "logical successful requests once; transport failures separate",
    }


def summarize_physical_usage(output_dir):
    """Report actual attempts, including failures and repeated successful work."""
    rows = _read_records(Path(output_dir) / "physical_traces")
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    return {
        "schema_version": SCHEMA_VERSION,
        **_totals(rows),
        "successful_calls": sum(row["status"] == "complete" for row in rows),
        "failed_calls": sum(row["status"] == "error" for row in rows),
        "by_model": {model: _totals(values) for model, values in sorted(by_model.items())},
        "observed_response_models": sorted({
            row["response_model"] for row in rows if "response_model" in row
        }),
        "scope": "all physical completion attempts; cache replays add no attempts",
    }


def write_physical_usage(output_dir):
    result = summarize_physical_usage(output_dir)
    atomic_write_json(Path(output_dir) / "physical_usage.json", result)
    return result
