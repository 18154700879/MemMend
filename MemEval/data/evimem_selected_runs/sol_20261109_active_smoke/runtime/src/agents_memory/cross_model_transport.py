"""Auditable, resumable completion transport for a frozen cross-model run.

The wrapped client still owns HTTP pacing and retries. A successful gzip record
is both the original-response trace and the durable request cache. Replays never
create another usage record. Invalid/failed attempts are kept under ``errors``.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_REQUEST_FIELDS = frozenset({
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature",
    "response_format", "reasoning_effort", "seed", "top_p", "stop",
    "presence_penalty", "frequency_penalty", "n", "service_tier",
})
_PRIVATE_FIELDS = frozenset({
    "headers", "extra_headers", "request_headers", "response_headers",
    "authorization", "proxy_authorization", "api_key", "api_keys", "apikey",
    "access_token", "refresh_token", "secret", "password", "credentials",
})


class CrossModelTransportError(RuntimeError):
    """A response failed the frozen completion contract; never cache as success."""


def _without_private_fields(value):
    if isinstance(value, dict):
        return {
            key: _without_private_fields(item)
            for key, item in value.items()
            if str(key).lower().replace("-", "_") not in _PRIVATE_FIELDS
            and not str(key).lower().endswith(("_api_key", "_api_keys", "_secret"))
        }
    if isinstance(value, (list, tuple)):
        return [_without_private_fields(item) for item in value]
    return value


def _atomic_gzip(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as compressed:
                compressed.write(json.dumps(value, ensure_ascii=False).encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_response(payload: dict, model: str) -> ChatCompletion:
    try:
        response = ChatCompletion.model_validate(payload)
    except (TypeError, ValueError):
        raise CrossModelTransportError("Malformed ChatCompletion response") from None
    # A generic model alias may resolve to its dated checkpoint, never another model.
    if re.fullmatch(re.escape(model) + r"(?:-\d{4}-\d{2}-\d{2})?", response.model) is None:
        raise CrossModelTransportError("Response model does not match the requested model")
    if len(response.choices) != 1:
        raise CrossModelTransportError("Expected exactly one completion choice")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise CrossModelTransportError("Completion did not finish with stop")
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise CrossModelTransportError("Completion has no nonempty answer content")
    return response


def bind_request_client(
    client,
    *,
    directory: Path,
    metadata: dict,
    identity_sha: str,
    model: str,
    reasoning_effort: str | None,
    max_output_tokens: int | None,
):
    """Bind one question/stage to its model, effective parameters and disk cache.

    Reader overrides typically use ``low`` and 16384. Passing ``None`` leaves
    that field unchanged, as required for the existing 512-token Judge request.
    All traces exclude transport headers/credentials. Unknown request options
    fail closed instead of silently changing an unrecorded request parameter.
    """
    if not isinstance(identity_sha, str) or not identity_sha:
        raise ValueError("A nonempty run identity is required")
    if not isinstance(model, str) or not model:
        raise ValueError("A nonempty model is required")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or not reasoning_effort
    ):
        raise ValueError("Reasoning effort must be a nonempty string or None")
    if max_output_tokens is not None and (
        type(max_output_tokens) is not int or max_output_tokens < 1
    ):
        raise ValueError("Output token limit must be a positive integer or None")
    if not isinstance(metadata, dict) or any(
        not isinstance(metadata.get(key), str) or not metadata[key].strip()
        for key in ("question_id", "stage")
    ):
        raise ValueError("Metadata must include nonempty question_id and stage")
    public_metadata = json.loads(json.dumps(_without_private_fields(metadata)))
    directory = Path(directory).resolve()

    def create(**kwargs):
        if kwargs.get("model") != model:
            raise ValueError("Request model differs from the bound model")
        if set(kwargs) - _REQUEST_FIELDS:
            # Never interpolate unknown names/values: they can contain credentials.
            raise ValueError("Unsupported or private completion request fields")
        request = deepcopy(kwargs)
        if not isinstance(request.get("messages"), list) or not request["messages"]:
            raise ValueError("A nonempty messages list is required")
        if request.get("n", 1) != 1:
            raise ValueError("Cross-model experiments require exactly one completion")
        if model.lower().startswith("gpt-5"):
            request.pop("temperature", None)
            if max_output_tokens is not None:
                request["max_completion_tokens"] = max_output_tokens
                request.pop("max_tokens", None)
            elif "max_tokens" in request:
                if "max_completion_tokens" in request:
                    raise ValueError("Conflicting output token limits")
                request["max_completion_tokens"] = request.pop("max_tokens")
        elif max_output_tokens is not None:
            request["max_tokens"] = max_output_tokens
            request.pop("max_completion_tokens", None)
        if reasoning_effort is not None:
            request["reasoning_effort"] = reasoning_effort
        # Normalize to the JSON body representation before hashing or sending.
        request = json.loads(json.dumps(request))
        if _without_private_fields(request) != request:
            raise ValueError("Completion request contains private fields")
        request_sha = content_hash([identity_sha, request])
        cache_key = content_hash([request_sha, public_metadata])
        cache_path = directory / f"{cache_key}.json.gz"
        with _LOCKS_GUARD:
            lock = _LOCKS.setdefault(str(cache_path), threading.Lock())
        with lock:
            if cache_path.exists():
                with gzip.open(cache_path, "rt", encoding="utf-8") as handle:
                    saved = json.load(handle)
                if (
                    saved.get("schema_version") != 1
                    or saved.get("status") != "complete"
                    or saved.get("identity_sha256") != identity_sha
                    or saved.get("request_sha256") != request_sha
                    or saved.get("cache_key_sha256") != cache_key
                    or saved.get("request") != request
                    or saved.get("metadata") != public_metadata
                    or saved.get("response_sha256") != content_hash(saved.get("response"))
                ):
                    raise CrossModelTransportError("Cached completion identity or content changed")
                return _validate_response(saved["response"], model)
            record = {
                "schema_version": 1,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "identity_sha256": identity_sha,
                "request_sha256": request_sha,
                "cache_key_sha256": cache_key,
                "metadata": public_metadata,
                "request": request,
            }
            try:
                response = client.chat.completions.create(**request)
                payload = _without_private_fields(response.model_dump(mode="json"))
                record["response"] = payload
                record["response_sha256"] = content_hash(payload)
                validated = _validate_response(payload, model)
            except Exception as exc:
                # Exception bodies can contain HTTP headers/keys. Persist only safe
                # structural error information and the response body, when available.
                error = {"type": type(exc).__name__}
                status = getattr(exc, "status_code", None)
                if type(status) is int:
                    error["status_code"] = status
                if isinstance(exc, CrossModelTransportError):
                    error["message"] = str(exc)
                record.update(status="error", error=error)
                _atomic_gzip(directory / "errors" / f"{cache_key}_{uuid4().hex}.json.gz", record)
                if isinstance(exc, CrossModelTransportError):
                    raise
                raise CrossModelTransportError(
                    f"Completion request failed ({type(exc).__name__})"
                ) from None
            record["status"] = "complete"
            _atomic_gzip(cache_path, record)
            return validated

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
