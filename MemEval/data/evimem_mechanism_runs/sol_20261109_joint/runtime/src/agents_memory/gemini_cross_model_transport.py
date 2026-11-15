"""Gemini Flash Reader contract, response aliases, traces and durable replay.

The gateway returned the explicit ``google/gemini-3.8-flash`` model in the
preflight probe. Only that alias and the requested model (optionally dated)
are accepted. Traces preserve the actual returned model without normalization.
GPT Judge requests continue using the original cross-model transport directly.
"""

from __future__ import annotations

import gzip
import json
import re
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import content_hash
from agents_memory.cross_model_transport import (
    CrossModelTransportError,
    _atomic_gzip,
    _without_private_fields,
)

REQUEST_MODEL = "gemini-3.8-flash"
OBSERVED_RESPONSE_MODEL = "google/gemini-3.8-flash"
REASONING_EFFORT = "low"
MAX_OUTPUT_TOKENS = 16384
_ALLOWED_MODELS = (REQUEST_MODEL, OBSERVED_RESPONSE_MODEL)
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_REQUEST_FIELDS = frozenset({
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature",
    "response_format", "reasoning_effort", "seed", "top_p", "stop",
    "presence_penalty", "frequency_penalty", "n",
})
_SAFE_CONTRACT_ERRORS = frozenset({
    "Malformed ChatCompletion response",
    "Response model is outside the declared Gemini aliases",
    "Expected exactly one completion choice",
    "Completion did not finish with stop",
    "Completion has no nonempty answer content",
})


def _validate_response(payload: dict) -> ChatCompletion:
    try:
        response = ChatCompletion.model_validate(payload)
    except (TypeError, ValueError):
        raise CrossModelTransportError("Malformed ChatCompletion response") from None
    if not any(
        re.fullmatch(re.escape(model) + r"(?:-\d{4}-\d{2}-\d{2})?", response.model)
        for model in _ALLOWED_MODELS
    ):
        raise CrossModelTransportError("Response model is outside the declared Gemini aliases")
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
    model: str = REQUEST_MODEL,
    observed_response_model: str = OBSERVED_RESPONSE_MODEL,
    reasoning_effort: str = REASONING_EFFORT,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
):
    """Bind a Gemini Reader stage to the model and low-reasoning protocol.

    Only the explicitly requested Gemini model and frozen low reasoning mode
    are supported. The maximum completion budget may be lowered explicitly,
    but never raised above the 16K experiment contract. No provider-specific
    ``extra_body`` or implicit model-family alias substitution is accepted.
    """
    if not isinstance(identity_sha, str) or not identity_sha:
        raise ValueError("A nonempty run identity is required")
    if model != REQUEST_MODEL or observed_response_model != OBSERVED_RESPONSE_MODEL:
        raise ValueError("Only the declared Gemini request and observed aliases are supported")
    if reasoning_effort != REASONING_EFFORT:
        raise ValueError("The Gemini experiment requires low reasoning effort")
    if type(max_output_tokens) is not int or not 0 < max_output_tokens <= MAX_OUTPUT_TOKENS:
        raise ValueError("Output token limit must be an integer from 1 through 16384")
    if not isinstance(metadata, dict) or any(
        not isinstance(metadata.get(key), str) or not metadata[key].strip()
        for key in ("question_id", "stage")
    ):
        raise ValueError("Metadata must include nonempty question_id and stage")
    public_metadata = json.loads(json.dumps(_without_private_fields(metadata)))
    model_contract = {
        "requested_model": model,
        "observed_response_model": observed_response_model,
        "response_alias_validation": "explicit_request_and_preflight_observed_aliases",
        "allowed_response_models": list(_ALLOWED_MODELS),
        "allow_dated_suffix": True,
    }
    contract_sha = content_hash(model_contract)
    directory = Path(directory).resolve()

    def create(**kwargs):
        if kwargs.get("model") != model:
            raise ValueError("Request model differs from the bound model")
        if set(kwargs) - _REQUEST_FIELDS:
            # Unknown field names and values may contain credentials.
            raise ValueError("Unsupported or private completion request fields")
        request = deepcopy(kwargs)
        if not isinstance(request.get("messages"), list) or not request["messages"]:
            raise ValueError("A nonempty messages list is required")
        if request.get("n", 1) != 1:
            raise ValueError("Cross-model experiments require exactly one completion")
        request["max_tokens"] = max_output_tokens
        request.pop("max_completion_tokens", None)
        request["reasoning_effort"] = reasoning_effort
        # Normalize to the JSON body representation before hashing or sending.
        request = json.loads(json.dumps(request))
        if _without_private_fields(request) != request:
            raise ValueError("Completion request contains private fields")
        request_sha = content_hash([identity_sha, model_contract, request])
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
                    or saved.get("model_contract") != model_contract
                    or saved.get("model_contract_sha256") != contract_sha
                    or saved.get("request_sha256") != request_sha
                    or saved.get("cache_key_sha256") != cache_key
                    or saved.get("request") != request
                    or saved.get("metadata") != public_metadata
                    or saved.get("response_sha256") != content_hash(saved.get("response"))
                    or saved.get("requested_model") != model
                    or saved.get("returned_model") != saved.get("response", {}).get("model")
                ):
                    raise CrossModelTransportError("Cached completion identity or content changed")
                return _validate_response(saved["response"])
            record = {
                "schema_version": 1,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "identity_sha256": identity_sha,
                "model_contract": model_contract,
                "model_contract_sha256": contract_sha,
                "request_sha256": request_sha,
                "cache_key_sha256": cache_key,
                "metadata": public_metadata,
                "requested_model": model,
                "request": request,
            }
            try:
                response = client.chat.completions.create(**request)
                payload = _without_private_fields(response.model_dump(mode="json"))
                record["response"] = payload
                record["response_sha256"] = content_hash(payload)
                record["returned_model"] = payload.get("model")
                validated = _validate_response(payload)
            except Exception as exc:
                # Exception bodies can include credentials or HTTP headers.
                error = {"type": type(exc).__name__}
                status = getattr(exc, "status_code", None)
                if type(status) is int:
                    error["status_code"] = status
                contract_error = (
                    isinstance(exc, CrossModelTransportError)
                    and str(exc) in _SAFE_CONTRACT_ERRORS
                )
                if contract_error:
                    error["message"] = str(exc)
                record.update(status="error", error=error)
                _atomic_gzip(directory / "errors" / f"{cache_key}_{uuid4().hex}.json.gz", record)
                if contract_error:
                    raise
                raise CrossModelTransportError(
                    f"Completion request failed ({type(exc).__name__})"
                ) from None
            record["status"] = "complete"
            _atomic_gzip(cache_path, record)
            return validated

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
