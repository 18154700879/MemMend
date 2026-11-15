"""Monkey-patch OpenAI client to count LLM calls and tokens."""

import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import openai.resources.chat.completions
import openai.resources.responses.responses

_lock = threading.Lock()
_stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
_stats_by_model: dict[str, dict[str, int]] = defaultdict(
    lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
)
_original_create = None
_original_async_create = None
_original_responses_create = None
_original_responses_async_create = None
_original_responses_parse = None
_original_responses_async_parse = None
_observer: Callable[[dict[str, Any]], None] | None = None


def _notify_observer() -> None:
    with _lock:
        observer = _observer
    if observer is not None:
        observer(snapshot())


def _record_usage(
    prompt_tokens: int, completion_tokens: int, model: str | None = None
) -> None:
    """Record token usage in both aggregate and per-model stats."""
    with _lock:
        _stats["prompt_tokens"] += prompt_tokens
        _stats["completion_tokens"] += completion_tokens
        if model:
            _stats_by_model[model]["prompt_tokens"] += prompt_tokens
            _stats_by_model[model]["completion_tokens"] += completion_tokens


def _record_call(model: str | None = None) -> None:
    """Record a single LLM call in both aggregate and per-model stats."""
    with _lock:
        _stats["calls"] += 1
        if model:
            _stats_by_model[model]["calls"] += 1


class _StreamWrapper:
    """Wrap a streaming response to capture usage from the final chunk."""

    def __init__(self, stream, model: str | None = None):
        self._stream = stream
        self._model = model

    def __iter__(self):
        for chunk in self._stream:
            if chunk.usage:
                _record_usage(
                    chunk.usage.prompt_tokens or 0,
                    chunk.usage.completion_tokens or 0,
                    self._model,
                )
                _notify_observer()
            yield chunk

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *args):
        return self._stream.__exit__(*args)


class _AsyncStreamWrapper:
    """Wrap an async streaming response to capture usage from the final chunk."""

    def __init__(self, stream, model: str | None = None):
        self._stream = stream
        self._model = model

    async def __aiter__(self):
        async for chunk in self._stream:
            if chunk.usage:
                _record_usage(
                    chunk.usage.prompt_tokens or 0,
                    chunk.usage.completion_tokens or 0,
                    self._model,
                )
                _notify_observer()
            yield chunk

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self._stream.__aexit__(*args)


def _extract_usage(response, model: str | None = None) -> None:
    """Extract and record token usage from any OpenAI response format."""
    usage = getattr(response, "usage", None)
    if not usage:
        return
    # Chat Completions API uses prompt_tokens/completion_tokens
    # Responses API uses input_tokens/output_tokens
    prompt = getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0
    if prompt or completion:
        _record_usage(prompt, completion, model)


def _tracked_create(*args, **kwargs):
    model = kwargs.get("model")
    is_stream = kwargs.get("stream", False)

    # For streaming: request usage in final chunk
    if is_stream:
        kwargs.setdefault("stream_options", {})["include_usage"] = True

    response = _original_create(*args, **kwargs)

    _record_call(model)

    if is_stream:
        return _StreamWrapper(response, model)

    _extract_usage(response, model)
    _notify_observer()
    return response


async def _tracked_async_create(*args, **kwargs):
    model = kwargs.get("model")
    is_stream = kwargs.get("stream", False)

    # For streaming: request usage in final chunk
    if is_stream:
        kwargs.setdefault("stream_options", {})["include_usage"] = True

    response = await _original_async_create(*args, **kwargs)

    _record_call(model)

    if is_stream:
        return _AsyncStreamWrapper(response, model)

    _extract_usage(response, model)
    _notify_observer()
    return response


# ---------------------------------------------------------------------------
# Responses API wrappers (responses.create / responses.parse)
# ---------------------------------------------------------------------------


def _tracked_responses_create(*args, **kwargs):
    model = kwargs.get("model")
    response = _original_responses_create(*args, **kwargs)
    _record_call(model)
    _extract_usage(response, model)
    _notify_observer()
    return response


async def _tracked_responses_async_create(*args, **kwargs):
    model = kwargs.get("model")
    response = await _original_responses_async_create(*args, **kwargs)
    _record_call(model)
    _extract_usage(response, model)
    _notify_observer()
    return response


def _tracked_responses_parse(*args, **kwargs):
    model = kwargs.get("model")
    response = _original_responses_parse(*args, **kwargs)
    _record_call(model)
    _extract_usage(response, model)
    _notify_observer()
    return response


async def _tracked_responses_async_parse(*args, **kwargs):
    model = kwargs.get("model")
    response = await _original_responses_async_parse(*args, **kwargs)
    _record_call(model)
    _extract_usage(response, model)
    _notify_observer()
    return response


def start():
    """Patch OpenAI client (sync and async) to start tracking."""
    global _original_create, _original_async_create
    global _original_responses_create, _original_responses_async_create
    global _original_responses_parse, _original_responses_async_parse

    # Chat Completions API
    if _original_create is None:
        _original_create = openai.resources.chat.completions.Completions.create
        openai.resources.chat.completions.Completions.create = _tracked_create
    if _original_async_create is None:
        _original_async_create = (
            openai.resources.chat.completions.AsyncCompletions.create
        )
        openai.resources.chat.completions.AsyncCompletions.create = (
            _tracked_async_create
        )

    # Responses API (used by e.g. graphiti-core)
    responses = openai.resources.responses.responses.Responses
    async_responses = openai.resources.responses.responses.AsyncResponses

    if _original_responses_create is None:
        _original_responses_create = responses.create
        responses.create = _tracked_responses_create
    if _original_responses_async_create is None:
        _original_responses_async_create = async_responses.create
        async_responses.create = _tracked_responses_async_create
    if _original_responses_parse is None:
        _original_responses_parse = responses.parse
        responses.parse = _tracked_responses_parse
    if _original_responses_async_parse is None:
        _original_responses_async_parse = async_responses.parse
        async_responses.parse = _tracked_responses_async_parse


def get_stats():
    """Return current aggregate stats dict."""
    with _lock:
        return {
            "calls": _stats["calls"],
            "prompt_tokens": _stats["prompt_tokens"],
            "completion_tokens": _stats["completion_tokens"],
            "total_tokens": _stats["prompt_tokens"] + _stats["completion_tokens"],
        }


def get_stats_by_model() -> dict[str, dict[str, int]]:
    """Return per-model stats dict.

    Returns:
        {"gpt-4.1": {"calls": N, "prompt_tokens": N, ...}, ...}
    """
    with _lock:
        result = {}
        for model, s in _stats_by_model.items():
            result[model] = {
                "calls": s["calls"],
                "prompt_tokens": s["prompt_tokens"],
                "completion_tokens": s["completion_tokens"],
                "total_tokens": s["prompt_tokens"] + s["completion_tokens"],
            }
        return result


def snapshot() -> dict[str, Any]:
    """Return one consistent aggregate and per-model snapshot."""
    with _lock:
        aggregate = {
            "calls": _stats["calls"],
            "prompt_tokens": _stats["prompt_tokens"],
            "completion_tokens": _stats["completion_tokens"],
        }
        aggregate["total_tokens"] = (
            aggregate["prompt_tokens"] + aggregate["completion_tokens"]
        )
        by_model = {
            model: {
                "calls": stats["calls"],
                "prompt_tokens": stats["prompt_tokens"],
                "completion_tokens": stats["completion_tokens"],
                "total_tokens": stats["prompt_tokens"]
                + stats["completion_tokens"],
            }
            for model, stats in _stats_by_model.items()
        }
    return {"schema_version": 1, "aggregate": aggregate, "by_model": by_model}


def restore(payload: dict[str, Any]) -> None:
    """Replace counters from a validated checkpoint snapshot."""
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported token snapshot schema")
    aggregate = payload.get("aggregate")
    by_model = payload.get("by_model")
    if not isinstance(aggregate, dict) or not isinstance(by_model, dict):
        raise ValueError("Invalid token snapshot")

    def validated(stats: dict, label: str) -> dict[str, int]:
        required = ("calls", "prompt_tokens", "completion_tokens")
        if any(type(stats.get(key)) is not int or stats[key] < 0 for key in required):
            raise ValueError(f"Invalid token counters for {label}")
        total = stats["prompt_tokens"] + stats["completion_tokens"]
        if stats.get("total_tokens", total) != total:
            raise ValueError(f"Invalid token total for {label}")
        return {key: stats[key] for key in required}

    restored_aggregate = validated(aggregate, "aggregate")
    restored_models = {}
    for model, stats in by_model.items():
        if not isinstance(model, str) or not model or not isinstance(stats, dict):
            raise ValueError("Invalid per-model token snapshot")
        restored_models[model] = validated(stats, model)
    for key in ("calls", "prompt_tokens", "completion_tokens"):
        if sum(stats[key] for stats in restored_models.values()) > restored_aggregate[key]:
            raise ValueError("Per-model token counters exceed aggregate counters")
    with _lock:
        _stats.update(restored_aggregate)
        _stats_by_model.clear()
        for model, stats in restored_models.items():
            _stats_by_model[model].update(stats)


def set_observer(observer: Callable[[dict[str, Any]], None] | None) -> None:
    """Set a callback invoked after completed tracked responses."""
    global _observer
    with _lock:
        _observer = observer


def reset():
    """Reset counters and detach any snapshot observer."""
    global _observer
    with _lock:
        _stats["calls"] = 0
        _stats["prompt_tokens"] = 0
        _stats["completion_tokens"] = 0
        _stats_by_model.clear()
        _observer = None
