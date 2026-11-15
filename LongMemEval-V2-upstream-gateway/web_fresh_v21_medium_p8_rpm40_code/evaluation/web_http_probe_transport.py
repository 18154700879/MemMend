"""Independent requests/SDK transport probes; no answers or response bodies saved.

JSON-envelope health is separate from a complete model answer. A reasoning-only
or token-limited response can establish a working transport path. SDK raw mode
buffers response bytes, so it cannot measure first network-chunk delivery.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import math
import time
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx
import requests
from openai import AsyncOpenAI

from evaluation import harness
from evaluation.probe_review_http import (FINISH_REASONS, ID_HEADERS, ResponseStats,
                                          content_type, safe_id, utc_now)


def request_body(args, messages, *, stream=None) -> dict[str, Any]:
    """Flatten precisely the production builder's JSON body, preserving defaults."""
    body = copy.deepcopy(harness.build_reader_request(args, messages))
    extra = body.pop("extra_body", None)
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("extra_body_must_be_object")
        body.update(extra)  # SDK extra_body has the same override precedence.
    body.pop("timeout", None)
    if stream is not None:
        if type(stream) is not bool:
            raise ValueError("stream_must_be_boolean")
        body["stream"] = stream
    return body


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _wire(body) -> dict[str, Any]:
    result = {"body_sha256": None, "json_sha256": None, "body_bytes": None}
    if isinstance(body, str):
        body = body.encode("utf-8")
    if not isinstance(body, bytes):
        return result
    result.update(body_sha256=hashlib.sha256(body).hexdigest(), body_bytes=len(body))
    try:
        result["json_sha256"] = hashlib.sha256(_canonical(json.loads(body))).hexdigest()
    except (ValueError, TypeError, RecursionError):
        pass
    return result


def _endpoint(url: str) -> str:
    """A single explicit endpoint is required for a controlled route comparison."""
    if not isinstance(url, str):
        raise ValueError("invalid_chat_completions_url")
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or not parsed.path.endswith("/chat/completions")):
        raise ValueError("expected_explicit_chat_completions_url_without_credentials_or_query")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path[:-len("/chat/completions")], "", ""))


def _safe_url(url, secrets) -> str | None:
    if not isinstance(url, str):
        url = str(url) if isinstance(url, httpx.URL) else None
    if url is None:
        return None
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if ":" in host:
            host = "[" + host + "]"
        if parsed.port is not None:
            host += ":" + str(parsed.port)
        value = urlunsplit((parsed.scheme, host, parsed.path, "", ""))
    except ValueError:
        return None
    for _ in range(3):
        value = unquote(value)
    for secret in secrets:
        if secret:
            value = value.replace(secret, "[REDACTED]")
    return value


def _secrets(credential, values):
    return tuple(dict.fromkeys([credential] + [v for v in values if isinstance(v, str) and v]))


def _timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_must_be_positive_finite_seconds")
    return float(timeout)


def _result(name, body, timeout):
    return {"transport": name, "started_at_utc": utc_now(), "requested_streaming": body.get("stream") is True,
            "request_stream_field": body.get("stream", "omitted"), "headers_seconds": None,
            "first_delivered_chunk_seconds": None, "http_status": None, "request_ids": {},
            "content_type": None, "actual_request_url": None,
            "authorization_matches_selected_credential": None,
            "wire_request": _wire(None), "response_envelope_valid": False,
            "timeout_seconds": timeout, "sdk_retries": 0, "transport_attempts": 1}


def _metadata(response, result, elapsed, secrets):
    result.update(http_status=response.status_code,
                  content_type=content_type(response.headers.get("content-type", "")))
    if result["headers_seconds"] is None:
        result["headers_seconds"] = elapsed
    result["request_ids"] = {key: safe_id(response.headers.get(key), secrets)
                             for key in ID_HEADERS if response.headers.get(key)}


def _observe_wire(request, result, secrets):
    if request is None:
        return
    result["actual_request_url"] = _safe_url(getattr(request, "url", None), secrets)
    headers = getattr(request, "headers", {})
    result["authorization_matches_selected_credential"] = (
        headers.get("authorization") == "Bearer " + secrets[0])
    body = getattr(request, "body", None) if isinstance(request, requests.PreparedRequest) else getattr(request, "content", None)
    result["wire_request"] = _wire(body)
    extensions = getattr(request, "extensions", {})
    timeout = extensions.get("timeout") if isinstance(extensions, dict) else None
    if isinstance(timeout, dict):
        result["effective_request_timeout"] = {key: timeout[key] for key in ("connect", "read", "write", "pool")
            if key in timeout and (timeout[key] is None or type(timeout[key]) in {int, float})}


def _set_response_mode(stats, result):
    if result["content_type"] == "text/event-stream":
        stats.streaming = True
    elif result["content_type"] in {"application/json", "application/problem+json"}:
        stats.streaming = False


def _feed(stats, result, chunk, elapsed):
    if not stats.data["body_bytes"] and result["content_type"] not in {"application/json", "application/problem+json", "text/event-stream"}:
        prefix = chunk.lstrip()
        if prefix.startswith((b"{", b"[")):
            stats.streaming = False
        elif prefix.startswith((b"data:", b":")):
            stats.streaming = True
    stats.feed(chunk, elapsed)


def _envelope_valid(stats, result):
    if result["http_status"] != 200 or stats.data["upstream_error"] or stats.data["malformed_events"]:
        return False
    if stats.streaming:
        return bool(stats.data["done_marker"] and stats.data["finish_reason"] in FINISH_REASONS)
    try:
        body = json.loads(stats.body)
    except (ValueError, TypeError, RecursionError):
        return False
    return isinstance(body, dict) and isinstance(body.get("choices"), list) and "error" not in body


def _finish(stats, result, started, failure, *, buffered):
    elapsed = time.monotonic() - started
    result.update(stats.finish(elapsed), elapsed_seconds=elapsed, response_streaming=stats.streaming)
    result["response_envelope_valid"] = _envelope_valid(stats, result)
    if failure:
        result.update(status=failure, complete=False)
    elif result["http_status"] != 200:
        result.update(status="http_error", complete=False)
    elif result["requested_streaming"] and not stats.streaming:
        result.update(status="stream_not_returned", complete=False)
    if buffered:
        # ResponseStats parsed one buffered blob. Its generated byte/event times
        # are parse times and must never masquerade as network measurements.
        for key in ("first_body_byte_seconds", "last_body_byte_seconds", "first_event_seconds",
                    "first_content_seconds", "first_reasoning_seconds"):
            result[key] = None
    return result, "".join(stats.content)


def requests_probe(url, credential, body, *, timeout, secrets=()):
    """One requests.post; stream=True controls delivery, not the JSON stream flag."""
    _endpoint(url)
    timeout = _timeout(timeout)
    secrets = _secrets(credential, secrets)
    body = copy.deepcopy(body)
    started = time.monotonic()
    result = _result("requests", body, timeout)
    result.update(first_chunk_observable=True, timeout_policy={
        "connect_seconds": min(15.0, timeout), "read_seconds": timeout,
        "hard_total_deadline": False,
        "note": "requests read timeout is an inactivity timeout, not a hard total timeout; "
                "the elapsed budget is checked after library-delivered chunks."},
        chunk_size=10240, timing_note="First chunk is iter_content delivery; buffering may delay it beyond the first network byte.")
    stats, response, failure = ResponseStats(body.get("stream") is True, secrets), None, None
    try:
        response = requests.post(url, json=body, stream=True,
            headers={"Authorization": "Bearer " + credential}, timeout=(min(15.0, timeout), timeout))
        _observe_wire(getattr(response, "request", None), result, secrets)
        _metadata(response, result, time.monotonic() - started, secrets)
        _set_response_mode(stats, result)
        if time.monotonic() - started >= timeout:
            failure = "elapsed_budget_exceeded"
        for chunk in (() if failure else response.iter_content(chunk_size=10240)):
            elapsed = time.monotonic() - started
            if chunk:
                if result["first_delivered_chunk_seconds"] is None:
                    result["first_delivered_chunk_seconds"] = elapsed
                _feed(stats, result, chunk, elapsed)
            if stats.streaming and stats.data["done_marker"]:
                break
            if elapsed >= timeout:
                failure = "elapsed_budget_exceeded"
                break
    except Exception as exc:
        result["error_type"] = safe_id(type(exc).__name__, secrets)
        failure = "client_timeout" if isinstance(exc, requests.Timeout) else "request_failed"
        error_response = getattr(exc, "response", None)
        if error_response is not None:
            _metadata(error_response, result, time.monotonic() - started, secrets)
            _observe_wire(getattr(error_response, "request", None), result, secrets)
        else:
            _observe_wire(getattr(exc, "request", None), result, secrets)
    finally:
        if response is not None:
            response.close()
    if result["http_status"] is not None and result["http_status"] != 200:
        failure = "http_error"
    return _finish(stats, result, started, failure, buffered=False)


async def sdk_raw_probe(url, credential, body, *, timeout, secrets=()):
    """One production-style raw SDK create, with SDK retries disabled."""
    base_url = _endpoint(url)
    timeout = _timeout(timeout)
    secrets = _secrets(credential, secrets)
    body = copy.deepcopy(body)
    started = time.monotonic()
    result = _result("sdk_raw", body, timeout)
    result.update(first_chunk_observable=False, body_available_seconds=None,
        timeout_policy={"connect_seconds": timeout, "read_seconds": timeout,
                        "outer_asyncio_timeout_seconds": timeout, "hard_total_deadline": False,
                        "note": "asyncio.wait_for enforces an overall cancellation budget; cancellation and cleanup can finish later."},
        timing_note="with_raw_response body is inspected after buffering; first chunk/content arrival is not observable.")
    stats, failure = ResponseStats(body.get("stream") is True, secrets), None

    async def observe_request(request):
        _observe_wire(request, result, secrets)

    async def observe_response(response):
        _metadata(response, result, time.monotonic() - started, secrets)

    http_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout),
                                   event_hooks={"request": [observe_request], "response": [observe_response]})
    client = AsyncOpenAI(base_url=base_url, api_key=credential, max_retries=0, http_client=http_client)

    async def read_response():
        # Older SDKs lack e.g. reasoning_effort/max_completion_tokens. Preserve
        # the same JSON by routing only those keys through extra_body.
        parameters = set(inspect.signature(client.chat.completions.create).parameters)
        parameters -= {"self", "extra_body", "extra_headers", "extra_query", "timeout"}
        request = {key: value for key, value in body.items() if key in parameters}
        extra = {key: value for key, value in body.items() if key not in parameters}
        if extra:
            request["extra_body"] = extra
        request["timeout"] = timeout
        raw = await client.chat.completions.with_raw_response.create(**request)
        response = raw.http_response
        _metadata(response, result, time.monotonic() - started, secrets)
        _set_response_mode(stats, result)
        content = await response.aread()
        result["body_available_seconds"] = time.monotonic() - started
        _feed(stats, result, content, result["body_available_seconds"])

    try:
        await asyncio.wait_for(read_response(), timeout=timeout)
    except asyncio.CancelledError:
        failure = "interrupted"
    except Exception as exc:
        failure = "client_timeout" if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)) or type(exc).__name__ == "APITimeoutError" else "request_failed"
        result["error_type"] = safe_id(type(exc).__name__, secrets)
        response = getattr(exc, "response", None)
        if response is not None:
            _metadata(response, result, time.monotonic() - started, secrets)
            _set_response_mode(stats, result)
            failure = "http_error"
            try:
                content = response.content
                result["http_error_body_bytes"] = len(content)
                _feed(stats, result, content, time.monotonic() - started)
            except (httpx.ResponseNotRead, ValueError, TypeError):
                pass
    finally:
        await client.close()
    return _finish(stats, result, started, failure, buffered=True)
