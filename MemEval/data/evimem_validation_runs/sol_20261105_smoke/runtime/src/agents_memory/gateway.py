"""OpenAI-compatible gateway clients with role-specific credential rotation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx
from openai import OpenAI

_POOL_REGISTRY: dict[tuple[str, str], "CredentialPool"] = {}
_POOL_REGISTRY_LOCK = threading.Lock()
_PACER_REGISTRY: dict[tuple[str, str, float], "RequestPacer"] = {}
_PACER_REGISTRY_LOCK = threading.Lock()
_ENDPOINT_SUFFIXES = ("/chat/completions", "/responses", "/embeddings")
_ROLE_CREDENTIAL_ENVS = (
    ("RETRIEVAL_AGENT_API_KEYS", "RETRIEVAL_AGENT_API_KEY"),
    ("READER_API_KEYS", "READER_API_KEY"),
    ("EMBEDDING_API_KEYS", "EMBEDDING_API_KEY"),
    ("EVALUATOR_API_KEYS", "EVALUATOR_API_KEY"),
)


class GatewayConfigurationError(RuntimeError):
    """Raised when a gateway role is not configured correctly."""


class RequestPacer:
    """Space physical HTTP attempts, including SDK retries, without bursts."""

    def __init__(self, requests_per_minute: float) -> None:
        if not math.isfinite(requests_per_minute) or requests_per_minute <= 0:
            raise GatewayConfigurationError("Request pacing must be finite and positive")
        self.interval = 60.0 / requests_per_minute
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delay = self._next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next = time.monotonic() + self.interval


class CredentialPool:
    def __init__(self, *, keys_env: str, single_env: str) -> None:
        self.keys_env = _validate_env_name(keys_env)
        self.single_env = _validate_env_name(single_env)
        keys = load_credentials(keys_env=self.keys_env, single_env=self.single_env)
        if not keys:
            raise GatewayConfigurationError(
                f"Missing API credentials via env {self.keys_env} or {self.single_env}"
            )
        self._keys = tuple(keys)
        self._cycle = itertools.cycle(self._keys)
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self._keys)

    def matches_environment(self) -> bool:
        return self._keys == tuple(
            load_credentials(keys_env=self.keys_env, single_env=self.single_env)
        )

    def next(self) -> str:
        with self._lock:
            return next(self._cycle)


def _validate_env_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Credential environment name must be non-empty")
    return value.strip()


def _split_keys(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace("\n", ",").split(",") if item.strip()]


def load_credentials(*, keys_env: str, single_env: str) -> list[str]:
    pooled = _split_keys(os.getenv(_validate_env_name(keys_env), ""))
    if pooled:
        return pooled
    single = os.getenv(_validate_env_name(single_env), "").strip()
    return [single] if single else []


def get_credential_pool(*, keys_env: str, single_env: str) -> CredentialPool:
    key = (_validate_env_name(keys_env), _validate_env_name(single_env))
    with _POOL_REGISTRY_LOCK:
        pool = _POOL_REGISTRY.get(key)
        if pool is None or not pool.matches_environment():
            pool = CredentialPool(keys_env=key[0], single_env=key[1])
            _POOL_REGISTRY[key] = pool
        return pool


def redact_credentials(text: str) -> str:
    credentials: set[str] = set()
    with _POOL_REGISTRY_LOCK:
        environment_pairs = set(_POOL_REGISTRY)
        for pool in _POOL_REGISTRY.values():
            credentials.update(pool._keys)
    environment_pairs.update(_ROLE_CREDENTIAL_ENVS)
    for keys_env, single_env in environment_pairs:
        credentials.update(load_credentials(keys_env=keys_env, single_env=single_env))
    redacted = str(text)
    for credential in sorted(credentials, key=len, reverse=True):
        redacted = redacted.replace(credential, "[REDACTED]")
    return redacted


def normalize_openai_base_url(value: str) -> str:
    raw = value.strip()
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise GatewayConfigurationError("Gateway base URL must use HTTP or HTTPS")
    if parsed.username or parsed.password:
        raise GatewayConfigurationError("Gateway base URL must not contain credentials")
    path = parsed.path.rstrip("/")
    for suffix in _ENDPOINT_SUFFIXES:
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


@dataclass(frozen=True)
class RoleConfig:
    role: str
    model: str
    base_url: str
    keys_env: str
    single_env: str
    timeout_seconds: float
    max_retries: int
    pool_size: int
    requests_per_minute: float = 0.0

    def public_dict(self) -> dict:
        return asdict(self)


def resolve_role_config(
    role: str,
    *,
    model: str,
    base_url_env: str,
    keys_env: str,
    single_env: str,
    default_base_url: str | None = None,
) -> RoleConfig:
    base_url = os.getenv(base_url_env) or os.getenv("GATEWAY_BASE_URL") or default_base_url
    if not base_url:
        raise GatewayConfigurationError(
            f"Missing {role} base URL via env {base_url_env} or GATEWAY_BASE_URL"
        )
    try:
        timeout_seconds = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "600"))
        max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
        requests_per_minute = float(os.getenv(f"OPENAI_{role.upper()}_REQUESTS_PER_MINUTE", "0"))
    except ValueError as err:
        raise GatewayConfigurationError("Invalid gateway timeout or retry setting") from err
    if timeout_seconds <= 0 or max_retries < 0:
        raise GatewayConfigurationError("Gateway timeout must be positive and retries non-negative")
    if not math.isfinite(requests_per_minute) or requests_per_minute < 0:
        raise GatewayConfigurationError("Request pacing must be finite and non-negative")
    pool = get_credential_pool(keys_env=keys_env, single_env=single_env)
    return RoleConfig(
        role=role,
        model=model,
        base_url=normalize_openai_base_url(base_url),
        keys_env=keys_env,
        single_env=single_env,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        pool_size=pool.size,
        requests_per_minute=requests_per_minute,
    )


def create_openai_client(config: RoleConfig) -> OpenAI:
    pool = get_credential_pool(keys_env=config.keys_env, single_env=config.single_env)
    pacer = None
    if config.requests_per_minute:
        key = (config.base_url, config.model, config.requests_per_minute)
        with _PACER_REGISTRY_LOCK:
            if key not in _PACER_REGISTRY:
                _PACER_REGISTRY[key] = RequestPacer(config.requests_per_minute)
            pacer = _PACER_REGISTRY[key]

    def rotate_authorization(request: httpx.Request) -> None:
        if pacer is not None:
            pacer.wait()
        request.headers["Authorization"] = f"Bearer {pool.next()}"

    timeout = httpx.Timeout(config.timeout_seconds)
    http_client = httpx.Client(
        event_hooks={"request": [rotate_authorization]},
        timeout=timeout,
    )
    return OpenAI(
        api_key="credential-pool-managed",
        base_url=config.base_url,
        timeout=timeout,
        max_retries=config.max_retries,
        http_client=http_client,
    )


def response_message_text(message: object) -> str:
    """Extract text from OpenAI-compatible content and reasoning fields."""
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            value = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        if parts:
            return "\n".join(parts)
    for field in ("reasoning", "reasoning_content"):
        value = getattr(message, field, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def chat_completion_kwargs(
    *,
    model: str,
    messages: list[dict],
    max_output_tokens: int | None,
    json_mode: bool = False,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    kwargs: dict = {"model": model, "messages": messages}
    if model.lower().startswith("gpt-5"):
        if max_output_tokens is not None:
            kwargs["max_completion_tokens"] = max_output_tokens
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
    else:
        if max_output_tokens is not None:
            kwargs["max_tokens"] = max_output_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return kwargs


def configuration_fingerprint(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
