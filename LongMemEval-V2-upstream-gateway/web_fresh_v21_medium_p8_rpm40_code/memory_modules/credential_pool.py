from __future__ import annotations

import itertools
import os
import threading

import httpx


_POOL_REGISTRY: dict[tuple[str, str], "CredentialPool"] = {}
_POOL_REGISTRY_LOCK = threading.Lock()


class CredentialPool:
    def __init__(self, *, keys_env: str, single_env: str) -> None:
        self.keys_env = _validate_env_name(keys_env)
        self.single_env = _validate_env_name(single_env)
        keys = load_credentials(keys_env=self.keys_env, single_env=self.single_env)
        if not keys:
            raise RuntimeError(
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


def get_credential_pool(*, keys_env: str, single_env: str) -> CredentialPool:
    key = (_validate_env_name(keys_env), _validate_env_name(single_env))
    with _POOL_REGISTRY_LOCK:
        pool = _POOL_REGISTRY.get(key)
        if pool is None or not pool.matches_environment():
            pool = CredentialPool(keys_env=key[0], single_env=key[1])
            _POOL_REGISTRY[key] = pool
        return pool


def _validate_env_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Credential environment name must be non-empty")
    return value.strip()


def _split_keys(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace("\n", ",").split(",") if item.strip()]


def load_credentials(*, keys_env: str, single_env: str) -> list[str]:
    keys_name = _validate_env_name(keys_env)
    single_name = _validate_env_name(single_env)
    pooled = _split_keys(os.getenv(keys_name, ""))
    if pooled:
        return pooled
    single = os.getenv(single_name, "").strip()
    return [single] if single else []


def redact_credentials(text: str, *, keys_env: str, single_env: str) -> str:
    key = (_validate_env_name(keys_env), _validate_env_name(single_env))
    credentials = set(load_credentials(keys_env=key[0], single_env=key[1]))
    with _POOL_REGISTRY_LOCK:
        pool = _POOL_REGISTRY.get(key)
        if pool is not None:
            credentials.update(pool._keys)
    redacted = text
    for credential in sorted(credentials, key=len, reverse=True):
        redacted = redacted.replace(credential, "[REDACTED]")
    return redacted


def make_async_http_client(
    *,
    keys_env: str,
    single_env: str,
    timeout: httpx.Timeout,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    pool = get_credential_pool(keys_env=keys_env, single_env=single_env)

    async def rotate_authorization(request: httpx.Request) -> None:
        request.headers["Authorization"] = f"Bearer {pool.next()}"

    kwargs: dict[str, object] = {
        "event_hooks": {"request": [rotate_authorization]},
        "timeout": timeout,
    }
    if transport is not None:
        kwargs["transport"] = transport
    return httpx.AsyncClient(**kwargs)


def make_sync_http_client(
    *,
    keys_env: str,
    single_env: str,
    timeout: httpx.Timeout,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    pool = get_credential_pool(keys_env=keys_env, single_env=single_env)

    def rotate_authorization(request: httpx.Request) -> None:
        request.headers["Authorization"] = f"Bearer {pool.next()}"

    kwargs: dict[str, object] = {
        "event_hooks": {"request": [rotate_authorization]},
        "timeout": timeout,
    }
    if transport is not None:
        kwargs["transport"] = transport
    return httpx.Client(**kwargs)
