import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory.propmem_profiles import resolve_propmem_profile


def _load_probe():
    path = Path(__file__).parents[1] / "scripts" / "probe_propmem_gateway.py"
    spec = importlib.util.spec_from_file_location("probe_propmem_gateway", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_probe_runs_roles_in_order(monkeypatch):
    probe = _load_probe()
    profile = resolve_propmem_profile("published", environ={})
    configs = [
        SimpleNamespace(
            role=role,
            model=model,
            base_url="https://example.test/v1",
            pool_size=5,
        )
        for role, model in (
            ("extraction", profile.extraction_model),
            ("reader", profile.reader_model),
            ("embedding", profile.embedding_model),
            ("evaluator", profile.judge_model),
        )
    ]
    calls = []

    class Client:
        def __init__(self, role):
            self.role = role
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._chat)
            )
            self.embeddings = SimpleNamespace(create=self._embed)

        def _chat(self, **kwargs):
            calls.append((self.role, kwargs))
            return SimpleNamespace(choices=[object()])

        def _embed(self, **kwargs):
            calls.append((self.role, kwargs))
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0])])

        def close(self):
            pass

    monkeypatch.setattr(probe, "_role_configs", lambda *_args, **_kwargs: configs)
    monkeypatch.setattr(
        probe, "create_openai_client", lambda config: Client(config.role)
    )

    results = probe.probe_profile(profile)

    assert [result["role"] for result in results] == [
        "extraction",
        "reader",
        "embedding",
        "evaluator",
    ]
    assert [role for role, _kwargs in calls] == [
        "extraction",
        "reader",
        "embedding",
        "evaluator",
    ]
    assert calls[0][1]["response_format"] == {"type": "json_object"}
    assert calls[1][1]["max_tokens"] == 64


def test_probe_can_skip_judge(monkeypatch):
    probe = _load_probe()
    profile = resolve_propmem_profile("published", environ={})
    monkeypatch.setenv("GATEWAY_BASE_URL", "https://example.test/v1")
    for plural, singular in (
        ("RETRIEVAL_AGENT_API_KEYS", "RETRIEVAL_AGENT_API_KEY"),
        ("READER_API_KEYS", "READER_API_KEY"),
        ("EMBEDDING_API_KEYS", "EMBEDDING_API_KEY"),
    ):
        monkeypatch.setenv(plural, "test-key")
        monkeypatch.delenv(singular, raising=False)
    configs = probe._role_configs(profile, include_judge=False)
    assert [config.role for config in configs] == [
        "extraction",
        "reader",
        "embedding",
    ]


def test_probe_stops_at_first_failure_and_redacts(monkeypatch):
    probe = _load_probe()
    profile = resolve_propmem_profile("published", environ={})
    configs = [
        SimpleNamespace(
            role="extraction",
            model=profile.extraction_model,
            base_url="https://example.test/v1",
            pool_size=1,
        ),
        SimpleNamespace(
            role="reader",
            model=profile.reader_model,
            base_url="https://example.test/v1",
            pool_size=1,
        ),
    ]
    created = []

    class Client:
        def __init__(self, role):
            self.role = role
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._chat)
            )

        def _chat(self, **kwargs):
            raise RuntimeError("secret-token unavailable")

        def close(self):
            pass

    monkeypatch.setattr(probe, "_role_configs", lambda *_args, **_kwargs: configs)
    monkeypatch.setattr(
        probe,
        "create_openai_client",
        lambda config: created.append(config.role) or Client(config.role),
    )
    monkeypatch.setattr(
        probe,
        "redact_credentials",
        lambda text: text.replace("secret-token", "[REDACTED]"),
    )

    with pytest.raises(RuntimeError, match=r"\[REDACTED\]"):
        probe.probe_profile(profile)
    assert created == ["extraction"]
