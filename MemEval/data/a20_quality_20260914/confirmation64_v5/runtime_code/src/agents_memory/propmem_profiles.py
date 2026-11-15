"""Frozen model and completion profiles for PropMem evaluations."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class CompletionBehavior:
    max_output_tokens: int
    json_mode: bool
    temperature: float | None
    retry_delays: tuple[int, ...] = (0,)
    require_json_answer: bool = False

    def public_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PropMemProfile:
    name: str
    extraction_model: str
    reader_model: str
    embedding_model: str
    judge_model: str
    extraction: CompletionBehavior
    answer: CompletionBehavior
    answer_concurrency: int
    judge_concurrency: int = 1

    def public_dict(self) -> dict:
        return {
            "profile": self.name,
            "extraction_model": self.extraction_model,
            "reader_model": self.reader_model,
            "embedding_model": self.embedding_model,
            "judge_model": self.judge_model,
            "request_behavior": {
                "extraction": self.extraction.public_dict(),
                "answer": self.answer.public_dict(),
            },
            "execution": {
                "answer_concurrency": self.answer_concurrency,
                "judge_concurrency": self.judge_concurrency,
            },
        }


_PUBLISHED_EXTRACTION = CompletionBehavior(
    max_output_tokens=8192,
    json_mode=True,
    temperature=0.1,
)
_PUBLISHED_ANSWER = CompletionBehavior(
    max_output_tokens=500,
    json_mode=True,
    temperature=0.1,
    require_json_answer=True,
)

_PUBLISHED = PropMemProfile(
    name="published",
    extraction_model="gpt-4.1-mini",
    reader_model="gpt-4.1-mini",
    embedding_model="text-embedding-3-small",
    judge_model="gpt-5.2",
    extraction=_PUBLISHED_EXTRACTION,
    answer=_PUBLISHED_ANSWER,
    answer_concurrency=1,
)

_PUBLISHED_CONCURRENT = PropMemProfile(
    name="published_concurrent",
    extraction_model="gpt-4.1-mini",
    reader_model="gpt-4.1-mini",
    embedding_model="text-embedding-3-small",
    judge_model="gpt-5.2",
    extraction=_PUBLISHED_EXTRACTION,
    answer=_PUBLISHED_ANSWER,
    answer_concurrency=10,
    judge_concurrency=10,
)


def _positive_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as err:
        raise ValueError(f"{name} must be an integer") from err
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _internal_gateway(environ: Mapping[str, str]) -> PropMemProfile:
    return PropMemProfile(
        name="internal_gateway",
        extraction_model="gpt-5.4-mini",
        reader_model="userprofile_reader_3",
        embedding_model="userprofile_gotchas",
        judge_model="gpt-5.2",
        extraction=CompletionBehavior(
            max_output_tokens=8192,
            json_mode=True,
            temperature=0.1,
        ),
        answer=CompletionBehavior(
            max_output_tokens=_positive_int(environ, "READER_MAX_TOKENS", 16384),
            json_mode=False,
            temperature=None,
            retry_delays=(0, 2, 4, 8),
        ),
        answer_concurrency=_positive_int(environ, "READER_CONCURRENCY", 10),
    )


def validate_profile_model_environment(
    profile: PropMemProfile,
    *,
    environ: Mapping[str, str] | None = None,
) -> None:
    env = os.environ if environ is None else environ
    expected = {
        "RETRIEVAL_AGENT_MODEL": profile.extraction_model,
        "READER_MODEL": profile.reader_model,
        "EMBEDDING_MODEL": profile.embedding_model,
        "EVALUATOR_MODEL": profile.judge_model,
    }
    conflicts = [
        f"{name}={env[name]!r} (profile: {value!r})"
        for name, value in expected.items()
        if name in env and env[name] != value
    ]
    if conflicts:
        raise ValueError(
            f"PROPMEM_PROFILE={profile.name!r} conflicts with model environment: "
            + ", ".join(conflicts)
        )


def is_published_compatible(profile_name: str | None) -> bool:
    return profile_name in {"published", "published_concurrent"}


def resolve_propmem_profile(
    name: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> PropMemProfile | None:
    """Resolve an explicit profile, or return None for the legacy custom path."""
    env = os.environ if environ is None else environ
    selected = name if name is not None else env.get("PROPMEM_PROFILE")
    if selected is None:
        return None
    if selected == "published":
        return _PUBLISHED
    if selected == "published_concurrent":
        return _PUBLISHED_CONCURRENT
    if selected == "internal_gateway":
        return _internal_gateway(env)
    raise ValueError(
        "PROPMEM_PROFILE must be exactly 'published', "
        "'published_concurrent', or 'internal_gateway'"
    )
