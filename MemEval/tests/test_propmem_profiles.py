import pytest

from agents_memory.propmem_profiles import (
    resolve_propmem_profile,
    validate_profile_model_environment,
)


def test_no_profile_preserves_custom_path():
    assert resolve_propmem_profile(environ={}) is None


def test_published_profile_is_frozen():
    profile = resolve_propmem_profile(
        "published",
        environ={
            "READER_MAX_TOKENS": "999",
            "READER_CONCURRENCY": "9",
        },
    )
    assert profile is not None
    assert (
        profile.extraction_model,
        profile.reader_model,
        profile.embedding_model,
        profile.judge_model,
    ) == (
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "text-embedding-3-small",
        "gpt-5.2",
    )
    assert profile.extraction.max_output_tokens == 8192
    assert profile.extraction.json_mode is True
    assert profile.answer.max_output_tokens == 500
    assert profile.answer.json_mode is True
    assert profile.answer.require_json_answer is True
    assert profile.answer.retry_delays == (0,)
    assert profile.answer_concurrency == 1
    assert profile.judge_concurrency == 1


def test_published_concurrent_changes_only_execution():
    published = resolve_propmem_profile(
        "published", environ={"READER_CONCURRENCY": "3"}
    )
    concurrent = resolve_propmem_profile(
        "published_concurrent", environ={"READER_CONCURRENCY": "3"}
    )
    assert concurrent is not None
    assert concurrent.answer_concurrency == 10
    assert concurrent.judge_concurrency == 10
    assert concurrent.extraction_model == published.extraction_model
    assert concurrent.reader_model == published.reader_model
    assert concurrent.embedding_model == published.embedding_model
    assert concurrent.judge_model == published.judge_model
    assert concurrent.extraction == published.extraction
    assert concurrent.answer == published.answer


def test_internal_profile_defaults():
    profile = resolve_propmem_profile("internal_gateway", environ={})
    assert profile.answer.max_output_tokens == 16384
    assert profile.answer_concurrency == 10


def test_internal_profile_uses_supported_runtime_knobs():
    profile = resolve_propmem_profile(
        "internal_gateway",
        environ={
            "READER_MAX_TOKENS": "4096",
            "READER_CONCURRENCY": "3",
        },
    )
    assert profile is not None
    assert (
        profile.extraction_model,
        profile.reader_model,
        profile.embedding_model,
        profile.judge_model,
    ) == (
        "gpt-5.4-mini",
        "userprofile_reader_3",
        "userprofile_gotchas",
        "gpt-5.2",
    )
    assert profile.answer.max_output_tokens == 4096
    assert profile.answer.json_mode is False
    assert profile.answer.retry_delays == (0, 2, 4, 8)
    assert profile.answer_concurrency == 3


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("READER_MAX_TOKENS", "0", "must be positive"),
        ("READER_CONCURRENCY", "-1", "must be positive"),
        ("READER_CONCURRENCY", "many", "must be an integer"),
    ],
)
def test_internal_profile_rejects_invalid_runtime(name, value, message):
    with pytest.raises(ValueError, match=message):
        resolve_propmem_profile("internal_gateway", environ={name: value})


def test_profile_rejects_conflicting_model_environment():
    profile = resolve_propmem_profile("published", environ={})
    with pytest.raises(ValueError, match="READER_MODEL"):
        validate_profile_model_environment(
            profile, environ={"READER_MODEL": "userprofile_reader_3"}
        )


def test_profile_name_is_exact():
    for value in ("", "Published", "internal-gateway", "unknown"):
        with pytest.raises(
            ValueError, match="published.*published_concurrent.*internal_gateway"
        ):
            resolve_propmem_profile(value, environ={})


def test_public_profile_metadata_has_no_transport_or_credentials():
    profile = resolve_propmem_profile("published", environ={})
    payload = profile.public_dict()
    rendered = repr(payload).lower()
    assert "base_url" not in rendered
    assert "api_key" not in rendered
    assert "credential" not in rendered
