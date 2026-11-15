import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory.gateway import chat_completion_kwargs
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_profiles import resolve_propmem_profile
from agents_memory.propmem_retrieval import resolve_propmem_retrieval


def _load_runner():
    path = Path(__file__).parents[1] / "scripts" / "run_full_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_full_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_propmem_defaults_remain_frozen():
    system = PropMemSystem()
    assert system.top_k_props == 30
    assert system.top_k_chunks == 3
    assert system.use_entity_filter is True
    assert system.use_clustering is True
    assert system.use_bm25 is True
    assert system.use_llm_classifier is False
    assert system.use_temporal_boost is False
    assert system.use_knowledge_updates is False
    assert system.retrieval_config.name == "weighted"


def test_max_questions_preserves_order_without_mutating_source():
    runner = _load_runner()
    conversations = [
        {"sample_id": "a", "qa": [{"question": "q1"}, {"question": "q2"}]},
        {"sample_id": "b", "qa": [{"question": "q3"}]},
    ]
    limited = runner._limit_questions(conversations, 2)
    assert [row["question"] for row in limited[0]["qa"]] == ["q1", "q2"]
    assert len(conversations[0]["qa"]) == 2
    assert len(conversations[1]["qa"]) == 1


def test_profile_model_conflicts_fail_fast():
    runner = _load_runner()
    args = SimpleNamespace(
        extraction_model=None,
        reader_model="other-reader",
        embedding_model=None,
        judge_model=None,
        llm_model=None,
    )
    profile = resolve_propmem_profile("published", environ={})
    with pytest.raises(ValueError, match="--reader-model"):
        runner._validate_profile_model_args(args, profile, environ={})


def test_run_slug_is_sanitized():
    runner = _load_runner()
    assert runner._slug("published smoke / one") == "published-smoke-one"


def test_retrieval_run_tags_remain_distinct():
    runner = _load_runner()
    assert runner._retrieval_run_tag("weighted") == ""
    assert runner._retrieval_run_tag("a1_rrf") == "_a1-rrf"
    assert runner._retrieval_run_tag("a2_raw_sessions") == "_a2-raw-sessions"
    assert (
        runner._retrieval_run_tag("a3_raw_sessions_adjacent")
        == "_a3-raw-sessions-adjacent"
    )
    assert (
        runner._retrieval_run_tag("a4_raw_sessions_budgeted")
        == "_a4-raw-sessions-budgeted"
    )
    assert runner._retrieval_run_tag("a5_metadata_only") == "_a5-metadata-only"
    assert runner._retrieval_run_tag("a5_policy_only") == "_a5-policy-only"
    assert (
        runner._retrieval_run_tag("a5_exact_source_query_guided")
        == "_a5-exact-source-query-guided"
    )
    assert (
        runner._retrieval_run_tag("a6_a3_draft_verify")
        == "_a6-a3-draft-verify"
    )


def test_runner_cli_accepts_a4(monkeypatch):
    runner = _load_runner()
    monkeypatch.setattr(
        "sys.argv",
        ["run_full_benchmark.py", "--propmem-retrieval", "a4_raw_sessions_budgeted"],
    )
    assert runner.parse_args().propmem_retrieval == "a4_raw_sessions_budgeted"


def test_runner_cli_accepts_a5(monkeypatch):
    runner = _load_runner()
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_full_benchmark.py",
            "--propmem-retrieval",
            "a5_exact_source_query_guided",
        ],
    )
    assert runner.parse_args().propmem_retrieval == "a5_exact_source_query_guided"


def test_runner_cli_accepts_a6(monkeypatch):
    runner = _load_runner()
    monkeypatch.setattr(
        "sys.argv",
        ["run_full_benchmark.py", "--propmem-retrieval", "a6_a3_draft_verify"],
    )
    assert runner.parse_args().propmem_retrieval == "a6_a3_draft_verify"


def test_gateway_launcher_accepts_a4():
    launcher = (
        Path(__file__).parents[1]
        / "scripts"
        / "run_propmem_locomo_gateway_foreground.sh"
    ).read_text()
    assert "a4_raw_sessions_budgeted" in launcher
    assert "a5_exact_source_query_guided" in launcher
    assert "a6_a3_draft_verify" in launcher


def test_retrieval_metadata_changes_fingerprint():
    runner = _load_runner()
    weighted = resolve_propmem_retrieval("weighted", {}).public_dict()
    a1_rrf = resolve_propmem_retrieval("a1_rrf", {}).public_dict()
    a2_raw = resolve_propmem_retrieval("a2_raw_sessions", {}).public_dict()
    a3_adjacent = resolve_propmem_retrieval(
        "a3_raw_sessions_adjacent", {}
    ).public_dict()
    a4_budgeted = resolve_propmem_retrieval(
        "a4_raw_sessions_budgeted", {}
    ).public_dict()
    a5_metadata = resolve_propmem_retrieval("a5_metadata_only", {}).public_dict()
    a5_policy = resolve_propmem_retrieval("a5_policy_only", {}).public_dict()
    a5_full = resolve_propmem_retrieval(
        "a5_exact_source_query_guided", {}
    ).public_dict()
    a6 = resolve_propmem_retrieval("a6_a3_draft_verify", {}).public_dict()
    configs = (
        weighted,
        a1_rrf,
        a2_raw,
        a3_adjacent,
        a4_budgeted,
        a5_metadata,
        a5_policy,
        a5_full,
        a6,
    )
    fingerprints = {runner.configuration_fingerprint(config) for config in configs}
    assert len(fingerprints) == len(configs)


def test_profile_metadata_changes_fingerprint():
    runner = _load_runner()
    published = resolve_propmem_profile("published", environ={}).public_dict()
    internal = resolve_propmem_profile(
        "internal_gateway", environ={}
    ).public_dict()
    published_fingerprint = runner.configuration_fingerprint(published)
    internal_fingerprint = runner.configuration_fingerprint(internal)
    assert published_fingerprint != internal_fingerprint


def test_concurrent_published_profile_has_distinct_fingerprint():
    runner = _load_runner()
    published = resolve_propmem_profile("published", environ={}).public_dict()
    concurrent = resolve_propmem_profile(
        "published_concurrent", environ={}
    ).public_dict()
    assert published["request_behavior"] == concurrent["request_behavior"]
    assert published["execution"] == {
        "answer_concurrency": 1,
        "judge_concurrency": 1,
    }
    assert concurrent["execution"] == {
        "answer_concurrency": 10,
        "judge_concurrency": 10,
    }
    assert runner.configuration_fingerprint(published) != (
        runner.configuration_fingerprint(concurrent)
    )


def test_summary_excludes_failed_answers_from_scores():
    runner = _load_runner()
    summary = runner._compute_summary(
        [
            {"sample_id": "a", "category_name": "Factual", "f1": 1.0},
            {"sample_id": "a", "category_name": "Factual", "f1": None},
        ]
    )
    assert summary["overall_f1_mean"] == 1.0
    assert summary["n_scored"] == 1
    assert summary["n_failed"] == 1
    assert summary["status"] == "partial"


def test_judge_summary_reports_success_and_fixed_denominators():
    runner = _load_runner()
    rows = [
        {
            "judge_status": "ok",
            "judge_relevant": 1,
            "judge_complete": 0,
            "judge_accurate": 1,
        },
        {
            "judge_status": "ok",
            "judge_relevant": 1,
            "judge_complete": 1,
            "judge_accurate": 1,
        },
        {"judge_status": "error"},
    ]
    summary = runner._judge_summary(rows)
    assert summary["n_judged"] == 2
    assert summary["n_missing_or_failed"] == 1
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["successful_only"]["completeness"] == 0.5
    assert summary["successful_only"]["completeness_accuracy_joint"] == 0.5
    assert summary["failure_as_zero"]["accuracy"] == pytest.approx(2 / 3)
    assert summary["failure_as_zero"]["completeness_accuracy_joint"] == (
        pytest.approx(1 / 3)
    )


def test_query_embedding_prewarm_deduplicates_and_caches(monkeypatch):
    calls = []

    def fake_embed(texts, model, client):
        calls.append(list(texts))
        return [[float(index + 1)] for index in range(len(texts))]

    monkeypatch.setattr("agents_memory.propmem.embed_texts", fake_embed)
    system = PropMemSystem(embedding_client=object())
    system.prime_query_embeddings(["q1", "q2", "q1"])

    assert calls == [["q1", "q2"]]
    assert system._embed_query("q1") == [1.0]
    assert system._embed_query("q2") == [2.0]
    assert calls == [["q1", "q2"]]


def test_reader_accepts_plain_text_without_json_mode():
    requests = []
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="7 May 2023"))]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: requests.append(kwargs) or response
            )
        )
    )
    answer = PropMemSystem._generate_answer(
        "When?", [], [], None, client, "userprofile_reader_3"
    )
    assert answer == "7 May 2023"
    assert "response_format" not in requests[0]
    assert "temperature" not in requests[0]


def test_reader_retries_sdk_json_decode_failure(monkeypatch):
    monkeypatch.setattr("agents_memory.propmem.time.sleep", lambda _delay: None)
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="7 May 2023"))]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    answer = PropMemSystem._generate_answer(
        "When?", [], [], None, client, "userprofile_reader_3"
    )
    assert answer == "7 May 2023"
    assert calls == 2


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"answer": "7 May 2023"}', "7 May 2023"),
        ('```json\n{"answer": "7 May 2023"}\n```', "7 May 2023"),
    ],
)
def test_reader_accepts_json_variants(content, expected):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )
    assert (
        PropMemSystem._generate_answer(
            "When?", [], [], None, client, "userprofile_reader_3"
        )
        == expected
    )


def test_reader_accepts_reasoning_fallback():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="", reasoning="7 May 2023")
            )
        ]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )
    assert (
        PropMemSystem._generate_answer(
            "When?", [], [], None, client, "userprofile_reader_3"
        )
        == "7 May 2023"
    )


def test_reader_rejects_empty_or_invalid_json_answer(monkeypatch):
    monkeypatch.setattr("agents_memory.propmem.time.sleep", lambda _delay: None)
    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=""))]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content='{"answer": ""}'))
            ]
        ),
    ]
    for response in responses:
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: response)
            )
        )
        with pytest.raises(RuntimeError, match="Answer generation failed"):
            PropMemSystem._generate_answer(
                "When?", [], [], None, client, "userprofile_reader_3"
            )


def test_published_reader_requires_json_and_does_not_retry(monkeypatch):
    monkeypatch.setattr("agents_memory.propmem.time.sleep", lambda _delay: None)
    profile = resolve_propmem_profile("published", environ={})
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"answer": "7 May 2023"}')
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    answer = PropMemSystem._generate_answer(
        "When?",
        [],
        [],
        None,
        client,
        profile.reader_model,
        behavior=profile.answer,
    )
    assert answer == "7 May 2023"
    assert len(requests) == 1
    assert requests[0]["model"] == "gpt-4.1-mini"
    assert requests[0]["max_tokens"] == 500
    assert requests[0]["temperature"] == 0.1
    assert requests[0]["response_format"] == {"type": "json_object"}


def test_published_reader_rejects_non_json_without_retry(monkeypatch):
    monkeypatch.setattr("agents_memory.propmem.time.sleep", lambda _delay: None)
    profile = resolve_propmem_profile("published", environ={})
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="plain text"))]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    with pytest.raises(RuntimeError, match="after 1 attempts"):
        PropMemSystem._generate_answer(
            "When?",
            [],
            [],
            None,
            client,
            profile.reader_model,
            behavior=profile.answer,
        )
    assert calls == 1


def test_extraction_and_reader_request_shapes():
    extraction = chat_completion_kwargs(
        model="gpt-5.4-mini",
        messages=[],
        max_output_tokens=8192,
        json_mode=True,
        temperature=0.1,
    )
    reader = chat_completion_kwargs(
        model="userprofile_reader_3",
        messages=[],
        max_output_tokens=500,
        temperature=0.1,
    )
    assert extraction["response_format"] == {"type": "json_object"}
    assert "response_format" not in reader
