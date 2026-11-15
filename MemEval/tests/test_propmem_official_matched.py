"""Execution failures must not resample accepted answers or receive refusal credit."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
from openai.types import CreateEmbeddingResponse

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("official_matched_test_runner", SCRIPTS / "run_propmem_official_matched.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

QA = {"question_id": "conv:0:example", "question": "Which sport?", "answer": "surfing", "category": 1}
GOOD_JUDGE = {"judge_status": "ok", "judge_relevant": 1, "judge_complete": 1, "judge_accurate": 1}


def test_judge_retry_and_resume_preserve_accepted_answer(monkeypatch, tmp_path):
    calls = {"reader": 0, "judge": 0}

    def answer(*args):
        calls["reader"] += 1
        return {"answer": "surfing"}

    def judge(*args):
        calls["judge"] += 1
        return {"judge_status": "error"} if calls["judge"] == 1 else GOOD_JUDGE

    monkeypatch.setattr(runner.evaluation, "evaluate_with_judge", judge)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    system = SimpleNamespace(answer_question=answer)
    row = runner.run_question(QA, "conv", system, object(), tmp_path, 2)
    assert calls == {"reader": 1, "judge": 2}
    assert row["predicted"] == "surfing" and row["f1"] == 1
    resumed = runner.run_question(QA, "conv", system, object(), tmp_path, 2)
    assert resumed == row
    assert calls == {"reader": 1, "judge": 2}


def test_answer_checkpoint_survives_judge_failure(monkeypatch, tmp_path):
    def answer(*args):
        return {"answer": "surfing"}

    monkeypatch.setattr(runner.evaluation, "evaluate_with_judge", lambda *args: {"judge_status": "error"})
    row = runner.run_question(QA, "conv", SimpleNamespace(answer_question=answer), object(), tmp_path, 1)
    assert row["answer_status"] == "ok" and row["judge_status"] == "error"

    def never_answer(*args):
        raise AssertionError("Accepted answer was regenerated")

    monkeypatch.setattr(runner.evaluation, "evaluate_with_judge", lambda *args: GOOD_JUDGE)
    row = runner.run_question(QA, "conv", SimpleNamespace(answer_question=never_answer), object(), tmp_path, 1)
    assert row["predicted"] == "surfing" and row["judge_status"] == "ok"


def test_upstream_swallowed_failure_is_not_scored_as_correct_refusal(monkeypatch, tmp_path):
    def answer(question, client, model):
        client.failure = "Connection error."
        return {"answer": ""}

    def never_judge(*args):
        raise AssertionError("Failed answer was judged")

    monkeypatch.setattr(runner.evaluation, "evaluate_with_judge", never_judge)
    qa = {**QA, "answer": "", "category": 5}
    row = runner.run_question(qa, "conv", SimpleNamespace(answer_question=answer), object(), tmp_path, 1)
    assert row["answer_status"] == "error"
    assert row["predicted"] is None and row["f1"] is None


def test_valid_empty_answer_retains_upstream_semantics():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": ""}'))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))
    checked = runner.CheckedReaderClient(client)
    assert checked.create(model="gpt-4.1-mini") is response
    assert checked.failure is None


def test_checkpoint_rejects_changed_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.evaluation, "evaluate_with_judge", lambda *args: GOOD_JUDGE)
    system = SimpleNamespace(answer_question=lambda *args: {"answer": "surfing"})
    runner.run_question(QA, "conv", system, object(), tmp_path, 1)
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.run_question({**QA, "answer": "tennis"}, "conv", system, object(), tmp_path, 1)


def test_embedding_resume_reuses_vectors_across_changed_batch_order(tmp_path):
    calls = []

    def create(**kwargs):
        calls.append(kwargs["input"])
        return CreateEmbeddingResponse.model_validate({
            "model": kwargs["model"], "object": "list", "usage": {"prompt_tokens": len(kwargs["input"]), "total_tokens": len(kwargs["input"])},
            "data": [{"index": i, "object": "embedding", "embedding": [float(ord(text)), 1.0]}
                     for i, text in enumerate(kwargs["input"])],
        })

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    first = runner.CachedIngestionClient(client, tmp_path)
    first.embedding_create(model="embedding-model", input=["a", "b"])
    resumed = runner.CachedIngestionClient(client, tmp_path)
    response = resumed.embedding_create(model="embedding-model", input=["b", "a", "c", "b"])
    assert calls == [["a", "b"], ["c"]]
    assert [r.index for r in response.data] == [0, 1, 2, 3]
    assert [r.embedding[0] for r in response.data] == [98.0, 97.0, 99.0, 98.0]


def test_memory_restore_preserves_upstream_cluster_dtype():
    state = {"entity_names": [], "propositions": [], "proposition_embeddings": [], "chunks": [],
             "chunk_embeddings": [], "embedding_cache": {}, "cluster_centroids": [[0.1, 0.2]], "cluster_to_indices": {}}
    system = SimpleNamespace()
    runner.import_memory(system, state, SimpleNamespace())
    assert system._cluster_centroids.dtype == np.float32


def test_incomplete_embedding_response_does_not_poison_cache(tmp_path):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        count = 1 if len(calls) == 1 else 2
        return CreateEmbeddingResponse.model_validate({"model": "embedding-model", "object": "list",
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
            "data": [{"index": i, "object": "embedding", "embedding": [1.0, float(i)]} for i in range(count)]})

    cached = runner.CachedIngestionClient(SimpleNamespace(embeddings=SimpleNamespace(create=create)), tmp_path)
    with pytest.raises(RuntimeError, match="refusing to cache"):
        cached.embedding_create(model="embedding-model", input=["a", "b"])
    response = cached.embedding_create(model="embedding-model", input=["a", "b"])
    assert len(response.data) == 2 and len(calls) == 2


def test_parallel_embedding_batches_keep_original_input_order(monkeypatch):
    import time
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "2")

    def embed(texts, **kwargs):
        time.sleep(0.01 if texts[0] == "a" else 0.001)
        return [[ord(text)] for text in texts]

    monkeypatch.setattr(runner, "embed_texts", embed)
    vectors = runner.embed_in_parallel(["a", "b", "c", "d", "e"], "embedding-model", object())
    assert vectors == [[97], [98], [99], [100], [101]]
