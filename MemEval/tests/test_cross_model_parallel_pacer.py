import json

import pytest

from agents_memory import cross_model_parallel_pacer as module

COMPETING_IDENTITY = {"run_id": "sol-frozen", "model": "gpt-5.6-sol"}
COMPETING_SHA = module.content_hash(COMPETING_IDENTITY)


def make_pacer(tmp_path):
    return module.SharedRunPacer(
        requests_per_minute=28,
        overlap_requests_per_minute=1,
        competing_progress_path=tmp_path / "progress.json",
        expected_competing_run_id="sol-frozen",
        expected_competing_identity_sha256=COMPETING_SHA,
    )


def write_finished(tmp_path, **overrides):
    progress = {
        "run_id": "sol-frozen",
        "status": "answers_complete",
        "n_expected": 1986,
        "n_complete_all_arms": 1986,
        "n_by_arm": {a: 1986 for a in ("PG", "Full_VAR", "VAR_NoVerifier")},
        "errors": {},
    }
    progress.update(overrides)
    (tmp_path / "progress.json").write_text(json.dumps(progress))
    (tmp_path / "manifest.json").write_text(json.dumps({
        "identity_sha256": COMPETING_SHA, "identity": COMPETING_IDENTITY,
    }))


@pytest.mark.parametrize("overrides", [
    {"status": "running"},
    {"status": "interrupted"},
    {"run_id": "another-run"},
    {"n_complete_all_arms": 1985},
    {"n_by_arm": {"PG": 1986, "Full_VAR": 1986, "VAR_NoVerifier": 1985}},
    {"errors": {"question": "failed"}},
])
def test_does_not_release_for_incomplete_or_wrong_run(tmp_path, overrides):
    write_finished(tmp_path, **overrides)
    assert make_pacer(tmp_path).current_requests_per_minute() == 1


def test_release_requires_matching_manifest_and_available_progress(tmp_path):
    pacer = make_pacer(tmp_path)
    assert pacer.current_requests_per_minute() == 1
    write_finished(tmp_path)
    assert pacer.current_requests_per_minute() == 28
    (tmp_path / "manifest.json").write_text('{"identity_sha256":"different"}')
    assert pacer.current_requests_per_minute() == 1
    (tmp_path / "progress.json").write_text('{')
    assert pacer.current_requests_per_minute() == 1


def test_shared_spacing_and_budget_transition(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        module.time, "sleep", lambda duration: now.__setitem__(0, now[0] + duration)
    )
    pacer = make_pacer(tmp_path)
    pacer.wait()  # Reader
    pacer.wait()  # Judge, or an SDK retry, must use the same budget.
    assert now[0] == pytest.approx(60)
    write_finished(tmp_path)
    pacer.wait()
    assert now[0] == pytest.approx(60 + 60 / 28)


def test_changed_identity_cannot_retain_old_digest_to_release_quota(tmp_path):
    write_finished(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "identity_sha256": COMPETING_SHA,
        "identity": {**COMPETING_IDENTITY, "model": "different-model"},
    }))
    assert make_pacer(tmp_path).current_requests_per_minute() == 1


def test_fixed_budget_without_competing_run():
    pacer = module.SharedRunPacer(requests_per_minute=10, overlap_requests_per_minute=1)
    assert pacer.current_requests_per_minute() == 10


@pytest.mark.parametrize("fast,slow", [(0, 0), (28, 29), (float("inf"), 1), (28, float("nan"))])
def test_invalid_rate_rejected(fast, slow):
    with pytest.raises(ValueError):
        module.SharedRunPacer(requests_per_minute=fast, overlap_requests_per_minute=slow)
