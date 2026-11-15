import importlib.util
import json
from pathlib import Path

import pytest


def analysis_module():
    path = Path(__file__).resolve().parents[1] / "scripts/analyze_propmem_paired.py"
    spec = importlib.util.spec_from_file_location("paired_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_macro_bootstrap_does_not_weight_long_conversation_by_question_count():
    report = analysis_module().macro_delta_interval({"long": [0.0] * 100, "short": [1.0]}, samples=2000)
    assert report["delta"] == pytest.approx(0.5)
    assert report["ci95"] == [0.0, 1.0]
    assert report["clusters"] == 2


def test_paired_analysis_rejects_interrupted_runs(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "interrupted"}))
    with pytest.raises(ValueError, match="partial runs"):
        analysis_module().analyze(tmp_path, "candidate")


def test_full_draft_experiment_preserves_sources_and_never_embeds(monkeypatch):
    from agents_memory.propmem import RawSession, RawTurn
    from agents_memory.propmem_reader_experiments import A8_RETRIEVAL, ReaderExperimentSystem
    system = ReaderExperimentSystem(retrieval_config=A8_RETRIEVAL)
    def disallowed(*_):
        pytest.fail("Full-source drafting must not perform dense focusing")
    monkeypatch.setattr(system, "_embed_query", disallowed)
    sessions = [RawSession("session_17", 16, "8 May 2023", (
        RawTurn(0, "Alice", "The answer is blue.", "D17:23"),
        RawTurn(1, "Bob", "The earlier answer was red.", "D17:24"),
    ))]
    evidence, diagnostics = system._focus_raw_turns("Which color?", sessions)
    assert evidence == system._serialize_raw_sessions(sessions)
    assert diagnostics["focus_turns"] == 2
    assert "D17:23" in evidence and "D17:24" in evidence


def test_anchored_branch_composition_keeps_first_pass_cost(tmp_path):
    import copy
    import gzip
    import hashlib
    import sys
    from agents_memory import propmem_targeted as policy
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("targeted_analysis_test", root / "scripts/analyze_propmem_targeted.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(root / "scripts"))
    source = root / "src/agents_memory/propmem_targeted.py"
    frozen = tmp_path / "runtime_code/src/agents_memory/propmem_targeted.py"
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(source.read_bytes())
    names = [module.BASELINE, policy.A13_NAME, policy.A14_NAME, policy.A16_NAME, policy.A18_NAME]
    identity = {"run_mode": "reader_replay", "run_judge": True, "variants": {n: {} for n in names}, "code_sha256": {
        "src/agents_memory/propmem_targeted.py": hashlib.sha256(source.read_bytes()).hexdigest()}}
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "complete", "identity": identity}))
    questions = ["Which fruits has Alice bought?", "When did Alice move?", "Would Alice enjoy a mystery?", "Where is Alice?", "Who won?"]
    answers = ["apples", "2023", "None", "home", "None"]
    originals = [{"question_id": str(i), "sample_id": "c1", "question": q, "category": i + 1, "category_name": str(i + 1),
        "ground_truth": a, "predicted": a, "f1": 0.0, "answer_status": "ok", "judge_status": "ok",
        "judge_relevant": 1, "judge_complete": 1, "judge_accurate": 1,
        "answer_diagnostics": {"raw_session_ids": ["session_1"], "shared_memory_sha256": "memory",
            "full_a3_evidence_sha256": "base", "reader_evidence_sha256": "base"}}
        for i, (q, a) in enumerate(zip(questions, answers))]
    for name in names:
        rows = copy.deepcopy(originals)
        if name != module.BASELINE:
            idx = 2 if name == policy.A14_NAME else 0
            rows[idx].update(predicted="new answer", f1=0.5 if name == policy.A16_NAME else 1.0)
        (tmp_path / f"{name}_results.json").write_text(json.dumps({
            "gateway_configuration": identity, "results": rows, "summary": {"n_questions": 5}}))
    traces = tmp_path / "reader_traces"
    traces.mkdir()
    for name, ids, tokens in [(module.BASELINE, range(5), 11), (policy.A13_NAME, [0], 22),
                              (policy.A14_NAME, [2], 33), (policy.A16_NAME, [0], 44), (policy.A18_NAME, [0], 55000)]:
        for i in ids:
            with gzip.open(traces / f"{name}-{i}.json.gz", "wt") as handle:
                json.dump({"metadata": {"variant": name, "sample_id": "c1", "question_id": str(i)},
                    "response": {"usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens}}}, handle)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"candidates": [policy.A18_NAME],
        "selection_policy": {"mode": "score_first", "baseline": policy.A16_NAME}, "development_gate": {
        "minimum_weak_category_mean_f1_delta": 0, "minimum_best_weak_category_f1_delta": 0,
        "minimum_each_weak_category_f1_delta": 0, "minimum_each_protected_category_f1_delta": 0,
        "minimum_overall_conversation_macro_f1_delta": 0, "minimum_judge_mean_delta": 0,
        "maximum_answer_or_judge_failures": 0}}))
    audit = module.analyze(tmp_path, protocol)
    combined = audit["variants"][policy.A15_NAME]
    assert combined["route_counts"] == {"list": 1, "a3": 3, "inference": 1}
    assert combined["standalone_reader_usage_allocated"]["calls"] == 7
    assert combined["standalone_reader_usage_allocated"]["total_tokens"] == 110
    assert combined["summary"]["failure_zero_question_micro_f1"] == pytest.approx(0.4)
    reviewed = audit["variants"][policy.A18_NAME]
    assert reviewed["standalone_reader_usage_allocated"]["calls"] == 7
    assert reviewed["standalone_reader_usage_allocated"]["total_tokens"] == 55 + 44 + 55000
    assert audit["score_first_selection"]["higher_f1_candidates"] == [policy.A18_NAME]
    assert audit["score_first_selection"]["comparisons"][policy.A18_NAME]["cost_used_for_selection"] is False
    relative = analysis_module().analyze(tmp_path, policy.A18_NAME, baseline=policy.A16_NAME)
    assert relative["baseline"] == policy.A16_NAME
    assert relative["conversation_macro_f1"]["delta"] == pytest.approx(0.1)
