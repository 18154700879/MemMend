"""Synthetic-only checks: never analyze the real 1,986-case output cohort."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "gate_sensitivity", ROOT / "scripts/evaluate_evimem_gate_sensitivity_20261115.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


@pytest.fixture
def design():
    value = gate.read(gate.DEFAULT_DESIGN)
    assert gate.sha(gate.DEFAULT_DESIGN) == gate.DESIGN_SHA
    return value


@pytest.fixture(scope="module")
def helper():
    design = gate.read(gate.DEFAULT_DESIGN)
    return gate.load_helpers(
        ROOT / design["source_routing"] / "prepare_evaluator_snapshot.py",
        design["source_pins"]["prepare_evaluator_snapshot.py"],
    )


@pytest.fixture(scope="module")
def router():
    design = gate.read(gate.DEFAULT_DESIGN)
    # Read frozen code definitions only, never real case or score records.
    return gate.load_router(
        ROOT / design["source_campaign"] / "runtime", design["router_code_sha256"]
    )


def cost(calls=0, input_tokens=0, output_tokens=0):
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": output_tokens // 2,
        "input_plus_output_tokens": input_tokens + output_tokens,
        "elapsed_seconds": calls * 0.7,
    }


def metrics(f1, accuracy):
    return {
        "f1": f1,
        "judge_accuracy": accuracy,
        "judge_relevance": 1,
        "judge_completeness": accuracy,
        "judge_mean": (1 + 2 * accuracy) / 3,
    }


@pytest.fixture
def cases(router):
    questions = [
        "What are colors?",
        "What are colors?",
        "Who won?",
        "What are colors?",
        "Who won?",
        "Who won?",
        "When did it happen?",
    ]
    answers = [
        "None",
        "No.",
        " ".join(["x"] * 21),
        "red",
        " ".join(["x"] * 11),
        " ".join(["x"] * 31),
        " ".join(["x"] * 41),
    ]
    before, after = (
        [(0, 0), (1, 1), (1, 1), (0, 0), (1, 1), (0.5, 0), (1, 1)],
        [(1, 1), (1, 1), (0, 0), (0.5, 1), (1, 1), (0.6, 0), (1, 1)],
    )
    rows = []
    for i, (question, answer) in enumerate(zip(questions, answers, strict=True)):
        final = answer if i in {1, 6} else f"edited answer {i}"
        rows.append(
            {
                "case_id": f"synthetic_{i}",
                "group_id": "small_group" if i == 0 else "large_group",
                "question": question,
                "features": gate.routing_features(question, answer, router),
                "main_selected": router.route_vcr(question, answer),
                "off_answer": answer,
                "on_answer": final,
                "off_answer_sha256": gate.digest(answer),
                "on_answer_sha256": gate.digest(final),
                "off_metrics": metrics(*before[i]),
                "on_metrics": metrics(*after[i]),
                "ar_cost": cost(1, 100, 10) if i == 0 else cost(),
                "edit_cost": cost() if i == 1 else cost(2 if i == 4 else 1, 200 + i, 20),
                "upstream_cost": cost(2, 300 + i, 30),
                "ar_stage": "DIRECT/AR",
                "edit_stage": f"DIRECT/EDIT/synthetic_{i}",
                "edit_status": "accepted_direct" if final != answer else "keep",
                "fingerprints": {"question_sha256": gate.digest(question)},
            }
        )
    return rows


def test_fixed_inventory_main20_not_duplicated(design):
    gate.validate_design(design)
    assert len(design["policies"]) == 9
    for field, value in [("threshold", 21), ("omit", "list")]:
        bad = copy.deepcopy(design)
        bad["policies"][0][field] = value
        with pytest.raises(ValueError, match="definitions"):
            gate.validate_design(bad)


@pytest.mark.parametrize("count", [10, 11, 20, 21, 30, 31, 40, 41])
def test_strict_whitespace_thresholds(count, router, design):
    answer = "\t\n".join(["same"] * count)
    features = gate.routing_features("Who won?", answer, router)
    assert features["word_count"] == count
    for policy in design["policies"]:
        if policy["policy_id"] in {"G10", "G20", "G30", "G40"}:
            assert gate.gate_for(features, policy) is (count > policy["threshold"])


def test_overlapping_or_branches_and_explicit_no(router, design):
    policies = {p["policy_id"]: p for p in design["policies"]}
    overlap = gate.routing_features("What are colors?", "UNKNOWN", router)
    assert overlap["abstention"] and overlap["list"]
    assert gate.gate_for(overlap, policies["NO_ABSTENTION"])
    assert gate.gate_for(overlap, policies["NO_LIST"])
    only_abstain = gate.routing_features("Who won?", "None", router)
    assert not gate.gate_for(only_abstain, policies["NO_ABSTENTION"])
    explicit_no = gate.routing_features("What are colors?", "No!", router)
    assert explicit_no["protected_no"] and explicit_no["list"]
    for policy in design["policies"]:
        assert gate.gate_for(explicit_no, policy) is (policy["policy_id"] == "ALL_ROUTE")


def test_mask_inputs_have_no_scores_and_main_reproduction(cases, design):
    inference = [{k: v for k, v in row.items() if not k.endswith("_metrics")} for row in cases]
    masks = gate.make_masks(inference, design["policies"])
    assert len(masks) == 9
    assert masks[0]["selected_case_ids"] == [r["case_id"] for r in cases if r["main_selected"]]
    inference[0]["main_selected"] = False
    with pytest.raises(ValueError, match="original gate"):
        gate.make_masks(inference, design["policies"])


def stage_fixture():
    common = {
        "version": 1,
        "question_sha256": gate.digest("Question?"),
        "evidence_sha256": "evidence",
        "SC_sha256": gate.digest("SC answer"),
        "entity_names": ["A", "B"],
        "model": "sol",
        "behavior": {"reasoning_effort": "low"},
        "max_output_tokens": 2400,
    }
    saved = []
    for component, before, after in (
        ("AR", "PG answer", "AR answer"),
        ("EDIT", "AR answer", "EDIT answer"),
    ):
        stage_input = {
            **common,
            "candidate_sha256": gate.digest(before),
            "component": component,
            "stage_call_cap": 1 if component == "AR" else 2,
            "rules_sha256": component + " rules",
        }
        if component == "EDIT":
            stage_input.update(execution="review", enforce_edit_addition_limits=True)
        identity = {"case_id": "same_case", "run_sha256": "same_run", "input": stage_input}
        value = {
            "answer": after,
            "diagnostics": {"input_identity_sha256": gate.digest(stage_input)},
        }
        saved.append(
            {
                "identity": identity,
                "identity_sha256": gate.digest(identity),
                "value": value,
                "value_sha256": gate.digest(value),
            }
        )
    return saved


def test_context_binds_exact_question_candidate_previous_sc_and_evidence():
    ar, edit = stage_fixture()
    result = gate.verify_context("Question?", "SC answer", "PG answer", ar, edit)
    assert result["edit_input_sha256"] == gate.digest(edit["identity"]["input"])
    assert result["evidence_sha256"] == "evidence"


@pytest.mark.parametrize(
    "field,value",
    [
        ("question_sha256", "wrong question"),
        ("candidate_sha256", "different candidate"),
        ("SC_sha256", "different SC"),
        ("evidence_sha256", "different evidence"),
        ("stage_call_cap", 3),
        ("enforce_edit_addition_limits", False),
    ],
)
def test_context_rejects_changed_inputs_even_with_recomputed_wrapper_hash(field, value):
    ar, edit = stage_fixture()
    edit["identity"]["input"][field] = value
    edit["identity_sha256"] = gate.digest(edit["identity"])
    edit["value"]["diagnostics"]["input_identity_sha256"] = gate.digest(edit["identity"]["input"])
    edit["value_sha256"] = gate.digest(edit["value"])
    with pytest.raises(ValueError):
        gate.verify_context("Question?", "SC answer", "PG answer", ar, edit)


def test_context_rejects_cross_case_and_value_tampering():
    ar, edit = stage_fixture()
    edit["identity"]["case_id"] = "different_case"
    with pytest.raises(ValueError, match="case or run"):
        gate.verify_context("Question?", "SC answer", "PG answer", ar, edit)
    ar, edit = stage_fixture()
    edit["value"]["answer"] = "changed answer"
    with pytest.raises(ValueError, match="identity/value"):
        gate.verify_context("Question?", "SC answer", "PG answer", ar, edit)


@pytest.mark.parametrize("candidate", ["AR answer", "None", "No."])
def test_original_stage_loader_keeps_ar_and_shared_edit_context(
    tmp_path, candidate, design, helper, router, monkeypatch
):
    ar, edit = stage_fixture()
    ar["value"]["answer"] = candidate
    edit["identity"]["input"]["candidate_sha256"] = gate.digest(candidate)
    if candidate == "No.":
        edit["value"]["answer"] = candidate
    for saved in (ar, edit):
        saved["value"]["diagnostics"]["status"] = "ok"
        saved["value"]["diagnostics"]["input_identity_sha256"] = gate.digest(
            saved["identity"]["input"]
        )
        saved["identity_sha256"] = gate.digest(saved["identity"])
        saved["value_sha256"] = gate.digest(saved["value"])
    cid, edit_name = "same_case", "DIRECT/EDIT/synthetic"
    stage_dir = tmp_path / "stages_budget_3"
    stage_dir.mkdir()
    for name, saved in (("DIRECT/AR", ar), (edit_name, edit)):
        (stage_dir / (gate.digest([cid, name]) + ".json")).write_text(json.dumps(saved))
    ar_cost, edit_cost = cost(1, 10, 2), cost() if candidate == "No." else cost(1, 20, 3)

    class SyntheticStageBook:
        def __init__(self, *args):
            pass

        def get(self, case_id, name, diagnostic):
            assert case_id == cid
            value = ar["value"] if name == "DIRECT/AR" else edit["value"]
            assert diagnostic == value["diagnostics"]
            return value

        def cost(self, case_id, stage):
            return ar_cost if stage is ar["value"] else edit_cost

    monkeypatch.setattr(helper, "StageBook", SyntheticStageBook)
    selected = router.route_vcr("Question?", candidate)
    upstream = {**cost(2, 30, 4), "usage_complete": True}
    all_diagnostics = {
        "DIRECT/AR": ar["value"]["diagnostics"],
        edit_name: edit["value"]["diagnostics"],
    }
    results = []
    for arm, answer in (
        ("SC", "SC answer"),
        ("PG", "PG answer"),
        (helper.MAIN, edit["value"]["answer"] if selected else candidate),
        (helper.ALL, edit["value"]["answer"]),
    ):
        use_edit = arm == helper.ALL or (arm == helper.MAIN and selected)
        usage = helper.add_cost(ar_cost, edit_cost) if use_edit else ar_cost
        diagnostic = all_diagnostics if use_edit else {"DIRECT/AR": ar["value"]["diagnostics"]}
        results.append(
            {
                "case_id": cid,
                "arm": arm,
                "group_id": "g",
                "status": "ok",
                "answer": answer,
                "answer_sha256": gate.digest(answer),
                "upstream_usage": upstream,
                "reader_usage": {**usage, "usage_complete": True},
                "diagnostics": {"original_edit_route": selected, "stage_diagnostics": diagnostic},
            }
        )
    input_path, result_path = tmp_path / "inputs.jsonl", tmp_path / "results.jsonl"
    input_path.write_text(json.dumps({"case_id": cid, "group_id": "g", "question": "Question?"}))
    result_path.write_text("".join(json.dumps(row) + "\n" for row in results))
    prepared = {
        "source_bindings": {
            "inputs": {"path": str(input_path)},
            "results": {"path": str(result_path)},
            "manifest": {"path": str(tmp_path / "manifest.json")},
        }
    }
    manifest = {
        "identity_sha256": "same_run",
        "identity": {"case_ids": [cid], "protocol": {"reader_response_model": "sol_snapshot"}},
    }
    design = copy.deepcopy(design)
    design["population"]["conversation_groups"] = 1
    loaded = gate.load_inference_cases(design, prepared, manifest, helper, router)
    assert loaded[0]["off_answer"] == candidate != "PG answer"
    assert loaded[0]["main_selected"] is selected
    assert loaded[0]["fingerprints"]["edit_input_sha256"] == gate.digest(edit["identity"]["input"])
    assert "off_metrics" not in loaded[0]
    if candidate == "No.":
        assert loaded[0]["on_answer"] == candidate
        assert loaded[0]["edit_cost"]["calls"] == 0


def test_all_policies_costs_repair_harm_and_contributions(cases, design, helper):
    masks = gate.make_masks(cases, design["policies"])
    policies, contribution, overlap = gate.analyze_cases(
        cases, masks, {"draws": 256, "seed": 9}, helper
    )
    assert len(contribution) == len(cases) * len(design["policies"])
    assert len(overlap) == 16 and sum(c["cases"] for c in overlap.values()) == len(cases)
    by_name = {p["policy_id"]: p for p in policies}
    ar = by_name["AR_ONLY"]
    assert ar["incremental_reader_usage"]["calls"] == 1
    assert ar["whole_pipeline_reader_usage"]["calls"] == 1 + 2 * len(cases)
    main = by_name["G20"]
    assert main["selected_cases"] == 5
    assert main["whole_pipeline_reader_usage"]["calls"] == 1 + 5 + 2 * len(cases)
    # No is selected by the all-route reference, but its saved guard has zero calls.
    assert by_name["ALL_ROUTE"]["selected_cases"] == len(cases)
    assert by_name["ALL_ROUTE"]["cases_with_edit_calls"] == len(cases) - 1
    assert main["contrasts"]["AR_ONLY"]["repair_harm"]["judge_accuracy_repairs"] == 2
    assert main["contrasts"]["AR_ONLY"]["repair_harm"]["judge_accuracy_harms"] == 1
    for p in policies:
        for key in gate.COSTS:
            parts = p["cost_breakdown"]
            assert p["whole_pipeline_reader_usage"][key] == pytest.approx(
                sum(parts[part][key] for part in ("upstream", "ar", "edit"))
            )
            assert p["incremental_reader_usage"][key] == pytest.approx(
                parts["ar"][key] + parts["edit"][key]
            )
        for ref in ("G20", "AR_ONLY"):
            for metric in gate.METRICS:
                total = sum(
                    r["comparisons"][ref]["contribution_pp"][metric]
                    for r in contribution
                    if r["policy_id"] == p["policy_id"]
                )
                assert total == pytest.approx(p["contrasts"][ref]["metrics"][metric]["delta_pp"])


def test_bootstrap_resamples_whole_unequal_groups_with_metric_specific_weights(
    cases, design, helper
):
    draws, seed = 300, 818
    policies, _, _ = gate.analyze_cases(
        cases, gate.make_masks(cases, design["policies"]), {"draws": draws, "seed": seed}, helper
    )
    groups = sorted({r["group_id"] for r in cases})
    sampled = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    estimates = []
    for draw in sampled:
        selected_groups = [[r for r in cases if r["group_id"] == groups[g]] for g in draw]
        group_f1 = []
        judge_delta = []
        for rows in selected_groups:
            group_f1.append(
                np.mean(
                    [
                        (r["on_metrics"]["f1"] - r["off_metrics"]["f1"])
                        if r["main_selected"]
                        else 0
                        for r in rows
                    ]
                )
            )
            judge_delta.extend(
                [
                    (r["on_metrics"]["judge_accuracy"] - r["off_metrics"]["judge_accuracy"])
                    if r["main_selected"]
                    else 0
                    for r in rows
                ]
            )
        estimates.append([100 * np.mean(group_f1), 100 * np.mean(judge_delta)])
    expected = np.percentile(estimates, [2.5, 97.5], axis=0).T
    contrast = policies[0]["contrasts"]["AR_ONLY"]["metrics"]
    assert contrast["f1"]["ci95_pp"] == pytest.approx(expected[0])
    assert contrast["judge_accuracy"]["ci95_pp"] == pytest.approx(expected[1])
    # Equal conversation weighting must differ from question-average F1 here.
    raw = [
        (r["on_metrics"]["f1"] - r["off_metrics"]["f1"]) if r["main_selected"] else 0 for r in cases
    ]
    assert contrast["f1"]["delta_pp"] != pytest.approx(100 * np.mean(raw))


@pytest.fixture
def synthetic_source(tmp_path, design):
    """Tiny integrity fixture whose result/score content must never be parsed by validate."""
    design = copy.deepcopy(design)
    design["population"].update(questions=2, conversation_groups=2)
    design["source_routing"] = "artifacts/source"
    routing = tmp_path / design["source_routing"]
    routing.mkdir(parents=True)
    runtime = tmp_path / "data/run/runtime"
    runtime.mkdir(parents=True)
    source_paths = {}
    for name in ("inputs", "targets", "results", "scores"):
        p = tmp_path / "data/run" / (name + ".jsonl")
        p.write_text("Deliberately not JSON: do not parse during validate.\n")
        source_paths[name] = p
    protocol = runtime / "protocol.json"
    protocol.write_text("{}")
    source_paths["protocol"] = protocol
    code = runtime / "src/test.py"
    code.parent.mkdir(parents=True)
    code.write_text("# frozen synthetic source\n")
    identity = {
        "case_ids": ["s0", "s1"],
        "code_sha256": {"src/test.py": gate.sha(code)},
        **{
            name + "_sha256": gate.sha(source_paths[name])
            for name in ("inputs", "targets", "protocol")
        },
    }
    manifest = {
        "identity": identity,
        "identity_sha256": gate.digest(identity),
        "status": "judged",
        "scoring_errors": [],
    }
    manifest_path = tmp_path / "data/run/manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    source_paths["manifest"] = manifest_path
    for name in ("stage_bindings.json", "score_bindings.json", "summary.json"):
        (routing / name).write_text("{}")
    (routing / "case_outcomes.jsonl").write_text("Do not parse scored outcomes in validate.\n")
    (routing / "prepare_evaluator_snapshot.py").write_text("# metadata-only fixture\n")
    prepared = {
        "status": "ready",
        "missing_unique_scores": 0,
        "source_run_identity_sha256": manifest["identity_sha256"],
        "cases": 2,
        "groups": 2,
        "source_bindings": {
            name: {"path": str(path), "sha256": gate.sha(path)}
            for name, path in source_paths.items()
        },
        "artifact_sha256": {p.name: gate.sha(p) for p in routing.iterdir()},
    }
    (routing / "preparation.json").write_text(json.dumps(prepared))
    design["source_run_identity_sha256"] = manifest["identity_sha256"]
    design["router_code_sha256"] = {}
    design["source_pins"] = {name: gate.sha(routing / name) for name in design["source_pins"]}
    return tmp_path, design, source_paths, code


def test_validate_has_no_results_parse_or_writes(synthetic_source, monkeypatch):
    root, design, _, _ = synthetic_source
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(gate, "lines", lambda p: pytest.fail("validate parsed result records"))
    receipt, _, _ = gate.validate_sources(design, root)
    assert receipt["status"] == "validated_no_analysis"
    assert receipt["quality_computed"] is False and receipt["masks_created"] is False
    assert {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("target", ["results", "code", "prepared_artifact"])
def test_validate_rejects_source_and_dependency_tampering(synthetic_source, target):
    root, design, source_paths, code = synthetic_source
    path = source_paths["results"] if target == "results" else code
    if target == "prepared_artifact":
        path = root / design["source_routing"] / "case_outcomes.jsonl"
    path.write_text("tampered")
    with pytest.raises(ValueError, match="Bound source changed"):
        gate.validate_sources(design, root)


def test_destination_never_overwrites_or_writes_frozen_sources(tmp_path, design):
    root = tmp_path / "repo"
    root.mkdir()
    for path in (
        root,
        root / "data/new",
        root / "scripts/new",
        root / design["source_routing"] / "new",
    ):
        with pytest.raises(ValueError, match="overlaps"):
            gate.check_destination(path, design, root)
    existing = root / "artifacts/existing"
    existing.mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh directory"):
        gate.check_destination(existing, design, root)
    alias = root / "artifacts/alias"
    (root / "data").mkdir()
    alias.symlink_to(root / "data", target_is_directory=True)
    with pytest.raises(ValueError, match="overlaps"):
        gate.check_destination(alias / "new", design, root)


def test_score_binding_rejects_missing_or_changed_prepared_answers(tmp_path, cases, helper):
    prepared = []
    bindings = {}
    for case in cases:
        old = {k: v for k, v in case.items() if k not in {"features", "fingerprints", "question"}}
        prepared.append(old)
        for side in ("off", "on"):
            key = gate.digest([case["case_id"], case[side + "_answer_sha256"]])
            value = {
                "metrics": {k: v for k, v in case[side + "_metrics"].items() if k != "judge_mean"}
            }
            saved = {"key": key, "value": value, "value_sha256": gate.digest(value)}
            path = tmp_path / (key + ".json")
            path.write_text(json.dumps(saved))
            bindings[key] = {
                "case_id": case["case_id"],
                "answer_sha256": case[side + "_answer_sha256"],
                "path": str(path),
                "value_sha256": saved["value_sha256"],
            }
    scores_path = tmp_path / "case_outcomes.jsonl"
    scores_path.write_text("".join(json.dumps(row) + "\n" for row in prepared))
    (tmp_path / "score_bindings.json").write_text(json.dumps(bindings))
    result = gate.attach_scores(cases, tmp_path, helper)
    assert len(result) == len(cases)
    prepared[0]["off_answer"] = "wrong candidate"
    scores_path.write_text("".join(json.dumps(row) + "\n" for row in prepared))
    with pytest.raises(ValueError, match="case/context"):
        gate.attach_scores(cases, tmp_path, helper)
    prepared[0]["off_answer"] = cases[0]["off_answer"]
    prepared[0]["off_metrics"] = None
    scores_path.write_text("".join(json.dumps(row) + "\n" for row in prepared))
    with pytest.raises(ValueError, match="Missing score"):
        gate.attach_scores(cases, tmp_path, helper)


@pytest.mark.parametrize(
    "interrupt_at", [None, "attach_scores", "analyze_cases", "publish_staging"]
)
def test_synthetic_run_atomic_publication_interruption_retry_and_reuse(
    tmp_path, monkeypatch, cases, design, helper, interrupt_at
):
    design = copy.deepcopy(design)
    design["population"].update(questions=len(cases), conversation_groups=2)
    design["source_routing"] = "artifacts/source"
    design["analysis"]["bootstrap"].update(draws=100, seed=5)
    source = tmp_path / design["source_routing"]
    source.mkdir(parents=True)
    output = tmp_path / "artifacts/result"
    masks = gate.make_masks(cases, design["policies"])
    policies, _, _ = gate.analyze_cases(cases, masks, design["analysis"]["bootstrap"], helper)
    by_name = {r["policy_id"]: r for r in policies}
    source_summary = {
        "reference_policies": {
            old: by_name[new]
            for new, old in (
                ("G20", helper.MAIN),
                ("AR_ONLY", "AR_ONLY"),
                ("ALL_ROUTE", helper.ALL),
            )
        }
    }
    (source / "summary.json").write_text(json.dumps(source_summary))
    receipt = {
        "status": "validated_no_analysis",
        "verified_files": 10,
        "verified_files_sha256": "checked_files",
        "case_order_sha256": "case_order",
        "source_run_identity_sha256": "run",
        "quality_computed": False,
        "masks_created": False,
    }
    prepared = {"source_bindings": {"protocol": {"path": str(tmp_path / "runtime/protocol.json")}}}
    manifest = {"identity_sha256": "run"}
    monkeypatch.setattr(
        gate, "validate_sources", lambda *a: (copy.deepcopy(receipt), prepared, manifest)
    )
    monkeypatch.setattr(gate, "load_helpers", lambda *a: helper)
    monkeypatch.setattr(gate, "load_router", lambda *a: None)
    inference = [{k: v for k, v in row.items() if not k.endswith("_metrics")} for row in cases]
    monkeypatch.setattr(gate, "load_inference_cases", lambda *a: inference)
    allocated = []
    real_mkdtemp = gate.tempfile.mkdtemp

    def track_staging(**kwargs):
        path = real_mkdtemp(**kwargs)
        allocated.append(Path(path))
        return path

    monkeypatch.setattr(gate.tempfile, "mkdtemp", track_staging)

    def score_only_after_saved_masks(*args):
        assert (allocated[-1] / "masks.jsonl").is_file()
        assert not output.exists()
        return cases

    monkeypatch.setattr(gate, "attach_scores", score_only_after_saved_masks)
    design_path = tmp_path / "fixed_design.json"
    design_path.write_text(json.dumps(design))
    real_publish = gate.publish_staging

    def publish_only_complete(*args):
        _, _, staging, destination, _ = args
        assert staging.parent == destination.parent
        assert staging == allocated[-1]
        assert not destination.exists()
        assert gate.verify_status(design, design_path, staging, tmp_path)["analysis_complete"]
        return real_publish(*args)

    monkeypatch.setattr(gate, "publish_staging", publish_only_complete)
    interrupted = None
    if interrupt_at:
        original_step = getattr(gate, interrupt_at)

        def interrupt(*args):
            raise KeyboardInterrupt("synthetic interruption")

        monkeypatch.setattr(gate, interrupt_at, interrupt)
        with pytest.raises(KeyboardInterrupt, match="synthetic interruption"):
            gate.run(design, design_path, output, tmp_path)
        assert not output.exists()
        status = gate.verify_status(design, design_path, output, tmp_path)
        assert status["analysis_complete"] is False and status["status"] == "not_started"
        assert len(allocated) == 1
        interrupted = allocated[0]
        interrupted_files = {p.name: p.read_bytes() for p in interrupted.iterdir()}
        assert "masks.jsonl" in interrupted_files
        monkeypatch.setattr(gate, interrupt_at, original_step)
    result = gate.run(design, design_path, output, tmp_path)
    assert result["status"] == "complete" and result["published_by_atomic_rename"] is True
    assert result["reused_existing"] is False and not allocated[-1].exists()
    if interrupted:
        assert len(allocated) == 2 and allocated[1] != interrupted
        assert {p.name: p.read_bytes() for p in interrupted.iterdir()} == interrupted_files
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    monkeypatch.setattr(gate, "analyze_cases", lambda *a: pytest.fail("status reran bootstrap"))
    monkeypatch.setattr(gate, "load_inference_cases", lambda *a: pytest.fail("reuse reread cases"))
    status = gate.verify_status(design, design_path, output, tmp_path)
    assert status["analysis_complete"] is True and status["bootstrap_rerun"] is False
    reused = gate.run(design, design_path, output, tmp_path)
    assert reused["analysis_complete"] is True and reused["reused_existing"] is True
    assert len(allocated) == (2 if interrupt_at else 1)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    (output / "policy_results.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="Output fingerprint"):
        gate.verify_status(design, design_path, output, tmp_path)


def test_status_not_started_has_no_analysis(tmp_path, design, monkeypatch):
    monkeypatch.setattr(gate, "validate_sources", lambda *a: pytest.fail("unexpected source work"))
    value = gate.verify_status(design, gate.DEFAULT_DESIGN, tmp_path / "absent")
    assert value["analysis_complete"] is False and value["status"] == "not_started"


def test_cli_validate_does_not_dispatch_run(tmp_path, design, monkeypatch, capsys):
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design))
    monkeypatch.setattr(gate, "DESIGN_SHA", gate.sha(path))
    monkeypatch.setattr(gate, "run", lambda *a: pytest.fail("validate started analysis"))
    monkeypatch.setattr(
        gate,
        "validate_sources",
        lambda *a: ({"status": "validated_no_analysis", "quality_computed": False}, None, None),
    )
    assert gate.main(["validate", "--design", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["quality_computed"] is False
