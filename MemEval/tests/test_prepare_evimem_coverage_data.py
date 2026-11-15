"""Offline checks for the label-blind LoCoMo coverage-study data preparation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents_memory import evimem_validation_transport as transport
from agents_memory.evimem_validation_data import file_sha, write_bundle

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preparer = _load_script(
    "prepare_evimem_coverage_data", ROOT / "scripts/prepare_evimem_coverage_data.py"
)
runner = _load_script(
    "run_evimem_validation_for_coverage_data", ROOT / "scripts/run_evimem_validation.py"
)
PROTOCOL = ROOT / "experiments/evimem_coverage_revision_sol_v1.json"


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    raw_source = tmp_path / "locomo.json"
    raw_source.write_text("[]\n", encoding="utf-8")
    source = tmp_path / "source_bundle"
    # The intentionally shuffled source order differs from the selection order.
    identities = [("b", 3), ("a", 0), ("b", 0), ("a", 3),
                  ("a", 1), ("b", 1), ("a", 2), ("b", 2)]
    inputs = []
    targets = []
    for group, index in identities:
        case_id = f"{group}{index}"
        inputs.append({
            "case_id": case_id,
            "group_id": f"group_{group}",
            "question": f"Question for {case_id}?",
            "conversation": {"session_1": [{"speaker": "A", "text": f"Evidence {case_id}"}]},
            "upstream": {},
        })
        targets.append({
            "case_id": case_id,
            "reference": 2022 if case_id == "a3" else (
                "DECIMAL_MARKER" if case_id == "b0" else f"Answer {case_id}"
            ),
            "category": 1,
            "native_id": case_id,
        })
    manifest = {
        "schema_version": 1,
        "mode": "raw-locomo",
        "split": None,
        "protocol_sha256": "a" * 64,
        "source_sha256": file_sha(raw_source),
        "source_provenance": {"path": str(raw_source)},
        "exposure_ledger_sha256": "b" * 64,
        "input_count": len(inputs),
        "source_question_count": len(inputs),
        "excluded_count": 0,
        "overlap_counts": {"question": len(inputs), "session": len(inputs)},
        "group_count": 2,
        "freshness": "development",
        "freshness_gate_passed": False,
        "gold_fields_in_inference": False,
        "frozen_upstream": None,
    }
    write_bundle(source, inputs, targets, manifest)
    # A literal JSON decimal is used to detect binary-float rounding in the
    # reference conversion. The source bundle hash is rebound to this fixture.
    target_path = source / "targets.jsonl"
    target_path.write_text(
        target_path.read_text(encoding="utf-8").replace(
            '"reference":"DECIMAL_MARKER"',
            '"reference":1.23456789012345678901234567890123456789',
        ),
        encoding="utf-8",
    )
    manifest["targets_sha256"] = file_sha(target_path)
    (source / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return source, raw_source


def _prepare(
    tmp_path: Path,
    source: Path,
    raw_source: Path,
    output: Path | None = None,
    protocol: Path = PROTOCOL,
):
    return preparer.prepare_bundles(
        source,
        raw_source,
        protocol,
        output or tmp_path / "derived",
        per_group=2,
        expected_groups=2,
        expected_source_count=8,
        expected_source_manifest_sha256=file_sha(source / "manifest.json"),
        expected_calibration_ids_sha256=None,
    )


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_group_selection_is_deterministic_and_ignores_source_order():
    groups = {"group_b": ["b3", "b0", "b1", "b2"],
              "group_a": ["a0", "a3", "a1", "a2"]}
    expected = ["a3", "a1", "b0", "b2"]
    assert preparer.select_calibration_ids(groups, 2) == expected
    assert preparer.select_calibration_ids({
        "group_a": list(reversed(groups["group_a"])),
        "group_b": list(reversed(groups["group_b"])),
    }, 2) == expected


def test_bundles_bind_protocol_preserve_development_and_normalize_gold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    source, raw_source = _fixture(tmp_path)
    result = _prepare(tmp_path, source, raw_source)
    output = tmp_path / "derived"
    calibration = output / "calibration150"
    full = output / "locomo_full1986"
    assert result["protocol_sha256"] == file_sha(PROTOCOL)
    assert [row["case_id"] for row in _rows(calibration / "inputs.jsonl")] == [
        "a3", "a1", "b0", "b2"
    ]
    assert (full / "inputs.jsonl").read_bytes() == (source / "inputs.jsonl").read_bytes()
    assert [row["case_id"] for row in _rows(full / "targets.jsonl")] == [
        row["case_id"] for row in _rows(full / "inputs.jsonl")
    ]
    targets = {row["case_id"]: row["reference"] for row in _rows(full / "targets.jsonl")}
    assert targets["a3"] == "2022"
    assert targets["b0"] == "1.23456789012345678901234567890123456789"
    assert all(isinstance(reference, str) for reference in targets.values())
    for bundle, count in ((calibration, 4), (full, 8)):
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["protocol_sha256"] == file_sha(PROTOCOL)
        assert manifest["source_bundle"]["manifest_sha256"] == file_sha(source / "manifest.json")
        assert manifest["source_provenance"] == {"path": str(raw_source)}
        assert manifest["exposure_ledger_sha256"] == "b" * 64
        assert manifest["freshness"] == "development"
        assert manifest["freshness_gate_passed"] is False
        assert manifest["frozen_upstream"] is None
        assert manifest["input_count"] == count
        assert manifest["overlap_counts"] == {"question": count, "session": count}
        assert manifest["inputs_sha256"] == file_sha(bundle / "inputs.jsonl")
        assert manifest["targets_sha256"] == file_sha(bundle / "targets.jsonl")
        assert all(row["upstream"] == {} for row in _rows(bundle / "inputs.jsonl"))

    monkeypatch.setattr(
        transport, "make_client", lambda *args, **kwargs: pytest.fail("plan created an API client")
    )
    args = SimpleNamespace(
        data=calibration,
        protocol=PROTOCOL,
        output=None,
        limit=None,
        budgets=None,
        arms=None,
    )
    plan = runner.plan(args)
    assert plan["status"] == "plan_only_no_api_calls"
    assert plan["questions"] == 4
    assert plan["source_groups"] == 2
    assert plan["freshness"] == "development"
    assert plan["judge_call_upper_bound"] == 4 * 8


def test_preflight_rejects_mutations_before_writing_and_never_overwrites(tmp_path: Path):
    source, raw_source = _fixture(tmp_path)
    output = tmp_path / "derived"
    _prepare(tmp_path, source, raw_source, output)
    previous_sha = file_sha(output / "calibration150/inputs.jsonl")
    with pytest.raises(ValueError, match="Refusing to replace"):
        _prepare(tmp_path, source, raw_source, output)
    assert file_sha(output / "calibration150/inputs.jsonl") == previous_sha

    raw_source.write_text("[{}]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Raw LoCoMo source"):
        _prepare(tmp_path, source, raw_source, tmp_path / "raw_changed")
    assert not (tmp_path / "raw_changed").exists()

    raw_source.write_text("[]\n", encoding="utf-8")
    (source / "inputs.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Source inputs.jsonl"):
        _prepare(tmp_path, source, raw_source, tmp_path / "inputs_changed")
    assert not (tmp_path / "inputs_changed").exists()


def test_direct_study_reuses_frozen_selection_without_changing_coverage(tmp_path: Path):
    source, raw_source = _fixture(tmp_path)
    coverage_root = tmp_path / "coverage"
    direct_root = tmp_path / "direct"
    coverage_summary = _prepare(tmp_path, source, raw_source, coverage_root)
    source_sha_before = file_sha(source / "manifest.json")

    direct_protocol = tmp_path / "direct_protocol.json"
    direct_config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    direct_config["study"] = "direct_revision_ablation_v1"
    direct_config["name"] = "offline_direct_preparation_test"
    direct_protocol.write_text(json.dumps(direct_config), encoding="utf-8")
    direct_summary = _prepare(tmp_path, source, raw_source, direct_root, direct_protocol)

    assert file_sha(source / "manifest.json") == source_sha_before
    assert direct_summary["protocol_sha256"] == file_sha(direct_protocol)
    assert direct_summary["protocol_sha256"] != coverage_summary["protocol_sha256"]
    for role in ("calibration150", "locomo_full1986"):
        for filename in ("inputs.jsonl", "targets.jsonl"):
            assert (direct_root / role / filename).read_bytes() == (
                coverage_root / role / filename
            ).read_bytes()
        direct_manifest = json.loads((direct_root / role / "manifest.json").read_text())
        coverage_manifest = json.loads((coverage_root / role / "manifest.json").read_text())
        assert direct_manifest["selection"] == coverage_manifest["selection"]
        assert direct_manifest["source_bundle"] == coverage_manifest["source_bundle"]
        assert direct_manifest["freshness"] == "development"
        assert direct_manifest["freshness_gate_passed"] is False
        assert direct_manifest["protocol_sha256"] == file_sha(direct_protocol)

    invalid_config = dict(direct_config, study="unregistered_ablation")
    invalid_protocol = tmp_path / "invalid_protocol.json"
    invalid_protocol.write_text(json.dumps(invalid_config), encoding="utf-8")
    with pytest.raises(ValueError, match="supported EviMem revision-ablation"):
        _prepare(tmp_path, source, raw_source, tmp_path / "invalid", invalid_protocol)
    assert not (tmp_path / "invalid").exists()
