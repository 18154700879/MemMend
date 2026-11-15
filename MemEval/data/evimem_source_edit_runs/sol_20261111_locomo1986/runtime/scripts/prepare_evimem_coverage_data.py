#!/usr/bin/env python3
"""Derive label-blind LoCoMo development bundles for EviMem revision studies.

This is an offline data-preparation step. It makes no model or network calls,
does not alter the source bundle, and binds both outputs to one protocol file.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents_memory.evimem_validation_data import canonical, digest, file_sha  # noqa: E402

SOURCE_BUNDLE = ROOT / "data/evimem_selected_validation_20261109/locomo_smoke_source"
RAW_SOURCE = ROOT / "data/locomo10.json"
PROTOCOL = ROOT / "experiments/evimem_coverage_revision_sol_v1.json"
OUTPUT = ROOT / "data/evimem_coverage_validation_20261109"
SOURCE_MANIFEST_SHA256 = "bd7af35b6ab9411ee4d08bcbd07d23428e51586031f2ec856966a58e28356531"
CALIBRATION_IDS_SHA256 = "5482a37eb07f1100b1b170a383d58dfb193304f5d5baefa6a861181d44b75eb4"
SELECTION_SEED = "evimem_locomo_calibration_v1"
SUPPORTED_STUDIES = {"coverage_revision_ablation_v1", "direct_revision_ablation_v1"}
INPUT_FIELDS = {"case_id", "group_id", "question", "question_date", "conversation", "upstream"}


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _load_source_manifest(
    source_bundle: Path,
    raw_source: Path,
    expected_manifest_sha256: str | None,
) -> tuple[dict, str]:
    manifest_path = source_bundle / "manifest.json"
    manifest_sha256 = file_sha(manifest_path)
    if expected_manifest_sha256 and manifest_sha256 != expected_manifest_sha256:
        raise ValueError("Source bundle manifest differs from the frozen source")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("mode") != "raw-locomo"
        or manifest.get("freshness") != "development"
        or manifest.get("freshness_gate_passed") is not False
        or manifest.get("frozen_upstream") is not None
        or manifest.get("gold_fields_in_inference") is not False
    ):
        raise ValueError("Source bundle must be raw LoCoMo development data without frozen roots")
    for filename, field in (("inputs.jsonl", "inputs_sha256"), ("targets.jsonl", "targets_sha256")):
        if file_sha(source_bundle / filename) != manifest.get(field):
            raise ValueError(f"Source {filename} does not match its manifest")
    if file_sha(raw_source) != manifest.get("source_sha256"):
        raise ValueError("Raw LoCoMo source does not match the source bundle manifest")
    return manifest, manifest_sha256


def _scan_inputs(path: Path, manifest: dict) -> tuple[list[str], dict[str, list[str]]]:
    ordered_ids: list[str] = []
    groups: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank source input line {line_number}")
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) - INPUT_FIELDS:
                raise ValueError("Source inference row has an unexpected field")
            case_id, group_id = row.get("case_id"), row.get("group_id")
            if (
                not isinstance(case_id, str)
                or not case_id
                or not isinstance(group_id, str)
                or not group_id
                or not isinstance(row.get("question"), str)
                or not isinstance(row.get("conversation"), dict)
                or row.get("upstream") != {}
            ):
                raise ValueError("Invalid source inference row or nonempty upstream")
            if case_id in seen:
                raise ValueError("Duplicate source case ID")
            seen.add(case_id)
            ordered_ids.append(case_id)
            groups[group_id].append(case_id)
    if (
        len(ordered_ids) != manifest.get("input_count")
        or len(groups) != manifest.get("group_count")
    ):
        raise ValueError("Source case or group count differs from its manifest")
    return ordered_ids, groups


def select_calibration_ids(groups: dict[str, list[str]], per_group: int = 15) -> list[str]:
    """Select within each group using case IDs alone; never inspect targets."""
    if per_group < 1 or not groups:
        raise ValueError("Expected a positive per-group count and nonempty groups")
    selected: list[str] = []
    for group_id in sorted(groups):
        case_ids = groups[group_id]
        if len(case_ids) < per_group:
            raise ValueError(f"Group {group_id} has fewer than {per_group} cases")
        selected.extend(
            sorted(
                case_ids,
                key=lambda case_id: (digest([SELECTION_SEED, case_id]), case_id),
            )[:per_group]
        )
    return selected


def _reject_non_json_number(value: str) -> None:
    raise ValueError(f"Non-JSON numeric reference: {value}")


def _reference_as_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if type(value) is int or isinstance(value, Decimal):
        return str(value)
    raise ValueError("Reference must be a string or JSON number")


def _load_targets(path: Path, input_ids: list[str]) -> dict[str, dict]:
    targets: dict[str, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank source target line {line_number}")
            # Decimal keeps every decimal digit in a JSON numeric reference.
            row = json.loads(line, parse_float=Decimal, parse_constant=_reject_non_json_number)
            if not isinstance(row, dict) or "reference" not in row:
                raise ValueError("Invalid source target row")
            case_id = row.get("case_id")
            if not isinstance(case_id, str) or case_id in targets:
                raise ValueError("Missing or duplicate target case ID")
            row["reference"] = _reference_as_text(row["reference"])
            targets[case_id] = row
    if set(targets) != set(input_ids):
        raise ValueError("Source input and target case IDs differ")
    return targets


def _selected_input_lines(path: Path, selected_ids: list[str]) -> dict[str, str]:
    selected = set(selected_ids)
    lines: dict[str, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            case_id = row["case_id"]
            if case_id in selected:
                lines[case_id] = line
    if set(lines) != selected:
        raise ValueError("Selected calibration cases disappeared from the source")
    return lines


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def _manifest(
    source: dict,
    source_bundle: Path,
    source_manifest_sha256: str,
    protocol_sha256: str,
    role: str,
    case_ids: list[str],
    group_count: int,
    per_group: int,
) -> dict:
    manifest = copy.deepcopy(source)
    source_count = source["input_count"]
    # Every source question and session was already exposed in this LoCoMo
    # development bundle. Its per-case overlap counts therefore scale exactly.
    source_overlap = source.get("overlap_counts", {})
    if source_overlap != {"question": source_count, "session": source_count}:
        raise ValueError("Source exposure counts cannot be projected onto the subset")
    manifest.update(
        protocol_sha256=protocol_sha256,
        previous_protocol_sha256=source["protocol_sha256"],
        rebound_from_manifest_sha256=source_manifest_sha256,
        input_count=len(case_ids),
        group_count=group_count,
        overlap_counts={"question": len(case_ids), "session": len(case_ids)},
        freshness="development",
        freshness_gate_passed=False,
        freshness_reason=(
            "Known previously exposed LoCoMo development data; this matched mechanism "
            "study is not independent new-data confirmation"
        ),
        frozen_upstream=None,
        source_id_policy="Ordinal source IDs from the raw LoCoMo source bundle",
        source_bundle={
            "path": _display_path(source_bundle),
            "manifest_sha256": source_manifest_sha256,
            "inputs_sha256": source["inputs_sha256"],
            "targets_sha256": source["targets_sha256"],
        },
        selection={
            "role": role,
            "rule": (
                "within each group, SHA256(canonical([seed, case_id])) ascending; "
                "then group_id ascending"
                if role == "calibration150"
                else "all source cases in source input order"
            ),
            "seed": SELECTION_SEED if role == "calibration150" else None,
            "per_group": per_group if role == "calibration150" else None,
            "ordered_case_ids_sha256": digest(case_ids),
            "source_input_count": source_count,
            "label_blind": True,
        },
    )
    manifest.pop("inputs_sha256")
    manifest.pop("targets_sha256")
    return manifest


def prepare_bundles(
    source_bundle: Path,
    raw_source: Path,
    protocol_path: Path,
    output_root: Path,
    *,
    per_group: int = 15,
    expected_groups: int | None = 10,
    expected_source_count: int | None = 1986,
    expected_source_manifest_sha256: str | None = SOURCE_MANIFEST_SHA256,
    expected_calibration_ids_sha256: str | None = CALIBRATION_IDS_SHA256,
) -> dict:
    source_bundle = Path(source_bundle)
    raw_source = Path(raw_source)
    protocol_path = Path(protocol_path)
    output_root = Path(output_root)
    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise ValueError("Refusing to replace an existing prepared dataset")
    source, source_manifest_sha256 = _load_source_manifest(
        source_bundle, raw_source, expected_source_manifest_sha256
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("study") not in SUPPORTED_STUDIES:
        raise ValueError("Expected a supported EviMem revision-ablation protocol")
    protocol_sha256 = file_sha(protocol_path)
    source_input_ids, groups = _scan_inputs(source_bundle / "inputs.jsonl", source)
    if expected_groups is not None and len(groups) != expected_groups:
        raise ValueError("Unexpected number of source conversation groups")
    if expected_source_count is not None and len(source_input_ids) != expected_source_count:
        raise ValueError("Unexpected source question count")
    calibration_ids = select_calibration_ids(groups, per_group)
    calibration_ids_sha256 = digest(calibration_ids)
    if (
        expected_calibration_ids_sha256 is not None
        and calibration_ids_sha256 != expected_calibration_ids_sha256
    ):
        raise ValueError("Calibration case ID inventory differs from the frozen selection")
    targets = _load_targets(source_bundle / "targets.jsonl", source_input_ids)
    calibration_lines = _selected_input_lines(source_bundle / "inputs.jsonl", calibration_ids)

    # All integrity and selection checks above finish before creating outputs.
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for role, case_ids in (
        ("calibration150", calibration_ids),
        ("locomo_full1986", source_input_ids),
    ):
        output_dir = output_root / role
        output_dir.mkdir(exist_ok=False)
        input_path = output_dir / "inputs.jsonl"
        if role == "locomo_full1986":
            shutil.copyfile(source_bundle / "inputs.jsonl", input_path)
        else:
            with input_path.open("x", encoding="utf-8") as stream:
                for case_id in case_ids:
                    stream.write(calibration_lines[case_id])
        _write_rows(output_dir / "targets.jsonl", [targets[case_id] for case_id in case_ids])
        manifest = _manifest(
            source,
            source_bundle,
            source_manifest_sha256,
            protocol_sha256,
            role,
            case_ids,
            len(groups),
            per_group,
        )
        manifest["inputs_sha256"] = file_sha(input_path)
        manifest["targets_sha256"] = file_sha(output_dir / "targets.jsonl")
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        summaries[role] = {
            "path": _display_path(output_dir),
            "input_count": len(case_ids),
            "group_count": len(groups),
            "inputs_sha256": manifest["inputs_sha256"],
            "targets_sha256": manifest["targets_sha256"],
            "ordered_case_ids_sha256": manifest["selection"]["ordered_case_ids_sha256"],
        }
    return {
        "source_manifest_sha256": source_manifest_sha256,
        "protocol_sha256": protocol_sha256,
        "bundles": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=SOURCE_BUNDLE)
    parser.add_argument("--raw-source", type=Path, default=RAW_SOURCE)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = prepare_bundles(args.source_bundle, args.raw_source, args.protocol, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
