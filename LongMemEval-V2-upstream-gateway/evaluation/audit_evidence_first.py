#!/usr/bin/env python3
"""Offline source/timing/packing audit. Does not call models or estimate accuracy."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_modules.action_timing import resolve_action_alignment
from memory_modules.evidence_first import render_selected_spans


def audit(run_dir: Path, trajectories_dir: Path) -> dict:
    trajectories = {}
    source_hashes = {}
    timing = Counter()
    examples = []
    target_re = re.compile(r"(?:click|fill|press|select_option|clear|check|uncheck)\(['\"]([^'\"]+)")
    for path in sorted(trajectories_dir.glob("*/trajectory.json")):
        raw = path.read_bytes()
        trajectory = json.loads(raw)
        tid = trajectory["id"]
        trajectories[tid] = trajectory
        source_hashes[tid] = hashlib.sha256(raw).hexdigest()
        states = trajectory["states"]
        timing["trajectories"] += 1
        timing["states"] += len(states)
        timing[resolve_action_alignment(trajectory)] += 1
        for pos, state in enumerate(states[1:], 1):
            for oid in target_re.findall(state.get("action") or ""):
                previous = f"[{oid}]" in (states[pos - 1].get("text") or "")
                current = f"[{oid}]" in (state.get("text") or "")
                timing["target_in_previous_only"] += previous and not current
                timing["target_in_current_only"] += current and not previous
                if previous and not current and len(examples) < 5:
                    examples.append({"trajectory_id": tid, "action_stored_at": pos,
                                     "target_observed_at": pos - 1, "target_id": oid})
    totals = Counter()
    rows = []
    for question_dir in sorted((run_dir / "query_traces").glob("*")):
        paths = sorted(question_dir.glob("attempt_*/summary.json"), key=lambda p: int(p.parent.name.split("_")[-1]))
        if not paths:
            continue
        summary = json.loads(paths[-1].read_text())
        spans = summary.get("trajectory_spans_valid") or []
        if not spans:
            totals["final_attempts_without_spans"] += 1
            continue
        if any(s["trajectory_id"] not in trajectories for s in spans):
            totals["missing_trajectory"] += 1
            continue
        raw_question = summary.get("question_payload", {}).get("question")
        question = raw_question.get("text") if isinstance(raw_question, dict) else raw_question
        if not isinstance(question, str) or not question.strip():
            totals["missing_question_text"] += 1
            continue
        normalized = {"memory_markdown": summary.get("memory_markdown", ""), "trajectory_spans_valid": spans}
        # Import through the registry first, as required by the repository's
        # backend registrations. This comparator runs no agent/model code.
        from memory_modules.memory import build_memory  # noqa: F401
        from memory_modules.codex import format_span_header, format_state_text
        baseline_parts = [normalized["memory_markdown"]]
        for number, span in enumerate(spans, 1):
            data = trajectories[span["trajectory_id"]]
            start, end = span["start_state_index"], span["end_state_index"]
            baseline_parts.append(format_span_header(number, data, start, end))
            baseline_parts.extend(format_state_text(state, "axtree") for state in data["states"][start:end + 1])
        baseline_chars = sum(map(len, baseline_parts))
        rendered = {}
        for expand in (False, True):
            _, metadata = render_selected_spans(
                query=question, normalized_output=normalized, load_trajectory=trajectories.get,
                workspace_dir=trajectories_dir.parent, evidence_mode="axtree", expand_transitions=expand,
            )
            originals = {(s["trajectory_id"], pos) for s in spans
                         for pos in range(s["start_state_index"], s["end_state_index"] + 1)}
            delivered = {(s["trajectory_id"], s["state_position"]) for s in metadata["source_states"]}
            if not originals <= delivered:
                raise AssertionError("Packing dropped an original source state")
            if metadata["selected_state_count"] > 20:
                raise AssertionError("Packing exceeded the source-state budget")
            for source in metadata["source_states"]:
                raw_text = trajectories[source["trajectory_id"]]["states"][source["state_position"]].get("text") or ""
                if hashlib.sha256(raw_text.encode()).hexdigest() != source["observation_sha256"]:
                    raise AssertionError("Packing altered a source observation")
            rendered[expand] = metadata
        totals["audited_questions"] += 1
        totals["baseline_renderer_text_chars"] += baseline_chars
        totals["same_states_text_chars"] += rendered[False]["text_chars"]
        totals["expanded_text_chars"] += rendered[True]["text_chars"]
        totals["questions_with_added_endpoints"] += rendered[True]["added_transition_endpoints"] > 0
        totals["added_endpoints"] += rendered[True]["added_transition_endpoints"]
        totals["identical_observations_reused"] += rendered[True]["identical_observations_reused"]
        rows.append({"question_id": question_dir.name, "summary_sha256": hashlib.sha256(paths[-1].read_bytes()).hexdigest(),
                     "baseline_renderer_chars": baseline_chars,
                     "same_states_chars": rendered[False]["text_chars"], "expanded_chars": rendered[True]["text_chars"],
                     "original_states": rendered[True]["original_state_count"],
                     "selected_states": rendered[True]["selected_state_count"],
                     "added_endpoints": rendered[True]["added_transition_endpoints"]})
    baseline_total = totals["baseline_renderer_text_chars"]
    return {"kind": "offline_source_audit_not_accuracy", "run_dir": str(run_dir.resolve()),
            "trajectories_dir": str(trajectories_dir.resolve()), "timing": dict(timing),
            "implementation_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                                      ("memory_modules/action_timing.py", "memory_modules/evidence_first.py",
                                       "memory_modules/complete_evidence.py", "evaluation/audit_evidence_first.py")},
            "timing_examples": examples, "totals": dict(totals),
            "same_states_text_reduction_fraction": (1 - totals["same_states_text_chars"] / baseline_total) if baseline_total else None,
            "all_original_sources_preserved": True, "source_hashes": source_hashes, "questions": rows,
            "limitations": "Historical spans and source observations only. No Reader/Judge calls; no accuracy estimate. "
                           "Character counts are not tokens or latency. Expanded evidence may increase context length."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trajectories-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trajectories_dir = args.trajectories_dir or args.run_dir / "memory_workspace/shared/trajectories"
    if not trajectories_dir.is_dir() or not (args.run_dir / "query_traces").is_dir():
        parser.error("An existing trajectory directory and run query_traces directory are required")
    report = audit(args.run_dir, trajectories_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"source_hashes", "questions", "timing_examples"}}, indent=2))


if __name__ == "__main__":
    main()
