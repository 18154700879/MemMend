#!/usr/bin/env python3
"""Offline annotated-support coverage audit; labels never enter Reader requests."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from agents_memory.checkpoint import content_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    replay = json.loads(args.replay.read_text())
    if replay["dataset_sha256"] != content_hash(source):
        raise ValueError("Dataset hash mismatch")
    artifact = json.loads(args.results.read_text())
    if artifact["summary"]["n_questions"] != len(artifact["results"]):
        raise ValueError("Incomplete results")
    results = {r["question_id"]: r for r in artifact["results"]}
    coverage = Counter()
    sampled = defaultdict(list)
    unknown = []
    rows = []
    for conv in source:
        session_by_turn = {}
        for key, turns in conv["conversation"].items():
            if key.startswith("session_") and isinstance(turns, list):
                for turn in turns:
                    if turn.get("dia_id") in session_by_turn:
                        raise ValueError("Ambiguous turn ID within conversation")
                    if turn.get("dia_id"):
                        session_by_turn[turn["dia_id"]] = key
        for ordinal, qa in enumerate(conv["qa"]):
            qid = f"{conv['sample_id']}:{ordinal}:{content_hash(qa)}"
            if not str(qa.get("answer", "")).strip():
                group = "unanswerable"
            elif not qa.get("evidence"):
                group = "no_annotation"
            elif any(e not in session_by_turn for e in qa["evidence"]):
                group = "unresolved_annotation"
                unknown.append({"question_id": qid, "unknown": [e for e in qa["evidence"] if e not in session_by_turn]})
            else:
                selected = set(replay["questions"][qid]["selected_session_ids"])
                hits = [session_by_turn[e] in selected for e in set(qa["evidence"])]
                group = "all_support_selected" if all(hits) else "partial_support_selected" if any(hits) else "no_support_selected"
            coverage[group] += 1
            if qid in results:
                result = results[qid]
                expected_sessions = replay["questions"][qid]["selected_session_ids"]
                if result.get("answer_status") == "ok" and result["answer_diagnostics"]["raw_session_ids"] != expected_sessions:
                    raise ValueError("Result uses different source sessions")
                f1 = float(result.get("f1") or 0) if result.get("answer_status") == "ok" else 0.0
                sampled[group].append(f1)
                rows.append({"question_id": qid, "group": group, "f1": f1})
    output = {
        "scope": "Historical A3-compatible navigation replay; strict exact annotation IDs only",
        "dataset_sha256": replay["dataset_sha256"],
        "full_dataset_counts": dict(coverage),
        "sampled_result": str(args.results),
        "sampled_groups": {k: {"n": len(v), "question_micro_f1": mean(v)} for k, v in sorted(sampled.items())},
        "unresolved_annotations": unknown,
        "sampled_rows": rows,
        "limitation": "Annotated support is not necessarily exhaustive or uniquely necessary. Missing annotation IDs are reported without guessing corrections. This is a diagnostic, not an oracle accuracy bound.",
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in ("full_dataset_counts", "sampled_groups")}, indent=2))


if __name__ == "__main__":
    main()
