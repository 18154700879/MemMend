#!/usr/bin/env python3
"""Offline length matching and frozen-proposal checks; never invokes a model."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run_propmem_focus_mechanisms as runner

from agents_memory import propmem_focus_mechanisms as mechanism
from agents_memory import propmem_quality as quality
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem_premise_paths import P1, POLICIES, allowed_operations


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(values):
    array = np.asarray(values, dtype=float)
    return {
        "n": len(values), "mean": float(array.mean()),
        **{f"p{p}": float(np.percentile(array, p)) for p in (0, 50, 90, 95, 99, 100)},
    }


def request_probe():
    captured = []

    def create(**request):
        captured.append(request)
        raise RuntimeError("OFFLINE_REQUEST_PROBE_NO_MODEL")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, captured


def main():
    started = time.monotonic()
    args = runner.parse_args(["--dry-run"])
    anchors, previous, _, systems, profile, provenance = runner.a20.prepare(args)
    _, _, replays, control_provenance = runner.load_controls(
        args, anchors, previous, systems, profile, provenance
    )
    print(f"Verified {len(anchors)} full and no-focus controls without API calls", flush=True)
    parents = {row["question_id"]: row for row in previous}
    random_rows = []
    replay_counts = {name: Counter() for name in mechanism.FROZEN_SOURCES}
    per_arm_hashes = {name: [] for name in mechanism.FROZEN_SOURCES}
    for i, anchor in enumerate(anchors, 1):
        qid = anchor["question_id"]
        system = systems[anchor["sample_id"]]
        question, candidate, prior = (
            anchor["question"], anchor["predicted"], parents[qid]["predicted"]
        )
        active = bool(allowed_operations(question, candidate, prior, POLICIES[P1]))
        for variant in mechanism.FROZEN_SOURCES:
            frozen = runner.frozen_diagnostic(variant, qid, replays)
            client, probes = request_probe()
            answer, diag = mechanism.review_mechanism(
                system, question, candidate, prior, client,
                profile.reader_model, profile.answer, variant, frozen_diagnostic=frozen,
            )
            assert not diag["calls"]
            validated = frozen.get("proposal_validation") or {}
            changes = active and validated.get("valid") and validated.get("decision") == "ABSTAIN"
            needs_verification = bool(changes and variant != "no_focus_no_verifier")
            assert len(probes) == int(needs_verification)
            if needs_verification:
                assert diag["status"] == "request_error"
                assert diag["error"] == "OFFLINE_REQUEST_PROBE_NO_MODEL"
            elif variant == "no_focus_no_verifier" and changes:
                assert answer == "None" and diag["status"] == "accepted"
            else:
                assert answer == candidate
            replay_counts[variant]["questions"] += 1
            replay_counts[variant]["reused_proposal_requests"] += len(diag["reused_calls"])
            replay_counts[variant]["new_verifier_requests_would_be_needed"] += len(probes)
            replay_counts[variant]["offline_no_verifier_changes"] += bool(
                variant == "no_focus_no_verifier" and changes
            )
            per_arm_hashes[variant].append({
                "question_id": qid, "source_requests": diag["source_request_hashes"],
                "planned_new_request_sha256": content_hash(probes[0]) if probes else None,
            })
        if active:
            sessions = sorted(
                system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id)
            )
            relevant, _ = quality.focused_sources(
                question, candidate, sessions, system.entity_names
            )
            selected, diagnostic = mechanism.random_focus(question, candidate, sessions, relevant)
            assert len(selected) == len(relevant)
            assert not diagnostic["fallback_original_focus_for_budget"]
            random_rows.append({
                "question_id": qid, "sample_id": anchor["sample_id"], **diagnostic,
                "relative_token_residual": diagnostic["token_residual"]
                / max(1, diagnostic["target_tokens"]),
                "source_overlap_fraction": diagnostic["overlap_with_relevant"]
                / max(1, diagnostic["target_turn_count"]),
            })
        if i % 100 == 0 or i == len(anchors):
            print(
                f"{i}/{len(anchors)} checked; {len(random_rows)} active; "
                f"{time.monotonic() - started:.1f}s elapsed", flush=True,
            )
    report = {
        "status": "complete", "created_at": datetime.now(timezone.utc).isoformat(),
        "new_model_calls": 0, "new_scores_computed": 0,
        "request_probe": "Captures planned requests, then raises locally; no response is generated",
        "n_questions": len(anchors), "n_active_routes": len(random_rows),
        "control_provenance": control_provenance,
        "random_policy": mechanism.mechanism_manifest("random_focus")["random_focus"],
        "random_summary": {
            "target_tokens": distribution([r["target_tokens"] for r in random_rows]),
            "actual_tokens": distribution([r["actual_tokens"] for r in random_rows]),
            "signed_token_residual": distribution([r["token_residual"] for r in random_rows]),
            "absolute_token_residual": distribution([
                abs(r["token_residual"]) for r in random_rows
            ]),
            "absolute_relative_residual": distribution([
                abs(r["relative_token_residual"]) for r in random_rows
            ]),
            "source_overlap_fraction": distribution([
                r["source_overlap_fraction"] for r in random_rows
            ]),
            "same_sources_count": sum(r["same_sources_as_relevant"] for r in random_rows),
            "same_sources_fraction": sum(r["same_sources_as_relevant"] for r in random_rows)
            / len(random_rows),
            "zero_focus_count": sum(r["target_turn_count"] == 0 for r in random_rows),
            "positive_residual_count": sum(r["token_residual"] > 0 for r in random_rows),
            "negative_residual_count": sum(r["token_residual"] < 0 for r in random_rows),
            "fallback_count": 0,
        },
        "frozen_arm_replay": {name: dict(counts) for name, counts in replay_counts.items()},
        "planned_request_inventory_sha256": {
            name: content_hash(rows) for name, rows in per_arm_hashes.items()
        },
        "design_sha256": sha(runner.ROOT / "src/agents_memory/propmem_focus_mechanisms.py"),
        "checker_sha256": sha(Path(__file__).resolve()),
        "elapsed_seconds": time.monotonic() - started,
        "random_questions": random_rows,
    }
    output = runner.ROOT / "data/mechanism_extension_20260916/focus_design_check.json"
    atomic_write_json(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "random_questions"}), flush=True)


if __name__ == "__main__":
    main()
