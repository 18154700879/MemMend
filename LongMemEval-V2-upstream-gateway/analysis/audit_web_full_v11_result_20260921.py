"""Read-only verification of the imported Web run; writes one separate report.

Saved Judge grades are checked and recomputed, never replaced. No API calls.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMPORTED = ROOT / "analysis/imported_web_full_v11_128k_c8_20260921"
RUN = IMPORTED / "runs/web_full_v11_v5_128k_c8_20260921"
SOURCE = IMPORTED / "runs/upstream_gateway_web_prefilter_top10_20260901_130444"
STAGES = {"v5": "01_blind_v5", "v6": "02_facts_v6", "v9": "03_pairwise_v9",
          "v10": "04_multiple_v10", "recovery": "05_unknown_v11"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def payload(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def indexed(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {row["question_id"]: row for row in rows}
    assert len(rows) == len(result), path
    return result


def effective(row):
    if row.get("candidate_score") is not None:
        assert row["status"] == "correction_proposed"
        assert type(row["candidate_score"]) is bool
        return row["candidate_answer"], row["candidate_score"]
    assert type(row["baseline_score"]) is bool
    return row["baseline_answer"], row["baseline_score"]


def paired(before, after):
    assert set(before) == set(after)
    gains = [qid for qid in before if not before[qid] and after[qid]]
    losses = [qid for qid in before if before[qid] and not after[qid]]
    return {"baseline_correct": sum(before.values()), "baseline_accuracy": sum(before.values()) / len(before),
            "improved": len(gains), "regressed": len(losses), "net_correct_change": len(gains) - len(losses),
            "improved_ids": gains, "regressed_ids": losses}


def main():
    manifest, metrics = read(RUN / "full_manifest.json"), read(RUN / "aggregated_metrics.json")
    identity = manifest["identity"]
    assert manifest["outcome"] == "complete"
    assert payload(identity) == manifest["fingerprint"] == metrics["run_fingerprint"]
    assert identity["method"] == metrics["method"] == "web_full_saved_evidence_v11_v5_128k_c8"
    assert identity["domain"] == "web" and identity["expected_questions"] == 240
    assert set(manifest["stages"]) == set(STAGES)
    for name, sha in identity["source_files"].items():
        assert digest(SOURCE / name) == sha, name
    for name, sha in identity["method_sha256"].items():
        assert digest(ROOT / name) == sha, name
    for name, sha in manifest["final_files"].items():
        assert digest(RUN / name) == sha, name
    records, prompts = indexed(SOURCE / "per_question.jsonl"), indexed(SOURCE / "prompt_rows.jsonl")
    final, predictions = indexed(RUN / "candidate_results.jsonl"), indexed(RUN / "predictions.jsonl")
    assert set(records) == set(prompts) == set(final) == set(predictions) == set(identity["selected_ids"])
    assert len(records) == 240
    assert read(SOURCE / "run_args.json")["domain"] == "web"
    before = {qid: bool(row["score_bool"] and not row["is_unknown"]) for qid, row in records.items()}
    tables, summaries, verified_files = {}, {}, 0
    for stage, folder in STAGES.items():
        directory = RUN / folder
        receipt = manifest["stages"][stage]
        actual = {str(p.relative_to(directory)): digest(p) for p in directory.rglob("*") if p.is_file()}
        assert actual == receipt["files_sha256"], stage
        verified_files += len(actual)
        saved, counts = read(directory / "pilot_manifest.json"), read(directory / "aggregated_metrics.json")
        stage_id = saved["identity"]
        assert payload(stage_id) == saved["fingerprint"] == receipt["run_fingerprint"] == counts["run_fingerprint"]
        assert stage_id["source_files"] == identity["source_files"]
        assert stage_id["method_sha256"] == identity["method_sha256"]
        assert stage_id["launcher_sha256"] == identity["method_sha256"]["run_web_full_v11_128k_c8.py"]
        assert len(saved["invocations"]) == 1 and saved["invocations"][0]["outcome"] == "complete"
        assert stage_id["settings"]["model"] == "userprofile_reader_2"
        assert stage_id["settings"]["reader_enable_thinking"] is True
        policy = stage_id["runtime_policy"]
        assert policy["concurrency"] == 8 and policy["request_timeout_seconds"] == 450
        assert policy["max_completion_tokens"] == (131072 if stage == "v5" else 16384)
        assert counts["transport"] == metrics["stage_costs"][stage]
        table, reviews = indexed(directory / "candidate_results.jsonl"), indexed(directory / "review_outputs.jsonl")
        assert set(table) == set(reviews) == set(stage_id["selected_inputs"])
        assert set(table) == set(records) if stage != "recovery" else True
        statuses = Counter(row["status"] for row in table.values())
        assert statuses == counts["pilot"]["statuses"]
        identity_keys = {"run_fingerprint", "question_id", "input_sha256"}
        for qid, row in table.items():
            checkpoint = read(directory / f"review_checkpoints/{qid}/result.json")
            expected = {"run_fingerprint": saved["fingerprint"], "question_id": qid,
                        "input_sha256": stage_id["selected_inputs"][qid]}
            assert all(checkpoint.get(key) == value for key, value in expected.items())
            assert {k: v for k, v in checkpoint.items() if k not in identity_keys} == {
                k: v for k, v in reviews[qid]["review"].items() if k not in identity_keys}
            assert checkpoint["status"] == row["status"]
            assert all(all(event.get(k) == v for k, v in expected.items()) for event in reviews[qid]["attempts"])
            if row["candidate_score"] is not None:
                score = read(directory / f"score_checkpoints/{qid}.json")
                assert score["run_fingerprint"] == saved["fingerprint"] and score["question_id"] == qid
                assert score["output_sha256"] == payload("\\boxed{" + row["candidate_answer"] + "}")
                assert score["score_bool"] == row["candidate_score"]
            if stage in {"v5", "v6", "v9"}:
                assert row["baseline_score"] == before[qid]
            if stage == "v10":
                assert (row["baseline_answer"], row["baseline_score"]) == effective(tables["v9"][qid])
        base = {qid: row["baseline_score"] for qid, row in table.items()}
        after = {qid: effective(row)[1] for qid, row in table.items()}
        comp = paired(base, after)
        for key, value in comp.items():
            assert counts["pilot"][key] == value, (stage, key)
        assert counts["pilot"]["if_proposals_applied_correct"] == sum(after.values())
        tables[stage] = table
        summaries[stage] = {"selected": len(table), "statuses": dict(statuses), "saved_grade_comparison": comp,
            "correct_if_all_proposals_applied_with_original_fallback": sum(after.values()),
            "transport": counts["transport"], "settings": {
                key: stage_id["settings"].get(key) for key in ("model", "reader_enable_thinking", "max_completion_tokens")}}

    groups = {"all_web": list(records)}
    for qid, prompt in prompts.items():
        groups.setdefault("all_abs" if prompt.get("is_abstention_problem") is True else "all_normal", []).append(qid)
        groups.setdefault("category:" + str(prompt.get("category", "unknown")), []).append(qid)
    recomputed = {}
    for name, ids in groups.items():
        scores = {qid: effective(final[qid])[1] for qid in ids}
        recomputed[name] = {"count": len(ids), "final_correct": sum(scores.values()),
            "final_accuracy": sum(scores.values()) / len(ids),
            "vs_original": paired({qid: before[qid] for qid in ids}, scores),
            "vs_v9": paired({qid: effective(tables["v9"][qid])[1] for qid in ids}, scores)}
    assert recomputed == metrics["cohorts"]
    for qid, prediction in predictions.items():
        assert (prediction["answer"], prediction["score_bool"]) == effective(final[qid])
        assert prediction["origin"] == final[qid]["origin"]

    # Run the frozen packet reconstruction without taking the runner's write locks.
    with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")) as network:
        import run_web_full_v11_128k_c8 as runner
        from evaluation.enterprise_generation_snapshot import GenerationSnapshot
        stages = runner.make_stages()
        for name in ("v5", "v6"):
            spec = stages[name]
            snapshot = GenerationSnapshot(RUN / STAGES[name], SOURCE, protocol=spec.protocol,
                required_method_files=spec.engine.METHOD_FILES, allowed_launchers=(runner.LAUNCHER,))
            snapshot._load()
            snapshot.validate_inputs(records, prompts, records)
            snapshot.assert_unchanged()
        combined = stages["recovery"].combine_rows(tables["v9"], tables["v10"], tables["recovery"], prompts)
        assert {r["question_id"]: r for r in combined} == final
        network.assert_not_called()
    unknown = [qid for qid, row in tables["v9"].items() if effective(row)[0].strip().upper() == "UNKNOWN"]
    assert set(unknown) == set(tables["recovery"]) and len(unknown) == metrics["unknown_recovery_selected"]
    trace = []
    for qid, row in final.items():
        original_answer = tables["v5"][qid]["baseline_answer"]
        answer, score = effective(row)
        trace.append({"question_id": qid, "category": prompts[qid]["category"],
            "is_abstention_problem": prompts[qid]["is_abstention_problem"],
            "original_answer": original_answer, "original_score": before[qid],
            "final_answer": answer, "final_score": score, "answer_changed_from_original": answer != original_answer,
            "origin": row["origin"], "v10_reason": row["v10_enrichment_reason"],
            "stage_answers": {name: {"answer": effective(table[qid])[0], "score": effective(table[qid])[1],
                "status": table[qid]["status"]} for name, table in tables.items() if qid in table}})
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source": str(SOURCE), "run": str(RUN),
        "method": metrics["method"], "fingerprint": manifest["fingerprint"],
        "verification": {"completed_stages": list(STAGES), "full_and_stage_identity_hashes": True,
            "source_file_hashes": len(identity["source_files"]), "local_method_hashes": len(identity["method_sha256"]),
            "stage_tree_files_verified": verified_files, "final_file_hashes": len(manifest["final_files"]),
            "all_240_final_scores_and_groups_recomputed": True, "all_saved_candidate_grade_bindings_verified": True,
            "v5_v6_saved_messages_and_input_hashes_reconstructed": True, "v11_merge_reproduced": True,
            "real_model_calls": 0, "new_judge_scores": 0},
        "cohorts": recomputed, "stages": summaries,
        "reader_requests": metrics["reader_requests_all_stages"], "origin_counts": metrics["origin_counts"],
        "v10_guard_reasons": dict(Counter(row["v10_enrichment_reason"] for row in final.values())),
        "unknown_recovery_ids": unknown, "by_question": trace,
        "limits": ["Saved Judge grades are reused; this audit does not regrade answers.",
                   "Hashes and reconstructed messages verify saved client records, not independent network capture.",
                   "Evidence adequacy is reviewed separately from grade accounting."]}
    path = ROOT / "analysis/web_full_v11_128k_c8_result_20260921.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"report": str(path), "verification": result["verification"],
                      "all_web": recomputed["all_web"], "v10_guard_reasons": result["v10_guard_reasons"]}, indent=2))


if __name__ == "__main__":
    main()
