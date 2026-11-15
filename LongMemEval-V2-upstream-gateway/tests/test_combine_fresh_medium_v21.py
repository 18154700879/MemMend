"""Synthetic, offline checks for strict medium v21 score combination."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import combine_fresh_medium_v21 as combiner


class CombineFreshMediumTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.metadata = {
            "questions.jsonl": "1" * 64,
            "trajectories.jsonl": "2" * 64,
            "haystacks/lme_v2_medium.json": "3" * 64,
        }
        self.enterprise = self.make_run("enterprise", abs_correct=22, ordinary_correct=128)
        self.web = self.make_run("web", abs_correct=45, ordinary_correct=135)

    @staticmethod
    def write_json(path: Path, value: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def write_jsonl(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    @staticmethod
    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    def make_run(self, domain: str, *, abs_correct: int, ordinary_correct: int) -> Path:
        root = self.root / domain / "result"
        counts = combiner.EXPECTED[domain]
        qids = [f"{domain[0]}{index:03d}" for index in range(counts["questions"])]
        abstention_ids = qids[:counts["abstention"]]
        selected = {qid: "abstention" if qid in abstention_ids else "normal_control" for qid in qids}
        scores = {
            qid: (index < abs_correct if index < counts["abstention"]
                  else index - counts["abstention"] < ordinary_correct)
            for index, qid in enumerate(qids)
        }
        source = root / combiner.STAGES["source"]
        self.write_json(source / "run_args.json", {"domain": domain, "tier": "medium"})
        self.write_jsonl(source / "per_question.jsonl", [{"question_id": qid} for qid in qids])
        self.write_jsonl(source / "prompt_rows.jsonl", [{"question_id": qid} for qid in qids])
        for stage in ("v11", "v13", "v17"):
            self.write_json(root / combiner.STAGES[stage] / "fixture.json", {"stage": stage})
        source_files = {name: combiner.file_digest(source / name)
                        for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
        v11 = root / combiner.STAGES["v11"]
        v11_identity = {"method": f"{domain}_full_saved_evidence_v11_v5_128k_c8",
                        "source_run": str(source), "source_files": source_files,
                        "expected_questions": len(qids), "selected_ids": qids}
        if domain == "web":
            v11_identity["domain"] = "web"
        v11_fingerprint = combiner.canonical_digest(v11_identity)
        self.write_json(v11 / "full_manifest.json", {"identity": v11_identity,
            "fingerprint": v11_fingerprint, "outcome": "complete"})
        v13 = root / combiner.STAGES["v13"]
        v13_identity = {"method": "abstention_state_comparison_v13", "domains": [domain],
                        "inputs": {domain: {"source_run": str(source), "source_files": source_files,
                                            "v11_run": str(v11), "v11_fingerprint": v11_fingerprint,
                                            "selected": selected}}}
        v13_fingerprint = combiner.canonical_digest(v13_identity)
        self.write_json(v13 / "v12_manifest.json", {"identity": v13_identity,
            "fingerprint": v13_fingerprint, "outcome": "complete"})
        v17 = root / combiner.STAGES["v17"]
        v17_identity = {"method": combiner.V17_METHODS[domain], "domains": [domain],
                        "inputs": {domain: {"source_run": str(source), "source_files": source_files,
                                            "v11_run": str(v11), "v11_fingerprint": v11_fingerprint,
                                            "selected": selected,
                                            "current_baseline": {"method": "abstention_state_comparison_v13",
                                                "run_dir": str(v13), "run_fingerprint": v13_fingerprint,
                                                "files_sha256": combiner.stage_inventory(v13, allow_symlinks=False)}}}}
        v17_fingerprint = combiner.canonical_digest(v17_identity)
        self.write_json(v17 / "v12_manifest.json", {"identity": v17_identity,
            "fingerprint": v17_fingerprint, "outcome": "complete"})
        v21 = root / combiner.STAGES["v21"]
        rows, candidates = [], []
        for index, qid in enumerate(qids):
            absolute = qid in abstention_ids
            baseline_answer = f"baseline {qid}"
            final_answer = f"final {qid}"
            applied_answer = final_answer if absolute else baseline_answer
            score = scores[qid]
            candidate = {"domain": domain, "question_id": qid, "selected": True,
                         "group": "abstention" if absolute else "normal_control",
                         "baseline_answer": baseline_answer, "baseline_score": False if absolute else score,
                         "final_answer": final_answer, "final_score": score if absolute else not score,
                         "applied_answer": applied_answer, "applied_score": score}
            row = {"domain": domain, "question_id": qid, "selected": True,
                   "application_scope": "abstention" if absolute else "retained_v11_normal",
                   "answer": applied_answer, "score_bool": score}
            candidates.append(candidate)
            rows.append(row)
        self.write_jsonl(v21 / "predictions.jsonl", rows)
        self.write_jsonl(v21 / "candidate_results.jsonl", candidates)
        stage_metrics = {"method": combiner.CORRECTION_METHODS[domain], "run_fingerprint": "stage-fingerprint",
                         "selected_total": len(qids), "cohorts": {domain: {
                             "full": {"final": {"count": len(qids), "correct": sum(scores.values())}},
                             "abstention": {"final": {"count": len(abstention_ids), "correct": abs_correct}},
                             # Diagnostic ordinary proposals are deliberately different from applied answers.
                             "normal_controls": {"final": {"count": counts["ordinary"], "correct": 0}},
                         }}}
        stage_identity = {"method": combiner.CORRECTION_METHODS[domain], "domains": [domain],
                          "controls_per_domain": counts["ordinary"],
                          "inputs": {domain: {"selected": selected,
                                              "source_run": str(source),
                                              "source_files": source_files,
                                              "v11_run": str(v11), "v11_fingerprint": v11_fingerprint,
                                              "v11_files_sha256": combiner.stage_inventory(v11, allow_symlinks=False),
                                              "current_baseline": {"method": combiner.V17_METHODS[domain],
                                                  "run_dir": str(v17), "run_fingerprint": v17_fingerprint,
                                                  "files_sha256": combiner.stage_inventory(v17, allow_symlinks=False)}}}}
        stage_metrics["run_fingerprint"] = combiner.canonical_digest(stage_identity)
        self.write_json(v21 / "aggregated_metrics.json", stage_metrics)
        stage_manifest = {"identity": stage_identity, "fingerprint": combiner.canonical_digest(stage_identity),
                          "outcome": "complete", "invocations": [{"outcome": "complete"}],
                          "output_files": combiner.stage_inventory(v21, allow_symlinks=False)}
        self.write_json(v21 / "v12_manifest.json", stage_manifest)
        self.write_jsonl(root / "predictions.jsonl", rows)
        cohort = {"domain": domain, "tier": "medium", **counts,
                  "question_ids": qids, "abstention_ids": abstention_ids,
                  "metadata_sha256": self.metadata}
        stage_paths = {name: str(root / dirname) for name, dirname in combiner.STAGES.items()}
        identity = {"method": combiner.METHODS[domain], "data_root": str(self.root / "raw"),
                    "cohort": cohort, "code_sha256": {"run.py": "4" * 64},
                    "stage_paths": stage_paths, "historical_run_inputs": [],
                    "application_uses_dataset_abstention_labels": True, "label_blind_end_to_end": False,
                    "source_argv": ["--data-root", str(self.root / "raw"), "--output-dir", str(source),
                                    "--domain", domain, "--tier", "medium"]}
        fingerprint = combiner.canonical_digest(identity)
        metrics = {"method": combiner.METHODS[domain], "tier": "medium", "run_fingerprint": fingerprint,
                   domain: {"count": len(qids), "correct": sum(scores.values()),
                            "accuracy": sum(scores.values()) / len(qids)},
                   "abstention": {"count": len(abstention_ids), "correct": abs_correct,
                                  "accuracy": abs_correct / len(abstention_ids)},
                   "ordinary": {"count": counts["ordinary"], "correct": ordinary_correct,
                                "accuracy": ordinary_correct / counts["ordinary"]},
                   "fresh_retrieval": True, "historical_predictions_reused": False,
                   "application_uses_dataset_abstention_labels": True, "label_blind_end_to_end": False,
                   "stage_paths": stage_paths}
        self.write_json(root / "aggregated_metrics.json", metrics)
        manifest = {"identity": identity, "run_fingerprint": fingerprint, "outcome": "complete",
                    "stages": {stage: {"outcome": "complete", "files": combiner.stage_inventory(root / dirname,
                        allow_symlinks=stage == "source")} for stage, dirname in combiner.STAGES.items()},
                    "final_files": {name: combiner.file_digest(root / name) for name in combiner.FINAL_FILES}}
        self.write_json(root / "fresh_manifest.json", manifest)
        return root

    def reseal_v21(self, root: Path) -> None:
        v21 = root / combiner.STAGES["v21"]
        stage_manifest = self.read(v21 / "v12_manifest.json")
        stage_manifest["output_files"] = combiner.stage_inventory(v21, allow_symlinks=False)
        stage_manifest["output_files"].pop("v12_manifest.json", None)
        self.write_json(v21 / "v12_manifest.json", stage_manifest)
        manifest_path = root / "fresh_manifest.json"
        manifest = self.read(manifest_path)
        manifest["stages"]["v21"]["files"] = combiner.stage_inventory(v21, allow_symlinks=False)
        manifest["final_files"] = {name: combiner.file_digest(root / name) for name in combiner.FINAL_FILES}
        self.write_json(manifest_path, manifest)

    def test_combines_two_complete_medium_v21_runs_from_applied_predictions(self) -> None:
        result, predictions = combiner.combine(self.enterprise, self.web)
        self.assertEqual(result["combined"], {"count": 451, "correct": 330, "accuracy": 330 / 451})
        self.assertEqual((result["abstention"]["count"], result["abstention"]["correct"]), (128, 67))
        self.assertEqual((result["ordinary"]["count"], result["ordinary"]["correct"]), (323, 263))
        self.assertEqual(len(predictions.splitlines()), 451)
        self.assertFalse(result["label_blind_end_to_end"])

    def test_cli_writes_a_new_separate_result_and_never_overwrites(self) -> None:
        output = self.root / "combined"
        with redirect_stdout(io.StringIO()):
            combiner.main(["--enterprise-result", str(self.enterprise), "--web-result", str(self.web),
                           "--output-dir", str(output)])
        self.assertEqual(self.read(output / "combined_metrics.json")["combined"]["correct"], 330)
        self.assertEqual(len((output / "combined_predictions.jsonl").read_text().splitlines()), 451)
        with self.assertRaisesRegex(combiner.VerificationError, "new combined output"):
            with redirect_stdout(io.StringIO()):
                combiner.main(["--enterprise-result", str(self.enterprise), "--web-result", str(self.web),
                               "--output-dir", str(output)])

    def test_rejects_old_web_v11_and_small_tier(self) -> None:
        path = self.web / "fresh_manifest.json"
        manifest = self.read(path)
        manifest["identity"]["method"] = "web_full_saved_evidence_v11_v5_128k_c8"
        manifest["run_fingerprint"] = combiner.canonical_digest(manifest["identity"])
        self.write_json(path, manifest)
        with self.assertRaisesRegex(combiner.VerificationError, "wrong fresh method"):
            combiner.combine(self.enterprise, self.web)
        manifest["identity"]["method"] = combiner.METHODS["web"]
        manifest["identity"]["cohort"]["tier"] = "small"
        manifest["run_fingerprint"] = combiner.canonical_digest(manifest["identity"])
        self.write_json(path, manifest)
        with self.assertRaisesRegex(combiner.VerificationError, "not medium"):
            combiner.combine(self.enterprise, self.web)

    def test_rejects_incomplete_or_changed_stage_and_final_files(self) -> None:
        path = self.web / "fresh_manifest.json"
        manifest = self.read(path)
        manifest["stages"]["v17"]["outcome"] = "interrupted"
        self.write_json(path, manifest)
        with self.assertRaisesRegex(combiner.VerificationError, "incomplete v17"):
            combiner.combine(self.enterprise, self.web)
        manifest["stages"]["v17"]["outcome"] = "complete"
        self.write_json(path, manifest)
        (self.web / "predictions.jsonl").write_text("tampered\n", encoding="utf-8")
        with self.assertRaisesRegex(combiner.VerificationError, "final file hashes"):
            combiner.combine(self.enterprise, self.web)

    def test_rejects_wrong_applied_abstention_answer_even_with_resealed_receipts(self) -> None:
        path = self.web / combiner.STAGES["v21"] / "candidate_results.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["applied_answer"] = rows[0]["baseline_answer"]
        self.write_jsonl(path, rows)
        self.reseal_v21(self.web)
        with self.assertRaisesRegex(combiner.VerificationError, "stratified application"):
            combiner.combine(self.enterprise, self.web)

    def test_rejects_duplicate_ids_and_mismatched_raw_data(self) -> None:
        path = self.root / "duplicate.jsonl"
        self.write_jsonl(path, [{"question_id": "same"}, {"question_id": "same"}])
        with self.assertRaisesRegex(combiner.VerificationError, "Duplicate question ID"):
            combiner.indexed_jsonl(path)
        manifest_path = self.web / "fresh_manifest.json"
        manifest = self.read(manifest_path)
        manifest["identity"]["cohort"]["metadata_sha256"]["questions.jsonl"] = "a" * 64
        manifest["run_fingerprint"] = combiner.canonical_digest(manifest["identity"])
        metrics_path = self.web / "aggregated_metrics.json"
        metrics = self.read(metrics_path)
        metrics["run_fingerprint"] = manifest["run_fingerprint"]
        self.write_json(metrics_path, metrics)
        manifest["final_files"]["aggregated_metrics.json"] = combiner.file_digest(metrics_path)
        self.write_json(manifest_path, manifest)
        with self.assertRaisesRegex(combiner.VerificationError, "different raw datasets"):
            combiner.combine(self.enterprise, self.web)

    def recover_run(self, root: Path, domain: str) -> tuple[Path, dict]:
        fresh_path = root / "fresh_manifest.json"
        fresh = self.read(fresh_path)
        stages, final_files = fresh.pop("stages"), fresh.pop("final_files")
        fresh.update(outcome="interrupted", active_stage="source", stages={})
        self.write_json(fresh_path, fresh)
        identity = fresh["identity"]
        source_argv = [*identity["source_argv"], "--resume-prompt-build"]
        recovery_identity = {"method": combiner.METHODS[domain] + "_recovery",
                             "original_run_fingerprint": fresh["run_fingerprint"],
                             "original_manifest_sha256": combiner.file_digest(fresh_path),
                             "cohort": identity["cohort"], "data_root": identity["data_root"],
                             "frozen_code_sha256": identity["code_sha256"], "source_argv": source_argv,
                             "application_uses_dataset_abstention_labels": True,
                             "label_blind_end_to_end": False}
        recovery_path = root / "recovery_manifest.json"
        recovery_fingerprint = combiner.canonical_digest(recovery_identity)
        metrics_path = root / "aggregated_metrics.json"
        metrics = self.read(metrics_path)
        metrics.update(method=recovery_identity["method"], run_fingerprint=recovery_fingerprint,
                       retrieval_recovery={"original_run_fingerprint": fresh["run_fingerprint"],
                                           "recovery_manifest": str(recovery_path),
                                           "reused_prompt_checkpoints": 33})
        self.write_json(metrics_path, metrics)
        final_files["aggregated_metrics.json"] = combiner.file_digest(metrics_path)
        recovery = {"identity": recovery_identity, "run_fingerprint": recovery_fingerprint,
                    "outcome": "complete", "stages": stages, "final_files": final_files}
        self.write_json(recovery_path, recovery)
        return recovery_path, recovery

    def test_accepts_completed_recovery_bound_to_original_interruption(self) -> None:
        enterprise_path, _ = self.recover_run(self.enterprise, "enterprise")
        web_path, web_recovery = self.recover_run(self.web, "web")
        result, _ = combiner.combine(self.enterprise, self.web)
        self.assertEqual(result["enterprise"]["correct"], 150)
        self.assertEqual(result["source_runs"]["enterprise"]["manifest"], str(enterprise_path))
        self.assertEqual(result["source_runs"]["web"]["manifest"], str(web_path))
        web_recovery["identity"]["original_manifest_sha256"] = "0" * 64
        web_recovery["run_fingerprint"] = combiner.canonical_digest(web_recovery["identity"])
        self.write_json(web_path, web_recovery)
        with self.assertRaisesRegex(combiner.VerificationError, "not bound to the original"):
            combiner.combine(self.enterprise, self.web)


if __name__ == "__main__":
    unittest.main()
