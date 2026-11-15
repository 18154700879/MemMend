"""Offline regression of medium selection, frozen runtime and final export.

Run from the extracted medium code directory with:
    python -m unittest discover -s tests -p test_medium_entry.py -v
All answering/retrieval is stubbed. Starter subprocesses use the actual entry's
credential-free dry-run against synthetic metadata and screenshot bytes.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from evaluation import fresh_enterprise_reader, fresh_enterprise_stages, harness, run_eval
import run_enterprise_fresh_v21_p8_e4_rpm40 as driver


class MediumEntryTest(unittest.TestCase):
    def setUp(self):
        self.assertEqual(Path(driver.__file__).resolve().parent, CODE,
                         "Run this suite from the isolated medium code directory")
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch.object(fresh_enterprise_reader, "load_credentials", side_effect=AssertionError("Keys forbidden")))
        self.enterContext(patch.object(harness, "create_async_client", side_effect=AssertionError("Reader forbidden")))
        self.enterContext(patch.object(driver.engine, "code_hashes", return_value={"fixture.py": "medium-code"}))
        self.enterContext(patch.object(driver.engine, "runtime_versions", return_value={"python": "fixture"}))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = self.root / "project with spaces"
        self.project.mkdir()
        self.data = self.project / "data/longmemeval-v2"
        self.output = self.project / "runs/medium result"
        self.paths = {stage: self.output / directory for stage, directory in driver.engine.STAGES.items()}
        self.ids = [f"q{i:03}" for i in range(211)]
        questions = [{"id": qid, "domain": "enterprise", "question": "Synthetic medium question",
                      "answer": "fixture gold", "question_type": "static-environment-abs" if i < 56 else "static-environment",
                      "eval_function": "llm_abstention_checker|fixture" if i < 56 else "llm_qa_checker"}
                     for i, qid in enumerate(self.ids)]
        self.write(self.data / "questions.jsonl", questions, lines=True)
        self.write(self.data / "trajectories.jsonl", [
            {"id": "base", "domain": "enterprise", "states": [{"screenshot": "screenshots/base.png"}]},
            {"id": "medium-extra", "domain": "enterprise", "states": [{"screenshot": "screenshots/extra.png"}]},
            {"id": "small-only", "domain": "enterprise", "states": [{"screenshot": "screenshots/missing-small.png"}]},
        ], lines=True)
        self.medium_pool = {qid: ["base", "medium-extra"] for qid in self.ids}
        self.write(self.data / "haystacks/lme_v2_medium.json", self.medium_pool)
        self.write(self.data / "haystacks/lme_v2_small.json", {qid: ["small-only"] for qid in self.ids})
        for name in ("base.png", "extra.png"):
            path = self.data / "screenshots" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic screenshot; only local existence is required")

    @staticmethod
    def write(path, value, *, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value), encoding="utf-8")

    def test_preflight_uses_medium_pool_and_hashes_only_medium_haystack(self):
        cohort = driver.engine.preflight(self.data)
        self.assertEqual((cohort["tier"], cohort["questions"], cohort["abstention"], cohort["ordinary"]),
                         ("medium", 211, 56, 155))
        self.assertEqual((cohort["enterprise_trajectories"], cohort["screenshots_checked"]), (2, 2))
        self.assertIn("haystacks/lme_v2_medium.json", cohort["metadata_sha256"])
        self.assertNotIn("haystacks/lme_v2_small.json", cohort["metadata_sha256"])
        (self.data / "haystacks/lme_v2_small.json").unlink()
        self.assertEqual(driver.engine.preflight(self.data), cohort)

    def test_medium_file_and_additional_medium_screenshot_are_required(self):
        medium = self.data / "haystacks/lme_v2_medium.json"
        medium.unlink()
        with self.assertRaisesRegex(RuntimeError, "lme_v2_medium.json"):
            driver.engine.preflight(self.data)
        self.write(medium, self.medium_pool)
        (self.data / "screenshots/extra.png").unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing Enterprise screenshot.*extra.png"):
            driver.engine.preflight(self.data)

    def test_real_parser_medium_3600_and_frozen_reader_embedding_rate_configuration(self):
        argv = driver.source_argv(self.data, self.paths["source"])
        with patch.object(sys, "argv", ["run_eval", *argv]):
            args = run_eval.parse_args()
        self.assertEqual((args.tier, args.openai_sdk_timeout_seconds, args.prompt_build_max_workers), ("medium", 3600, 8))
        self.assertEqual((args.reader_model, args.reader_max_concurrent_requests, args.reader_timeout_seconds,
                          args.max_completion_tokens), ("userprofile_reader_2", 8, 450, 20000))
        self.assertTrue(args.reader_enable_thinking)
        config = driver.engine.validate_source_options(argv)["memory_params"]
        self.assertEqual(config["query_openai_sdk_params"]["timeout_seconds"], 3600)
        self.assertEqual(config["query_openai_sdk_params"]["model"], "gpt-5.4-mini")
        self.assertEqual(config["navigation_mode"], "semantic_top10")
        self.assertEqual(config["hybrid_prefilter_params"]["top_k"], 10)
        self.assertEqual(config["embedding_params"]["model"], "userprofile_gotchas")
        self.assertEqual(config["hybrid_prefilter_params"]["batch_size"], 8)
        policy = driver.retrieval_policy()
        self.assertEqual(policy["prompt_build_max_workers"], 8)
        self.assertEqual(policy["rate_limit"]["configured_rpm_per_key"], 40)
        self.assertEqual(policy["rate_limit"]["expected_distinct_keys"], 5)
        self.assertEqual(policy["rate_limit"]["configured_aggregate_rpm"], 200)
        self.assertEqual(policy["embedding"]["per_call_concurrent_batches"], 4)
        self.assertEqual(policy["embedding"]["texts_per_request"], 8)
        self.assertEqual(policy["embedding"]["global_max_concurrent_requests"], 32)
        altered = list(argv)
        altered[altered.index("--tier") + 1] = "small"
        with self.assertRaisesRegex(RuntimeError, "requires the medium haystack"):
            driver.engine.validate_source_options(altered)

    def test_actual_run_eval_materializes_medium_haystack_before_harness(self):
        argv = driver.source_argv(self.data, self.paths["source"])

        def inspect_harness():
            args = harness.parse_args()
            self.assertEqual(json.loads(Path(args.haystack_path).read_text()), self.medium_pool)
            self.assertEqual(len(json.loads(Path(args.questions_path).read_text())), 211)
            self.assertEqual(args.reader_max_concurrent_requests, 8)
            config = json.loads(Path(args.memory_config_path).read_text())["memory_params"]
            self.assertEqual(config["query_openai_sdk_params"]["timeout_seconds"], 3600)

        with patch.object(sys, "argv", ["run_eval", *argv]), \
             patch.object(run_eval, "write_run_provenance"), \
             patch.object(harness, "main", side_effect=inspect_harness) as main, \
             redirect_stdout(io.StringIO()):
            run_eval.main()
        main.assert_called_once_with()

    def test_dry_run_has_medium_identity_without_credentials_or_output(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(driver.engine, "run_source", side_effect=AssertionError("No source calls")), \
             patch.object(fresh_enterprise_stages, "run_stage", side_effect=AssertionError("No correction calls")), \
             redirect_stdout(io.StringIO()):
            plan = driver.run(self.data, self.output, dry_run=True)
        self.assertEqual(plan["method"], "enterprise_fresh_retrieval_stratified_v21_medium_p8_e4_rpm40")
        self.assertEqual(plan["cohort"]["tier"], "medium")
        self.assertEqual(plan["retrieval_attempt_timeout_seconds"], 3600)
        self.assertEqual(plan["correction_reader"]["v11_v5_max_tokens"], 131072)
        self.assertEqual(plan["correction_reader"]["other_stage_max_tokens"], 16384)
        self.assertEqual(plan["historical_run_inputs"], [])
        self.assertFalse(self.output.exists())

    def seal_overlay(self, path, identity):
        self.write(path / "v12_manifest.json", {
            "identity": identity, "fingerprint": driver.engine.digest(identity), "outcome": "complete",
            "invocations": [{"outcome": "complete"}], "output_files": driver.engine.tree_hashes(path),
        })

    def test_synthetic_full_pipeline_exports_medium_without_small_score_target(self):
        calls = []

        def source(argv):
            calls.append("source")
            self.assertEqual(argv[argv.index("--tier") + 1], "medium")
            self.write(self.paths["source"] / "per_question.jsonl", [
                {"question_id": qid, "score_bool": False, "is_unknown": False, "response_raw": "fresh source"}
                for qid in self.ids], lines=True)
            self.write(self.paths["source"] / "prompt_rows.jsonl", [
                {"question_id": qid, "is_abstention_problem": i < 56} for i, qid in enumerate(self.ids)], lines=True)

        def stage(name, **options):
            calls.append(name)
            self.assertEqual(options["source"], self.paths["source"])
            self.assertEqual(options["destination"], self.paths[name])
            self.assertEqual({key: options[key] for key in ("v11", "v13", "v17")},
                             {key: self.paths[key] for key in ("v11", "v13", "v17")})
            path = self.paths[name]
            path.mkdir()
            if name != "v21":
                self.write(path / "synthetic_stage.json", {"stage": name})
                if name != "v11":
                    self.seal_overlay(path, {"fixture_stage": name})
                return
            predictions, candidates, selected = [], [], {}
            for i, qid in enumerate(self.ids):
                abstention = i < 56
                baseline, final = "fresh baseline " + qid, "fresh candidate " + qid
                baseline_score = (i < 8) if abstention else (i < 156)
                final_score = (i < 17) if abstention else (not baseline_score)
                answer, score = (final, final_score) if abstention else (baseline, baseline_score)
                selected[qid] = "abstention" if abstention else "normal_control"
                predictions.append({"question_id": qid, "domain": "enterprise", "answer": answer, "score_bool": score})
                candidates.append({"question_id": qid, "baseline_answer": baseline, "baseline_score": baseline_score,
                                   "final_answer": final, "final_score": final_score,
                                   "applied_answer": answer, "applied_score": score})
            self.write(path / "predictions.jsonl", predictions, lines=True)
            self.write(path / "candidate_results.jsonl", candidates, lines=True)
            self.write(path / "aggregated_metrics.json", {"cohorts": {"enterprise": {
                "full": {"final": {"count": 211, "correct": 117}},
                "abstention": {"final": {"count": 56, "correct": 17}}}}})
            self.seal_overlay(path, {"inputs": {"enterprise": {"selected": selected}}})

        fixture_roles = {role + "_API_KEY": "synthetic-unused" for role in ("READER", "RETRIEVAL_AGENT", "EVALUATOR", "EMBEDDING")}
        with patch.dict(os.environ, fixture_roles, clear=True), \
             patch.object(driver.engine, "run_source", side_effect=source), \
             patch.object(fresh_enterprise_stages, "run_stage", side_effect=stage), \
             redirect_stdout(io.StringIO()):
            metrics = driver.run(self.data, self.output)
        self.assertEqual(calls, ["source", "v11", "v13", "v17", "v21"])
        self.assertEqual(metrics["tier"], "medium")
        self.assertEqual((metrics["enterprise"]["correct"], metrics["abstention"]["correct"],
                          metrics["ordinary"]["correct"]), (117, 17, 100))
        self.assertNotIn("historical_target", metrics)
        self.assertNotIn("matches_or_exceeds_target", metrics)
        self.assertFalse(metrics["historical_predictions_reused"])
        self.assertEqual(json.loads((self.output / "aggregated_metrics.json").read_text()), metrics)
        self.assertEqual(len((self.output / "predictions.jsonl").read_text().splitlines()), 211)
        manifest = json.loads((self.output / "fresh_manifest.json").read_text())
        self.assertEqual(manifest["outcome"], "complete")
        self.assertEqual(manifest["identity"]["cohort"]["tier"], "medium")
        self.assertIn("haystacks/lme_v2_medium.json", manifest["identity"]["cohort"]["metadata_sha256"])
        self.assertEqual(manifest["run_fingerprint"], driver.engine.digest(manifest["identity"]))

    def invoke_starter(self):
        code = self.project / CODE.name
        if not code.exists():
            code.symlink_to(CODE, target_is_directory=True)
        # No credentials are inherited; actual entry execution is dry-run only.
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "DATA_ROOT": "stale shell value", "KEYS_FILE": "", "FRESH_RUN": str(self.project)}
        return subprocess.run([sys.executable, "-u", str(CODE.parent / "start_enterprise_medium_p8_rpm40.py"),
                               "--project-root", str(self.project), "--dry-run"], cwd=self.project, env=env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)

    def starter_result(self, completed):
        self.assertEqual(completed.returncode, 0, completed.stdout)
        matches = re.findall(r"^\[fresh-start\] output_dir=(.+)$", completed.stdout, re.MULTILINE)
        self.assertEqual(len(matches), 1, completed.stdout)
        result = Path(matches[0])
        self.assertTrue(result.is_absolute())
        self.assertEqual(result.name, "result")
        self.assertTrue(result.parent.name.startswith("enterprise_fresh_v21_medium_p8_rpm40_"))
        self.assertFalse(result.exists())
        launch = json.loads((result.parent / "launch.json").read_text())
        self.assertEqual(launch["tier"], "medium")
        self.assertTrue(launch["dry_run_only"])
        self.assertIn('"tier": "medium"', completed.stdout)
        return result, launch

    def test_actual_starter_dry_run_needs_no_keys_and_allocates_unique_absent_results(self):
        self.assertFalse((self.project / "keys_pool/set_keys.sh").exists())
        first, first_launch = self.starter_result(self.invoke_starter())
        second, second_launch = self.starter_result(self.invoke_starter())
        self.assertNotEqual(first, second)
        self.assertEqual(first_launch["data_root"], str(self.data))
        self.assertEqual(second_launch["data_root"], str(self.data))

    def test_starter_requires_medium_metadata_and_can_use_complete_sibling_dataset(self):
        (self.data / "haystacks/lme_v2_medium.json").unlink()
        failed = self.invoke_starter()
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("lme_v2_medium.json", failed.stdout)
        self.assertNotIn("Checking data and configuration", failed.stdout)
        sibling = self.project.parent / "LongMemEval-V2/data/longmemeval-v2"
        sibling.parent.mkdir(parents=True)
        self.data.rename(sibling)
        self.write(sibling / "haystacks/lme_v2_medium.json", self.medium_pool)
        _, launch = self.starter_result(self.invoke_starter())
        self.assertEqual(launch["data_root"], str(sibling))


if __name__ == "__main__":
    unittest.main()
