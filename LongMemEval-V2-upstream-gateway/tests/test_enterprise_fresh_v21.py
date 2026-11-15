"""Synthetic-only, offline tests of the complete fresh Enterprise driver."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_enterprise_fresh_v21 as driver
from evaluation import fresh_enterprise_reader, fresh_enterprise_stages, harness, run_eval


class FreshEnterpriseTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch.object(harness, "create_async_client", side_effect=AssertionError("Client forbidden")))
        self.enterContext(patch.object(fresh_enterprise_reader, "load_credentials", side_effect=AssertionError("Keys forbidden")))
        self.enterContext(patch.object(driver.subprocess, "run", side_effect=AssertionError("Subprocess forbidden")))
        self.enterContext(patch.object(driver, "code_hashes", return_value={"fixture_driver.py": "immutable-code"}))
        self.enterContext(patch.object(driver, "runtime_versions", return_value={"python": "fixture"}))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.data = self.root / "raw"
        self.output = self.root / "new_run"
        self.questions = [{"id": f"q{i:03}", "domain": "enterprise", "question": f"Synthetic question {i}",
            "answer": "fixture gold", "eval_function": "llm_abstention_checker|fixture" if i < 56 else "llm_qa_checker",
            "image": "screenshots/question.png" if i == 0 else None} for i in range(211)]
        self.questions.append({"id": "web-unused", "domain": "web", "question": "Unselected domain",
                               "image": "missing-unselected-image.png", "eval_function": "llm_qa_checker"})
        self.trajectories = [
            {"id": "trace-a", "domain": "enterprise", "states": [
                {"screenshot": "screenshots/a.png"}, {"screenshot": "screenshots/a.png"}, {"screenshot": None}]},
            {"id": "trace-b", "domain": "enterprise", "states": [{"screenshot": "screenshots/b.png"}]},
            {"id": "trace-web", "domain": "web", "states": [{"screenshot": "missing-unselected.png"}]},
        ]
        self.haystack = {f"q{i:03}": ["trace-a", "trace-b"] for i in range(211)}
        for name in ("a.png", "b.png", "question.png"):
            path = self.data / "screenshots" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture image bytes; preflight checks file existence")
        self.save_raw()
        self.cohort = driver.preflight(self.data)
        self.paths = {name: self.output / child for name, child in driver.STAGES.items()}
        self.old_hook = harness.generate_all_reader_outputs

    @staticmethod
    def write(path, value, *, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value))

    def save_raw(self):
        self.write(self.data / "questions.jsonl", self.questions, lines=True)
        self.write(self.data / "trajectories.jsonl", self.trajectories, lines=True)
        self.write(self.data / "haystacks/lme_v2_small.json", self.haystack)

    def write_source(self, path=None):
        path = self.paths["source"] if path is None else path
        records = [{"question_id": qid, "score_bool": False, "is_unknown": False,
                    "response_raw": "Fresh source " + qid} for qid in self.cohort["question_ids"]]
        prompts = [{"question_id": qid, "is_abstention_problem": qid in self.cohort["abstention_ids"]}
                   for qid in self.cohort["question_ids"]]
        self.write(path / "per_question.jsonl", records, lines=True)
        self.write(path / "prompt_rows.jsonl", prompts, lines=True)

    def seal_overlay(self, path, identity=None):
        manifest_path = path / "v12_manifest.json"
        if identity is None:
            identity = driver.read_json(manifest_path)["identity"] if manifest_path.exists() else {"fixture": path.name}
        files = driver.tree_hashes(path)
        files.pop("v12_manifest.json", None)
        manifest = {"identity": identity, "fingerprint": driver.digest(identity), "outcome": "complete",
                    "invocations": [{"outcome": "complete"}], "output_files": files}
        self.write(manifest_path, manifest)
        return manifest

    def write_overlay(self, stage):
        path = self.paths[stage]
        path.mkdir(parents=True, exist_ok=True)
        if stage != "v21":
            self.write(path / "fixture_stage.json", {"stage": stage, "fresh": True})
            if stage != "v11":
                self.seal_overlay(path)
            return
        selected, predictions, candidates = {}, [], []
        for i, qid in enumerate(self.cohort["question_ids"]):
            absolute = i < 56
            baseline = "fresh baseline " + qid
            baseline_score = i < 25 if absolute else i < 56 + 126
            final = "fresh correction " + qid if absolute else "unapplied diagnostic " + qid
            final_score = i < 30 if absolute else not baseline_score
            applied, score = (final, final_score) if absolute else (baseline, baseline_score)
            selected[qid] = "abstention" if absolute else "normal_control"
            predictions.append({"question_id": qid, "domain": "enterprise", "answer": applied, "score_bool": score})
            candidates.append({"question_id": qid, "baseline_answer": baseline, "baseline_score": baseline_score,
                "final_answer": final, "final_score": final_score, "applied_answer": applied, "applied_score": score})
        self.write(path / "predictions.jsonl", predictions, lines=True)
        self.write(path / "candidate_results.jsonl", candidates, lines=True)
        self.write(path / "aggregated_metrics.json", {"cohorts": {"enterprise": {
            "full": {"final": {"count": 211, "correct": 156}},
            "abstention": {"final": {"count": 56, "correct": 30}}}}})
        self.seal_overlay(path, {"method": "abstention_focused_component_selection_v21",
                                "inputs": {"enterprise": {"selected": selected}}})

    def test_raw_preflight_selects_all_211_56_groups_and_checks_screenshots_and_haystack(self):
        self.assertEqual((self.cohort["questions"], self.cohort["abstention"], self.cohort["ordinary"]), (211, 56, 155))
        self.assertEqual(self.cohort["enterprise_trajectories"], 2)
        self.assertEqual(self.cohort["screenshots_checked"], 2)
        self.assertEqual(self.cohort["abstention_ids"], [f"q{i:03}" for i in range(56)])
        self.assertEqual(self.cohort["metadata_sha256"],
                         {name: driver.file_hash(self.data / name) for name in driver.RAW_FILES})
        (self.data / "screenshots/question.png").unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing question image"):
            driver.preflight(self.data)

    def test_preflight_rejects_duplicate_question_or_wrong_abstention_denominator(self):
        original = copy.deepcopy(self.questions)
        for mode in ("duplicate", "wrong_group"):
            with self.subTest(mode=mode):
                self.questions = copy.deepcopy(original)
                if mode == "duplicate":
                    self.questions[210]["id"] = self.questions[0]["id"]
                else:
                    self.questions[0]["eval_function"] = "llm_qa_checker"
                self.save_raw()
                with self.assertRaisesRegex(RuntimeError, "Expected all 211|Expected 56 abstention"):
                    driver.preflight(self.data)

    def test_preflight_rejects_missing_duplicate_or_cross_domain_haystack_and_missing_state_image(self):
        original = copy.deepcopy(self.haystack)
        for mode, expected in (("missing", "Missing haystack"), ("empty", "Empty or duplicate"),
                               ("duplicate", "Empty or duplicate"), ("cross_domain", "cross-domain"),
                               ("unknown", "Missing or cross-domain")):
            with self.subTest(mode=mode):
                self.haystack = copy.deepcopy(original)
                if mode == "missing":
                    del self.haystack["q000"]
                else:
                    self.haystack["q000"] = {"empty": [], "duplicate": ["trace-a", "trace-a"],
                        "cross_domain": ["trace-web"], "unknown": ["not-present"]}[mode]
                self.save_raw()
                with self.assertRaisesRegex(RuntimeError, expected):
                    driver.preflight(self.data)
        self.haystack = original
        self.save_raw()
        (self.data / "screenshots/a.png").unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing Enterprise screenshot"):
            driver.preflight(self.data)

    def test_preflight_rejects_missing_raw_metadata_and_empty_states(self):
        self.trajectories[0]["states"] = []
        self.save_raw()
        with self.assertRaisesRegex(RuntimeError, "Missing states"):
            driver.preflight(self.data)
        (self.data / "trajectories.jsonl").unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing raw dataset file"):
            driver.preflight(self.data)

    def test_real_arg_parser_and_memory_config_bind_the_fresh_retrieval_and_reader(self):
        argv = driver.source_argv(self.data, self.paths["source"])
        old_argv = sys.argv
        config = driver.validate_source_options(argv)
        self.assertIs(sys.argv, old_argv)
        with patch.object(sys, "argv", ["run_eval", *argv]):
            args = run_eval.parse_args()
        self.assertEqual((args.domain, args.tier, args.reader_model, args.max_completion_tokens),
                         ("enterprise", "small", "userprofile_reader_2", 20000))
        self.assertTrue(args.reader_enable_thinking)
        self.assertEqual(args.reader_timeout_seconds, 450)
        self.assertEqual(args.reader_max_concurrent_requests, 8)
        self.assertEqual(Path(args.output_dir), self.paths["source"])
        params = config["memory_params"]
        self.assertEqual(config["memory_type"], "agentrunbook_c_v2")
        self.assertEqual(params["navigation_mode"], "semantic_top10")
        self.assertEqual(params["hybrid_prefilter_params"]["top_k"], 10)
        self.assertFalse(params["hybrid_prefilter_params"].get("label_aware"))
        self.assertEqual(params["query_openai_sdk_params"]["model"], "gpt-5.4-mini")
        self.assertEqual(params["embedding_params"]["model"], "userprofile_gotchas")
        self.assertTrue(all(params[name] for name in ("focused_search", "memory_output_tool", "query_image_input")))

        def inspect_harness_args():
            downstream = harness.parse_args()
            fresh_enterprise_reader.validate_args(downstream)
            self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
            self.assertEqual(downstream.model, args.reader_model)
            self.assertEqual(downstream.base_url, args.reader_base_url)
            self.assertEqual(downstream.timeout_seconds, 450)
            self.assertEqual(Path(downstream.output_dir), self.paths["source"])
            self.assertEqual(Path(downstream.trajectories_path), self.data / "trajectories.jsonl")
            runtime = self.paths["source"] / "runtime_inputs"
            self.assertEqual(Path(downstream.questions_path), runtime / "questions.json")
            self.assertEqual(Path(downstream.haystack_path), runtime / "haystack.json")
            questions = driver.read_json(Path(downstream.questions_path))
            self.assertEqual({q["id"] for q in questions}, set(self.cohort["question_ids"]))
            self.assertEqual(driver.read_json(Path(downstream.haystack_path)), self.haystack)
            self.assertEqual(driver.read_json(Path(downstream.memory_config_path)), config)

        with patch.object(run_eval, "build_prompt_manifest", return_value={"synthetic": True}), \
             patch.object(run_eval, "write_run_provenance"), \
             patch.object(harness, "main", side_effect=inspect_harness_args) as downstream_main, \
             redirect_stdout(io.StringIO()):
            driver.run_source(argv)
        downstream_main.assert_called_once_with()
        self.assertIs(sys.argv, old_argv)
        self.assertIs(harness.generate_all_reader_outputs, self.old_hook)

        for suffix in (["--limit", "1"], ["--resume-prompt-build"]):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(RuntimeError, "whole domain without resume"):
                driver.validate_source_options(argv + suffix)
            self.assertIs(sys.argv, old_argv)

    def test_dry_run_needs_no_credentials_bootstrap_network_or_output(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(driver, "bootstrap", side_effect=AssertionError("No bootstrap")), \
             patch.object(driver, "run_source", side_effect=AssertionError("No source run")), \
             patch.object(fresh_enterprise_stages, "run_stage", side_effect=AssertionError("No correction run")), \
             redirect_stdout(io.StringIO()):
            plan = driver.run(self.data, self.output, dry_run=True)
        self.assertFalse(self.output.exists())
        self.assertEqual(plan["historical_run_inputs"], [])
        self.assertTrue(plan["application_uses_dataset_abstention_labels"])
        self.assertFalse(plan["label_blind_end_to_end"])
        self.assertEqual(plan["cohort"]["questions"], 211)
        self.assertTrue(all(Path(path).is_relative_to(self.output) for path in plan["stage_paths"].values()))
        self.assertEqual(plan["fresh_base_reader"]["max_completion_tokens"], 20000)

    def test_cli_dry_run_skips_bootstrap_and_resolves_paths(self):
        with patch.object(sys, "argv", ["run_enterprise_fresh_v21.py", "--data-root", str(self.data),
                    "--output-dir", str(self.output), "--dry-run"]), \
             patch.object(driver, "bootstrap", side_effect=AssertionError("Bootstrap forbidden")), \
             patch.object(driver, "run") as run:
            driver.main()
        run.assert_called_once_with(self.data, self.output, dry_run=True)

    def test_existing_or_overlapping_output_is_rejected_before_preflight(self):
        self.output.mkdir()
        with patch.object(driver, "preflight", side_effect=AssertionError("Should reject before reads")):
            with self.assertRaisesRegex(RuntimeError, "NEW output directory"):
                driver.run(self.data, self.output, dry_run=True)
            with self.assertRaisesRegex(RuntimeError, "must not overlap"):
                driver.run(self.data, self.data / "new_run", dry_run=True)

    def test_source_hook_and_sys_argv_restore_on_success_and_exception(self):
        argv = driver.source_argv(self.data, self.paths["source"])
        old_argv = sys.argv
        for failure in (False, True):
            with self.subTest(failure=failure):
                def fake_main():
                    self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
                    self.assertEqual(sys.argv, ["evaluation.run_eval", *argv])
                    if failure:
                        raise RuntimeError("synthetic Reader failure")
                with patch.object(run_eval, "main", side_effect=fake_main):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, "synthetic Reader failure"):
                            driver.run_source(argv)
                    else:
                        driver.run_source(argv)
                self.assertIs(sys.argv, old_argv)
                self.assertIs(harness.generate_all_reader_outputs, self.old_hook)

    def mocked_run(self, *, fail_stage=None, change_raw=False):
        calls = []
        def source_main():
            self.assertIs(harness.generate_all_reader_outputs, fresh_enterprise_reader.generate_all_reader_outputs)
            args = run_eval.parse_args()
            self.assertEqual(Path(args.data_root), self.data)
            self.assertEqual(Path(args.output_dir), self.paths["source"])
            calls.append("source")
            self.write_source()
        def stage_run(stage, **kwargs):
            self.assertIs(harness.generate_all_reader_outputs, self.old_hook)
            expected = {"source": self.paths["source"], "destination": self.paths[stage],
                        **{name: self.paths[name] for name in ("v11", "v13", "v17")}}
            self.assertEqual(kwargs, expected)
            self.assertTrue(all(path.is_relative_to(self.output) for path in kwargs.values()))
            calls.append(stage)
            if fail_stage == stage:
                raise RuntimeError("synthetic correction failure")
            self.write_overlay(stage)
            if change_raw and stage == "v21":
                with (self.data / "questions.jsonl").open("a") as stream:
                    stream.write("\n")
        keys = {role + "_API_KEY": "fixture-not-a-real-key" for role in ("READER", "RETRIEVAL_AGENT", "EVALUATOR", "EMBEDDING")}
        with patch.dict(os.environ, keys, clear=True), patch.object(run_eval, "main", side_effect=source_main), \
             patch.object(fresh_enterprise_stages, "run_stage", side_effect=stage_run), redirect_stdout(io.StringIO()):
            result = driver.run(self.data, self.output)
        return result, calls

    def test_mocked_complete_stage_sequence_uses_only_fresh_paths_and_exports_full_metrics(self):
        metrics, calls = self.mocked_run()
        self.assertEqual(calls, list(driver.STAGES))
        self.assertEqual(metrics["enterprise"], {"count": 211, "correct": 156, "accuracy": 156 / 211})
        self.assertEqual(metrics["abstention"], {"count": 56, "correct": 30, "accuracy": 30 / 56})
        self.assertEqual(metrics["ordinary"], {"count": 155, "correct": 126, "accuracy": 126 / 155})
        self.assertFalse(metrics["historical_predictions_reused"])
        manifest = driver.read_json(self.output / "fresh_manifest.json")
        self.assertEqual(manifest["outcome"], "complete")
        self.assertEqual(manifest["identity"]["historical_run_inputs"], [])
        self.assertEqual(set(manifest["stages"]), set(driver.STAGES))
        self.assertEqual(manifest["final_files"], {name: driver.file_hash(self.output / name)
            for name in ("predictions.jsonl", "aggregated_metrics.json")})
        predictions = driver.indexed(self.output / "predictions.jsonl")
        self.assertEqual(set(predictions), set(self.cohort["question_ids"]))
        self.assertEqual(predictions["q056"]["answer"], "fresh baseline q056")
        self.assertEqual(predictions["q000"]["answer"], "fresh correction q000")
        self.assertIs(harness.generate_all_reader_outputs, self.old_hook)

    def test_failed_stage_is_interrupted_without_export_or_false_completion(self):
        with self.assertRaisesRegex(RuntimeError, "synthetic correction failure"):
            self.mocked_run(fail_stage="v17")
        manifest = driver.read_json(self.output / "fresh_manifest.json")
        self.assertEqual(manifest["outcome"], "interrupted")
        self.assertEqual(manifest["active_stage"], "v17")
        self.assertEqual(set(manifest["stages"]), {"source", "v11", "v13"})
        self.assertEqual(manifest["error_type"], "RuntimeError")
        self.assertFalse((self.output / "predictions.jsonl").exists())
        self.assertFalse((self.output / "aggregated_metrics.json").exists())
        self.assertIs(harness.generate_all_reader_outputs, self.old_hook)

    def test_changed_raw_metadata_prevents_final_export(self):
        with self.assertRaisesRegex(RuntimeError, "Raw dataset metadata changed"):
            self.mocked_run(change_raw=True)
        self.assertEqual(driver.read_json(self.output / "fresh_manifest.json")["outcome"], "interrupted")
        self.assertFalse((self.output / "predictions.jsonl").exists())

    def test_overlay_uses_actual_fingerprint_schema_and_rejects_incomplete_or_changed_artifacts(self):
        self.write_overlay("v13")
        path = self.paths["v13"]
        expected = driver.read_json(path / "v12_manifest.json")
        self.assertEqual(driver.verify_overlay(path), expected)
        changed = copy.deepcopy(expected)
        changed["outcome"] = "running"
        self.write(path / "v12_manifest.json", changed)
        with self.assertRaisesRegex(RuntimeError, "Incomplete correction stage"):
            driver.verify_overlay(path)
        self.write(path / "v12_manifest.json", expected)
        self.write(path / "fixture_stage.json", {"altered": True})
        with self.assertRaisesRegex(RuntimeError, "artifact hashes differ"):
            driver.verify_overlay(path)

    def test_source_scores_and_prompt_groups_must_be_complete(self):
        self.write_source()
        records, prompts = driver.verify_source(self.paths["source"], self.cohort)
        prompts["q000"]["is_abstention_problem"] = False
        self.write(self.paths["source"] / "prompt_rows.jsonl", list(prompts.values()), lines=True)
        with self.assertRaisesRegex(RuntimeError, "question groups differ"):
            driver.verify_source(self.paths["source"], self.cohort)
        self.write_source()
        records["q000"]["score_bool"] = None
        self.write(self.paths["source"] / "per_question.jsonl", list(records.values()), lines=True)
        with self.assertRaisesRegex(RuntimeError, "scores are incomplete"):
            driver.verify_source(self.paths["source"], self.cohort)

    def test_export_rejects_resealed_missing_coverage_wrong_application_and_wrong_metrics(self):
        self.write_source()
        for fault, message in (("coverage", "coverage differs"), ("normal_application", "Stratified application"),
                               ("metrics", "score differs")):
            with self.subTest(fault=fault):
                self.write_overlay("v21")
                path = self.paths["v21"]
                if fault == "coverage":
                    rows = driver.indexed(path / "predictions.jsonl")
                    del rows["q210"]
                    self.write(path / "predictions.jsonl", list(rows.values()), lines=True)
                elif fault == "normal_application":
                    rows = driver.indexed(path / "predictions.jsonl")
                    candidates = driver.indexed(path / "candidate_results.jsonl")
                    rows["q056"]["answer"] = candidates["q056"]["applied_answer"] = "unapplied diagnostic q056"
                    self.write(path / "predictions.jsonl", list(rows.values()), lines=True)
                    self.write(path / "candidate_results.jsonl", list(candidates.values()), lines=True)
                else:
                    metric = driver.read_json(path / "aggregated_metrics.json")
                    metric["cohorts"]["enterprise"]["full"]["final"]["correct"] = 157
                    self.write(path / "aggregated_metrics.json", metric)
                self.seal_overlay(path)
                with self.assertRaisesRegex(RuntimeError, message):
                    driver.export_final(self.paths, self.cohort, "fixture-fingerprint")
                self.assertFalse((self.output / "predictions.jsonl").exists())
                self.assertFalse((self.output / "aggregated_metrics.json").exists())

    def test_source_symlink_receipts_bind_targets_without_following_them(self):
        stage = self.root / "source-with-links"
        stage.mkdir()
        external = self.root / "external"
        external.mkdir()
        (external / "not-read.json").write_text("outside source receipt")
        (stage / "sandbox").symlink_to(external, target_is_directory=True)
        (stage / "broken").symlink_to(self.root / "missing")
        (stage / "normal.json").write_text("{}")
        original_hash = driver.file_hash
        def hash_only_local(path):
            self.assertEqual(Path(path).parent, stage)
            self.assertFalse(Path(path).is_symlink())
            return original_hash(path)
        with patch.object(driver, "file_hash", side_effect=hash_only_local):
            result = driver.tree_hashes(stage, allow_symlinks=True)
        self.assertEqual(result["sandbox"], {"symlink_target": str(external)})
        self.assertEqual(result["broken"], {"symlink_target": str(self.root / "missing")})
        self.assertEqual(set(result), {"sandbox", "broken", "normal.json"})
        with self.assertRaisesRegex(RuntimeError, "Linked correction stage artifact"):
            driver.tree_hashes(stage)


if __name__ == "__main__":
    unittest.main()
