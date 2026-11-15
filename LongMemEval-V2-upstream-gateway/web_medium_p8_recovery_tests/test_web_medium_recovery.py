"""Network-free Web medium checkpoint recovery tests."""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


PROJECT = Path(__file__).resolve().parents[1]
CODE = PROJECT / "web_fresh_v21_medium_p8_rpm40_code"
sys.path.insert(0, str(CODE))
sys.path.insert(1, str(PROJECT))

import resume_web_medium_p8_rpm40 as recovery
import combine_fresh_medium_v21 as combiner
from web_medium_p8_recovery_code import validation
from data.public_data import prepare_runtime_haystack, prepare_runtime_questions
from evaluation import fresh_embedding_parallel, fresh_enterprise_reader, fresh_enterprise_stages, fresh_retrieval_rate_limit, harness, run_eval
from evaluation.prompt_checkpoints import build_prompt_manifest, write_prompt_checkpoint
from memory_modules.memory import AgentRunbookCV2
import run_enterprise_fresh_v21_p8_e4_rpm40 as driver


def write(path: Path, value: object, *, lines: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value) + "\n"
    path.write_text(content, encoding="utf-8")


class FixtureMemory:
    def __init__(self, context):
        self.context = context

    def set_query_context(self, **kwargs):
        pass

    def clear_query_context(self):
        pass

    def query(self, *args, **kwargs):
        return self.context

    def post_query_hook(self, **kwargs):
        return {}


class FakeGuard:
    def __init__(self):
        self.stop_event = threading.Event()
        self.restored = False

    def policy(self):
        return {"per_key_rpm": 40}

    def summary(self):
        return {"restored": self.restored}

    def restore(self):
        self.restored = True


class ReaderReached(RuntimeError):
    """Stop the native offline resume at the fully checked Reader boundary."""


class WebMediumRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch("memory_modules.credential_pool.load_credentials",
                                side_effect=AssertionError("Credentials forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.code = self.root / "frozen-code"
        self.code.mkdir()
        (self.code / "run_frozen.py").write_text("# immutable Web code\n", encoding="utf-8")
        (self.code / "evaluation").mkdir()
        (self.code / "evaluation/synthetic.py").write_text("# source snapshot input\n", encoding="utf-8")
        (self.code / "data/nested").mkdir(parents=True)
        (self.code / "data/nested/synthetic.py").write_text("# nested source snapshot input\n", encoding="utf-8")
        self.engine = driver.engine
        self.enterContext(patch.object(self.engine, "ROOT", self.code))
        self.enterContext(patch.object(run_eval, "REPO_ROOT", self.code))
        self.source_snapshot = run_eval._source_provenance(self.code)
        self.data = self.root / "raw"
        self.run_dir = self.root / "runs/web_fresh_v21_medium_p8_rpm40_fixture/result"
        self.source = self.run_dir / "00_source"
        self.source.mkdir(parents=True)
        self.runtime = self.source / "runtime_inputs"
        self.checkpoints = self.source / "prompt_row_checkpoints"
        self.ids = [f"{index:08x}" for index in range(240)]
        questions = [{"id": qid, "domain": "web", "question": f"Question {index}",
                      "question_type": "static-environment-abs" if index < 72 else "static-environment",
                      "eval_function": "llm_abstention_checker|fixture" if index < 72 else "llm_qa_checker",
                      "answer": "fixture gold", "image": "images/question.png" if index == 0 else None}
                     for index, qid in enumerate(self.ids)]
        write(self.data / "questions.jsonl", questions, lines=True)
        write(self.data / "trajectories.jsonl", [{"id": "trace", "domain": "web",
             "states": [{"screenshot": "images/evidence.png"}]}], lines=True)
        write(self.data / "haystacks/lme_v2_medium.json", {qid: ["trace"] for qid in self.ids})
        (self.data / "images").mkdir()
        (self.data / "images/question.png").write_bytes(b"question pixels")
        (self.data / "images/evidence.png").write_bytes(b"evidence pixels")
        self.questions = prepare_runtime_questions(data_root=self.data, domain="web", question_ids=None, limit=None)
        self.haystack = prepare_runtime_haystack(data_root=self.data, tier="medium", selected_questions=self.questions)
        self.argv = self.engine.source_argv(self.data, self.source)
        self.config = self.engine.validate_source_options(self.argv)
        self.prompt_manifest = build_prompt_manifest(
            domain="web", questions=self.questions, haystack=self.haystack,
            trajectories_path=self.data / "trajectories.jsonl", memory_config=self.config,
            system_prompt=harness.get_system_prompt("web"), shuffle_questions_seed=None,
            memory_context_max_tokens=200000)
        self.cohort = self.engine.preflight(self.data)
        identity = {"method": self.engine.METHOD, "data_root": str(self.data), "cohort": self.cohort,
                    "code_sha256": self.engine.code_hashes(), "source_argv": self.argv,
                    "memory_config": self.config,
                    "stage_paths": {name: str(self.run_dir / folder)
                                    for name, folder in self.engine.STAGES.items()},
                    "historical_run_inputs": [],
                    "application_uses_dataset_abstention_labels": True,
                    "label_blind_end_to_end": False}
        write(self.run_dir / "fresh_manifest.json", {
            "identity": identity, "run_fingerprint": self.engine.digest(identity),
            "outcome": "interrupted", "active_stage": "source", "stages": {}})
        write(self.runtime / "questions.json", self.questions)
        write(self.runtime / "haystack.json", self.haystack)
        write(self.runtime / "memory_config.json", self.config)
        write(self.runtime / "run_provenance.json", {"navigation_mode": "semantic_top10",
              "source": self.source_snapshot,
              "invocations": [self.provenance_invocation(resume=False)]})
        write(self.source / "prompt_build_manifest.json", self.prompt_manifest)
        self.rows = {}
        self.save_checkpoint(0, [{"type": "text", "value": "fresh Web evidence"},
                                 {"type": "image", "value": str(self.data / "images/evidence.png")}])
        self.save_checkpoint(100, [])

    def provenance_invocation(self, *, resume: bool) -> dict:
        argv = ["evaluation.run_eval", *self.argv]
        if resume:
            argv[argv.index("--openai-sdk-timeout-seconds") + 1] = "3600.0"
            argv.append("--resume-prompt-build")
        return {"argv": argv, "navigation_mode": "semantic_top10",
                "source": self.source_snapshot,
                "focused_search": True, "memory_output_tool": True, "query_image_input": True,
                "domain": "web", "tier": "medium", "method": "agentrunbook_c_v2",
                "reader_deployment": "userprofile_reader_2",
                "runtime_policy": {"reader_timeout_seconds": 450, "reader_concurrency": 8,
                                   "prompt_workers": 8, "retrieval_max_attempts": 2,
                                   "retrieval_api_max_retries": 1,
                                   "retrieval_timeout_seconds": 3600.0}}

    def save_checkpoint(self, index: int, context: list[dict]) -> None:
        question = self.questions[index]
        text, image = harness.get_question_components(question["question"])
        item = {"index": index, "stream_index": index, "question_item": question,
                "question_id": question["id"], "question_type": question["question_type"],
                "category": harness.category_from_question_type(question["question_type"]),
                "eval_function": question["eval_function"], "eval_name": harness.eval_name(question["eval_function"]),
                "question_text": text, "question_image": image, "answer_gold": question["answer"]}
        with patch.object(harness, "truncate_memory_context", side_effect=lambda value, **kw: (value, 32, 32)):
            row = harness.build_prompt_row(item, haystack_ids=["trace"], memory=FixtureMemory(context),
                system_prompt=harness.get_system_prompt("web"), memory_context_max_tokens=200000)
        write_prompt_checkpoint(self.checkpoints, run_fingerprint=self.prompt_manifest["fingerprint"], row=row)
        self.rows[question["id"]] = row

    def test_partial_web_medium_checkpoints_validate_read_only(self):
        before = {str(path.relative_to(self.root)): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        checked = validation.validate(self.engine, self.run_dir)
        self.assertEqual(checked["rows"], self.rows)
        self.assertEqual(len(checked["prepared_questions"]), 240)
        self.assertEqual((checked["cohort"]["questions"], checked["cohort"]["abstention"],
                          checked["cohort"]["ordinary"]), (240, 72, 168))
        self.assertEqual(before, {str(path.relative_to(self.root)): path.read_bytes()
                                  for path in self.root.rglob("*") if path.is_file()})

    def test_dry_run_auto_selects_web_medium_without_writing(self):
        before = {str(path.relative_to(self.root)): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(recovery.select_run(self.root), self.run_dir)
        with patch.object(recovery, "load_driver", return_value=driver), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = recovery.main(["--project-root", str(self.root), "--dry-run"])
        self.assertEqual(result, 0)
        self.assertEqual(before, {str(path.relative_to(self.root)): path.read_bytes()
                                  for path in self.root.rglob("*") if path.is_file()})

    def test_bootstrap_uses_frozen_web_code_directory_as_cwd(self):
        keys = self.root / "fake-keys.sh"
        keys.write_text("# never sourced by this test\n", encoding="utf-8")
        expected_cwd = self.root / recovery.CODE_DIRECTORY
        expected_cwd.mkdir()
        calls = []

        def fake_run_logged(command, *, cwd, env, log):
            calls.append((command, cwd))
            return 0

        with patch.object(recovery, "load_driver", return_value=driver), \
             patch.object(recovery, "run_logged", side_effect=fake_run_logged), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = recovery.main(["--project-root", str(self.root), "--run-dir", str(self.run_dir),
                                    "--keys-file", str(keys)])
        self.assertEqual(result, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], expected_cwd)
        self.assertIn("--project-root", calls[0][0])

    def test_tampered_question_image_and_wrong_tier_are_rejected(self):
        image = self.data / "images/question.png"
        image.write_bytes(b"changed pixels")
        with self.assertRaisesRegex(RuntimeError, "identity does not match|Raw dataset"):
            validation.validate(self.engine, self.run_dir)
        image.write_bytes(b"question pixels")
        value = json.loads((self.runtime / "run_provenance.json").read_text())
        value["invocations"][0]["tier"] = "small"
        write(self.runtime / "run_provenance.json", value)
        with self.assertRaisesRegex(RuntimeError, "provenance invocation differs"):
            validation.validate(self.engine, self.run_dir)

    def test_nested_frozen_source_change_is_detected(self):
        nested = self.code / "data/nested/synthetic.py"
        nested.write_text("# changed nested source snapshot input\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "source snapshot changed"):
            validation.validate(self.engine, self.run_dir)

    def test_recovered_source_requires_full_web_groups_and_resume_provenance(self):
        write(self.source / "per_question.jsonl", [
            {"question_id": qid, "score_bool": index % 2 == 0, "is_unknown": False}
            for index, qid in enumerate(self.ids)], lines=True)
        write(self.source / "prompt_rows.jsonl", [
            {"question_id": qid, "is_abstention_problem": index < 72}
            for index, qid in enumerate(self.ids)], lines=True)
        write(self.source / "run_args.json", {"domain": "web"})
        value = json.loads((self.runtime / "run_provenance.json").read_text())
        value["invocations"].append(self.provenance_invocation(resume=True))
        write(self.runtime / "run_provenance.json", value)
        records, prompts = recovery.verify_recovered_source(self.engine, self.source, self.cohort, self.argv)
        self.assertEqual((len(records), len(prompts)), (240, 240))
        value["invocations"].append(self.provenance_invocation(resume=True))
        write(self.runtime / "run_provenance.json", value)
        recovery.verify_recovered_source(self.engine, self.source, self.cohort, self.argv)
        changed = value["invocations"][1]["argv"]
        changed[changed.index("--c-v2-prefilter-max-trajectory-chars") + 1] = "16001"
        write(self.runtime / "run_provenance.json", value)
        with self.assertRaisesRegex(RuntimeError, "argv differs from the frozen entry"):
            recovery.verify_recovered_source(self.engine, self.source, self.cohort, self.argv)
        changed[changed.index("--c-v2-prefilter-max-trajectory-chars") + 1] = "16000"
        value["invocations"][-1]["tier"] = "small"
        write(self.runtime / "run_provenance.json", value)
        with self.assertRaisesRegex(RuntimeError, "provenance invocation differs"):
            recovery.verify_recovered_source(self.engine, self.source, self.cohort, self.argv)

    def test_cleanup_rejects_symlinked_artifact_root(self):
        external = self.root / "external-traces"
        external.mkdir()
        (external / self.ids[1]).mkdir()
        linked = self.source / "query_traces"
        linked.symlink_to(external, target_is_directory=True)
        invocation = self.run_dir / "recovery_history/invocation_symlink"
        invocation.mkdir(parents=True)
        old_cleanup = harness.clean_incomplete_prompt_artifacts
        restore = recovery.preserve_cleanup(harness, self.source, invocation, {})
        try:
            with self.assertRaisesRegex(RuntimeError, "Linked prompt cleanup root"):
                harness.clean_incomplete_prompt_artifacts(root=linked,
                    pending_question_ids={self.ids[1]}, expected_question_ids=set(self.ids))
        finally:
            restore()
        self.assertIs(harness.clean_incomplete_prompt_artifacts, old_cleanup)
        self.assertTrue((external / self.ids[1]).is_dir())

    def test_reader_gate_rejects_incomplete_resume_without_model_calls(self):
        checked = validation.validate(self.engine, self.run_dir)
        guard = FakeGuard()
        invocation = self.run_dir / "recovery_history/invocation_fixture"
        invocation.mkdir(parents=True)
        args = SimpleNamespace(domain="web", model="userprofile_reader_2", reader_enable_thinking=True,
            reader_max_concurrent_requests=8, max_completion_tokens=20000, timeout_seconds=450.0,
            base_url="https://example.invalid/v1", output_dir=str(self.source), resume_prompt_build=True)

        def fake_run_eval():
            asyncio.run(harness.generate_all_reader_outputs(args, list(self.rows.values())))

        before = (harness.generate_all_reader_outputs, fresh_enterprise_reader.validate_args, sys.argv)
        with patch.object(fresh_retrieval_rate_limit, "install", return_value=guard), \
             patch("web_medium_p8_recovery_code.attempt_timing.install", return_value=lambda: None), \
             patch("web_medium_p8_recovery_code.deferred_timeouts.install", return_value=lambda: None), \
             patch.object(fresh_embedding_parallel, "install", return_value=lambda: None), \
             patch("evaluation.prompt_checkpoints.load_prompt_checkpoints", return_value=self.rows), \
             patch.object(run_eval, "main", side_effect=fake_run_eval), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             self.assertRaisesRegex(RuntimeError, "all 240 complete prompt checkpoints"):
            recovery.run_source(driver, checked, self.argv + ["--resume-prompt-build"], invocation)
        self.assertTrue(guard.restored)
        self.assertEqual((harness.generate_all_reader_outputs, fresh_enterprise_reader.validate_args, sys.argv), before)
        self.assertFalse((self.source / "fresh_reader_outputs.jsonl").exists())
        self.assertFalse((self.source / "per_question.jsonl").exists())

    def test_native_prompt_resume_queries_only_missing_web_questions(self):
        checked = validation.validate(self.engine, self.run_dir)
        original_hashes = dict(checked["checkpoint_hashes"])
        guard = FakeGuard()
        invocation = self.run_dir / "recovery_history/invocation_native"
        invocation.mkdir(parents=True)
        memory = AgentRunbookCV2.__new__(AgentRunbookCV2)
        memory.workspace_dir = self.source / "memory_workspace/shared"
        memory.query_trace_dir = self.source / "query_traces"
        memory._query_context_local = threading.local()
        memory._reader_evidence_packet_local = threading.local()
        memory.evidence_first_enabled = False
        memory.cancel_event = threading.Event()
        memory.codex_max_attempts = 2
        memory.question_by_id = {item["id"]: item for item in self.questions}
        memory.question_id_by_text = {}
        memory.insert = Mock()
        calls = Counter()
        reader_rows = []

        def successful_attempt(*unused, **kwargs):
            calls[kwargs["question_id"]] += 1
            return {"success": True, "status": "finished", "detail": None, "memory_context": []}

        async def strict_reader(args, rows, **kwargs):
            reader_rows.extend(rows)
            raise ReaderReached("all prompts reached the Reader boundary")

        before = (harness.generate_all_reader_outputs, fresh_enterprise_reader.validate_args, sys.argv)
        with patch.object(fresh_retrieval_rate_limit, "install", return_value=guard), \
             patch("web_medium_p8_recovery_code.attempt_timing.install", return_value=lambda: None), \
             patch.object(harness, "build_memory", return_value=memory), \
             patch.object(harness, "truncate_memory_context", side_effect=lambda value, **kw: (value, 0, 0)), \
             patch.object(AgentRunbookCV2, "_run_query_attempt", side_effect=successful_attempt), \
             patch.object(fresh_enterprise_reader, "generate_all_reader_outputs", strict_reader), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             self.assertRaises(ReaderReached):
            recovery.run_source(driver, checked, self.argv + ["--resume-prompt-build"], invocation)
        self.assertEqual(len(calls), 238)
        self.assertNotIn(self.ids[0], calls)
        self.assertNotIn(self.ids[100], calls)
        self.assertEqual(len(reader_rows), 240)
        self.assertEqual(len(list(self.checkpoints.glob("*.json"))), 240)
        self.assertEqual((harness.generate_all_reader_outputs, fresh_enterprise_reader.validate_args, sys.argv), before)
        self.assertTrue(guard.restored)
        self.assertEqual({name: self.engine.file_hash(self.run_dir / name) for name in original_hashes},
                         original_hashes)
        self.assertFalse((self.source / "per_question.jsonl").exists())

    def test_execute_synthetic_five_stages_exports_combiner_ready_web_result(self):
        checked = validation.validate(self.engine, self.run_dir)
        fresh_bytes = (self.run_dir / "fresh_manifest.json").read_bytes()
        source_calls = []
        stage_calls = []
        paths = checked["paths"]
        selected = {qid: "abstention" if index < 72 else "normal_control"
                    for index, qid in enumerate(self.ids)}
        source_names = ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")

        def source_files():
            return {name: self.engine.file_hash(self.source / name) for name in source_names}

        def finish_overlay(destination, identity):
            fingerprint = self.engine.digest(identity)
            self.engine.write_json(destination / "v12_manifest.json", {
                "identity": identity, "fingerprint": fingerprint, "outcome": "complete",
                "invocations": [{"outcome": "complete"}],
                "output_files": {name: value for name, value in self.engine.tree_hashes(destination).items()
                                 if name != "v12_manifest.json"}})
            return fingerprint

        def fake_source(actual_driver, actual_checked, argv, invocation):
            self.assertIs(actual_driver, driver)
            self.assertIs(actual_checked, checked)
            self.assertEqual(argv[-1], "--resume-prompt-build")
            self.assertTrue(invocation.is_dir())
            source_calls.append("source")
            for index in range(240):
                if index not in (0, 100):
                    self.save_checkpoint(index, [])
            write(self.source / "per_question.jsonl", [
                {"question_id": qid, "score_bool": False, "is_unknown": False}
                for qid in self.ids], lines=True)
            write(self.source / "prompt_rows.jsonl", [
                {"question_id": qid, "is_abstention_problem": index < 72}
                for index, qid in enumerate(self.ids)], lines=True)
            write(self.source / "run_args.json", {"domain": "web"})
            provenance = json.loads((self.runtime / "run_provenance.json").read_text())
            provenance["invocations"].append(self.provenance_invocation(resume=True))
            write(self.runtime / "run_provenance.json", provenance)

        def fake_stage(stage, *, source, destination, v11, v13, v17):
            self.assertEqual(source, self.source)
            self.assertEqual(destination, paths[stage])
            stage_calls.append(stage)
            destination.mkdir()
            files = source_files()
            v11_identity = {"method": "web_full_saved_evidence_v11_v5_128k_c8",
                            "domain": "web", "source_run": str(source),
                            "source_files": files, "expected_questions": 240,
                            "selected_ids": self.ids}
            if stage == "v11":
                self.engine.write_json(destination / "full_manifest.json", {
                    "identity": v11_identity, "fingerprint": self.engine.digest(v11_identity),
                    "outcome": "complete"})
                return

            v11_fingerprint = self.engine.digest(v11_identity)
            binding = {"source_run": str(source), "source_files": files,
                       "v11_run": str(v11), "v11_fingerprint": v11_fingerprint,
                       "selected": selected}
            if stage == "v13":
                self.engine.write_json(destination / "synthetic_stage.json", {"stage": stage})
                finish_overlay(destination, {"method": "abstention_state_comparison_v13",
                    "domains": ["web"], "inputs": {"web": binding}})
                return

            v13_manifest = json.loads((v13 / "v12_manifest.json").read_text())
            binding["current_baseline"] = {
                "method": "abstention_state_comparison_v13", "run_dir": str(v13),
                "run_fingerprint": v13_manifest["fingerprint"],
                "files_sha256": self.engine.tree_hashes(v13)}
            if stage == "v17":
                self.engine.write_json(destination / "synthetic_stage.json", {"stage": stage})
                finish_overlay(destination, {"method": "web_abstention_compact_sort_verification_v17",
                    "domains": ["web"], "inputs": {"web": binding}})
                return

            v17_manifest = json.loads((v17 / "v12_manifest.json").read_text())
            binding.update(v11_files_sha256=self.engine.tree_hashes(v11),
                current_baseline={"method": "web_abstention_compact_sort_verification_v17",
                                  "run_dir": str(v17), "run_fingerprint": v17_manifest["fingerprint"],
                                  "files_sha256": self.engine.tree_hashes(v17)})
            identity = {"method": "web_abstention_focused_component_selection_v21",
                        "domains": ["web"], "controls_per_domain": 168,
                        "inputs": {"web": binding}}
            predictions, candidates = [], []
            for index, qid in enumerate(self.ids):
                baseline = index % 3 == 0
                final = index % 2 == 0
                answer = f"final-{index}" if index < 72 else f"baseline-{index}"
                correct = final if index < 72 else baseline
                predictions.append({"question_id": qid, "domain": "web", "selected": True,
                                    "answer": answer, "score_bool": correct})
                candidates.append({"question_id": qid, "domain": "web", "selected": True,
                    "group": selected[qid], "baseline_answer": f"baseline-{index}",
                    "baseline_score": baseline, "final_answer": f"final-{index}",
                    "final_score": final, "applied_answer": answer, "applied_score": correct})
            write(destination / "predictions.jsonl", predictions, lines=True)
            write(destination / "candidate_results.jsonl", candidates, lines=True)
            fingerprint = self.engine.digest(identity)
            write(destination / "aggregated_metrics.json", {
                "method": identity["method"], "run_fingerprint": fingerprint,
                "selected_total": 240,
                "cohorts": {"web": {"full": {"final": {"count": 240, "correct": 92}},
                                     "abstention": {"final": {"count": 72, "correct": 36}}}}})
            finish_overlay(destination, identity)

        previous_method = self.engine.METHOD
        with patch.object(recovery, "run_source", side_effect=fake_source), \
             patch.object(fresh_enterprise_stages, "run_stage", side_effect=fake_stage), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            recovery.execute(driver, checked, self.run_dir, 3600.0)
        self.assertEqual(source_calls, ["source"])
        self.assertEqual(stage_calls, ["v11", "v13", "v17", "v21"])
        self.assertEqual(self.engine.METHOD, previous_method)
        self.assertEqual((self.run_dir / "fresh_manifest.json").read_bytes(), fresh_bytes)
        manifest = json.loads((self.run_dir / "recovery_manifest.json").read_text())
        self.assertEqual(manifest["outcome"], "complete")
        self.assertEqual(set(manifest["stages"]), set(self.engine.STAGES))
        self.assertEqual(set(manifest["final_files"]), {"predictions.jsonl", "aggregated_metrics.json"})
        self.assertEqual(len(list(self.checkpoints.glob("*.json"))), 240)
        metrics = json.loads((self.run_dir / "aggregated_metrics.json").read_text())
        self.assertEqual(metrics["method"], combiner.METHODS["web"] + "_recovery")
        self.assertEqual((metrics["web"]["correct"], metrics["abstention"]["correct"],
                          metrics["ordinary"]["correct"]), (92, 36, 56))
        validated = combiner.validate_run(self.run_dir, "web")
        self.assertEqual(validated["score"], metrics["web"])
        self.assertEqual(validated["source"]["manifest"], str(self.run_dir / "recovery_manifest.json"))


if __name__ == "__main__":
    unittest.main()
