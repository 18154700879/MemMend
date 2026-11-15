"""Offline provenance tests using real frozen preparation/checkpoint helpers."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data.public_data import prepare_runtime_haystack, prepare_runtime_questions
from enterprise_p8_recovery_code import validation
from evaluation import harness, run_eval
from evaluation.prompt_checkpoints import build_prompt_manifest, payload_sha256, write_prompt_checkpoint
import run_enterprise_fresh_v21_p8_e4_rpm40 as driver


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


class RecoveryValidationTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch("memory_modules.credential_pool.load_credentials", side_effect=AssertionError("Keys forbidden")))
        self.enterContext(patch.object(run_eval, "main", side_effect=AssertionError("Evaluation forbidden")))
        self.enterContext(patch.object(harness, "create_async_client", side_effect=AssertionError("Client forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.code, self.data = self.root / "original code", self.root / "raw"
        self.code.mkdir()
        (self.code / "run_frozen.py").write_text("# original frozen implementation\n")
        self.engine = driver.engine
        # Use the real inventory function against a tiny synthetic code tree.
        self.enterContext(patch.object(self.engine, "ROOT", self.code))
        self.run_dir = self.root / "runs/reserved-parent/result"
        self.source = self.run_dir / "00_source"
        self.source.mkdir(parents=True)
        self.runtime = self.source / "runtime_inputs"
        self.checkpoints = self.source / "prompt_row_checkpoints"
        self.questions = [{"id": f"q{i:03}", "domain": "enterprise", "question": f"Fixture question {i}",
                           "question_type": "static-environment-abs" if i < 56 else "static-environment",
                           "eval_function": "llm_abstention_checker|fixture" if i < 56 else "llm_qa_checker",
                           "answer": "fixture gold", "image": "screenshots/question.png" if i == 0 else None}
                          for i in range(211)]
        self.write(self.data / "questions.jsonl", self.questions, lines=True)
        self.write(self.data / "trajectories.jsonl", [{"id": "trace", "domain": "enterprise",
            "states": [{"screenshot": "screenshots/evidence.png"}]}], lines=True)
        self.write(self.data / "haystacks/lme_v2_small.json", {f"q{i:03}": ["trace"] for i in range(211)})
        self.question_image, self.evidence_image = (self.data / "screenshots/question.png",
                                                    self.data / "screenshots/evidence.png")
        self.question_image.parent.mkdir(parents=True)
        self.question_image.write_bytes(b"original fixture question pixels")
        self.evidence_image.write_bytes(b"original fixture evidence pixels")
        self.runtime_questions = prepare_runtime_questions(data_root=self.data, domain="enterprise", question_ids=None, limit=None)
        self.haystack = prepare_runtime_haystack(data_root=self.data, tier="small", selected_questions=self.runtime_questions)
        self.argv = self.engine.source_argv(self.data, self.source)
        self.config = self.engine.validate_source_options(self.argv)
        self.prompt_manifest = build_prompt_manifest(
            domain="enterprise", questions=self.runtime_questions, haystack=self.haystack,
            trajectories_path=self.data / "trajectories.jsonl", memory_config=self.config,
            system_prompt=harness.get_system_prompt("enterprise"), shuffle_questions_seed=None,
            memory_context_max_tokens=200000)
        self.identity = {
            "method": self.engine.METHOD, "data_root": str(self.data), "cohort": self.engine.preflight(self.data),
            "code_sha256": self.engine.code_hashes(), "source_argv": self.argv, "memory_config": self.config,
            "stage_paths": {name: str(self.run_dir / directory) for name, directory in self.engine.STAGES.items()},
        }
        self.manifest = {"identity": self.identity, "run_fingerprint": self.engine.digest(self.identity),
                         "outcome": "interrupted", "active_stage": "source", "stages": {}}
        self.write(self.run_dir / "fresh_manifest.json", self.manifest)
        self.write(self.runtime / "questions.json", self.runtime_questions)
        self.write(self.runtime / "haystack.json", self.haystack)
        self.write(self.runtime / "memory_config.json", self.config)
        self.write(self.source / "prompt_build_manifest.json", self.prompt_manifest)
        self.rows = {}
        self.save_checkpoint(0, [{"type": "text", "value": "fresh source evidence"},
                                 {"type": "image", "value": str(self.evidence_image)}])
        self.save_checkpoint(100, [])

    @staticmethod
    def write(path, value, *, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in value) if lines else json.dumps(value), encoding="utf-8")

    def save_checkpoint(self, index, context):
        question = self.runtime_questions[index]
        text, image = harness.get_question_components(question["question"])
        item = {"index": index, "stream_index": index, "question_item": question,
                "question_id": question["id"], "question_type": question["question_type"],
                "category": harness.category_from_question_type(question["question_type"]),
                "eval_function": question["eval_function"], "eval_name": harness.eval_name(question["eval_function"]),
                "question_text": text, "question_image": image, "answer_gold": question["answer"]}
        # Token counting is irrelevant to resume provenance; avoid loading a
        # tokenizer while preserving the real row/messages/checkpoint writers.
        with patch.object(harness, "truncate_memory_context", side_effect=lambda value, **kw: (value, 32, 32)):
            row = harness.build_prompt_row(item, haystack_ids=["trace"], memory=FixtureMemory(context),
                                           system_prompt=harness.get_system_prompt("enterprise"),
                                           memory_context_max_tokens=200000)
        write_prompt_checkpoint(self.checkpoints, run_fingerprint=self.prompt_manifest["fingerprint"], row=row)
        self.rows[question["id"]] = row

    def seal_manifest(self):
        self.manifest["run_fingerprint"] = self.engine.digest(self.manifest["identity"])
        self.write(self.run_dir / "fresh_manifest.json", self.manifest)

    def checkpoint(self, index=0):
        return self.checkpoints / f"{index:06d}.json"

    def mutate_checkpoint(self, change, *, reseal=False):
        path = self.checkpoint()
        envelope = json.loads(path.read_text())
        change(envelope)
        if reseal:
            envelope["row_sha256"] = payload_sha256(envelope["row"])
        self.write(path, envelope)

    def validate(self):
        return validation.validate(self.engine, self.run_dir)

    def test_partial_noncontiguous_checkpoints_validate_without_writing(self):
        before = {str(path.relative_to(self.root)): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        cwd = Path.cwd()
        result = self.validate()
        self.assertEqual(result["rows"], self.rows)
        self.assertEqual(len(result["prepared_questions"]), 211)
        self.assertEqual(result["prepared_questions"][100]["stream_index"], 100)
        self.assertEqual(result["cohort"]["abstention"], 56)
        self.assertEqual(result["data_root"], self.data)
        self.assertEqual(result["source"], self.source)
        self.assertEqual(result["paths"]["v21"], self.run_dir / "04_v21")
        self.assertEqual(result["checkpoint_hashes"], {str(path.relative_to(self.run_dir)): self.engine.file_hash(path)
                                                       for path in (self.checkpoint(0), self.checkpoint(100))})
        self.assertEqual(Path.cwd(), cwd)
        self.assertEqual(before, {str(path.relative_to(self.root)): path.read_bytes()
                                  for path in self.root.rglob("*") if path.is_file()})

    def test_changed_code_or_raw_data_are_rejected(self):
        code = self.code / "run_frozen.py"
        code.write_text("# changed implementation\n")
        with self.assertRaisesRegex(RuntimeError, "implementation hashes"):
            self.validate()
        code.write_text("# original frozen implementation\n")
        self.questions[1]["question"] = "changed raw question"
        self.write(self.data / "questions.jsonl", self.questions, lines=True)
        with self.assertRaisesRegex(RuntimeError, "Raw dataset or cohort"):
            self.validate()

    def test_wrong_state_method_or_fingerprint_are_rejected(self):
        original = copy.deepcopy(self.manifest)
        for field, value in (("outcome", "running"), ("active_stage", "v11"),
                             ("stages", {"source": {"outcome": "complete"}}), ("run_fingerprint", "wrong")):
            with self.subTest(field=field):
                self.manifest = copy.deepcopy(original)
                self.manifest[field] = value
                self.write(self.run_dir / "fresh_manifest.json", self.manifest)
                with self.assertRaises(RuntimeError):
                    self.validate()
        self.manifest = copy.deepcopy(original)
        self.manifest["identity"]["method"] = "different_method"
        self.seal_manifest()
        with self.assertRaisesRegex(RuntimeError, "not the frozen"):
            self.validate()

    def test_rehashed_but_different_original_paths_argv_or_method_config_are_rejected(self):
        original = copy.deepcopy(self.manifest)
        for mode in ("paths", "argv", "configuration"):
            with self.subTest(mode=mode):
                self.manifest = copy.deepcopy(original)
                identity = self.manifest["identity"]
                if mode == "paths":
                    identity["stage_paths"]["source"] = str(self.root / "other source")
                elif mode == "argv":
                    identity["source_argv"] += ["--resume-prompt-build"]
                else:
                    identity["memory_config"]["memory_params"]["query_openai_sdk_params"]["model"] = "other-model"
                self.seal_manifest()
                with self.assertRaises(RuntimeError):
                    self.validate()

    def test_saved_runtime_inputs_must_match_raw_inputs(self):
        for name, value in (("questions.json", self.runtime_questions), ("haystack.json", self.haystack)):
            with self.subTest(name=name):
                changed = copy.deepcopy(value)
                if isinstance(changed, list):
                    changed[0]["answer"] = "changed answer"
                else:
                    changed["q000"] = ["unrelated trace"]
                self.write(self.runtime / name, changed)
                with self.assertRaisesRegex(RuntimeError, "runtime (questions|haystack)"):
                    self.validate()
                self.write(self.runtime / name, value)

    def test_larger_runtime_timeout_is_allowed_but_different_model_is_not(self):
        runtime = copy.deepcopy(self.config)
        sdk = runtime["memory_params"]["query_openai_sdk_params"]
        sdk["timeout_seconds"] = 3600
        self.write(self.runtime / "memory_config.json", runtime)
        self.assertEqual(self.validate()["rows"], self.rows)
        sdk["model"] = "different model"
        self.write(self.runtime / "memory_config.json", runtime)
        with self.assertRaisesRegex(RuntimeError, "resume identity"):
            self.validate()

    def test_bad_row_hash_and_resealed_wrong_prepared_fields_are_rejected(self):
        original = self.checkpoint().read_bytes()
        self.mutate_checkpoint(lambda envelope: envelope["row"].update(answer_gold="wrong"))
        with self.assertRaisesRegex(RuntimeError, "row hash mismatch"):
            self.validate()
        self.checkpoint().write_bytes(original)
        self.mutate_checkpoint(lambda envelope: envelope["row"].update(answer_gold="wrong"), reseal=True)
        with self.assertRaisesRegex(RuntimeError, "field 'answer_gold'"):
            self.validate()
        self.checkpoint().write_bytes(original)
        self.mutate_checkpoint(lambda envelope: envelope["row"].update(haystack_ids=["wrong"]), reseal=True)
        with self.assertRaisesRegex(RuntimeError, "haystack does not match"):
            self.validate()

    def test_checkpoint_from_another_run_or_wrong_index_is_rejected(self):
        original = self.checkpoint().read_bytes()
        self.mutate_checkpoint(lambda envelope: envelope.update(run_fingerprint="other run"))
        with self.assertRaisesRegex(RuntimeError, "another run"):
            self.validate()
        self.checkpoint().write_bytes(original)
        self.mutate_checkpoint(lambda envelope: envelope.update(stream_index=1))
        with self.assertRaisesRegex(RuntimeError, "filename/index"):
            self.validate()

    def test_resealed_message_change_is_detected_by_real_message_rebuild(self):
        self.mutate_checkpoint(lambda envelope: envelope["row"]["messages"][0].update(content="different prompt"), reseal=True)
        with self.assertRaisesRegex(RuntimeError, "prompt or image bytes changed"):
            self.validate()

    def test_changed_question_or_evidence_image_bytes_are_rejected(self):
        self.question_image.write_bytes(b"changed question pixels")
        with self.assertRaisesRegex(RuntimeError, "resume identity"):
            self.validate()
        self.question_image.write_bytes(b"original fixture question pixels")
        self.evidence_image.write_bytes(b"changed evidence pixels")
        with self.assertRaisesRegex(RuntimeError, "prompt or image bytes changed"):
            self.validate()

    def test_relative_checkpoint_images_are_read_from_original_code_cwd(self):
        old_cwd = Path.cwd()
        try:
            os.chdir(self.code)
            self.save_checkpoint(101, [{"type": "image", "value": os.path.relpath(self.evidence_image, self.code)}])
        finally:
            os.chdir(old_cwd)
        self.assertEqual(self.validate()["rows"], self.rows)
        self.assertEqual(Path.cwd(), old_cwd)
        self.evidence_image.unlink()
        with self.assertRaises(RuntimeError):
            self.validate()
        self.assertEqual(Path.cwd(), old_cwd)

    def test_existing_reader_or_score_artifacts_and_later_directories_are_rejected(self):
        for directory in (self.run_dir, self.source):
            for name in validation.READER_OR_SCORE_ARTIFACTS:
                with self.subTest(directory=directory, artifact=name):
                    path = directory / name
                    path.touch()
                    with self.assertRaisesRegex(RuntimeError, "Reader or scoring"):
                        self.validate()
                    path.unlink()
        for stage, name in self.engine.STAGES.items():
            if stage == "source":
                continue
            with self.subTest(stage=stage):
                path = self.run_dir / name
                path.mkdir()
                with self.assertRaisesRegex(RuntimeError, "later stage"):
                    self.validate()
                path.rmdir()

    def test_partial_complete_prompt_artifacts_are_not_accepted_as_full_coverage(self):
        self.write(self.source / "prompt_rows.jsonl", list(self.rows.values()), lines=True)
        with self.assertRaisesRegex(RuntimeError, "all verified checkpoints"):
            self.validate()

    def test_all_checkpoints_and_matching_complete_prompt_artifacts_are_accepted(self):
        for index in range(211):
            if f"q{index:03}" not in self.rows:
                self.save_checkpoint(index, [])
        ordered = sorted(self.rows.values(), key=lambda row: row["stream_index"])
        self.write(self.source / "prompt_rows.jsonl", ordered, lines=True)
        ids = [row["question_id"] for row in ordered]
        self.write(self.source / "prompt_build_summary.json", {
            "completed_at_utc": "fixture", "run_fingerprint": self.prompt_manifest["fingerprint"],
            "prompt_row_count": 211, "question_ids": ids, "original_question_ids": ids,
            "shuffle_questions_seed": None,
        })
        self.assertEqual(len(self.validate()["rows"]), 211)


if __name__ == "__main__":
    unittest.main()
