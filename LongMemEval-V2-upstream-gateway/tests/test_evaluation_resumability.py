from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from evaluation.harness import (
    _selected_trajectory_ids_from_query_summary,
    clean_incomplete_prompt_artifacts,
    compact_nonshared_memory_workspace,
    main as harness_main,
)
from evaluation.prompt_checkpoints import (
    atomic_write_jsonl,
    build_prompt_manifest,
    load_prompt_checkpoints,
    validate_manifest,
    write_prompt_checkpoint,
)


class PromptCheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.trajectories_path = self.root / "trajectories.jsonl"
        self.trajectories_path.write_text('{"id":"t1","states":[]}\n', encoding="utf-8")
        self.questions = [
            {
                "id": "q1",
                "question": "First?",
                "question_type": "static-environment",
                "eval_function": "exact_match",
                "answer": "one",
            },
            {
                "id": "q2",
                "question": "Second?",
                "question_type": "static-environment",
                "eval_function": "exact_match",
                "answer": "two",
            },
        ]
        self.haystack = {"q1": ["t1"], "q2": ["t1"]}
        self.memory_config = {
            "memory_type": "agentrunbook_c_v2",
            "memory_params": {
                "query_openai_sdk_params": {
                    "model": "gpt-5.4-mini",
                    "max_retries": 3,
                    "api_max_retries": 2,
                    "transport": "chat_completions",
                }
            },
        }
        self.prepared = [
            {
                "index": index,
                "stream_index": index,
                "question_item": question,
                "question_id": question["id"],
                "question_type": question["question_type"],
                "category": "static",
                "eval_function": "exact_match",
                "eval_name": "exact_match",
                "question_text": question["question"],
                "question_image": None,
                "answer_gold": question["answer"],
            }
            for index, question in enumerate(self.questions)
        ]

    def tearDown(self) -> None:
        self.temp.cleanup()

    def manifest(self, memory_config=None):
        return build_prompt_manifest(
            domain="enterprise",
            questions=self.questions,
            haystack=self.haystack,
            trajectories_path=self.trajectories_path,
            memory_config=self.memory_config if memory_config is None else memory_config,
            system_prompt="system",
            shuffle_questions_seed=None,
            memory_context_max_tokens=200000,
        )

    def row(self, index: int, memory_context=None):
        item = self.prepared[index]
        return {
            **item,
            "haystack_ids": self.haystack[item["question_id"]],
            "memory_context": [] if memory_context is None else memory_context,
            "messages": [],
            "prompt_messages": [],
        }

    def test_manifest_ignores_retry_counts_but_rejects_prompt_changes(self) -> None:
        baseline = self.manifest()
        changed_retries = json.loads(json.dumps(self.memory_config))
        changed_retries["memory_params"]["query_openai_sdk_params"]["max_retries"] = 1
        changed_retries["memory_params"]["query_openai_sdk_params"]["api_max_retries"] = 9
        changed_retries["memory_params"]["query_openai_sdk_params"]["timeout_seconds"] = 1800.0
        self.assertEqual(baseline["fingerprint"], self.manifest(changed_retries)["fingerprint"])

        changed_model = json.loads(json.dumps(self.memory_config))
        changed_model["memory_params"]["query_openai_sdk_params"]["model"] = "other"
        with self.assertRaisesRegex(RuntimeError, "identity does not match"):
            validate_manifest(baseline, self.manifest(changed_model))

    def test_codex_provider_changes_manifest_identity_but_runtime_policy_does_not(self) -> None:
        config = {
            "memory_type": "agentrunbook_c",
            "memory_params": {
                "query_codex_params": {
                    "model": "gpt-5.4-mini",
                    "reasoning_effort": "xhigh",
                    "provider": "lme_gateway",
                    "base_url": "https://gateway.test/v1",
                    "api_keys_env": "RETRIEVAL_AGENT_API_KEYS",
                    "api_key_env": "CODEX_GATEWAY_API_KEY",
                    "wire_api": "responses",
                    "expected_version": "0.117.0",
                    "timeout_seconds": 1800.0,
                    "max_retries": 3,
                }
            },
        }
        baseline = self.manifest(config)
        runtime_change = json.loads(json.dumps(config))
        runtime_change["memory_params"]["query_codex_params"]["timeout_seconds"] = 900.0
        runtime_change["memory_params"]["query_codex_params"]["max_retries"] = 1
        self.assertEqual(baseline["fingerprint"], self.manifest(runtime_change)["fingerprint"])

        provider_change = json.loads(json.dumps(config))
        provider_change["memory_params"]["query_codex_params"]["base_url"] = (
            "https://other-gateway.test/v1"
        )
        with self.assertRaisesRegex(RuntimeError, "identity does not match"):
            validate_manifest(baseline, self.manifest(provider_change))

    def test_navigation_mode_changes_manifest_identity(self) -> None:
        manifests = []
        for mode in ("agent_only", "semantic_top10", "label_aware_top10"):
            config = json.loads(json.dumps(self.memory_config))
            config["memory_params"]["navigation_mode"] = mode
            manifests.append(self.manifest(config))
        self.assertEqual(len({item["fingerprint"] for item in manifests}), 3)
        self.assertEqual(
            len({item["component_sha256"]["memory_config"] for item in manifests}),
            3,
        )
        with self.assertRaisesRegex(RuntimeError, "identity does not match"):
            validate_manifest(manifests[0], manifests[1])

    def test_evidence_slicing_config_changes_manifest_identity(self) -> None:
        baseline = self.manifest()
        sliced = json.loads(json.dumps(self.memory_config))
        sliced["memory_params"]["hybrid_prefilter_params"] = {
            "enabled": True,
            "evidence_slicing": True,
            "slice_radius": 1,
            "slice_top_k": 12,
            "slices_per_trajectory": 3,
            "slice_max_chars": 6000,
        }
        sliced_manifest = self.manifest(sliced)
        self.assertNotEqual(baseline["fingerprint"], sliced_manifest["fingerprint"])
        self.assertNotEqual(
            baseline["component_sha256"]["memory_config"],
            sliced_manifest["component_sha256"]["memory_config"],
        )
        changed_budget = json.loads(json.dumps(sliced))
        changed_budget["memory_params"]["hybrid_prefilter_params"]["slice_top_k"] = 8
        with self.assertRaisesRegex(RuntimeError, "identity does not match"):
            validate_manifest(sliced_manifest, self.manifest(changed_budget))

    def test_reader_packet_config_changes_manifest_identity(self) -> None:
        baseline = self.manifest()
        packet = json.loads(json.dumps(self.memory_config))
        packet["memory_params"]["hybrid_prefilter_params"] = {
            "enabled": True,
            "evidence_slicing": True,
        }
        packet["memory_params"]["reader_evidence_packet_params"] = {
            "enabled": True,
            "schema_version": 2,
            "max_items": 12,
            "max_item_chars": 6000,
            "max_total_chars": 72000,
        }
        packet_manifest = self.manifest(packet)
        self.assertNotEqual(baseline["fingerprint"], packet_manifest["fingerprint"])
        version_one = json.loads(json.dumps(packet))
        version_one["memory_params"]["reader_evidence_packet_params"]["schema_version"] = 1
        with self.assertRaisesRegex(RuntimeError, "identity does not match"):
            validate_manifest(packet_manifest, self.manifest(version_one))
        for field, value in (
            ("max_items", 8),
            ("max_item_chars", 5000),
            ("max_total_chars", 60000),
        ):
            changed = json.loads(json.dumps(packet))
            changed["memory_params"]["reader_evidence_packet_params"][field] = value
            with self.assertRaisesRegex(RuntimeError, "identity does not match"):
                validate_manifest(packet_manifest, self.manifest(changed))

    def test_checkpoint_round_trip_preserves_reader_packet_context(self) -> None:
        manifest = self.manifest()
        checkpoint_dir = self.root / "checkpoints"
        memory_context = [
            {"type": "text", "value": "protocol"},
            {"type": "text", "value": "evidence"},
        ]
        write_prompt_checkpoint(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            row=self.row(0, memory_context=memory_context),
        )
        loaded = load_prompt_checkpoints(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            prepared_questions=self.prepared,
            haystack=self.haystack,
        )
        self.assertEqual(loaded["q1"]["memory_context"], memory_context)

    def test_direct_source_spans_take_precedence_for_compaction(self) -> None:
        summary = {
            "selected_source_spans": [
                {"trajectory_id": "t2"},
                {"trajectory_id": "t1"},
                {"trajectory_id": "t2"},
            ],
            "trajectory_spans_valid": [{"trajectory_id": "legacy"}],
        }
        self.assertEqual(
            _selected_trajectory_ids_from_query_summary(summary),
            ["t2", "t1"],
        )
        self.assertEqual(
            _selected_trajectory_ids_from_query_summary(
                {"trajectory_spans_valid": [{"trajectory_id": "legacy"}]}
            ),
            ["legacy"],
        )

    def test_direct_source_spans_drive_workspace_compaction(self) -> None:
        workspace = self.root / "workspace"
        trajectories = workspace / "trajectories"
        query_trace = self.root / "query_traces"
        attempt = query_trace / "q1" / "attempt_001"
        trajectories.mkdir(parents=True)
        attempt.mkdir(parents=True)
        for trajectory_id in ("t1", "t2", "t3"):
            (trajectories / trajectory_id).mkdir()
        (workspace / "index.json").write_text(
            json.dumps(
                {
                    "memory_type": "agentrunbook_c_v2",
                    "inserted_trajectory_ids": ["t1", "t2", "t3"],
                }
            ),
            encoding="utf-8",
        )
        (workspace / "haystack_manifest.json").write_text(
            json.dumps(
                {
                    "id": "haystack",
                    "variant": "test",
                    "trajectory_ids": ["t1", "t2", "t3"],
                    "metadata": {},
                }
            ),
            encoding="utf-8",
        )
        (attempt / "summary.json").write_text(
            json.dumps(
                {
                    "status_after": "finished",
                    "selected_source_spans": [
                        {"trajectory_id": "t2"},
                        {"trajectory_id": "t1"},
                    ],
                    "trajectory_spans_valid": [{"trajectory_id": "t3"}],
                }
            ),
            encoding="utf-8",
        )

        compact_nonshared_memory_workspace(
            workspace_dir=workspace,
            query_trace_dir=query_trace,
            question_id="q1",
        )

        self.assertEqual(
            sorted(path.name for path in trajectories.iterdir()),
            ["t1", "t2"],
        )
        compacted_index = json.loads((workspace / "index.json").read_text())
        self.assertEqual(compacted_index["inserted_trajectory_ids"], ["t2", "t1"])

    def test_checkpoint_round_trip_accepts_empty_memory(self) -> None:
        manifest = self.manifest()
        checkpoint_dir = self.root / "checkpoints"
        write_prompt_checkpoint(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            row=self.row(0),
        )
        loaded = load_prompt_checkpoints(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            prepared_questions=self.prepared,
            haystack=self.haystack,
        )
        self.assertEqual(set(loaded), {"q1"})
        self.assertEqual(loaded["q1"]["memory_context"], [])

    def test_out_of_order_checkpoints_finalize_in_stream_order(self) -> None:
        manifest = self.manifest()
        checkpoint_dir = self.root / "checkpoints"
        write_prompt_checkpoint(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            row=self.row(1),
        )
        write_prompt_checkpoint(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            row=self.row(0),
        )
        loaded = load_prompt_checkpoints(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            prepared_questions=self.prepared,
            haystack=self.haystack,
        )
        ordered = sorted(loaded.values(), key=lambda row: row["stream_index"])
        output_path = self.root / "prompt_rows.jsonl"
        atomic_write_jsonl(output_path, ordered)
        ids = [json.loads(line)["question_id"] for line in output_path.read_text().splitlines()]
        self.assertEqual(ids, ["q1", "q2"])

    def test_tampered_checkpoint_is_rejected(self) -> None:
        manifest = self.manifest()
        checkpoint_dir = self.root / "checkpoints"
        path = write_prompt_checkpoint(
            checkpoint_dir,
            run_fingerprint=manifest["fingerprint"],
            row=self.row(0),
        )
        envelope = json.loads(path.read_text(encoding="utf-8"))
        envelope["row"]["question_text"] = "tampered"
        path.write_text(json.dumps(envelope), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
            load_prompt_checkpoints(
                checkpoint_dir,
                run_fingerprint=manifest["fingerprint"],
                prepared_questions=self.prepared,
                haystack=self.haystack,
            )

    def test_cleanup_removes_only_pending_question_artifacts(self) -> None:
        workspace = self.root / "memory_workspace"
        complete = workspace / "q1"
        pending = workspace / "q2"
        complete.mkdir(parents=True)
        pending.mkdir()
        (complete / "keep").write_text("complete", encoding="utf-8")
        (pending / "remove").write_text("partial", encoding="utf-8")

        clean_incomplete_prompt_artifacts(
            root=workspace,
            pending_question_ids={"q2"},
            expected_question_ids={"q1", "q2"},
        )
        self.assertTrue(complete.exists())
        self.assertFalse(pending.exists())

    def test_cleanup_rejects_unknown_artifact_before_deleting_pending(self) -> None:
        workspace = self.root / "memory_workspace"
        pending = workspace / "q2"
        unknown = workspace / "foreign"
        pending.mkdir(parents=True)
        unknown.mkdir()
        with self.assertRaisesRegex(RuntimeError, "Unexpected prompt artifact"):
            clean_incomplete_prompt_artifacts(
                root=workspace,
                pending_question_ids={"q2"},
                expected_question_ids={"q1", "q2"},
            )
        self.assertTrue(pending.exists())

    def test_question_image_bytes_are_part_of_identity(self) -> None:
        image = self.root / "question.png"
        image.write_bytes(b"first")
        questions = [dict(self.questions[0])]
        questions[0]["question"] = {"text": "First?", "image": str(image)}
        manifest_one = build_prompt_manifest(
            domain="enterprise",
            questions=questions,
            haystack={"q1": ["t1"]},
            trajectories_path=self.trajectories_path,
            memory_config=self.memory_config,
            system_prompt="system",
            shuffle_questions_seed=None,
            memory_context_max_tokens=200000,
        )
        image.write_bytes(b"second")
        manifest_two = build_prompt_manifest(
            domain="enterprise",
            questions=questions,
            haystack={"q1": ["t1"]},
            trajectories_path=self.trajectories_path,
            memory_config=self.memory_config,
            system_prompt="system",
            shuffle_questions_seed=None,
            memory_context_max_tokens=200000,
        )
        self.assertNotEqual(manifest_one["fingerprint"], manifest_two["fingerprint"])


class HarnessResumeTest(unittest.TestCase):
    def test_complete_checkpoints_skip_memory_construction(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output_dir = root / "run"
            runtime_dir = output_dir / "runtime_inputs"
            runtime_dir.mkdir(parents=True)
            trajectories_path = root / "trajectories.jsonl"
            trajectories_path.write_text('{"id":"t1","states":[]}\n', encoding="utf-8")
            questions = [
                {
                    "id": "q1",
                    "question": "First?",
                    "question_type": "static-environment",
                    "eval_function": "exact_match",
                    "answer": "one",
                }
            ]
            haystack = {"q1": ["t1"]}
            memory_config = {"memory_type": "no_retrieval", "memory_params": {}}
            for name, payload in (
                ("questions.json", questions),
                ("haystack.json", haystack),
                ("memory_config.json", memory_config),
            ):
                (runtime_dir / name).write_text(json.dumps(payload), encoding="utf-8")
            manifest = build_prompt_manifest(
                domain="enterprise",
                questions=questions,
                haystack=haystack,
                trajectories_path=trajectories_path,
                memory_config=memory_config,
                system_prompt=(
                    "You are an experienced colleague working in a customized ServiceNow "
                    "environment. Answer based on your memory of the environment. "
                    "If you do not know the answer, output exactly \\boxed{UNKNOWN}. "
                    "Do not guess. Never attempt to guess an answer if you are not sure. "
                    "If you believe the question's construction/premise is wrong, provide an "
                    "explanation in \\boxed{} explaining why the question is flawed."
                ),
                shuffle_questions_seed=None,
                memory_context_max_tokens=200000,
            )
            (output_dir / "prompt_build_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            prepared = {
                "index": 0,
                "stream_index": 0,
                "question_item": questions[0],
                "question_id": "q1",
                "question_type": "static-environment",
                "category": "static",
                "eval_function": "exact_match",
                "eval_name": "exact_match",
                "question_text": "First?",
                "question_image": None,
                "answer_gold": "one",
            }
            row = {
                **prepared,
                "haystack_ids": ["t1"],
                "memory_context": [],
                "memory_query_duration_seconds": 0.0,
                "memory_post_query_duration_seconds": 0.0,
                "memory_post_query_metadata": {},
                "memory_context_original_token_count": 0,
                "memory_context_token_count": 0,
                "memory_context_was_truncated": False,
                "messages": [],
                "prompt_messages": [],
                "is_abstention_problem": False,
            }
            write_prompt_checkpoint(
                output_dir / "prompt_row_checkpoints",
                run_fingerprint=manifest["fingerprint"],
                row=row,
            )
            argv = [
                "evaluation.harness",
                "--domain", "enterprise",
                "--questions-path", str(runtime_dir / "questions.json"),
                "--haystack-path", str(runtime_dir / "haystack.json"),
                "--trajectories-path", str(trajectories_path),
                "--memory-config-path", str(runtime_dir / "memory_config.json"),
                "--output-dir", str(output_dir),
                "--model", "reader",
                "--base-url", "https://gateway.test/v1",
                "--resume-prompt-build",
            ]
            reader_output = {
                "q1": {
                    "response_raw": "\\boxed{one}",
                    "response_parsed_boxed": "one",
                    "is_unknown": False,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
            }
            with patch("sys.argv", argv), patch(
                "evaluation.harness.build_memory",
                side_effect=AssertionError("completed resume must not build memory"),
            ), patch(
                "evaluation.harness.generate_all_reader_outputs",
                new=AsyncMock(return_value=reader_output),
            ), patch(
                "evaluation.harness.score_prediction",
                return_value=(True, "exact_match", False),
            ):
                harness_main()
            prompt_rows = [
                json.loads(line)
                for line in (output_dir / "prompt_rows.jsonl").read_text().splitlines()
            ]
            self.assertEqual([item["question_id"] for item in prompt_rows], ["q1"])


if __name__ == "__main__":
    unittest.main()
