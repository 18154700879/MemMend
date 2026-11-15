from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from evaluation.run_eval import openai_sdk_query_params
from memory_modules.agentrunbook_c import DEFAULT_QUERY_PROMPT
from memory_modules.agentrunbook_c_v2 import AgentRunbookCV2


class TrajectoryPrefilterTest(unittest.TestCase):
    def make_memory(
        self,
        root: Path,
        *,
        max_chars: int = 16000,
        label_aware: bool = False,
        top_k: int = 18,
        evidence_slicing: bool = False,
        slice_radius: int = 1,
        slice_top_k: int = 12,
        slices_per_trajectory: int = 3,
        slice_max_chars: int = 6000,
        reader_packet: bool = False,
        packet_max_items: int = 12,
        packet_max_item_chars: int = 6000,
        packet_max_total_chars: int = 72000,
    ) -> AgentRunbookCV2:
        questions = root / "questions.jsonl"
        questions.write_text(
            '{"id":"q1","question":"question","answer":"answer","question_type":"direct"}\n',
            encoding="utf-8",
        )
        args = SimpleNamespace(
            openai_sdk_model="gpt-5.4-mini",
            openai_sdk_reasoning_effort="xhigh",
            openai_sdk_max_retries=3,
            openai_sdk_max_turns=None,
            openai_sdk_base_url="https://gateway.test/v1",
            openai_sdk_api_keys_env="RETRIEVAL_AGENT_API_KEYS",
            openai_sdk_api_key_env="RETRIEVAL_AGENT_API_KEY",
            openai_sdk_tool_timeout_seconds=30.0,
            openai_sdk_max_tool_output_chars=24000,
            openai_sdk_api_max_retries=2,
            openai_sdk_context_soft_chars=500000,
            openai_sdk_context_hard_chars=750000,
            openai_sdk_context_recent_tool_outputs=4,
            openai_sdk_context_receipt_chars=1200,
        )
        params = {
            "questions_path": str(questions),
            "evidence_mode": "both",
            "navigation_mode": (
                "label_aware_top10" if label_aware else "semantic_top10"
            ),
            "workspace_dir": str(root / "workspace"),
            "query_trace_dir": str(root / "traces"),
            "query_openai_sdk_params": openai_sdk_query_params(args),
            "embedding_params": {
                "model": "userprofile_gotchas",
                "base_url": "https://gateway.test/v1",
                "api_keys_env": "EMBEDDING_API_KEYS",
                "api_key_env": "EMBEDDING_API_KEY",
                "query_instruction": (
                    "Given a question about past agent trajectories, retrieve relevant memory "
                    "entries that help answer it."
                ),
            },
            "hybrid_prefilter_params": {
                "enabled": True,
                "top_k": top_k,
                "max_trajectory_chars": max_chars,
                "batch_size": 8,
                **({"label_aware": True} if label_aware else {}),
                **(
                    {
                        "evidence_slicing": True,
                        "slice_radius": slice_radius,
                        "slice_top_k": slice_top_k,
                        "slices_per_trajectory": slices_per_trajectory,
                        "slice_max_chars": slice_max_chars,
                    }
                    if evidence_slicing
                    else {}
                ),
            },
            **(
                {
                    "reader_evidence_packet_params": {
                        "enabled": True,
                        "schema_version": 2,
                        "max_items": packet_max_items,
                        "max_item_chars": packet_max_item_chars,
                        "max_total_chars": packet_max_total_chars,
                    }
                }
                if reader_packet
                else {}
            ),
        }
        with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
            "memory_modules.codex.shutil.which", return_value=os.sys.executable
        ):
            return AgentRunbookCV2(params)

    @staticmethod
    def write_trajectory(memory: AgentRunbookCV2, trajectory_id: str, *, text: str) -> None:
        path = memory.workspace_dir / "trajectories" / trajectory_id
        path.mkdir(parents=True)
        (path / "trajectory.json").write_text(
            json.dumps(
                {
                    "id": trajectory_id,
                    "goal": f"goal {trajectory_id}",
                    "start_url": "https://example.test",
                    "outcome": "success",
                    "actions": ["click Settings"],
                    "states": [
                        {
                            "state_index": 0,
                            "url": "https://example.test/settings",
                            "action": "click Settings",
                            "thoughts": "find the setting",
                            "text": text,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        memory.inserted_trajectory_ids.append(trajectory_id)
        memory.inserted_trajectory_id_set.add(trajectory_id)

    def test_document_is_deterministic_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), max_chars=600)
            trajectory = {
                "id": "t1",
                "goal": "change setting",
                "start_url": "https://example.test",
                "outcome": "success",
                "actions": ["open settings"],
                "states": [
                    {
                        "state_index": 0,
                        "url": "https://example.test/settings",
                        "action": "open settings",
                        "thoughts": "inspect",
                        "text": "a" * 2000,
                    }
                ],
            }
            first = memory._trajectory_prefilter_document(trajectory)
            second = memory._trajectory_prefilter_document(trajectory)
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 600)
        self.assertIn("Trajectory ID: t1", first)
        self.assertIn("Thoughts: inspect", first)

    def test_label_metadata_is_deterministic_and_provenance_aware(self) -> None:
        trajectory = {
            "id": "t1",
            "goal": "Save an incident assignment",
            "start_url": "https://example.test/incidents/123",
            "outcome": "failed because permission denied",
            "actions": ["click('b12')", None, "malformed("],
            "states": [
                {
                    "state_index": 7,
                    "url": "https://example.test/incidents/123",
                    "action": "click('b12')",
                    "thoughts": None,
                    "text": "[b12] button 'Save'\nPermission denied",
                    "screenshot": "screenshots/0000.png",
                },
                {
                    "state_index": 1,
                    "url": "https://example.test/incidents/123",
                    "action": None,
                    "thoughts": "",
                    "text": "[b12] button 'Save'\nPermission denied",
                    "screenshot": None,
                },
            ],
            "question": "must not be consumed",
            "answer": "must not be consumed",
            "question_type": "must not be consumed",
        }
        first = AgentRunbookCV2._trajectory_label_metadata(trajectory)
        second = AgentRunbookCV2._trajectory_label_metadata(dict(trajectory))
        self.assertEqual(
            json.dumps(first, sort_keys=True, separators=(",", ":")),
            json.dumps(second, sort_keys=True, separators=(",", ":")),
        )
        self.assertIn("click", first["operations"])
        self.assertIn("save", first["operations"])
        self.assertIn("b12", first["object_ids"])
        self.assertTrue(first["has_screenshot"])
        self.assertEqual(first["state_locations"][0]["state_index"], 0)
        self.assertEqual(first["state_locations"][0]["scope"], "example.test/incidents/123")
        self.assertEqual(first["action_object_links"][0]["object_ids"], ["b12"])
        self.assertIn("save", first["entity_terms"])
        self.assertIn("failure_gotcha", first["evidence_kinds"])
        self.assertIn("no_effect", first["evidence_kinds"])
        self.assertTrue(
            any(item["rule"] == "save_then_near_identical_state" for item in first["signals"])
        )
        self.assertNotIn("premise_mismatch", first["evidence_kinds"])
        self.assertEqual(first["transitions"][0]["start_state_index"], 0)
        self.assertEqual(first["transitions"][0]["end_state_index"], 1)
        self.assertFalse(first["transitions"][0]["url_changed"])
        self.assertFalse(first["transitions"][0]["observation_changed"])
        self.assertTrue(
            any(item["label"] == "integrity.index_mismatch" for item in first["integrity"])
        )
        no_effect = next(item for item in first["signals"] if item["label"] == "no_effect")
        self.assertEqual(no_effect["kind"], "heuristic")
        self.assertEqual(no_effect["state_indices"], [0, 1])
        self.assertEqual(no_effect["source"], "adjacent_states")
        serialized = json.dumps(first)
        self.assertNotIn("must not be consumed", serialized)

    def test_label_metadata_tracks_exact_url_and_object_deltas(self) -> None:
        metadata = AgentRunbookCV2._trajectory_label_metadata(
            {
                "start_url": "https://example.test/items/1",
                "states": [
                    {
                        "state_index": 0,
                        "url": "https://example.test/items/1?tab=a",
                        "action": "click('b1')",
                        "thoughts": "",
                        "text": "[b1] first",
                        "screenshot": "screenshots/0000.png",
                    },
                    {
                        "state_index": 1,
                        "url": "https://example.test/items/1?tab=b",
                        "action": None,
                        "thoughts": "",
                        "text": "[b2] second",
                        "screenshot": "screenshots/0001.png",
                    },
                ],
            }
        )
        transition = metadata["transitions"][0]
        self.assertTrue(transition["url_changed"])
        self.assertTrue(transition["observation_changed"])
        self.assertEqual(transition["added_object_ids"], ["b2"])
        self.assertEqual(transition["removed_object_ids"], ["b1"])

    def test_query_intent_uses_only_text_and_image(self) -> None:
        first = AgentRunbookCV2._infer_label_query_intent(
            query_text="Why didn't Save change the incident?",
            has_image=True,
        )
        second = AgentRunbookCV2._infer_label_query_intent(
            query_text="Why didn't Save change the incident?",
            has_image=True,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["source"], "query_text_and_image_only")
        self.assertTrue(first["premise_sensitive"])
        self.assertTrue(first["has_image"])
        self.assertIn("save", first["operations"])
        self.assertIn("negative_evidence", first["evidence_kinds"])
        self.assertIn("failure_gotcha", first["evidence_kinds"])
        self.assertIn("no_effect", first["evidence_kinds"])

        causal = AgentRunbookCV2._infer_label_query_intent(
            query_text="What must happen first, and what also changes as a result?",
            has_image=False,
        )
        self.assertIn("precondition", causal["evidence_kinds"])
        self.assertIn("side_effect", causal["evidence_kinds"])

        comparison = AgentRunbookCV2._infer_label_query_intent(
            query_text="Compare the Change Request and Incident forms.",
            has_image=False,
        )
        self.assertTrue(comparison["static_comparison"])
        self.assertNotIn("dynamic_transition", comparison["evidence_kinds"])
        self.assertNotIn("no_effect", comparison["evidence_kinds"])

    def test_ranking_is_normalized_stable_and_clamped(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            memory._hybrid_prefilter_entries = [
                {"trajectory_id": "first"},
                {"trajectory_id": "second"},
                {"trajectory_id": "third"},
            ]
            memory._hybrid_prefilter_embeddings = memory._normalize_embedding_rows(
                [[2.0, 0.0], [4.0, 0.0], [0.0, 3.0]]
            )
            memory._hybrid_prefilter_index_signature = None
            memory.inserted_trajectory_ids = []
            with patch.object(memory, "_ensure_hybrid_prefilter_index"), patch.object(
                memory,
                "_embed_hybrid_texts",
                return_value=np.asarray([[1.0, 0.0]], dtype=np.float32),
            ):
                result = memory._hybrid_prefilter_query(
                    query_text="question", question_type=None, has_image=False
                )
        self.assertEqual(
            [item["trajectory_id"] for item in result["candidate_trajectories"]],
            ["first", "second", "third"],
        )
        self.assertEqual(result["top_k"], 3)
        self.assertAlmostEqual(
            float(np.linalg.norm(memory._hybrid_prefilter_embeddings[2])), 1.0
        )
        self.assertEqual(result["mode"], "semantic_top10")
        self.assertEqual(result["query_input_policy"], "raw_question_text")

    def test_semantic_and_label_aware_embed_identical_raw_question(self) -> None:
        embedded: dict[str, list[str]] = {}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for label_aware in (False, True):
                mode = "label" if label_aware else "semantic"
                mode_root = root / mode
                mode_root.mkdir()
                memory = self.make_memory(mode_root, label_aware=label_aware, top_k=1)
                entry = {
                    "trajectory_id": "t0",
                    "goal": "goal",
                    "start_url": "https://example.test",
                    "outcome": "success",
                    "state_count": 1,
                }
                if label_aware:
                    entry["label_metadata"] = {
                        "version": 1,
                        "scopes": [],
                        "operations": [],
                        "object_ids": [],
                        "has_screenshot": False,
                        "entity_terms": [],
                        "evidence_kinds": ["static_fact"],
                        "signals": [],
                        "transitions": [],
                        "integrity": [],
                    }
                memory._hybrid_prefilter_entries = [entry]
                memory._hybrid_prefilter_embeddings = np.asarray(
                    [[1.0, 0.0]], dtype=np.float32
                )
                captured: list[str] = []

                def fake_embed(texts, *, is_query):
                    self.assertTrue(is_query)
                    captured.extend(texts)
                    return np.asarray([[1.0, 0.0]], dtype=np.float32)

                with patch.object(memory, "_ensure_hybrid_prefilter_index"), patch.object(
                    memory, "_embed_hybrid_texts", side_effect=fake_embed
                ):
                    result = memory._hybrid_prefilter_query(
                        query_text="  Which control is visible?  ",
                        question_type="must-not-be-embedded",
                        has_image=True,
                    )
                embedded[mode] = captured
                self.assertEqual(result["query_input_policy"], "raw_question_text")
        self.assertEqual(embedded["semantic"], ["Which control is visible?"])
        self.assertEqual(embedded["semantic"], embedded["label"])

    def test_evidence_slicing_requires_base_prefilter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","answer":"answer"}\n',
                encoding="utf-8",
            )
            args = SimpleNamespace(
                openai_sdk_model="gpt-5.4-mini",
                openai_sdk_reasoning_effort="xhigh",
                openai_sdk_max_retries=3,
                openai_sdk_max_turns=None,
                openai_sdk_base_url="https://gateway.test/v1",
                openai_sdk_api_keys_env="RETRIEVAL_AGENT_API_KEYS",
                openai_sdk_api_key_env="RETRIEVAL_AGENT_API_KEY",
                openai_sdk_tool_timeout_seconds=30.0,
                openai_sdk_max_tool_output_chars=24000,
                openai_sdk_api_max_retries=2,
                openai_sdk_context_soft_chars=500000,
                openai_sdk_context_hard_chars=750000,
                openai_sdk_context_recent_tool_outputs=4,
                openai_sdk_context_receipt_chars=1200,
            )
            params = {
                "questions_path": str(questions),
                "evidence_mode": "both",
                "query_openai_sdk_params": openai_sdk_query_params(args),
                "hybrid_prefilter_params": {
                    "enabled": False,
                    "evidence_slicing": True,
                },
            }
            with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
                "memory_modules.codex.shutil.which", return_value=os.sys.executable
            ), self.assertRaisesRegex(RuntimeError, "requires"):
                AgentRunbookCV2(params)

    def test_label_aware_requires_base_prefilter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","answer":"answer"}\n',
                encoding="utf-8",
            )
            args = SimpleNamespace(
                openai_sdk_model="gpt-5.4-mini",
                openai_sdk_reasoning_effort="xhigh",
                openai_sdk_max_retries=3,
                openai_sdk_max_turns=None,
                openai_sdk_base_url="https://gateway.test/v1",
                openai_sdk_api_keys_env="RETRIEVAL_AGENT_API_KEYS",
                openai_sdk_api_key_env="RETRIEVAL_AGENT_API_KEY",
                openai_sdk_tool_timeout_seconds=30.0,
                openai_sdk_max_tool_output_chars=24000,
                openai_sdk_api_max_retries=2,
                openai_sdk_context_soft_chars=500000,
                openai_sdk_context_hard_chars=750000,
                openai_sdk_context_recent_tool_outputs=4,
                openai_sdk_context_receipt_chars=1200,
            )
            params = {
                "questions_path": str(questions),
                "evidence_mode": "both",
                "query_openai_sdk_params": openai_sdk_query_params(args),
                "hybrid_prefilter_params": {"enabled": False, "label_aware": True},
            }
            with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
                "memory_modules.codex.shutil.which", return_value=os.sys.executable
            ), self.assertRaisesRegex(RuntimeError, "requires"):
                AgentRunbookCV2(params)

    def test_label_aware_query_ignores_question_type_and_emits_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), label_aware=True, top_k=2)
            metadata = [
                {
                    "version": 1,
                    "scopes": ["example.test/incidents"],
                    "operations": ["save"],
                    "object_ids": [],
                    "has_screenshot": True,
                    "entity_terms": ["incident", "save"],
                    "evidence_kinds": ["negative_evidence", "no_effect"],
                    "signals": [
                        {
                            "label": "negative_evidence",
                            "kind": "heuristic",
                            "confidence": 0.8,
                            "rule": "negative_language",
                            "source": "state.text",
                            "state_indices": [2],
                        }
                    ],
                    "transitions": [],
                    "integrity": [],
                },
                {
                    "version": 1,
                    "scopes": ["example.test/incidents"],
                    "operations": ["open"],
                    "object_ids": [],
                    "has_screenshot": True,
                    "entity_terms": ["incident"],
                    "evidence_kinds": ["static_fact"],
                    "signals": [],
                    "transitions": [],
                    "integrity": [],
                },
            ]
            memory._hybrid_prefilter_entries = [
                {
                    "trajectory_id": f"t{index}",
                    "goal": "goal",
                    "start_url": "https://example.test/incidents",
                    "outcome": "outcome",
                    "state_count": 4,
                    "label_metadata": item,
                }
                for index, item in enumerate(metadata)
            ]
            memory._hybrid_prefilter_embeddings = np.asarray(
                [[1.0, 0.0], [1.0, 0.0]], dtype=np.float32
            )
            embedded_queries: list[str] = []

            def fake_embed(texts, *, is_query):
                self.assertTrue(is_query)
                embedded_queries.extend(texts)
                return np.asarray([[1.0, 0.0]], dtype=np.float32)

            with patch.object(memory, "_ensure_hybrid_prefilter_index"), patch.object(
                memory, "_embed_hybrid_texts", side_effect=fake_embed
            ):
                first = memory._hybrid_prefilter_query(
                    query_text="Why didn't Save change the incident?",
                    question_type="gold-category-a",
                    has_image=False,
                )
                second = memory._hybrid_prefilter_query(
                    query_text="Why didn't Save change the incident?",
                    question_type="gold-category-b",
                    has_image=False,
                )
        self.assertEqual(first, second)
        self.assertEqual(embedded_queries, [
            "Why didn't Save change the incident?",
            "Why didn't Save change the incident?",
        ])
        self.assertEqual(first["mode"], "label_aware_top10")
        self.assertEqual(first["query_intent"]["source"], "query_text_and_image_only")
        self.assertEqual(first["candidate_trajectories"][0]["trajectory_id"], "t0")
        self.assertIn("semantic_score", first["candidate_trajectories"][0])
        self.assertEqual(
            first["candidate_trajectories"][0]["recommended_spans"][0]["start_state_index"],
            2,
        )
        self.assertIn("not evidence", first["label_warning"])

    def test_label_aware_image_affects_metadata_score_not_embedding_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), label_aware=True, top_k=1)
            metadata = {
                "version": 1,
                "scopes": [],
                "operations": [],
                "object_ids": [],
                "has_screenshot": True,
                "entity_terms": [],
                "evidence_kinds": ["static_fact"],
                "signals": [],
                "transitions": [],
                "integrity": [],
            }
            memory._hybrid_prefilter_entries = [
                {
                    "trajectory_id": "t0",
                    "goal": "goal",
                    "start_url": "https://example.test",
                    "outcome": "outcome",
                    "state_count": 1,
                    "label_metadata": metadata,
                }
            ]
            memory._hybrid_prefilter_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
            embedded_queries: list[str] = []

            def fake_embed(texts, *, is_query):
                self.assertTrue(is_query)
                embedded_queries.extend(texts)
                return np.asarray([[1.0, 0.0]], dtype=np.float32)

            with patch.object(memory, "_ensure_hybrid_prefilter_index"), patch.object(
                memory, "_embed_hybrid_texts", side_effect=fake_embed
            ):
                result = memory._hybrid_prefilter_query(
                    query_text="Which control is visible?",
                    question_type="must-be-ignored",
                    has_image=True,
                )
        self.assertEqual(embedded_queries, ["Which control is visible?"])
        self.assertTrue(result["query_intent"]["has_image"])
        self.assertGreater(result["candidate_trajectories"][0]["label_score"], 0.0)

    def test_premise_score_only_rewards_negative_evidence(self) -> None:
        intent = {
            "terms": [],
            "operations": [],
            "evidence_kinds": [
                "negative_evidence",
                "failure_gotcha",
                "dynamic_transition",
                "no_effect",
            ],
            "has_image": False,
        }
        transition_only = AgentRunbookCV2._label_match_scores(
            intent=intent,
            metadata={
                "entity_terms": [],
                "scopes": [],
                "operations": [],
                "evidence_kinds": ["dynamic_transition"],
            },
        )
        negative = AgentRunbookCV2._label_match_scores(
            intent=intent,
            metadata={
                "entity_terms": [],
                "scopes": [],
                "operations": [],
                "evidence_kinds": ["negative_evidence"],
            },
        )
        self.assertGreater(transition_only["evidence_score"], 0.0)
        self.assertEqual(transition_only["negative_score"], 0.0)
        self.assertGreater(negative["negative_score"], 0.0)

    def test_recommended_spans_skip_malformed_metadata(self) -> None:
        spans = AgentRunbookCV2._recommended_label_spans(
            intent={"evidence_kinds": ["dynamic_transition"]},
            metadata={
                "signals": [None, {"label": "dynamic_transition", "state_indices": [True]}],
                "transitions": [None, {"start_state_index": 2, "end_state_index": 3}],
            },
        )
        self.assertEqual(
            spans,
            [
                {
                    "start_state_index": 2,
                    "end_state_index": 3,
                    "signal": "dynamic_transition",
                    "kind": "direct",
                    "source": "adjacent_states",
                }
            ],
        )

    def test_diversified_selection_deduplicates_and_fills_slots(self) -> None:
        scored = [
            {
                "semantic_score": score,
                "final_score": score,
                "entity_score": 0.0,
                "operation_score": 0.0,
                "evidence_kinds": [kind],
            }
            for score, kind in (
                (1.0, "static_fact"),
                (0.9, "static_fact"),
                (0.8, "negative_evidence"),
                (0.7, "procedure_sequence"),
            )
        ]
        indexes, reasons = AgentRunbookCV2._diversified_label_indexes(
            scored=scored,
            top_k=4,
            premise_sensitive=False,
        )
        self.assertEqual(len(indexes), 4)
        self.assertEqual(len(set(indexes)), 4)
        self.assertEqual(indexes[:2], [0, 1])
        self.assertIn("semantic", reasons[0])

    def test_diversified_bucket_skips_already_selected_rows(self) -> None:
        scored = [
            {
                "semantic_score": 1.0 - index / 100,
                "final_score": 1.0 - index / 100,
                "entity_score": 1.0 if index < 6 else 0.5,
                "operation_score": 0.0,
                "evidence_kinds": ["static_fact"],
            }
            for index in range(10)
        ]
        indexes, reasons = AgentRunbookCV2._diversified_label_indexes(
            scored=scored,
            top_k=10,
            premise_sensitive=False,
        )
        self.assertEqual(indexes[:8], list(range(8)))
        self.assertEqual(len(set(indexes)), 10)
        self.assertEqual(reasons[6], ["entity_or_operation"])
        self.assertEqual(reasons[7], ["entity_or_operation"])

    def test_diversified_output_is_ranked_by_final_score(self) -> None:
        scored = [
            {
                "semantic_score": 1.0 - index / 100,
                "final_score": 1.0 - index / 100,
                "entity_score": 0.0,
                "operation_score": 0.0,
                "evidence_kinds": ["static_fact"],
            }
            for index in range(10)
        ]
        scored[6]["entity_score"] = 1.0
        scored[6]["final_score"] = 1.5
        indexes, reasons = AgentRunbookCV2._diversified_label_indexes(
            scored=scored,
            top_k=7,
            premise_sensitive=False,
        )
        self.assertEqual(indexes[0], 6)
        self.assertEqual(reasons[6], ["entity_or_operation"])

    def test_evidence_slice_windows_use_canonical_positions_and_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True)
            trajectory = {
                "id": "t1",
                "goal": "inspect fields",
                "states": [
                    {
                        "state_index": 99 - index,
                        "url": f"https://example.test/{index}",
                        "action": f"click('{index}')",
                        "text": f"state-{index}",
                    }
                    for index in range(4)
                ],
            }
            windows = memory._build_evidence_slice_windows(
                trajectory=trajectory,
                trajectory_rank=2,
            )
        self.assertEqual(
            [
                (item["center_state_index"], item["start_state_index"], item["end_state_index"])
                for item in windows
            ],
            [(0, 0, 1), (1, 0, 2), (2, 1, 3), (3, 2, 3)],
        )
        self.assertIn("State position: 0", windows[0]["document"])
        self.assertNotIn("State position: 99", windows[0]["document"])

    def test_evidence_slice_document_is_bounded_and_excludes_untrusted_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                slice_max_chars=600,
            )
            trajectory = {
                "id": "t1",
                "goal": "inspect visible field",
                "outcome": "forbidden outcome",
                "answer": "forbidden answer",
                "question_type": "forbidden type",
                "states": [
                    {
                        "state_index": 77,
                        "url": "https://example.test/form",
                        "action": "click('save')",
                        "thoughts": "forbidden thoughts",
                        "screenshot": "forbidden.png",
                        "text": "HEAD" + "x" * 1500 + "TAIL",
                    }
                ],
            }
            first = memory._build_evidence_slice_windows(
                trajectory=trajectory,
                trajectory_rank=1,
            )[0]["document"]
            second = memory._build_evidence_slice_windows(
                trajectory=dict(trajectory),
                trajectory_rank=1,
            )[0]["document"]
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 600)
        self.assertIn("Goal: inspect visible field", first)
        self.assertIn("State position: 0", first)
        self.assertIn("URL: https://example.test/form", first)
        self.assertIn("HEAD", first)
        self.assertIn("TAIL", first)
        self.assertIn("Destination-state action: click('save')", first)
        for forbidden in (
            "forbidden outcome",
            "forbidden answer",
            "forbidden type",
            "forbidden thoughts",
            "forbidden.png",
            "State position: 77",
        ):
            self.assertNotIn(forbidden, first)

    def test_evidence_slice_ranking_is_stable_bounded_and_non_overlapping(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                slice_top_k=3,
                slices_per_trajectory=2,
            )
            for trajectory_id in ("t1", "t2", "outside"):
                path = memory.workspace_dir / "trajectories" / trajectory_id
                path.mkdir(parents=True)
                (path / "trajectory.json").write_text(
                    json.dumps(
                        {
                            "id": trajectory_id,
                            "goal": trajectory_id,
                            "states": [
                                {
                                    "state_index": index,
                                    "url": f"https://example.test/{index}",
                                    "action": None,
                                    "text": f"{trajectory_id}-{index}",
                                }
                                for index in range(7)
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            embedded: list[tuple[list[str], bool]] = []

            def fake_embed(texts, *, is_query):
                embedded.append((list(texts), is_query))
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

            with patch.object(memory, "_embed_hybrid_texts", side_effect=fake_embed):
                slices = memory._rank_evidence_slices(
                    query_text="exact question only",
                    candidates=[{"trajectory_id": "t1"}, {"trajectory_id": "t2"}],
                )
        self.assertEqual(embedded[-1], (["exact question only"], True))
        self.assertFalse(any("outside-" in text for text in embedded[0][0]))
        self.assertEqual(len(slices), 3)
        self.assertEqual(
            [
                (item["trajectory_id"], item["center_state_index"])
                for item in slices
            ],
            [("t1", 0), ("t1", 3), ("t2", 0)],
        )
        by_trajectory: dict[str, list[tuple[int, int]]] = {}
        for item in slices:
            ranges = by_trajectory.setdefault(item["trajectory_id"], [])
            self.assertTrue(
                all(
                    item["start_state_index"] > end
                    or start > item["end_state_index"]
                    for start, end in ranges
                )
            )
            ranges.append((item["start_state_index"], item["end_state_index"]))

    def test_slicing_decorates_semantic_candidates_with_question_only_query(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True, top_k=1)
            self.write_trajectory(memory, "t1", text="visible setting")
            memory._hybrid_prefilter_entries = [
                {
                    "trajectory_id": "t1",
                    "goal": "goal",
                    "start_url": "https://example.test",
                    "outcome": "success",
                    "state_count": 1,
                }
            ]
            memory._hybrid_prefilter_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
            calls: list[tuple[list[str], bool]] = []

            def fake_embed(texts, *, is_query):
                calls.append((list(texts), is_query))
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

            with patch.object(memory, "_ensure_hybrid_prefilter_index"), patch.object(
                memory,
                "_embed_hybrid_texts",
                side_effect=fake_embed,
            ):
                result = memory._hybrid_prefilter_query(
                    query_text="Which setting is visible?",
                    question_type="must-not-enter-slice-query",
                    has_image=True,
                )
        self.assertEqual(result["evidence_slicing"]["status"], "ok")
        self.assertEqual(result["evidence_slices"][0]["trajectory_id"], "t1")
        self.assertEqual(calls[-1], (["Which setting is visible?"], True))
        self.assertNotIn("must-not-enter-slice-query", calls[-1][0][0])
        self.assertIn("navigation targets", memory.prefilter_query_prompt)

    def test_slicing_decorates_label_aware_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                label_aware=True,
                evidence_slicing=True,
                top_k=1,
            )
            self.write_trajectory(memory, "t1", text="visible setting")
            trajectory = memory._load_stored_trajectory("t1")
            self.assertIsNotNone(trajectory)
            memory._hybrid_prefilter_entries = [
                {
                    "trajectory_id": "t1",
                    "goal": "goal",
                    "start_url": "https://example.test",
                    "outcome": "success",
                    "state_count": 1,
                    "label_metadata": memory._trajectory_label_metadata(trajectory),
                }
            ]
            memory._hybrid_prefilter_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
            calls: list[tuple[list[str], bool]] = []

            def fake_embed(texts, *, is_query):
                calls.append((list(texts), is_query))
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

            with patch.object(memory, "_ensure_hybrid_prefilter_index"), patch.object(
                memory,
                "_embed_hybrid_texts",
                side_effect=fake_embed,
            ):
                result = memory._hybrid_prefilter_query(
                    query_text="Which setting is visible?",
                    question_type="must-not-enter-query",
                    has_image=True,
                )
        self.assertEqual(result["mode"], "label_aware_top10")
        self.assertEqual(result["evidence_slicing"]["status"], "ok")
        self.assertEqual(result["evidence_slices"][0]["trajectory_id"], "t1")
        self.assertEqual(
            [call for call in calls if call[1]],
            [
                (["Which setting is visible?"], True),
                (["Which setting is visible?"], True),
            ],
        )
        self.assertNotIn("must-not-enter-query", json.dumps(calls))

    def test_disabled_slicing_does_not_add_hints_or_rank_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            result = {"candidate_trajectories": [{"trajectory_id": "t1"}]}
            with patch.object(memory, "_rank_evidence_slices") as rank:
                decorated = memory._with_evidence_slices(
                    result=result,
                    query_text="question",
                )
        self.assertIs(decorated, result)
        self.assertNotIn("evidence_slicing", decorated)
        self.assertNotIn("evidence_slices", decorated)
        rank.assert_not_called()

    def test_malformed_evidence_state_falls_back_to_trajectory_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True)
            path = memory.workspace_dir / "trajectories" / "t1"
            path.mkdir(parents=True)
            (path / "trajectory.json").write_text(
                json.dumps({"id": "t1", "goal": "goal", "states": ["malformed"]}),
                encoding="utf-8",
            )
            candidates = [{"rank": 1, "trajectory_id": "t1"}]
            result = memory._with_evidence_slices(
                result={"candidate_trajectories": candidates},
                query_text="question",
            )
        self.assertEqual(result["candidate_trajectories"], candidates)
        self.assertEqual(result["evidence_slices"], [])
        self.assertEqual(
            result["evidence_slicing"]["status"],
            "fallback_to_trajectory_candidates",
        )
        self.assertIn("states must be objects", result["evidence_slicing"]["error"])

    def test_evidence_embedding_count_mismatch_falls_back_to_trajectory_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True)
            self.write_trajectory(memory, "t1", text="visible setting")
            client = MagicMock()
            client.embeddings.create.return_value = SimpleNamespace(data=[])
            candidates = [{"rank": 1, "trajectory_id": "t1"}]
            with patch.object(memory, "_get_hybrid_embedding_client", return_value=client):
                result = memory._with_evidence_slices(
                    result={"candidate_trajectories": candidates},
                    query_text="question",
                )
        self.assertEqual(result["candidate_trajectories"], candidates)
        self.assertEqual(result["evidence_slices"], [])
        self.assertEqual(
            result["evidence_slicing"]["status"],
            "fallback_to_trajectory_candidates",
        )
        self.assertIn("embedding count mismatch", result["evidence_slicing"]["error"])

    def test_evidence_embedding_dimension_mismatch_falls_back_to_trajectory_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True)
            self.write_trajectory(memory, "t1", text="visible setting")
            candidates = [{"rank": 1, "trajectory_id": "t1"}]

            def fake_embed(texts, *, is_query):
                width = 3 if is_query else 2
                return np.asarray([[1.0] * width for _ in texts], dtype=np.float32)

            with patch.object(memory, "_embed_hybrid_texts", side_effect=fake_embed):
                result = memory._with_evidence_slices(
                    result={"candidate_trajectories": candidates},
                    query_text="question",
                )
        self.assertEqual(result["candidate_trajectories"], candidates)
        self.assertEqual(result["evidence_slices"], [])
        self.assertEqual(
            result["evidence_slicing"]["status"],
            "fallback_to_trajectory_candidates",
        )
        self.assertIn("dimensions do not match", result["evidence_slicing"]["error"])

    def test_slicing_failure_retains_trajectory_candidates_and_redacts_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True, top_k=1)
            self.write_trajectory(memory, "t1", text="visible setting")
            memory._hybrid_prefilter_entries = [
                {
                    "trajectory_id": "t1",
                    "goal": "goal",
                    "start_url": "https://example.test",
                    "outcome": "success",
                    "state_count": 1,
                }
            ]
            memory._hybrid_prefilter_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
            secret = "slice-secret-never-persist"
            calls = 0

            def fake_embed(texts, *, is_query):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return np.asarray([[1.0, 0.0]], dtype=np.float32)
                raise RuntimeError(f"slice embedding failed with {secret}")

            with patch.dict(os.environ, {"EMBEDDING_API_KEYS": secret}, clear=False), patch.object(
                memory,
                "_ensure_hybrid_prefilter_index",
            ), patch.object(memory, "_embed_hybrid_texts", side_effect=fake_embed):
                result = memory._hybrid_prefilter_query(
                    query_text="question",
                    question_type=None,
                    has_image=False,
                )
        self.assertEqual(result["candidate_trajectories"][0]["trajectory_id"], "t1")
        self.assertEqual(
            result["evidence_slicing"]["status"],
            "fallback_to_trajectory_candidates",
        )
        self.assertEqual(result["evidence_slices"], [])
        self.assertNotIn(secret, json.dumps(result))
        self.assertIn("[REDACTED]", result["evidence_slicing"]["error"])

    def test_reader_packet_requires_evidence_slicing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "requires hybrid_prefilter_params.evidence_slicing"):
                self.make_memory(Path(temp), reader_packet=True)

    def test_reader_packet_renders_ordered_allowlisted_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
                packet_max_item_chars=1200,
            )
            path = memory.workspace_dir / "trajectories" / "t1"
            path.mkdir(parents=True)
            (path / "trajectory.json").write_text(
                json.dumps(
                    {
                        "id": "t1",
                        "goal": "Inspect assignment",
                        "outcome": "FORBIDDEN OUTCOME",
                        "answer": "FORBIDDEN ANSWER",
                        "question_type": "FORBIDDEN TYPE",
                        "actions": ["FORBIDDEN FULL HISTORY"],
                        "states": [
                            {
                                "state_index": 77,
                                "url": "https://example.test/form",
                                "action": "click('save')",
                                "thoughts": "FORBIDDEN THOUGHT",
                                "screenshot": "FORBIDDEN.png",
                                "text": "before observation",
                            },
                            {
                                "state_index": 42,
                                "url": "https://example.test/form",
                                "action": "click('later')",
                                "text": "after observation",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            slices = [
                {
                    "rank": 1,
                    "trajectory_id": "t1",
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 1,
                    "score": 0.8123454,
                }
            ]
            first = memory._build_reader_evidence_packet(
                query_text="Which observation is recorded?",
                evidence_slices=slices,
            )
            second = memory._build_reader_evidence_packet(
                query_text="Which observation is recorded?",
                evidence_slices=slices,
            )
        self.assertEqual(first, second)
        context, spans, diagnostics = first
        self.assertEqual(len(context), 2)
        protocol = context[0]["value"]
        self.assertIn("SUPPORTED, CONTRADICTED, or INSUFFICIENT", protocol)
        self.assertIn("output exactly \\boxed{UNKNOWN}", protocol)
        self.assertIn("explain that contradiction inside \\boxed{...}", protocol)
        rendered = context[1]["value"]
        self.assertLessEqual(len(rendered), 1200)
        self.assertLess(
            rendered.index("Observation at state position 0"),
            rendered.index("Action taken after observing state 0, toward state 1"),
        )
        self.assertLess(
            rendered.index("Action taken after observing state 0, toward state 1"),
            rendered.index("Observation at state position 1"),
        )
        self.assertNotIn("toward state 2", rendered)
        self.assertNotIn("click('later')", rendered)
        self.assertIn("Canonical state positions: 0-1", rendered)
        self.assertNotIn("Recorded task goal", rendered)
        self.assertNotIn("Inspect assignment", rendered)
        self.assertIn("before observation", rendered)
        self.assertIn("after observation", rendered)
        self.assertIn("click('save')", rendered)
        self.assertNotIn("state position 77", rendered)
        for forbidden in (
            "FORBIDDEN OUTCOME",
            "FORBIDDEN ANSWER",
            "FORBIDDEN TYPE",
            "FORBIDDEN FULL HISTORY",
            "FORBIDDEN THOUGHT",
            "FORBIDDEN.png",
        ):
            self.assertNotIn(forbidden, rendered)
        self.assertEqual(spans[0]["trajectory_id"], "t1")
        self.assertEqual(diagnostics["status"], "used")

    def test_reader_packet_output_and_gate_ignore_nonquestion_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="[field] textbox 'Visible setting'")
            slices = [
                {
                    "rank": 1,
                    "trajectory_id": "t1",
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 0,
                    "score": 1.0,
                }
            ]
            first = memory._build_reader_evidence_packet(
                query_text="Which visible setting is shown?",
                evidence_slices=slices,
            )
            memory.question_by_id["q1"] = {
                "id": "changed-id",
                "question": "Which visible setting is shown?",
                "question_type": "changed-type",
                "answer": "changed-answer",
            }
            second = memory._build_reader_evidence_packet(
                query_text="Which visible setting is shown?",
                evidence_slices=slices,
            )
        self.assertEqual(first, second)
        serialized = json.dumps(first)
        self.assertNotIn("goal t1", serialized)
        self.assertNotIn("changed-answer", serialized)
        self.assertTrue(first[2]["coverage"]["passed"])

    def test_reader_packet_budget_keeps_complete_ranked_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
                packet_max_items=1,
                packet_max_item_chars=700,
                packet_max_total_chars=2000,
            )
            for trajectory_id in ("t1", "t2"):
                self.write_trajectory(memory, trajectory_id, text="x" * 1000)
            slices = [
                {
                    "rank": rank,
                    "trajectory_id": trajectory_id,
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 0,
                    "score": 1.0 / rank,
                }
                for rank, trajectory_id in enumerate(("t1", "t2"), start=1)
            ]
            context, spans, diagnostics = memory._build_reader_evidence_packet(
                query_text="unmatched query",
                evidence_slices=slices,
            )
        self.assertEqual(len(context), 2)
        self.assertEqual([span["trajectory_id"] for span in spans], ["t1"])
        self.assertEqual(diagnostics["evidence_item_count"], 1)
        self.assertLessEqual(diagnostics["total_chars"], 1400)

    def test_reader_packet_saturated_single_state_respects_item_budget(self) -> None:
        max_item_chars = 700
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
                packet_max_item_chars=max_item_chars,
            )
            rendered = memory._render_reader_evidence_item(
                query_text="Which visible setting is shown?",
                evidence_slice={
                    "rank": 1,
                    "trajectory_id": "t1",
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 0,
                    "score": 1.0,
                },
                trajectory={
                    "id": "t1",
                    "states": [
                        {
                            "url": "https://example.test/settings",
                            "text": "[field] textbox 'Visible setting " + "x" * 3000,
                        }
                    ],
                },
            )
        self.assertEqual(len(rendered), max_item_chars)
        self.assertIn("Observation at state position 0", rendered)

    def test_reader_packet_saturated_multi_state_respects_item_budget(self) -> None:
        max_item_chars = 1400
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
                packet_max_item_chars=max_item_chars,
            )
            rendered = memory._render_reader_evidence_item(
                query_text="How does the visible setting change?",
                evidence_slice={
                    "rank": 1,
                    "trajectory_id": "t1",
                    "center_state_index": 1,
                    "start_state_index": 0,
                    "end_state_index": 2,
                    "score": 1.0,
                },
                trajectory={
                    "id": "t1",
                    "states": [
                        {
                            "url": "https://example.test/settings",
                            "action": "click('setting-0', " + "x" * 3000 + ")",
                            "text": (
                                "[setting-0] textbox 'Visible setting before " + "x" * 3000
                            ),
                        },
                        {
                            "url": "https://example.test/settings",
                            "action": "click('setting-1', " + "y" * 3000 + ")",
                            "text": (
                                "[setting-1] textbox 'Visible setting during " + "y" * 3000
                            ),
                        },
                        {
                            "url": "https://example.test/settings",
                            "text": "[setting-2] textbox 'Visible setting after " + "z" * 3000,
                        },
                    ],
                },
            )
        self.assertEqual(len(rendered), max_item_chars)
        block_headers = [
            "Observation at state position 0",
            "Action taken after observing state 0, toward state 1",
            "Observation at state position 1",
            "Action taken after observing state 1, toward state 2",
            "Observation at state position 2",
        ]
        header_positions = [rendered.index(header) for header in block_headers]
        self.assertEqual(header_positions, sorted(header_positions))

    def test_reader_packet_total_budget_with_saturated_item(self) -> None:
        max_item_chars = 700
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
                packet_max_items=2,
                packet_max_item_chars=max_item_chars,
            )
            for trajectory_id in ("t1", "t2"):
                self.write_trajectory(
                    memory,
                    trajectory_id,
                    text="[field] textbox 'Visible setting " + "x" * 3000,
                )
            slices = [
                {
                    "rank": rank,
                    "trajectory_id": trajectory_id,
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 0,
                    "score": 1.0 / rank,
                }
                for rank, trajectory_id in enumerate(("t1", "t2"), start=1)
            ]
            first_item = memory._render_reader_evidence_item(
                query_text="Which visible setting is shown?",
                evidence_slice=slices[0],
                trajectory=memory._load_stored_trajectory("t1"),
            )
            one_item_context, _spans, _diagnostics = memory._build_reader_evidence_packet(
                query_text="Which visible setting is shown?",
                evidence_slices=slices[:1],
            )
            protocol_chars = len(one_item_context[0]["value"])
            memory.reader_evidence_packet_max_total_chars = protocol_chars + len(first_item)
            context, spans, diagnostics = memory._build_reader_evidence_packet(
                query_text="Which visible setting is shown?",
                evidence_slices=slices,
            )
        self.assertEqual(len(first_item), max_item_chars)
        self.assertEqual([span["trajectory_id"] for span in spans], ["t1"])
        self.assertEqual(len(context), 2)
        self.assertTrue(all(len(item["value"]) <= max_item_chars for item in context[1:]))
        self.assertEqual(
            diagnostics["total_chars"],
            sum(len(item["value"]) for item in context),
        )
        self.assertEqual(diagnostics["total_chars"], diagnostics["max_total_chars"])

    def test_direct_reader_packet_bypasses_agent_and_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="visible setting")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            hints_result = {
                "enabled": True,
                "status": "ok",
                "candidate_trajectories": [{"rank": 1, "trajectory_id": "t1"}],
                "evidence_slicing": {"status": "ok"},
                "evidence_slices": [
                    {
                        "rank": 1,
                        "trajectory_id": "t1",
                        "center_state_index": 0,
                        "start_state_index": 0,
                        "end_state_index": 0,
                        "score": 1.0,
                    }
                ],
            }
            with patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ) as prefilter, patch.object(memory, "_execute_prepared_attempt") as execute:
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "must-not-enter-routing"},
                    query_text="Which visible setting is shown?",
                    query_image=None,
                )
            summary = json.loads(
                (memory.query_trace_dir / "q1" / "attempt_001" / "summary.json").read_text()
            )
            trajectories_path = (
                memory.query_trace_dir / "q1" / "attempt_001" / "sandbox" / "trajectories"
            )
            trajectories_link_exists = trajectories_path.is_symlink()
            metadata = memory.post_query_hook(
                query="question",
                query_image=None,
                memory_context=result["memory_context"],
            )
        execute.assert_not_called()
        prefilter.assert_called_once_with(
            query_text="Which visible setting is shown?",
            question_type=None,
            has_image=False,
        )
        self.assertTrue(result["success"])
        self.assertEqual(summary["status_after"], "finished")
        self.assertEqual(summary["retrieval_route"], "direct_evidence_packet")
        self.assertFalse(summary["retrieval_agent_invoked"])
        self.assertEqual(summary["selected_source_spans"][0]["trajectory_id"], "t1")
        self.assertNotIn("trajectory_spans_valid", summary)
        self.assertTrue(trajectories_link_exists)
        self.assertEqual(metadata["retrieval_route"], "direct_evidence_packet")
        self.assertTrue(summary["reader_evidence_packet"]["coverage"]["passed"])

    def test_semantically_inadequate_packet_falls_through_to_agent(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="unrelated dashboard notification")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            hints_result = {
                "enabled": True,
                "status": "ok",
                "candidate_trajectories": [{"rank": 1, "trajectory_id": "t1"}],
                "evidence_slicing": {"status": "ok"},
                "evidence_slices": [
                    {
                        "rank": 1,
                        "trajectory_id": "t1",
                        "center_state_index": 0,
                        "start_state_index": 0,
                        "end_state_index": 0,
                        "score": 1.0,
                    }
                ],
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"agent fallback","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            with patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ), patch.object(
                memory, "_execute_prepared_attempt", side_effect=fake_execute
            ) as execute:
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={
                        "question_type": "must-not-enter-routing",
                        "answer": "must-not-enter-routing",
                    },
                    query_text="Which assignment policy is visible?",
                    query_image=None,
                )
            summary = json.loads(
                (memory.query_trace_dir / "q1" / "attempt_001" / "summary.json").read_text()
            )
        self.assertTrue(result["success"])
        execute.assert_called_once()
        packet = summary["reader_evidence_packet"]
        self.assertEqual(summary["retrieval_route"], "agent")
        self.assertEqual(packet["reason"], "insufficient_evidence_coverage")
        self.assertFalse(packet["coverage"]["passed"])
        self.assertIn("insufficient_observed_term_coverage", packet["coverage"]["reasons"])

    def test_complete_list_supports_absence_but_partial_excerpt_does_not(self) -> None:
        complete = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="What additional model appears besides Alpha?",
            source_spans=[
                {
                    "matched_terms": ["alpha", "model", "appears"],
                    "completeness_signals": ["2 suggestions"],
                    "negative_signals": [],
                    "bounded_absence_with_term": True,
                    "observed_operations": [],
                    "anchored_operations": [],
                    "scopes": ["example.test/models"],
                    "coherent_scope_groups": [["example.test/models", "RootWebArea 'Models'"]],
                }
            ],
        )
        partial = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="What additional model appears besides Alpha?",
            source_spans=[
                {
                    "matched_terms": ["alpha", "model", "appears"],
                    "completeness_signals": [],
                    "negative_signals": [],
                    "bounded_absence_with_term": False,
                    "observed_operations": [],
                    "anchored_operations": [],
                    "scopes": ["example.test/models"],
                    "coherent_scope_groups": [["example.test/models", "RootWebArea 'Models'"]],
                }
            ],
        )
        self.assertTrue(complete["passed"])
        self.assertFalse(partial["passed"])
        self.assertIn("missing_bounded_absence_evidence", partial["reasons"])

        generic_negative = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="What additional model appears besides Alpha?",
            source_spans=[
                {
                    "matched_terms": ["alpha", "model", "appears"],
                    "completeness_signals": [],
                    "negative_signals": ["disabled", "cannot"],
                    "bounded_absence_with_term": False,
                    "coherent_scope_groups": [["example.test/models", "RootWebArea 'Models'"]],
                }
            ],
        )
        self.assertFalse(generic_negative["passed"])
        self.assertIn("missing_bounded_absence_evidence", generic_negative["reasons"])

    def test_static_comparison_requires_a_complete_comparison_certificate(self) -> None:
        coverage = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text=(
                "Compare Change Request vs Incident. Which mandatory field appears "
                "in Change Request but not in Incident?"
            ),
            source_spans=[
                {
                    "matched_terms": ["change", "request", "incident", "mandatory"],
                    "completeness_signals": ["No results to display"],
                    "negative_signals": ["no result", "disabled"],
                    "bounded_absence_with_term": True,
                    "coherent_scope_groups": [
                        ["example.test/change", "RootWebArea 'Change Request'"]
                    ],
                },
                {
                    "matched_terms": ["incident"],
                    "completeness_signals": ["No results to display"],
                    "negative_signals": ["no result"],
                    "bounded_absence_with_term": True,
                    "coherent_scope_groups": [
                        ["example.test/incident", "RootWebArea 'Incident'"]
                    ],
                },
            ],
        )
        self.assertTrue(coverage["requires_bounded_absence"])
        self.assertFalse(coverage["passed"])
        self.assertIn(
            "missing_complete_static_comparison_evidence",
            coverage["reasons"],
        )

    def test_packet_intent_does_not_treat_appearance_or_change_request_as_actions(self) -> None:
        appearance = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="What additional model appears besides Alpha?",
            source_spans=[
                {
                    "matched_terms": ["alpha", "model"],
                    "completeness_signals": ["2 suggestions"],
                    "bounded_absence_with_term": True,
                    "coherent_scope_groups": [["example.test/models", "RootWebArea 'Models'"]],
                }
            ],
        )
        change_request = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="Which change request number is shown?",
            source_spans=[
                {
                    "matched_terms": ["change", "request"],
                    "coherent_scope_groups": [["example.test/change", "RootWebArea 'Change request'"]],
                }
            ],
        )
        self.assertFalse(appearance["requires_transition"])
        self.assertTrue(appearance["passed"])
        self.assertEqual(change_request["requested_operations"], [])
        self.assertTrue(change_request["passed"])

    def test_packet_rejects_cross_widget_scope_and_unrelated_action(self) -> None:
        cross_widget = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="Which assignment policy is shown?",
            source_spans=[
                {
                    "rank": 1,
                    "matched_terms": ["assignment", "policy"],
                    "coherent_scope_groups": [
                        ["example.test/form", "RootWebArea 'Assignment form'"],
                        ["example.test/filter", "RootWebArea 'Filter builder'"],
                    ],
                    "states": [
                        {
                            "matched_terms": ["assignment"],
                            "scope": "example.test/form",
                            "root": "RootWebArea 'Assignment form'",
                        },
                        {
                            "matched_terms": ["policy"],
                            "scope": "example.test/filter",
                            "root": "RootWebArea 'Filter builder'",
                        },
                    ],
                }
            ],
        )
        unrelated_action = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="How do I update the assignment policy?",
            source_spans=[
                {
                    "rank": 1,
                    "matched_terms": ["assignment", "policy"],
                    "anchored_operations": ["click"],
                    "observed_operations": ["click"],
                    "contiguous_action_count": 2,
                    "coherent_scope_groups": [
                        ["example.test/form", "RootWebArea 'Assignment form'"]
                    ],
                }
            ],
        )
        self.assertFalse(cross_widget["passed"])
        self.assertIn("ambiguous_page_or_widget_scope", cross_widget["reasons"])
        self.assertFalse(unrelated_action["passed"])
        self.assertIn("requested_operation_not_observed", unrelated_action["reasons"])

    def test_procedure_requires_two_contiguous_relevant_actions(self) -> None:
        terminal_only = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="How do I save the assignment policy?",
            source_spans=[
                {
                    "matched_terms": ["assignment", "policy"],
                    "anchored_operations": ["save"],
                    "observed_operations": ["save"],
                    "contiguous_action_count": 1,
                    "terminal_signal": True,
                    "coherent_scope_groups": [
                        ["example.test/form", "RootWebArea 'Assignment form'"]
                    ],
                }
            ],
        )
        contiguous = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="How do I save the assignment policy?",
            source_spans=[
                {
                    "matched_terms": ["assignment", "policy"],
                    "anchored_operations": ["save"],
                    "observed_operations": ["save"],
                    "contiguous_action_count": 2,
                    "terminal_signal": False,
                    "coherent_scope_groups": [
                        ["example.test/form", "RootWebArea 'Assignment form'"]
                    ],
                }
            ],
        )
        self.assertFalse(terminal_only["passed"])
        self.assertIn("missing_contiguous_procedure_evidence", terminal_only["reasons"])
        self.assertTrue(contiguous["passed"])

    def test_transition_requires_relevant_before_action_after_evidence(self) -> None:
        incomplete = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="What changed after updating the assignment policy?",
            source_spans=[
                {
                    "matched_terms": ["assignment", "policy"],
                    "observed_operations": ["edit"],
                    "anchored_operations": ["edit"],
                    "relevant_transition_count": 0,
                    "transition_count": 1,
                    "coherent_scope_groups": [
                        ["example.test/form", "RootWebArea 'Assignment form'"]
                    ],
                }
            ],
        )
        complete = AgentRunbookCV2._packet_coverage_diagnostics(
            query_text="What changed after updating the assignment policy?",
            source_spans=[
                {
                    "matched_terms": ["assignment", "policy"],
                    "observed_operations": ["edit"],
                    "anchored_operations": ["edit"],
                    "relevant_transition_count": 1,
                    "transition_count": 1,
                    "coherent_scope_groups": [
                        ["example.test/form", "RootWebArea 'Assignment form'"]
                    ],
                }
            ],
        )
        self.assertFalse(incomplete["passed"])
        self.assertIn(
            "missing_relevant_before_action_after_transition",
            incomplete["reasons"],
        )
        self.assertTrue(complete["passed"])

    def test_query_focused_excerpt_keeps_middle_match_and_omits_noise(self) -> None:
        lines = [f"[n{index}] generic 'navigation noise {index}'" for index in range(120)]
        lines[60] = "    [target] textbox 'Assignment policy' value='Balanced'"
        text = "\n".join(lines)
        first = AgentRunbookCV2._packet_observation_excerpt(
            text=text,
            query_terms={"assignment", "policy"},
            action_object_ids={"target"},
            max_chars=500,
        )
        second = AgentRunbookCV2._packet_observation_excerpt(
            text=text,
            query_terms={"assignment", "policy"},
            action_object_ids={"target"},
            max_chars=500,
        )
        self.assertEqual(first, second)
        excerpt, diagnostics = first
        self.assertIn("Assignment policy", excerpt)
        self.assertLessEqual(len(excerpt), 500)
        self.assertNotIn("navigation noise 119", excerpt)
        self.assertEqual(diagnostics["matched_terms"], ["assignment", "policy"])
        self.assertGreater(diagnostics["omitted_line_count"], 0)

    def test_transition_with_matching_action_target_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            trajectory = {
                "id": "t1",
                "states": [
                    {
                        "state_index": 0,
                        "url": "https://example.test/form",
                        "action": "fill('policy', 'Strict')",
                        "text": "\n".join(
                            (
                                "RootWebArea 'Assignment form'",
                                "[policy] textbox 'Assignment policy' value='Balanced'",
                            )
                        ),
                    },
                    {
                        "state_index": 1,
                        "url": "https://example.test/form",
                        "action": "noop()",
                        "text": "\n".join(
                            (
                                "RootWebArea 'Assignment form'",
                                "[policy] textbox 'Assignment policy' value='Strict'",
                            )
                        ),
                    },
                ],
            }
            _rendered, diagnostics = memory._reader_evidence_item_parts(
                query_text="What changed after updating the assignment policy?",
                evidence_slice={
                    "rank": 1,
                    "trajectory_id": "t1",
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 1,
                    "score": 1.0,
                },
                trajectory=trajectory,
            )
        self.assertIn("type", diagnostics["anchored_operations"])
        self.assertEqual(diagnostics["relevant_transition_count"], 1)

    def test_action_must_target_query_matching_control(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            trajectory = {
                "id": "t1",
                "states": [
                    {
                        "state_index": 0,
                        "url": "https://example.test/form",
                        "action": "fill('unrelated', 'updated')",
                        "text": "\n".join(
                            (
                                "RootWebArea 'Assignment form'",
                                "[policy] textbox 'Assignment policy' value='Balanced'",
                                "[unrelated] textbox 'Description' value=''",
                            )
                        ),
                    },
                    {
                        "state_index": 1,
                        "url": "https://example.test/form",
                        "action": "noop()",
                        "text": "\n".join(
                            (
                                "RootWebArea 'Assignment form'",
                                "[policy] textbox 'Assignment policy' value='Balanced'",
                                "[unrelated] textbox 'Description' value='updated'",
                            )
                        ),
                    },
                ],
            }
            _rendered, diagnostics = memory._reader_evidence_item_parts(
                query_text="What changed after updating the assignment policy?",
                evidence_slice={
                    "rank": 1,
                    "trajectory_id": "t1",
                    "center_state_index": 0,
                    "start_state_index": 0,
                    "end_state_index": 1,
                    "score": 1.0,
                },
                trajectory=trajectory,
            )
        self.assertNotIn("edit", diagnostics["anchored_operations"])
        self.assertEqual(diagnostics["relevant_transition_count"], 0)

    def test_direct_reader_packet_routing_uses_question_text_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="visible setting")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            question_image = Path(temp) / "question.png"
            question_image.write_bytes(b"not-a-real-image-needed-for-copy")
            hints_result = {
                "enabled": True,
                "status": "ok",
                "evidence_slicing": {"status": "ok"},
                "evidence_slices": [
                    {
                        "rank": 1,
                        "trajectory_id": "t1",
                        "center_state_index": 0,
                        "start_state_index": 0,
                        "end_state_index": 0,
                        "score": 1.0,
                    }
                ],
            }
            with patch(
                "memory_modules.codex.copy_question_image",
                return_value="question_image.png",
            ), patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ) as prefilter:
                memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "must-not-enter-routing"},
                    query_text="Which visible setting is shown?",
                    query_image=str(question_image),
                )
        prefilter.assert_called_once_with(
            query_text="Which visible setting is shown?",
            question_type=None,
            has_image=False,
        )

    def test_invalid_reader_packet_falls_through_to_agent_in_same_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="visible setting")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            hints_result = {
                "enabled": True,
                "status": "ok",
                "candidate_trajectories": [{"rank": 1, "trajectory_id": "t1"}],
                "evidence_slicing": {"status": "ok"},
                "evidence_slices": [
                    {
                        "rank": 1,
                        "trajectory_id": "t1",
                        "center_state_index": 99,
                        "start_state_index": 99,
                        "end_state_index": 99,
                        "score": 1.0,
                    }
                ],
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            with patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ), patch.object(
                memory, "_execute_prepared_attempt", side_effect=fake_execute
            ) as execute:
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "direct"},
                    query_text="question",
                    query_image=None,
                )
            summary = json.loads(
                (memory.query_trace_dir / "q1" / "attempt_001" / "summary.json").read_text()
            )
        self.assertTrue(result["success"])
        execute.assert_called_once()
        self.assertEqual(summary["retrieval_route"], "agent")
        self.assertTrue(summary["retrieval_agent_invoked"])
        self.assertEqual(
            summary["reader_evidence_packet"]["reason"],
            "packet_validation_error",
        )
        self.assertEqual(summary["reader_evidence_packet"]["status"], "fallback_to_agent")
        metadata = memory.post_query_hook(
            query="question",
            query_image=None,
            memory_context=result["memory_context"],
        )
        self.assertEqual(metadata["retrieval_route"], "agent")
        self.assertTrue(metadata["retrieval_agent_invoked"])

    def test_reader_packet_failure_redacts_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="visible setting")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            hints_result = {
                "enabled": True,
                "status": "ok",
                "evidence_slicing": {"status": "ok"},
                "evidence_slices": [{"rank": 1}],
            }
            secret = "packet-secret-never-persist"

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            with patch.dict(os.environ, {"EMBEDDING_API_KEYS": secret}, clear=False), patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ), patch.object(
                memory,
                "_build_reader_evidence_packet",
                side_effect=RuntimeError(f"packet failed with {secret}"),
            ), patch.object(memory, "_execute_prepared_attempt", side_effect=fake_execute):
                memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "direct"},
                    query_text="question",
                    query_image=None,
                )
            summary = json.loads(
                (memory.query_trace_dir / "q1" / "attempt_001" / "summary.json").read_text()
            )
        self.assertNotIn(secret, json.dumps(summary["reader_evidence_packet"]))
        self.assertIn("[REDACTED]", summary["reader_evidence_packet"]["error"])

    def test_reader_packet_rejects_malformed_states_and_trajectory_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            base_slice = {
                "rank": 1,
                "trajectory_id": "t1",
                "center_state_index": 0,
                "start_state_index": 0,
                "end_state_index": 0,
                "score": 1.0,
            }
            with self.assertRaisesRegex(RuntimeError, "id mismatch"):
                memory._render_reader_evidence_item(
                    query_text="question",
                    evidence_slice=base_slice,
                    trajectory={"id": "other", "states": [{}]},
                )
            with self.assertRaisesRegex(RuntimeError, "states must be objects"):
                memory._render_reader_evidence_item(
                    query_text="question",
                    evidence_slice=base_slice,
                    trajectory={"id": "t1", "states": ["malformed"]},
                )

    def test_reader_packet_requires_one_complete_item_within_total_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
                packet_max_item_chars=700,
                packet_max_total_chars=500,
            )
            self.write_trajectory(memory, "t1", text="x" * 1000)
            with self.assertRaisesRegex(RuntimeError, "total budget cannot fit"):
                memory._build_reader_evidence_packet(
                    query_text="question",
                    evidence_slices=[
                        {
                            "rank": 1,
                            "trajectory_id": "t1",
                            "center_state_index": 0,
                            "start_state_index": 0,
                            "end_state_index": 0,
                            "score": 1.0,
                        }
                    ]
                )

    def test_reader_packet_prefilter_slice_and_empty_failures_use_agent(self) -> None:
        cases = (
            (
                "prefilter",
                {"enabled": True, "status": "fallback_to_agent_only"},
                "prefilter_failed",
            ),
            (
                "slicing",
                {
                    "enabled": True,
                    "status": "ok",
                    "evidence_slicing": {"status": "fallback_to_trajectory_candidates"},
                    "evidence_slices": [],
                },
                "slicing_failed",
            ),
            (
                "empty",
                {
                    "enabled": True,
                    "status": "ok",
                    "evidence_slicing": {"status": "ok"},
                    "evidence_slices": [],
                },
                "empty_evidence_slices",
            ),
        )
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            self.write_trajectory(memory, "t1", text="visible setting")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            for question_id, hints_result, expected_reason in cases:
                with self.subTest(question_id=question_id), patch.object(
                    memory, "_ensure_trajectory_summary", return_value=summary_result
                ), patch.object(
                    memory, "_hybrid_prefilter_query", return_value=hints_result
                ), patch.object(
                    memory, "_execute_prepared_attempt", side_effect=fake_execute
                ) as execute:
                    result = memory._run_query_attempt(
                        question_id=question_id,
                        question_item={"question_type": "direct"},
                        query_text="question",
                        query_image=None,
                    )
                summary = json.loads(
                    (
                        memory.query_trace_dir
                        / question_id
                        / "attempt_001"
                        / "summary.json"
                    ).read_text()
                )
                self.assertTrue(result["success"])
                execute.assert_called_once()
                self.assertEqual(summary["reader_evidence_packet"]["reason"], expected_reason)
                self.assertTrue(
                    (
                        Path(temp)
                        / "traces"
                        / question_id
                        / "attempt_001"
                        / "sandbox"
                        / "trajectories"
                    ).is_symlink()
                )

    def test_reader_packet_metadata_survives_retry_and_is_cleared_per_query(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            memory._set_reader_evidence_packet_metadata({"marker": "stale"})
            attempts = [
                {
                    "success": False,
                    "status": "attempt_timeout",
                    "detail": "retry",
                    "memory_context": [],
                },
                {
                    "success": True,
                    "status": "finished",
                    "detail": None,
                    "memory_context": [{"type": "text", "value": "evidence"}],
                },
            ]

            def fake_attempt(**_kwargs):
                memory._clear_reader_evidence_packet_metadata()
                result = attempts.pop(0)
                if result["success"]:
                    memory._set_reader_evidence_packet_metadata({"marker": "fresh"})
                return result

            memory.set_query_context(
                question_id="q1",
                question_type="direct",
                question_item={"question": "question", "question_type": "direct"},
            )
            try:
                with patch.object(memory, "_run_query_attempt", side_effect=fake_attempt):
                    context = memory.query("question")
                metadata = memory.post_query_hook(
                    query="question",
                    query_image=None,
                    memory_context=context,
                )
            finally:
                memory.clear_query_context()
        self.assertEqual(metadata, {"marker": "fresh"})

    def test_reader_packet_metadata_is_thread_local_and_consumed_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(
                Path(temp),
                evidence_slicing=True,
                reader_packet=True,
            )
            barrier = threading.Barrier(2)

            def round_trip(marker: str):
                memory._set_reader_evidence_packet_metadata({"marker": marker})
                barrier.wait()
                first = memory.post_query_hook(
                    query="question",
                    query_image=None,
                    memory_context=[],
                )
                second = memory.post_query_hook(
                    query="question",
                    query_image=None,
                    memory_context=[],
                )
                return first, second

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(round_trip, ("one", "two")))
        self.assertEqual([item[0]["marker"] for item in results], ["one", "two"])
        self.assertEqual([item[1] for item in results], [None, None])

    def test_disabled_reader_packet_uses_agent_and_omits_packet_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp), evidence_slicing=True)
            self.write_trajectory(memory, "t1", text="visible setting")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            hints_result = {
                "enabled": True,
                "status": "ok",
                "evidence_slicing": {"status": "ok"},
                "evidence_slices": [],
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            with patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ), patch.object(
                memory, "_build_reader_evidence_packet"
            ) as build_packet, patch.object(
                memory, "_execute_prepared_attempt", side_effect=fake_execute
            ) as execute:
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "direct"},
                    query_text="question",
                    query_image=None,
                )
        self.assertTrue(result["success"])
        build_packet.assert_not_called()
        execute.assert_called_once()
        self.assertNotIn(
            "reader_evidence_packet_params",
            memory.memory_config["memory_params"],
        )

    def test_embedding_response_rows_are_reordered_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            response = SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 4.0]),
                    SimpleNamespace(index=0, embedding=[3.0, 0.0]),
                ]
            )
            client = MagicMock()
            client.embeddings.create.return_value = response
            with patch.object(memory, "_get_hybrid_embedding_client", return_value=client):
                vectors = memory._embed_hybrid_texts(["first", "second"], is_query=False)
        np.testing.assert_allclose(vectors, np.asarray([[1.0, 0.0], [0.0, 1.0]]))

    def test_concurrent_queries_build_one_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            self.write_trajectory(memory, "t1", text="settings")
            calls = 0
            calls_lock = threading.Lock()

            def fake_embed(texts, *, is_query):
                nonlocal calls
                if not is_query:
                    with calls_lock:
                        calls += 1
                    time.sleep(0.05)
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

            with patch.object(memory, "_embed_hybrid_texts", side_effect=fake_embed):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(
                        pool.map(
                            lambda _: memory._hybrid_prefilter_query(
                                query_text="settings", question_type="direct", has_image=False
                            ),
                            range(2),
                        )
                    )
        self.assertEqual(calls, 1)
        self.assertTrue(all(result["candidate_trajectories"] for result in results))

    def test_embedding_client_uses_named_rotating_pool(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            fake_http_client = object()
            with patch(
                "memory_modules.agentrunbook_c_v2.make_sync_http_client",
                return_value=fake_http_client,
            ) as make_http, patch("memory_modules.agentrunbook_c_v2.OpenAI") as openai:
                first = memory._get_hybrid_embedding_client()
                second = memory._get_hybrid_embedding_client()
        self.assertIs(first, second)
        make_http.assert_called_once()
        self.assertEqual(make_http.call_args.kwargs["keys_env"], "EMBEDDING_API_KEYS")
        self.assertEqual(make_http.call_args.kwargs["single_env"], "EMBEDDING_API_KEY")
        self.assertEqual(openai.call_args.kwargs["api_key"], "credential-pool-managed")
        self.assertEqual(openai.call_args.kwargs["http_client"], fake_http_client)

    def test_attempt_writes_successful_hints(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            self.write_trajectory(memory, "t1", text="settings")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }
            hints_result = {
                "enabled": True,
                "status": "ok",
                "embedding_model": "userprofile_gotchas",
                "top_k": 1,
                "max_trajectory_chars": 16000,
                "batch_size": 8,
                "candidate_trajectories": [{"rank": 1, "trajectory_id": "t1", "score": 1.0}],
                "instructions": ["verify"],
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            with patch.object(memory, "_ensure_trajectory_summary", return_value=summary_result), patch.object(
                memory, "_hybrid_prefilter_query", return_value=hints_result
            ), patch.object(memory, "_execute_prepared_attempt", side_effect=fake_execute):
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "direct"},
                    query_text="question",
                    query_image=None,
                )
            attempt = memory.query_trace_dir / "q1" / "attempt_001"
            hints = json.loads((attempt / "sandbox" / "retrieval_hints.json").read_text())
            summary = json.loads((attempt / "summary.json").read_text())
        self.assertTrue(result["success"])
        self.assertEqual(hints, hints_result)
        self.assertEqual(summary["hybrid_prefilter"], hints_result)

    def test_disabled_attempt_does_not_write_hints(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            memory.hybrid_prefilter_enabled = False
            self.write_trajectory(memory, "t1", text="settings")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            with patch.object(memory, "_ensure_trajectory_summary", return_value=summary_result), patch.object(
                memory, "_execute_prepared_attempt", side_effect=fake_execute
            ):
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "direct"},
                    query_text="question",
                    query_image=None,
                )
            attempt = memory.query_trace_dir / "q1" / "attempt_001"
            summary = json.loads((attempt / "summary.json").read_text())
            hints_exists = (attempt / "sandbox" / "retrieval_hints.json").exists()
        self.assertTrue(result["success"])
        self.assertFalse(hints_exists)
        self.assertIsNone(summary["hybrid_prefilter"])

    def test_attempt_writes_hints_and_fails_open(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            memory = self.make_memory(Path(temp))
            self.write_trajectory(memory, "t1", text="settings")
            summary_result = {
                "success": True,
                "summary_rendered": False,
                "trajectory_summary_concise_path": "concise",
                "trajectory_summary_full_path": "full",
                "summary_renderer_path": "renderer",
                "summary_stdout_path": None,
                "summary_stderr_path": None,
            }

            def fake_execute(*, sandbox_dir, **_kwargs):
                (sandbox_dir / "memory_module_output.json").write_text(
                    '{"memory_markdown":"none","trajectory_spans":[]}\n',
                    encoding="utf-8",
                )
                return {
                    "started_at_ts": time.time(),
                    "duration_seconds": 0.1,
                    "fatal_error": False,
                    "status_after": None,
                    "status_after_detail": None,
                    "summary_fields": {},
                }

            secret = "embedding-secret-never-persist"
            with patch.dict(os.environ, {"EMBEDDING_API_KEYS": secret}, clear=False), patch.object(
                memory, "_ensure_trajectory_summary", return_value=summary_result
            ), patch.object(
                memory,
                "_hybrid_prefilter_query",
                side_effect=RuntimeError(f"embedding failed with {secret}"),
            ), patch.object(memory, "_execute_prepared_attempt", side_effect=fake_execute):
                result = memory._run_query_attempt(
                    question_id="q1",
                    question_item={"question_type": "direct"},
                    query_text="question",
                    query_image=None,
                )

            attempt = memory.query_trace_dir / "q1" / "attempt_001"
            hints = json.loads((attempt / "sandbox" / "retrieval_hints.json").read_text())
            summary = json.loads((attempt / "summary.json").read_text())
            trajectories_path = attempt / "sandbox" / "trajectories"
            trajectories_remain_available = trajectories_path.is_symlink()
            trajectories_target = trajectories_path.resolve()
            expected_trajectories_target = (memory.workspace_dir / "trajectories").resolve()
        self.assertTrue(result["success"])
        self.assertEqual(hints["status"], "fallback_to_agent_only")
        self.assertNotIn(secret, json.dumps(hints))
        self.assertIn("[REDACTED]", hints["error"])
        self.assertEqual(summary["hybrid_prefilter"]["status"], "fallback_to_agent_only")
        self.assertTrue(trajectories_remain_available)
        self.assertEqual(trajectories_target, expected_trajectories_target)
        self.assertIn("retrieval_hints.json", memory.prefilter_query_prompt)
        self.assertEqual(memory.codex_prompt, DEFAULT_QUERY_PROMPT)


if __name__ == "__main__":
    unittest.main()
