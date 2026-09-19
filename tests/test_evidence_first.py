from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from memory_modules.action_timing import resolve_action_alignment, transition_action
from memory_modules.complete_evidence import build_packet
from memory_modules.evidence_first import prepare_candidates, render_selected_spans


QUERY = "After clicking Update in the Hardware form, what happens to Assigned to?"


def trace(tid="t1"):
    before = ("RootWebArea 'Hardware'\n\t[f] form 'Hardware'\n"
              "\t\t[a] textbox 'Assigned to', value='Alice'\n"
              "\t\t[u] button 'Update'\n")
    after = before.replace("value='Alice'", "value='Bob'")
    return {"id": tid, "goal": "Update Hardware", "start_url": "https://example.test/hardware.do?sys_id=1",
            "outcome": "SECRET_OUTCOME", "actions": ["click('u')", "send_msg_to_user('SECRET_FINAL_MESSAGE')"],
            "states": [
                {"state_index": 999, "step": 0, "action": None, "url": "https://example.test/hardware.do?sys_id=1",
                 "text": before, "thoughts": "SECRET_THOUGHT", "screenshot": "0.png"},
                {"state_index": 123, "step": 1, "action": "click('u')", "url": "https://example.test/hardware.do?sys_id=1",
                 "text": after, "thoughts": "SECRET_THOUGHT", "screenshot": "1.png"},
            ]}


def output(tid="t1", start=1, end=1):
    return {"memory_markdown": "## Support Analysis\nCompare the recorded Assigned to values.",
            "trajectory_spans_valid": [{"trajectory_id": tid, "start_state_index": start, "end_state_index": end}]}


class ActionTimingTest(unittest.TestCase):
    def test_released_incoming_action_is_between_previous_and_current_state(self):
        data = trace()
        self.assertEqual(resolve_action_alignment(data), "incoming")
        self.assertEqual(transition_action(data, 0, "incoming"), ("click('u')", 1))
        self.assertEqual(transition_action(data, 1, "incoming"), ("", None))

    def test_outgoing_and_unknown_conventions(self):
        data = trace()
        data["states"][0]["action"] = "click('u')"
        data["states"][1]["action"] = None
        self.assertEqual(resolve_action_alignment(data), "outgoing")
        self.assertEqual(transition_action(data, 0, "outgoing"), ("click('u')", 0))
        data["states"][1]["action"] = "click('a')"
        self.assertEqual(resolve_action_alignment(data), "unknown")
        self.assertEqual(resolve_action_alignment(data, "incoming"), "incoming")
        self.assertEqual(transition_action(data, 0, "unknown"), ("", None))
        with self.assertRaises(ValueError):
            resolve_action_alignment(data, "guess")

    def test_incoming_event_finds_control_in_before_observation(self):
        data = trace()
        # Update disappears on navigation: looking up its ID in the after state
        # loses the terminal action in the old outgoing interpretation.
        data["states"][1]["text"] = "RootWebArea 'Hardware saved'\n\t[s] status 'Update completed'\n"
        context, meta = build_packet(query=QUERY, trajectories=[data], action_alignment="auto")
        events = [item["value"] for item in context if "## event" in item["value"]]
        self.assertTrue(events)
        self.assertIn("BETWEEN observations 0 and 1, stored at state 1", events[0])
        self.assertIn("click('u')", events[0])
        self.assertIn("value='Alice'", events[0])
        self.assertIn("Update completed", events[0])
        self.assertEqual(meta["truncated_units"], 0)

    def test_ambiguous_action_timing_does_not_fabricate_events(self):
        data = trace()
        data["states"][0]["action"] = "click('a')"
        context, _ = build_packet(query=QUERY, trajectories=[data], action_alignment="auto")
        self.assertFalse(any("## event" in item["value"] for item in context))


class EvidenceRenderingTest(unittest.TestCase):
    def render(self, data=None, normalized=None, **kwargs):
        data = data or trace()
        return render_selected_spans(query=kwargs.pop("query", QUERY), normalized_output=normalized or output(),
                                     load_trajectory=lambda tid: data if tid == data["id"] else None,
                                     workspace_dir=Path("/unused"), evidence_mode="axtree", **kwargs)

    def test_missing_predecessor_added_without_filtering_any_observation(self):
        data = trace()
        context, meta = self.render(data)
        text = "\n".join(item["value"] for item in context)
        self.assertEqual(meta["original_state_count"], 1)
        self.assertEqual(meta["selected_state_count"], 2)
        self.assertEqual(meta["added_transition_endpoints"], 1)
        for state in data["states"]:
            self.assertIn(state["text"], text)
        self.assertLess(text.index("value='Alice'"), text.index("Action BETWEEN"))
        self.assertLess(text.index("Action BETWEEN"), text.index("value='Bob'"))
        self.assertNotIn("SECRET_", text)
        self.assertNotIn("state 999", text)
        self.assertNotIn("state 123", text)

    def test_static_query_does_not_add_states(self):
        _, meta = self.render(query="Which Hardware field has value Bob?")
        self.assertEqual(meta["selected_state_count"], 1)
        self.assertEqual(meta["added_transition_endpoints"], 0)

    def test_original_comparison_sides_have_priority_over_expansion(self):
        left, right = trace("left"), trace("right")
        normalized = output("left")
        normalized["trajectory_spans_valid"] += output("right")["trajectory_spans_valid"]
        context, meta = render_selected_spans(
            query=QUERY, normalized_output=normalized, load_trajectory={"left": left, "right": right}.get,
            workspace_dir=Path("/unused"), evidence_mode="axtree", max_states=2)
        self.assertEqual(meta["selected_state_count"], 2)
        self.assertEqual({s["trajectory_id"] for s in meta["source_states"]}, {"left", "right"})
        self.assertEqual(meta["added_transition_endpoints"], 0)

    def test_identical_observation_references_remain_lossless(self):
        data = trace()
        data["states"][1]["text"] = data["states"][0]["text"]
        context, meta = self.render(data)
        text = "\n".join(item["value"] for item in context)
        self.assertEqual(meta["identical_observations_reused"], 1)
        self.assertIn("byte-for-byte identical to observation 0", text)
        self.assertIn("click('u')", text)
        self.assertEqual(text.count(data["states"][0]["text"]), 1)

    def test_overlapping_spans_emit_a_source_once(self):
        normalized = output(start=0, end=1)
        normalized["trajectory_spans_valid"] += output()["trajectory_spans_valid"]
        _, meta = self.render(normalized=normalized)
        self.assertEqual(meta["original_state_count"], 2)

    def test_unknown_alignment_retains_action_without_causal_claim(self):
        data = trace()
        data["states"][0]["action"] = "click('a')"
        context, meta = self.render(data)
        self.assertEqual(meta["added_transition_endpoints"], 0)
        self.assertIn("timing unknown", json.dumps(context))
        self.assertNotIn("Action BETWEEN", json.dumps(context))

    def test_no_sources_does_not_return_a_protocol_or_agent_guess(self):
        context, meta = self.render(normalized={"trajectory_spans_valid": [], "memory_markdown": "Unsubstantiated guess"})
        self.assertEqual(context, [])
        self.assertEqual(meta["status"], "no_selected_sources")

    def test_disjoint_spans_keep_agent_relevance_order(self):
        data = trace()
        data["states"] += [dict(data["states"][1], text=f"RootWebArea 'Later {i}'") for i in (2, 3)]
        normalized = output(start=3, end=3)
        normalized["trajectory_spans_valid"] += output(start=0, end=0)["trajectory_spans_valid"]
        context, _ = self.render(data, normalized, query="Which page is visible?")
        text = "\n".join(item["value"] for item in context)
        self.assertLess(text.index("canonical state 3"), text.index("canonical state 0"))
        self.assertIn("Nonadjacent observations", text)

    def test_long_observation_and_preexisting_truncation_are_preserved(self):
        data = trace()
        data["states"][1]["text"] += "\tStaticText 'body'\n" * 3000 + "\tStaticText '[truncated]'\n"
        context, meta = self.render(data, query="Which Hardware fields are visible?")
        self.assertTrue(any(data["states"][1]["text"] in item["value"] for item in context))
        self.assertEqual(meta["truncated_observations"], 0)
        self.assertIn("source was already truncated", json.dumps(context))

    def test_screenshots_remain_adjacent_to_their_canonical_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "trajectories/t1"
            directory.mkdir(parents=True)
            for pos in (0, 1):
                (directory / f"{pos}.png").write_bytes(b"fixture image")
            context, meta = render_selected_spans(query=QUERY, normalized_output=output(), load_trajectory=lambda _: trace(),
                                                  workspace_dir=root, evidence_mode="both")
            image_indexes = [i for i, item in enumerate(context) if item["type"] == "image"]
            self.assertEqual(len(image_indexes), 2)
            for pos, index in enumerate(image_indexes):
                self.assertIn(f"trajectory t1, canonical state {pos}", context[index - 1]["value"])
            self.assertEqual(meta["missing_images"], 0)

    def test_candidate_hints_and_packet_do_not_consume_answers_or_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = trace()
            context, metadata = prepare_candidates(query=QUERY, trajectories=[data], sandbox_dir=root)
            baseline = copy.deepcopy((context, metadata))
            data.update(answer="SECRET_GOLD", question_type="SECRET_TYPE", score=True)
            data["states"][0]["thoughts"] = "SECRET_NEW_THOUGHT"
            self.assertEqual(baseline, prepare_candidates(query=QUERY, trajectories=[data], sandbox_dir=root))
            self.assertNotIn("SECRET_", json.dumps(context) + (root / "evidence_candidates.json").read_text())
            for unit in json.loads((root / "evidence_candidates.json").read_text())["units"]:
                self.assertTrue((root / unit["file"]).is_file())


class EvidenceFirstIntegrationTest(unittest.TestCase):
    def make_memory(self, root, *, enabled=True, attempts=2):
        from memory_modules.memory import build_memory
        from evaluation.run_eval import parse_args, build_memory_config
        root.mkdir(exist_ok=True)
        (root / "questions.jsonl").write_text(json.dumps({"id": "q1", "question": QUERY,
                                                        "question_type": "SECRET_TYPE", "answer": "SECRET_GOLD"}) + "\n")
        argv = ["run_eval.py", "--data-root", str(root), "--output-dir", str(root / "out"),
                "--domain", "enterprise", "--method", "agentrunbook_c_v2", "--c-v2-navigation-mode", "semantic_top10",
                "--openai-sdk-base-url", "https://gateway.test/v1", "--embedding-base-url", "https://gateway.test/v1"]
        if enabled:
            argv += ["--c-v2-evidence-first"]
        with patch.object(sys, "argv", argv):
            config = build_memory_config(parse_args(), root)
        config["memory_params"].update(workspace_dir=str(root / "workspace"), query_trace_dir=str(root / "traces"),
                                       evidence_mode="axtree")
        config["memory_params"]["query_openai_sdk_params"]["max_retries"] = attempts
        with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch("memory_modules.codex.shutil.which", return_value=sys.executable):
            memory = build_memory(config)
        for tid in ("t1", "outside_top10"):
            path = memory.workspace_dir / "trajectories" / tid
            path.mkdir(parents=True)
            (path / "trajectory.json").write_text(json.dumps(trace(tid)))
            memory.inserted_trajectory_ids.append(tid)
            memory.inserted_trajectory_id_set.add(tid)
        self.prefilter = {"enabled": True, "status": "ok", "mode": "semantic_top10",
                          "candidate_trajectories": [{"rank": 1, "trajectory_id": "t1", "state_count": 2}]}
        return memory

    def summary_result(self):
        result = {name: None for name in ("trajectory_summary_concise_path", "trajectory_summary_full_path",
                                         "summary_renderer_path", "summary_stdout_path", "summary_stderr_path")}
        return {**result, "success": True, "summary_rendered": False}

    def execution(self, *, tid=None, timed_out=False):
        def run(**kwargs):
            if tid:
                selected = output(tid)
                payload = {"memory_markdown": selected["memory_markdown"], "trajectory_spans": selected["trajectory_spans_valid"]}
                (kwargs["sandbox_dir"] / "memory_module_output.json").write_text(json.dumps(payload))
            return {"started_at_ts": time.time(), "duration_seconds": 0.1, "fatal_error": timed_out,
                    "status_after": "attempt_timeout" if timed_out else None,
                    "status_after_detail": "fixture timeout" if timed_out else None,
                    "summary_fields": {"timed_out": timed_out}}
        return run

    def test_success_keeps_full_haystack_escape_and_raw_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp))
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(tid="outside_top10")) as run:
                context = memory.query(QUERY)
            self.assertEqual(run.call_count, 1)
            meta = memory.post_query_hook(query=QUERY, query_image=None, memory_context=context)
            self.assertEqual(meta["retrieval_route"], "evidence_first_agent")
            self.assertIn(trace("outside_top10")["states"][0]["text"], json.loads(json.dumps(context))[2]["value"])
            self.assertEqual(meta["evidence_first"]["added_transition_endpoints"], 1)
            sandbox = Path(tmp) / "traces/q1/attempt_001/sandbox"
            self.assertNotIn("SECRET_", (sandbox / "question.json").read_text())
            self.assertTrue((sandbox / "evidence_candidates.json").is_file())
            self.assertTrue(memory.memory_config["memory_params"]["evidence_first_params"]["enabled"])

    def test_failed_attempts_finish_before_candidate_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = self.make_memory(root)
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(timed_out=True)) as run, patch("sys.stderr"):
                context = memory.query(QUERY)
            self.assertEqual(run.call_count, 2)
            self.assertTrue(context)
            meta = memory.post_query_hook(query=QUERY, query_image=None, memory_context=context)
            self.assertEqual(meta["retrieval_route"], "evidence_first_fallback")
            summary = json.loads((root / "traces/q1/attempt_002/summary.json").read_text())
            self.assertEqual(summary["status_after"], "attempt_timeout")
            self.assertEqual(summary["evidence_first"]["agent_status_after"], "attempt_timeout")
            self.assertTrue(summary["selected_source_spans"])
            self.assertLessEqual(meta["evidence_first"]["candidate_packet"]["selected_state_count"], 20)

    def test_valid_checkpoint_is_used_after_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp))
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(tid="t1", timed_out=True)) as run:
                context = memory.query(QUERY)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(memory.post_query_hook(query=QUERY, query_image=None, memory_context=context)["retrieval_route"],
                             "evidence_first_agent")

    def test_cancellation_is_not_converted_to_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp))
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                memory.query(QUERY)

    def test_cancel_event_wins_over_a_valid_partial_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp))
            memory.cancel_event = threading.Event()
            def cancel(**kwargs):
                result = self.execution(tid="t1", timed_out=True)(**kwargs)
                memory.cancel_event.set()
                return result
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=cancel), self.assertRaises(KeyboardInterrupt):
                memory.query(QUERY)

    def test_candidate_preparation_failure_keeps_original_agent_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp))
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_prepare_evidence_first", side_effect=ValueError("fixture error")), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(tid="t1")):
                self.assertTrue(memory.query(QUERY))

    def test_baseline_does_not_prepare_candidates_or_change_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp), enabled=False)
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_prepare_evidence_first", side_effect=AssertionError("baseline changed")), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(tid="t1")):
                self.assertTrue(memory.query(QUERY))
            self.assertNotIn("evidence_first_params", memory.memory_config["memory_params"])

    def test_previous_query_candidates_cannot_leak_into_a_failed_new_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = self.make_memory(Path(tmp), attempts=1)
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", return_value=self.prefilter), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(timed_out=True)), patch("sys.stderr"):
                self.assertTrue(memory.query(QUERY))
            with patch.object(memory, "_ensure_trajectory_summary", return_value=self.summary_result()), \
                 patch.object(memory, "_hybrid_prefilter_query", side_effect=ValueError("embedding unavailable")), \
                 patch.object(memory, "_execute_prepared_attempt", side_effect=self.execution(timed_out=True)), patch("sys.stderr"):
                self.assertEqual(memory.query(QUERY), [])

    def test_cli_rejects_incompatible_evidence_modes(self):
        from evaluation.run_eval import parse_args
        for flags in [["--c-v2-evidence-first"], ["--c-v2-navigation-mode", "label_aware_top10", "--c-v2-evidence-first"],
                      ["--c-v2-navigation-mode", "semantic_top10", "--c-v2-evidence-first", "--c-v2-complete-evidence"]]:
            argv = ["run_eval.py", "--data-root", "/unused", "--output-dir", "/unused", "--domain", "web",
                    "--method", "agentrunbook_c_v2", "--openai-sdk-base-url", "https://gateway.test/v1", *flags]
            with patch.object(sys, "argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args()

    def test_semantic_embedding_inputs_and_ranks_remain_identical(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            memories = [self.make_memory(Path(tmp) / mode, enabled=enabled) for mode, enabled in [("a", False), ("c", True)]]
            outputs, calls = [], []
            for memory in memories:
                def embed(texts, *, is_query):
                    return np.array([[1., 0.]] if is_query else [[0., 1.], [1., 0.]])
                with patch.object(memory, "_embed_hybrid_texts", side_effect=embed) as mocked:
                    outputs.append(memory._hybrid_prefilter_query(query_text=QUERY, question_type=None, has_image=False))
                    calls.append(mocked.call_args_list)
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(calls[0], calls[1])


class EvidenceFirstLauncherTest(unittest.TestCase):
    def test_same_reader_sampling_and_retry_configuration_as_baseline(self):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["run_navigation_mode_foreground.sh", "run_evidence_first_foreground.sh"]:
                shutil.copy2(source / name, root)
            keys = root / "keys.sh"
            keys.write_text("export OPENAI_API_KEY=fixture-not-a-secret\n")
            data = root / "external-data"
            data.mkdir()
            (data / "questions.jsonl").write_text("{}\n")
            binary_dir = root / "bin"
            binary_dir.mkdir()
            python = binary_dir / "python3"
            python.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            python.chmod(0o755)
            env = {**os.environ, "PATH": str(binary_dir) + os.pathsep + os.environ["PATH"], "DATA_ROOT": str(data),
                   "KEYS_FILE": str(keys), "NAVIGATION_MODE": "semantic_top10", "READER_EVIDENCE_MODE": "agent_spans",
                   "BASELINE_RUN_DIR": "", "RESUME": "0", "RUN_DIR": ""}
            runs = [subprocess.run(["bash", str(root / name)], env=env, capture_output=True, text=True)
                    for name in ["run_navigation_mode_foreground.sh", "run_evidence_first_foreground.sh"]]
            for run in runs:
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertNotIn("fixture-not-a-secret", run.stdout + run.stderr)
            for flag in ["--reader-temperature", "--reader-top-p", "--reader-top-k", "--max-completion-tokens",
                         "--memory-context-max-tokens", "--prompt-build-max-workers"]:
                self.assertEqual(*[run.stdout.splitlines()[run.stdout.splitlines().index(flag) + 1] for run in runs])
            self.assertIn("--c-v2-evidence-first", runs[1].stdout)
            self.assertNotIn("--c-v2-evidence-first", runs[0].stdout)


if __name__ == "__main__":
    unittest.main()
