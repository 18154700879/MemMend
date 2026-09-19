from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from memory_modules.complete_evidence import build_packet, page_scope, replay_candidates


FORM_URL = "https://example.test/now/nav/ui/classic/params/target/alm_hardware.do%3Fsys_id%3D123"
LIST_URL = "https://example.test/now/nav/ui/classic/params/target/alm_hardware_list.do"


def trajectory(text: str, *, tid: str = "t1", url: str = FORM_URL) -> dict:
    return {"id": tid, "goal": "SECRET_GOLD_GOAL", "outcome": "SECRET_OUTCOME",
            "states": [{"state_index": 999, "url": url, "text": text, "thoughts": "SECRET_THOUGHT"}]}


def hardware_options(extra: bool = False) -> str:
    return ("RootWebArea 'Hardware | ServiceNow'\n"
            "\t[f] form 'Hardware'\n"
            "\t\t[m] combobox 'Model category', expanded=True\n"
            "\t\t\t[l] listbox 'Model category'\n"
            "\t\t\t\t[c1] option 'Computer'\n"
            "\t\t\t\t[c2] option 'Computer Peripheral'\n" +
            ("\t\t\t\t[c3] option 'Computer Room'\n" if extra else ""))


class CompleteEvidenceUnitTest(unittest.TestCase):
    def test_middle_of_large_observation_preserves_all_header_members(self):
        chrome = "\t[n] navigation 'Primary'\n" + "\t\tStaticText 'boilerplate'\n" * 500
        text = ("RootWebArea 'Catalog Items'\n" + chrome +
                "\t[t] table 'Catalog Items'\n\t\t[r] row 'Headers'\n"
                "\t\t\t[c] columnheader 'Class'\n\t\t\t[d] columnheader 'Delivery time'\n" +
                "\t[z] contentinfo 'Footer'\n" + "\t\tStaticText 'footer'\n" * 500)
        context, meta = build_packet(query="Which column is between Class and Delivery time in Catalog Items?",
                                     trajectories=[trajectory(text)], max_unit_chars=1800)
        headers = [item["value"] for item in context if "## table_headers" in item["value"]]
        self.assertEqual(len(headers), 1)
        self.assertIn("columnheader 'Class'", headers[0])
        self.assertIn("columnheader 'Delivery time'", headers[0])
        self.assertNotIn("boilerplate", headers[0])
        self.assertEqual(meta["truncated_units"], 0)

    def test_options_are_not_filtered_to_question_words(self):
        context, _ = build_packet(query="Hardware Model category Computer", trajectories=[trajectory(hardware_options(True))])
        widgets = [item["value"] for item in context if "## widget" in item["value"]]
        self.assertEqual(len(widgets), 1)
        for value in ["Computer", "Computer Peripheral", "Computer Room"]:
            self.assertIn(f"option '{value}'", widgets[0])

    def test_form_and_list_scopes_are_distinct_and_form_is_preferred(self):
        self.assertNotEqual(page_scope(FORM_URL), page_scope(LIST_URL))
        self.assertIn("alm_hardware.do", page_scope(FORM_URL))
        context, meta = build_packet(query="For the Hardware form, which Model category options are available?",
                                     trajectories=[trajectory(hardware_options(True), tid="list", url=LIST_URL),
                                                   trajectory(hardware_options(), tid="form")], max_items=1)
        self.assertEqual(meta["selected_units"][0]["trajectory_id"], "form")
        self.assertNotIn("Computer Room", context[1]["value"])

    def test_oversized_widget_is_skipped_whole_and_smaller_later_unit_fits(self):
        text = ("RootWebArea 'Hardware'\n\t[b] listbox 'Model category'\n" +
                "\t\t[x] option 'Model category huge'\n" * 200 +
                "\t[s] listbox 'Model category small'\n\t\t[v] option 'Computer'\n")
        context, meta = build_packet(query="Model category options", trajectories=[trajectory(text)], max_unit_chars=900)
        self.assertGreater(meta["skipped_units"]["unit_budget"], 0)
        self.assertTrue(any("Model category small" in item["value"] for item in context))
        self.assertFalse(any("Model category huge" in item["value"] for item in context))

    def test_event_keeps_every_intermediate_action_and_before_after_values(self):
        states = []
        for i, (value, action) in enumerate([("Assigned", "clear('assigned')"),
                                           ("", "press('assigned', 'Tab')"),
                                           ("", "click('save')"), ("", None)]):
            states.append({"state_index": 100 + i, "url": FORM_URL, "action": action,
                           "text": "RootWebArea 'Hardware'\n\t[f] form 'Hardware'\n"
                                   f"\t\t[assigned] textbox 'Assigned to' value='{value}'\n"
                                   "\t\t[save] button 'Update'\n"})
        context, meta = build_packet(query="After clearing Assigned to, what are the steps before Update?",
                                     trajectories=[{"id": "t1", "states": states}])
        events = [item["value"] for item in context if "## event" in item["value"]]
        chain = next(text for text in events if "Canonical states: 0, 1, 2, 3" in text)
        for action in ["clear('assigned')", "press('assigned', 'Tab')", "click('save')"]:
            self.assertIn(action, chain)
        self.assertIn("value='Assigned'", chain)
        self.assertIn("value=''", chain)
        self.assertLessEqual(meta["selected_state_count"], 20)

    def test_state_and_character_budgets_are_atomic(self):
        data = trajectory(hardware_options())
        data["states"] = [dict(data["states"][0], text=hardware_options() + f"\tStaticText 'Version {i}'") for i in range(8)]
        context, meta = build_packet(query="Hardware Model category options", trajectories=[data],
                                     max_states=1, max_total_chars=2200)
        self.assertLessEqual(meta["selected_state_count"], 1)
        self.assertLessEqual(sum(len(item["value"]) for item in context), 2200)
        self.assertEqual(meta["truncated_units"], 0)

    def test_goals_thoughts_labels_and_answers_are_not_evidence(self):
        data = trajectory(hardware_options())
        data.update(answer="SECRET_ANSWER", question_type="SECRET_LABEL")
        context, meta = build_packet(query="Hardware Model category", trajectories=[data])
        self.assertNotIn("SECRET_", json.dumps(context) + json.dumps(meta))
        self.assertTrue(all(u["state_positions"] == [0] for u in meta["selected_units"]))

    def test_no_match_returns_empty_evidence_with_diagnostics(self):
        context, meta = build_packet(query="zygomorphic unicorn", trajectories=[trajectory(hardware_options())])
        self.assertEqual(context, [])
        self.assertEqual(meta["status"], "no_fitting_evidence")

    def test_packet_is_deterministic(self):
        args = dict(query="Hardware Model category options", trajectories=[trajectory(hardware_options())])
        self.assertEqual(build_packet(**args), build_packet(**args))

    def test_prior_source_truncation_is_not_claimed_complete(self):
        context, meta = build_packet(query="Hardware Model category", trajectories=[trajectory(
            hardware_options() + "\t\t\t\tStaticText '[truncated]'\n")])
        self.assertTrue(any(u["source_has_truncation_marker"] for u in meta["selected_units"]))
        self.assertTrue(any("cannot establish completeness" in item["value"] for item in context))

    def test_required_attributes_are_preserved_with_the_field(self):
        text = "RootWebArea 'Incident'\n\t[f] form 'Incident'\n\t\t[n] textbox 'Number' value='INC1', required\n"
        context, _ = build_packet(query="Which Incident field is required?", trajectories=[trajectory(text)])
        self.assertTrue(any("textbox 'Number' value='INC1', required" in item["value"] for item in context))

    def test_flat_headers_do_not_claim_table_completeness(self):
        context, _ = build_packet(query="Which column is between Class and Delivery time?", trajectories=[trajectory(
            "[c] columnheader 'Class'\n[d] columnheader 'Delivery time'\n")])
        headers = next(item["value"] for item in context if "## table_headers" in item["value"])
        self.assertIn("scope/completeness UNKNOWN", headers)
        self.assertNotIn("within this table", headers)


class CompleteEvidenceReplayTest(unittest.TestCase):
    def write_summary(self, root, *, query="Hardware Model category", mode="semantic_top10", ids=("t2", "t1")):
        path = root / "query_traces/q1/attempt_001/summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"question_payload": {"question": query}, "score": "IGNORED",
                                   "hybrid_prefilter": {"status": "ok", "mode": mode,
                                    "candidate_trajectories": [{"rank": i, "trajectory_id": tid, "state_count": 1} for i, tid in enumerate(ids, 1)]}}))
        return path

    def test_replay_preserves_candidate_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_summary(root)
            result = replay_candidates(str(root), "q1", "Hardware Model category", {"t1", "t2"})
            self.assertEqual([c["trajectory_id"] for c in result["candidate_trajectories"]], ["t2", "t1"])
            self.assertIn("summary_sha256", result["candidate_replay"])

    def test_replay_rejects_wrong_question_mode_or_haystack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_summary(root)
            for query, ids in [("different question", {"t1", "t2"}), ("Hardware Model category", {"t1", "t3"})]:
                with self.assertRaises(ValueError):
                    replay_candidates(str(root), "q1", query, ids)
            self.write_summary(root, mode="label_aware_top10")
            with self.assertRaises(ValueError):
                replay_candidates(str(root), "q1", "Hardware Model category", {"t1", "t2"})


class CompleteEvidenceIntegrationTest(unittest.TestCase):
    def make_memory(self, root: Path, *, complete=True, replay=None):
        # Import the registry before implementation classes (repository convention).
        from memory_modules.memory import build_memory
        from evaluation.run_eval import parse_args, build_memory_config
        (root / "questions.jsonl").write_text(json.dumps({"id": "q1", "question": "Hardware Model category",
                                                        "question_type": "static-environment", "answer": "SECRET"}) + "\n")
        argv = ["run_eval.py", "--data-root", str(root), "--output-dir", str(root / "out"),
                "--domain", "enterprise", "--method", "agentrunbook_c_v2",
                "--openai-sdk-base-url", "https://gateway.test/v1", "--embedding-base-url", "https://gateway.test/v1",
                "--c-v2-navigation-mode", "semantic_top10"]
        if complete:
            argv.append("--c-v2-complete-evidence")
        if replay:
            argv.extend(["--c-v2-baseline-run-dir", str(replay)])
        with patch.object(sys, "argv", argv):
            args = parse_args()
        config = build_memory_config(args, root)
        config["memory_params"].update(workspace_dir=str(root / "workspace"), query_trace_dir=str(root / "traces"))
        with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch("memory_modules.codex.shutil.which", return_value=sys.executable):
            return build_memory(config)

    def store(self, memory, tid="t1"):
        data = trajectory(hardware_options(), tid=tid)
        path = memory.workspace_dir / "trajectories" / tid
        path.mkdir(parents=True)
        (path / "trajectory.json").write_text(json.dumps(data))
        memory.inserted_trajectory_ids.append(tid)
        memory.inserted_trajectory_id_set.add(tid)

    def test_b_has_identical_semantic_inputs_and_candidate_order_as_a(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / side for side in ["a", "b"]]
            for root in roots:
                root.mkdir()
            memories = [self.make_memory(root, complete=side == 1) for side, root in enumerate(roots)]
            outputs, calls = [], []
            for memory in memories:
                for tid in ["t1", "t2"]:
                    self.store(memory, tid)
                def embedding(texts, *, is_query):
                    return np.array([[1., 0.]] if is_query else [[0., 1.], [1., 0.]])
                with patch.object(memory, "_embed_hybrid_texts", side_effect=embedding) as embed:
                    outputs.append(memory._hybrid_prefilter_query(query_text="Hardware Model category", question_type=None, has_image=False))
                    calls.append(embed.call_args_list)
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(calls[0], calls[1])

    def test_public_query_replay_does_not_invoke_embeddings_or_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline"
            CompleteEvidenceReplayTest().write_summary(baseline, ids=("t1",))
            memory = self.make_memory(root, replay=baseline)
            self.store(memory)
            with patch.object(memory, "_embed_hybrid_texts", side_effect=AssertionError("unexpected embeddings")), \
                 patch.object(memory, "_ensure_trajectory_summary", side_effect=AssertionError("unexpected Agent preparation")):
                context = memory.query("Hardware Model category")
            self.assertTrue(context)
            metadata = memory.post_query_hook(query="Hardware Model category", query_image=None, memory_context=context)
            self.assertFalse(metadata["retrieval_agent_invoked"])
            self.assertEqual(metadata["complete_evidence"]["candidate_trajectory_ids"], ["t1"])
            self.assertEqual(metadata["complete_evidence"]["candidate_source"], "baseline_replay")
            self.assertTrue(memory.memory_config["memory_params"]["complete_evidence_params"]["enabled"])
            self.assertTrue((root / "traces/q1/attempt_001/sandbox/complete_evidence.json").is_file())

    def test_b_launcher_inherits_a_reader_configuration(self):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["run_navigation_mode_foreground.sh", "run_complete_evidence_foreground.sh"]:
                shutil.copy2(source / name, root)
            (root / "keys_pool").mkdir()
            (root / "keys_pool/set_keys.sh").write_text("export OPENAI_API_KEY=fixture-only\n")
            (root / "data/longmemeval-v2").mkdir(parents=True)
            (root / "data/longmemeval-v2/questions.jsonl").write_text("{}\n")
            (root / "bin").mkdir()
            python = root / "bin/python3"
            python.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            python.chmod(0o755)
            env = {**os.environ, "PATH": str(root / "bin") + os.pathsep + os.environ["PATH"],
                   "NAVIGATION_MODE": "semantic_top10", "READER_EVIDENCE_MODE": "agent_spans", "BASELINE_RUN_DIR": ""}
            runs = [subprocess.run(["bash", str(root / name)], env=env, capture_output=True, text=True)
                    for name in ["run_navigation_mode_foreground.sh", "run_complete_evidence_foreground.sh"]]
            for run in runs:
                self.assertEqual(run.returncode, 0, run.stderr)
            for flag in ["--reader-temperature", "--reader-top-p", "--reader-top-k", "--memory-context-max-tokens", "--max-completion-tokens"]:
                values = [r.stdout.splitlines()[r.stdout.splitlines().index(flag) + 1] for r in runs]
                self.assertEqual(values[0], values[1])
            self.assertIn("--c-v2-complete-evidence", runs[1].stdout)
            self.assertNotIn("--c-v2-complete-evidence", runs[0].stdout)

    def test_selected_screenshot_stays_with_its_source_unit(self):
        import base64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline"
            CompleteEvidenceReplayTest().write_summary(baseline, ids=("t1",))
            memory = self.make_memory(root, replay=baseline)
            self.store(memory)
            directory = memory.workspace_dir / "trajectories/t1"
            data = json.loads((directory / "trajectory.json").read_text())
            data["states"][0]["screenshot"] = "state.png"
            (directory / "trajectory.json").write_text(json.dumps(data))
            (directory / "state.png").write_bytes(base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2BZkAAAAASUVORK5CYII="))
            context = memory.query("Hardware Model category")
            index = next(i for i, item in enumerate(context) if item["type"] == "image")
            self.assertIn("trajectory t1, canonical state 0", context[index - 1]["value"])
            self.assertIn("Trajectory: t1", context[index - 2]["value"])
            self.assertEqual(sum(item["type"] == "image" for item in context), 1)

    def test_cli_rejects_b_without_semantic_navigation(self):
        from evaluation.run_eval import parse_args
        argv = ["run_eval.py", "--data-root", "/tmp/data", "--output-dir", "/tmp/out",
                "--domain", "enterprise", "--method", "agentrunbook_c_v2",
                "--openai-sdk-base-url", "https://gateway.test/v1", "--c-v2-complete-evidence"]
        with patch.object(sys, "argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args()
