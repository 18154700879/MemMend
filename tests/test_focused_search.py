from __future__ import annotations

import base64
import copy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
import httpx

from memory_modules.focused_search import inspect_state, question_stem, search_states, timeline
from memory_modules.oai_agents_sdk import (OpenAISDKRunResult, OpenAISDKRunner, OpenAISDKRunnerConfig,
    build_agent_input, compact_model_input_items, serialized_input_chars)
from tests import test_evidence_first as fixtures


def recorded(tid, trees, actions=None):
    actions = actions or [None] * len(trees)
    return {"id": tid, "goal": "Recorded task specification", "states": [
        {"state_index": 700 + i, "text": text, "action": action, "url": "https://test.local/form"}
        for i, (text, action) in enumerate(zip(trees, actions))]}


class FocusedInspectionTest(unittest.TestCase):
    def test_long_form_control_is_complete_and_does_not_borrow_required_marker(self):
        tree = ("RootWebArea 'Ticket'\n\t[f] form 'Ticket'\n" + "\t\tStaticText 'boilerplate'\n" * 1400
                + "\t\tLabelText ''\n\t\t\tnote 'Mandatory - must be populated before Submit'\n"
                "\t\t\tStaticText 'Owner'\n\t\t[o] searchbox 'Owner', required\n"
                "\t\t[j] textbox 'Justification', visible\n\t\t[n] textbox 'Notes', visible\n")
        data = recorded("t1", [tree])
        owner = inspect_state(data, 0, label="Owner")
        self.assertIn("Mandatory - must be populated", owner["control"]["text"])
        self.assertGreater(owner["source_line_start"], 1000)
        justification = inspect_state(data, 0, label="Justification")
        self.assertEqual(justification["control"]["text"], "\t\t[j] textbox 'Justification', visible\n")
        self.assertTrue(justification["control"]["complete_in_this_page"])

    def test_same_control_name_in_background_and_dialog_remains_separate(self):
        data = recorded("t1", ["RootWebArea 'Ticket'\n\t[f] form 'Background'\n"
            "\t\t[s1] combobox 'State', disabled=True\n\t[d] dialog 'Confirmation'\n"
            "\t\t[iframe] Iframe 'Dialog content'\n\t\t\t[s2] combobox 'State', required\n"
            "\t\t\t\t[x] option 'Closed', selected\n"])
        background = inspect_state(data, 0, label="State", match_index=0)
        dialog = inspect_state(data, 0, label="State", match_index=1)
        self.assertEqual(background["match_count"], 2)
        self.assertIn("disabled=True", background["control"]["text"])
        self.assertNotIn("disabled=True", dialog["control"]["text"])
        self.assertIn("option 'Closed'", dialog["control"]["text"])
        self.assertTrue(any("dialog 'Confirmation'" in p["text"] for p in dialog["ancestors"]))

    def test_partial_name_never_borrows_a_different_fields_label(self):
        data = recorded("t1", ["RootWebArea 'Form'\n\tLabelText ''\n"
            "\t\tnote 'Mandatory'\n\t\tStaticText 'Owner'\n\t[g] textbox 'Owner group'\n"])
        result = inspect_state(data, 0, label="Owner")
        self.assertEqual(result["control"]["text"], "\t[g] textbox 'Owner group'\n")
        data["states"][0]["text"] = "RootWebArea 'Form'\n\tLabelText ''\n\t\tStaticText '\uf1dd'\n\t\tStaticText 'Owner'\n\t[o] searchbox '\uf1ddOwner'\n"
        result = inspect_state(data, 0, label="Owner")
        self.assertIn("LabelText", result["control"]["text"])
        self.assertIn("\uf1ddOwner", result["control"]["text"])
        self.assertNotIn("Mandatory", result["control"]["text"])

    def test_many_duplicate_names_have_navigable_match_pages(self):
        data = recorded("t1", ["RootWebArea 'Form'\n" + "".join(f"\t[c{i}] textbox 'Status'\n" for i in range(65))])
        offset, indexes = 0, []
        while True:
            result = inspect_state(data, 0, label="Status", match_index=offset)
            indexes.extend(m["match_index"] for m in result["matches"])
            if not result["match_list_has_more"]:
                break
            offset = result["next_match_index"]
        self.assertEqual(indexes, list(range(65)))

    def test_control_and_full_state_pagination_reconstruct_exact_source(self):
        block = "\t[c] listbox 'Choices'\n" + "\t\toption 'Exact option with punctuation >= !'\n" * 500
        tree = "RootWebArea 'List'\n" + block
        data = recorded("t1", [tree])
        for label, expected in (("Choices", block), (None, tree)):
            offset, pieces = 0, []
            while True:
                result = inspect_state(data, 0, label=label, offset=offset, chars=1400)
                page = result["control" if label else "observation"]
                pieces.append(page["text"])
                if not page["has_more"]:
                    break
                self.assertFalse(page["complete_in_this_page"])
                offset = page["next_offset"]
            self.assertEqual("".join(pieces), expected)

    def test_missing_match_does_not_claim_absence_or_hide_truncated_source(self):
        result = inspect_state(recorded("t1", ["RootWebArea 'Partial'\n[truncated]\n"]), 0, label="Field")
        self.assertEqual(result["match_count"], 0)
        self.assertTrue(result["source_already_truncated"])
        self.assertIn("do not establish absence", result["scope_note"])

    def test_incoming_action_uses_before_state_when_ids_are_reused(self):
        before = "RootWebArea 'Editor'\n\t[a1] button 'Save'\n"
        after = "RootWebArea 'Landing'\n\t[a1] button 'Delete'\n"
        result = timeline(recorded("t1", [before, after], [None, "click('a1')"]))
        edge = result["entries"][0]
        self.assertEqual((edge["before_state"], edge["after_state"], edge["stored_at"]), (0, 1, 1))
        self.assertIn("Save", edge["targets"][0]["text"])
        self.assertNotIn("Delete", json.dumps(edge))

    def test_outgoing_and_ambiguous_timing_do_not_borrow_historic_targets(self):
        tree = "RootWebArea 'Editor'\n\t[a1] button 'Save'\n"
        data = recorded("t1", [tree, "RootWebArea 'Next'\n"], ["click('a1')", None])
        self.assertEqual(timeline(data)["entries"][0]["stored_at"], 0)
        data["states"][1]["action"] = "click('a1')"
        unknown = timeline(data)
        self.assertEqual(unknown["action_alignment"], "unknown")
        self.assertTrue(all(entry["targets"] == [] for entry in unknown["entries"]))
        self.assertTrue(all("before_state" not in entry for entry in unknown["entries"]))

    def test_timeline_pages_and_terminal_messages_do_not_become_evidence(self):
        data = recorded("t1", ["RootWebArea 'Page'\n"] * 5,
                        [None, "click('a1')", "click('a2')", "click('a3')", "send_msg_to_user('SECRET_RESPONSE')"])
        first = timeline(data, offset=0, limit=2)
        second = timeline(data, offset=first["next_offset"], limit=2)
        self.assertFalse(second["has_more"])
        self.assertEqual(len(first["entries"] + second["entries"]), 4)
        self.assertNotIn("SECRET_RESPONSE", json.dumps(second))


class LocalSearchTest(unittest.TestCase):
    def test_multiple_choice_distractors_do_not_enter_default_navigation_query(self):
        question = "On the `Ticket` form, which field is required?\n\nA. Invented department\nB. Unsupported policy\n\nPut your final answer in a box."
        self.assertEqual(question_stem(question), "On the `Ticket` form, which field is required?")

    def test_exact_label_found_after_boilerplate_and_comparison_scopes_retained(self):
        prefix = "RootWebArea 'Portal'\n" + "\tStaticText 'portal account menu navigation'\n" * 900
        sources = [recorded("left", [prefix + "\t[x] textbox 'Invoice code', required\n"] * 3),
                   recorded("right", [prefix + "\t[y] textbox 'Invoice code', disabled=True\n"]),
                   recorded("unrelated", ["RootWebArea 'Portal menu navigation'\n"])]
        before = copy.deepcopy(sources)
        result = search_states('What is the "Invoice code" field?', sources)
        self.assertEqual({r["trajectory_id"] for r in result["results"]}, {"left", "right"})
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue(all(any("Invoice code" in e["text"] for e in r["excerpts"]) for r in result["results"]))
        self.assertEqual(before, sources)

    def test_annotations_and_gold_do_not_affect_search_or_navigation_output(self):
        sources = [recorded("t1", ["RootWebArea 'Invoices'\n\t[x] textbox 'Invoice code'\n"])]
        original = search_states("Invoice code", sources)
        sources[0].update(answer="SECRET_GOLD", question_type="SECRET_TYPE", outcome="SECRET_OUTCOME", actions=["SECRET_ACTION_SUMMARY"])
        sources[0]["states"][0]["thoughts"] = "SECRET_THOUGHT"
        self.assertEqual(original, search_states("Invoice code", sources))
        self.assertNotIn("SECRET", json.dumps(original))

    def test_task_only_match_is_marked_as_specification(self):
        source = recorded("task", ["RootWebArea 'New user'\n"])
        source["goal"] = "Follow the onboarding protocol to create a profile, order equipment, and register an asset."
        result = search_states("onboarding protocol", [source])["results"][0]
        self.assertEqual(result["matched_terms"], [])
        self.assertEqual(set(result["task_specification_matches"]), {"onboarding", "protocol"})


class FocusedIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = fixtures.EvidenceFirstIntegrationTest()

    def memory(self, directory, focused=False, saved=False, vision=False):
        memory = self.fixture.make_memory(self.root / directory, enabled=False, attempts=1)
        params = {**memory.memory_config["memory_params"], "focused_search": focused,
                  "memory_output_tool": saved, "query_image_input": vision,
                  "workspace_dir": str(memory.workspace_dir), "query_trace_dir": str(self.root / directory / "traces")}
        with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner") as factory, \
                patch("memory_modules.codex.shutil.which", return_value=sys.executable):
            updated = type(memory)(params)
        updated.inserted_trajectory_ids = list(memory.inserted_trajectory_ids)
        updated.inserted_trajectory_id_set = set(memory.inserted_trajectory_id_set)
        return updated, factory.call_args.args[0]

    def test_top10_order_and_reader_rendering_are_identical(self):
        baseline, _ = self.memory("base")
        focused, config = self.memory("focus", focused=True, saved=True, vision=True)
        candidates = []
        query = "Question including every original multiple-choice option"
        for memory in (baseline, focused):
            memory._hybrid_prefilter_entries = [{"trajectory_id": f"t{i}", "goal": "task"} for i in range(12)]
            memory._hybrid_prefilter_embeddings = np.array([[i, 12-i] for i in range(12)], dtype=np.float32)
            with patch.object(memory, "_ensure_hybrid_prefilter_index"), \
                    patch.object(memory, "_embed_hybrid_texts", return_value=np.array([[1., 0.]], dtype=np.float32)) as embed:
                candidates.append(memory._hybrid_prefilter_query(query_text=query, question_type="IGNORED", has_image=True))
            self.assertEqual(embed.call_args.args[0], [query])
        self.assertEqual(candidates[0], candidates[1])
        normalized = {"memory_markdown": "Same analysis", "trajectory_spans_valid": [
            {"trajectory_id": "t1", "start_state_index": 0, "end_state_index": 1}]}
        self.assertEqual(baseline._build_agent_memory_context(normalized), focused._build_agent_memory_context(normalized))
        self.assertTrue(config.enable_memory_output_tool)
        self.assertTrue(config.include_question_image)
        self.assertIn("focused_search", focused.memory_config["memory_params"])
        self.assertNotIn("focused_search", baseline.memory_config["memory_params"])

    def test_copied_helper_runs_standalone_and_does_not_search_outside_top10_implicitly(self):
        memory, _ = self.memory("focus", focused=True)
        sandbox = self.root / "sandbox"
        sandbox.mkdir()
        (sandbox / "trajectories").symlink_to(memory.workspace_dir / "trajectories")
        names = memory._populate_sandbox_scripts(sandbox)
        self.assertIn("search_evidence.py", names)
        (sandbox / "retrieval_hints.json").write_text(json.dumps(self.fixture.prefilter))
        (sandbox / "question.json").write_text(json.dumps({"question": {"text": fixtures.QUERY, "image": "question.png"}, "answer": "SECRET_GOLD"}))
        def run(*args):
            result = subprocess.run([sys.executable, "scripts/search_evidence.py", *args], cwd=sandbox, capture_output=True, text=True, check=True)
            return json.loads(result.stdout)
        result = run()
        self.assertEqual(result["trajectory_ids"], ["t1"])
        self.assertNotIn("SECRET_GOLD", json.dumps(result))
        self.assertEqual(run("--trajectory", "outside_top10", "--query", "Assigned to")["trajectory_ids"], ["outside_top10"])
        self.assertEqual(run("--trajectory", "t1", "--state", "1", "--label", "Assigned to")["match_count"], 1)

    def test_valid_final_output_is_recovered_on_original_span_path(self):
        memory, _ = self.memory("focus", focused=True, saved=True)
        payload = {"memory_markdown": "Saved actual observation.", "trajectory_spans": [
            {"trajectory_id": "t1", "start_state_index": 0, "end_state_index": 1}]}
        memory.sdk_runner.run.return_value = OpenAISDKRunResult(final_output=json.dumps(payload))
        with patch.object(memory, "_ensure_trajectory_summary", return_value=self.fixture.summary_result()), \
                patch.object(memory, "_hybrid_prefilter_query", return_value=self.fixture.prefilter):
            context = memory.query(fixtures.QUERY)
        self.assertTrue(context)
        summary = json.loads((self.root / "focus/traces/q1/attempt_001/summary.json").read_text())
        self.assertEqual(summary["retrieval_route"], "agent")
        self.assertEqual(summary["focused_search_version"], 1)
        self.assertEqual(summary["memory_output_recovery"]["source"], "final_response")
        self.assertNotIn("evidence_first_candidates", summary)
        self.assertEqual(summary["trajectory_spans_valid"], payload["trajectory_spans"])

    def test_failed_retrieval_does_not_dump_candidate_packet_to_reader(self):
        memory, _ = self.memory("focus", focused=True, saved=True)
        with patch.object(memory, "_ensure_trajectory_summary", return_value=self.fixture.summary_result()), \
                patch.object(memory, "_hybrid_prefilter_query", return_value=self.fixture.prefilter), \
                patch.object(memory, "_execute_prepared_attempt", side_effect=self.fixture.execution(timed_out=True)), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(memory.query(fixtures.QUERY), [])


class QuestionVisionTest(unittest.TestCase):
    def image_question(self, root):
        from PIL import Image
        path = root / "question.png"
        Image.new("RGB", (32, 24), "white").save(path)
        (root / "question.json").write_text(json.dumps({"question": {"text": "What does this exact screen show?", "image": path.name},
                                                       "answer": "SECRET_GOLD", "question_type": "SECRET_TYPE"}))
        return path

    def test_actual_sdk_converter_receives_original_image_bytes_and_no_labels(self):
        from agents.models.chatcmpl_converter import Converter
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = self.image_question(root)
            original = build_agent_input(user_prompt="Inspect sources")
            inputs = build_agent_input(user_prompt="Inspect sources", sandbox_dir=root)
            self.assertEqual(original, "Inspect sources")
            converted = Converter.items_to_messages(inputs, model="fixture-model")
            url = converted[0]["content"][1]["image_url"]["url"]
            self.assertEqual(base64.b64decode(url.split(",", 1)[1]), path.read_bytes())
            self.assertNotIn("SECRET", json.dumps(converted))
            (root / "question.json").write_text(json.dumps({"question": "Text only"}))
            self.assertEqual(build_agent_input(user_prompt="Inspect sources", sandbox_dir=root), original)

    def test_transport_bytes_do_not_trip_text_budget_or_get_removed(self):
        inputs = [{"role": "user", "content": [{"type": "input_text", "text": "Question"},
                  {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 1000000}]}]
        before = copy.deepcopy(inputs)
        compacted, metrics = compact_model_input_items(inputs, soft_limit_chars=5000, hard_limit_chars=10000,
                                                       recent_tool_outputs=0, receipt_chars=1000)
        self.assertEqual(compacted, before)
        self.assertLess(serialized_input_chars(inputs), 5000)
        self.assertEqual(metrics["compacted_items"], 0)

    def test_actual_sdk_http_request_keeps_image_and_original_bytes(self):
        requests = []
        final = json.dumps({"memory_markdown": "Source-backed result", "trajectory_spans": []})
        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "fixture-completion", "object": "chat.completion", "created": 1,
                "model": "fixture-model", "choices": [{"index": 0, "message": {"role": "assistant", "content": final},
                    "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})
        config = OpenAISDKRunnerConfig(model="fixture-model", reasoning_effort="medium", timeout_seconds=5, max_turns=None,
            api_keys_env="FIXTURE_KEYS", api_key_env="FIXTURE_KEY", base_url="https://gateway.test/v1",
            tool_timeout_seconds=1, max_tool_output_chars=1000, include_question_image=True, enable_memory_output_tool=True)
        with tempfile.TemporaryDirectory() as temp, \
                patch("memory_modules.oai_agents_sdk.make_async_http_client",
                      side_effect=lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(respond))):
            root = Path(temp)
            source = self.image_question(root)
            result = OpenAISDKRunner(config).run(sandbox_dir=root, user_prompt="Inspect exact sources")
            self.assertIsNone(result.error_kind)
            self.assertEqual(result.final_output, final)
            self.assertEqual(len(requests), 1)
            content = next(message["content"] for message in requests[0]["messages"] if message["role"] == "user")
            image = next(part["image_url"] for part in content if part["type"] == "image_url")
            self.assertEqual(base64.b64decode(image["url"].split(",", 1)[1]), source.read_bytes())
            self.assertEqual(image["detail"], "high")
            self.assertNotIn("SECRET", json.dumps(requests[0]))
            self.assertEqual(result.input_metadata, {"question_image_attached": True})

    def test_invalid_image_is_not_silently_dropped_or_reported_as_attached(self):
        config = OpenAISDKRunnerConfig(model="fixture-model", reasoning_effort="medium", timeout_seconds=1, max_turns=None,
            api_keys_env="FIXTURE_KEYS", api_key_env="FIXTURE_KEY", base_url="https://gateway.test/v1",
            tool_timeout_seconds=1, max_tool_output_chars=1000, include_question_image=True)
        with tempfile.TemporaryDirectory() as temp, \
                patch("memory_modules.oai_agents_sdk.make_async_http_client",
                      side_effect=lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(
                          lambda request: self.fail("Invalid local input must not cause an HTTP request")))):
            root = Path(temp)
            self.image_question(root).unlink()
            result = OpenAISDKRunner(config).run(sandbox_dir=root, user_prompt="Inspect exact sources")
            self.assertIsNotNone(result.error_kind)
            self.assertEqual(result.input_metadata, {"question_image_attached": False})

    def test_runner_passes_image_input_to_sdk_and_records_save_before_timeout(self):
        from agents import FunctionTool
        async def model_run(agent, agent_input, **kwargs):
            self.assertEqual(agent_input[0]["content"][1]["type"], "input_image")
            self.assertNotIn("SECRET", json.dumps(agent_input))
            save = next(tool for tool in agent.tools if tool.name == "save_memory")
            await save.on_invoke_tool(None, json.dumps({"memory_markdown": "No useful evidence yet", "trajectory_spans": []}))
            import asyncio
            await asyncio.sleep(2)
        class RunConfig:
            def __init__(self, *, call_model_input_filter=None, tool_execution=None):
                pass
        sdk = {name: (lambda **kwargs: SimpleNamespace(**kwargs)) for name in
               ("Agent", "ModelSettings", "OpenAIChatCompletionsModel", "Reasoning", "ToolExecutionConfig")}
        sdk.update(FunctionTool=FunctionTool, RunConfig=RunConfig, Runner=SimpleNamespace(run=AsyncMock(side_effect=model_run)),
                   set_tracing_disabled=lambda **kwargs: None)
        config = OpenAISDKRunnerConfig(model="fixture", reasoning_effort="medium", timeout_seconds=.05, max_turns=None,
            api_keys_env="FIXTURE_KEYS", api_key_env="FIXTURE_KEY", base_url="https://gateway.test/v1",
            tool_timeout_seconds=1, max_tool_output_chars=1000, enable_memory_output_tool=True, include_question_image=True)
        with tempfile.TemporaryDirectory() as temp, patch("memory_modules.oai_agents_sdk.load_agents_sdk", return_value=sdk), \
                patch("memory_modules.oai_agents_sdk.make_async_http_client", return_value=object()), \
                patch("memory_modules.oai_agents_sdk.AsyncOpenAI", return_value=SimpleNamespace(close=AsyncMock())):
            root = Path(temp)
            self.image_question(root)
            result = OpenAISDKRunner(config).run(sandbox_dir=root, user_prompt="Inspect sources")
            self.assertTrue(result.timed_out)
            self.assertTrue((root / "memory_module_output.json").exists())
            self.assertEqual(result.input_metadata, {"question_image_attached": True})


if __name__ == "__main__":
    unittest.main()
