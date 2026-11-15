from __future__ import annotations

import asyncio
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from evaluation.diagnose_evidence_run import diagnose
from memory_modules.evidence_first import AGENT_SYSTEM_INSTRUCTIONS
from memory_modules.memory_output import recover_final_response, save_memory_output
from memory_modules.oai_agents_sdk import (OpenAISDKRunResult, OpenAISDKRunner, OpenAISDKRunnerConfig,
                                          make_sandbox_tools)
from tests import test_evidence_first as fixtures


def payload(tid="t1", start=0, end=1):
    return {"memory_markdown": "Observed source evidence.", "trajectory_spans": [
        {"trajectory_id": tid, "start_state_index": start, "end_state_index": end}]}


def source(root, tid="t1"):
    path = root / "trajectories" / tid / "trajectory.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixtures.trace(tid)), encoding="utf-8")
    return path


class MemoryOutputTest(unittest.TestCase):
    def test_save_validates_sources_and_preserves_last_good_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source(root)
            receipt = save_memory_output(payload(), root)
            self.assertTrue(receipt["saved"])
            self.assertEqual(receipt["source_state_count"], 2)
            target = root / "memory_module_output.json"
            previous = target.read_bytes()
            invalid = [payload("foreign"), payload("../t1"), payload(start=-1), payload(start=True),
                       payload(end=2), payload(start=1, end=0), payload(end=20),
                       {**payload(), "extra": "not allowed"}, {**payload(), "memory_markdown": 123}]
            for value in invalid:
                with self.subTest(value=value), self.assertRaises(ValueError):
                    save_memory_output(value, root)
                self.assertEqual(target.read_bytes(), previous)
                self.assertEqual(list(root.glob(".memory_output_*.tmp")), [])
            source(root, "outside_top10")
            save_memory_output(payload("outside_top10"), root)
            self.assertIn("outside_top10", target.read_text())

    def test_malformed_trajectory_and_total_state_budget_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = source(root)
            invalid = payload()
            invalid["trajectory_spans"] *= 11
            with self.assertRaisesRegex(ValueError, "20-state"):
                save_memory_output(invalid, root)
            for value in ([], {"id": "foreign", "states": [{}, {}]}, {"id": "t1", "states": None}):
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    save_memory_output(payload(), root)

    def test_empty_evidence_is_a_valid_explicit_result(self):
        with tempfile.TemporaryDirectory() as temp:
            receipt = save_memory_output({"memory_markdown": "No evidence", "trajectory_spans": []}, Path(temp))
            self.assertEqual(receipt["source_state_count"], 0)

    def test_recover_only_whole_valid_json_and_never_overwrite_checkpoint(self):
        for response in (json.dumps(payload()), "```json\n" + json.dumps(payload()) + "\n```"):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source(root)
                self.assertTrue(recover_final_response(response, root)["saved"])
                previous = (root / "memory_module_output.json").read_bytes()
                self.assertIsNone(recover_final_response(json.dumps(payload(end=0)), root))
                self.assertEqual((root / "memory_module_output.json").read_bytes(), previous)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source(root)
            for response in ("done", "Here is my output:\n" + json.dumps(payload()), "{broken",
                             json.dumps(payload("foreign")), "[]", "null"):
                self.assertIsNone(recover_final_response(response, root))
                self.assertFalse((root / "memory_module_output.json").exists())


class SaveMemoryToolTest(unittest.IsolatedAsyncioTestCase):
    async def test_actual_sdk_tool_saves_atomically_and_default_tools_stay_unchanged(self):
        from agents import FunctionTool
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source(root)
            for enabled in (False, True):
                calls = []
                tools, executor = make_sandbox_tools(
                    sandbox_dir=root, tool_calls=calls, tool_timeout_seconds=1,
                    max_tool_output_chars=1000, function_tool_type=FunctionTool,
                    enable_memory_output_tool=enabled)
                try:
                    self.assertEqual([tool.name for tool in tools], ["shell", "save_memory"] if enabled else ["shell"])
                    if not enabled:
                        continue
                    result = json.loads(await tools[1].on_invoke_tool(None, json.dumps(payload())))
                    self.assertTrue(result["saved"])
                    failed = json.loads(await tools[1].on_invoke_tool(None, json.dumps(payload("foreign"))))
                    self.assertFalse(failed["saved"])
                    self.assertEqual(json.loads((root / "memory_module_output.json").read_text()), payload())
                    self.assertEqual([call["saved"] for call in calls], [True, False])
                finally:
                    await executor.aclose()


class RunnerRecoveryTest(unittest.TestCase):
    def test_focused_agent_checkpoint_survives_actual_runner_outer_timeout(self):
        from agents import FunctionTool

        async def model_run(agent, agent_input, **kwargs):
            self.assertEqual(agent.instructions, AGENT_SYSTEM_INSTRUCTIONS)
            self.assertIsNone(kwargs["max_turns"])
            save = next(tool for tool in agent.tools if tool.name == "save_memory")
            await save.on_invoke_tool(None, json.dumps(payload()))
            await asyncio.sleep(2)

        class RunConfig:
            def __init__(self, *, call_model_input_filter=None, tool_execution=None):
                pass

        sdk = {name: (lambda **kwargs: SimpleNamespace(**kwargs)) for name in
               ("Agent", "ModelSettings", "OpenAIChatCompletionsModel", "Reasoning", "ToolExecutionConfig")}
        sdk.update(FunctionTool=FunctionTool, RunConfig=RunConfig,
                   Runner=SimpleNamespace(run=AsyncMock(side_effect=model_run)),
                   set_tracing_disabled=lambda **kwargs: None)
        config = OpenAISDKRunnerConfig(
            model="fixture", reasoning_effort="medium", timeout_seconds=0.05, max_turns=None,
            api_keys_env="FIXTURE_KEYS", api_key_env="FIXTURE_KEY", base_url="https://gateway.test/v1",
            tool_timeout_seconds=1, max_tool_output_chars=1000, system_instructions=AGENT_SYSTEM_INSTRUCTIONS,
            enable_memory_output_tool=True)
        with tempfile.TemporaryDirectory() as temp, \
                patch("memory_modules.oai_agents_sdk.load_agents_sdk", return_value=sdk), \
                patch("memory_modules.oai_agents_sdk.make_async_http_client", return_value=object()), \
                patch("memory_modules.oai_agents_sdk.AsyncOpenAI", return_value=SimpleNamespace(close=AsyncMock())):
            root = Path(temp)
            source(root)
            result = OpenAISDKRunner(config).run(sandbox_dir=root, user_prompt="Inspect sources")
            self.assertTrue(result.timed_out)
            self.assertEqual(result.error_kind, "attempt_timeout")
            self.assertEqual(json.loads((root / "memory_module_output.json").read_text()), payload())
            self.assertTrue(result.tool_calls[0]["saved"])


class RecoveryIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = fixtures.EvidenceFirstIntegrationTest()

    def test_enhanced_constructor_enables_tool_and_baseline_uses_original_system(self):
        for enabled in (False, True):
            memory = self.fixture.make_memory(self.root / str(enabled), enabled=enabled)
            with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner") as constructor, \
                    patch("memory_modules.codex.shutil.which", return_value=sys.executable):
                type(memory)(memory.memory_config["memory_params"])
            config = constructor.call_args.args[0]
            self.assertEqual(config.enable_memory_output_tool, enabled)
            self.assertEqual(config.system_instructions, AGENT_SYSTEM_INSTRUCTIONS if enabled else None)

    def test_final_json_response_becomes_agent_memory_without_second_attempt(self):
        memory = self.fixture.make_memory(self.root)
        memory.sdk_runner.run.return_value = OpenAISDKRunResult(final_output=json.dumps(payload()))
        with patch.object(memory, "_ensure_trajectory_summary", return_value=self.fixture.summary_result()), \
                patch.object(memory, "_hybrid_prefilter_query", return_value=self.fixture.prefilter), redirect_stderr(io.StringIO()):
            context = memory.query(fixtures.QUERY)
        self.assertTrue(context)
        memory.sdk_runner.run.assert_called_once()
        summary = json.loads((self.root / "traces/q1/attempt_001/summary.json").read_text())
        self.assertEqual(summary["memory_output_recovery"]["source"], "final_response")
        self.assertEqual(summary["retrieval_route"], "evidence_first_agent")
        self.assertEqual(summary["evidence_first_runtime_revision"], 2)

    def test_timeout_fallback_log_and_checkpoint_metadata_report_nonempty_evidence(self):
        memory = self.fixture.make_memory(self.root)
        log = io.StringIO()
        with patch.object(memory, "_ensure_trajectory_summary", return_value=self.fixture.summary_result()), \
                patch.object(memory, "_hybrid_prefilter_query", return_value=self.fixture.prefilter), \
                patch.object(memory, "_execute_prepared_attempt", side_effect=self.fixture.execution(timed_out=True)), \
                redirect_stderr(log):
            context = memory.query(fixtures.QUERY)
        self.assertTrue(context)
        self.assertIn("route=evidence_first_fallback", log.getvalue())
        self.assertIn("agent_status=attempt_timeout", log.getvalue())
        self.assertNotIn("returning empty memory", log.getvalue())
        meta = memory.post_query_hook(query=fixtures.QUERY, query_image=None, memory_context=context)
        self.assertEqual(meta["evidence_first"]["agent_status_after"], "attempt_timeout")

    def test_real_empty_evidence_is_explicit_after_prefilter_and_agent_failure(self):
        memory = self.fixture.make_memory(self.root, attempts=1)
        log = io.StringIO()
        with patch.object(memory, "_ensure_trajectory_summary", return_value=self.fixture.summary_result()), \
                patch.object(memory, "_hybrid_prefilter_query", side_effect=ValueError("fixture failure")), \
                patch.object(memory, "_execute_prepared_attempt", side_effect=self.fixture.execution(timed_out=True)), \
                redirect_stderr(log):
            context = memory.query(fixtures.QUERY)
        self.assertEqual(context, [])
        self.assertIn("route=evidence_first_empty memory_items=0 source_states=0", log.getvalue())
        meta = memory.post_query_hook(query=fixtures.QUERY, query_image=None, memory_context=context)
        self.assertEqual(meta["evidence_first"]["candidate_status"], "prefilter_unavailable")
        summary = json.loads((self.root / "traces/q1/attempt_001/summary.json").read_text())
        self.assertEqual(summary["memory_context_item_count"], 0)
        self.assertEqual(summary["retrieval_route"], "evidence_first_empty")


class DiagnosticTest(unittest.TestCase):
    def test_final_checkpoints_override_timeout_and_unfinished_traces_stay_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoints = root / "prompt_row_checkpoints"
            checkpoints.mkdir()
            for index, qid in enumerate(("fallback", "empty", "success")):
                row = {"question_id": qid, "memory_context": [] if qid == "empty" else
                       [{"type": "text", "value": "SECRET_SOURCE"}], "answer": "SECRET_ANSWER",
                       "memory_post_query_metadata": {"retrieval_route": "evidence_first_fallback"}}
                (checkpoints / f"{index:06d}.json").write_text(json.dumps({"row": row}))
            for qid in ("fallback", "empty", "inflight"):
                attempt = root / "query_traces" / qid / "attempt_001"
                attempt.mkdir(parents=True)
                (attempt / "summary.json").write_text(json.dumps({"status_after": "attempt_timeout", "tool_call_count": 8}))
                (attempt / "events.json").write_text(json.dumps({"tool_calls": [
                    {"tool": "shell", "command": "SECRET_COMMAND", "output": "apply_patch: command not found SECRET_KEY"}]}))
            partial = root / "query_traces/inflight/attempt_002"
            partial.mkdir()
            (partial / "summary.json").write_text("{partial")
            report = diagnose(root, inspect_events=True)
            self.assertEqual(report["completed_checkpoints"], 3)
            self.assertEqual(report["completed_empty_question_ids"], ["empty"])
            self.assertEqual(report["timeout_with_completed_memory"], ["fallback"])
            inflight = next(item for item in report["problem_questions"] if item["question_id"] == "inflight")
            self.assertEqual(inflight["delivery"], "uncheckpointed")
            self.assertIsNone(inflight["memory_context_item_count"])
            self.assertEqual(inflight["latest_agent_status"], "unknown")
            self.assertEqual(report["unreadable_files_may_be_in_progress"], 1)
            self.assertEqual(report["event_counts"]["apply_patch_missing"], 3)
            self.assertNotIn("SECRET_", json.dumps(report))


class RecoveryResumeTest(unittest.TestCase):
    def test_runtime_changes_preserve_manifest_identity_and_model_changes_do_not(self):
        from evaluation.prompt_checkpoints import build_prompt_manifest
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trajectories = root / "trajectories.jsonl"
            trajectories.write_text("{}\n")
            config = {"query_openai_sdk_params": {"model": "unchanged", "timeout_seconds": 1800,
                      "max_retries": 1, "api_max_retries": 2, "max_turns": None}}

            def manifest():
                return build_prompt_manifest(domain="enterprise", questions=[{"id": "q1"}], haystack={"q1": []},
                    trajectories_path=trajectories, memory_config=config, system_prompt="system",
                    shuffle_questions_seed=None, memory_context_max_tokens=200000)

            previous = manifest()
            config["query_openai_sdk_params"].update(timeout_seconds=1200, max_retries=2, api_max_retries=1)
            self.assertEqual(manifest(), previous)
            config["query_openai_sdk_params"]["model"] = "different"
            self.assertNotEqual(manifest(), previous)

    def test_resume_provenance_retains_original_source_and_records_updated_invocation(self):
        from evaluation.run_eval import parse_args, write_run_provenance
        argv = ["run_eval.py", "--data-root", "/unused", "--output-dir", "/unused", "--domain", "enterprise",
                "--method", "agentrunbook_c_v2", "--c-v2-navigation-mode", "semantic_top10", "--c-v2-evidence-first",
                "--openai-sdk-base-url", "https://gateway.test/v1", "--embedding-base-url", "https://gateway.test/v1"]
        with patch.object(sys, "argv", argv):
            args = parse_args()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run_provenance.json"
            old = {"source_snapshot_sha256": "old"}
            new = {"source_snapshot_sha256": "hotfix"}
            with patch("evaluation.run_eval._source_provenance", return_value=old):
                write_run_provenance(path=path, args=args, argv=argv, resume=False)
            previous = json.loads(path.read_text())
            # Also exercise resume of pre-hotfix provenance lacking per-invocation source.
            del previous["invocations"][0]["source"]
            path.write_text(json.dumps(previous))
            args.openai_sdk_timeout_seconds = 1200
            with patch("evaluation.run_eval._source_provenance", return_value=new):
                write_run_provenance(path=path, args=args, argv=argv, resume=True)
            result = json.loads(path.read_text())
            self.assertEqual(result["source"], old)
            self.assertEqual(result["invocations"][0], previous["invocations"][0])
            self.assertEqual(result["invocations"][1]["source"], new)

    def test_recovery_launcher_defaults_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            launcher = Path(__file__).resolve().parents[1] / "run_evidence_first_recovery_foreground.sh"
            shutil.copy2(launcher, root)
            (root / "run_evidence_first_foreground.sh").write_text(
                'printf "%s %s %s %s %s %s\\n" "$PROMPT_WORKERS" "$RETRIEVAL_TIMEOUT_SECONDS" '
                '"$RETRIEVAL_MAX_ATTEMPTS" "$RETRIEVAL_API_MAX_RETRIES" "$RESUME" "$RUN_DIR"\n')
            env = {"PATH": "/usr/bin:/bin", "RESUME": "1", "RUN_DIR": "/fixture/run"}
            result = subprocess.run(["bash", str(root / launcher.name)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "4 1200 2 1 1 /fixture/run")
            env.update(PROMPT_WORKERS="3", RETRIEVAL_TIMEOUT_SECONDS="900", RETRIEVAL_MAX_ATTEMPTS="1",
                       RETRIEVAL_API_MAX_RETRIES="0")
            result = subprocess.run(["bash", str(root / launcher.name)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "3 900 1 0 1 /fixture/run")


if __name__ == "__main__":
    unittest.main()
