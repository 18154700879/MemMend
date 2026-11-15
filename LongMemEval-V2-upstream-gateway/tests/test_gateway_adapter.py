from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from memory_modules.agentrunbook_c import AgentRunbookC, DEFAULT_QUERY_PROMPT
from memory_modules.codex import validate_memory_module_output_payload
from memory_modules.credential_pool import (
    CredentialPool,
    get_credential_pool,
    make_async_http_client,
    make_sync_http_client,
    redact_credentials,
)
from memory_modules.oai_agents_sdk import (
    ContextBudgetExceededError,
    ContextCompactionUnavailableError,
    OpenAISDKRunner,
    OpenAISDKRunnerConfig,
    ShellExecutor,
    classify_sdk_error,
    compact_model_input_items,
    configure_model_input_filter,
    make_sandbox_tools,
    normalize_openai_base_url,
    serialized_input_chars,
    _trim_head_tail,
)


ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION_PATH = ROOT / "memory_modules/assets/agentrunbook_c/INSTRUCTION.md"
SDK_RUNNER_PATH = ROOT / "memory_modules/oai_agents_sdk.py"
EXPECTED_PROMPT = (
    "You are acting as the query-time agent for AgentRunbook-C. "
    "Read the local files in this directory, especially INSTRUCTION.md and question.json. "
    "The local trajectories/ directory contains the current haystack for this evaluation item, "
    "and you must explore trajectories/ before returning your final result. "
    "If question.json refers to an image, view it carefully. "
    "Write your final result to memory_module_output.json as valid JSON. "
    "Use the local inspection helper under scripts/ when you need to inspect one trajectory, "
    "one state, one span, or match text within one trajectory quickly."
)


class UpstreamSemanticsTest(unittest.TestCase):
    def test_prompt_and_instruction_are_upstream_versions(self) -> None:
        self.assertEqual(DEFAULT_QUERY_PROMPT, EXPECTED_PROMPT)
        digest = hashlib.sha256(INSTRUCTION_PATH.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "6add63451d46ab786296963aef4cc36fcc63a83d9eba9b330d1ce6fd7b139a6c",
        )
        instruction = INSTRUCTION_PATH.read_text(encoding="utf-8")
        self.assertIn('"memory_markdown"', instruction)
        self.assertIn('"trajectory_spans"', instruction)
        self.assertIn("at most `20`", instruction)

    def test_output_validation_preserves_two_fields_and_twenty_state_limit(self) -> None:
        payload = {
            "memory_markdown": "evidence",
            "trajectory_spans": [
                {
                    "trajectory_id": "trajectory-1",
                    "start_state_index": 0,
                    "end_state_index": 19,
                }
            ],
            "ignored_extra": "upstream validation ignores unrelated top-level fields",
        }
        self.assertEqual(
            set(validate_memory_module_output_payload(payload)),
            {"memory_markdown", "trajectory_spans"},
        )
        payload["trajectory_spans"][0]["end_state_index"] = 20
        with self.assertRaisesRegex(RuntimeError, "state budget"):
            validate_memory_module_output_payload(payload)

    def test_gateway_diff_has_no_unrelated_retrieval_extensions(self) -> None:
        source = (ROOT / "evaluation/run_eval.py").read_text(encoding="utf-8")
        for forbidden in (
            "experience_notes",
            "premise_audit",
            "online_learning",
            "candidate_limit",
        ):
            self.assertNotIn(forbidden, source.lower())


class CodexGatewayRuntimeTest(unittest.TestCase):
    def _memory(self, root: Path, *, base_url: str = "https://gateway.test/v1") -> AgentRunbookC:
        questions = root / "questions.jsonl"
        questions.write_text(
            '{"id":"q1","question":"question","question_type":"static-environment"}\n',
            encoding="utf-8",
        )
        binary = root / "codex"
        binary.write_text("fake", encoding="utf-8")
        binary.chmod(0o755)
        params = {
            "questions_path": str(questions),
            "evidence_mode": "both",
            "workspace_dir": str(root / "workspace"),
            "query_codex_params": {
                "binary": str(binary),
                "model": "gpt-5.4-mini",
                "reasoning_effort": "xhigh",
                "timeout_seconds": 1800.0,
                "max_retries": 3,
                "provider": "lme_gateway",
                "base_url": base_url,
                "api_keys_env": "CODEX_TEST_KEYS",
                "api_key_env": "CODEX_TEST_KEY",
                "wire_api": "responses",
                "expected_version": "0.117.0",
                "extra_config": [],
                "extra_args": [],
            },
        }
        with patch.dict(os.environ, {"CODEX_TEST_KEYS": "secret-one,secret-two"}), patch(
            "memory_modules.codex.subprocess.run",
            return_value=SimpleNamespace(stdout="codex-cli 0.117.0\n", stderr=""),
        ):
            return AgentRunbookC(params)

    def test_provider_config_and_subprocess_environment_are_secret_safe(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            memory = self._memory(root)
            config = (memory.codex_home / "config.toml").read_text(encoding="utf-8")
            with patch.dict(os.environ, {"CODEX_TEST_KEYS": "secret-one,secret-two"}):
                first_env = memory._codex_subprocess_env()
                second_env = memory._codex_subprocess_env()
        self.assertIn('model_provider = "lme_gateway"', config)
        self.assertIn('base_url = "https://gateway.test/v1"', config)
        self.assertIn('env_key = "CODEX_TEST_KEY"', config)
        self.assertIn('wire_api = "responses"', config)
        self.assertNotIn("secret-one", config)
        self.assertNotIn("secret-two", config)
        self.assertEqual(first_env["CODEX_TEST_KEY"], "secret-one")
        self.assertEqual(second_env["CODEX_TEST_KEY"], "secret-two")
        self.assertEqual(first_env["CODEX_HOME"], str(memory.codex_home))
        saved = memory.memory_config["memory_params"]["query_codex_params"]
        self.assertEqual(saved["provider"], "lme_gateway")
        self.assertEqual(saved["wire_api"], "responses")
        self.assertNotIn("secret-one", json.dumps(saved))
        self.assertNotIn("secret-two", json.dumps(saved))

    def test_gateway_url_rejects_embedded_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(
            RuntimeError, "must not contain credentials"
        ):
            self._memory(Path(temp), base_url="https://name:secret@gateway.test/v1")

    def test_wrong_codex_version_fails_before_query(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","question_type":"static-environment"}\n',
                encoding="utf-8",
            )
            binary = root / "codex"
            binary.write_text("fake", encoding="utf-8")
            binary.chmod(0o755)
            params = {
                "questions_path": str(questions),
                "query_codex_params": {
                    "binary": str(binary),
                    "provider": "lme_gateway",
                    "base_url": "https://gateway.test/v1",
                    "api_keys_env": "CODEX_TEST_KEYS",
                    "api_key_env": "CODEX_TEST_KEY",
                    "wire_api": "responses",
                },
            }
            with patch.dict(os.environ, {"CODEX_TEST_KEYS": "secret"}), patch(
                "memory_modules.codex.subprocess.run",
                return_value=SimpleNamespace(stdout="codex-cli 0.148.0\n", stderr=""),
            ), self.assertRaisesRegex(RuntimeError, "0.117.0 is required"):
                AgentRunbookC(params)


class CredentialPoolTest(unittest.TestCase):
    def test_plural_pool_rotates_without_cross_role_fallback(self) -> None:
        env = {
            "ROLE_KEYS": "first, second\nthird",
            "ROLE_KEY": "unused",
            "OPENAI_API_KEY": "must-not-be-used",
        }
        with patch.dict(os.environ, env, clear=True):
            pool = CredentialPool(keys_env="ROLE_KEYS", single_env="ROLE_KEY")
            self.assertEqual([pool.next() for _ in range(4)], ["first", "second", "third", "first"])
            with self.assertRaisesRegex(RuntimeError, "MISSING_KEYS or MISSING_KEY"):
                CredentialPool(keys_env="MISSING_KEYS", single_env="MISSING_KEY")

    def test_named_pool_is_shared_across_clients(self) -> None:
        with patch.dict(os.environ, {"SHARED_KEYS": "one,two"}, clear=True), patch(
            "memory_modules.credential_pool._POOL_REGISTRY",
            {},
        ):
            first = get_credential_pool(keys_env="SHARED_KEYS", single_env="SHARED_KEY")
            second = get_credential_pool(keys_env="SHARED_KEYS", single_env="SHARED_KEY")
            self.assertIs(first, second)
            self.assertEqual([first.next(), second.next(), first.next()], ["one", "two", "one"])
            os.environ["SHARED_KEYS"] = "three,four"
            refreshed = get_credential_pool(keys_env="SHARED_KEYS", single_env="SHARED_KEY")
            self.assertIsNot(refreshed, first)
            self.assertEqual(refreshed.next(), "three")

    def test_error_redaction_replaces_only_role_credentials(self) -> None:
        with patch.dict(os.environ, {"ROLE_KEYS": "secret-one,secret-two"}, clear=True), patch(
            "memory_modules.credential_pool._POOL_REGISTRY",
            {},
        ):
            get_credential_pool(keys_env="ROLE_KEYS", single_env="ROLE_KEY")
            os.environ["ROLE_KEYS"] = "secret-three"
            redacted = redact_credentials(
                "request secret-one failed after secret-two then secret-three",
                keys_env="ROLE_KEYS",
                single_env="ROLE_KEY",
            )
        self.assertEqual(
            redacted,
            "request [REDACTED] failed after [REDACTED] then [REDACTED]",
        )

    def test_missing_credentials_error_does_not_include_other_secret_values(self) -> None:
        fake_secret = "must-never-appear"
        with patch.dict(os.environ, {"OPENAI_API_KEY": fake_secret}, clear=True):
            with self.assertRaises(RuntimeError) as raised:
                CredentialPool(keys_env="MISSING_KEYS", single_env="MISSING_KEY")
        self.assertNotIn(fake_secret, str(raised.exception))

    def test_sync_client_replaces_authorization_per_request(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers["Authorization"])
            return httpx.Response(200, json={"ok": True})

        with patch.dict(os.environ, {"SYNC_ROLE_KEYS": "alpha,beta"}, clear=True):
            client = make_sync_http_client(
                keys_env="SYNC_ROLE_KEYS",
                single_env="SYNC_ROLE_KEY",
                timeout=httpx.Timeout(5),
                transport=httpx.MockTransport(handler),
            )
            try:
                client.get("https://example.test/one", headers={"Authorization": "Bearer stale"})
                client.get("https://example.test/two")
            finally:
                client.close()
        self.assertEqual(seen, ["Bearer alpha", "Bearer beta"])

    def test_async_client_replaces_authorization_per_request(self) -> None:
        seen: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers["Authorization"])
            return httpx.Response(200, json={"ok": True})

        async def run() -> None:
            with patch.dict(os.environ, {"ASYNC_ROLE_KEY": "solo"}, clear=True):
                client = make_async_http_client(
                    keys_env="ASYNC_ROLE_KEYS",
                    single_env="ASYNC_ROLE_KEY",
                    timeout=httpx.Timeout(5),
                    transport=httpx.MockTransport(handler),
                )
                try:
                    await client.get("https://example.test/one")
                    await client.get("https://example.test/two")
                finally:
                    await client.aclose()

        asyncio.run(run())
        self.assertEqual(seen, ["Bearer solo", "Bearer solo"])


class ContextCompactionTest(unittest.TestCase):
    def test_head_tail_trim_never_exceeds_budget(self) -> None:
        for budget in (1, 10, 20, 100):
            with self.subTest(budget=budget):
                self.assertLessEqual(len(_trim_head_tail("x" * 1000, budget)), budget)

    def test_below_soft_limit_is_unchanged(self) -> None:
        items = [{"type": "message", "content": "short"}]
        compacted, metrics = compact_model_input_items(
            items,
            soft_limit_chars=1000,
            hard_limit_chars=2000,
            recent_tool_outputs=1,
            receipt_chars=100,
        )
        self.assertIs(compacted, items)
        self.assertEqual(metrics["compacted_items"], 0)

    def test_receipt_prefix_is_bounded_by_tiny_budget(self) -> None:
        items = [
            {
                "type": "function_call_output",
                "call_id": "call-id-longer-than-the-receipt-budget",
                "output": "x" * 500,
            }
        ]
        compacted, metrics = compact_model_input_items(
            items,
            soft_limit_chars=1,
            hard_limit_chars=1000,
            recent_tool_outputs=0,
            receipt_chars=20,
        )
        self.assertEqual(metrics["compacted_items"], 1)
        self.assertLessEqual(len(compacted[0]["output"]), 20)

    def test_old_outputs_compact_and_recent_outputs_remain_full(self) -> None:
        items = [
            {"type": "function_call_output", "call_id": str(i), "output": chr(97 + i) * 500}
            for i in range(6)
        ]
        compacted, metrics = compact_model_input_items(
            items,
            soft_limit_chars=100,
            hard_limit_chars=5000,
            recent_tool_outputs=4,
            receipt_chars=100,
        )
        self.assertTrue(compacted[0]["output"].startswith("[deterministic tool receipt]"))
        self.assertTrue(compacted[1]["output"].startswith("[deterministic tool receipt]"))
        self.assertEqual(compacted[2:], items[2:])
        self.assertEqual(metrics["compacted_items"], 2)
        self.assertLessEqual(len(compacted[0]["output"]), 100)
        self.assertLessEqual(len(compacted[1]["output"]), 100)
        twice, second_metrics = compact_model_input_items(
            compacted,
            soft_limit_chars=100,
            hard_limit_chars=5000,
            recent_tool_outputs=4,
            receipt_chars=100,
        )
        self.assertEqual(twice, compacted)
        self.assertEqual(second_metrics["compacted_items"], 0)
        self.assertLess(serialized_input_chars(compacted), serialized_input_chars(items))

        extended = compacted + [
            {"type": "function_call_output", "call_id": str(i), "output": "z" * 500}
            for i in range(6, 9)
        ]
        recompact, recompact_metrics = compact_model_input_items(
            extended,
            soft_limit_chars=100,
            hard_limit_chars=5000,
            recent_tool_outputs=2,
            receipt_chars=100,
        )
        self.assertEqual(recompact[:2], compacted[:2])
        self.assertTrue(recompact[2]["output"].startswith("[deterministic tool receipt]"))
        self.assertEqual(recompact[-2:], extended[-2:])
        self.assertEqual(recompact_metrics["compacted_items"], 5)

    def test_hard_limit_and_missing_hook_fail_closed(self) -> None:
        with self.assertRaises(ContextBudgetExceededError):
            compact_model_input_items(
                [{"type": "message", "content": "x" * 500}],
                soft_limit_chars=100,
                hard_limit_chars=200,
                recent_tool_outputs=0,
                receipt_chars=50,
            )

        class OldRunConfig:
            def __init__(self) -> None:
                pass

        with self.assertRaises(ContextCompactionUnavailableError):
            configure_model_input_filter(
                {},
                run_config_type=OldRunConfig,
                model_input_filter=object(),
                context_compaction_enabled=True,
                require_model_input_filter=True,
            )

    def test_error_classification(self) -> None:
        transport_error = RuntimeError("server error")
        transport_error.status_code = 503
        auth_error = RuntimeError("unauthorized")
        auth_error.status_code = 401
        cases = {
            "context_length_exceeded": RuntimeError("maximum context length is 272000 tokens"),
            "max_turns_exceeded": RuntimeError("Max turns (30) exceeded"),
            "context_budget_exceeded": ContextBudgetExceededError("too large"),
            "context_compaction_unavailable": ContextCompactionUnavailableError("missing"),
            "rate_limit_error": RuntimeError("rate limit reached"),
            "authentication_error": auth_error,
            "gateway_transport_error": transport_error,
            "tool_error": RuntimeError("tool error"),
        }
        for expected, error in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(classify_sdk_error(error), expected)
        api_connection_error = type("APIConnectionError", (RuntimeError,), {})
        self.assertEqual(
            classify_sdk_error(api_connection_error("connection failed")),
            "gateway_transport_error",
        )

    def test_base_url_normalization(self) -> None:
        self.assertEqual(
            normalize_openai_base_url("https://gateway.test/v1/chat/completions"),
            "https://gateway.test/v1",
        )
        self.assertEqual(
            normalize_openai_base_url("https://gateway.test/v1/?temporary=value#fragment"),
            "https://gateway.test/v1",
        )
        with self.assertRaisesRegex(RuntimeError, "must not contain credentials"):
            normalize_openai_base_url("https://user:secret@gateway.test/v1")

    def test_runner_uses_chat_completions_without_responses_tools(self) -> None:
        source = (ROOT / "memory_modules/oai_agents_sdk.py").read_text(encoding="utf-8")
        self.assertIn("OpenAIChatCompletionsModel", source)
        self.assertIn('set_tracing_disabled"](disabled=True)', source)
        self.assertNotIn("ShellTool", source)
        self.assertNotIn("ApplyPatchTool", source)
        self.assertNotIn("OpenAIProvider", source)
        self.assertNotIn("responses_transport", source)

    def test_unlimited_turns_are_passed_as_none_to_runner(self) -> None:
        class FakeRunConfig:
            def __init__(self, *, call_model_input_filter=None, tool_execution=None):
                self.call_model_input_filter = call_model_input_filter
                self.tool_execution = tool_execution

        class FakeFunctionTool:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeRunner:
            run = AsyncMock(return_value=SimpleNamespace(final_output="done"))

        class FakeAsyncOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            async def close(self):
                return None

        FakeRunner.run.reset_mock()
        fake_sdk = {
            "Agent": lambda **kwargs: SimpleNamespace(**kwargs),
            "FunctionTool": FakeFunctionTool,
            "ModelSettings": lambda **kwargs: SimpleNamespace(**kwargs),
            "OpenAIChatCompletionsModel": lambda **kwargs: SimpleNamespace(**kwargs),
            "Reasoning": lambda **kwargs: SimpleNamespace(**kwargs),
            "RunConfig": FakeRunConfig,
            "Runner": FakeRunner,
            "ToolExecutionConfig": lambda **kwargs: SimpleNamespace(**kwargs),
            "set_tracing_disabled": MagicMock(),
        }
        config = OpenAISDKRunnerConfig(
            model="gpt-test",
            reasoning_effort="medium",
            timeout_seconds=5,
            max_turns=None,
            api_keys_env="ROLE_KEYS",
            api_key_env="ROLE_KEY",
            base_url="https://gateway.test/v1",
            tool_timeout_seconds=5,
            max_tool_output_chars=1000,
            context_soft_limit_chars=1000,
            context_hard_limit_chars=2000,
        )
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            {"ROLE_KEY": "test-only"},
            clear=True,
        ), patch(
            "memory_modules.oai_agents_sdk.load_agents_sdk",
            return_value=fake_sdk,
        ), patch(
            "memory_modules.oai_agents_sdk.make_async_http_client",
            return_value=object(),
        ), patch(
            "memory_modules.oai_agents_sdk.AsyncOpenAI",
            FakeAsyncOpenAI,
        ):
            runner = OpenAISDKRunner(config)
            result = runner.run(sandbox_dir=Path(temp), user_prompt="inspect")

        self.assertEqual(result.final_output, "done")
        self.assertIsNone(FakeRunner.run.await_args.kwargs["max_turns"])
        fake_sdk["set_tracing_disabled"].assert_called_once_with(disabled=True)

    def test_runner_redacts_role_credentials_from_errors(self) -> None:
        secret = "retrieval-secret-that-must-not-persist"
        config = OpenAISDKRunnerConfig(
            model="gpt-test",
            reasoning_effort="medium",
            timeout_seconds=5,
            max_turns=None,
            api_keys_env="ROLE_KEYS",
            api_key_env="ROLE_KEY",
            base_url="https://gateway.test/v1",
            tool_timeout_seconds=5,
            max_tool_output_chars=1000,
            context_soft_limit_chars=1000,
            context_hard_limit_chars=2000,
        )
        with patch.dict(os.environ, {"ROLE_KEY": secret}, clear=True), patch(
            "memory_modules.oai_agents_sdk.load_agents_sdk",
            return_value={},
        ), patch.object(
            OpenAISDKRunner,
            "_run_agent",
            side_effect=RuntimeError(f"request failed with {secret}"),
        ):
            result = OpenAISDKRunner(config).run(
                sandbox_dir=ROOT,
                user_prompt="inspect",
            )
        self.assertNotIn(secret, result.error_detail or "")
        self.assertNotIn(secret, result.error_traceback)
        self.assertIn("[REDACTED]", result.error_detail or "")


class ShellExecutorTest(unittest.IsolatedAsyncioTestCase):
    async def test_tool_delegates_and_keeps_execution_in_sandbox(self) -> None:
        class FakeFunctionTool:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "subdir").mkdir()
            tools, executor = make_sandbox_tools(
                sandbox_dir=root,
                tool_calls=[],
                tool_timeout_seconds=5,
                max_tool_output_chars=24000,
                function_tool_type=FakeFunctionTool,
            )
            try:
                text = await tools[0].on_invoke_tool(
                    None,
                    '{"command":"pwd","cwd":"subdir"}',
                )
                self.assertIn(str((root / "subdir").resolve()), text)
                with self.assertRaisesRegex(RuntimeError, "parent traversal"):
                    executor.resolve_cwd("../outside")
                for command in (
                    "(cd subdir && pwd)",
                    "cd subdir",
                    "command cd subdir",
                    "HOME=/tmp cd subdir",
                    "echo before && `cd subdir`",
                ):
                    rejected = await tools[0].on_invoke_tool(
                        None,
                        json.dumps({"command": command, "cwd": None}),
                    )
                    self.assertIn("shell-level cd is disabled", rejected)
            finally:
                await executor.aclose()

    async def test_symlink_cwd_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as outside:
            root = Path(temp)
            (root / "escape").symlink_to(Path(outside), target_is_directory=True)
            executor = ShellExecutor(
                sandbox_dir=root,
                tool_calls=[],
                tool_timeout_seconds=5,
                max_tool_output_chars=1000,
            )
            with self.assertRaisesRegex(RuntimeError, "escapes"):
                executor.resolve_cwd("escape")
            await executor.aclose()

    async def test_large_output_is_bounded_and_saved(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            executor = ShellExecutor(
                sandbox_dir=root,
                tool_calls=[],
                tool_timeout_seconds=5,
                max_tool_output_chars=1000,
            )
            result = await executor.run_command(
                "python -c \"import sys; print('HEAD' + 'A'*4000 + 'TAIL'); "
                "print('ERRHEAD' + 'Z'*4000 + 'ERRTAIL', file=sys.stderr)\""
            )
            self.assertLessEqual(len(result.text), 1000)
            self.assertIn("HEAD", result.text)
            self.assertIn("ERRTAIL", result.text)
            self.assertIn("full output saved", result.text)
            self.assertIn(".tool_outputs/", result.text)
            self.assertEqual(len(list((root / ".tool_outputs").iterdir())), 2)
            await executor.aclose()

    async def test_timeout_terminates_process(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            executor = ShellExecutor(
                sandbox_dir=Path(temp),
                tool_calls=[],
                tool_timeout_seconds=0.05,
                max_tool_output_chars=1000,
            )
            result = await executor.run_command("sleep 5")
            self.assertTrue(result.timed_out)
            self.assertIsNotNone(result.returncode)
            self.assertEqual(executor._live_processes, set())
            await executor.aclose()

    async def test_cancellation_terminates_process(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            executor = ShellExecutor(
                sandbox_dir=Path(temp),
                tool_calls=[],
                tool_timeout_seconds=10,
                max_tool_output_chars=1000,
            )
            task = asyncio.create_task(executor.run_command("sleep 5"))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(executor._live_processes, set())
            await executor.aclose()

    async def test_credentials_are_not_inherited_by_shell(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(
                os.environ,
                {"RETRIEVAL_AGENT_API_KEYS": "secret-value", "SAFE_VALUE": "visible"},
                clear=False,
            ):
                executor = ShellExecutor(
                    sandbox_dir=Path(temp),
                    tool_calls=[],
                    tool_timeout_seconds=5,
                    max_tool_output_chars=1000,
                )
                self.assertNotIn("RETRIEVAL_AGENT_API_KEYS", executor.env)
                self.assertEqual(executor.env["SAFE_VALUE"], "visible")
                result = await executor.run_command("env")
                self.assertNotIn("secret-value", result.text)
                self.assertIn("SAFE_VALUE=visible", result.text)
                await executor.aclose()


if __name__ == "__main__":
    unittest.main()
