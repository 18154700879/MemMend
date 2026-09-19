from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from evaluation.harness import (
    build_extra_body,
    count_memory_context_tokens,
    create_async_client,
    generate_all_reader_outputs,
    make_eval_config,
)
from evaluation.qa_eval_metrics import llm_abstention_checker
from evaluation.run_eval import (
    build_memory_config,
    _redacted_argv,
    _source_provenance,
    openai_sdk_query_params,
    parse_args,
    parse_optional_positive_int,
    resolve_c_v2_navigation_mode,
    write_run_provenance,
)
from leaderboard.submission_utils import SubmissionError, validate_model_fields
from memory_modules.agentrunbook_c_v2 import AgentRunbookCV2


class EvaluationGatewayConfigTest(unittest.TestCase):
    def make_args(self) -> SimpleNamespace:
        return SimpleNamespace(
            method="agentrunbook_c_v2",
            domain="enterprise",
            tier="small",
            reader_model="userprofile_reader_2",
            reader_max_concurrent_requests=4,
            prompt_build_max_workers=8,
            codex_binary="codex",
            codex_model="gpt-5.4-mini",
            codex_reasoning_effort="xhigh",
            codex_timeout_seconds=1800.0,
            codex_max_retries=3,
            codex_provider="lme_gateway",
            codex_base_url="https://gateway.test/v1",
            codex_api_keys_env="RETRIEVAL_AGENT_API_KEYS",
            codex_api_key_env="CODEX_GATEWAY_API_KEY",
            codex_wire_api="responses",
            codex_home=None,
            openai_sdk_model="gpt-5.4-mini",
            openai_sdk_reasoning_effort="medium",
            openai_sdk_timeout_seconds=None,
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
            embedding_model="userprofile_gotchas",
            embedding_base_url="https://gateway.test/v1",
            embedding_api_keys_env="EMBEDDING_API_KEYS",
            embedding_api_key_env="EMBEDDING_API_KEY",
            c_v2_navigation_mode=None,
            c_v2_trajectory_prefilter=False,
            c_v2_prefilter_label_aware=False,
            c_v2_prefilter_top_k=18,
            c_v2_prefilter_max_trajectory_chars=16000,
            c_v2_prefilter_batch_size=8,
            c_v2_prefilter_evidence_slicing=False,
            c_v2_prefilter_slice_radius=1,
            c_v2_prefilter_slice_top_k=12,
            c_v2_prefilter_slices_per_trajectory=3,
            c_v2_prefilter_slice_max_chars=6000,
            c_v2_reader_evidence_packet=False,
            c_v2_reader_packet_max_items=12,
            c_v2_reader_packet_max_item_chars=6000,
            c_v2_reader_packet_max_total_chars=72000,
            evaluator_model="gpt-5.2",
            evaluator_base_url="https://gateway.test/v1",
            evaluator_api_keys_env="EVALUATOR_API_KEYS",
            evaluator_api_key_env="EVALUATOR_API_KEY",
            evaluator_reasoning_effort="medium",
            evaluator_max_completion_tokens=4096,
            evaluator_timeout_seconds=100.0,
            reader_timeout_seconds=123.0,
        )

    def test_optional_max_turns_parser(self) -> None:
        self.assertIsNone(parse_optional_positive_int("none"))
        self.assertIsNone(parse_optional_positive_int("NULL"))
        self.assertEqual(parse_optional_positive_int("40"), 40)
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_optional_positive_int("0")

    def test_sdk_timeout_can_override_reasoning_effort_default(self) -> None:
        args = self.make_args()
        self.assertEqual(openai_sdk_query_params(args)["timeout_seconds"], 800.0)
        args.openai_sdk_timeout_seconds = 1800.0
        self.assertEqual(openai_sdk_query_params(args)["timeout_seconds"], 1800.0)

    def test_sdk_timeout_cli_rejects_non_positive_value(self) -> None:
        argv = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--openai-sdk-timeout-seconds",
            "0",
        ]
        with patch.object(os.sys, "argv", argv), patch(
            "sys.stderr"
        ), self.assertRaises(SystemExit) as raised:
            parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_label_aware_cli_requires_base_prefilter(self) -> None:
        argv = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--c-v2-prefilter-label-aware",
        ]
        with patch.object(os.sys, "argv", argv), patch(
            "sys.stderr"
        ), self.assertRaises(SystemExit) as raised:
            parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_evidence_slicing_cli_requires_base_prefilter(self) -> None:
        argv = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--c-v2-prefilter-evidence-slicing",
        ]
        with patch.object(os.sys, "argv", argv), patch(
            "sys.stderr"
        ), self.assertRaises(SystemExit) as raised:
            parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_evidence_slicing_cli_validates_numeric_budgets(self) -> None:
        argv = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--c-v2-trajectory-prefilter",
            "--c-v2-prefilter-evidence-slicing",
            "--c-v2-prefilter-slice-radius",
            "-1",
        ]
        with patch.object(os.sys, "argv", argv), patch(
            "sys.stderr"
        ), self.assertRaises(SystemExit) as raised:
            parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_reader_packet_cli_requires_prefilter_and_slicing(self) -> None:
        base = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--c-v2-reader-evidence-packet",
        ]
        for extra in ([], ["--c-v2-trajectory-prefilter"]):
            with patch.object(os.sys, "argv", [*base, *extra]), patch(
                "sys.stderr"
            ), self.assertRaises(SystemExit) as raised:
                parse_args()
            self.assertEqual(raised.exception.code, 2)

    def test_reader_packet_cli_validates_positive_budgets(self) -> None:
        argv = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--c-v2-trajectory-prefilter",
            "--c-v2-prefilter-evidence-slicing",
            "--c-v2-reader-evidence-packet",
            "--c-v2-reader-packet-max-total-chars",
            "0",
        ]
        with patch.object(os.sys, "argv", argv), patch(
            "sys.stderr"
        ), self.assertRaises(SystemExit) as raised:
            parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_resume_prompt_build_cli_is_explicit(self) -> None:
        argv = [
            "run_eval.py",
            "--data-root",
            "/tmp/data",
            "--domain",
            "enterprise",
            "--method",
            "agentrunbook_c_v2",
            "--output-dir",
            "/tmp/output",
            "--openai-sdk-base-url",
            "https://gateway.test/v1",
            "--resume-prompt-build",
        ]
        with patch.object(os.sys, "argv", argv):
            args = parse_args()
        self.assertTrue(args.resume_prompt_build)

    def test_official_codex_lane_builds_secret_free_provider_config(self) -> None:
        args = self.make_args()
        args.method = "agentrunbook_c"
        with tempfile.TemporaryDirectory() as temp:
            config = build_memory_config(args, Path(temp))
        self.assertEqual(config["memory_type"], "agentrunbook_c")
        codex = config["memory_params"]["query_codex_params"]
        self.assertEqual(codex["model"], "gpt-5.4-mini")
        self.assertEqual(codex["reasoning_effort"], "xhigh")
        self.assertEqual(codex["timeout_seconds"], 1800.0)
        self.assertEqual(codex["max_retries"], 3)
        self.assertEqual(codex["provider"], "lme_gateway")
        self.assertEqual(codex["base_url"], "https://gateway.test/v1")
        self.assertEqual(codex["api_keys_env"], "RETRIEVAL_AGENT_API_KEYS")
        self.assertEqual(codex["api_key_env"], "CODEX_GATEWAY_API_KEY")
        self.assertEqual(codex["wire_api"], "responses")
        self.assertNotIn("secret", json.dumps(codex).lower())

    def test_c_v2_config_has_only_upstream_keys_plus_adapter_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            data_root = Path(temp)
            config = build_memory_config(self.make_args(), data_root)
        self.assertEqual(config["memory_type"], "agentrunbook_c_v2")
        self.assertEqual(
            set(config["memory_params"]),
            {
                "questions_path",
                "evidence_mode",
                "trajectory_pool_root",
                "navigation_mode",
                "query_openai_sdk_params",
            },
        )
        sdk = config["memory_params"]["query_openai_sdk_params"]
        self.assertEqual(sdk, openai_sdk_query_params(self.make_args()))
        self.assertEqual(sdk["transport"], "chat_completions")
        self.assertIsNone(sdk["max_turns"])
        self.assertEqual(sdk["max_tool_output_chars"], 24000)
        self.assertEqual(sdk["timeout_seconds"], 800.0)
        self.assertEqual(sdk["api_max_retries"], 2)
        self.assertEqual(sdk["context_soft_limit_chars"], 500000)
        self.assertEqual(sdk["context_hard_limit_chars"], 750000)

    def test_c_v2_navigation_modes_build_matched_configs(self) -> None:
        configs = {}
        for mode in ("agent_only", "semantic_top10", "label_aware_top10"):
            args = self.make_args()
            args.c_v2_navigation_mode = mode
            with tempfile.TemporaryDirectory() as temp:
                configs[mode] = build_memory_config(args, Path(temp))["memory_params"]

        self.assertEqual(configs["agent_only"]["navigation_mode"], "agent_only")
        self.assertNotIn("embedding_params", configs["agent_only"])
        self.assertNotIn("hybrid_prefilter_params", configs["agent_only"])
        for mode in ("semantic_top10", "label_aware_top10"):
            self.assertEqual(configs[mode]["navigation_mode"], mode)
            self.assertEqual(configs[mode]["hybrid_prefilter_params"]["top_k"], 10)
        self.assertNotIn("label_aware", configs["semantic_top10"]["hybrid_prefilter_params"])
        self.assertTrue(configs["label_aware_top10"]["hybrid_prefilter_params"]["label_aware"])

    def test_c_v2_navigation_mode_resolves_legacy_flags_and_rejects_conflicts(self) -> None:
        args = self.make_args()
        self.assertEqual(resolve_c_v2_navigation_mode(args), "agent_only")
        args.c_v2_trajectory_prefilter = True
        self.assertEqual(resolve_c_v2_navigation_mode(args), "semantic_top10")
        args.c_v2_prefilter_label_aware = True
        self.assertEqual(resolve_c_v2_navigation_mode(args), "label_aware_top10")
        args.c_v2_navigation_mode = "agent_only"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            resolve_c_v2_navigation_mode(args)

    def test_c_v2_prefilter_config_is_opt_in(self) -> None:
        args = self.make_args()
        args.c_v2_trajectory_prefilter = True
        with tempfile.TemporaryDirectory() as temp:
            config = build_memory_config(args, Path(temp))
        params = config["memory_params"]
        self.assertEqual(
            params["embedding_params"],
            {
                "model": "userprofile_gotchas",
                "base_url": "https://gateway.test/v1",
                "api_keys_env": "EMBEDDING_API_KEYS",
                "api_key_env": "EMBEDDING_API_KEY",
                "api_key_file": None,
                "max_input_tokens": 4096,
                "query_instruction": (
                    "Given a question about past agent trajectories, retrieve relevant memory "
                    "entries that help answer it."
                ),
            },
        )
        self.assertEqual(
            params["hybrid_prefilter_params"],
            {"enabled": True, "top_k": 18, "max_trajectory_chars": 16000, "batch_size": 8},
        )
        self.assertNotIn("experience_notes_params", params)
        self.assertNotIn("label_aware", params["hybrid_prefilter_params"])

    def test_c_v2_label_aware_config_is_independently_opt_in(self) -> None:
        args = self.make_args()
        args.c_v2_trajectory_prefilter = True
        args.c_v2_prefilter_label_aware = True
        args.c_v2_prefilter_top_k = 10
        with tempfile.TemporaryDirectory() as temp:
            config = build_memory_config(args, Path(temp))
        params = config["memory_params"]
        self.assertEqual(
            params["hybrid_prefilter_params"],
            {
                "enabled": True,
                "top_k": 10,
                "max_trajectory_chars": 16000,
                "batch_size": 8,
                "label_aware": True,
            },
        )

    def test_c_v2_evidence_slicing_config_is_independently_opt_in(self) -> None:
        args = self.make_args()
        args.c_v2_trajectory_prefilter = True
        args.c_v2_prefilter_evidence_slicing = True
        with tempfile.TemporaryDirectory() as temp:
            config = build_memory_config(args, Path(temp))
        self.assertEqual(
            config["memory_params"]["hybrid_prefilter_params"],
            {
                "enabled": True,
                "top_k": 18,
                "max_trajectory_chars": 16000,
                "batch_size": 8,
                "evidence_slicing": True,
                "slice_radius": 1,
                "slice_top_k": 12,
                "slices_per_trajectory": 3,
                "slice_max_chars": 6000,
            },
        )

    def test_c_v2_reader_packet_config_is_independently_opt_in(self) -> None:
        args = self.make_args()
        args.c_v2_trajectory_prefilter = True
        args.c_v2_prefilter_evidence_slicing = True
        args.c_v2_reader_evidence_packet = True
        with tempfile.TemporaryDirectory() as temp:
            config = build_memory_config(args, Path(temp))
        params = config["memory_params"]
        self.assertEqual(
            params["reader_evidence_packet_params"],
            {
                "enabled": True,
                "schema_version": 2,
                "max_items": 12,
                "max_item_chars": 6000,
                "max_total_chars": 72000,
            },
        )
        with patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
            "memory_modules.codex.shutil.which", return_value=os.sys.executable
        ):
            memory = AgentRunbookCV2(params)
        self.assertEqual(
            memory.memory_config["memory_params"]["reader_evidence_packet_params"],
            params["reader_evidence_packet_params"],
        )

    def test_evaluator_config_forwards_distinct_pool(self) -> None:
        config = make_eval_config(self.make_args())
        self.assertEqual(config["evaluator_api_keys_env"], "EVALUATOR_API_KEYS")
        self.assertEqual(config["evaluator_api_key_env"], "EVALUATOR_API_KEY")
        self.assertNotIn("RETRIEVAL_AGENT_API_KEYS", config.values())

    def test_memory_context_counting_does_not_require_torch(self) -> None:
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: list(text)
        with patch(
            "evaluation.harness.get_memory_context_tokenizer",
            return_value=tokenizer,
        ):
            count = count_memory_context_tokens(
                [
                    {"type": "text", "value": "abcd"},
                    {"type": "image", "value": "unused.png"},
                ],
                [None, object()],
            )
        self.assertEqual(count, 2004)
        tokenizer.encode.assert_called_once_with("abcd", add_special_tokens=False)

    def test_memory_context_counting_has_dependency_free_fallback(self) -> None:
        with patch(
            "evaluation.harness.get_memory_context_tokenizer",
            return_value=None,
        ):
            count = count_memory_context_tokens(
                [{"type": "text", "value": "abcdef"}],
                [None],
            )
        self.assertEqual(count, 3)

    def test_reader_retries_empty_text_without_aborting_batch(self) -> None:
        args = SimpleNamespace(
            reader_max_concurrent_requests=1,
            base_url="https://gateway.test/v1",
            api_keys_env="READER_API_KEYS",
            api_key_env="READER_API_KEY",
            api_key_file=None,
            timeout_seconds=123.0,
        )
        responses = [
            RuntimeError("Model returned empty text"),
            ("\\boxed{answer}", {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}),
        ]

        async def fake_call(*_args, **_kwargs):
            result = responses.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        fake_client = MagicMock()
        fake_client.close = AsyncMock()
        with patch(
            "evaluation.harness.create_async_client",
            return_value=fake_client,
        ), patch(
            "evaluation.harness.call_reader_model_async",
            side_effect=fake_call,
        ) as call_reader, patch(
            "evaluation.harness.asyncio.sleep",
            new=AsyncMock(),
        ):
            outputs = asyncio.run(
                generate_all_reader_outputs(
                    args,
                    [{"question_id": "q1", "messages": []}],
                )
            )

        self.assertEqual(call_reader.await_count, 2)
        self.assertEqual(outputs["q1"]["response_raw"], "\\boxed{answer}")
        fake_client.close.assert_awaited_once_with()

    def test_reader_client_uses_reader_pool_and_timeout(self) -> None:
        fake_http_client = object()
        with patch(
            "evaluation.harness.make_async_http_client",
            return_value=fake_http_client,
        ) as make_http, patch("evaluation.harness.AsyncOpenAI") as openai:
            create_async_client(
                "https://gateway.test/v1/",
                "READER_API_KEYS",
                "READER_API_KEY",
                None,
                123.0,
            )
        make_http.assert_called_once()
        kwargs = make_http.call_args.kwargs
        self.assertEqual(kwargs["keys_env"], "READER_API_KEYS")
        self.assertEqual(kwargs["single_env"], "READER_API_KEY")
        openai.assert_called_once()
        self.assertEqual(openai.call_args.kwargs["api_key"], "credential-pool-managed")
        self.assertEqual(openai.call_args.kwargs["http_client"], fake_http_client)
        timeout = openai.call_args.kwargs["timeout"]
        self.assertEqual(timeout.read, 123.0)
        self.assertEqual(timeout.connect, 15.0)

    def test_judge_uses_distinct_pool_and_closes_client(self) -> None:
        fake_http_client = object()
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"label": 1}'))]
        )
        with patch(
            "evaluation.qa_eval_metrics.make_sync_http_client",
            return_value=fake_http_client,
        ) as make_http, patch(
            "openai.OpenAI",
            return_value=fake_client,
        ) as openai:
            result = llm_abstention_checker(
                "The premise is wrong.",
                "The premise is wrong.",
                question_item={"question": "What happened?"},
                evaluator_model="gpt-5.2",
                evaluator_base_url="https://gateway.test/v1/",
                evaluator_api_keys_env="EVALUATOR_API_KEYS",
                evaluator_api_key_env="EVALUATOR_API_KEY",
                evaluator_timeout_seconds=123.0,
            )
        self.assertTrue(result)
        make_http.assert_called_once()
        kwargs = make_http.call_args.kwargs
        self.assertEqual(kwargs["keys_env"], "EVALUATOR_API_KEYS")
        self.assertEqual(kwargs["single_env"], "EVALUATOR_API_KEY")
        openai.assert_called_once()
        self.assertEqual(openai.call_args.kwargs["api_key"], "credential-pool-managed")
        self.assertEqual(openai.call_args.kwargs["http_client"], fake_http_client)
        timeout = openai.call_args.kwargs["timeout"]
        self.assertEqual(timeout.read, 123.0)
        self.assertEqual(timeout.connect, 15.0)
        fake_client.close.assert_called_once_with()

    def test_reader_alias_gets_qwen_thinking_control(self) -> None:
        args = SimpleNamespace(
            base_url="https://gateway.test/v1",
            model="userprofile_reader_2",
            reader_enable_thinking=False,
            top_k=20,
            repetition_penalty=None,
        )
        self.assertEqual(
            build_extra_body(args)["chat_template_kwargs"],
            {"enable_thinking": False},
        )

    def test_submission_validation_accepts_reader_deployment_alias(self) -> None:
        validate_model_fields(
            Path("run"),
            {"model": "userprofile_reader_2", "evaluator_model": "gpt-5.2"},
        )
        with self.assertRaisesRegex(SubmissionError, "qwen3.5-9b"):
            validate_model_fields(
                Path("run"),
                {"model": "another-reader", "evaluator_model": "gpt-5.2"},
            )

    def test_run_provenance_redacts_direct_keys_and_appends_resume(self) -> None:
        args = self.make_args()
        args.openai_sdk_timeout_seconds = 1800.0
        argv = [
            "run_eval.py",
            "--reader-api-key",
            "reader-secret",
            "--token=allowed-non-key-option",
            "--evaluator-api-key=judge-secret",
            "--reader-api-key-env",
            "READER_API_KEY",
        ]
        self.assertEqual(
            _redacted_argv(argv),
            [
                "run_eval.py",
                "--reader-api-key",
                "<redacted>",
                "--token=allowed-non-key-option",
                "--evaluator-api-key=<redacted>",
                "--reader-api-key-env",
                "READER_API_KEY",
            ],
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run_provenance.json"
            with patch(
                "evaluation.run_eval._source_provenance",
                return_value={"hash": "one"},
            ):
                write_run_provenance(path=path, args=args, argv=argv, resume=False)
            first = json.loads(path.read_text(encoding="utf-8"))
            args.openai_sdk_timeout_seconds = 900.0
            write_run_provenance(path=path, args=args, argv=argv, resume=True)
            resumed = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(first["source"], {"hash": "one"})
        self.assertEqual(first["navigation_mode"], "agent_only")
        self.assertEqual(len(resumed["invocations"]), 2)
        self.assertEqual(
            resumed["invocations"][1]["runtime_policy"]["retrieval_timeout_seconds"],
            900.0,
        )
        self.assertEqual(
            resumed["invocations"][0]["reader_canonical_model"],
            "Qwen/Qwen3.5-9B",
        )
        self.assertNotIn("reader-secret", json.dumps(resumed))
        self.assertNotIn("judge-secret", json.dumps(resumed))

    def test_run_provenance_rejects_navigation_mode_change_on_resume(self) -> None:
        args = self.make_args()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run_provenance.json"
            with patch("evaluation.run_eval._source_provenance", return_value={}):
                write_run_provenance(
                    path=path,
                    args=args,
                    argv=["run_eval.py"],
                    resume=False,
                )
            args.c_v2_navigation_mode = "semantic_top10"
            with self.assertRaisesRegex(RuntimeError, "navigation mode"):
                write_run_provenance(
                    path=path,
                    args=args,
                    argv=["run_eval.py"],
                    resume=True,
                )

    def test_run_provenance_omits_navigation_mode_for_other_methods(self) -> None:
        args = self.make_args()
        args.method = "no_retrieval"
        args.c_v2_navigation_mode = "label_aware_top10"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run_provenance.json"
            with patch("evaluation.run_eval._source_provenance", return_value={}):
                write_run_provenance(
                    path=path,
                    args=args,
                    argv=["run_eval.py"],
                    resume=False,
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertIsNone(payload["navigation_mode"])
        self.assertIsNone(payload["invocations"][0]["navigation_mode"])

    def test_source_provenance_hash_is_deterministic_and_content_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "evaluation" / "module.py"
            source.parent.mkdir()
            source.write_text("first\n", encoding="utf-8")
            with patch("evaluation.run_eval.subprocess.run", side_effect=OSError):
                first = _source_provenance(root)
                second = _source_provenance(root)
                source.write_text("second\n", encoding="utf-8")
                changed = _source_provenance(root)
        self.assertEqual(first, second)
        self.assertEqual(first["source_snapshot_file_count"], 1)
        self.assertIsNone(first["git_head"])
        self.assertIsNone(first["git_dirty"])
        self.assertNotEqual(
            first["source_snapshot_sha256"],
            changed["source_snapshot_sha256"],
        )

    def test_c_v2_round_trips_gateway_policy(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            {"RETRIEVAL_AGENT_API_KEY": "test-only"},
            clear=False,
        ), patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
            "memory_modules.codex.shutil.which",
            return_value=os.sys.executable,
        ):
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","answer":"answer"}\n',
                encoding="utf-8",
            )
            params = {
                "questions_path": str(questions),
                "evidence_mode": "both",
                "trajectory_pool_root": None,
                "query_openai_sdk_params": openai_sdk_query_params(self.make_args()),
            }
            memory = AgentRunbookCV2(params)
        saved = memory.memory_config["memory_params"]
        self.assertEqual(
            set(saved),
            {
                "questions_path",
                "evidence_mode",
                "trajectory_pool_root",
                "navigation_mode",
                "query_openai_sdk_params",
            },
        )
        self.assertIsNone(saved["trajectory_pool_root"])
        sdk = saved["query_openai_sdk_params"]
        self.assertEqual(sdk["base_url"], "https://gateway.test/v1")
        self.assertEqual(sdk["api_keys_env"], "RETRIEVAL_AGENT_API_KEYS")
        self.assertEqual(sdk["api_key_env"], "RETRIEVAL_AGENT_API_KEY")
        self.assertEqual(sdk["transport"], "chat_completions")
        self.assertIsNone(sdk["max_turns"])
        self.assertFalse(memory.hybrid_prefilter_enabled)
        self.assertFalse(hasattr(memory, "prefilter_query_prompt"))

    def test_c_v2_round_trips_enabled_prefilter(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            {"RETRIEVAL_AGENT_API_KEY": "test-only"},
            clear=False,
        ), patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
            "memory_modules.codex.shutil.which",
            return_value=os.sys.executable,
        ):
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","answer":"answer"}\n',
                encoding="utf-8",
            )
            args = self.make_args()
            args.c_v2_trajectory_prefilter = True
            params = build_memory_config(args, root)["memory_params"]
            memory = AgentRunbookCV2(params)
        saved = memory.memory_config["memory_params"]
        self.assertEqual(saved["hybrid_prefilter_params"]["top_k"], 18)
        self.assertEqual(saved["hybrid_prefilter_params"]["max_trajectory_chars"], 16000)
        self.assertEqual(saved["hybrid_prefilter_params"]["batch_size"], 8)
        self.assertEqual(saved["embedding_params"]["api_keys_env"], "EMBEDDING_API_KEYS")
        self.assertNotIn("label_aware", saved["hybrid_prefilter_params"])
        self.assertFalse(memory.label_aware_prefilter_enabled)
        self.assertIn("retrieval_hints.json", memory.prefilter_query_prompt)
        self.assertNotIn("retrieval_hints.json", memory.codex_prompt)

    def test_c_v2_round_trips_evidence_slicing(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            {"RETRIEVAL_AGENT_API_KEY": "test-only"},
            clear=False,
        ), patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
            "memory_modules.codex.shutil.which",
            return_value=os.sys.executable,
        ):
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","answer":"answer"}\n',
                encoding="utf-8",
            )
            args = self.make_args()
            args.c_v2_trajectory_prefilter = True
            args.c_v2_prefilter_evidence_slicing = True
            params = build_memory_config(args, root)["memory_params"]
            memory = AgentRunbookCV2(params)
        saved = memory.memory_config["memory_params"]["hybrid_prefilter_params"]
        self.assertTrue(memory.evidence_slicing_enabled)
        self.assertEqual(saved["slice_radius"], 1)
        self.assertEqual(saved["slice_top_k"], 12)
        self.assertEqual(saved["slices_per_trajectory"], 3)
        self.assertEqual(saved["slice_max_chars"], 6000)
        self.assertIn("evidence_slices", memory.prefilter_query_prompt)

    def test_c_v2_round_trips_label_aware_prefilter(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            {"RETRIEVAL_AGENT_API_KEY": "test-only"},
            clear=False,
        ), patch("memory_modules.agentrunbook_c_v2.OaiAgentsSDKRunner"), patch(
            "memory_modules.codex.shutil.which",
            return_value=os.sys.executable,
        ):
            root = Path(temp)
            questions = root / "questions.jsonl"
            questions.write_text(
                '{"id":"q1","question":"question","answer":"answer"}\n',
                encoding="utf-8",
            )
            args = self.make_args()
            args.c_v2_trajectory_prefilter = True
            args.c_v2_prefilter_label_aware = True
            args.c_v2_prefilter_top_k = 10
            params = build_memory_config(args, root)["memory_params"]
            memory = AgentRunbookCV2(params)
        saved = memory.memory_config["memory_params"]
        self.assertTrue(memory.label_aware_prefilter_enabled)
        self.assertEqual(saved["hybrid_prefilter_params"]["top_k"], 10)
        self.assertTrue(saved["hybrid_prefilter_params"]["label_aware"])


class LauncherTest(unittest.TestCase):
    def test_official_codex_launcher_is_isolated_and_foreground(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "run_agentrunbook_c_codex_foreground.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("--method agentrunbook_c", launcher)
        self.assertIn("Codex CLI 0.117.0 is required", launcher)
        self.assertIn("CODEX_GATEWAY_WIRE_API=${CODEX_GATEWAY_WIRE_API:-responses}", launcher)
        self.assertIn("RUN_SUFFIX=agentrunbook_c_codex-v0117", launcher)
        self.assertIn(
            "CODEX_GATEWAY_API_KEY=${CODEX_GATEWAY_API_KEY:-${RETRIEVAL_AGENT_API_KEY:-}}",
            launcher,
        )
        self.assertIn('exec python3 -u evaluation/run_eval.py "${RUN_ARGS[@]}"', launcher)
        self.assertNotIn("agentrunbook_c_v2", launcher)
        self.assertNotIn("tmux", launcher)
        self.assertNotIn("nohup", launcher)
        self.assertNotIn("set -x", launcher)

    def test_navigation_mode_launcher_is_matched_and_foreground(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1] / "run_navigation_mode_foreground.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("NAVIGATION_MODE=${NAVIGATION_MODE:-agent_only}", launcher)
        self.assertIn('--c-v2-navigation-mode "$NAVIGATION_MODE"', launcher)
        self.assertIn("agent_only|semantic_top10|label_aware_top10", launcher)
        self.assertIn("READER_MODEL=${READER_MODEL:-userprofile_reader_2}", launcher)
        self.assertIn('exec python3 -u evaluation/run_eval.py "${RUN_ARGS[@]}"', launcher)
        self.assertIn("_$(date -u +%Y%m%d_%H%M%S)_$$", launcher)
        self.assertNotIn("tmux", launcher)
        self.assertNotIn("nohup", launcher)
        self.assertNotIn("set -x", launcher)

    def test_label_aware_launcher_is_foreground_top10_and_secret_safe(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1] / "run_label_aware_top10_foreground.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('exec python3 -u evaluation/run_eval.py "${RUN_ARGS[@]}"', launcher)
        self.assertNotIn("SLICE_ARGS", launcher)
        self.assertNotIn("RESUME_ARGS", launcher)
        self.assertIn("--c-v2-trajectory-prefilter", launcher)
        self.assertIn("--c-v2-prefilter-label-aware", launcher)
        self.assertIn("--c-v2-prefilter-top-k 10", launcher)
        self.assertIn("--reader-max-concurrent-requests 4", launcher)
        self.assertIn("--resume-prompt-build", launcher)
        self.assertIn("RUN_DIR=${RUN_DIR:-}", launcher)
        self.assertIn("PROMPT_WORKERS=${PROMPT_WORKERS:-8}", launcher)
        self.assertIn("RETRIEVAL_TIMEOUT_SECONDS=${RETRIEVAL_TIMEOUT_SECONDS:-1800}", launcher)
        self.assertIn("RETRIEVAL_MAX_ATTEMPTS=${RETRIEVAL_MAX_ATTEMPTS:-1}", launcher)
        self.assertIn("RETRIEVAL_API_MAX_RETRIES=${RETRIEVAL_API_MAX_RETRIES:-2}", launcher)
        self.assertIn('OPENAI_SDK_TIMEOUT_SECONDS="$RETRIEVAL_TIMEOUT_SECONDS"', launcher)
        self.assertIn('OPENAI_SDK_MAX_RETRIES="$RETRIEVAL_MAX_ATTEMPTS"', launcher)
        self.assertIn('OPENAI_SDK_API_MAX_RETRIES="$RETRIEVAL_API_MAX_RETRIES"', launcher)
        self.assertNotIn("RETRIEVAL_MAX_RETRIES", launcher)
        self.assertIn("EVIDENCE_SLICING=${EVIDENCE_SLICING:-0}", launcher)
        self.assertIn("--c-v2-prefilter-evidence-slicing", launcher)
        self.assertIn("--c-v2-prefilter-slice-radius", launcher)
        self.assertIn("label_aware_top10_evidence_slices", launcher)
        self.assertIn("READER_EVIDENCE_PACKET=${READER_EVIDENCE_PACKET:-0}", launcher)
        self.assertIn("label_aware_top10_reader_evidence_packet", launcher)
        self.assertIn("--c-v2-reader-evidence-packet", launcher)
        self.assertIn("--c-v2-reader-packet-max-total-chars", launcher)
        self.assertIn("RETRIEVAL_AGENT_API_KEY=${RETRIEVAL_AGENT_API_KEY:-${OPENAI_API_KEY:-}}", launcher)
        self.assertIn("READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}", launcher)
        self.assertIn("EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}", launcher)
        self.assertNotIn("set -x", launcher)
        self.assertNotIn("tmux", launcher)
        self.assertNotIn("nohup", launcher)

    def test_reader_packet_canary_launcher_is_exact_and_foreground(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "run_enterprise_abs_reader_packet_canary_foreground.sh"
        ).read_text(encoding="utf-8")
        expected_ids = (
            "059974dd,109b334c,247bf724,329742b1,45d1e7f1,99bc5d0d,d1f82e80"
        )
        self.assertIn(f'QUESTION_IDS="{expected_ids}"', launcher)
        self.assertIn("EVIDENCE_SLICING=1", launcher)
        self.assertIn("READER_EVIDENCE_PACKET=1", launcher)
        self.assertIn('exec env \\', launcher)
        self.assertIn('bash "$ROOT/run_label_aware_top10_foreground.sh"', launcher)
        self.assertNotIn("tmux", launcher)
        self.assertNotIn("nohup", launcher)

    def test_label_aware_launcher_rejects_invalid_evidence_slicing_toggle(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_label_aware_top10_foreground.sh", root)
            env = dict(os.environ)
            env["EVIDENCE_SLICING"] = "invalid"
            completed = subprocess.run(
                ["bash", str(root / "run_label_aware_top10_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("EVIDENCE_SLICING must be 0 or 1", completed.stderr)

    def test_label_aware_launcher_requires_slicing_for_reader_packet(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_label_aware_top10_foreground.sh", root)
            env = dict(os.environ)
            env["READER_EVIDENCE_PACKET"] = "1"
            env["EVIDENCE_SLICING"] = "0"
            completed = subprocess.run(
                ["bash", str(root / "run_label_aware_top10_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires EVIDENCE_SLICING=1", completed.stderr)

    def test_label_aware_launcher_sources_keys_without_printing_them(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_label_aware_top10_foreground.sh", root)
            keys_dir = root / "keys_pool"
            keys_dir.mkdir()
            data_dir = root / "data" / "longmemeval-v2"
            data_dir.mkdir(parents=True)
            (data_dir / "questions.jsonl").write_text("{}\n", encoding="utf-8")
            secret = "label-aware-secret-never-print"
            (keys_dir / "set_keys.sh").write_text(
                f"set -x\nexport OPENAI_API_KEYS='{secret}'\n",
                encoding="utf-8",
            )
            bin_dir = root / "test-bin"
            bin_dir.mkdir()
            fake_python = bin_dir / "python3"
            fake_python.write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s\\n' \"$*\"\n"
                "printf 'role pools configured=%s\\n' \"${RETRIEVAL_AGENT_API_KEYS:+yes}${READER_API_KEYS:+yes}${EVALUATOR_API_KEYS:+yes}${EMBEDDING_API_KEYS:+yes}\"\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            completed = subprocess.run(
                ["bash", str(root / "run_label_aware_top10_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 0)
        combined = completed.stdout + completed.stderr
        self.assertIn("role pools configured=yesyesyesyes", combined)
        self.assertNotIn(secret, combined)

    def test_label_aware_launcher_passes_reader_packet_arguments(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_label_aware_top10_foreground.sh", root)
            keys_dir = root / "keys_pool"
            keys_dir.mkdir()
            data_dir = root / "data" / "longmemeval-v2"
            data_dir.mkdir(parents=True)
            (data_dir / "questions.jsonl").write_text("{}\n", encoding="utf-8")
            (keys_dir / "set_keys.sh").write_text(
                "export OPENAI_API_KEYS='test-only'\n",
                encoding="utf-8",
            )
            bin_dir = root / "test-bin"
            bin_dir.mkdir()
            fake_python = bin_dir / "python3"
            fake_python.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8")
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["EVIDENCE_SLICING"] = "1"
            env["READER_EVIDENCE_PACKET"] = "1"
            completed = subprocess.run(
                ["bash", str(root / "run_label_aware_top10_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 0)
        self.assertIn("--c-v2-reader-evidence-packet", completed.stdout)
        self.assertIn("--c-v2-reader-packet-max-items 12", completed.stdout)
        self.assertIn("label_aware_top10_reader_evidence_packet", completed.stdout)

    def test_label_aware_launcher_resume_requires_run_dir(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_label_aware_top10_foreground.sh", root)
            env = dict(os.environ)
            env["RESUME"] = "1"
            env.pop("RUN_DIR", None)
            completed = subprocess.run(
                ["bash", str(root / "run_label_aware_top10_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("RESUME=1 requires RUN_DIR", completed.stderr)

    def test_launcher_is_foreground_and_prefilter_is_opt_in(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1] / "run_enterprise_eval_foreground.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"', launcher)
        self.assertIn("exec python3 -u evaluation/run_eval.py", launcher)
        self.assertIn("OPENAI_SDK_MAX_TURNS=none", launcher)
        self.assertIn("OPENAI_SDK_API_MAX_RETRIES=2", launcher)
        self.assertIn("OPENAI_SDK_MAX_TOOL_OUTPUT_CHARS=24000", launcher)
        self.assertIn("--openai-sdk-context-soft-chars 500000", launcher)
        self.assertNotIn("tmux", launcher)
        self.assertNotIn("nohup", launcher)
        self.assertNotIn("EXPERIENCE_NOTES", launcher)
        self.assertIn("TRAJECTORY_PREFILTER_ENABLED=${TRAJECTORY_PREFILTER_ENABLED:-0}", launcher)
        self.assertIn('RUN_SUFFIX=', launcher)
        self.assertIn('[[ "$TRAJECTORY_PREFILTER_ENABLED" == 1 ]] && RUN_SUFFIX=_prefilter_top18', launcher)
        self.assertIn("--c-v2-trajectory-prefilter", launcher)
        self.assertIn("--c-v2-prefilter-top-k 18", launcher)
        self.assertIn("--c-v2-prefilter-max-trajectory-chars 16000", launcher)
        self.assertIn("--c-v2-prefilter-batch-size 8", launcher)

    def test_launcher_prefilter_mode_sources_embedding_pool_without_printing_it(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_enterprise_eval_foreground.sh", root)
            keys_dir = root / "keys_pool"
            keys_dir.mkdir()
            data_dir = root / "data" / "longmemeval-v2"
            data_dir.mkdir(parents=True)
            (data_dir / "questions.jsonl").write_text("{}\n", encoding="utf-8")
            secret = "common-secret-never-print"
            (keys_dir / "set_keys.sh").write_text(
                f"set -x\nexport OPENAI_API_KEYS='{secret}'\n",
                encoding="utf-8",
            )
            bin_dir = root / "test-bin"
            bin_dir.mkdir()
            fake_python = bin_dir / "python3"
            fake_python.write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s\\n' \"$*\"\n"
                "printf 'embedding pool configured=%s\\n' \"${EMBEDDING_API_KEYS:+yes}\"\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["TRAJECTORY_PREFILTER_ENABLED"] = "1"
            completed = subprocess.run(
                ["bash", str(root / "run_enterprise_eval_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 0)
        combined = completed.stdout + completed.stderr
        self.assertIn("--c-v2-trajectory-prefilter", combined)
        self.assertIn("embedding pool configured=yes", combined)
        self.assertNotIn(secret, combined)

    def test_launcher_sources_keys_without_printing_fake_secrets(self) -> None:
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copy2(source_root / "run_enterprise_eval_foreground.sh", root)
            keys_dir = root / "keys_pool"
            keys_dir.mkdir()
            data_dir = root / "data" / "longmemeval-v2"
            data_dir.mkdir(parents=True)
            (data_dir / "questions.jsonl").write_text("{}\n", encoding="utf-8")
            fake_values = (
                "retrieval-secret",
                "reader-secret",
                "judge-secret",
                "embedding-secret",
            )
            (keys_dir / "set_keys.sh").write_text(
                "set -x\n"
                "export RETRIEVAL_AGENT_API_KEYS='retrieval-secret'\n"
                "export READER_API_KEYS='reader-secret'\n"
                "export EVALUATOR_API_KEYS='judge-secret'\n"
                "export EMBEDDING_API_KEYS='embedding-secret'\n",
                encoding="utf-8",
            )
            bin_dir = root / "test-bin"
            bin_dir.mkdir()
            fake_python = bin_dir / "python3"
            fake_python.write_text(
                "#!/usr/bin/env bash\n"
                "printf 'fake python invoked\\n'\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            completed = subprocess.run(
                ["bash", str(root / "run_enterprise_eval_foreground.sh")],
                text=True,
                capture_output=True,
                check=False,
                env=env,
            )
        self.assertEqual(completed.returncode, 0)
        combined = completed.stdout + completed.stderr
        self.assertIn("fake python invoked", combined)
        for value in fake_values:
            self.assertNotIn(value, combined)


if __name__ == "__main__":
    unittest.main()
