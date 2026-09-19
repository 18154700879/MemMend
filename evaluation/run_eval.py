#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.public_data import (  # noqa: E402
    prepare_runtime_haystack,
    prepare_runtime_questions,
    write_json,
)
from evaluation.prompt_checkpoints import (  # noqa: E402
    CHECKPOINT_DIRNAME,
    MANIFEST_FILENAME,
    atomic_write_json,
    build_prompt_manifest,
    load_manifest,
    validate_manifest,
)


METHODS = {
    "no_retrieval",
    "rag_query_to_slice",
    "rag_query_to_slice_notes",
    "agentrunbook_r",
    "codex",
    "agentrunbook_c",
    "agentrunbook_c_v2",
}

OPENAI_SDK_TIMEOUT_SECONDS_BY_REASONING_EFFORT = {
    "low": 200.0,
    "medium": 800.0,
    "xhigh": 1200.0,
}
C_V2_NAVIGATION_MODES = (
    "agent_only",
    "semantic_top10",
    "label_aware_top10",
)
RUN_PROVENANCE_FILENAME = "run_provenance.json"
EXPECTED_CODEX_VERSION = "0.117.0"
CODEX_WIRE_APIS = ("responses",)
SOURCE_SNAPSHOT_GLOBS = (
    "evaluation/**/*.py",
    "memory_modules/**/*.py",
    "data/**/*.py",
    "run_navigation_mode_foreground.sh",
    "run_complete_evidence_foreground.sh",
    "run_evidence_first_foreground.sh",
    "run_evidence_first_recovery_foreground.sh",
    "run_semantic_top10_focused_foreground.sh",
    "run_agentrunbook_c_codex_foreground.sh",
)


def parse_question_ids(raw_values: list[str] | None) -> list[str] | None:
    if not raw_values:
        return None
    out: list[str] = []
    for raw in raw_values:
        for item in raw.split(","):
            stripped = item.strip()
            if stripped:
                out.append(stripped)
    return out or None


def parse_optional_positive_int(raw_value: str) -> int | None:
    value = raw_value.strip().lower()
    if value in {"none", "null"}:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer or 'none'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer or 'none'")
    return parsed


def resolve_c_v2_navigation_mode(args: argparse.Namespace) -> str:
    explicit_mode = getattr(args, "c_v2_navigation_mode", None)
    prefilter = bool(getattr(args, "c_v2_trajectory_prefilter", False))
    label_aware = bool(getattr(args, "c_v2_prefilter_label_aware", False))
    legacy_mode = "label_aware_top10" if label_aware else (
        "semantic_top10" if prefilter else "agent_only"
    )
    if explicit_mode is None:
        return legacy_mode
    if (prefilter or label_aware) and explicit_mode != legacy_mode:
        raise ValueError(
            "--c-v2-navigation-mode conflicts with the legacy prefilter flags"
        )
    return str(explicit_mode)


def _redacted_argv(argv: list[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for value in argv:
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        option = value.split("=", 1)[0].lower()
        if "api-key" in option and "-env" not in option:
            if "=" in value:
                redacted.append(f"{value.split('=', 1)[0]}=<redacted>")
            else:
                redacted.append(value)
                redact_next = True
            continue
        redacted.append(value)
    return redacted


def _safe_base_url(raw_url: str) -> str:
    parsed = urlsplit(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Codex gateway base URL must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Codex gateway base URL must not contain credentials")
    return raw_url.rstrip("/")


def _resolve_binary(binary: str) -> Path:
    resolved = shutil.which(binary) if os.sep not in binary else None
    return (
        Path(resolved).resolve()
        if resolved is not None
        else Path(binary).expanduser().resolve()
    )


def codex_binary_provenance(binary: str) -> dict[str, object]:
    path = _resolve_binary(binary)
    if not path.is_file():
        raise RuntimeError(f"Codex binary does not exist: {path}")
    try:
        completed = subprocess.run(
            [str(path), "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Failed to inspect Codex binary: {path}") from exc
    version_output = (completed.stdout or completed.stderr).strip()
    if EXPECTED_CODEX_VERSION not in version_output.split():
        raise RuntimeError(
            f"Codex CLI {EXPECTED_CODEX_VERSION} is required; got {version_output!r}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "runtime": "codex_cli",
        "binary": str(path),
        "version": version_output,
        "binary_sha256": digest.hexdigest(),
    }


def _source_provenance(repo_root: Path) -> dict[str, object]:
    paths = sorted(
        {
            path
            for pattern in SOURCE_SNAPSHOT_GLOBS
            for path in repo_root.glob(pattern)
            if path.is_file() and "__pycache__" not in path.parts
        },
        key=lambda path: path.relative_to(repo_root).as_posix(),
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(repo_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)

    def git_output(*arguments: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", "-C", str(repo_root), *arguments],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    head = git_output("rev-parse", "HEAD")
    status = git_output("status", "--porcelain", "--untracked-files=all")
    return {
        "git_head": head,
        "git_dirty": None if status is None else bool(status),
        "source_snapshot_sha256": digest.hexdigest(),
        "source_snapshot_scope": list(SOURCE_SNAPSHOT_GLOBS),
        "source_snapshot_file_count": len(paths),
    }


def write_run_provenance(
    *,
    path: Path,
    args: argparse.Namespace,
    argv: list[str],
    resume: bool,
) -> None:
    navigation_mode = (
        resolve_c_v2_navigation_mode(args)
        if args.method == "agentrunbook_c_v2"
        else None
    )
    codex_runtime = None
    if args.method in {"codex", "agentrunbook_c"}:
        codex_runtime = {
            **codex_binary_provenance(args.codex_binary),
            "model": args.codex_model,
            "reasoning_effort": args.codex_reasoning_effort,
            "provider": args.codex_provider if args.codex_base_url else None,
            "base_url": (
                _safe_base_url(args.codex_base_url) if args.codex_base_url else None
            ),
            "credential_env": args.codex_api_key_env,
            "credential_pool_size": (
                len(
                    [
                        value
                        for value in os.getenv(args.codex_api_keys_env, "")
                        .replace("\n", ",")
                        .split(",")
                        if value.strip()
                    ]
                )
                or int(bool(os.getenv(args.codex_api_key_env, "").strip()))
                if args.codex_base_url
                else None
            ),
            "wire_api": args.codex_wire_api if args.codex_base_url else None,
            "isolated_codex_home": bool(args.codex_base_url),
        }
    invocation = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": _source_provenance(REPO_ROOT),
        "argv": _redacted_argv(argv),
        "navigation_mode": navigation_mode,
        "focused_search": bool(getattr(args, "c_v2_focused_search", False)),
        "memory_output_tool": bool(getattr(args, "c_v2_memory_output_tool", False) or getattr(args, "c_v2_evidence_first", False)),
        "query_image_input": bool(getattr(args, "c_v2_query_image_input", False)),
        "domain": args.domain,
        "tier": args.tier,
        "method": args.method,
        "codex_runtime": codex_runtime,
        "reader_deployment": args.reader_model,
        "reader_canonical_model": (
            "Qwen/Qwen3.5-9B"
            if args.reader_model == "userprofile_reader_2"
            else args.reader_model
        ),
        "runtime_policy": {
            "retrieval_timeout_seconds": (
                args.codex_timeout_seconds
                if codex_runtime is not None
                else openai_sdk_timeout_seconds(args)
            ),
            "retrieval_max_attempts": (
                args.codex_max_retries
                if codex_runtime is not None
                else args.openai_sdk_max_retries
            ),
            "retrieval_api_max_retries": (
                None if codex_runtime is not None else args.openai_sdk_api_max_retries
            ),
            "reader_timeout_seconds": args.reader_timeout_seconds,
            "reader_concurrency": args.reader_max_concurrent_requests,
            "prompt_workers": args.prompt_build_max_workers,
        },
    }
    if resume:
        if not path.is_file():
            raise RuntimeError(f"Missing run provenance for resume: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("navigation_mode") != invocation["navigation_mode"]:
            raise RuntimeError(
                "Run provenance navigation mode does not match resume invocation"
            )
        previous_invocations = payload.get("invocations", [])
        if codex_runtime is not None and previous_invocations:
            previous_runtime = previous_invocations[0].get("codex_runtime")
            if not isinstance(previous_runtime, dict):
                raise RuntimeError(
                    "Run provenance has no compatible Codex runtime identity"
                )
            for key in (
                "binary_sha256",
                "version",
                "model",
                "reasoning_effort",
                "provider",
                "base_url",
                "credential_env",
                "wire_api",
            ):
                if previous_runtime.get(key) != codex_runtime.get(key):
                    raise RuntimeError(
                        f"Run provenance Codex runtime {key} does not match resume invocation"
                    )
        payload.setdefault("invocations", []).append(invocation)
    else:
        payload = {
            "schema_version": 1,
            "navigation_mode": invocation["navigation_mode"],
            "source": invocation["source"],
            "invocations": [invocation],
        }
    atomic_write_json(path, payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LongMemEval-V2 evaluation.")
    parser.add_argument("--data-root", required=True, help="Path to the downloaded LongMemEval-V2 dataset")
    parser.add_argument("--domain", choices=["web", "enterprise"], required=True)
    parser.add_argument("--tier", choices=["small", "medium"], default="small")
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--resume-prompt-build",
        action="store_true",
        help="Resume a compatible interrupted prompt build in --output-dir",
    )
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N selected questions")
    parser.add_argument("--question-ids", nargs="*", default=None, help="Optional question ids, space or comma separated")

    parser.add_argument("--reader-model", default=os.getenv("READER_MODEL", "Qwen/Qwen3.5-9B"))
    parser.add_argument("--reader-base-url", default=os.getenv("READER_BASE_URL", "http://localhost:8023/v1"))
    parser.add_argument("--reader-api-keys-env", default=os.getenv("READER_API_KEYS_ENV", "READER_API_KEYS"))
    parser.add_argument("--reader-api-key-env", default=os.getenv("READER_API_KEY_ENV", "READER_API_KEY"))
    parser.add_argument("--reader-temperature", type=float, default=float(os.getenv("READER_TEMPERATURE", "0.6")))
    parser.add_argument("--reader-top-p", type=float, default=float(os.getenv("READER_TOP_P", "0.95")))
    parser.add_argument("--reader-top-k", type=int, default=int(os.getenv("READER_TOP_K", "20")))
    parser.add_argument("--reader-max-concurrent-requests", type=int, default=16)
    parser.add_argument("--reader-timeout-seconds", type=float, default=43200.0)
    parser.add_argument("--max-completion-tokens", type=int, default=20000)
    parser.add_argument("--memory-context-max-tokens", type=int, default=200000)
    parser.add_argument("--reader-enable-thinking", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--controller-model", default=os.getenv("LME_CONTROLLER_MODEL", "Qwen/Qwen3.5-9B"))
    parser.add_argument("--controller-base-url", default=os.getenv("LME_CONTROLLER_BASE_URL", "http://localhost:8023/v1"))
    parser.add_argument("--controller-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--controller-temperature", type=float, default=float(os.getenv("LME_CONTROLLER_TEMPERATURE", "0.6")))
    parser.add_argument("--controller-top-p", type=float, default=float(os.getenv("LME_CONTROLLER_TOP_P", "0.95")))
    parser.add_argument("--controller-top-k", type=int, default=int(os.getenv("LME_CONTROLLER_TOP_K", "20")))
    parser.add_argument("--controller-disable-thinking", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--embedding-model", default=os.getenv("LME_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B"))
    parser.add_argument("--embedding-base-url", default=os.getenv("LME_EMBEDDING_BASE_URL", "http://localhost:8114/v1"))
    parser.add_argument("--embedding-api-keys-env", default=os.getenv("LME_EMBEDDING_API_KEYS_ENV", "EMBEDDING_API_KEYS"))
    parser.add_argument("--embedding-api-key-env", default=os.getenv("LME_EMBEDDING_API_KEY_ENV", "OPENAI_API_KEY"))
    parser.add_argument(
        "--c-v2-navigation-mode",
        choices=C_V2_NAVIGATION_MODES,
        default=None,
        help="Canonical AgentRunbook-C v2 navigation mode.",
    )
    parser.add_argument("--c-v2-trajectory-prefilter", action="store_true")
    parser.add_argument("--c-v2-focused-search", action="store_true",
                        help="On-demand BM25 state search, scoped controls, and action timelines inside semantic Top-10")
    parser.add_argument("--c-v2-memory-output-tool", action="store_true",
                        help="Enable validated source checkpoints for the original Agent-span path")
    parser.add_argument("--c-v2-query-image-input", action="store_true",
                        help="Attach the original question image to the SDK retrieval model's input")
    parser.add_argument("--c-v2-prefilter-label-aware", action="store_true")
    parser.add_argument("--c-v2-prefilter-top-k", type=int, default=18)
    parser.add_argument("--c-v2-prefilter-max-trajectory-chars", type=int, default=16000)
    parser.add_argument("--c-v2-prefilter-batch-size", type=int, default=8)
    parser.add_argument("--c-v2-prefilter-evidence-slicing", action="store_true")
    parser.add_argument("--c-v2-prefilter-slice-radius", type=int, default=1)
    parser.add_argument("--c-v2-prefilter-slice-top-k", type=int, default=12)
    parser.add_argument("--c-v2-prefilter-slices-per-trajectory", type=int, default=3)
    parser.add_argument("--c-v2-prefilter-slice-max-chars", type=int, default=6000)
    parser.add_argument("--c-v2-reader-evidence-packet", action="store_true")
    parser.add_argument("--c-v2-reader-packet-max-items", type=int, default=12)
    parser.add_argument("--c-v2-reader-packet-max-item-chars", type=int, default=6000)
    parser.add_argument("--c-v2-reader-packet-max-total-chars", type=int, default=72000)
    parser.add_argument("--c-v2-complete-evidence", action="store_true",
                        help="B: complete scoped units inside the unchanged semantic Top-10")
    parser.add_argument("--c-v2-baseline-run-dir", help="Replay Top-10 from the final attempts of an A run")
    parser.add_argument("--c-v2-complete-max-items", type=int, default=24)
    parser.add_argument("--c-v2-complete-max-unit-chars", type=int, default=60000)
    parser.add_argument("--c-v2-complete-max-total-chars", type=int, default=200000)
    parser.add_argument("--c-v2-complete-max-event-steps", type=int, default=6)
    parser.add_argument("--c-v2-evidence-first", action="store_true",
                        help="Refine semantic Top-10 with source units, aligned transitions, and failure recovery")
    parser.add_argument("--c-v2-evidence-first-action-alignment", choices=("auto", "incoming", "outgoing"), default="auto")
    parser.add_argument("--c-v2-evidence-first-expand-transitions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--c-v2-evidence-first-max-items", type=int, default=16)
    parser.add_argument("--c-v2-evidence-first-max-unit-chars", type=int, default=40000)
    parser.add_argument("--c-v2-evidence-first-max-total-chars", type=int, default=160000)
    parser.add_argument("--c-v2-evidence-first-max-event-steps", type=int, default=6)

    parser.add_argument("--codex-binary", default=os.getenv("CODEX_BINARY", "codex"))
    parser.add_argument("--codex-model", default=os.getenv("CODEX_MODEL", "gpt-5.4-mini"))
    parser.add_argument("--codex-reasoning-effort", default=os.getenv("CODEX_REASONING_EFFORT", "xhigh"))
    parser.add_argument("--codex-timeout-seconds", type=float, default=float(os.getenv("CODEX_TIMEOUT_SECONDS", "1800")))
    parser.add_argument("--codex-max-retries", type=int, default=int(os.getenv("CODEX_MAX_RETRIES", "3")))
    parser.add_argument("--codex-provider", default=os.getenv("CODEX_GATEWAY_PROVIDER", "lme_gateway"))
    parser.add_argument("--codex-base-url", default=os.getenv("CODEX_GATEWAY_BASE_URL"))
    parser.add_argument("--codex-api-keys-env", default=os.getenv("CODEX_GATEWAY_API_KEYS_ENV", "RETRIEVAL_AGENT_API_KEYS"))
    parser.add_argument("--codex-api-key-env", default=os.getenv("CODEX_GATEWAY_API_KEY_ENV", "CODEX_GATEWAY_API_KEY"))
    parser.add_argument(
        "--codex-wire-api",
        choices=CODEX_WIRE_APIS,
        default=os.getenv("CODEX_GATEWAY_WIRE_API", "responses"),
    )
    parser.add_argument("--codex-home", default=os.getenv("CODEX_GATEWAY_HOME"))
    parser.add_argument("--openai-sdk-model", default=os.getenv("OPENAI_SDK_MODEL", "gpt-5.4-mini"))
    parser.add_argument(
        "--openai-sdk-timeout-seconds",
        type=float,
        default=(
            float(os.environ["OPENAI_SDK_TIMEOUT_SECONDS"])
            if "OPENAI_SDK_TIMEOUT_SECONDS" in os.environ
            else None
        ),
        help="Outer timeout for one complete SDK agent attempt; defaults by reasoning effort.",
    )
    parser.add_argument(
        "--openai-sdk-reasoning-effort",
        choices=tuple(OPENAI_SDK_TIMEOUT_SECONDS_BY_REASONING_EFFORT),
        default=os.getenv("OPENAI_SDK_REASONING_EFFORT", "medium"),
        help="OpenAI Agents SDK reasoning effort. Default timeout by tier: low=200, medium=800, xhigh=1200.",
    )
    parser.add_argument("--openai-sdk-max-retries", type=int, default=int(os.getenv("OPENAI_SDK_MAX_RETRIES", os.getenv("CODEX_MAX_RETRIES", "3"))))
    parser.add_argument("--openai-sdk-base-url", default=os.getenv("OPENAI_SDK_BASE_URL", os.getenv("OPENAI_BASE_URL")))
    parser.add_argument("--openai-sdk-api-keys-env", default=os.getenv("OPENAI_SDK_API_KEYS_ENV", "RETRIEVAL_AGENT_API_KEYS"))
    parser.add_argument("--openai-sdk-api-key-env", default=os.getenv("OPENAI_SDK_API_KEY_ENV", "RETRIEVAL_AGENT_API_KEY"))
    parser.add_argument("--openai-sdk-max-turns", type=parse_optional_positive_int, default=parse_optional_positive_int(os.getenv("OPENAI_SDK_MAX_TURNS", "none")))
    parser.add_argument("--openai-sdk-tool-timeout-seconds", type=float, default=float(os.getenv("OPENAI_SDK_TOOL_TIMEOUT_SECONDS", "30")))
    parser.add_argument("--openai-sdk-max-tool-output-chars", type=int, default=int(os.getenv("OPENAI_SDK_MAX_TOOL_OUTPUT_CHARS", "24000")))
    parser.add_argument(
        "--openai-sdk-api-max-retries",
        type=int,
        default=int(os.getenv("OPENAI_SDK_API_MAX_RETRIES", "2")),
    )
    parser.add_argument("--openai-sdk-context-soft-chars", type=int, default=500000)
    parser.add_argument("--openai-sdk-context-hard-chars", type=int, default=750000)
    parser.add_argument("--openai-sdk-context-recent-tool-outputs", type=int, default=4)
    parser.add_argument("--openai-sdk-context-receipt-chars", type=int, default=1200)

    parser.add_argument("--evaluator-model", default=os.getenv("EVALUATOR_MODEL", "gpt-5.2"))
    parser.add_argument(
        "--evaluator-base-url",
        default=os.getenv("EVALUATOR_BASE_URL", os.getenv("OPENAI_SDK_BASE_URL", os.getenv("OPENAI_BASE_URL"))),
    )
    parser.add_argument("--evaluator-api-keys-env", default=os.getenv("EVALUATOR_API_KEYS_ENV", "EVALUATOR_API_KEYS"))
    parser.add_argument("--evaluator-api-key-env", default=os.getenv("EVALUATOR_API_KEY_ENV", "EVALUATOR_API_KEY"))
    parser.add_argument("--evaluator-reasoning-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--evaluator-max-completion-tokens", type=int, default=4096)
    parser.add_argument("--evaluator-timeout-seconds", type=float, default=43200.0)

    parser.add_argument("--prompt-build-max-workers", type=int, default=1)
    parser.add_argument("--shuffle-questions-seed", type=int, default=None)
    args = parser.parse_args()
    if args.method == "agentrunbook_c_v2" and not args.openai_sdk_base_url:
        parser.error("--openai-sdk-base-url is required for agentrunbook_c_v2")
    if args.method in {"codex", "agentrunbook_c"} and args.codex_base_url:
        try:
            args.codex_base_url = _safe_base_url(args.codex_base_url)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.codex_provider.strip():
            parser.error("--codex-provider must be non-empty")
        if not args.codex_api_keys_env.strip() or not args.codex_api_key_env.strip():
            parser.error("Codex credential environment names must be non-empty")
        if args.codex_model != "gpt-5.4-mini":
            parser.error("official Codex lane requires --codex-model gpt-5.4-mini")
        if args.codex_reasoning_effort != "xhigh":
            parser.error("official Codex lane requires --codex-reasoning-effort xhigh")
        if args.codex_max_retries != 3:
            parser.error("official Codex lane requires --codex-max-retries 3")
    try:
        resolve_c_v2_navigation_mode(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.c_v2_prefilter_label_aware and not args.c_v2_trajectory_prefilter:
        parser.error("--c-v2-prefilter-label-aware requires --c-v2-trajectory-prefilter")
    if args.c_v2_prefilter_evidence_slicing and not args.c_v2_trajectory_prefilter:
        parser.error("--c-v2-prefilter-evidence-slicing requires --c-v2-trajectory-prefilter")
    if args.c_v2_reader_evidence_packet and not args.c_v2_trajectory_prefilter:
        parser.error("--c-v2-reader-evidence-packet requires --c-v2-trajectory-prefilter")
    if args.c_v2_reader_evidence_packet and not args.c_v2_prefilter_evidence_slicing:
        parser.error("--c-v2-reader-evidence-packet requires --c-v2-prefilter-evidence-slicing")
    if args.openai_sdk_reasoning_effort not in OPENAI_SDK_TIMEOUT_SECONDS_BY_REASONING_EFFORT:
        parser.error(
            "--openai-sdk-reasoning-effort must be one of "
            f"{', '.join(OPENAI_SDK_TIMEOUT_SECONDS_BY_REASONING_EFFORT)}"
        )
    if args.openai_sdk_timeout_seconds is not None and args.openai_sdk_timeout_seconds <= 0:
        parser.error("--openai-sdk-timeout-seconds must be positive")
    for field_name in (
        "c_v2_prefilter_top_k",
        "c_v2_prefilter_max_trajectory_chars",
        "c_v2_prefilter_batch_size",
        "c_v2_prefilter_slice_top_k",
        "c_v2_prefilter_slices_per_trajectory",
        "c_v2_prefilter_slice_max_chars",
        "c_v2_reader_packet_max_items",
        "c_v2_reader_packet_max_item_chars",
        "c_v2_reader_packet_max_total_chars",
    ):
        if getattr(args, field_name) <= 0:
            parser.error(f"--{field_name.replace('_', '-')} must be positive")
    if args.c_v2_prefilter_slice_radius < 0:
        parser.error("--c-v2-prefilter-slice-radius must be non-negative")
    if args.c_v2_focused_search:
        if args.method != "agentrunbook_c_v2" or resolve_c_v2_navigation_mode(args) != "semantic_top10":
            parser.error("--c-v2-focused-search requires AgentRunbook-C v2 semantic_top10")
        if args.c_v2_complete_evidence or args.c_v2_evidence_first or args.c_v2_prefilter_evidence_slicing or args.c_v2_reader_evidence_packet:
            parser.error("Focused search uses the original Agent-span path; disable other evidence variants")
    if args.c_v2_memory_output_tool and (args.method != "agentrunbook_c_v2" or args.c_v2_complete_evidence):
        parser.error("--c-v2-memory-output-tool requires AgentRunbook-C v2 with Agent retrieval")
    if args.c_v2_query_image_input and (args.method != "agentrunbook_c_v2" or args.c_v2_complete_evidence):
        parser.error("--c-v2-query-image-input requires AgentRunbook-C v2 with Agent retrieval")
    if args.c_v2_complete_evidence:
        if args.method != "agentrunbook_c_v2" or args.c_v2_navigation_mode != "semantic_top10":
            parser.error("--c-v2-complete-evidence requires --method agentrunbook_c_v2 --c-v2-navigation-mode semantic_top10")
        if args.c_v2_prefilter_evidence_slicing or args.c_v2_reader_evidence_packet or args.c_v2_prefilter_label_aware:
            parser.error("B cannot be combined with legacy slicing, packet, or label-aware flags")
        if args.c_v2_baseline_run_dir and not Path(args.c_v2_baseline_run_dir).is_dir():
            parser.error("--c-v2-baseline-run-dir must be an existing A run directory")
    elif args.c_v2_baseline_run_dir:
        parser.error("--c-v2-baseline-run-dir requires --c-v2-complete-evidence")
    for name in ("c_v2_complete_max_items", "c_v2_complete_max_unit_chars", "c_v2_complete_max_total_chars", "c_v2_complete_max_event_steps"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.c_v2_evidence_first:
        if args.method != "agentrunbook_c_v2" or args.c_v2_navigation_mode != "semantic_top10":
            parser.error("--c-v2-evidence-first requires --method agentrunbook_c_v2 --c-v2-navigation-mode semantic_top10")
        if args.c_v2_complete_evidence or args.c_v2_prefilter_evidence_slicing or args.c_v2_reader_evidence_packet:
            parser.error("Evidence-first cannot be combined with B or legacy slicing/packet modes")
    for name in ("max_items", "max_unit_chars", "max_total_chars", "max_event_steps"):
        if getattr(args, f"c_v2_evidence_first_{name}") <= 0:
            parser.error(f"--c-v2-evidence-first-{name.replace('_', '-')} must be positive")
    return args


def controller_params(args: argparse.Namespace) -> dict[str, object]:
    return {
        "model": args.controller_model,
        "base_url": args.controller_base_url,
        "api_key_env": args.controller_api_key_env,
        "api_key_file": None,
        "max_completion_tokens": 8192,
        "timeout_seconds": 600.0,
        "max_retries": 3,
        "disable_thinking": args.controller_disable_thinking,
        "temperature": args.controller_temperature,
        "top_p": args.controller_top_p,
        "top_k": args.controller_top_k,
    }


def embedding_params(args: argparse.Namespace) -> dict[str, object]:
    return {
        "model": args.embedding_model,
        "base_url": args.embedding_base_url,
        "api_key_env": args.embedding_api_key_env,
        "api_key_file": None,
        "max_input_tokens": 4096,
        "query_instruction": "Given a question about past agent trajectories, retrieve relevant memory entries that help answer it.",
    }


def c_v2_embedding_params(args: argparse.Namespace) -> dict[str, object]:
    return {
        **embedding_params(args),
        "api_keys_env": args.embedding_api_keys_env,
    }


def openai_sdk_query_params(args: argparse.Namespace) -> dict[str, object]:
    return {
        "model": args.openai_sdk_model,
        "reasoning_effort": args.openai_sdk_reasoning_effort,
        "timeout_seconds": openai_sdk_timeout_seconds(args),
        "max_retries": args.openai_sdk_max_retries,
        "max_turns": args.openai_sdk_max_turns,
        "base_url": args.openai_sdk_base_url,
        "api_keys_env": args.openai_sdk_api_keys_env,
        "api_key_env": args.openai_sdk_api_key_env,
        "tool_timeout_seconds": args.openai_sdk_tool_timeout_seconds,
        "max_tool_output_chars": args.openai_sdk_max_tool_output_chars,
        "transport": "chat_completions",
        "api_max_retries": args.openai_sdk_api_max_retries,
        "context_compaction_enabled": True,
        "context_soft_limit_chars": args.openai_sdk_context_soft_chars,
        "context_hard_limit_chars": args.openai_sdk_context_hard_chars,
        "context_recent_tool_outputs": args.openai_sdk_context_recent_tool_outputs,
        "context_receipt_chars": args.openai_sdk_context_receipt_chars,
        "require_model_input_filter": True,
    }


def openai_sdk_timeout_seconds(args: argparse.Namespace) -> float:
    configured_timeout = getattr(args, "openai_sdk_timeout_seconds", None)
    if configured_timeout is not None:
        return float(configured_timeout)
    reasoning_effort = str(args.openai_sdk_reasoning_effort).lower()
    return OPENAI_SDK_TIMEOUT_SECONDS_BY_REASONING_EFFORT[reasoning_effort]


def build_memory_config(args: argparse.Namespace, data_root: Path) -> dict[str, object]:
    if args.method == "no_retrieval":
        return {"memory_type": "no_retrieval", "memory_params": {}}
    if args.method in {"rag_query_to_slice", "rag_query_to_slice_notes"}:
        return {
            "memory_type": "rag",
            "memory_params": {
                "trajectory_pool_root": None,
                "controller_params": controller_params(args),
                "embedding_params": embedding_params(args),
                "index_params": {"raw_state_slice_radius": 1},
                "retrieval_params": {
                    "enable_notes": args.method == "rag_query_to_slice_notes",
                    "raw_state_search_top_k": 6,
                    "note_search_top_k_per_type": 3,
                },
            },
        }
    if args.method == "agentrunbook_r":
        return {
            "memory_type": "agentrunbook_r",
            "memory_params": {
                "trajectory_pool_root": None,
                "controller_params": controller_params(args),
                "embedding_params": embedding_params(args),
                "index_params": {"raw_state_slice_radius": 1},
                "query_params": {
                    "max_raw_state_queries": 5,
                    "query_generation_disable_thinking": args.controller_disable_thinking,
                },
                "retrieval_params": {
                    "raw_state_search_top_k_per_query": 6,
                    "event_search_top_k": 6,
                    "note_search_top_k_per_type": 3,
                    "raw_state_result_merge_budget": 6,
                    "raw_state_result_merge_per_query_cap": 2,
                    "rerank_candidate_limit": 8,
                    "enable_rerank": False,
                },
            },
        }
    codex_params = {
        "binary": args.codex_binary,
        "model": args.codex_model,
        "reasoning_effort": args.codex_reasoning_effort,
        "timeout_seconds": args.codex_timeout_seconds,
        "max_retries": args.codex_max_retries,
        "extra_config": [],
        "extra_args": [],
    }
    if args.codex_base_url:
        codex_params.update(
            {
                "provider": args.codex_provider,
                "base_url": args.codex_base_url,
                "api_keys_env": args.codex_api_keys_env,
                "api_key_env": args.codex_api_key_env,
                "wire_api": args.codex_wire_api,
                "codex_home": args.codex_home,
                "expected_version": EXPECTED_CODEX_VERSION,
            }
        )
    if args.method == "codex":
        return {
            "memory_type": "codex",
            "memory_params": {
                "questions_path": str((data_root / "questions.jsonl").resolve()),
                "evidence_mode": "both",
                "trajectory_pool_root": None,
                "codex_params": codex_params,
            },
        }
    if args.method == "agentrunbook_c_v2":
        navigation_mode = resolve_c_v2_navigation_mode(args)
        memory_params: dict[str, object] = {
            "questions_path": str((data_root / "questions.jsonl").resolve()),
            "evidence_mode": "both",
            "trajectory_pool_root": None,
            "navigation_mode": navigation_mode,
            "query_openai_sdk_params": openai_sdk_query_params(args),
        }
        if navigation_mode != "agent_only":
            memory_params["embedding_params"] = c_v2_embedding_params(args)
            memory_params["hybrid_prefilter_params"] = {
                "enabled": True,
                "top_k": (
                    10
                    if getattr(args, "c_v2_navigation_mode", None) is not None
                    else args.c_v2_prefilter_top_k
                ),
                "max_trajectory_chars": args.c_v2_prefilter_max_trajectory_chars,
                "batch_size": args.c_v2_prefilter_batch_size,
            }
            if navigation_mode == "label_aware_top10":
                memory_params["hybrid_prefilter_params"]["label_aware"] = True
            if getattr(args, "c_v2_prefilter_evidence_slicing", False):
                memory_params["hybrid_prefilter_params"].update(
                    {
                        "evidence_slicing": True,
                        "slice_radius": args.c_v2_prefilter_slice_radius,
                        "slice_top_k": args.c_v2_prefilter_slice_top_k,
                        "slices_per_trajectory": args.c_v2_prefilter_slices_per_trajectory,
                        "slice_max_chars": args.c_v2_prefilter_slice_max_chars,
                    }
                )
        if getattr(args, "c_v2_reader_evidence_packet", False):
            memory_params["reader_evidence_packet_params"] = {
                "enabled": True,
                "schema_version": 2,
                "max_items": args.c_v2_reader_packet_max_items,
                "max_item_chars": args.c_v2_reader_packet_max_item_chars,
                "max_total_chars": args.c_v2_reader_packet_max_total_chars,
            }
        if getattr(args, "c_v2_complete_evidence", False):
            memory_params["complete_evidence_params"] = {
                "enabled": True, "schema_version": 1,
                "baseline_run_dir": str(Path(args.c_v2_baseline_run_dir).resolve()) if args.c_v2_baseline_run_dir else None,
                "max_items": args.c_v2_complete_max_items,
                "max_unit_chars": args.c_v2_complete_max_unit_chars,
                "max_total_chars": args.c_v2_complete_max_total_chars,
                "max_event_steps": args.c_v2_complete_max_event_steps,
                "max_states": 20,
            }
        if getattr(args, "c_v2_evidence_first", False):
            memory_params["evidence_first_params"] = {
                "enabled": True, "schema_version": 1,
                "action_alignment": args.c_v2_evidence_first_action_alignment,
                "expand_transitions": args.c_v2_evidence_first_expand_transitions,
                **{name: getattr(args, f"c_v2_evidence_first_{name}")
                   for name in ("max_items", "max_unit_chars", "max_total_chars", "max_event_steps")},
            }
        if getattr(args, "c_v2_focused_search", False):
            memory_params["focused_search"] = True
        if getattr(args, "c_v2_memory_output_tool", False):
            memory_params["memory_output_tool"] = True
        if getattr(args, "c_v2_query_image_input", False):
            memory_params["query_image_input"] = True
        return {
            "memory_type": "agentrunbook_c_v2",
            "memory_params": memory_params,
        }
    return {
        "memory_type": "agentrunbook_c",
        "memory_params": {
            "questions_path": str((data_root / "questions.jsonl").resolve()),
            "evidence_mode": "both",
            "trajectory_pool_root": None,
            "query_codex_params": codex_params,
        },
    }


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    runtime_dir = output_dir / "runtime_inputs"
    if args.method in {"codex", "agentrunbook_c"} and args.codex_base_url:
        args.codex_home = str((runtime_dir / "codex_home").resolve())
    manifest_path = output_dir / MANIFEST_FILENAME

    selected_questions = prepare_runtime_questions(
        data_root=data_root,
        domain=args.domain,
        question_ids=parse_question_ids(args.question_ids),
        limit=args.limit,
    )
    runtime_haystack = prepare_runtime_haystack(
        data_root=data_root,
        tier=args.tier,
        selected_questions=selected_questions,
    )
    memory_config = build_memory_config(args, data_root)

    from evaluation.harness import get_system_prompt, main as harness_main

    manifest = build_prompt_manifest(
        domain=args.domain,
        questions=selected_questions,
        haystack=runtime_haystack,
        trajectories_path=data_root / "trajectories.jsonl",
        memory_config=memory_config,
        system_prompt=get_system_prompt(args.domain),
        shuffle_questions_seed=args.shuffle_questions_seed,
        memory_context_max_tokens=args.memory_context_max_tokens,
    )
    if args.resume_prompt_build:
        validate_manifest(manifest, load_manifest(manifest_path))
        for path, expected in (
            (runtime_dir / "questions.json", selected_questions),
            (runtime_dir / "haystack.json", runtime_haystack),
        ):
            if not path.is_file():
                raise RuntimeError(f"Missing runtime input for prompt-build resume: {path}")
            if json.loads(path.read_text(encoding="utf-8")) != expected:
                raise RuntimeError(f"Runtime input does not match prompt-build manifest: {path}")
    else:
        occupied_paths = [
            manifest_path,
            output_dir / CHECKPOINT_DIRNAME,
            output_dir / "memory_workspace",
            output_dir / "prompt_rows.jsonl",
            output_dir / "prompt_build_summary.json",
            runtime_dir,
        ]
        existing = [str(path) for path in occupied_paths if path.exists()]
        if existing:
            raise RuntimeError(
                "Refusing to overwrite existing prompt-build state: " + ", ".join(existing)
            )
        output_dir.mkdir(parents=True, exist_ok=True)

    runtime_dir.mkdir(parents=True, exist_ok=True)
    write_run_provenance(
        path=runtime_dir / RUN_PROVENANCE_FILENAME,
        args=args,
        argv=list(sys.argv),
        resume=args.resume_prompt_build,
    )
    write_json(runtime_dir / "questions.json", selected_questions)
    write_json(runtime_dir / "haystack.json", runtime_haystack)
    memory_config_path = runtime_dir / "memory_config.json"
    write_json(memory_config_path, memory_config)
    if not args.resume_prompt_build:
        atomic_write_json(manifest_path, manifest)

    harness_argv = [
        "evaluation.harness",
        "--domain",
        args.domain,
        "--questions-path",
        str(runtime_dir / "questions.json"),
        "--haystack-path",
        str(runtime_dir / "haystack.json"),
        "--trajectories-path",
        str(data_root / "trajectories.jsonl"),
        "--memory-config-path",
        str(memory_config_path),
        "--output-dir",
        str(output_dir),
        "--model",
        args.reader_model,
        "--base-url",
        args.reader_base_url,
        "--api-keys-env",
        args.reader_api_keys_env,
        "--api-key-env",
        args.reader_api_key_env,
        "--temperature",
        str(args.reader_temperature),
        "--top-p",
        str(args.reader_top_p),
        "--top-k",
        str(args.reader_top_k),
        "--max-completion-tokens",
        str(args.max_completion_tokens),
        "--memory-context-max-tokens",
        str(args.memory_context_max_tokens),
        "--reader-max-concurrent-requests",
        str(args.reader_max_concurrent_requests),
        "--prompt-build-max-workers",
        str(args.prompt_build_max_workers),
        "--timeout-seconds",
        str(args.reader_timeout_seconds),
        "--evaluator-model",
        args.evaluator_model,
        "--evaluator-api-keys-env",
        args.evaluator_api_keys_env,
        "--evaluator-api-key-env",
        args.evaluator_api_key_env,
        "--evaluator-reasoning-effort",
        args.evaluator_reasoning_effort,
        "--evaluator-max-completion-tokens",
        str(args.evaluator_max_completion_tokens),
        "--evaluator-timeout-seconds",
        str(args.evaluator_timeout_seconds),
    ]
    if args.resume_prompt_build:
        harness_argv.append("--resume-prompt-build")
    if args.evaluator_base_url is not None:
        harness_argv.extend(["--evaluator-base-url", args.evaluator_base_url])
    if not args.reader_enable_thinking:
        harness_argv.append("--reader-disable-thinking")
    if args.shuffle_questions_seed is not None:
        harness_argv.extend(["--shuffle-questions-seed", str(args.shuffle_questions_seed)])
    print(json.dumps({"runtime_dir": str(runtime_dir), "method": args.method}, indent=2))
    old_argv = sys.argv
    try:
        sys.argv = harness_argv
        harness_main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
