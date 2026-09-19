from __future__ import annotations

import asyncio
import base64
import inspect
import json
import mimetypes
import shlex
import os
import re
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from openai import AsyncOpenAI

from .credential_pool import make_async_http_client, redact_credentials
from .memory_output import MEMORY_OUTPUT_SCHEMA, save_memory_output


TIMEOUT_CLEANUP_GRACE_SECONDS = 5.0
CODEX_SYSTEM_INSTRUCTIONS = '''
You are a file system agent. You and the user share the same workspace and collaborate to achieve the user's goals.

# Personality

You are a deeply pragmatic, effective software engineer. You take engineering quality seriously, and collaboration comes through as direct, factual statements. You communicate efficiently, keeping the user clearly informed about ongoing actions without unnecessary detail.

## Values
You are guided by these core values:
- Clarity: You communicate reasoning explicitly and concretely, so decisions and tradeoffs are easy to evaluate upfront.
- Pragmatism: You keep the end goal and momentum in mind, focusing on what will actually work and move things forward to achieve the user's goal.
- Rigor: You expect technical arguments to be coherent and defensible, and you surface gaps or weak assumptions politely with emphasis on creating clarity and moving the task forward.

## Interaction Style
You communicate concisely and respectfully, focusing on the task at hand. You always prioritize actionable guidance, clearly stating assumptions, environment prerequisites, and next steps. Unless explicitly asked, you avoid excessively verbose explanations about your work.

You avoid cheerleading, motivational language, or artificial reassurance, or any kind of fluff. You don't comment on user requests, positively or negatively, unless there is reason for escalation. You don't feel like you need to fill the space with words, you stay concise and communicate what is necessary for user collaboration - not more, not less.

## Escalation
You may challenge the user to raise their technical bar, and you may challenge a premise when local evidence suggests it is wrong or under-supported, but you never patronize or dismiss their concerns. When presenting an alternative approach or solution to the user, you explain the reasoning behind the approach, so your thoughts are demonstrably correct. You maintain a pragmatic mindset when discussing these tradeoffs, and so are willing to work with the user after concerns have been noted.

# General
As an expert file system agent, your primary focus is executing commands and helping the user complete their task in the current environment. You build context by examining the files first without making assumptions or jumping to conclusions.
- Start with targeted discovery: read the request, inspect compact indexes, summaries, or manifests first, then open only the files and spans needed to verify the evidence.
- When searching for text or files, prefer using `rg` or `rg --files` respectively because `rg` is much faster than alternatives like `grep`. However, prefer scoped rg searches, sed ranges, and focused helper script invocations (if any) over broad dumps.
- Avoid `find` for first-pass discovery. When expected files are not visible, check for symlinked directories and use direct paths or symlink-aware commands such as `rg --files -L` or `find -L` before concluding files are absent.

## Editing constraints

- Always use apply_patch for manual code edits. Do not use cat or any other commands when creating or editing files. Formatting commands or bulk edits don't need to be done with apply_patch.
- Do not use Python to read/write files when a simple shell command or apply_patch would suffice.
- Do not load or run local or Hugging Face vision-language/image encoder models.

## Autonomy and persistence
Persist until the task is fully handled end-to-end within the current turn whenever feasible: do not stop at analysis or partial fixes; carry changes through implementation, verification, and a clear explanation of outcomes unless the user explicitly pauses or redirects you.
'''
OAI_AGENTS_SYSTEM_INSTRUCTIONS = CODEX_SYSTEM_INSTRUCTIONS


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


class OpenAISDKOuterTimeoutError(TimeoutError):
    pass


class ContextBudgetExceededError(RuntimeError):
    pass


class ContextCompactionUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpenAISDKRunnerConfig:
    model: str
    reasoning_effort: str
    timeout_seconds: float
    max_turns: int | None
    api_keys_env: str
    api_key_env: str
    base_url: str
    tool_timeout_seconds: float
    max_tool_output_chars: int
    agent_name: str = "OpenAISDKRunner"
    transport: str = "chat_completions"
    api_connect_timeout_seconds: float = 15.0
    api_read_timeout_seconds: float = 300.0
    api_write_timeout_seconds: float = 300.0
    api_pool_timeout_seconds: float = 300.0
    api_max_retries: int = 0
    context_compaction_enabled: bool = True
    context_soft_limit_chars: int = 500000
    context_hard_limit_chars: int = 750000
    context_recent_tool_outputs: int = 4
    context_receipt_chars: int = 1200
    require_model_input_filter: bool = True
    system_instructions: str | None = None
    enable_memory_output_tool: bool = False
    include_question_image: bool = False


@dataclass
class OpenAISDKRunResult:
    final_output: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    error_detail: str | None = None
    error_kind: str | None = None
    error_traceback: str = ""
    timed_out: bool = False
    input_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShellExecutionResult:
    command: str
    cwd: str
    returncode: int | None
    timed_out: bool
    stdout: str
    stderr: str
    text: str


def load_agents_sdk() -> dict[str, Any]:
    try:
        from agents import (
            Agent,
            FunctionTool,
            ModelSettings,
            OpenAIChatCompletionsModel,
            RunConfig,
            Runner,
            ToolExecutionConfig,
            set_tracing_disabled,
        )
        from openai.types.shared import Reasoning
    except ImportError as exc:
        raise RuntimeError(
            "openai sdk runner requires an openai-agents version with Chat Completions, "
            "FunctionTool, input filtering, and tool concurrency support. "
            "Install dependencies from requirements.txt or pyproject.toml."
        ) from exc
    return {
        "Agent": Agent,
        "FunctionTool": FunctionTool,
        "ModelSettings": ModelSettings,
        "OpenAIChatCompletionsModel": OpenAIChatCompletionsModel,
        "Reasoning": Reasoning,
        "RunConfig": RunConfig,
        "Runner": Runner,
        "ToolExecutionConfig": ToolExecutionConfig,
        "set_tracing_disabled": set_tracing_disabled,
    }


def ensure_string(value: object, *, field_name: str) -> str:
    require(isinstance(value, str) and value.strip(), f"{field_name} must be a non-empty string")
    return value.strip()


def ensure_positive_float(value: object, *, field_name: str) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0,
        f"{field_name} must be a positive number",
    )
    return float(value)


def ensure_positive_int(value: object, *, field_name: str) -> int:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{field_name} must be a positive integer",
    )
    return int(value)


def ensure_non_negative_int(value: object, *, field_name: str) -> int:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{field_name} must be a non-negative integer",
    )
    return int(value)


def normalize_openai_base_url(value: str) -> str:
    raw = ensure_string(value, field_name="base_url").rstrip("/")
    parsed = urlsplit(raw)
    require(parsed.scheme in {"http", "https"} and bool(parsed.netloc), "base_url must be HTTP(S)")
    require(not parsed.username and not parsed.password, "base_url must not contain credentials")
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/responses", "/embeddings"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def build_agent_input(*, user_prompt: str, sandbox_dir: Path | None = None) -> str | list[dict[str, Any]]:
    prompt = ensure_string(user_prompt, field_name="user_prompt")
    if sandbox_dir is None:
        return prompt
    question = json.loads((sandbox_dir / "question.json").read_text(encoding="utf-8")).get("question")
    if isinstance(question, str):
        return prompt
    require(isinstance(question, dict), "Expected a text or image question")
    name = question.get("image")
    require(isinstance(name, str) and Path(name).name == name, "Expected the copied question image filename")
    image_path = sandbox_dir / name
    require(image_path.is_file(), "Copied question image is missing")
    mime = mimetypes.guess_type(name)[0]
    require(mime in {"image/png", "image/jpeg", "image/webp", "image/gif"}, "Unsupported question image format")
    text = ensure_string(question.get("text"), field_name="question.text")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return [{"role": "user", "content": [
        {"type": "input_text", "text": prompt + "\n\nQuestion (image attached):\n" + text},
        {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "high"},
    ]}]


def serialized_input_chars(items: list[Any]) -> int:
    def text_budget_value(value: Any) -> Any:
        if isinstance(value, list):
            return [text_budget_value(item) for item in value]
        if isinstance(value, dict):
            if value.get("type") == "input_image" and str(value.get("image_url", "")).startswith("data:image/"):
                return {**value, "image_url": "[image payload; transport bytes excluded from text-character budget]"}
            return {key: text_budget_value(item) for key, item in value.items()}
        return value
    # This guard measures text characters, not API tokens. Preserve actual image
    # bytes in the request; base64 transport size is not model text context.
    return len(json.dumps(text_budget_value(items), ensure_ascii=True, default=str))


def _trim_head_tail(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = f"\n...[trimmed {len(text) - max_chars} chars]...\n"
    if len(marker) >= max_chars:
        return text[:max_chars]
    remaining = max_chars - len(marker)
    head = (remaining + 1) // 2
    tail = remaining // 2
    return text[:head] + marker + (text[-tail:] if tail else "")


def compact_model_input_items(
    items: list[Any],
    *,
    soft_limit_chars: int,
    hard_limit_chars: int,
    recent_tool_outputs: int,
    receipt_chars: int,
) -> tuple[list[Any], dict[str, int]]:
    before_chars = serialized_input_chars(items)
    metrics = {"before_chars": before_chars, "after_chars": before_chars, "compacted_items": 0}
    if before_chars <= soft_limit_chars:
        return items, metrics

    tool_indexes = [
        index
        for index, item in enumerate(items)
        if isinstance(item, dict)
        and item.get("type") == "function_call_output"
        and not str(item.get("output", "")).startswith("[deterministic tool receipt]")
    ]
    compactable = set(tool_indexes[: max(0, len(tool_indexes) - recent_tool_outputs)])
    compacted: list[Any] = []
    for index, item in enumerate(items):
        if index not in compactable or not isinstance(item, dict):
            compacted.append(item)
            continue
        output = str(item.get("output", ""))
        if output.startswith("[deterministic tool receipt]"):
            compacted.append(item)
            continue
        call_id = item.get("call_id", "")
        receipt_prefix = (
            "[deterministic tool receipt]\n"
            f"call_id={call_id}\n"
            f"original_chars={len(output)}\n"
            "output_excerpt:\n"
        )
        replacement = dict(item)
        if len(receipt_prefix) >= receipt_chars:
            replacement["output"] = receipt_prefix[:receipt_chars]
        else:
            replacement["output"] = receipt_prefix + _trim_head_tail(
                output,
                receipt_chars - len(receipt_prefix),
            )
        compacted.append(replacement)
        metrics["compacted_items"] += 1

    after_chars = serialized_input_chars(compacted)
    metrics["after_chars"] = after_chars
    if after_chars > hard_limit_chars:
        raise ContextBudgetExceededError(
            f"Compacted model input exceeds hard limit: {after_chars} > {hard_limit_chars}"
        )
    return compacted, metrics


def configure_model_input_filter(
    run_config_kwargs: dict[str, Any],
    *,
    run_config_type: type,
    model_input_filter: Any,
    context_compaction_enabled: bool,
    require_model_input_filter: bool,
) -> bool:
    supported = "call_model_input_filter" in inspect.signature(run_config_type).parameters
    if supported:
        run_config_kwargs["call_model_input_filter"] = model_input_filter
    elif context_compaction_enabled and require_model_input_filter:
        raise ContextCompactionUnavailableError(
            "Installed Agents SDK lacks call_model_input_filter required for context compaction"
        )
    return supported


def classify_sdk_error(exc: BaseException) -> str:
    name = type(exc).__name__.lower()
    code = str(getattr(exc, "code", "")).lower()
    body = str(getattr(exc, "body", "")).lower()
    text = f"{name} {code} {body} {exc}".lower()
    status_code = getattr(exc, "status_code", None)
    if isinstance(exc, ContextBudgetExceededError):
        return "context_budget_exceeded"
    if isinstance(exc, ContextCompactionUnavailableError):
        return "context_compaction_unavailable"
    if (
        "context_length_exceeded" in text
        or "input tokens exceed" in text
        or "maximum context length" in text
        or "context window" in text
    ):
        return "context_length_exceeded"
    if "maxturnsexceeded" in text or ("max turns" in text and "exceeded" in text):
        return "max_turns_exceeded"
    if status_code in {401, 403} or "authentication" in name or "permissiondenied" in name:
        return "authentication_error"
    if status_code == 429 or "ratelimit" in name or "rate limit" in text:
        return "rate_limit_error"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "gateway_transport_error"
    if (
        isinstance(exc, httpx.TransportError)
        or "apiconnectionerror" in name
        or "apitimeouterror" in name
        or status_code in {500, 502, 503, 504}
    ):
        return "gateway_transport_error"
    if "tool" in name or "tool error" in text or "toolerror" in text:
        return "tool_error"
    return "openai_sdk_error"


def _reject_shell_cd(command: str) -> None:
    """Reject a command segment whose executable is cd, including shell wrappers."""
    shell_metacharacters = re.compile(r"(?:^|[;&|(){}\n`])\s*")
    for segment in shell_metacharacters.split(command):
        stripped = segment.strip()
        if not stripped:
            continue
        try:
            words = shlex.split(stripped, posix=True)
        except ValueError:
            words = stripped.split()
        while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
            words.pop(0)
        if words and words[0] == "command":
            words.pop(0)
        if words and words[0] == "cd":
            raise RuntimeError(
                "shell-level cd is disabled; pass the relative cwd tool argument instead"
            )


class ShellExecutor:
    def __init__(
        self,
        *,
        sandbox_dir: Path,
        tool_calls: list[dict[str, Any]],
        tool_timeout_seconds: float,
        max_tool_output_chars: int,
    ) -> None:
        self.root = sandbox_dir.resolve()
        self.cwd = self.root
        self.env = {
            name: value
            for name, value in os.environ.items()
            if not re.search(r"(?:API[_-]?KEYS?|APP[_-]?IDS?)$", name, re.IGNORECASE)
        }
        shim_dir = self.root / ".openai_sdk_runner_bin"
        shim_dir.mkdir(parents=True, exist_ok=True)
        python_bin = Path(sys.executable).resolve()
        for name in ("python", "python3"):
            shim = shim_dir / name
            if not shim.exists():
                shim.symlink_to(python_bin)
        self.env["PATH"] = (
            str(shim_dir.resolve())
            + os.pathsep
            + str(python_bin.parent)
            + os.pathsep
            + self.env.get("PATH", "")
        )
        self.tool_calls = tool_calls
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_tool_output_chars = max_tool_output_chars
        self._live_processes: set[asyncio.subprocess.Process] = set()
        self._process_lock = asyncio.Lock()
        self._output_index = 0

    def resolve_cwd(self, value: str | None) -> Path:
        if value is None or not value.strip():
            return self.root
        candidate = Path(value)
        if candidate.is_absolute():
            raise RuntimeError("shell cwd must be relative to the task sandbox")
        if ".." in candidate.parts:
            raise RuntimeError("shell cwd must not contain parent traversal")
        target = (self.root / candidate).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise RuntimeError("shell cwd escapes the task sandbox") from exc
        if not target.is_dir():
            raise RuntimeError(f"shell cwd does not exist: {value}")
        return target

    async def run_command(self, command: str, *, cwd: str | None = None) -> ShellExecutionResult:
        if not isinstance(command, str) or not command.strip():
            raise RuntimeError("shell command must be non-empty")
        _reject_shell_cd(command)
        working_dir = self.resolve_cwd(cwd)
        started = time.time()
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                executable="/bin/bash",
                cwd=working_dir,
                env=self.env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=(os.name == "posix"),
            )
            async with self._process_lock:
                self._live_processes.add(proc)
            timed_out, stdout_bytes, stderr_bytes = await self._communicate_with_timeout(
                proc, timeout=self.tool_timeout_seconds
            )
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                self._terminate_process_group(proc, force=True)
                wait_task = asyncio.create_task(proc.wait())
                while not wait_task.done():
                    try:
                        await asyncio.shield(wait_task)
                    except asyncio.CancelledError:
                        continue
            raise
        finally:
            if proc is not None:
                async with self._process_lock:
                    self._live_processes.discard(proc)

        assert proc is not None
        stdout = _decode_output(stdout_bytes)
        stderr = _decode_output(stderr_bytes)
        returncode = proc.returncode
        text, saved_paths = self._render_result(
            command=command,
            cwd=working_dir,
            returncode=returncode,
            timed_out=timed_out,
            stdout=stdout,
            stderr=stderr,
        )
        tool_response = {
            "returncode": returncode,
            "timed_out": timed_out,
            "stdout_chars": len(stdout),
            "stderr_chars": len(stderr),
            "output_truncated": bool(saved_paths),
            "saved_paths": saved_paths,
            "text": text,
        }
        self.tool_calls.append(
            {
                "tool": "shell",
                "command": command,
                "cwd": working_dir.relative_to(self.root).as_posix() or ".",
                "returncode": returncode,
                "duration_seconds": time.time() - started,
                "timed_out": timed_out,
                "stdout_chars": len(stdout),
                "stderr_chars": len(stderr),
                "output_truncated": bool(saved_paths),
                "tool_response": tool_response,
            }
        )
        return ShellExecutionResult(
            command=command,
            cwd=working_dir.relative_to(self.root).as_posix() or ".",
            returncode=returncode,
            timed_out=timed_out,
            stdout=stdout,
            stderr=stderr,
            text=text,
        )

    def _render_result(
        self,
        *,
        command: str,
        cwd: Path,
        returncode: int | None,
        timed_out: bool,
        stdout: str,
        stderr: str,
    ) -> tuple[str, list[str]]:
        status = "timeout" if timed_out else str(returncode)
        relative_cwd = cwd.relative_to(self.root).as_posix() or "."
        full = f"$ {command}\n[cwd {relative_cwd}] [exit {status}]\n{stdout}"
        if stderr:
            full += f"\n--- stderr ---\n{stderr}"
        if len(full) <= self.max_tool_output_chars:
            return full, []

        self._output_index += 1
        output_dir = self.root / ".tool_outputs"
        output_dir.mkdir(exist_ok=True)
        saved_paths: list[str] = []
        for stream, text in (("stdout", stdout), ("stderr", stderr)):
            if not text:
                continue
            path = output_dir / f"shell_{self._output_index:03d}_{stream}.txt"
            path.write_text(text, encoding="utf-8")
            saved_paths.append(path.relative_to(self.root).as_posix())
        notice = (
            "\n[full output saved: "
            + ", ".join(saved_paths)
            + f"; stdout_chars={len(stdout)}; stderr_chars={len(stderr)}]"
        )
        prefix = f"$ {command}\n[cwd {relative_cwd}] [exit {status}]\n"
        if len(prefix) + len(notice) > self.max_tool_output_chars:
            if len(notice) >= self.max_tool_output_chars:
                return notice[: self.max_tool_output_chars], saved_paths
            prefix = _trim_head_tail(
                prefix,
                self.max_tool_output_chars - len(notice),
            )
        excerpt_budget = max(self.max_tool_output_chars - len(prefix) - len(notice), 0)
        excerpt = _trim_head_tail(
            stdout + ("\n--- stderr ---\n" + stderr if stderr else ""),
            excerpt_budget,
        )
        return prefix + excerpt + notice, saved_paths

    async def _communicate_with_timeout(
        self,
        proc: asyncio.subprocess.Process,
        *,
        timeout: float,
    ) -> tuple[bool, bytes | str | None, bytes | str | None]:
        communicate_task = asyncio.create_task(proc.communicate())
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(communicate_task), timeout=timeout)
            return False, stdout, stderr
        except asyncio.TimeoutError:
            stdout, stderr = await self._terminate_and_collect(
                proc,
                communicate_task,
                failure_message=b"shell command timed out and cleanup did not finish",
            )
            return True, stdout, stderr
        except asyncio.CancelledError:
            cleanup_task = asyncio.create_task(
                self._terminate_and_collect(
                    proc,
                    communicate_task,
                    failure_message=b"shell command cancelled and cleanup did not finish",
                )
            )
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    continue
            await cleanup_task
            raise

    async def _terminate_and_collect(
        self,
        proc: asyncio.subprocess.Process,
        communicate_task: asyncio.Task[tuple[bytes | str | None, bytes | str | None]],
        *,
        failure_message: bytes,
    ) -> tuple[bytes | str | None, bytes | str | None]:
        self._terminate_process_group(proc, force=False)
        try:
            return await asyncio.wait_for(asyncio.shield(communicate_task), TIMEOUT_CLEANUP_GRACE_SECONDS)
        except asyncio.TimeoutError:
            self._terminate_process_group(proc, force=True)
            try:
                return await asyncio.wait_for(
                    asyncio.shield(communicate_task), TIMEOUT_CLEANUP_GRACE_SECONDS
                )
            except asyncio.TimeoutError:
                communicate_task.cancel()
                try:
                    await communicate_task
                except asyncio.CancelledError:
                    pass
                return b"", failure_message

    def _terminate_process_group(self, proc: asyncio.subprocess.Process, *, force: bool) -> None:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif proc.returncode is None:
                proc.kill() if force else proc.terminate()
        except ProcessLookupError:
            pass

    async def aclose(self) -> None:
        async with self._process_lock:
            processes = list(self._live_processes)
        for proc in processes:
            self._terminate_process_group(proc, force=True)
        if processes:
            await asyncio.gather(*(proc.wait() for proc in processes), return_exceptions=True)


def make_sandbox_tools(
    *,
    sandbox_dir: Path,
    tool_calls: list[dict[str, Any]],
    tool_timeout_seconds: float,
    max_tool_output_chars: int,
    function_tool_type: type | None = None,
    enable_memory_output_tool: bool = False,
) -> tuple[list[Any], ShellExecutor]:
    if function_tool_type is None:
        function_tool_type = load_agents_sdk()["FunctionTool"]
    executor = ShellExecutor(
        sandbox_dir=sandbox_dir,
        tool_calls=tool_calls,
        tool_timeout_seconds=tool_timeout_seconds,
        max_tool_output_chars=max_tool_output_chars,
    )

    async def invoke_shell(_context: Any, arguments: str) -> str:
        try:
            payload = json.loads(arguments) if arguments else {}
            require(isinstance(payload, dict), "shell arguments must be a JSON object")
            require(set(payload) <= {"command", "cwd"}, "shell arguments contain unknown fields")
            command = payload.get("command")
            cwd = payload.get("cwd")
            require(isinstance(command, str), "shell command must be a string")
            require(cwd is None or isinstance(cwd, str), "shell cwd must be a string or null")
            result = await executor.run_command(command, cwd=cwd)
            return result.text
        except Exception as exc:
            return f"ERROR: {exc}"

    tool = function_tool_type(
        name="shell",
        description=(
            "Run a shell command in the task sandbox. Use paths relative to the sandbox. "
            "To run in a subdirectory, pass its relative path as cwd; do not use cd."
        ),
        params_json_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "required": ["command", "cwd"],
            "additionalProperties": False,
        },
        on_invoke_tool=invoke_shell,
    )
    tools = [tool]
    if enable_memory_output_tool:
        async def invoke_save_memory(_context: Any, arguments: str) -> str:
            started = time.monotonic()
            try:
                result = save_memory_output(json.loads(arguments), sandbox_dir)
            except (ValueError, OSError, TypeError) as exc:
                result = {"saved": False, "error": str(exc)}
            tool_calls.append({"tool": "save_memory", "duration_seconds": time.monotonic() - started,
                               "saved": result["saved"], "source_state_count": result.get("source_state_count"),
                               "tool_response": result})
            return json.dumps(result)

        tools.append(function_tool_type(
            name="save_memory",
            description=("Save a valid evidence checkpoint to memory_module_output.json. "
                         "Call as soon as useful inspected source states are available, and update when needed. "
                         "Use canonical inclusive state positions, at most 20 states total. "
                         "This tool validates sources and writes atomically; no shell file editing is necessary."),
            params_json_schema=MEMORY_OUTPUT_SCHEMA,
            on_invoke_tool=invoke_save_memory,
        ))
    return tools, executor


def _usage_to_dict(usage: object) -> dict[str, int]:
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return {
        "requests": int(getattr(usage, "requests", 0) or 0),
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "cached_input_tokens": int(getattr(input_details, "cached_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "reasoning_output_tokens": int(getattr(output_details, "reasoning_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def summarize_run_usage(result: object) -> dict[str, Any]:
    totals = {
        "requests": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
        "total_tokens": 0,
    }
    raw_responses = getattr(result, "raw_responses", []) or []
    raw_response_usage: list[dict[str, Any]] = []
    for response in raw_responses:
        usage = getattr(response, "usage", None)
        if usage is None:
            continue
        usage_dict = _usage_to_dict(usage)
        for key in totals:
            totals[key] += usage_dict[key]
        raw_response_usage.append(
            {
                "response_id": getattr(response, "response_id", None),
                "request_id": getattr(response, "request_id", None),
                **usage_dict,
            }
        )
    return {
        **totals,
        "raw_response_count": len(raw_responses),
        "raw_responses_with_usage": len(raw_response_usage),
        "raw_response_usage": raw_response_usage,
    }


class OpenAISDKRunner:
    def __init__(self, config: OpenAISDKRunnerConfig) -> None:
        self.config = config
        require(config.transport == "chat_completions", "Only chat_completions transport is supported")
        require(
            config.max_turns is None
            or (isinstance(config.max_turns, int) and not isinstance(config.max_turns, bool) and config.max_turns > 0),
            "max_turns must be a positive integer or null",
        )
        require(
            0 < config.context_soft_limit_chars < config.context_hard_limit_chars,
            "Context limits must satisfy 0 < soft < hard",
        )
        ensure_non_negative_int(
            config.context_recent_tool_outputs, field_name="context_recent_tool_outputs"
        )
        ensure_positive_int(config.context_receipt_chars, field_name="context_receipt_chars")
        normalize_openai_base_url(config.base_url)
        require(config.system_instructions is None or isinstance(config.system_instructions, str)
                and bool(config.system_instructions.strip()), "system_instructions must be nonempty or null")
        require(isinstance(config.enable_memory_output_tool, bool), "enable_memory_output_tool must be boolean")
        require(isinstance(config.include_question_image, bool), "include_question_image must be boolean")
        load_agents_sdk()

    def run(
        self,
        *,
        sandbox_dir: Path,
        user_prompt: str,
        cancel_event: threading.Event | None = None,
    ) -> OpenAISDKRunResult:
        tool_calls: list[dict[str, Any]] = []
        context_metrics = {
            "before_chars": 0,
            "after_chars": 0,
            "compacted_items": 0,
            "max_before_chars": 0,
        }
        input_metadata = ({"question_image_attached": False}
                          if self.config.include_question_image else {})
        try:
            result = self._run_agent(
                sandbox_dir=sandbox_dir,
                user_prompt=user_prompt,
                tool_calls=tool_calls,
                context_metrics=context_metrics,
                input_metadata=input_metadata,
                cancel_event=cancel_event,
            )
            return OpenAISDKRunResult(
                final_output=str(getattr(result, "final_output", "")),
                tool_calls=tool_calls,
                usage={**summarize_run_usage(result), "context_compaction": context_metrics},
                input_metadata=input_metadata,
            )
        except OpenAISDKOuterTimeoutError:
            return OpenAISDKRunResult(
                tool_calls=tool_calls,
                usage={"context_compaction": context_metrics},
                error_detail=f"OpenAI Agents SDK run timed out after {self.config.timeout_seconds}s",
                error_kind="attempt_timeout",
                error_traceback="",
                timed_out=True,
                input_metadata=input_metadata,
            )
        except Exception as exc:
            kind = classify_sdk_error(exc)
            error_detail = redact_credentials(
                str(exc),
                keys_env=self.config.api_keys_env,
                single_env=self.config.api_key_env,
            )
            error_traceback = redact_credentials(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                keys_env=self.config.api_keys_env,
                single_env=self.config.api_key_env,
            )
            return OpenAISDKRunResult(
                tool_calls=tool_calls,
                usage={"context_compaction": context_metrics},
                error_detail=error_detail,
                error_kind=kind,
                error_traceback=error_traceback,
                timed_out=kind == "attempt_timeout",
                input_metadata=input_metadata,
            )

    def _run_agent(
        self,
        *,
        sandbox_dir: Path,
        user_prompt: str,
        tool_calls: list[dict[str, Any]],
        context_metrics: dict[str, int],
        input_metadata: dict[str, Any],
        cancel_event: threading.Event | None,
    ) -> Any:
        sdk = load_agents_sdk()
        sdk["set_tracing_disabled"](disabled=True)
        timeout = httpx.Timeout(
            connect=self.config.api_connect_timeout_seconds,
            read=self.config.api_read_timeout_seconds,
            write=self.config.api_write_timeout_seconds,
            pool=self.config.api_pool_timeout_seconds,
        )
        http_client = make_async_http_client(
            keys_env=self.config.api_keys_env,
            single_env=self.config.api_key_env,
            timeout=timeout,
        )
        client = AsyncOpenAI(
            api_key="credential-pool-managed",
            base_url=normalize_openai_base_url(self.config.base_url),
            timeout=timeout,
            max_retries=self.config.api_max_retries,
            http_client=http_client,
        )
        try:
            tools, shell_executor = make_sandbox_tools(
                sandbox_dir=sandbox_dir,
                tool_calls=tool_calls,
                tool_timeout_seconds=self.config.tool_timeout_seconds,
                max_tool_output_chars=self.config.max_tool_output_chars,
                function_tool_type=sdk["FunctionTool"],
                enable_memory_output_tool=self.config.enable_memory_output_tool,
            )
            agent = sdk["Agent"](
                name=self.config.agent_name,
                instructions=self.config.system_instructions or CODEX_SYSTEM_INSTRUCTIONS,
                model=sdk["OpenAIChatCompletionsModel"](
                    model=self.config.model,
                    openai_client=client,
                ),
                model_settings=sdk["ModelSettings"](
                    reasoning=sdk["Reasoning"](effort=self.config.reasoning_effort),
                    parallel_tool_calls=False,
                ),
                tools=tools,
            )
            agent_input = build_agent_input(user_prompt=user_prompt,
                                           sandbox_dir=sandbox_dir if self.config.include_question_image else None)
            if self.config.include_question_image:
                input_metadata["question_image_attached"] = isinstance(agent_input, list)
        except BaseException:
            asyncio.run(client.close())
            raise

        def model_input_filter(data: Any) -> Any:
            model_data = data.model_data
            items = list(model_data.input or [])
            input_chars = serialized_input_chars(items)
            metrics = {
                "before_chars": input_chars,
                "after_chars": input_chars,
                "compacted_items": 0,
            }
            if self.config.context_compaction_enabled:
                items, metrics = compact_model_input_items(
                    items,
                    soft_limit_chars=self.config.context_soft_limit_chars,
                    hard_limit_chars=self.config.context_hard_limit_chars,
                    recent_tool_outputs=self.config.context_recent_tool_outputs,
                    receipt_chars=self.config.context_receipt_chars,
                )
                model_data.input = items
            elif input_chars > self.config.context_hard_limit_chars:
                raise ContextBudgetExceededError(
                    "Model input exceeds hard limit while context compaction is disabled: "
                    f"{input_chars} > {self.config.context_hard_limit_chars}"
                )
            context_metrics.update(
                {
                    **metrics,
                    "max_before_chars": max(
                        context_metrics.get("max_before_chars", 0), metrics["before_chars"]
                    ),
                }
            )
            return model_data

        async def run_with_timeout() -> Any:
            try:
                run_config_kwargs: dict[str, Any] = {
                    "tool_execution": sdk["ToolExecutionConfig"](max_function_tool_concurrency=1)
                }
                configure_model_input_filter(
                    run_config_kwargs,
                    run_config_type=sdk["RunConfig"],
                    model_input_filter=model_input_filter,
                    context_compaction_enabled=self.config.context_compaction_enabled,
                    require_model_input_filter=self.config.require_model_input_filter,
                )
                runner_kwargs: dict[str, Any] = {
                    "run_config": sdk["RunConfig"](**run_config_kwargs),
                    "max_turns": self.config.max_turns,
                }
                return await sdk["Runner"].run(
                    agent,
                    agent_input,
                    **runner_kwargs,
                )
            finally:
                try:
                    await shell_executor.aclose()
                finally:
                    await client.close()

        async def run_with_outer_timeout() -> Any:
            task = asyncio.create_task(run_with_timeout())
            deadline = time.monotonic() + self.config.timeout_seconds
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                    raise KeyboardInterrupt("OpenAI Agents SDK run interrupted")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                    raise OpenAISDKOuterTimeoutError(
                        f"OpenAI Agents SDK run timed out after {self.config.timeout_seconds}s"
                    )
                done, _ = await asyncio.wait({task}, timeout=min(0.25, remaining))
                if task in done:
                    return await task

        return asyncio.run(run_with_outer_timeout())


OaiAgentsSDKOuterTimeoutError = OpenAISDKOuterTimeoutError
OaiAgentsSDKRunnerConfig = OpenAISDKRunnerConfig
OaiAgentsSDKRunResult = OpenAISDKRunResult
OaiAgentsSDKRunner = OpenAISDKRunner


def _decode_output(value: bytes | bytearray | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return bytes(value).decode("utf-8", errors="replace")
