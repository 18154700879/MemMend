"""Validated, atomic evidence checkpoints for the SDK retrieval agent."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any


MEMORY_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "memory_markdown": {"type": "string"},
        "trajectory_spans": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "trajectory_id": {"type": "string"},
                    "start_state_index": {"type": "integer"},
                    "end_state_index": {"type": "integer"},
                },
                "required": ["trajectory_id", "start_state_index", "end_state_index"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["memory_markdown", "trajectory_spans"],
    "additionalProperties": False,
}


def validate_output(payload: Any, sandbox_dir: Path) -> int:
    if not isinstance(payload, dict) or set(payload) != {"memory_markdown", "trajectory_spans"}:
        raise ValueError("Expected memory_markdown and trajectory_spans only")
    if not isinstance(payload["memory_markdown"], str) or not isinstance(payload["trajectory_spans"], list):
        raise ValueError("memory_markdown must be a string and trajectory_spans a list")
    count = 0
    state_counts: dict[str, int] = {}
    for span in payload["trajectory_spans"]:
        if not isinstance(span, dict) or set(span) != {"trajectory_id", "start_state_index", "end_state_index"}:
            raise ValueError("Invalid trajectory span fields")
        tid, start, end = span["trajectory_id"], span["start_state_index"], span["end_state_index"]
        if not isinstance(tid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", tid):
            raise ValueError("Invalid trajectory ID")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError("State positions must be nonnegative inclusive integers")
        count += end - start + 1
        if count > 20:
            raise ValueError("Evidence spans exceed the 20-state budget")
        if tid not in state_counts:
            source = sandbox_dir / "trajectories" / tid / "trajectory.json"
            if not source.is_file():
                raise ValueError(f"Trajectory is not in this question's haystack: {tid}")
            trajectory = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(trajectory, dict):
                raise ValueError(f"Invalid source trajectory: {tid}")
            states = trajectory.get("states")
            if trajectory.get("id") != tid or not isinstance(states, list):
                raise ValueError(f"Invalid source trajectory: {tid}")
            state_counts[tid] = len(states)
        if end >= state_counts[tid]:
            raise ValueError(f"State position exceeds trajectory length: {tid}")
    return count


def save_memory_output(payload: Any, sandbox_dir: Path) -> dict[str, Any]:
    """Validate every reference before replacing the last good checkpoint."""
    count = validate_output(payload, sandbox_dir)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=sandbox_dir,
                                         prefix=".memory_output_", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(sandbox_dir / "memory_module_output.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"saved": True, "path": "memory_module_output.json", "source_state_count": count,
            "sha256": hashlib.sha256(content.encode()).hexdigest()}


def recover_final_response(text: str, sandbox_dir: Path) -> dict[str, Any] | None:
    """Recover only a complete schema-valid JSON response; never extract guesses."""
    if (sandbox_dir / "memory_module_output.json").exists():
        return None
    candidate = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", candidate, flags=re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    try:
        payload = json.loads(candidate)
        return save_memory_output(payload, sandbox_dir)
    except (ValueError, OSError, TypeError):
        return None
