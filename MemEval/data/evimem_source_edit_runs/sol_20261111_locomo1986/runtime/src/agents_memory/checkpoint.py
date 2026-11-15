"""Durable checkpoint helpers for benchmark runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class CheckpointPersistenceError(RuntimeError):
    """Raised when a completed result cannot be durably checkpointed."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.fullmatch(run_id) or run_id in {".", ".."}:
        raise ValueError(
            "run ID must be a safe path component containing only letters, "
            "digits, dots, underscores, and hyphens"
        )
    return run_id


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically replace *path* with a durable JSON representation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(f"Invalid checkpoint file {path}: {err}") from err
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint file {path}: expected an object")
    return payload


def validate_manifest(manifest: dict, expected_identity: dict) -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint manifest schema")
    if manifest.get("identity") != expected_identity:
        raise ValueError("Checkpoint identity does not match this benchmark invocation")
    if not isinstance(manifest.get("outputs"), dict):
        raise ValueError("Checkpoint manifest has invalid outputs")


def conversation_path(
    checkpoint_dir: Path, system: str, ordinal: int, sample_id: str
) -> Path:
    sample_hash = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:12]
    return (
        checkpoint_dir
        / "systems"
        / system
        / "conversations"
        / f"{ordinal:04d}-{sample_hash}.json"
    )


def validate_conversation_checkpoint(
    payload: dict,
    *,
    system: str,
    sample_id: str,
    ordinal: int,
    expected_question_ids: list[str],
) -> list[dict]:
    expected = set(expected_question_ids)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported conversation checkpoint schema")
    if (
        payload.get("system") != system
        or payload.get("sample_id") != sample_id
        or payload.get("conversation_ordinal") != ordinal
        or payload.get("expected_question_ids") != expected_question_ids
    ):
        raise ValueError("Conversation checkpoint identity mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Conversation checkpoint rows must be a list")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Conversation checkpoint contains a non-object row")
        question_id = row.get("question_id")
        if question_id not in expected or row.get("sample_id") != sample_id:
            raise ValueError("Conversation checkpoint contains an unexpected row")
        if question_id in by_id:
            raise ValueError("Conversation checkpoint contains duplicate question IDs")
        by_id[question_id] = row
    return [by_id[qid] for qid in expected_question_ids if qid in by_id]


def conversation_payload(
    *,
    system: str,
    sample_id: str,
    ordinal: int,
    expected_question_ids: list[str],
    rows: list[dict],
) -> dict:
    present = {row["question_id"] for row in rows}
    return {
        "schema_version": SCHEMA_VERSION,
        "system": system,
        "conversation_ordinal": ordinal,
        "sample_id": sample_id,
        "expected_question_ids": expected_question_ids,
        "rows": rows,
        "status": "complete" if present == set(expected_question_ids) else "partial",
    }
