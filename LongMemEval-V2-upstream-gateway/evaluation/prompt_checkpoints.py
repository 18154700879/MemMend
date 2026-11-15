from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, TextIO


MANIFEST_SCHEMA_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "prompt_build_manifest.json"
CHECKPOINT_DIRNAME = "prompt_row_checkpoints"
_RUNTIME_POLICY_KEYS = {"max_retries", "api_max_retries", "timeout_seconds"}
_CREDENTIAL_KEYS = {"api_key", "api_keys", "api_key_value", "api_keys_value"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )


def payload_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    require(path.is_file(), f"Missing file for prompt-build identity: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _without_runtime_policy(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_runtime_policy(item)
            for key, item in value.items()
            if key not in _RUNTIME_POLICY_KEYS and key not in _CREDENTIAL_KEYS
        }
    if isinstance(value, list):
        return [_without_runtime_policy(item) for item in value]
    return value


def _question_image_digests(questions: list[dict[str, Any]]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for question in questions:
        question_id = question.get("id")
        question_value = question.get("question")
        if not isinstance(question_id, str) or not isinstance(question_value, dict):
            continue
        image_path = question_value.get("image")
        if isinstance(image_path, str):
            digests[question_id] = file_sha256(Path(image_path))
    return digests


def build_prompt_manifest(
    *,
    domain: str,
    questions: list[dict[str, Any]],
    haystack: dict[str, list[str]],
    trajectories_path: Path,
    memory_config: dict[str, Any] | None,
    system_prompt: str,
    shuffle_questions_seed: int | None,
    memory_context_max_tokens: int,
) -> dict[str, Any]:
    identity = {
        "domain": domain,
        "questions": questions,
        "question_image_sha256": _question_image_digests(questions),
        "haystack": haystack,
        "trajectories_sha256": file_sha256(trajectories_path),
        "memory_config": _without_runtime_policy(memory_config),
        "system_prompt": system_prompt,
        "shuffle_questions_seed": shuffle_questions_seed,
        "memory_context_max_tokens": memory_context_max_tokens,
    }
    question_ids = [question.get("id") for question in questions]
    require(
        all(isinstance(question_id, str) and question_id for question_id in question_ids),
        "Prompt-build manifest questions must have non-empty string ids",
    )
    require(len(set(question_ids)) == len(question_ids), "Prompt-build manifest has duplicate question ids")
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "fingerprint": payload_sha256(identity),
        "question_ids": question_ids,
        "component_sha256": {
            "questions": payload_sha256(questions),
            "question_images": payload_sha256(identity["question_image_sha256"]),
            "haystack": payload_sha256(haystack),
            "trajectories": identity["trajectories_sha256"],
            "memory_config": payload_sha256(identity["memory_config"]),
            "system_prompt": payload_sha256(system_prompt),
        },
        "shuffle_questions_seed": shuffle_questions_seed,
        "memory_context_max_tokens": memory_context_max_tokens,
        "domain": domain,
    }


def _atomic_write(path: Path, write: Callable[[TextIO], None]) -> None:
    # A shared filesystem can lose the temporary entry or its parent before
    # rename. Retry only ENOENT, with a fresh file and the same saved payload;
    # callers must not repeat a Reader/Judge request to retry a local write.
    retry_delays = (0.5, 1.0)
    for attempt in range(len(retry_delays) + 1):
        temp_path: Path | None = None
        stage = "mkdir"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            stage = "create_temp"
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fp:
                temp_path = Path(fp.name)
                stage = "write"
                write(fp)
                stage = "fsync"
                fp.flush()
                os.fsync(fp.fileno())
                stage = "close"
            stage = "replace"
            temp_path.replace(path)
            # Once committed, never stat/unlink the old temporary name: a
            # stale exists() result could turn a successful write into failure.
            temp_path = None
            return
        except FileNotFoundError:
            if attempt >= len(retry_delays):
                print(f"[checkpoint-write-error] path={path} stage={stage} "
                      f"attempts={attempt + 1} error=FileNotFoundError", file=sys.stderr, flush=True)
                raise
            print(f"[checkpoint-write-retry] path={path} stage={stage} "
                  f"attempt={attempt + 1}/{len(retry_delays) + 1} "
                  f"error=FileNotFoundError sleep={retry_delays[attempt]}s", file=sys.stderr, flush=True)
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as exc:
                    # Best-effort cleanup must not mask the actual write error.
                    # KeyboardInterrupt/SystemExit still propagate normally.
                    print(f"[checkpoint-cleanup-warning] path={temp_path} "
                          f"error={type(exc).__name__} errno={exc.errno}", file=sys.stderr, flush=True)
        time.sleep(retry_delays[attempt])


def atomic_write_json(path: Path, payload: Any) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"

    def write(fp: TextIO) -> None:
        fp.write(serialized)

    _atomic_write(path, write)


def load_manifest(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Missing prompt-build manifest: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid prompt-build manifest: {path}") from exc
    require(isinstance(payload, dict), f"Prompt-build manifest must be an object: {path}")
    require(
        payload.get("schema_version") == MANIFEST_SCHEMA_VERSION,
        f"Unsupported prompt-build manifest schema: {path}",
    )
    require(
        isinstance(payload.get("fingerprint"), str) and payload["fingerprint"],
        f"Prompt-build manifest has no fingerprint: {path}",
    )
    return payload


def validate_manifest(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    require(
        actual == expected,
        "Prompt-build resume identity does not match the existing run",
    )


def checkpoint_path(checkpoint_dir: Path, stream_index: int) -> Path:
    return checkpoint_dir / f"{stream_index:06d}.json"


def write_prompt_checkpoint(
    checkpoint_dir: Path,
    *,
    run_fingerprint: str,
    row: dict[str, Any],
) -> Path:
    stream_index = row.get("stream_index")
    question_id = row.get("question_id")
    require(
        isinstance(stream_index, int) and not isinstance(stream_index, bool) and stream_index >= 0,
        "Prompt checkpoint row has an invalid stream_index",
    )
    require(
        isinstance(question_id, str) and question_id,
        "Prompt checkpoint row has an invalid question_id",
    )
    path = checkpoint_path(checkpoint_dir, stream_index)
    require(not path.exists(), f"Refusing to overwrite prompt checkpoint: {path}")
    envelope = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint,
        "question_id": question_id,
        "stream_index": stream_index,
        "row_sha256": payload_sha256(row),
        "row": row,
    }
    atomic_write_json(path, envelope)
    return path


def load_prompt_checkpoints(
    checkpoint_dir: Path,
    *,
    run_fingerprint: str,
    prepared_questions: list[dict[str, Any]],
    haystack: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    if not checkpoint_dir.exists():
        return {}
    require(checkpoint_dir.is_dir(), f"Prompt checkpoint path is not a directory: {checkpoint_dir}")
    expected_by_index = {
        item["stream_index"]: item for item in prepared_questions
    }
    rows_by_id: dict[str, dict[str, Any]] = {}
    seen_indexes: set[int] = set()
    for path in sorted(checkpoint_dir.iterdir()):
        if path.name.startswith(".") and path.name.endswith(".tmp"):
            continue
        require(path.is_file() and path.suffix == ".json", f"Unexpected prompt checkpoint entry: {path}")
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid prompt checkpoint: {path}") from exc
        require(isinstance(envelope, dict), f"Prompt checkpoint must be an object: {path}")
        require(
            envelope.get("schema_version") == CHECKPOINT_SCHEMA_VERSION,
            f"Unsupported prompt checkpoint schema: {path}",
        )
        require(
            envelope.get("run_fingerprint") == run_fingerprint,
            f"Prompt checkpoint belongs to another run: {path}",
        )
        stream_index = envelope.get("stream_index")
        question_id = envelope.get("question_id")
        row = envelope.get("row")
        require(
            isinstance(stream_index, int)
            and not isinstance(stream_index, bool)
            and stream_index in expected_by_index,
            f"Prompt checkpoint has an unknown stream_index: {path}",
        )
        require(path == checkpoint_path(checkpoint_dir, stream_index), f"Prompt checkpoint filename/index mismatch: {path}")
        require(stream_index not in seen_indexes, f"Duplicate prompt checkpoint stream_index: {stream_index}")
        require(isinstance(question_id, str) and question_id, f"Prompt checkpoint has invalid question_id: {path}")
        require(question_id not in rows_by_id, f"Duplicate prompt checkpoint question_id: {question_id}")
        require(isinstance(row, dict), f"Prompt checkpoint row must be an object: {path}")
        require(payload_sha256(row) == envelope.get("row_sha256"), f"Prompt checkpoint row hash mismatch: {path}")
        expected = expected_by_index[stream_index]
        require(question_id == expected["question_id"], f"Prompt checkpoint question/index mismatch: {path}")
        for key, value in expected.items():
            require(row.get(key) == value, f"Prompt checkpoint field {key!r} does not match: {path}")
        require(
            row.get("haystack_ids") == haystack[question_id],
            f"Prompt checkpoint haystack does not match: {path}",
        )
        seen_indexes.add(stream_index)
        rows_by_id[question_id] = row
    return rows_by_id


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    def write(fp: TextIO) -> None:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=True) + "\n")

    _atomic_write(path, write)
