"""Recoverable, label-free Mem0 OSS adapter with an injected model gateway.

This uses mem0ai 1.0.11's Memory.add(infer=True), local Qdrant, and Memory.search.
It does not reimplement Mem0 extraction, consolidation prompts, or ranking.
Every model request goes through the caller's gateway; no credentials or SDK
transport are owned here. Set up this adapter before importing mem0 elsewhere.

``gateway.complete(messages, **request)`` returns text, an OpenAI completion,
or {"text": ..., "usage": ..., "model": ...}. ``gateway.embed(texts, **request)``
returns vectors, an OpenAI embedding response, or {"vectors": ..., "usage": ...}.
Both requests include stage and request_id; completions additionally include
max_output_tokens and response_format. The gateway freezes the Reader model,
reasoning setting, and shared embedding model from the adapter configuration.
Ingestion uses a separately declared 8,192-token extraction/consolidation cap;
answer generation uses the common 2,400-token cap. The gateway
owns physical retries, persistent request caching, rate limits, and cost logs.

Retrieved compressed memories are the ONLY model-visible evidence by default.
Raw turn lineage is audit metadata, never an automatic extra editor context.
Lineage is a conservative set of input turns and ancestor memories exposed to
the consolidation call; it is not exact attribution or verified entailment.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

ADAPTER_VERSION = 1
MEM0_VERSION = "1.0.11"
LINEAGE_KIND = "conservative_input_and_consolidation_ancestry_not_verified_support"
NATIVE_ANSWER_INSTRUCTIONS = (
    "Answer the question concisely but completely using ONLY the "
    "provided memories. If not found, say 'None'."
)
_IMPORT_LOCK = threading.Lock()


class Mem0AdapterError(RuntimeError):
    """An incomplete operation; never substitute a successful empty answer."""

    def __init__(self, message, *, invalid_request_ids=()):
        super().__init__(message)
        self.invalid_request_ids = tuple(invalid_request_ids)


@dataclass(frozen=True)
class Mem0Config:
    reader_model: str = "gpt-5.6-sol"
    reasoning_effort: str = "low"
    max_output_tokens: int = 2400
    ingestion_max_output_tokens: int = 8192
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    batch_size: int = 10
    retrieval_limit: int = 20

    def __post_init__(self):
        if (self.reader_model, self.reasoning_effort, self.max_output_tokens) != (
            "gpt-5.6-sol",
            "low",
            2400,
        ):
            raise ValueError("This protocol requires gpt-5.6-sol / low / 2400")
        for name in (
            "embedding_dimensions",
            "batch_size",
            "retrieval_limit",
            "ingestion_max_output_tokens",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.embedding_model:
            raise ValueError("A shared embedding model must be specified")


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read(path):
    return json.loads(Path(path).read_text())


@contextmanager
def _lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".adapter.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Mem0AdapterError("Conversation already in use by another worker") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _records(records):
    """Accept an inference-only allowlist, never a full benchmark example."""
    allowed = {"source_id", "speaker", "text", "timestamp", "session_id", "turn_id"}
    result, seen = [], set()
    for record in records:
        if not isinstance(record, dict) or set(record) - allowed:
            raise ValueError("Raw records may contain only source coordinates, speaker, date, text")
        if not all(
            isinstance(record.get(k), str) and record[k].strip() for k in ("source_id", "text")
        ):
            raise ValueError("Each raw record needs a nonempty string source_id and text")
        if any(not isinstance(v, str) for v in record.values()):
            raise ValueError("All raw-record values must be strings")
        if record["source_id"] in seen:
            raise ValueError("Raw source IDs must be unique within a conversation")
        seen.add(record["source_id"])
        result.append({k: record.get(k, "") for k in sorted(allowed)})
    if not result:
        raise ValueError("Cannot ingest an empty conversation")
    return result


def _value(response, key, default=None):
    return (
        response.get(key, default)
        if isinstance(response, dict)
        else getattr(response, key, default)
    )


def _usage(response):
    usage = _value(response, "usage")
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    return copy.deepcopy(usage) if isinstance(usage, dict) else None


def _text(response):
    if isinstance(response, str):
        text = response
    elif isinstance(response, dict) and "text" in response:
        text = response["text"]
    else:
        choices = _value(response, "choices", [])
        if not choices:
            raise Mem0AdapterError("Gateway returned no completion choice")
        if _value(choices[0], "finish_reason") in {"length", "content_filter"}:
            raise Mem0AdapterError("Gateway returned an incomplete completion")
        text = _value(_value(choices[0], "message"), "content")
    if _value(response, "finish_reason") in {"length", "content_filter"}:
        raise Mem0AdapterError("Gateway returned an incomplete completion")
    if not isinstance(text, str) or not text.strip():
        raise Mem0AdapterError("Gateway returned no usable text")
    return text


class _Operation:
    def __init__(self, gateway, config, stage, source_ids=()):
        self.gateway, self.config, self.stage = gateway, config, stage
        self.source_ids = set(source_ids)
        self.ancestor_ids = set()
        self.old_ids = []
        self.calls, self.failures, self.actions = [], [], []
        self.completions = 0
        self.expected_events = None

    def request(self, kind, payload):
        request_id = self.stage + "/" + kind + "/" + _hash(payload)
        record = {
            "kind": kind,
            "stage": self.stage,
            "request_id": request_id,
            "request_sha256": _hash(payload),
            "status": "started",
        }
        self.calls.append(record)
        try:
            if kind == "completion":
                response = self.gateway.complete(
                    payload["messages"],
                    stage=self.stage,
                    request_id=request_id,
                    response_format=payload.get("response_format"),
                    max_output_tokens=payload["max_output_tokens"],
                )
            else:
                response = self.gateway.embed(
                    payload["texts"], stage=self.stage, request_id=request_id
                )
            record.update(
                status="complete",
                usage=_usage(response),
                response_model=_value(response, "model"),
                physical_cost_source="parent_gateway_log_joined_by_request_id",
            )
            return response
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__)
            self.failures.append(type(exc).__name__)
            raise

    def check(self):
        if self.failures:
            raise Mem0AdapterError(
                "Mem0 operation incomplete: " + ", ".join(self.failures),
                invalid_request_ids=self.invalid_request_ids,
            )

    @property
    def invalid_request_ids(self):
        return [c["request_id"] for c in self.calls if c["status"] == "response_invalid"]

    def mark_invalid_response(self, error):
        if self.calls and self.calls[-1]["status"] == "complete":
            self.calls[-1].update(status="response_invalid", error_type=type(error).__name__)
        if isinstance(error, Mem0AdapterError):
            error.invalid_request_ids = tuple(self.invalid_request_ids)


class _GatewayLLM:
    def __init__(self, operation):
        self.operation = operation
        self.config = SimpleNamespace(enable_vision=False)

    def generate_response(self, messages, response_format=None, **kwargs):
        op, config = self.operation, self.operation.config
        if kwargs:
            raise Mem0AdapterError("Unexpected Mem0 LLM options: " + ", ".join(kwargs))
        op.completions += 1
        try:
            response = op.request(
                "completion",
                {
                    "messages": messages,
                    "model": config.reader_model,
                    "reasoning_effort": config.reasoning_effort,
                    "max_output_tokens": config.ingestion_max_output_tokens,
                    "response_format": response_format,
                },
            )
            text = _text(response)
            # Use the package's own permitted code-fence/JSON normalization,
            # then reject schemas the stock implementation silently discards.
            from mem0.memory.utils import extract_json, normalize_facts, remove_code_blocks

            try:
                value = json.loads(remove_code_blocks(text), strict=False)
            except json.JSONDecodeError:
                value = json.loads(extract_json(text), strict=False)
            if op.completions == 1:
                if not isinstance(value, dict) or not isinstance(value.get("facts"), list):
                    raise Mem0AdapterError("Invalid Mem0 fact-extraction schema")
                facts = normalize_facts(value["facts"])
                if len(facts) != len(value["facts"]):
                    raise Mem0AdapterError("Mem0 extraction contains unusable fact entries")
            elif op.completions == 2:
                if not isinstance(value, dict) or not isinstance(value.get("memory"), list):
                    raise Mem0AdapterError("Invalid Mem0 consolidation schema")
                events = []
                for action in value["memory"]:
                    if (
                        not isinstance(action, dict)
                        or action.get("event") not in {"ADD", "UPDATE", "DELETE", "NONE"}
                        or not isinstance(action.get("text"), str)
                        or not action["text"].strip()
                    ):
                        raise Mem0AdapterError("Invalid Mem0 memory action")
                    if action["event"] != "ADD" and str(action.get("id")) not in {
                        str(i) for i in range(len(op.old_ids))
                    }:
                        raise Mem0AdapterError("Mem0 action refers to an unknown prior memory")
                    if action["event"] != "NONE":
                        events.append(action["event"])
                op.expected_events = events
            else:
                raise Mem0AdapterError("Unexpected extra Mem0 consolidation call")
            return text
        except Exception as exc:
            op.mark_invalid_response(exc)
            op.failures.append(type(exc).__name__)
            if op.invalid_request_ids and not isinstance(exc, Mem0AdapterError):
                raise Mem0AdapterError(
                    "Invalid Mem0 completion: " + type(exc).__name__,
                    invalid_request_ids=op.invalid_request_ids,
                ) from exc
            raise


class _GatewayEmbedder:
    def __init__(self, operation):
        self.operation = operation
        self.config = SimpleNamespace(embedding_dims=operation.config.embedding_dimensions)

    def embed(self, text, memory_action=None):
        op = self.operation
        try:
            response = op.request(
                "embedding", {"texts": [text], "model": op.config.embedding_model}
            )
            vectors = _value(response, "vectors")
            if vectors is None:
                vectors = (
                    response
                    if isinstance(response, list)
                    else [
                        _value(item, "embedding")
                        for item in sorted(
                            _value(response, "data", []), key=lambda item: _value(item, "index", 0)
                        )
                    ]
                )
            if not isinstance(vectors, list) or len(vectors) != 1:
                raise Mem0AdapterError("Embedding response does not match its input count")
            vector = vectors[0]
            if len(vector) != op.config.embedding_dimensions or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for x in vector
            ):
                raise Mem0AdapterError("Embedding has invalid dimensions or values")
            return vector
        except Exception as exc:
            op.mark_invalid_response(exc)
            op.failures.append(type(exc).__name__)
            raise


class _TrackedVectorStore:
    def __init__(self, store, operation):
        self.store, self.operation = store, operation

    def __getattr__(self, name):
        target = getattr(self.store, name)
        if not callable(target):
            return target

        def call(*args, **kwargs):
            try:
                result = target(*args, **kwargs)
                if name == "search" and self.operation.source_ids:
                    for item in result:
                        if item.id not in self.operation.old_ids:
                            self.operation.old_ids.append(item.id)
                        self.operation.ancestor_ids.update(
                            item.payload.get("origin_source_ids", [])
                        )
                return result
            except Exception as exc:
                self.operation.failures.append(type(exc).__name__)
                raise

        return call


def dependency_manifest():
    result = {"required_mem0ai": MEM0_VERSION, "adapter_version": ADAPTER_VERSION}
    for name in ("mem0ai", "qdrant-client", "openai", "pydantic"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    if result["mem0ai"]:
        distribution = importlib.metadata.distribution("mem0ai")
        result["source_sha256"] = {}
        for relative in (
            "mem0/memory/main.py",
            "mem0/memory/utils.py",
            "mem0/configs/prompts.py",
            "mem0/vector_stores/qdrant.py",
        ):
            path = Path(distribution.locate_file(relative))
            result["source_sha256"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _memory(directory, operation):
    """Keep the real Mem0 engine; replace only its network-facing providers."""
    with _IMPORT_LOCK:
        if dependency_manifest()["mem0ai"] != MEM0_VERSION:
            raise Mem0AdapterError(f"Install the frozen mem0ai=={MEM0_VERSION} runtime")
        if "mem0.memory.telemetry" in sys.modules:
            if sys.modules["mem0.memory.telemetry"].MEM0_TELEMETRY:
                raise Mem0AdapterError(
                    "Mem0 was imported with telemetry enabled; use a fresh process"
                )
        else:
            os.environ["MEM0_TELEMETRY"] = "False"
            os.environ["MEM0_DIR"] = str(directory.parent / "package_state")
        from mem0 import Memory

        config = operation.config
        engine = Memory.from_config(
            {
                "version": "v1.1",
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": config.reader_model,
                        "api_key": "unused-injected-gateway",
                        "max_tokens": config.max_output_tokens,
                        "enable_vision": False,
                    },
                },
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": config.embedding_model,
                        "api_key": "unused-injected-gateway",
                        "embedding_dims": config.embedding_dimensions,
                    },
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "path": str(directory / "qdrant"),
                        "collection_name": "mem0_external",
                        "embedding_model_dims": config.embedding_dimensions,
                        "on_disk": True,
                    },
                },
                "history_db_path": str(directory / "history.sqlite"),
            }
        )
        for provider in (engine.llm, engine.embedding_model):
            client = getattr(provider, "client", None)
            if client is not None and hasattr(client, "close"):
                client.close()
        engine.llm = _GatewayLLM(operation)
        engine.embedding_model = _GatewayEmbedder(operation)
        engine.vector_store = _TrackedVectorStore(engine.vector_store, operation)
        # Observe exactly the real Mem0 mutations and add audit-only lineage.
        for name, event in (
            ("_create_memory", "ADD"),
            ("_update_memory", "UPDATE"),
            ("_delete_memory", "DELETE"),
        ):
            original = getattr(engine, name)

            def tracked(*args, _original=original, _event=event, **kwargs):
                try:
                    if _event != "DELETE":
                        metadata = copy.deepcopy(kwargs.get("metadata") or {})
                        metadata["origin_source_ids"] = sorted(
                            operation.source_ids | operation.ancestor_ids
                        )
                        metadata["lineage_kind"] = LINEAGE_KIND
                        kwargs["metadata"] = metadata
                    result = _original(*args, **kwargs)
                    operation.actions.append(_event)
                    return result
                except Exception as exc:
                    operation.failures.append(type(exc).__name__)
                    raise

            setattr(engine, name, tracked)
        return engine


def _close(engine):
    try:
        engine.close()
    finally:
        engine.vector_store.client.close()


class Mem0Adapter:
    def __init__(self, workdir, gateway, config=None):
        self.workdir = Path(workdir).resolve()
        self.gateway = gateway
        self.config = config or Mem0Config()

    def _directory(self, conversation_id):
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be a nonempty string")
        return self.workdir / _hash(conversation_id)[:24]

    def ingest(self, conversation_id, records):
        """Commit each complete batch; interrupted/failed copies never become active."""
        records = _records(records)
        dependencies = dependency_manifest()
        if dependencies["mem0ai"] != MEM0_VERSION:
            raise Mem0AdapterError(f"Install the frozen mem0ai=={MEM0_VERSION} runtime")
        directory = self._directory(conversation_id)
        identity = {
            "conversation_id": conversation_id,
            "records_sha256": _hash(records),
            "config": asdict(self.config),
            "mem0ai": MEM0_VERSION,
            "engine_source_sha256": dependencies["source_sha256"],
            "adapter_version": ADAPTER_VERSION,
        }
        with _lock(directory):
            state_path = directory / "ingestion.json"
            if state_path.exists():
                state = _read(state_path)
                if state["identity"] != identity:
                    raise Mem0AdapterError(
                        "Conversation sources/config changed after checkpointing"
                    )
                if state["active_store"] and not (directory / state["active_store"]).is_dir():
                    raise Mem0AdapterError("Committed Mem0 store is missing")
                if state["status"] == "complete":
                    return state
            else:
                _write(directory / "sources.json", records)
                state = {
                    "identity": identity,
                    "status": "ingesting",
                    "next_record": 0,
                    "active_store": None,
                    "batches": [],
                    "dependencies": dependencies,
                }
                _write(state_path, state)
            while state["next_record"] < len(records):
                offset = state["next_record"]
                batch = records[offset : offset + self.config.batch_size]
                stage = f"mem0/{_hash(conversation_id)[:24]}/ingest/{offset:06d}"
                operation = _Operation(
                    self.gateway, self.config, stage, [record["source_id"] for record in batch]
                )
                staging = directory / ("pending_" + uuid.uuid4().hex)
                if state["active_store"]:
                    shutil.copytree(directory / state["active_store"], staging)
                else:
                    staging.mkdir()
                engine = None
                try:
                    engine = _memory(staging, operation)
                    result = engine.add(
                        [
                            {
                                "role": "user",
                                "content": f"[{r['speaker']}] ({r['timestamp']}): {r['text']}",
                            }
                            for r in batch
                        ],
                        user_id=conversation_id,
                        infer=True,
                        metadata={
                            "origin_source_ids": sorted(operation.source_ids),
                            "lineage_kind": LINEAGE_KIND,
                        },
                    )
                    operation.check()
                    if operation.expected_events is not None and (
                        operation.expected_events != operation.actions
                    ):
                        raise Mem0AdapterError(
                            "Mem0 did not apply all proposed valid memory actions"
                        )
                    _close(engine)
                    engine = None
                    previous = state["active_store"]
                    committed = f"store_{offset + len(batch):06d}_{uuid.uuid4().hex[:8]}"
                    os.replace(staging, directory / committed)
                    state.update(active_store=committed, next_record=offset + len(batch))
                    state["batches"].append(
                        {
                            "offset": offset,
                            "records": len(batch),
                            "result": result,
                            "calls": operation.calls,
                        }
                    )
                    state["status"] = (
                        "complete" if state["next_record"] == len(records) else "ingesting"
                    )
                    _write(state_path, state)
                    # Only an obsolete adapter-created copy is removed, after
                    # the new complete checkpoint has been atomically published.
                    if previous:
                        shutil.rmtree(directory / previous)
                except Exception as exc:
                    _write(
                        directory / "failures" / (uuid.uuid4().hex + ".json"),
                        {
                            "stage": stage,
                            "error_type": type(exc).__name__,
                            "calls": operation.calls,
                            "invalid_request_ids": operation.invalid_request_ids,
                            "discarded_uncommitted_store": staging.name,
                        },
                    )
                    raise
                finally:
                    if engine is not None:
                        _close(engine)
                    if staging.exists():
                        shutil.rmtree(staging)
            return copy.deepcopy(state)

    def retrieve(self, conversation_id, question_id, question):
        """Return/cache the exact compressed evidence shared by comparator and editor."""
        if not all(isinstance(v, str) and v.strip() for v in (question_id, question)):
            raise ValueError("Only a question ID and question text are accepted")
        directory = self._directory(conversation_id)
        with _lock(directory):
            state = _read(directory / "ingestion.json")
            if state["status"] != "complete":
                raise Mem0AdapterError("Conversation ingestion is incomplete")
            if state["identity"]["config"] != asdict(self.config):
                raise Mem0AdapterError("Adapter config differs from the ingested conversation")
            if not state["active_store"] or not (directory / state["active_store"]).is_dir():
                raise Mem0AdapterError("Committed Mem0 store is missing")
            if state["identity"]["engine_source_sha256"] != dependency_manifest().get(
                "source_sha256"
            ):
                raise Mem0AdapterError("Mem0 engine source changed after ingestion")
            identity = {
                "ingestion_identity": state["identity"],
                "question_id": question_id,
                "question": question,
                "retrieval_limit": self.config.retrieval_limit,
            }
            target = directory / "queries" / (_hash(question_id)[:24] + ".json")
            if target.exists():
                result = _read(target)
                if result["identity"] != identity:
                    raise Mem0AdapterError("Question/config changed after retrieval checkpointing")
                return result
            operation = _Operation(
                self.gateway,
                self.config,
                f"mem0/{_hash(conversation_id)[:24]}/query/{_hash(question_id)[:24]}",
            )
            engine = _memory(directory / state["active_store"], operation)
            try:
                retrieved = engine.search(
                    query=question, user_id=conversation_id, limit=self.config.retrieval_limit
                )
                operation.check()
            finally:
                _close(engine)
            visible, audit = [], []
            originals = {r["source_id"]: r for r in _read(directory / "sources.json")}
            for item in retrieved["results"]:
                source_id = "mem0:" + str(item["id"])
                text = item.get("memory")
                origins = item.get("metadata", {}).get("origin_source_ids", [])
                if not isinstance(text, str) or not text.strip() or not origins:
                    raise Mem0AdapterError("Retrieved memory lacks text or tracked raw lineage")
                if any(origin not in originals for origin in origins):
                    raise Mem0AdapterError("Retrieved memory has unresolved original source IDs")
                visible.append({"source_id": source_id, "text": text})
                audit.append(
                    {
                        "memory_source_id": source_id,
                        "memory_id": item["id"],
                        "score": item.get("score"),
                        "origin_source_ids": origins,
                        "lineage_kind": LINEAGE_KIND,
                    }
                )
            result = {
                "identity": identity,
                "status": "complete",
                "visible_evidence": visible,
                "native_results": copy.deepcopy(retrieved["results"]),
                "native_evidence_text": "\n".join(r["text"] for r in visible),
                "source_catalog": {r["source_id"]: r["text"] for r in visible},
                "evidence_text": "\n".join(f"[{r['source_id']}] {r['text']}" for r in visible),
                "evidence_sha256": _hash(visible),
                "provenance_audit": audit,
                "raw_origin_catalog_audit_only": {
                    source_id: originals[source_id]
                    for source_id in sorted({sid for r in audit for sid in r["origin_source_ids"]})
                },
                "calls": operation.calls,
                "evidence_policy": "Compressed memories only; raw lineage is audit-only.",
            }
            _write(target, result)
            return result

    def answer(self, conversation_id, question_id, question):
        """Answer from native compressed memories only, never the audit-only raw text.

        The parent separately owns original-evidence-expanded and EviMem arms.
        This is the existing wrapper's natural-answer prompt, without its old
        50-token cap. A truly empty retrieval produces the same literal None
        response without a generation call; a retrieval failure is not empty.
        """
        packet = self.retrieve(conversation_id, question_id, question)
        directory = self._directory(conversation_id)
        with _lock(directory):
            identity = {
                "question_id": question_id,
                "question": question,
                "evidence_sha256": packet["evidence_sha256"],
                "ingestion_identity": packet["identity"]["ingestion_identity"],
                "instructions": NATIVE_ANSWER_INSTRUCTIONS,
            }
            target = directory / "answers" / (_hash(question_id)[:24] + ".json")
            if target.exists():
                result = _read(target)
                if result["identity"] != identity:
                    raise Mem0AdapterError("Native-answer inputs changed after checkpointing")
                return result
            operation = _Operation(
                self.gateway,
                self.config,
                f"mem0/{_hash(conversation_id)[:24]}/answer/{_hash(question_id)[:24]}",
            )
            messages = [
                {"role": "system", "content": NATIVE_ANSWER_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": (
                        f"Memories:\n{packet['native_evidence_text']}\n\nQuestion: {question}"
                    ),
                },
            ]
            answer = "None"
            if packet["visible_evidence"]:
                try:
                    response = operation.request(
                        "completion",
                        {
                            "messages": messages,
                            "model": self.config.reader_model,
                            "reasoning_effort": self.config.reasoning_effort,
                            "max_output_tokens": self.config.max_output_tokens,
                            "response_format": None,
                        },
                    )
                    answer = _text(response).strip()
                except Exception as exc:
                    operation.mark_invalid_response(exc)
                    _write(
                        directory / "failures" / (uuid.uuid4().hex + ".json"),
                        {
                            "stage": operation.stage,
                            "error_type": type(exc).__name__,
                            "calls": operation.calls,
                            "invalid_request_ids": operation.invalid_request_ids,
                        },
                    )
                    raise
            result = {
                "identity": identity,
                "status": "complete",
                "answer": answer,
                "evidence_mode": "native_compressed_memories_only",
                "reader_messages_sha256": _hash(messages),
                "calls": operation.calls,
                "empty_retrieval": not packet["visible_evidence"],
            }
            _write(target, result)
            return result
