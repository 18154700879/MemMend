"""Native PropMem retrieval over an audited, immutable LoCoMo memory snapshot.

This protocol reuses GPT-4.1-mini-2025-04-14 extraction and cached
text-embedding-3-small vectors. It generates NEW Sol Reader answers through
the caller's gateway. It is not an all-Sol ingestion experiment. Native
ranking, top-K, entity filtering, and Reader prompts are preserved; the Reader
transport uses the shared Sol/low/2400 generation budget.

Only retrieved propositions and chunks are visible to the native Reader.
Proposition lineage identifies an entire extraction session, not an entailed
supporting turn. Chunk lineage identifies overlapping original turn windows.
Both are returned separately for the parent's explicitly declared expansion
arms. No labels, references, gold evidence, or old answers are used.
"""

from __future__ import annotations

import ast
import copy
import fcntl
import gzip
import hashlib
import json
import os
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

ADAPTER_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
FROZEN_ROOT = ROOT / "data/official_propmem_matched_20260914/full1986_parallel_embeddings"
AUDIT_PATH = ROOT / "experiments/external_baselines_reuse_audit_20261114.json"
AUDIT_SHA256 = "2945c92f24f6a7b6364ea41d62dcdaa0b8eb69158432ddad98bb69b4cf230e90"
DATASET_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
FROZEN_FILES = {
    "official_propmem.py": "833301aca3e35bb6783be94cdbb83adc7df01d2540e32d22bfbbf8d075989e3d",
    "runtime_code/src/agents_memory/locomo.py": "21ab285c6e54626fdb481561b9b25db449404245c7a17fb89abe31510a913be9",
    "runtime_code/src/agents_memory/openclaw.py": "b21639d5cb4d0b55e5542e5f9f32accf9a612051f7151208de641bebb71d07cd",
    "manifest.json": "73d387086a6573af03c887074842468ca5cad37c540cb7d34d3ed5fddc63c351",
}
EXTRACTION_LABEL = "frozen_gpt-4.1-mini-2025-04-14_extraction_new_sol_reader"
PROPOSITION_LINEAGE = "whole_original_extraction_session_not_verified_support"
CHUNK_LINEAGE = "original_turns_overlapping_native_markdown_line_window"
_IMPORT_LOCK = threading.Lock()


class PropMemAdapterError(RuntimeError):
    def __init__(self, message, *, invalid_request_ids=()):
        super().__init__(message)
        self.invalid_request_ids = tuple(invalid_request_ids)


@dataclass(frozen=True)
class PropMemConfig:
    reader_model: str = "gpt-5.6-sol"
    reasoning_effort: str = "low"
    max_output_tokens: int = 2400
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    top_k_props: int = 30
    top_k_chunks: int = 3
    snapshot_root: str = str(FROZEN_ROOT)
    dataset_path: str = str(ROOT / "data/locomo10.json")

    def __post_init__(self):
        if (self.reader_model, self.reasoning_effort, self.max_output_tokens) != (
            "gpt-5.6-sol", "low", 2400
        ):
            raise ValueError("This protocol requires gpt-5.6-sol / low / 2400")
        if (self.embedding_model, self.embedding_dimensions, self.top_k_props, self.top_k_chunks) != (
            "text-embedding-3-small", 1536, 30, 3
        ):
            raise ValueError("Frozen PropMem requires native embeddings and top-K 30/3")


def _hash(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def _verified_bytes(path, expected):
    value = Path(path).read_bytes()
    if hashlib.sha256(value).hexdigest() != expected:
        raise PropMemAdapterError(f"Frozen artifact checksum mismatch: {Path(path).name}")
    return value


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read(path):
    return json.loads(path.read_text())


@contextmanager
def _lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".adapter.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PropMemAdapterError("Conversation already in use by another worker") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _records(records):
    allowed = {"source_id", "speaker", "text", "timestamp", "session_id", "turn_id"}
    normalized, seen = [], set()
    for record in records:
        if not isinstance(record, dict) or set(record) - allowed:
            raise ValueError("Raw records may contain only source coordinates, speaker, date, text")
        if any(not isinstance(v, str) for v in record.values()):
            raise ValueError("All raw-record values must be strings")
        if any(not record.get(k, "").strip() for k in ("source_id", "text", "session_id")):
            raise ValueError("Each raw record needs source_id, text, and original session_id")
        if record["source_id"] in seen:
            raise ValueError("Raw source IDs must be unique within a conversation")
        seen.add(record["source_id"])
        normalized.append({k: record.get(k, "") for k in sorted(allowed)})
    if not normalized:
        raise ValueError("Cannot ingest an empty conversation")
    return normalized


def dependency_manifest(snapshot_root=FROZEN_ROOT):
    for name, expected in FROZEN_FILES.items():
        _verified_bytes(Path(snapshot_root) / name, expected)
    return {
        "source_revision": "807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4",
        "source_sha256": dict(FROZEN_FILES),
        "extraction_label": EXTRACTION_LABEL,
        "adapter_version": ADAPTER_VERSION,
    }


def _native(snapshot_root):
    """Load byte-verified native code without replacing live agents_memory modules.

    The only AST changes redirect the two native helper-module imports to
    isolated, byte-verified copies. All algorithms and prompts are unchanged.
    """
    dependency_manifest(snapshot_root)
    namespace = "_evimem_frozen_propmem_833301aca3e3"
    with _IMPORT_LOCK:
        if namespace + ".propmem" in sys.modules:
            return sys.modules[namespace + ".propmem"]
        package = ModuleType(namespace)
        package.__path__ = []
        sys.modules[namespace] = package
        for name, relative in (
            ("locomo", "runtime_code/src/agents_memory/locomo.py"),
            ("openclaw", "runtime_code/src/agents_memory/openclaw.py"),
            ("propmem", "official_propmem.py"),
        ):
            path = Path(snapshot_root) / relative
            source = _verified_bytes(path, FROZEN_FILES[relative])
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in {
                    "agents_memory.locomo", "agents_memory.openclaw"
                }:
                    node.module = namespace + "." + node.module.rsplit(".", 1)[1]
            module = ModuleType(namespace + "." + name)
            module.__file__ = str(path)
            module.__package__ = namespace
            sys.modules[module.__name__] = module
            try:
                exec(compile(tree, str(path), "exec"), module.__dict__)
            except Exception:
                sys.modules.pop(module.__name__, None)
                raise
        return sys.modules[namespace + ".propmem"]


class _CaptureClient:
    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"answer":"__PROMPT_CAPTURE_ONLY__"}')
        )])


def _restore(native, state):
    import numpy as np

    class FrozenSystem(native.PropMemSystem):
        def _embed_query(self, text):
            if text not in self._embedding_cache:
                raise PropMemAdapterError("Question has no audited frozen query vector")
            return self._embedding_cache[text]

        def _generate_answer(self, question, propositions, chunks, *args, **kwargs):
            self.captured_selection = (propositions, chunks)
            return native.PropMemSystem._generate_answer(
                question, propositions, chunks, *args, **kwargs
            )

    system = FrozenSystem()
    system.entity_names = state["entity_names"]
    system.propositions = [native.Proposition(**p) for p in state["propositions"]]
    system.proposition_embeddings = state["proposition_embeddings"]
    system.chunks = [native.MemoryChunk(**c) for c in state["chunks"]]
    system.chunk_embeddings = state["chunk_embeddings"]
    system._embedding_cache = state["embedding_cache"]
    centroids = state["cluster_centroids"]
    system._cluster_centroids = np.asarray(centroids, dtype=np.float32) if centroids is not None else None
    system._cluster_to_indices = {int(k): v for k, v in state["cluster_to_indices"].items()}
    for records, vectors in (
        (system.propositions, system.proposition_embeddings),
        (system.chunks, system.chunk_embeddings),
    ):
        if len(records) != len(vectors):
            raise PropMemAdapterError("Frozen memory and embedding counts differ")
    for vectors in (
        system.proposition_embeddings, system.chunk_embeddings,
        list(system._embedding_cache.values()),
    ):
        matrix = np.asarray(vectors)
        if matrix.ndim != 2 or matrix.shape[1] != 1536 or not np.isfinite(matrix).all():
            raise PropMemAdapterError("Invalid frozen memory/query vectors")
    return system


def _line_origins(records, native, frozen_chunks):
    parts, origins, previous_date = [], [], None
    for record in records:
        stamp = record["timestamp"]
        date = stamp.split(" ")[0] if stamp else ""
        if date and date != previous_date:
            previous_date = date
            parts.append(f"\n## {date}\n")
            origins.extend([None] * 3)
        text = f"**{record['speaker']}**"
        text += f" ({stamp}): " if stamp else ": "
        text += record["text"]
        parts.append(text)
        origins.extend([record["source_id"]] * len(text.split("\n")))
    markdown = "\n".join(parts)
    if markdown != native.format_as_markdown(records):
        raise PropMemAdapterError("Original-source markdown reconstruction differs")
    if [asdict(c) for c in native.chunk_markdown(markdown, tokens=400, overlap=80)] != frozen_chunks:
        raise PropMemAdapterError("Original-source chunks differ from frozen native chunks")
    if len(origins) != len(markdown.split("\n")):
        raise PropMemAdapterError("Original-source line mapping is inconsistent")
    return origins


def _response_text(response):
    def value(obj, key, default=None):
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
    if isinstance(response, str):
        return response
    if value(response, "finish_reason") in {"length", "content_filter"}:
        raise PropMemAdapterError("Gateway returned incomplete Reader output")
    if isinstance(response, dict) and "text" in response:
        return response["text"]
    choices = value(response, "choices", [])
    if not choices or value(choices[0], "finish_reason") in {"length", "content_filter"}:
        raise PropMemAdapterError("Gateway returned incomplete Reader output")
    return value(value(choices[0], "message"), "content")


class PropMemAdapter:
    def __init__(self, workdir, gateway, config=None):
        self.workdir = Path(workdir).resolve()
        self.gateway = gateway
        self.config = config or PropMemConfig()
        if self.workdir == Path(self.config.snapshot_root).resolve() or Path(self.config.snapshot_root).resolve() in self.workdir.parents:
            raise ValueError("Adapter workdir must be outside historical snapshot directory")
        self._contexts = {}
        self._context_lock = threading.Lock()

    def _directory(self, conversation_id):
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be a nonempty string")
        return self.workdir / _hash(conversation_id)[:24]

    def _context(self, conversation_id):
        with self._context_lock:
            if conversation_id in self._contexts:
                return self._contexts[conversation_id]
            audit = json.loads(_verified_bytes(AUDIT_PATH, AUDIT_SHA256))
            audits = {row["sample_id"]: row for row in audit["propmem_frozen_memory"]["memory"]}
            if conversation_id not in audits:
                raise PropMemAdapterError("Conversation is not in audited frozen PropMem cohort")
            row = audits[conversation_id]
            dataset = json.loads(_verified_bytes(self.config.dataset_path, DATASET_SHA256))
            # Deliberately select only original observations; QA annotations are never consumed.
            raw = next(x["conversation"] for x in dataset if x["sample_id"] == conversation_id)
            memory_path = Path(self.config.snapshot_root) / "memory" / f"{conversation_id}.json.gz"
            envelope = json.loads(gzip.decompress(_verified_bytes(memory_path, row["file_sha256"])))
            if _hash(raw) != row["conversation_sha256"] or envelope["conversation_sha256"] != row["conversation_sha256"]:
                raise PropMemAdapterError("Frozen conversation checksum mismatch")
            if _hash(envelope["state"]) != row["memory_sha256"] or envelope["memory_sha256"] != row["memory_sha256"]:
                raise PropMemAdapterError("Frozen memory state checksum mismatch")
            native = _native(self.config.snapshot_root)
            engine = _restore(native, envelope["state"])
            expected = []
            sessions = sorted((k for k, v in raw.items() if k.startswith("session_") and isinstance(v, list)), key=lambda k: int(k.split("_")[1]))
            for session in sessions:
                for turn in raw[session]:
                    expected.append({
                        "session_id": session, "speaker": turn.get("speaker", "Unknown"),
                        "text": turn.get("text", ""), "timestamp": raw.get(session + "_date_time", ""),
                    })
            context = {
                "native": native, "engine": engine, "expected": expected,
                "audit": row, "ingestion": envelope["ingestion"],
                "chunks": envelope["state"]["chunks"],
            }
            self._contexts[conversation_id] = context
            return context

    def ingest(self, conversation_id, records):
        """Validate/restore frozen extraction; this method makes no model requests."""
        records = _records(records)
        context = self._context(conversation_id)
        expected = context["expected"]
        if len(records) != len(expected) or any(
            {key: actual[key] for key in wanted} != wanted
            for actual, wanted in zip(records, expected)
        ):
            raise PropMemAdapterError("Supplied sources differ from frozen original conversation")
        lines = _line_origins(records, context["native"], context["chunks"])
        identity = {
            "conversation_id": conversation_id, "records_sha256": _hash(records),
            "config": asdict(self.config), "adapter_version": ADAPTER_VERSION,
            "source_revision": "807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4",
            "frozen_sources_sha256": dict(FROZEN_FILES),
            "memory_file_sha256": context["audit"]["file_sha256"],
            "memory_sha256": context["audit"]["memory_sha256"],
            "conversation_sha256": context["audit"]["conversation_sha256"],
            "extraction_label": EXTRACTION_LABEL,
        }
        directory = self._directory(conversation_id)
        with _lock(directory):
            target = directory / "ingestion.json"
            if target.exists():
                state = _read(target)
                if state["identity"] != identity or _hash(_read(directory / "sources.json")) != identity["records_sha256"]:
                    raise PropMemAdapterError("Conversation sources/config changed after checkpointing")
                return state
            state = {
                "identity": identity, "status": "complete", "mode": "frozen_native_memory",
                "native_ingestion_summary": context["ingestion"],
                "restored_query_vectors": context["audit"]["embedding_cache_entries"],
                "calls": [], "historical_cost_policy": "reused extraction; account separately from new Reader calls",
            }
            _write(directory / "sources.json", records)
            _write(directory / "line_origins.json", lines)
            _write(target, state)
            return state

    def retrieve(self, conversation_id, question_id, question):
        if not all(isinstance(x, str) and x.strip() for x in (question_id, question)):
            raise ValueError("Only nonempty question ID and question text are accepted")
        directory = self._directory(conversation_id)
        with _lock(directory):
            state = _read(directory / "ingestion.json")
            records = _read(directory / "sources.json")
            if state["status"] != "complete" or state["identity"]["config"] != asdict(self.config):
                raise PropMemAdapterError("Frozen ingestion incomplete or config changed")
            if _hash(records) != state["identity"]["records_sha256"]:
                raise PropMemAdapterError("Original-source checkpoint changed")
            identity = {"ingestion_identity": state["identity"], "question_id": question_id, "question": question}
            target = directory / "queries" / (_hash(question_id)[:24] + ".json")
            if target.exists():
                packet = _read(target)
                if packet["identity"] != identity or _hash(packet["visible_evidence"]) != packet["evidence_sha256"]:
                    raise PropMemAdapterError("Question/evidence changed after retrieval checkpointing")
                return packet
            context = self._context(conversation_id)
            if context["audit"]["memory_sha256"] != state["identity"]["memory_sha256"]:
                raise PropMemAdapterError("Memory changed after ingestion")
            engine = context["engine"]
            capture = _CaptureClient()
            native_result = engine.answer_question(question, capture, self.config.reader_model)
            if len(capture.requests) != 1 or native_result["answer"] != "__PROMPT_CAPTURE_ONLY__":
                raise PropMemAdapterError("Native Reader prompt capture failed")
            props, chunks = engine.captured_selection
            prop_indices = {id(p): i for i, p in enumerate(engine.propositions)}
            chunk_indices = {id(c): i for i, c in enumerate(engine.chunks)}
            originals = {r["source_id"]: r for r in records}
            session_sources = {}
            for r in records:
                session_sources.setdefault(r["session_id"], []).append(r["source_id"])
            line_sources = _line_origins(records, context["native"], context["chunks"])
            visible, audit, native_rows = [], [], []
            for kind, values, indices in (("proposition", props, prop_indices), ("chunk", chunks, chunk_indices)):
                for value, score in values:
                    index = indices[id(value)]
                    source_id = f"propmem:{conversation_id}:{kind}:{index:06d}"
                    text = f"[{value.date}] {value.text}" if kind == "proposition" else value.text
                    if kind == "proposition":
                        origins = session_sources.get(value.session_id, [])
                        lineage = PROPOSITION_LINEAGE
                    else:
                        origins = list(dict.fromkeys(s for s in line_sources[value.start_line - 1:value.end_line] if s))
                        lineage = CHUNK_LINEAGE
                    if not origins or any(s not in originals for s in origins):
                        raise PropMemAdapterError("Native memory has unresolved original-source lineage")
                    visible.append({"source_id": source_id, "text": text})
                    native_rows.append({"kind": kind, "index": index, "score": float(score), **asdict(value)})
                    audit.append({
                        "memory_source_id": source_id, "origin_source_ids": origins,
                        "lineage_kind": lineage, "score": float(score),
                    })
            request = capture.requests[0]
            packet = {
                "identity": identity, "status": "complete", "visible_evidence": visible,
                "native_results": native_rows,
                "native_retrieval_summary": {k: v for k, v in native_result.items() if k != "answer"},
                "native_reader_messages": request["messages"],
                "native_reader_response_format": request["response_format"],
                "native_reader_original_settings": {k: request[k] for k in ("max_tokens", "temperature")},
                "native_evidence_text": "\n".join(r["text"] for r in visible),
                "source_catalog": {r["source_id"]: r["text"] for r in visible},
                "evidence_text": "\n".join(f"[{r['source_id']}] {r['text']}" for r in visible),
                "evidence_sha256": _hash(visible), "provenance_audit": audit,
                "raw_origin_catalog_audit_only": {
                    s: originals[s] for s in sorted({s for a in audit for s in a["origin_source_ids"]})
                },
                "calls": [], "query_vector_source": "audited_frozen_exact_question_cache",
                "evidence_policy": "Native retrieved propositions and chunks only; expanded original lineage is audit-only.",
            }
            _write(target, packet)
            return packet

    def answer(self, conversation_id, question_id, question):
        packet = self.retrieve(conversation_id, question_id, question)
        directory = self._directory(conversation_id)
        with _lock(directory):
            messages = packet["native_reader_messages"]
            payload = {
                "messages": messages, "response_format": packet["native_reader_response_format"],
                "model": self.config.reader_model, "reasoning_effort": self.config.reasoning_effort,
                "max_output_tokens": self.config.max_output_tokens,
            }
            identity = {"retrieval_identity": packet["identity"], "evidence_sha256": packet["evidence_sha256"], "request_sha256": _hash(payload)}
            target = directory / "answers" / (_hash(question_id)[:24] + ".json")
            if target.exists():
                result = _read(target)
                if result["identity"] != identity:
                    raise PropMemAdapterError("Reader inputs changed after answer checkpointing")
                return result
            stage = f"propmem/{_hash(conversation_id)[:24]}/answer/{_hash(question_id)[:24]}"
            request_id = stage + "/completion/" + _hash(payload)
            call = {"kind": "completion", "stage": stage, "request_id": request_id, "request_sha256": _hash(payload), "status": "started"}
            received = False
            try:
                response = self.gateway.complete(
                    messages, stage=stage, request_id=request_id,
                    response_format=payload["response_format"], max_output_tokens=self.config.max_output_tokens,
                )
                received = True
                parsed = json.loads(_response_text(response))
                answer = parsed.get("answer") if isinstance(parsed, dict) else None
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Native Reader requires a nonempty JSON answer string")
                answer = answer.strip()
                for prefix in ("Answer:", "A:", "answer:"):
                    if answer.startswith(prefix):
                        answer = answer[len(prefix):].strip()
                if not answer:
                    raise ValueError("Native Reader returned only an answer prefix")
                call.update(status="complete", physical_cost_source="parent_gateway_log_joined_by_request_id")
            except Exception as exc:
                call.update(status="response_invalid" if received else "failed", error_type=type(exc).__name__)
                invalid_ids = [request_id] if received else []
                _write(directory / "failures" / (uuid.uuid4().hex + ".json"), {
                    "stage": stage, "error_type": type(exc).__name__, "calls": [call], "invalid_request_ids": invalid_ids,
                })
                raise PropMemAdapterError("Native Reader operation incomplete: " + type(exc).__name__, invalid_request_ids=invalid_ids) from exc
            result = {
                "identity": identity, "status": "complete", "answer": answer,
                "evidence_mode": "native_propositions_and_chunks_only",
                "reader_messages_sha256": _hash(messages), "calls": [call],
                "retrieval_packet": packet, "extraction_label": EXTRACTION_LABEL,
            }
            _write(target, result)
            return result
