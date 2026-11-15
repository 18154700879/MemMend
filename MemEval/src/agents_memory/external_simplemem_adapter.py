"""Isolated SimpleMem 0.1.0 components using a caller-owned gateway.

The gateway owns model settings, transport retries, request caching and costs.
Native prompts, 40-dialogue windows, planning and reflection remain upstream.
The small subclasses add stable IDs, persistence checks and failure visibility;
they do not replace compression or retrieval with a local approximation.

Retrieved entries are synthesized memories. Their input-window lineage is
coarse provenance, never a claim that every listed turn supports the entry.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ADAPTER_VERSION = 2
LEGACY_ADAPTER_VERSION = 1
LEGACY_ADAPTER_SHA256 = "2fa66c363d222b209c93ddc38c9d702ce8fab04853b03ef2c61c2552d397cc12"
NATIVE_VERSION = "0.1.0"
LINEAGE_SEMANTICS = "compression input windows, not verified supporting turns"


class SimpleMemAdapterError(RuntimeError):
    """An incomplete native operation must not be treated as a scored answer."""

    def __init__(self, message: str, *, invalid_request_ids=()):
        super().__init__(message)
        self.invalid_request_ids = tuple(sorted(set(invalid_request_ids)))


def _hash(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def _legacy_ingestion_identity(identity: Mapping[str, Any]) -> dict:
    """Keep v1 request coordinates only; gateway payload matching still applies.

    This identity never selects a database, memory ID, or embedding request.
    It permits unchanged native compression prompts to reuse the caller's
    existing v1 cache without copying or rewriting cached responses.
    """
    legacy = dict(identity)
    legacy["adapter_version"] = LEGACY_ADAPTER_VERSION
    legacy["adapter_sha256"] = LEGACY_ADAPTER_SHA256
    legacy["settings"] = dict(identity["settings"])
    legacy["settings"].pop("embedding_batch_size")
    return legacy


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


@dataclass(frozen=True)
class SimpleMemAdapterSettings:
    window_size: int = 40
    enable_parallel_processing: bool = True
    max_parallel_workers: int = 16
    semantic_top_k: int = 25
    keyword_top_k: int = 5
    structured_top_k: int = 5
    enable_planning: bool = True
    enable_reflection: bool = True
    max_reflection_rounds: int = 2
    enable_parallel_retrieval: bool = True
    max_retrieval_workers: int = 8
    ingestion_max_output_tokens: int = 8192
    reader_max_output_tokens: int = 2400
    embedding_batch_size: int = 16

    def __post_init__(self) -> None:
        positive = (
            "window_size",
            "max_parallel_workers",
            "semantic_top_k",
            "keyword_top_k",
            "structured_top_k",
            "max_retrieval_workers",
            "ingestion_max_output_tokens",
            "reader_max_output_tokens",
        )
        if any(type(getattr(self, key)) is not int or getattr(self, key) <= 0 for key in positive):
            raise ValueError("SimpleMem counts and token limits must be positive integers")
        if type(self.max_reflection_rounds) is not int or self.max_reflection_rounds < 0:
            raise ValueError("max_reflection_rounds must be a nonnegative integer")
        if type(self.embedding_batch_size) is not int or not 1 <= self.embedding_batch_size <= 16:
            raise ValueError("embedding_batch_size must be an integer from 1 to 16")


@dataclass
class _CallScope:
    stage: str
    request_id: str
    max_output_tokens: int
    counter: int = 0
    current_key: str | None = None
    current_request_id: str | None = None
    system_prompt: str = ""
    unresolved: dict[str, str] = field(default_factory=dict)
    invalid_request_ids: set[str] = field(default_factory=set)


class _GatewayLLM:
    """Duck-types native LLMClient without constructing an OpenAI client."""

    def __init__(self, gateway: Any, parser: Any):
        self.gateway = gateway
        self.parser = parser
        self.local = threading.local()

    @contextmanager
    def scope(self, stage: str, request_id: str, max_output_tokens: int):
        previous = getattr(self.local, "scope", None)
        current = _CallScope(stage, request_id, max_output_tokens)
        self.local.scope = current
        try:
            try:
                yield current
            except Exception as error:
                if current.invalid_request_ids:
                    raise SimpleMemAdapterError(
                        f"Native {stage} has an invalid completion",
                        invalid_request_ids=current.invalid_request_ids,
                    ) from error
                raise
            if current.unresolved:
                raise SimpleMemAdapterError(
                    f"Native {stage} swallowed an unresolved gateway or parsing failure",
                    invalid_request_ids=current.invalid_request_ids,
                )
        finally:
            self.local.scope = previous

    def _current(self) -> _CallScope:
        scope = getattr(self.local, "scope", None)
        if scope is None:
            raise SimpleMemAdapterError("Native LLM call occurred outside an audited operation")
        return scope

    def failed(self, error: Exception, *, invalid_response: bool = False) -> None:
        scope = self._current()
        scope.unresolved[scope.current_key or "parse"] = type(error).__name__
        if invalid_response and scope.current_request_id:
            scope.invalid_request_ids.add(scope.current_request_id)

    def validated(self) -> None:
        scope = self._current()
        scope.unresolved.pop(scope.current_key or "parse", None)

    def chat_completion(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        response_format: dict | None = None,
        max_retries: int = 3,
    ) -> str:
        # Native parsing retries invoke this method again. Transport retries
        # belong exclusively to gateway.complete, not a second client here.
        del temperature, max_retries
        scope = self._current()
        scope.counter += 1
        scope.current_key = _hash([messages, response_format])
        scope.current_request_id = f"{scope.request_id}/call_{scope.counter:03d}"
        scope.system_prompt = messages[0].get("content", "") if messages else ""
        try:
            response = self.gateway.complete(
                messages,
                stage=scope.stage,
                request_id=scope.current_request_id,
                response_format=response_format,
                max_output_tokens=scope.max_output_tokens,
            )
        except Exception as error:
            self.failed(error)
            raise
        if not isinstance(response, str) or not response.strip():
            error = SimpleMemAdapterError("Gateway returned an empty native completion")
            self.failed(error, invalid_response=True)
            raise error
        return response

    def _validate_json(self, value: Any) -> None:
        scope = self._current()
        if scope.stage == "simplemem/ingest":
            # Native MemoryEntry construction is the ingestion schema check.
            # AuditedBuilder marks validation only after every item succeeds.
            return
        if not isinstance(value, dict):
            raise ValueError("Native retrieval and answer responses must be JSON objects")
        if scope.stage == "simplemem/answer":
            if not isinstance(value.get("answer"), str) or not value["answer"].strip():
                raise ValueError("Native answer JSON must contain a nonempty answer string")
            return

        def string_list(key: str) -> None:
            if not isinstance(value.get(key), list) or any(
                not isinstance(item, str) or not item.strip() for item in value[key]
            ):
                raise ValueError(f"Native retrieval {key} must be a list of strings")

        system = scope.system_prompt
        if "information requirement analyst" in system:
            required = value.get("required_info")
            if not isinstance(required, list) or any(
                not isinstance(item, dict)
                or not isinstance(item.get("description"), str)
                or not item["description"].strip()
                for item in required
            ):
                raise ValueError("Native information plan has invalid required_info")
        elif "query generation specialist" in system:
            string_list("queries")
        elif "information completeness evaluator" in system:
            if value.get("assessment") not in ("complete", "incomplete"):
                raise ValueError("Native reflection has an invalid completeness assessment")
        elif "missing information query generator" in system:
            string_list("targeted_queries")
        else:
            raise SimpleMemAdapterError("Unexpected native retrieval JSON response type")

    def extract_json(self, text: str) -> Any:
        try:
            value = self.parser.extract_json(text)
            self._validate_json(value)
            if self._current().stage != "simplemem/ingest":
                self.validated()
            return value
        except Exception as error:
            self.failed(error, invalid_response=True)
            raise


class _GatewayEmbedding:
    def __init__(self, gateway: Any, dimension: int, batch_size: int = 16):
        if type(batch_size) is not int or not 1 <= batch_size <= 16:
            raise ValueError("Embedding batch_size must be an integer from 1 to 16")
        self.gateway = gateway
        self.dimension = dimension
        self.batch_size = batch_size
        self.request_prefix = ""
        self.failures: list[str] = []
        self.invalid_request_ids: list[str] = []
        self.lock = threading.Lock()

    def _encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Embedding inputs must be strings")
        try:
            batches = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                request_id = f"{self.request_prefix}/embedding/{kind}/{_hash(batch)}"
                vectors = self.gateway.embed(
                    batch,
                    stage=f"simplemem/{kind}/embedding",
                    request_id=request_id,
                )
                try:
                    result = np.asarray(vectors, dtype=np.float32)
                    if (
                        result.shape != (len(batch), self.dimension)
                        or not np.isfinite(result).all()
                    ):
                        raise ValueError("Embedding count, dimension or finiteness mismatch")
                except (TypeError, ValueError) as error:
                    with self.lock:
                        self.invalid_request_ids.append(request_id)
                    raise SimpleMemAdapterError(
                        "Invalid native embedding response", invalid_request_ids=[request_id]
                    ) from error
                batches.append(result)
            # Native VectorStore receives all vectors in the original text
            # order, and writes nothing until every HTTP batch has succeeded.
            return np.concatenate(batches, axis=0)
        except Exception as error:
            with self.lock:
                self.failures.append(type(error).__name__)
            raise

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "ingest")

    def encode_single(self, text: str, is_query: bool = False) -> np.ndarray:
        return self._encode([text], "retrieve" if is_query else "ingest")[0]


def _native_components() -> dict[str, Any]:
    try:
        version = importlib.metadata.version("simplemem")
        if version != NATIVE_VERSION:
            raise SimpleMemAdapterError(f"Expected simplemem {NATIVE_VERSION}; found {version}")
        # LanceDB's local Tantivy index calls to_lance(), whose optional
        # dependency is otherwise discovered only after costly compression.
        import_module("lance")
        from simplemem.config import get_config
        from simplemem.core.answer_generator import AnswerGenerator
        from simplemem.core.hybrid_retriever import HybridRetriever
        from simplemem.core.memory_builder import MemoryBuilder
        from simplemem.database.vector_store import VectorStore
        from simplemem.models.memory_entry import Dialogue, MemoryEntry
        from simplemem.utils.llm_client import LLMClient
    except ImportError as error:
        raise SimpleMemAdapterError(
            "Install pinned simplemem 0.1.0 without sentence-transformers, plus "
            "dateparser, lancedb, pylance, pyarrow and tantivy in the external-baseline environment"
        ) from error
    return {
        "get_config": get_config,
        "AnswerGenerator": AnswerGenerator,
        "HybridRetriever": HybridRetriever,
        "MemoryBuilder": MemoryBuilder,
        "VectorStore": VectorStore,
        "Dialogue": Dialogue,
        "MemoryEntry": MemoryEntry,
        "LLMClient": LLMClient,
    }


class ExternalSimpleMemAdapter:
    """One conversation, one persisted native store, no global monkeypatches.

    ``cache_identity`` contains public model, embedding and protocol settings.
    ``prepare`` accepts only source_id/speaker/content-or-text/timestamp records.
    The gateway implements complete(messages, *, stage, request_id,
    response_format=None, max_output_tokens=None) and
    embed(texts, *, stage, request_id). A single instance serializes questions;
    independent conversation instances can run concurrently.
    """

    def __init__(
        self,
        gateway: Any,
        *,
        conversation_id: str,
        storage_dir: str | Path,
        cache_identity: Mapping[str, Any],
        embedding_dimension: int = 1536,
        settings: SimpleMemAdapterSettings | None = None,
    ):
        if not conversation_id or not isinstance(conversation_id, str):
            raise ValueError("conversation_id must be a nonempty string")
        if type(embedding_dimension) is not int or embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be positive")
        if not cache_identity:
            raise ValueError("An explicit public gateway/cache identity is required")
        self.gateway = gateway
        self.conversation_id = conversation_id
        self.storage_dir = Path(storage_dir)
        self.cache_identity = json.loads(json.dumps(dict(cache_identity)))
        self.settings = settings or SimpleMemAdapterSettings()
        self.embedding_dimension = embedding_dimension
        self.native = _native_components()
        # extract_json is a pure helper; bypassing __init__ creates no client.
        parser = self.native["LLMClient"].__new__(self.native["LLMClient"])
        self.llm = _GatewayLLM(gateway, parser)
        self.embedding = _GatewayEmbedding(
            gateway, embedding_dimension, self.settings.embedding_batch_size
        )
        self.lock = threading.RLock()
        self.lineage: dict[str, dict] = {}
        self.raw_sources: list[dict] = []
        self.build: dict | None = None
        self.store = None
        self.retriever = None
        self.answer_generator = self.native["AnswerGenerator"](llm_client=self.llm)
        self._storage_failures: list[str] = []
        self._check_global_config()

    def _check_global_config(self) -> None:
        # Upstream methods read this setting at call time. Do not mutate the
        # shared configuration; extraction emits an array, not a JSON object.
        if self.native["get_config"]().use_json_format:
            raise SimpleMemAdapterError("SimpleMem global JSON-object mode was changed")

    def _make_store(self, path: Path):
        owner = self
        base = self.native["VectorStore"]
        entry_type = self.native["MemoryEntry"]

        class AuditedStore(base):
            def _init_fts_index(self):
                super()._init_fts_index()
                if not self._fts_initialized:
                    raise SimpleMemAdapterError("Native full-text index creation failed")

            def _results_to_entries(self, results):
                # Same upstream field conversion, with invalid rows propagated
                # instead of silently dropping evidence.
                return [
                    entry_type(
                        entry_id=row["entry_id"],
                        lossless_restatement=row["lossless_restatement"],
                        keywords=list(row.get("keywords") or []),
                        timestamp=row.get("timestamp") or None,
                        location=row.get("location") or None,
                        persons=list(row.get("persons") or []),
                        entities=list(row.get("entities") or []),
                        topic=row.get("topic") or None,
                    )
                    for row in results
                ]

            def semantic_search(self, query, top_k=5):
                # Exact native lookup path; remove only its broad except/[]
                # fallback so a failed database/embedding call is observable.
                try:
                    if self.table.count_rows() == 0:
                        return []
                    vector = self.embedding_model.encode_single(query, is_query=True)
                    rows = self.table.search(vector.tolist()).limit(top_k).to_list()
                    return self._results_to_entries(rows)
                except Exception as error:
                    owner._storage_failures.append(type(error).__name__)
                    raise

        return AuditedStore(
            db_path=str(path), embedding_model=self.embedding, table_name="memory_entries"
        )

    def _make_retriever(self) -> None:
        keys = (
            "semantic_top_k",
            "keyword_top_k",
            "structured_top_k",
            "enable_planning",
            "enable_reflection",
            "max_reflection_rounds",
            "enable_parallel_retrieval",
            "max_retrieval_workers",
        )
        options = {key: getattr(self.settings, key) for key in keys}
        self.retriever = self.native["HybridRetriever"](
            llm_client=self.llm,
            vector_store=self.store,
            **options,
        )

    @staticmethod
    def _sources(dialogues: Sequence[Mapping[str, Any]]) -> list[dict]:
        sources = []
        seen = set()
        for index, item in enumerate(dialogues, 1):
            source_id = item.get("source_id")
            content = item.get("content", item.get("text"))
            speaker = item.get("speaker")
            timestamp = item.get("timestamp")
            if not isinstance(source_id, str) or not source_id or source_id in seen:
                raise ValueError("Every dialogue needs a unique nonempty source_id")
            if not isinstance(content, str) or not isinstance(speaker, str):
                raise ValueError("Dialogue content and speaker must be strings")
            if timestamp is not None and not isinstance(timestamp, str):
                raise ValueError("Dialogue timestamp must be a string or None")
            seen.add(source_id)
            sources.append(
                {
                    "dialogue_id": index,
                    "source_id": source_id,
                    "speaker": speaker,
                    "content": content,
                    "timestamp": timestamp,
                }
            )
        return sources

    def prepare(self, dialogues: Sequence[Mapping[str, Any]]) -> dict:
        """Build or reopen a complete store; partial attempts remain uncommitted."""
        with self.lock:
            self._check_global_config()
            self.build = None
            self.retriever = None
            self.store = None
            sources = self._sources(dialogues)
            identity = {
                "adapter_version": ADAPTER_VERSION,
                "simplemem_version": NATIVE_VERSION,
                "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "conversation_id": self.conversation_id,
                "settings": asdict(self.settings),
                "embedding_dimension": self.embedding_dimension,
                "gateway_identity": self.cache_identity,
                "sources": sources,
            }
            fingerprint = _hash(identity)
            legacy_fingerprint = _hash(_legacy_ingestion_identity(identity))
            ingestion_request_namespace = f"simplemem/{legacy_fingerprint}/window"
            ingestion_response_reuse = {
                "policy": "legacy_v1_namespace_exact_wire_payload",
                "legacy_adapter_version": LEGACY_ADAPTER_VERSION,
                "legacy_adapter_sha256": LEGACY_ADAPTER_SHA256,
                "legacy_build_fingerprint": legacy_fingerprint,
                "ingestion_request_namespace": ingestion_request_namespace,
                "build_fingerprint": fingerprint,
                "cache_matching": "request_id_and_exact_effective_wire_payload",
            }
            directory = self.storage_dir / fingerprint
            completed_path = directory / "completed_build.json"
            self.raw_sources = sources
            self.lineage = {}
            self.embedding.request_prefix = f"simplemem/{fingerprint}/build"
            self.embedding.failures.clear()
            self.embedding.invalid_request_ids.clear()
            self._storage_failures.clear()
            if completed_path.exists():
                completed = json.loads(completed_path.read_text())
                if (
                    completed.get("identity") != identity
                    or completed.get("status") != "complete"
                    or completed.get("fingerprint") != fingerprint
                    or completed.get("ingestion_response_reuse") != ingestion_response_reuse
                ):
                    raise SimpleMemAdapterError("Completed build identity mismatch")
                database = directory / completed["database_relative_path"]
                if not database.is_dir():
                    raise SimpleMemAdapterError("Completed native store is missing")
                self.store = self._make_store(database)
                rows = [entry.model_dump() for entry in self.store.get_all_entries()]
                if rows != completed["entries"]:
                    raise SimpleMemAdapterError("Completed native store differs from its snapshot")
                self.lineage = completed["coarse_original_window_lineage"]
                self.build = completed
                self._make_retriever()
                return self._build_summary(reused=True)

            # Never clear or append to an unknown partial store. Replaying the
            # native build against caller-cached requests gives a fresh atomic
            # attempt; completed ingestion/model results remain cacheable.
            relative = "attempts/" + uuid.uuid4().hex + "/lancedb"
            self.store = self._make_store(directory / relative)
            owner = self
            base = self.native["MemoryBuilder"]
            windows: dict[tuple[int, ...], int] = {}
            failures: list[str] = []
            invalid_request_ids: set[str] = set()
            provenance_lock = threading.Lock()
            source_by_number = {item["dialogue_id"]: item["source_id"] for item in sources}

            class AuditedBuilder(base):
                def _parse_llm_response(self, response, dialogue_ids):
                    try:
                        entries = super()._parse_llm_response(response, dialogue_ids)
                        previous = [entry.entry_id for entry in self.previous_entries[:3]]
                        current_sources = [source_by_number[value] for value in dialogue_ids]
                        accessible = set(current_sources)
                        for entry_id in previous:
                            accessible.update(
                                owner.lineage[entry_id]["coarse_accessible_source_ids"]
                            )
                        for ordinal, entry in enumerate(entries):
                            value = entry.model_dump(exclude={"entry_id"})
                            entry.entry_id = (
                                "sm_"
                                + _hash([fingerprint, dialogue_ids, previous, ordinal, value])[:32]
                            )
                            with provenance_lock:
                                owner.lineage[entry.entry_id] = {
                                    "ingestion_window_source_ids": current_sources,
                                    "prior_memory_context_entry_ids": previous,
                                    "coarse_accessible_source_ids": [
                                        item["source_id"]
                                        for item in sources
                                        if item["source_id"] in accessible
                                    ],
                                    "semantics": LINEAGE_SEMANTICS,
                                }
                        with provenance_lock:
                            windows[tuple(dialogue_ids)] = len(entries)
                        owner.llm.validated()
                        return entries
                    except Exception as error:
                        owner.llm.failed(error, invalid_response=True)
                        raise

                def _audited(self, native_method, window, *args):
                    ids = [item.dialogue_id for item in window]
                    try:
                        with owner.llm.scope(
                            "simplemem/ingest",
                            f"{ingestion_request_namespace}/{_hash(ids)}",
                            owner.settings.ingestion_max_output_tokens,
                        ):
                            return native_method(window, *args)
                    except Exception as error:
                        with provenance_lock:
                            failures.append(type(error).__name__)
                            invalid_request_ids.update(getattr(error, "invalid_request_ids", ()))
                        raise

                def _generate_memory_entries(self, window):
                    return self._audited(super()._generate_memory_entries, window)

                def _generate_memory_entries_worker(self, window, dialogue_ids, window_num):
                    return self._audited(
                        super()._generate_memory_entries_worker,
                        window,
                        dialogue_ids,
                        window_num,
                    )

            builder = AuditedBuilder(
                llm_client=self.llm,
                vector_store=self.store,
                window_size=self.settings.window_size,
                enable_parallel_processing=self.settings.enable_parallel_processing,
                max_parallel_workers=self.settings.max_parallel_workers,
            )
            native_dialogues = [
                self.native["Dialogue"](
                    **{key: item[key] for key in ("dialogue_id", "speaker", "content", "timestamp")}
                )
                for item in sources
            ]
            builder.add_dialogues(native_dialogues)
            builder.process_remaining()
            expected = {
                tuple(range(start + 1, min(start + self.settings.window_size, len(sources)) + 1))
                for start in range(0, len(sources), self.settings.window_size)
            }
            if (
                failures
                or self.embedding.failures
                or self._storage_failures
                or set(windows) != expected
            ):
                raise SimpleMemAdapterError(
                    "Native build has failed or unaccounted input windows",
                    invalid_request_ids=invalid_request_ids
                    | set(self.embedding.invalid_request_ids),
                )
            rows = [entry.model_dump() for entry in self.store.get_all_entries()]
            if len(rows) != sum(windows.values()) or {row["entry_id"] for row in rows} != set(
                self.lineage
            ):
                raise SimpleMemAdapterError("Stored native entries do not match completed windows")
            completed = {
                "status": "complete",
                "fingerprint": fingerprint,
                "identity": identity,
                "database_relative_path": relative,
                "entries": rows,
                "coarse_original_window_lineage": self.lineage,
                "windows": [
                    {"dialogue_ids": list(key), "entry_count": windows[key]}
                    for key in sorted(windows)
                ],
                "lineage_semantics": LINEAGE_SEMANTICS,
                "ingestion_response_reuse": ingestion_response_reuse,
            }
            _write_json(completed_path, completed)
            self.build = completed
            self._make_retriever()
            return self._build_summary(reused=False)

    def _build_summary(self, *, reused: bool) -> dict:
        return {
            "status": "complete",
            "fingerprint": self.build["fingerprint"],
            "source_count": len(self.raw_sources),
            "entry_count": len(self.build["entries"]),
            "window_count": len(self.build["windows"]),
            "reused_complete_build": reused,
            "lineage_semantics": LINEAGE_SEMANTICS,
            "ingestion_response_reuse": dict(self.build["ingestion_response_reuse"]),
        }

    def answer(self, question: str, *, request_id: str | None = None) -> dict:
        """Return native answer/evidence plus separately labelled input lineage."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a nonempty string")
        with self.lock:
            if self.build is None or self.retriever is None:
                raise SimpleMemAdapterError("prepare must complete before answering")
            self._check_global_config()
            prefix = request_id or (
                f"simplemem/{self.build['fingerprint']}/question/{_hash(question)}"
            )
            self.embedding.request_prefix = prefix
            self.embedding.failures.clear()
            self.embedding.invalid_request_ids.clear()
            self._storage_failures.clear()
            with self.llm.scope(
                "simplemem/retrieve", prefix + "/retrieve", self.settings.reader_max_output_tokens
            ):
                contexts = self.retriever.retrieve(question)
            if self.embedding.failures or self._storage_failures:
                raise SimpleMemAdapterError(
                    "Native retrieval swallowed a storage/embedding failure",
                    invalid_request_ids=self.embedding.invalid_request_ids,
                )
            with self.llm.scope(
                "simplemem/answer", prefix + "/answer", self.settings.reader_max_output_tokens
            ):
                answer = self.answer_generator.generate_answer(question, contexts)
            if not isinstance(answer, str) or not answer.strip():
                raise SimpleMemAdapterError("Native answer is not a nonempty string")
            evidence, lineage, accessible = [], {}, set()
            for index, entry in enumerate(contexts, 1):
                source_id = "simplemem:" + entry.entry_id
                if entry.entry_id not in self.lineage:
                    raise SimpleMemAdapterError("Retrieved memory is absent from the build lineage")
                evidence.append(
                    {
                        "source_id": source_id,
                        "source_type": "native_synthesized_memory",
                        "content": entry.lossless_restatement,
                        "native_fields": entry.model_dump(),
                        "reader_context_index": index,
                    }
                )
                lineage[source_id] = self.lineage[entry.entry_id]
                accessible.update(lineage[source_id]["coarse_accessible_source_ids"])
            return {
                "answer": answer,
                "native_evidence": evidence,
                "reader_context_text": self.answer_generator._format_contexts(contexts),
                "coarse_original_window_lineage": lineage,
                "original_window_sources": [
                    dict(item) for item in self.raw_sources if item["source_id"] in accessible
                ],
                "lineage_semantics": LINEAGE_SEMANTICS,
                "diagnostics": {
                    "simplemem_version": NATIVE_VERSION,
                    "build_fingerprint": self.build["fingerprint"],
                    "retrieved_entries": len(evidence),
                    "original_window_sources": len(accessible),
                },
            }


SimpleMemAdapter = ExternalSimpleMemAdapter
