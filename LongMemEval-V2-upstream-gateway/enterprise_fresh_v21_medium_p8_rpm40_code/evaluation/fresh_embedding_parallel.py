"""Scoped embedding concurrency for a fresh Enterprise source stage.

The frozen retriever still owns preparation, model, clients, retries and index
publication. This adapter only overlaps its existing eight-text HTTP batches:
four batches per call, with a shared ceiling of 32 logical HTTP requests. SDK
retries happen inside an occupied worker and do not increase that ceiling.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import threading
from typing import Any, Callable

import numpy as np

MODEL = "userprofile_gotchas"
TEXTS_PER_REQUEST = 8
PER_CALL_CONCURRENT_BATCHES = 4
GLOBAL_MAX_CONCURRENT_REQUESTS = 32

_INSTALL_LOCK = threading.Lock()
_ACTIVE_CLASSES: set[type] = set()


def runtime_policy() -> dict[str, Any]:
    return {
        "model": MODEL,
        "texts_per_request": TEXTS_PER_REQUEST,
        "per_call_concurrent_batches": PER_CALL_CONCURRENT_BATCHES,
        "global_max_concurrent_requests": GLOBAL_MAX_CONCURRENT_REQUESTS,
        "concurrency_unit": "logical_embedding_request_including_existing_sdk_retries",
        "existing_sdk_max_retries": 3,
        "additional_retries": 0,
        "request_rpm_limit": None,
        "batch_and_vector_order_preserved": True,
        "query_instruction_and_normalization_unchanged": True,
        "partial_or_failed_embeddings_cached": False,
    }


def install(memory_class: type | None = None) -> Callable[[], None]:
    """Patch only embedding batches; return an idempotent draining restore.

    The driver must restore after the source stage, before later frozen stages.
    An optional class argument permits isolated, network-free tests.
    """
    if memory_class is None:
        # The registry owns backend import order; importing the implementation
        # directly in a clean process would enter its legacy circular imports.
        from memory_modules.memory import AgentRunbookCV2
        memory_class = AgentRunbookCV2

    condition = threading.Condition()
    client_init_lock = threading.Lock()
    active_calls = 0
    closing = False
    restored = False
    with _INSTALL_LOCK:
        if memory_class in _ACTIVE_CLASSES:
            raise RuntimeError("Embedding concurrency adapter is already installed")
        original = memory_class._embed_hybrid_texts
        executor = ThreadPoolExecutor(
            max_workers=GLOBAL_MAX_CONCURRENT_REQUESTS,
            thread_name_prefix="fresh-embedding",
        )

        def embed(self: Any, texts: list[str], *, is_query: bool) -> np.ndarray:
            nonlocal active_calls
            with condition:
                if closing:
                    raise RuntimeError("Embedding concurrency adapter is closing")
                active_calls += 1
            pending: dict[Any, int] = {}
            try:
                if not texts:
                    return np.zeros((0, 0), dtype=np.float32)
                if (self.hybrid_embedding_model != MODEL
                        or self.hybrid_prefilter_batch_size != TEXTS_PER_REQUEST):
                    raise RuntimeError("Fresh parallel embeddings require userprofile_gotchas with batch size 8")
                prepared = [
                    (f"Instruct: {self.hybrid_query_instruction}\nQuery: {text.strip()}"
                     if is_query else text.strip())
                    for text in texts
                ]
                # Shared-memory queries can initialize the same lazy client at
                # once. Serialize only its construction, never HTTP requests.
                with client_init_lock:
                    client = self._get_hybrid_embedding_client()
                batches = [prepared[start:start + TEXTS_PER_REQUEST]
                           for start in range(0, len(prepared), TEXTS_PER_REQUEST)]
                results: list[Any] = [None] * len(batches)

                def request(batch: list[str]) -> list[list[float]]:
                    response = client.embeddings.create(model=self.hybrid_embedding_model, input=batch)
                    rows = sorted(response.data, key=lambda item: item.index)
                    if [item.index for item in rows] != list(range(len(batch))):
                        raise RuntimeError("Hybrid prefilter embedding response indices/count mismatch")
                    return [item.embedding for item in rows]

                next_batch = 0
                while next_batch < len(batches) or pending:
                    while (next_batch < len(batches)
                           and len(pending) < PER_CALL_CONCURRENT_BATCHES):
                        pending[executor.submit(request, batches[next_batch])] = next_batch
                        next_batch += 1
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    # Preserve input order regardless of completion order, and
                    # observe all completed failures before submitting more.
                    for future in sorted(completed, key=lambda item: pending[item]):
                        index = pending.pop(future)
                        results[index] = future.result()
                vectors = [vector for batch in results for vector in batch]
                if len(vectors) != len(texts):
                    raise RuntimeError("Hybrid prefilter embedding count mismatch")
                return self._normalize_embedding_rows(vectors)
            except BaseException:
                # A failed call cannot publish a partial index or leave its
                # HTTP work running after the caller receives the failure.
                for future in pending:
                    future.cancel()
                if pending:
                    wait(pending)
                raise
            finally:
                with condition:
                    active_calls -= 1
                    condition.notify_all()

        memory_class._embed_hybrid_texts = embed
        _ACTIVE_CLASSES.add(memory_class)

    def restore() -> None:
        nonlocal closing, restored
        with condition:
            if restored:
                return
            if closing:
                condition.wait_for(lambda: restored)
                return
            closing = True
            condition.wait_for(lambda: active_calls == 0)
        try:
            executor.shutdown(wait=True)
        finally:
            with _INSTALL_LOCK:
                memory_class._embed_hybrid_texts = original
                _ACTIVE_CLASSES.discard(memory_class)
            with condition:
                restored = True
                condition.notify_all()

    return restore
