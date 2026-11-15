"""Embedding adapter tests use fake clients only, without network or keys."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from evaluation import fresh_embedding_parallel as adapter


def response(values):
    # Return rows in reverse server order to exercise response.index ordering.
    return SimpleNamespace(data=[SimpleNamespace(index=index, embedding=[float(value), 1.0])
                                 for index, value in reversed(list(enumerate(values)))])


def fixture_class(handler):
    class Memory:
        hybrid_embedding_model = "userprofile_gotchas"
        hybrid_prefilter_batch_size = 8
        hybrid_query_instruction = "Find evidence"

        def __init__(self):
            self.client = None
            self.client_creations = 0
            self.normalizations = 0

        def _get_hybrid_embedding_client(self):
            if self.client is None:
                self.client_creations += 1
                self.client = SimpleNamespace(embeddings=SimpleNamespace(create=handler))
            return self.client

        def _normalize_embedding_rows(self, vectors):
            self.normalizations += 1
            matrix = np.asarray(vectors, dtype=np.float32)
            return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

        def _embed_hybrid_texts(self, texts, *, is_query):
            return "original"

    return Memory


class EmbeddingParallelTests(unittest.TestCase):
    def setUp(self):
        self.restores = []

    def tearDown(self):
        for restore in reversed(self.restores):
            restore()

    def install(self, memory_class):
        restore = adapter.install(memory_class)
        self.restores.append(restore)
        return restore

    def test_out_of_order_batches_preserve_text_vector_order(self):
        entered = [threading.Event() for _ in range(4)]
        released = [threading.Event() for _ in range(4)]
        finished_events = [threading.Event() for _ in range(4)]
        finished, calls = [], []
        lock = threading.Lock()

        def create(*, model, input):
            index = int(input[0]) // 8
            with lock:
                calls.append((model, list(input)))
            entered[index].set()
            if not released[index].wait(5):
                raise RuntimeError("test did not release batch")
            with lock:
                finished.append(index)
            finished_events[index].set()
            return response(input)

        Memory = fixture_class(create)
        self.install(Memory)
        memory = Memory()
        with ThreadPoolExecutor(max_workers=1) as caller:
            future = caller.submit(memory._embed_hybrid_texts, [f" {i} " for i in range(32)], is_query=False)
            try:
                self.assertTrue(all(event.wait(5) for event in entered))
                # Make the highest-index batch finish before the first batch.
                released[3].set()
                self.assertTrue(finished_events[3].wait(5))
                released[2].set()
                released[1].set()
            finally:
                for event in released:
                    event.set()
            result = future.result(timeout=5)
        expected = np.asarray([[float(i), 1.0] for i in range(32)], dtype=np.float32)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(result, expected)
        self.assertEqual(sorted(int(values[0]) for _, values in calls), [0, 8, 16, 24])
        self.assertTrue(all(model == "userprofile_gotchas" and len(values) == 8 for model, values in calls))
        self.assertEqual(memory.client_creations, 1)
        self.assertEqual(memory.normalizations, 1)
        self.assertLess(finished.index(3), finished.index(0))

    def test_query_prefix_and_last_short_batch(self):
        calls = []

        def create(*, model, input):
            calls.append(list(input))
            return response([value.split("Query: ")[1] for value in input])

        Memory = fixture_class(create)
        self.install(Memory)
        result = Memory()._embed_hybrid_texts([f" {i} " for i in range(10)], is_query=True)
        self.assertEqual(result.shape, (10, 2))
        self.assertEqual(sorted(map(len, calls)), [2, 8])
        self.assertEqual({value for batch in calls for value in batch},
                         {f"Instruct: Find evidence\nQuery: {i}" for i in range(10)})

    def test_global_request_ceiling_and_per_call_window(self):
        lock = threading.Lock()
        filled, release = threading.Event(), threading.Event()
        active = peak = 0
        per_call, per_call_peak = {}, {}

        def create(*, model, input):
            nonlocal active, peak
            name = input[0].split(":")[0]
            with lock:
                active += 1
                peak = max(peak, active)
                per_call[name] = per_call.get(name, 0) + 1
                per_call_peak[name] = max(per_call_peak.get(name, 0), per_call[name])
                if active == 32:
                    filled.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("global concurrency test did not release requests")
                return response([value.split(":")[1] for value in input])
            finally:
                with lock:
                    active -= 1
                    per_call[name] -= 1

        Memory = fixture_class(create)
        self.install(Memory)
        with ThreadPoolExecutor(max_workers=16) as callers:
            futures = [callers.submit(Memory()._embed_hybrid_texts,
                                     [f"call{call}:{i}" for i in range(64)], is_query=False)
                       for call in range(16)]
            try:
                self.assertTrue(filled.wait(5), "32 global embedding slots should fill")
            finally:
                release.set()
            self.assertTrue(all(future.result(timeout=5).shape == (64, 2) for future in futures))
        self.assertEqual(peak, 32)
        self.assertTrue(all(value <= 4 for value in per_call_peak.values()))
        self.assertEqual(active, 0)

    def test_shared_client_initialization_is_serialized(self):
        entered, release = threading.Event(), threading.Event()
        creations = []
        Memory = fixture_class(lambda *, model, input: response(input))
        getter = Memory._get_hybrid_embedding_client

        def slow_getter(memory):
            if memory.client is None:
                creations.append(1)
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("initialization test did not release client")
            return getter(memory)

        Memory._get_hybrid_embedding_client = slow_getter
        self.install(Memory)
        memory = Memory()
        with ThreadPoolExecutor(max_workers=4) as callers:
            futures = [callers.submit(memory._embed_hybrid_texts, ["1"] * 32, is_query=False)
                       for _ in range(4)]
            try:
                self.assertTrue(entered.wait(5))
            finally:
                release.set()
            self.assertTrue(all(future.result(timeout=5).shape == (32, 2) for future in futures))
        self.assertEqual(creations, [1])
        self.assertEqual(memory.client_creations, 1)

    def test_failed_batch_is_not_retried_or_normalized(self):
        calls = []

        def create(*, model, input):
            calls.append(list(input))
            if input[0] == "0":
                raise ValueError("fixture embedding failed")
            return response(input)

        Memory = fixture_class(create)
        self.install(Memory)
        memory = Memory()
        with self.assertRaisesRegex(ValueError, "fixture embedding failed"):
            memory._embed_hybrid_texts([str(i) for i in range(80)], is_query=False)
        self.assertEqual(memory.normalizations, 0)
        self.assertEqual(sum(batch[0] == "0" for batch in calls), 1)
        self.assertLessEqual(len(calls), 4)
        # A later clean invocation works; no partial vectors are cached.
        result = memory._embed_hybrid_texts(["1", "2"], is_query=False)
        self.assertEqual(result.shape, (2, 2))
        self.assertEqual(memory.normalizations, 1)

    def test_bad_response_indices_reject_partial_vectors(self):
        def create(*, model, input):
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 1.0])
                                         for _ in input])

        Memory = fixture_class(create)
        self.install(Memory)
        memory = Memory()
        with self.assertRaisesRegex(RuntimeError, "indices/count mismatch"):
            memory._embed_hybrid_texts(["1", "2"], is_query=False)
        self.assertEqual(memory.normalizations, 0)

    def test_empty_input_has_no_client_or_http_work(self):
        def create(**unused):
            raise AssertionError("empty input must not make a request")

        Memory = fixture_class(create)
        self.install(Memory)
        memory = Memory()
        result = memory._embed_hybrid_texts([], is_query=True)
        self.assertEqual(result.shape, (0, 0))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(memory.client_creations, 0)
        self.assertEqual(memory.normalizations, 0)

    def test_restore_waits_for_active_calls_and_is_idempotent(self):
        entered, release, restore_started, restored = [threading.Event() for _ in range(4)]

        def create(*, model, input):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("restore test did not release batch")
            return response(input)

        Memory = fixture_class(create)
        original = Memory._embed_hybrid_texts
        restore = self.install(Memory)

        def do_restore():
            restore_started.set()
            restore()
            restored.set()

        with ThreadPoolExecutor(max_workers=2) as callers:
            future = callers.submit(Memory()._embed_hybrid_texts, ["1"] * 8, is_query=False)
            try:
                self.assertTrue(entered.wait(5))
                restoring = callers.submit(do_restore)
                self.assertTrue(restore_started.wait(5))
                self.assertFalse(restored.is_set())
                self.assertIsNot(Memory._embed_hybrid_texts, original)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=5).shape, (8, 2))
            restoring.result(timeout=5)
        self.assertTrue(restored.is_set())
        self.assertIs(Memory._embed_hybrid_texts, original)
        self.assertEqual(Memory()._embed_hybrid_texts([], is_query=False), "original")
        restore()

    def test_duplicate_install_rejected_and_reinstall_after_restore_allowed(self):
        Memory = fixture_class(lambda *, model, input: response(input))
        restore = self.install(Memory)
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            adapter.install(Memory)
        restore()
        self.install(Memory)
        self.assertEqual(Memory()._embed_hybrid_texts(["1"], is_query=False).shape, (1, 2))

    def test_rejects_settings_that_differ_from_reported_policy(self):
        Memory = fixture_class(lambda **unused: self.fail("unexpected network call"))
        self.install(Memory)
        for field, value in (("hybrid_embedding_model", "another-model"),
                             ("hybrid_prefilter_batch_size", 32)):
            memory = Memory()
            setattr(memory, field, value)
            with self.assertRaisesRegex(RuntimeError, "require userprofile_gotchas"):
                memory._embed_hybrid_texts(["1"], is_query=False)
            self.assertEqual(memory.client_creations, 0)

    def test_default_installer_preserves_frozen_retriever_embedding_values(self):
        from memory_modules.memory import AgentRunbookCV2

        original = AgentRunbookCV2._embed_hybrid_texts
        memory = AgentRunbookCV2.__new__(AgentRunbookCV2)
        memory.hybrid_embedding_model = "userprofile_gotchas"
        memory.hybrid_prefilter_batch_size = 8
        memory.hybrid_query_instruction = "Find evidence"

        def create(*, model, input):
            return response([value.split("Query: ")[-1] for value in input])

        memory._get_hybrid_embedding_client = lambda: SimpleNamespace(
            embeddings=SimpleNamespace(create=create))
        expected = {(size, query): original(memory, [f" {i} " for i in range(size)], is_query=query)
                    for size in (1, 9, 40) for query in (False, True)}
        restore = adapter.install()
        self.restores.append(restore)
        try:
            for (size, query), baseline in expected.items():
                np.testing.assert_array_equal(
                    memory._embed_hybrid_texts([f" {i} " for i in range(size)], is_query=query), baseline)
        finally:
            restore()
        self.assertIs(AgentRunbookCV2._embed_hybrid_texts, original)


if __name__ == "__main__":
    unittest.main()
