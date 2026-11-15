"""V2 integration through the real SDK/SSE stack; no network or model calls."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_enterprise_evidence_pilot as v1
import run_enterprise_evidence_pilot_v2 as wrapper
from tests import test_enterprise_pilot_runner as base


runner = wrapper.engine
_fixture_response = base.response


def correction():
    return {"verdict": "ANSWER_ERROR", "condition": "stock status",
            "finding": "The saved selected stock status is In Stock, not the original Out of Stock.",
            "refs": ["S2.O3"], "old_quote": "Out of Stock", "answer": "In Stock"}


def keep():
    return {"verdict": "SUPPORTED", "condition": "stock status",
            "finding": "The selected stock status matches the original final answer.",
            "refs": ["S2.O3"]}


def need_evidence():
    return {"verdict": "EVIDENCE_GAP", "condition": "stock status",
            "finding": "The state after the requested operation is missing.",
            "gap_type": "missing_post_state", "refs": ["S2.O3"]}


def response(proposal=None, *, finish="stop", done=True):
    """Translate the one inline V1 workflow fixture into an actual V2 response."""
    proposal = correction() if proposal is None else proposal
    if "decision" in proposal:
        # The inherited normative-workflow test embeds its fixture directly;
        # all other inherited cases use the three patched builders above.
        if proposal["decision"] != "CORRECT":
            raise AssertionError("Unexpected legacy fixture")
        proposal = {"verdict": "ANSWER_ERROR", "condition": proposal["condition"],
                    "finding": proposal["reason"], "refs": proposal["refs"],
                    "old_quote": proposal["old_quote"], "answer": proposal["answer"]}
    return _fixture_response(proposal, finish=finish, done=done)


class EnterprisePilotV2IntegrationTest(base.EnterprisePilotIntegrationTest):
    """Run the same transport/resume contract against the isolated V2 engine.

    The eight inherited tests check four-way concurrency, the 450-second
    configured deadline (shortened for the stalled-stream test), one request
    per invocation, partial/cancelled SSE disposal, manual recovery, Judge-failure
    score-cache recovery, task-only evidence and source immutability.
    """

    def setUp(self):
        for name, value in (("runner", runner), ("correction", correction),
                            ("keep", keep), ("need_evidence", need_evidence),
                            ("response", response)):
            patcher = patch.object(base, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        super().setUp()

    def _empty_only(self):
        self.prompts, self.records = self.prompts[-1:], self.records[-1:]
        self.save_source()

    def _run_v1(self, output):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(v1, "create_async_client") as factory, \
             patch.object(v1, "score_prediction") as judge:
            metrics = v1.run_pilot(run_dir=self.source, output_dir=output,
                selection={"fixture": tuple(self.records)})
        factory.assert_not_called()
        judge.assert_not_called()
        return metrics

    def test_loading_wrapper_does_not_change_v1_namespace_or_fingerprint(self):
        self._empty_only()
        baseline_output = self.root / "v1_baseline"
        before = self._run_v1(baseline_output)
        manifest_before = json.loads((baseline_output / "pilot_manifest.json").read_text())
        namespace = {name: getattr(v1, name) for name in
                     ("METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol",
                      "run_pilot", "bootstrap", "CONCURRENCY", "MAX_TOKENS",
                      "REQUEST_TIMEOUT_SECONDS")}
        wrapper_path = Path(wrapper.__file__).resolve()
        spec = importlib.util.spec_from_file_location("_enterprise_pilot_v2_import_audit", wrapper_path)
        imported = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(imported)
        self.assertIs(sys.modules["run_enterprise_evidence_pilot"], v1)
        self.assertIsNot(imported.engine, v1)
        self.assertIs(v1.run_pilot.__globals__, v1.__dict__)
        self.assertIs(imported.engine.run_pilot.__globals__, imported.engine.__dict__)
        self.assertEqual(namespace, {name: getattr(v1, name) for name in namespace})
        self.assertNotEqual(imported.engine.METHOD, v1.METHOD)
        self.assertNotEqual(imported.engine.OUTPUT_NAME, v1.OUTPUT_NAME)
        self.assertIsNot(imported.engine.protocol, v1.protocol)
        self.assertEqual(Path(imported.engine.__file__).resolve(), wrapper_path)
        after = self._run_v1(baseline_output)
        manifest_after = json.loads((baseline_output / "pilot_manifest.json").read_text())
        self.assertEqual(before["run_fingerprint"], after["run_fingerprint"])
        self.assertEqual(manifest_before["identity"], manifest_after["identity"])
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_v2_method_files_and_launcher_participate_in_resume_identity(self):
        self._empty_only()
        with patch.object(runner, "create_async_client") as factory:
            self.invoke()
        factory.assert_not_called()
        manifest = json.loads((self.output / "pilot_manifest.json").read_text())
        identity = manifest["identity"]
        expected = {"run_enterprise_evidence_pilot.py", "run_enterprise_evidence_pilot_v2.py",
                    "memory_modules/enterprise_evidence_pilot_v2.py"}
        self.assertTrue(expected.issubset(identity["method_sha256"]))
        self.assertEqual(identity["method"], runner.protocol.METHOD)
        self.assertEqual(identity["launcher_sha256"], runner.file_sha256(Path(wrapper.__file__)))
        original_hash = runner.file_sha256
        for relative in ("run_enterprise_evidence_pilot_v2.py",
                         "memory_modules/enterprise_evidence_pilot_v2.py",
                         "run_enterprise_evidence_pilot.py"):
            target = (runner.ROOT / relative).resolve()

            def changed_hash(path, *, target=target):
                return "f" * 64 if Path(path).resolve() == target else original_hash(path)

            with self.subTest(method_file=relative), \
                 patch.object(runner, "file_sha256", side_effect=changed_hash), \
                 patch.object(runner, "create_async_client") as factory:
                with self.assertRaisesRegex(RuntimeError, "identity changed"):
                    self.invoke()
            factory.assert_not_called()
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_v2_cannot_resume_or_overwrite_v1_checkpoints(self):
        self._empty_only()
        self._run_v1(self.output)
        before = base.snapshot(self.output)
        with patch.object(runner, "create_async_client") as factory, \
             patch.object(runner, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assertEqual(base.snapshot(self.source), self.source_bytes)


if __name__ == "__main__":
    import unittest
    unittest.main()
