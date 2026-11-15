"""Resume frozen SSE checkpoints through the real review loop and mocked HTTP."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import resume_web_b1_sse_c4 as resume
import run_web_b1_sse_100k as original
from evaluation import probe_review_http as common
from evaluation import review_reader as v2
from evaluation import review_web_evidence as web
from tests.test_review_web_evidence import record, web_prompt, write_source
from tests.test_web_b1_sse_full import mock_client, sse_response, supported_answer


INSPECTOR = b'raise AssertionError("The overwritten inspector must not execute")\n'


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


def runtime_state():
    return (web.REPO_ROOT, web.METHOD, web.METHOD_FILES, web.reader_args,
            web.atomic_write_json, v2.request_review, common.MAX_BODY_BYTES)


class ConcurrencyFourResumeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.source, self.output = self.root / "source", self.root / "review"
        self.launcher = self.repo / "test.py"
        self.launcher.write_bytes(Path(original.__file__).read_bytes())
        files = (*web.METHOD_FILES, "evaluation/probe_review_http.py", "memory_modules/credential_pool.py")
        for name in dict.fromkeys(files):
            destination = self.repo / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(web.REPO_ROOT / name)

    def baseline(self, count=1):
        prompts = [web_prompt(f"q{i}") for i in range(count)]
        write_source(self.source, prompts, [record(prompt, "Out of Stock", False) for prompt in prompts])
        module = ModuleType("_original_fixture_sse_launcher")
        module.__file__ = str(self.launcher)
        exec(compile(self.launcher.read_bytes(), str(self.launcher), "exec"), module.__dict__)
        calls = []

        async def respond(request):
            calls.append(json.loads(request.content))
            return sse_response(supported_answer(), finish="stop" if len(calls) == 1 else "length")

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(web, "REPO_ROOT", self.repo), \
             patch.object(web, "create_async_client", return_value=mock_client(respond)):
            metrics = module.run_review(run_dir=self.source, output_dir=self.output)
        self.assertEqual(len(calls), count)
        self.assertEqual(metrics["answer_review"]["scores_new"], 1)
        self.assertEqual(metrics["answer_review"]["runtime_policy"]["concurrency"], 8)
        manifest = self.manifest()
        self.assertIn("test.py", manifest["identity"]["method_sha256"])
        self.assertNotIn("run_web_b1_sse_100k.py", manifest["identity"]["method_sha256"])
        return manifest

    def manifest(self):
        return json.loads((self.output / "answer_review_manifest.json").read_text())

    def invoke(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return resume.resume_review(root=self.repo, output_dir=self.output, source_dir=self.source)

    def assert_rejected_without_changes(self, message):
        before_output, before_source = snapshot(self.output), snapshot(self.source)
        before_launcher, before_runtime = self.launcher.read_bytes(), runtime_state()
        with patch.object(web, "create_async_client") as client, \
             patch.object(web, "score_prediction") as score, \
             self.assertRaisesRegex(RuntimeError, message):
            self.invoke()
        client.assert_not_called()
        score.assert_not_called()
        self.assertEqual(snapshot(self.output), before_output)
        self.assertEqual(snapshot(self.source), before_source)
        self.assertEqual(self.launcher.read_bytes(), before_launcher)
        self.assertEqual(runtime_state(), before_runtime)

    def test_overwritten_launcher_resumes_same_identity_with_four_active_requests(self):
        before = self.baseline(count=6)
        source_bytes = snapshot(self.source)
        immutable = {str(path.relative_to(self.output)): path.read_bytes()
                     for path in (self.output / "review_checkpoints").glob("*/round_*/attempt_*.json")}
        for path in (self.output / "score_checkpoints" / "q0.json",
                     self.output / "review_checkpoints" / "q0" / "result.json"):
            immutable[str(path.relative_to(self.output))] = path.read_bytes()
        self.launcher.write_bytes(INSPECTOR)
        before_runtime = runtime_state()
        calls, active, peak = [], 0, 0
        release = asyncio.Event()

        async def respond(request):
            nonlocal active, peak
            calls.append(json.loads(request.content))
            active += 1
            peak = max(peak, active)
            try:
                if len(calls) == 4:
                    # Allow an incorrectly scheduled fifth request to enter
                    # before releasing the first batch of responses.
                    await asyncio.sleep(0.03)
                    release.set()
                await asyncio.wait_for(release.wait(), 1)
                return sse_response(supported_answer())
            finally:
                active -= 1

        with patch.object(web, "create_async_client", return_value=mock_client(respond)), \
             patch.object(web, "score_prediction", wraps=web.score_prediction) as score:
            metrics = self.invoke()
        self.assertEqual(len(calls), 5)
        self.assertEqual(peak, 4)
        self.assertEqual(active, 0)
        self.assertEqual(score.call_count, 5)
        self.assertEqual({call.args[0]["question_item"]["id"] for call in score.call_args_list},
                         {f"q{i}" for i in range(1, 6)})
        for request in calls:
            self.assertIs(request["stream"], True)
            self.assertEqual(request["max_tokens"], 100000)
            self.assertEqual(request["model"], "userprofile_reader_2")
            self.assertEqual(request["temperature"], 0.6)
        stats = metrics["answer_review"]
        self.assertEqual((stats["scores_new"], stats["scores_reused"]), (5, 1))
        self.assertEqual(stats["final_correct"], 6)
        self.assertEqual(stats["requests_started"], 11)
        self.assertEqual(stats["runtime_policy"]["concurrency"], 4)
        self.assertEqual(stats["transport_policy"]["concurrency"], 4)
        after = self.manifest()
        self.assertEqual(after["fingerprint"], before["fingerprint"])
        self.assertEqual(after["identity"], before["identity"])
        self.assertEqual(after["invocations"][:-1], before["invocations"])
        latest = after["invocations"][-1]
        self.assertTrue(latest["resume"])
        self.assertEqual(latest["runtime_policy"]["concurrency"], 4)
        provenance = latest["runtime_override"]
        self.assertEqual(provenance["previous_concurrency"], 8)
        self.assertEqual(provenance["concurrency"], 4)
        self.assertEqual(provenance["launcher"], "test.py")
        self.assertEqual(provenance["launcher_source"], "embedded_copy_verified_against_manifest")
        self.assertEqual(provenance["launcher_sha256"], before["identity"]["method_sha256"]["test.py"])
        self.assertEqual(immutable, {name: (self.output / name).read_bytes() for name in immutable})
        self.assertEqual(snapshot(self.source), source_bytes)
        self.assertEqual(self.launcher.read_bytes(), INSPECTOR)
        self.assertEqual(runtime_state(), before_runtime)

        # Once the remaining work is complete, another invocation performs no
        # Reader request or grading call and reuses all six score checkpoints.
        checkpoints = snapshot(self.output / "review_checkpoints")
        scores = snapshot(self.output / "score_checkpoints")
        with patch.object(web, "create_async_client") as client, \
             patch.object(web, "score_prediction") as score:
            again = self.invoke()["answer_review"]
        client.assert_not_called()
        score.assert_not_called()
        self.assertEqual((again["scores_new"], again["scores_reused"]), (0, 6))
        self.assertEqual(snapshot(self.output / "review_checkpoints"), checkpoints)
        self.assertEqual(snapshot(self.output / "score_checkpoints"), scores)
        self.assertEqual(self.manifest()["fingerprint"], before["fingerprint"])
        self.assertEqual(self.launcher.read_bytes(), INSPECTOR)

    def test_changed_core_hash_is_rejected_before_requests_or_checkpoint_writes(self):
        self.baseline()
        self.launcher.write_bytes(INSPECTOR)
        changed = self.repo / "evaluation/probe_review_http.py"
        changed.unlink()  # Replace the fixture link, never its real target.
        changed.write_bytes(b"# Different method source\n")
        self.assert_rejected_without_changes("Frozen method file changed or missing")

    def test_unavailable_original_launcher_hash_is_not_replaced_with_a_near_match(self):
        self.launcher.write_bytes(self.launcher.read_bytes() + b"\n# A distinct original launcher version.\n")
        self.baseline()
        self.launcher.write_bytes(INSPECTOR)
        self.assert_rejected_without_changes("saved launcher hash does not match")


if __name__ == "__main__":
    unittest.main()
