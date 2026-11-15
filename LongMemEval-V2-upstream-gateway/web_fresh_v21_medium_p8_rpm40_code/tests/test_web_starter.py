"""Exercise the actual Web medium starter without credentials or model calls."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


CODE = Path(__file__).resolve().parents[1]
STARTER = CODE.parent / "start_web_medium_p8_rpm40.py"


class WebStarterTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name) / "project with spaces"
        self.project.mkdir()
        (self.project / CODE.name).symlink_to(CODE, target_is_directory=True)
        self.data = self.project / "data/longmemeval-v2"
        (self.data / "haystacks").mkdir(parents=True)
        (self.data / "screenshots").mkdir()
        (self.data / "screenshots/state.png").write_bytes(b"fixture screenshot")
        ids = [f"web_{number:03d}" for number in range(240)]
        questions = [{"id": qid, "domain": "web", "question": "Fixture question",
                      "eval_function": "llm_abstention_checker" if index < 72 else "exact_match"}
                     for index, qid in enumerate(ids)]
        trajectories = [{"id": "web_state", "domain": "web",
                         "states": [{"screenshot": "screenshots/state.png"}]}]
        (self.data / "questions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in questions), encoding="utf-8")
        (self.data / "trajectories.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in trajectories), encoding="utf-8")
        (self.data / "haystacks/lme_v2_medium.json").write_text(
            json.dumps({qid: ["web_state"] for qid in ids}), encoding="utf-8")

    def invoke(self) -> subprocess.CompletedProcess[str]:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "DATA_ROOT": "stale shell value", "KEYS_FILE": ""}
        return subprocess.run([sys.executable, "-u", str(STARTER),
                               "--project-root", str(self.project), "--dry-run"],
                              cwd=self.project, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)

    def test_dry_run_allocates_distinct_absent_results_without_keys(self) -> None:
        paths = []
        for _ in range(2):
            result = self.invoke()
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn('"domain": "web"', result.stdout)
            self.assertIn('"tier": "medium"', result.stdout)
            match = re.search(r"^\[fresh-start\] output_dir=(.+)$", result.stdout, re.MULTILINE)
            self.assertIsNotNone(match, result.stdout)
            output = Path(match.group(1))
            self.assertFalse(output.exists())
            self.assertTrue(output.parent.name.startswith("web_fresh_v21_medium_p8_rpm40_"))
            launch = json.loads((output.parent / "launch.json").read_text(encoding="utf-8"))
            self.assertEqual((launch["domain"], launch["tier"], launch["data_root"]),
                             ("web", "medium", str(self.data.resolve())))
            self.assertTrue(launch["dry_run_only"])
            paths.append(output)
        self.assertNotEqual(*paths)

    def test_medium_metadata_is_required_before_starting(self) -> None:
        (self.data / "haystacks/lme_v2_medium.json").unlink()
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("lme_v2_medium.json", result.stdout)
        self.assertNotIn("Checking data and configuration", result.stdout)

    def test_actual_run_eval_materializes_web_medium_before_model_calls(self) -> None:
        import run_enterprise_fresh_v21_p8_e4_rpm40 as driver
        from evaluation import harness, run_eval

        source = self.project / "runs/fixture_result/00_source"
        argv = driver.source_argv(self.data.resolve(), source)

        def inspect_harness() -> None:
            args = harness.parse_args()
            questions = json.loads(Path(args.questions_path).read_text(encoding="utf-8"))
            haystack = json.loads(Path(args.haystack_path).read_text(encoding="utf-8"))
            self.assertEqual(len(questions), 240)
            self.assertEqual({row["domain"] for row in questions}, {"web"})
            self.assertEqual(set(haystack), {row["id"] for row in questions})
            self.assertEqual({tuple(pool) for pool in haystack.values()}, {("web_state",)})
            self.assertEqual(args.reader_max_concurrent_requests, 8)
            config = json.loads(Path(args.memory_config_path).read_text(encoding="utf-8"))["memory_params"]
            self.assertEqual(config["query_openai_sdk_params"]["timeout_seconds"], 3600)

        with patch.object(sys, "argv", ["run_eval", *argv]), \
             patch.object(run_eval, "write_run_provenance"), \
             patch.object(harness, "main", side_effect=inspect_harness) as model_boundary, \
             redirect_stdout(io.StringIO()):
            run_eval.main()
        model_boundary.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
