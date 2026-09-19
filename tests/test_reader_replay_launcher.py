from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ReaderReplayLauncherTest(unittest.TestCase):
    def run_launcher(self, bootstrap: str, expected: dict[str, str]) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "run_reader_replay_foreground.sh"
            shutil.copyfile(Path(__file__).resolve().parents[1] / script.name, script)
            keys = root / "keys_pool/set_keys.sh"
            keys.parent.mkdir()
            keys.write_text(bootstrap, encoding="utf-8")
            binary = root / "bin/python3"
            binary.parent.mkdir()
            # The child checks exported values without printing credentials or
            # importing a real Reader client. The test environment is isolated.
            binary.write_text(f"#!{sys.executable}\n" + """import json, os, sys
expected = json.loads(os.environ['REPLAY_TEST_EXPECTED'])
checks = {name: os.environ.get(name, '') == value for name, value in expected.items()}
checks['arguments_preserved'] = sys.argv[2:] == ['source run', '--output-dir', 'replay output', '--concurrency', '8', '--resume']
checks['entrypoint'] = sys.argv[1].endswith('/evaluation/replay_reader.py')
print(json.dumps(checks))
sys.exit(0 if all(checks.values()) else 1)
""", encoding="utf-8")
            binary.chmod(0o755)
            env = {"PATH": str(binary.parent) + os.pathsep + os.defpath,
                   "REPLAY_TEST_EXPECTED": json.dumps(expected)}
            return subprocess.run(
                ["bash", "-x", str(script), "source run", "--output-dir", "replay output",
                 "--concurrency", "8", "--resume"],
                cwd=root, env=env, capture_output=True, text=True,
            )

    def assert_started_without_exposing_keys(self, result: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(result.returncode, 0)
        self.assertTrue(all(json.loads(result.stdout).values()))
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)

    def test_bootstrap_shared_pool_and_single_key_are_exported_to_reader_and_judge(self):
        result = self.run_launcher(
            "OPENAI_API_KEYS='fixture-secret-a,fixture-secret-b'\n"
            "OPENAI_API_KEY='fixture-secret-fallback'\n"
            "printf 'fixture-secret-bootstrap-output\\n'\n",
            {"READER_API_KEYS": "fixture-secret-a,fixture-secret-b",
             "EVALUATOR_API_KEYS": "fixture-secret-a,fixture-secret-b",
             "READER_API_KEY": "fixture-secret-fallback", "EVALUATOR_API_KEY": "fixture-secret-fallback"},
        )
        self.assert_started_without_exposing_keys(result)

    def test_single_shared_key_works_without_a_key_pool(self):
        result = self.run_launcher(
            "export OPENAI_API_KEY='fixture-secret-single'\n",
            {"READER_API_KEYS": "", "EVALUATOR_API_KEYS": "",
             "READER_API_KEY": "fixture-secret-single", "EVALUATOR_API_KEY": "fixture-secret-single"},
        )
        self.assert_started_without_exposing_keys(result)

    def test_existing_role_credentials_are_preserved(self):
        result = self.run_launcher(
            "export OPENAI_API_KEYS='fixture-secret-generic'\n"
            "export OPENAI_API_KEY='fixture-secret-generic-single'\n"
            "READER_API_KEYS='fixture-secret-reader-pool'\n"
            "READER_API_KEY='fixture-secret-reader-single'\n"
            "EVALUATOR_API_KEYS='fixture-secret-judge-pool'\n"
            "EVALUATOR_API_KEY='fixture-secret-judge-single'\n",
            {"READER_API_KEYS": "fixture-secret-reader-pool", "READER_API_KEY": "fixture-secret-reader-single",
             "EVALUATOR_API_KEYS": "fixture-secret-judge-pool", "EVALUATOR_API_KEY": "fixture-secret-judge-single"},
        )
        self.assert_started_without_exposing_keys(result)

    def test_failed_key_bootstrap_does_not_start_reader_or_print_key_values(self):
        result = self.run_launcher("printf 'fixture-secret-error\\n'\nreturn 1\n", {})
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("failed to load key bootstrap file", result.stderr)
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
