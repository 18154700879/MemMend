from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ReaderReviewLauncherTest(unittest.TestCase):
    def run_launcher(self, bootstrap: str | None, *, dry_run=False, role_keys=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "run_reader_review_foreground.sh"
            shutil.copyfile(Path(__file__).resolve().parents[1] / script.name, script)
            if bootstrap is not None:
                keys = root / "keys_pool/set_keys.sh"
                keys.parent.mkdir()
                keys.write_text(bootstrap)
            binary = root / "bin/python3"
            binary.parent.mkdir()
            binary.write_text(f"#!{sys.executable}\n" + """import json, os, sys
expected = json.loads(os.environ['REVIEW_TEST_EXPECTED'])
checks = {name: os.environ.get(name, '') == value for name, value in expected.items()}
checks['entrypoint'] = sys.argv[1].endswith('/evaluation/review_reader.py')
checks['arguments'] = sys.argv[2:] == json.loads(os.environ['REVIEW_TEST_ARGS'])
print(json.dumps(checks))
sys.exit(0 if all(checks.values()) else 1)
""")
            binary.chmod(0o755)
            args = ["source with spaces", "--output-dir", "new output", "--concurrency", "8", "--resume"]
            if dry_run:
                args.append("--dry-run")
            shared = "" if dry_run else "fixture-secret-shared"
            expected = {"READER_API_KEYS": "fixture-secret-reader" if role_keys else shared,
                        "EVALUATOR_API_KEYS": "fixture-secret-judge" if role_keys else shared}
            env = {"PATH": str(binary.parent) + os.pathsep + os.defpath,
                   "REVIEW_TEST_EXPECTED": json.dumps(expected), "REVIEW_TEST_ARGS": json.dumps(args)}
            return subprocess.run(["bash", "-x", str(script), *args], cwd=root, env=env, capture_output=True, text=True)

    def test_shared_credentials_and_arguments_are_exported_without_exposure(self):
        result = self.run_launcher("OPENAI_API_KEYS='fixture-secret-shared'\nprintf 'fixture-secret-output\\n'\n")
        self.assertEqual(result.returncode, 0)
        self.assertTrue(all(json.loads(result.stdout).values()))
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)

    def test_role_specific_keys_are_retained(self):
        result = self.run_launcher("OPENAI_API_KEYS='fixture-secret-shared'\nREADER_API_KEYS='fixture-secret-reader'\n"
                                   "EVALUATOR_API_KEYS='fixture-secret-judge'\n", role_keys=True)
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)

    def test_dry_run_needs_no_bootstrap_or_credentials(self):
        result = self.run_launcher(None, dry_run=True)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(all(json.loads(result.stdout).values()))

    def test_failed_bootstrap_does_not_launch_python_or_expose_keys(self):
        result = self.run_launcher("printf 'fixture-secret-error\\n'\nreturn 1\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("fixture-secret", result.stderr)


if __name__ == "__main__":
    unittest.main()
