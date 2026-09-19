from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "run_web_evidence_review_foreground.sh"


class WebEvidenceReviewLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / LAUNCHER
        shutil.copyfile(ROOT / LAUNCHER, self.script)
        self.bootstrap = self.root / "keys_pool" / "set_keys.sh"
        self.bootstrap.parent.mkdir()
        self.binary = self.root / "bin" / "python3"
        self.binary.parent.mkdir()
        self.binary.write_text(f"#!{sys.executable}\n" + """import json, os, pathlib, sys
pathlib.Path('python_started').touch()
expected = json.loads(os.environ.get('WEB_REVIEW_TEST_KEYS', '{}'))
checks = {
    'entrypoint': pathlib.Path(sys.argv[1]).resolve() == pathlib.Path.cwd() / 'evaluation' / 'review_web_evidence.py',
    'arguments': sys.argv[2:] == json.loads(os.environ['WEB_REVIEW_TEST_ARGS']),
    'credentials': all(os.environ.get(k, '') == v for k, v in expected.items()),
    'offline': os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1',
    'python_environment': os.environ.get('PYTHONUNBUFFERED') == '1' and os.environ.get('PYTHONNOUSERSITE') == '1',
}
print(json.dumps(checks))
sys.exit(0 if all(checks.values()) else 1)
""")
        self.binary.chmod(0o755)

    def run_launcher(self, args, *, expected_keys=None, keys_file=None):
        env = {
            "PATH": str(self.binary.parent) + os.pathsep + os.defpath,
            "WEB_REVIEW_TEST_ARGS": json.dumps(args),
            "WEB_REVIEW_TEST_KEYS": json.dumps(expected_keys or {}),
        }
        if keys_file is not None:
            env["KEYS_FILE"] = str(keys_file)
        return subprocess.run(
            ["bash", "-x", str(self.script), *args], cwd=self.root, env=env,
            capture_output=True, text=True, timeout=10,
        )

    def assert_driver_succeeded(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(json.loads(result.stdout).values()))
        self.assertTrue((self.root / "python_started").exists())
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)

    def test_dry_run_never_reads_bootstrap_and_preserves_all_cli_arguments(self):
        self.bootstrap.write_text("touch bootstrap_started\nprintf 'fixture-secret-output\\n'\nreturn 1\n")
        args = [
            "source with spaces;$(touch injected)", "--output-dir", "output with `touch injected`",
            "--selection", "auto", "--sample-size", "18", "--sample-seed", "20260916",
            "--reader-model", "reader model", "--max-completion-tokens", "20000",
            "--concurrency", "1", "--question-timeout", "300", "--request-timeout", "180",
            "--transport-attempts", "2", "--compare-review-dir", "prior review [1]", "--dry-run",
        ]
        self.assert_driver_succeeded(self.run_launcher(args))
        self.assertFalse((self.root / "bootstrap_started").exists())
        self.assertFalse((self.root / "injected").exists())
        self.assertFalse((self.root / "output with `touch injected`").exists())

    def test_dry_run_accepts_missing_credentials_and_equals_options(self):
        args = ["source", "--output-dir=output with spaces", "--selection=all", "--dry-run"]
        self.assert_driver_succeeded(self.run_launcher(args, keys_file=self.root / "missing keys.sh"))

    def test_shared_credentials_fall_back_for_reader_and_judge_without_exposure(self):
        self.bootstrap.write_text(
            "OPENAI_API_KEYS='fixture-secret-pool'\nOPENAI_API_KEY='fixture-secret-single'\n"
            "printf 'fixture-secret-bootstrap-output\\n'\n"
        )
        expected = {
            "READER_API_KEYS": "fixture-secret-pool", "READER_API_KEY": "fixture-secret-single",
            "EVALUATOR_API_KEYS": "fixture-secret-pool", "EVALUATOR_API_KEY": "fixture-secret-single",
        }
        self.assert_driver_succeeded(self.run_launcher(["source", "--output-dir", "new output"], expected_keys=expected))

    def test_custom_keys_file_preserves_role_keys_and_explicit_resume(self):
        custom = self.root / "custom keys [1].sh"
        custom.write_text(
            "OPENAI_API_KEYS='fixture-secret-shared'\nREADER_API_KEYS='fixture-secret-reader'\n"
            "EVALUATOR_API_KEYS='fixture-secret-judge'\nREADER_API_KEY='fixture-secret-reader-single'\n"
            "EVALUATOR_API_KEY='fixture-secret-judge-single'\n"
        )
        output = self.root / "old output"
        output.mkdir()
        (output / "checkpoint.json").write_text("saved result")
        args = ["source with spaces", "--output-dir", str(output), "--resume"]
        expected = {"READER_API_KEYS": "fixture-secret-reader", "EVALUATOR_API_KEYS": "fixture-secret-judge",
                    "READER_API_KEY": "fixture-secret-reader-single", "EVALUATOR_API_KEY": "fixture-secret-judge-single"}
        self.assert_driver_succeeded(self.run_launcher(args, expected_keys=expected, keys_file=custom))
        self.assertEqual((output / "checkpoint.json").read_text(), "saved result")

    def test_nonempty_output_including_hidden_files_requires_resume_before_bootstrap(self):
        output = self.root / "old output"
        output.mkdir()
        (output / ".checkpoint").write_text("saved result")
        self.bootstrap.write_text("touch bootstrap_started\n")
        result = self.run_launcher(["source", "--output-dir", str(output)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--resume", result.stderr)
        self.assertFalse((self.root / "bootstrap_started").exists())
        self.assertFalse((self.root / "python_started").exists())
        self.assertEqual((output / ".checkpoint").read_text(), "saved result")

    def test_empty_output_is_allowed_but_existing_file_is_not(self):
        self.bootstrap.write_text(":\n")
        output = self.root / "empty output"
        output.mkdir()
        self.assert_driver_succeeded(self.run_launcher(["source", "--output-dir", str(output)]))
        (self.root / "python_started").unlink()
        file_output = self.root / "output file"
        file_output.write_text("keep")
        result = self.run_launcher(["source", "--output-dir", str(file_output), "--resume"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a directory", result.stderr)
        self.assertFalse((self.root / "python_started").exists())
        self.assertEqual(file_output.read_text(), "keep")

    def test_help_and_missing_arguments_do_not_load_credentials_or_launch_python(self):
        self.bootstrap.write_text("touch bootstrap_started\n")
        help_result = self.run_launcher(["--help"])
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("Usage:", help_result.stdout)
        self.assertIn("--compare-review-dir", help_result.stdout)
        for args in ([], ["source"], ["--output-dir", "out"], ["source", "--output-dir"], ["source", "--output-dir="]):
            with self.subTest(args=args):
                result = self.run_launcher(args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ERROR:", result.stderr)
        self.assertFalse((self.root / "bootstrap_started").exists())
        self.assertFalse((self.root / "python_started").exists())

    def test_failed_bootstrap_stops_without_secret_output(self):
        self.bootstrap.write_text("printf 'fixture-secret-output\\n'\nreturn 1\n")
        result = self.run_launcher(["source", "--output-dir", "output"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed to load", result.stderr)
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)
        self.assertFalse((self.root / "python_started").exists())

    def test_option_terminator_allows_literal_source_starting_with_dash(self):
        args = ["--output-dir", "out", "--dry-run", "--", "--source with spaces"]
        self.assert_driver_succeeded(self.run_launcher(args))


if __name__ == "__main__":
    unittest.main()
