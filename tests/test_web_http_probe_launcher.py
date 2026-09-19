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
LAUNCHER = "probe_web_evidence_http.sh"


class WebHttpProbeLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="web probe launcher ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.script = self.root / LAUNCHER
        shutil.copyfile(ROOT / LAUNCHER, self.script)
        self.bootstrap = self.root / "keys_pool" / "set_keys.sh"
        self.bootstrap.parent.mkdir()
        self.binary = self.root / "bin" / "python3"
        self.binary.parent.mkdir()
        self.binary.write_text(f"#!{sys.executable}\n" + """import json, os, pathlib, sys
pathlib.Path('python_started').touch()
expected = json.loads(os.environ.get('WEB_PROBE_TEST_KEYS', '{}'))
checks = {
    'entrypoint': pathlib.Path(sys.argv[1]).resolve() == pathlib.Path.cwd() / 'evaluation' / 'probe_web_evidence_http.py',
    'arguments': sys.argv[2:] == json.loads(os.environ['WEB_PROBE_TEST_ARGS']),
    'credentials': all(os.environ.get(k, '') == v for k, v in expected.items()),
    'offline': os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1',
    'python_environment': os.environ.get('PYTHONUNBUFFERED') == '1' and os.environ.get('PYTHONNOUSERSITE') == '1',
}
print(json.dumps(checks))
sys.exit(int(os.environ.get('WEB_PROBE_TEST_EXIT', '0')) if all(checks.values()) else 1)
""")
        self.binary.chmod(0o755)

    def run_launcher(self, args, *, expected_keys=None, keys_file=None, extra_env=None):
        env = {
            "PATH": str(self.binary.parent) + os.pathsep + os.defpath,
            "WEB_PROBE_TEST_ARGS": json.dumps(args),
            "WEB_PROBE_TEST_KEYS": json.dumps(expected_keys or {}),
        }
        if keys_file is not None:
            env["KEYS_FILE"] = str(keys_file)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", "-x", str(self.script), *args], cwd=self.root, env=env,
            capture_output=True, text=True, timeout=10,
        )

    def assert_no_secret_output(self, result):
        self.assertNotIn("fixture-secret", result.stdout + result.stderr)

    def assert_driver_succeeded(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(json.loads(result.stdout).values()))
        self.assertTrue((self.root / "python_started").exists())
        self.assert_no_secret_output(result)

    def test_offline_never_reads_bootstrap(self):
        self.bootstrap.write_text(
            "touch bootstrap_started\nprintf 'fixture-secret-output\\n'\nreturn 1\n"
        )
        self.assert_driver_succeeded(self.run_launcher(["review", "--question-id", "abc123"]))
        self.assertFalse((self.root / "bootstrap_started").exists())

    def test_offline_accepts_missing_credentials_and_leaves_defaults_to_driver(self):
        self.assert_driver_succeeded(self.run_launcher(
            ["review"], keys_file=self.root / "missing keys.sh",
            expected_keys={"READER_API_KEYS": "", "READER_API_KEY": ""},
        ))

    def test_help_bypasses_bootstrap_even_with_live_in_either_order(self):
        self.bootstrap.write_text("touch bootstrap_started\nreturn 1\n")
        for args in (["--help"], ["--live", "--help"], ["-h", "--live"], ["--live", "review", "-h"]):
            with self.subTest(args=args):
                self.assert_driver_succeeded(self.run_launcher(args))
                self.assertFalse((self.root / "bootstrap_started").exists())

    def test_help_with_live_accepts_missing_bootstrap(self):
        self.assert_driver_succeeded(self.run_launcher(
            ["--live", "--help"], keys_file=self.root / "missing keys.sh",
        ))

    def test_live_loads_default_bootstrap_and_falls_back_to_shared_keys(self):
        self.bootstrap.write_text(
            "touch bootstrap_started\nOPENAI_API_KEYS='fixture-secret-pool'\n"
            "OPENAI_API_KEY='fixture-secret-single'\nprintf 'fixture-secret-output\\n'\n"
            "printf 'fixture-secret-error\\n' >&2\n"
        )
        self.assert_driver_succeeded(self.run_launcher(
            ["review", "--live"], expected_keys={
                "READER_API_KEYS": "fixture-secret-pool", "READER_API_KEY": "fixture-secret-single",
            },
        ))
        self.assertTrue((self.root / "bootstrap_started").exists())

    def test_live_custom_bootstrap_preserves_role_keys_and_hides_xtrace(self):
        custom = self.root / "custom keys [1].sh"
        custom.write_text(
            "set -x\nOPENAI_API_KEYS='fixture-secret-shared-pool'\n"
            "OPENAI_API_KEY='fixture-secret-shared-single'\n"
            "READER_API_KEYS='fixture-secret-reader-pool'\n"
            "READER_API_KEY='fixture-secret-reader-single'\n"
            "printf 'fixture-secret-bootstrap-output\\n'\n"
        )
        self.assert_driver_succeeded(self.run_launcher(
            ["review", "--live"], keys_file=custom, expected_keys={
                "READER_API_KEYS": "fixture-secret-reader-pool", "READER_API_KEY": "fixture-secret-reader-single",
            },
        ))

    def test_exact_argument_forwarding_including_without_proxy_and_shell_characters(self):
        args = [
            "review with spaces;$(touch injected)", "--question-id", "question [1]*",
            "--output-dir", "output with `touch injected`", "--timeout", "92.5",
            "--key-index", "3", "--without-proxy",
        ]
        self.assert_driver_succeeded(self.run_launcher(args))
        self.assertFalse((self.root / "injected").exists())
        self.assertFalse((self.root / "output with `touch injected`").exists())

    def test_live_preserves_equals_options_and_bootstrap_proxy_for_driver(self):
        self.bootstrap.write_text(
            "export HTTPS_PROXY='http://proxy.invalid:3128'\n"
            "OPENAI_API_KEY='fixture-secret-single'\n"
        )
        args = ["review", "--live", "--output-dir=out with spaces", "--timeout=180", "--key-index=1", "--without-proxy"]
        self.assert_driver_succeeded(self.run_launcher(
            args, expected_keys={
                "READER_API_KEY": "fixture-secret-single", "HTTPS_PROXY": "http://proxy.invalid:3128",
            },
        ))

    def test_failed_bootstrap_stops_python_and_hides_output(self):
        self.bootstrap.write_text(
            "set -x\nOPENAI_API_KEY='fixture-secret-single'\n"
            "printf 'fixture-secret-output\\n'\nprintf 'fixture-secret-error\\n' >&2\nreturn 1\n"
        )
        result = self.run_launcher(["review", "--live"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed to load key bootstrap file", result.stderr)
        self.assertFalse((self.root / "python_started").exists())
        self.assert_no_secret_output(result)

    def test_missing_live_bootstrap_stops_python(self):
        result = self.run_launcher(["review", "--live"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing key bootstrap file", result.stderr)
        self.assertFalse((self.root / "python_started").exists())
        self.assert_no_secret_output(result)

    def test_driver_exit_status_is_preserved(self):
        result = self.run_launcher(["review"], extra_env={"WEB_PROBE_TEST_EXIT": "23"})
        self.assertEqual(result.returncode, 23)
        self.assertTrue(all(json.loads(result.stdout).values()))
        self.assert_no_secret_output(result)


if __name__ == "__main__":
    unittest.main()
