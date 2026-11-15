from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.review_fixtures import write_source
from tests.test_reader_conditions import same40_fixture


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "run_reader_review_conditions_v2_foreground.sh"


class ConditionV2LauncherTest(unittest.TestCase):
    def test_real_cli_full211_dry_run_uses_no_credentials_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / "saved source", root / "new output"
            records, prompts = same40_fixture()
            write_source(source, prompts, records)
            env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
                   "KEYS_FILE": str(root / "intentionally_missing.sh")}
            result = subprocess.run(["bash", str(ROOT / LAUNCHER), str(source), "--output-dir", str(destination),
                                     
                                     "--reader-model", "userprofile_reader_2", "--concurrency", "8", "--dry-run"],
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual([plan[k] for k in ("source_questions", "routed_questions", "selected_questions", "usable_source_questions")],
                             [211, 211, 211, 209])
            self.assertEqual(plan["preflight_skips"], {"no_saved_sources": 2})
            self.assertEqual(plan["selection"], "all")
            self.assertIsNone(plan["sample_target"])
            self.assertEqual(plan["reviewer_model"], "userprofile_reader_2")
            self.assertEqual(plan["max_completion_tokens"], 20000)
            self.assertFalse(destination.exists())

    def test_launcher_preserves_role_credentials_and_does_not_print_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / LAUNCHER
            shutil.copyfile(ROOT / LAUNCHER, script)
            keys = root / "keys_pool/set_keys.sh"
            keys.parent.mkdir()
            keys.write_text("OPENAI_API_KEYS='fixture-shared-secret'\nREADER_API_KEYS='fixture-reader-secret'\n"
                            "EVALUATOR_API_KEYS='fixture-judge-secret'\nprintf 'fixture-secret-output\\n'\n")
            binary = root / "bin/python3"
            binary.parent.mkdir()
            binary.write_text(f"#!{sys.executable}\n" + """import os, sys
assert os.environ['READER_API_KEYS'] == 'fixture-reader-secret'
assert os.environ['EVALUATOR_API_KEYS'] == 'fixture-judge-secret'
assert sys.argv[1].endswith('/evaluation/review_reader_conditions_v2.py')
assert sys.argv[2:] == ['source with spaces', '--output-dir', 'new output', '--resume']
print('launcher checks passed')
""")
            binary.chmod(0o755)
            result = subprocess.run(["bash", "-x", str(script), "source with spaces", "--output-dir", "new output", "--resume"],
                                    env={"PATH": str(binary.parent) + os.pathsep + os.defpath}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("fixture-", result.stdout + result.stderr)

    def test_failed_bootstrap_stops_before_model_without_secret_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keys = root / "failed.sh"
            keys.write_text("printf 'fixture-secret-output\\n'\nreturn 1\n")
            result = subprocess.run(["bash", "-x", str(ROOT / LAUNCHER), "source", "--output-dir", "output"],
                                    env={"PATH": os.defpath, "KEYS_FILE": str(keys)}, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("fixture-secret", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
