"""Stdlib-only subprocess checks for the fresh Enterprise starter.

Every subprocess runs a temporary stub entry and synthetic credential script.
No actual evaluation module, dataset, credential file, or model is accessed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


STARTER = Path(__file__).resolve().parents[1] / "start_enterprise_p8_rpm40.py"
RAW_FILES = ("questions.jsonl", "trajectories.jsonl", "haystacks/lme_v2_small.json")


class EnterpriseP8StarterTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = self.root / "gateway project with spaces"
        self.code = self.project / "enterprise_fresh_v21_p8_rpm40_code"
        self.code.mkdir(parents=True)
        self.data = self.project / "data/longmemeval-v2"
        self.write_data(self.data)
        self.events = self.project / "stub_events.jsonl"
        self.loaded_keys = self.project / "synthetic_keys_loaded.txt"
        self.keys = self.project / "keys_pool/set_keys.sh"
        self.keys.parent.mkdir(parents=True)
        self.keys.write_text(
            "export OPENAI_API_KEYS='fixture-1,fixture-2,fixture-3,fixture-4,fixture-5'\n"
            "export OPENAI_API_KEY='fixture-single'\n"
            # The marker and positional rewrite exercise sourcing; the stub
            # receives only these synthetic values, never host credentials.
            'printf loaded >> "$FIXTURE_KEYS_MARKER"\n'
            "set -- bogus positional args that must not reach the entry\n",
            encoding="utf-8")
        self.entry = self.code / "run_enterprise_fresh_v21_p8_e4_rpm40.py"
        self.entry.write_text('''import argparse
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--bootstrapped", action="store_true")
args = parser.parse_args()
output = Path(args.output_dir)
data = Path(args.data_root)
event = {
    "argv": sys.argv[1:], "dry_run": args.dry_run,
    "bootstrapped": args.bootstrapped, "cwd": str(Path.cwd()),
    "output_dir": str(output), "output_exists_before": output.exists(),
    "data_root": str(data),
    "roles": {role: [os.environ.get(role + "_API_KEYS"), os.environ.get(role + "_API_KEY")]
              for role in ("READER", "RETRIEVAL_AGENT", "EVALUATOR", "EMBEDDING")},
    "environment": {key: os.environ.get(key) for key in
       ("PYTHONUNBUFFERED", "PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
        "LME_EMBEDDING_MODEL", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
        "LME_EMBEDDING_TOKENIZER")},
}
with Path(os.environ["FIXTURE_EVENTS"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(event) + "\\n")
print("stub-preflight" if args.dry_run else "stub-formal", flush=True)
print("stub-stderr-preflight" if args.dry_run else "stub-stderr-formal", file=sys.stderr, flush=True)
if not output.is_absolute() or not data.is_absolute():
    raise SystemExit(81)
if output.exists():
    raise SystemExit(82)
if args.dry_run:
    if Path(os.environ["FIXTURE_FAIL_DRY"]).exists():
        raise SystemExit(23)
    if Path(os.environ["FIXTURE_CREATE_DRY_OUTPUT"]).exists():
        output.mkdir(parents=True)
else:
    if not args.bootstrapped:
        raise SystemExit(83)
    output.mkdir(parents=True)
    (output / "stub_result.json").write_text(json.dumps(event))
''', encoding="utf-8")
        self.environment = {
            # Deliberately do not inherit credential or run variables.
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "FIXTURE_EVENTS": str(self.events),
            "FIXTURE_KEYS_MARKER": str(self.loaded_keys),
            "FIXTURE_FAIL_DRY": str(self.project / "fail-dry-run"),
            "FIXTURE_CREATE_DRY_OUTPUT": str(self.project / "create-dry-output"),
        }

    @staticmethod
    def write_data(root):
        for name in RAW_FILES:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}\n", encoding="utf-8")

    def invoke(self, *options, environment=None, explicit_project=True, cwd=None):
        arguments = [sys.executable, "-u", str(STARTER)]
        if explicit_project:
            arguments += ["--project-root", str(self.project)]
        arguments += list(options)
        return subprocess.run(arguments, cwd=cwd or self.project, env={**self.environment, **(environment or {})},
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)

    def read_events(self):
        return [json.loads(line) for line in self.events.read_text().splitlines()] if self.events.exists() else []

    def printed_output(self, completed):
        self.assertEqual(completed.returncode, 0, completed.stdout)
        matches = re.findall(r"^\[fresh-start\] output_dir=(.+)$", completed.stdout, re.MULTILINE)
        self.assertEqual(len(matches), 1, completed.stdout)
        output = Path(matches[0])
        self.assertTrue(output.is_absolute())
        self.assertEqual(output.name, "result")
        self.assertEqual(output.parent.parent, self.project / "runs")
        self.assertTrue(output.parent.name.startswith("enterprise_fresh_v21_p8_rpm40_"))
        return output

    def test_empty_or_stale_shell_variables_cannot_choose_the_output_or_data(self):
        for variables in (
            {"DATA_ROOT": "", "KEYS_FILE": "", "FRESH_RUN": ""},
            {"DATA_ROOT": str(self.root / "missing-data"), "KEYS_FILE": str(self.root / "missing-keys"),
             "FRESH_RUN": str(self.project)},
        ):
            with self.subTest(variables=variables):
                result = self.invoke("--dry-run", environment=variables)
                output = self.printed_output(result)
                self.assertFalse(output.exists())
                event = self.read_events()[-1]
                self.assertEqual(event["data_root"], str(self.data))
                self.assertEqual(event["output_dir"], str(output))
                self.assertTrue(event["dry_run"])
                self.assertFalse(event["output_exists_before"])
        self.assertFalse(self.loaded_keys.exists())

    def test_formal_launch_preserves_argv_across_source_positional_rewrite(self):
        result = self.invoke(environment={"HTTP_PROXY": "fixture-proxy", "HTTPS_PROXY": "fixture-proxy",
                                         "http_proxy": "fixture-proxy", "https_proxy": "fixture-proxy",
                                         "LME_EMBEDDING_TOKENIZER": "fixture-tokenizer"})
        output = self.printed_output(result)
        events = self.read_events()
        self.assertEqual(len(events), 2)
        self.assertTrue(events[0]["dry_run"])
        self.assertFalse(events[1]["dry_run"])
        self.assertTrue(events[1]["bootstrapped"])
        self.assertEqual({event["output_dir"] for event in events}, {str(output)})
        self.assertEqual({event["data_root"] for event in events}, {str(self.data)})
        self.assertTrue(all(not event["output_exists_before"] for event in events))
        self.assertEqual(self.loaded_keys.read_text(), "loaded")
        self.assertTrue((output / "stub_result.json").is_file())
        for role, pair in events[1]["roles"].items():
            self.assertEqual(pair, ["fixture-1,fixture-2,fixture-3,fixture-4,fixture-5", "fixture-single"], role)
        env = events[1]["environment"]
        for key in ("PYTHONUNBUFFERED", "PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            self.assertEqual(env[key], "1", key)
        self.assertEqual(env["LME_EMBEDDING_MODEL"], "userprofile_gotchas")
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "LME_EMBEDDING_TOKENIZER"):
            self.assertIsNone(env[key], key)
        log = (output.parent / "console.log").read_text()
        self.assertIn("stub-formal", log)
        self.assertIn("stub-stderr-formal", log)
        self.assertNotIn("fixture-1", log)
        self.assertNotIn("fixture-single", log)
        self.assertNotIn("bogus", result.stdout)

    def test_repeated_launches_reserve_different_parents_without_precreating_results(self):
        first = self.printed_output(self.invoke())
        second = self.printed_output(self.invoke())
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_dir())
        self.assertTrue(second.is_dir())
        events = self.read_events()
        self.assertEqual(len(events), 4)
        self.assertTrue(all(not event["output_exists_before"] for event in events))

    def test_default_project_is_cwd_and_complete_sibling_data_is_selected(self):
        (self.data / "trajectories.jsonl").unlink()
        sibling = self.project.parent / "LongMemEval-V2/data/longmemeval-v2"
        self.write_data(sibling)
        result = self.invoke("--dry-run", explicit_project=False)
        self.printed_output(result)
        self.assertEqual(self.read_events()[0]["data_root"], str(sibling.resolve()))
        self.assertFalse(self.loaded_keys.exists())

    def test_default_cwd_inside_the_extracted_code_directory_finds_project(self):
        result = self.invoke("--dry-run", explicit_project=False, cwd=self.code)
        output = self.printed_output(result)
        self.assertFalse(output.exists())
        event = self.read_events()[0]
        self.assertEqual(event["data_root"], str(self.data))
        self.assertEqual(event["output_dir"], str(output))
        self.assertFalse(self.loaded_keys.exists())

    def test_explicit_complete_data_and_keys_paths_override_default_locations(self):
        custom_data = self.root / "explicit data"
        self.write_data(custom_data)
        custom_keys = self.root / "explicit keys.sh"
        custom_keys.write_text(self.keys.read_text())
        self.keys.unlink()
        result = self.invoke("--data-root", str(custom_data), "--keys-file", str(custom_keys))
        self.printed_output(result)
        self.assertTrue(all(event["data_root"] == str(custom_data.resolve()) for event in self.read_events()))
        self.assertEqual(self.loaded_keys.read_text(), "loaded")

    def test_failed_preflight_never_loads_keys_or_runs_formal_stage(self):
        Path(self.environment["FIXTURE_FAIL_DRY"]).write_text("fail synthetic preflight\n")
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        events = self.read_events()
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["dry_run"])
        self.assertFalse(events[0]["output_exists_before"])
        self.assertFalse(Path(events[0]["output_dir"]).exists())
        self.assertFalse(self.loaded_keys.exists())
        self.assertNotIn("stub-formal", result.stdout)

    def test_dry_run_works_without_a_credential_file_and_never_starts_formal_stage(self):
        self.keys.unlink()
        result = self.invoke("--dry-run")
        output = self.printed_output(result)
        self.assertFalse(output.exists())
        events = self.read_events()
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["dry_run"])
        self.assertFalse(self.loaded_keys.exists())

    def test_preflight_that_creates_result_is_rejected_before_formal_launch(self):
        Path(self.environment["FIXTURE_CREATE_DRY_OUTPUT"]).write_text("simulate invalid preflight\n")
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("Preflight unexpectedly created", result.stdout)
        events = self.read_events()
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["dry_run"])
        self.assertTrue(Path(events[0]["output_dir"]).is_dir())
        self.assertFalse(self.loaded_keys.exists())
        self.assertNotIn("stub-formal", result.stdout)

    def test_missing_metadata_stops_before_any_stub_or_credential_execution(self):
        (self.data / "haystacks/lme_v2_small.json").unlink()
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.read_events(), [])
        self.assertFalse(self.loaded_keys.exists())


if __name__ == "__main__":
    unittest.main()
