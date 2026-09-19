from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("focused_search", "memory_output_tool", "query_image_input")


class FocusedConfigTest(unittest.TestCase):
    def config(self, *extra):
        from evaluation.run_eval import build_memory_config, parse_args
        argv = ["run_eval.py", "--data-root", "/unused", "--output-dir", "/unused", "--domain", "enterprise",
                "--method", "agentrunbook_c_v2", "--c-v2-navigation-mode", "semantic_top10",
                "--openai-sdk-base-url", "https://gateway.test/v1", "--embedding-base-url", "https://gateway.test/v1", *extra]
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {}, clear=True):
            return build_memory_config(parse_args(), Path("/unused"))

    def test_features_are_independently_opt_in_and_top10_config_is_unchanged(self):
        baseline = self.config()
        self.assertTrue(all(key not in baseline["memory_params"] for key in FEATURES))
        for key in FEATURES:
            with self.subTest(feature=key):
                current = self.config("--c-v2-" + key.replace("_", "-"))
                self.assertIs(current["memory_params"].pop(key), True)
                self.assertEqual(current, baseline)

    def test_incompatible_modes_fail_before_a_run_starts(self):
        invalid = [
            ["--c-v2-focused-search", "--c-v2-navigation-mode", "agent_only"],
            ["--c-v2-focused-search", "--c-v2-evidence-first"],
            ["--c-v2-focused-search", "--c-v2-complete-evidence"],
            ["--c-v2-focused-search", "--c-v2-trajectory-prefilter", "--c-v2-prefilter-evidence-slicing"],
            ["--c-v2-memory-output-tool", "--c-v2-complete-evidence"],
            ["--c-v2-query-image-input", "--c-v2-complete-evidence"],
            ["--c-v2-query-image-input", "--method", "no_retrieval"],
        ]
        for args in invalid:
            with self.subTest(flags=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.config(*args)

    def test_resume_cannot_mix_feature_variants(self):
        from evaluation.prompt_checkpoints import build_prompt_manifest, validate_manifest
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trajectories.jsonl"
            path.write_text("{}\n")
            def manifest(*flags):
                return build_prompt_manifest(domain="enterprise", questions=[{"id": "q1"}], haystack={"q1": []},
                    trajectories_path=path, memory_config=self.config(*flags), system_prompt="unchanged",
                    shuffle_questions_seed=None, memory_context_max_tokens=200000)
            original = manifest()
            for key in FEATURES:
                updated = manifest("--c-v2-" + key.replace("_", "-"))
                self.assertNotEqual(updated["fingerprint"], original["fingerprint"])
                with self.assertRaises(RuntimeError):
                    validate_manifest(original, updated)


class FocusedLauncherTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("run_navigation_mode_foreground.sh", "run_semantic_top10_focused_foreground.sh"):
            shutil.copyfile(ROOT / name, self.root / name)
        (self.root / "questions.jsonl").write_text("{}\n")
        (self.root / "fixture_keys.sh").write_text("export OPENAI_API_KEY=FAKE_FOCUSED_TEST_KEY\n")
        (self.root / "bin").mkdir()
        executable = self.root / "bin/python3"
        self.env_keys = ("OPENAI_SDK_MODEL", "OPENAI_SDK_REASONING_EFFORT", "READER_MODEL", "EVALUATOR_MODEL",
                         "LME_EMBEDDING_MODEL", "OPENAI_SDK_TIMEOUT_SECONDS", "OPENAI_SDK_MAX_RETRIES",
                         "OPENAI_SDK_API_MAX_RETRIES")
        executable.write_text(f"#!{sys.executable}\nimport json, os, sys\nfrom pathlib import Path\n"
            f"Path(os.environ['FOCUSED_ARG_CAPTURE']).write_text(json.dumps({{'argv': sys.argv[1:], "
            f"'env': {{k: os.environ.get(k) for k in {self.env_keys!r}}}}}))\n")
        executable.chmod(0o755)

    def launch(self, variant, **overrides):
        capture = self.root / "capture.json"
        capture.unlink(missing_ok=True)
        env = {"PATH": f"{self.root / 'bin'}:/usr/bin:/bin", "DATA_ROOT": str(self.root), "DOMAIN": "enterprise",
               "KEYS_FILE": str(self.root / "fixture_keys.sh"), "FOCUSED_ARG_CAPTURE": str(capture),
               "TOP10_VARIANT": variant, **overrides}
        result = subprocess.run(["/bin/bash", str(self.root / "run_semantic_top10_focused_foreground.sh")],
                                env=env, text=True, capture_output=True)
        self.assertNotIn("FAKE_FOCUSED_TEST_KEY", result.stdout + result.stderr)
        return result, json.loads(capture.read_text()) if capture.exists() else None

    def test_profiles_share_models_and_budgets_and_forward_only_their_features(self):
        captured = []
        for variant, expected in (("original", (False, False, False)), ("control", (False, True, True)),
                                  ("focused", (True, True, True))):
            with self.subTest(variant=variant):
                result, data = self.launch(variant, READER_MODEL="userprofile_reader_3")
                self.assertEqual(result.returncode, 0, result.stderr)
                flags = data["argv"]
                self.assertEqual(tuple("--c-v2-" + key.replace("_", "-") in flags for key in FEATURES), expected)
                self.assertEqual(flags[flags.index("--c-v2-navigation-mode") + 1], "semantic_top10")
                self.assertEqual(flags[flags.index("--prompt-build-max-workers") + 1], "4")
                self.assertEqual(data["env"]["READER_MODEL"], "userprofile_reader_3")
                self.assertEqual(data["env"]["OPENAI_SDK_TIMEOUT_SECONDS"], "1200")
                self.assertEqual(data["env"]["OPENAI_SDK_MAX_RETRIES"], "2")
                self.assertEqual(data["env"]["OPENAI_SDK_API_MAX_RETRIES"], "1")
                captured.append(data["env"])
        self.assertEqual(captured[0], captured[1])
        self.assertEqual(captured[1], captured[2])

    def test_vision_can_be_disabled_equally_in_control_and_focused(self):
        for variant in ("control", "focused"):
            result, data = self.launch(variant, TOP10_QUERY_IMAGE_INPUT="0")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("--c-v2-query-image-input", data["argv"])
            self.assertEqual(data["env"]["READER_MODEL"], "userprofile_reader_2")

    def test_invalid_profile_stops_before_evaluation(self):
        result, data = self.launch("unrecognized")
        self.assertEqual(result.returncode, 2)
        self.assertIsNone(data)

    def test_resume_with_eight_workers_keeps_existing_run_and_checkpoint(self):
        previous = self.root / "previous run"
        previous.mkdir()
        (previous / "prompt_build_manifest.json").write_text('{"fixture": "existing manifest"}\n')
        checkpoints = previous / "prompt_row_checkpoints"
        checkpoints.mkdir()
        checkpoint = checkpoints / "000000.json"
        checkpoint.write_bytes(b'{"fixture": "saved question"}\n')
        before = checkpoint.read_bytes()
        result, data = self.launch("focused", RESUME="1", RUN_DIR=str(previous), PROMPT_WORKERS="8")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = data["argv"]
        self.assertIn("--resume-prompt-build", argv)
        self.assertEqual(argv[argv.index("--output-dir") + 1], str(previous))
        self.assertEqual(argv[argv.index("--prompt-build-max-workers") + 1], "8")
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_pasted_path_line_breaks_are_visible_and_do_not_start_evaluation(self):
        previous = self.root / "previous_run"
        previous.mkdir()
        manifest = previous / "prompt_build_manifest.json"
        manifest.write_text("{}\n")
        for pasted in (str(previous) + "\n  ", str(previous) + "\r"):
            with self.subTest(path=repr(pasted)):
                result, data = self.launch("focused", RESUME="1", RUN_DIR=pasted, PROMPT_WORKERS="8")
                self.assertEqual(result.returncode, 2)
                self.assertIsNone(data)
                self.assertIn("RUN_DIR contains a newline or carriage return", result.stderr)
                self.assertIn("RUN_DIR (shell escaped)", result.stderr)
                self.assertIn("\\n" if "\n" in pasted else "\\r", result.stderr)
                self.assertEqual(manifest.read_text(), "{}\n")

    def test_missing_manifest_reports_the_resolved_directory(self):
        real = self.root / "real_directory"
        real.mkdir()
        alias = self.root / "directory_alias"
        alias.symlink_to(real, target_is_directory=True)
        result, data = self.launch("focused", RESUME="1", RUN_DIR=str(alias))
        self.assertEqual(result.returncode, 2)
        self.assertIsNone(data)
        self.assertIn("Resolved run directory: " + str(real.resolve()), result.stderr)
        self.assertIn("prompt_build_manifest.json", result.stderr)


if __name__ == "__main__":
    unittest.main()
