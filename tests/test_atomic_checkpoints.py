from __future__ import annotations

from contextlib import redirect_stderr
import errno
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.prompt_checkpoints import atomic_write_json, atomic_write_jsonl


class AtomicCheckpointWriteTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = [{"question_id": "q1", "answer": "已保存"}, {"question_id": "q2", "answer": "UNKNOWN"}]

    def writers(self):
        return (("json", atomic_write_json), ("jsonl", atomic_write_jsonl))

    def assert_saved(self, path, kind):
        text = path.read_text(encoding="utf-8")
        saved = json.loads(text) if kind == "json" else [json.loads(line) for line in text.splitlines()]
        self.assertEqual(saved, self.rows)
        self.assertEqual(list(path.parent.glob(f".{path.name}.*.tmp")), [])

    def test_missing_temporary_file_retries_with_fresh_file_and_preserves_old_target(self):
        original_replace = Path.replace
        for kind, writer in self.writers():
            with self.subTest(kind=kind):
                target = self.root / f"answers.{kind}"
                target.write_text("old complete data")
                attempts = []

                def replace(source, destination):
                    attempts.append(source)
                    self.assertEqual(target.read_text(), "old complete data")
                    if len(attempts) == 1:
                        source.unlink()
                    return original_replace(source, destination)

                with patch.object(Path, "replace", replace), \
                        patch("evaluation.prompt_checkpoints.time.sleep") as sleep, redirect_stderr(io.StringIO()):
                    writer(target, self.rows)
                self.assertEqual(len(attempts), 2)
                self.assertNotEqual(attempts[0], attempts[1])
                sleep.assert_called_once()
                self.assert_saved(target, kind)

    def test_parent_disappearing_before_temp_creation_is_recreated(self):
        original_tempfile = tempfile.NamedTemporaryFile
        for kind, writer in self.writers():
            with self.subTest(kind=kind):
                target = self.root / kind / "answers"
                calls = []

                def create_temp(*args, **kwargs):
                    calls.append(kwargs["dir"])
                    if len(calls) == 1:
                        target.parent.rmdir()
                    return original_tempfile(*args, **kwargs)

                with patch("evaluation.prompt_checkpoints.tempfile.NamedTemporaryFile", side_effect=create_temp), \
                        patch("evaluation.prompt_checkpoints.time.sleep"), redirect_stderr(io.StringIO()):
                    writer(target, self.rows)
                self.assertEqual(len(calls), 2)
                self.assert_saved(target, kind)

    def test_successful_rename_is_not_failed_by_stale_temporary_metadata(self):
        original_exists = Path.exists
        for kind, writer in self.writers():
            with self.subTest(kind=kind):
                target = self.root / f"answers.{kind}"

                def stale_exists(path):
                    return path.suffix == ".tmp" or original_exists(path)

                with patch.object(Path, "exists", stale_exists), \
                        patch.object(Path, "unlink", side_effect=FileNotFoundError("already renamed")) as unlink:
                    writer(target, self.rows)
                unlink.assert_not_called()
                self.assert_saved(target, kind)

    def test_permanent_missing_file_is_bounded_and_never_replaces_old_target(self):
        for kind, writer in self.writers():
            with self.subTest(kind=kind):
                target = self.root / f"answers.{kind}"
                target.write_text("old complete data")
                log = io.StringIO()
                with patch.object(Path, "replace", side_effect=FileNotFoundError(errno.ENOENT, "missing temp")) as replace, \
                        patch("evaluation.prompt_checkpoints.time.sleep") as sleep, redirect_stderr(log):
                    with self.assertRaises(FileNotFoundError):
                        writer(target, self.rows)
                self.assertEqual(replace.call_count, 3)
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual(target.read_text(), "old complete data")
                self.assertEqual(list(self.root.glob("*.tmp")), [])
                self.assertIn("stage=replace", log.getvalue())
                self.assertIn("attempts=3", log.getvalue())

    def test_cleanup_error_does_not_mask_disk_error_or_cause_retry(self):
        for kind, writer in self.writers():
            with self.subTest(kind=kind):
                target = self.root / f"answers.{kind}"
                target.write_text("old complete data")
                disk_error = OSError(errno.ENOSPC, "fixture disk full")
                with patch("evaluation.prompt_checkpoints.os.fsync", side_effect=disk_error), \
                        patch.object(Path, "unlink", side_effect=PermissionError(errno.EACCES, "fixture cleanup error")), \
                        patch("evaluation.prompt_checkpoints.time.sleep") as sleep, redirect_stderr(io.StringIO()):
                    with self.assertRaises(OSError) as failure:
                        writer(target, self.rows)
                self.assertIs(failure.exception, disk_error)
                self.assertEqual(target.read_text(), "old complete data")
                sleep.assert_not_called()

    def test_interrupt_is_propagated_without_retry_or_partial_commit(self):
        for kind, writer in self.writers():
            with self.subTest(kind=kind):
                target = self.root / f"answers.{kind}"
                target.write_text("old complete data")
                with patch("evaluation.prompt_checkpoints.os.fsync", side_effect=KeyboardInterrupt), \
                        patch("evaluation.prompt_checkpoints.time.sleep") as sleep:
                    with self.assertRaises(KeyboardInterrupt):
                        writer(target, self.rows)
                sleep.assert_not_called()
                self.assertEqual(target.read_text(), "old complete data")
                self.assertEqual(list(self.root.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
