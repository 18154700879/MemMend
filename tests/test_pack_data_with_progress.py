"""Small stdlib-only smoke tests for the portable archive launcher."""
from __future__ import annotations

import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from pack_data_with_progress import pack_directory


class PackDataWithProgressTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "data" / "longmemeval-v2"
        self.source.parent.mkdir()
        self.output = self.root / "data_full.tar.gz"
        self.progress = io.StringIO()

    def assert_no_partial(self):
        self.assertEqual(list(self.root.rglob("*.partial")), [])

    def test_follows_source_file_and_directory_symlinks_with_correct_archive_paths(self):
        target = self.root / "actual_dataset"
        (target / "real").mkdir(parents=True)
        first, second = b"alpha\n" * 100, bytes((0, 1, 255)) * 97
        (target / "alpha.txt").write_bytes(first)
        (target / "real" / "beta.bin").write_bytes(second)
        (target / "file-link.txt").symlink_to("alpha.txt")
        (target / "folder-link").symlink_to("real", target_is_directory=True)
        self.source.symlink_to("../actual_dataset", target_is_directory=True)

        result = pack_directory(self.source, self.output, stream=self.progress)
        prefix = "data/longmemeval-v2"
        expected = {prefix + "/alpha.txt": first, prefix + "/file-link.txt": first,
                    prefix + "/real/beta.bin": second, prefix + "/folder-link/beta.bin": second}
        with tarfile.open(self.output, "r:gz") as archive:
            members = archive.getmembers()
            self.assertEqual({member.name.rstrip("/") for member in members},
                             set(expected) | {prefix, prefix + "/real", prefix + "/folder-link"})
            self.assertTrue(all(not member.issym() for member in members))
            for name, content in expected.items():
                with self.subTest(member=name):
                    self.assertEqual(archive.extractfile(name).read(), content)
        self.assertEqual(result["file_count"], 4)
        self.assertEqual(result["total_bytes"], 2 * (len(first) + len(second)))
        self.assertEqual(result["output_bytes"], self.output.stat().st_size)
        self.assertGreater(result["output_bytes"], 0)
        self.assert_no_partial()

    def test_empty_file_and_directory_finish_zero_byte_progress(self):
        (self.source / "empty-directory").mkdir(parents=True)
        (self.source / "empty-file").write_bytes(b"")
        result = pack_directory(self.source, self.output, stream=self.progress)
        self.assertEqual(result["file_count"], 1)
        self.assertEqual(result["total_bytes"], 0)
        with tarfile.open(self.output, "r:gz") as archive:
            self.assertEqual(archive.extractfile("data/longmemeval-v2/empty-file").read(), b"")
            self.assertTrue(archive.getmember("data/longmemeval-v2/empty-directory").isdir())
        self.assertRegex(self.progress.getvalue(), r"100(?:\.0+)?%")
        self.assertNotRegex(self.progress.getvalue().lower(), r"\b(?:nan|inf)\b")
        self.assert_no_partial()

    def test_ancestor_symlink_cycle_is_rejected_without_output(self):
        (self.source / "child").mkdir(parents=True)
        (self.source / "child" / "loop").symlink_to(self.source, target_is_directory=True)
        with self.assertRaises((RuntimeError, OSError)):
            pack_directory(self.source, self.output, stream=self.progress)
        self.assertFalse(self.output.exists())
        self.assert_no_partial()

    def test_write_failure_preserves_existing_archive_and_removes_partial(self):
        self.source.mkdir()
        (self.source / "payload.txt").write_bytes(b"new data")
        previous = b"existing successful archive must stay untouched"
        self.output.write_bytes(previous)
        with patch.object(tarfile.TarFile, "addfile", side_effect=OSError("fixture write failure")):
            with self.assertRaisesRegex(OSError, "fixture write failure"):
                pack_directory(self.source, self.output, stream=self.progress)
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertEqual((self.source / "payload.txt").read_bytes(), b"new data")
        self.assert_no_partial()


if __name__ == "__main__":
    unittest.main()
