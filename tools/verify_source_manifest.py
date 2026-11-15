#!/usr/bin/env python3
"""Verify every byte-preserved research source in this release (no model calls)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    seen = set()
    failures = []
    for entry in manifest["files"]:
        name = entry["exported_path"]
        path = root / name
        if name in seen or not path.resolve().is_relative_to(root) or path.is_symlink():
            failures.append({"path": name, "error": "invalid_or_duplicate_path"})
            continue
        seen.add(name)
        if not path.is_file():
            failures.append({"path": name, "error": "missing"})
            continue
        data = path.read_bytes()
        if len(data) != entry["size_bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            failures.append({"path": name, "error": "content_changed"})
    if len(seen) != manifest["files_exported"]:
        failures.append({"error": "file_count_mismatch"})
    print(json.dumps({"verified_files": len(seen), "failures": failures}, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
