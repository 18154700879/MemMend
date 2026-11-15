#!/usr/bin/env python3
"""Audit a frozen EviMem validation run without making model calls."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from agents_memory.checkpoint import atomic_write_json
from agents_memory.evimem_validation_analysis import analyze_run, render_markdown


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory with manifest.json and JSONL files")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Audit incomplete cells, labelling all outputs partial",
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=2000,
        metavar="N",
        help="Paired whole-group bootstrap draws (1–50000; default: 2000)",
    )
    parser.add_argument("--seed", type=int, default=20261104, help="Bootstrap seed")
    args = parser.parse_args(argv)
    try:
        report = analyze_run(
            args.run_dir,
            allow_partial=args.allow_partial,
            bootstrap_draws=args.bootstrap_draws,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report_path = args.run_dir / "report.json"
    markdown_path = args.run_dir / "RESULTS.md"
    atomic_write_json(report_path, report)
    _atomic_write_text(markdown_path, render_markdown(report))
    print(
        json.dumps(
            {
                "status": report["status"],
                "complete_rows": report["coverage"]["complete_rows"],
                "expected_rows": report["coverage"]["expected_rows"],
                "report": str(report_path.resolve()),
                "summary": str(markdown_path.resolve()),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
