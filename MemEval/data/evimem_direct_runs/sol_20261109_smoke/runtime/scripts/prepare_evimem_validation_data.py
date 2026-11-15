#!/usr/bin/env python3
"""Prepare separate inference/target files and a bound exposure audit, offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agents_memory.evimem_validation_data import (
    build_exposure_ledger,
    file_sha,
    prepare_records,
    write_bundle,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ledger_cmd = commands.add_parser("exposure-ledger")
    ledger_cmd.add_argument("--locomo", type=Path, required=True)
    ledger_cmd.add_argument("--mab-parquet", type=Path)
    ledger_cmd.add_argument("--v2-root", type=Path)
    ledger_cmd.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--mode",
        choices=["frozen-locomo", "raw-locomo", "longmemeval", "external-conversations"],
        required=True,
    )
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--source-run", type=Path)
    prepare.add_argument("--split", choices=["s", "m"])
    prepare.add_argument("--ledger", type=Path, required=True)
    prepare.add_argument("--protocol", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--provenance", type=Path)
    prepare.add_argument(
        "--first-use-declaration",
        type=Path,
        help="Named researcher's signed first-use assertions; never auto-generated",
    )
    args = parser.parse_args()
    if args.command == "exposure-ledger":
        result = build_exposure_ledger(args.locomo, args.mab_parquet, args.v2_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "sha256": file_sha(args.output),
                    "counts": result["counts"],
                }
            )
        )
        return
    ledger = json.loads(args.ledger.read_text())
    provenance = json.loads(args.provenance.read_text()) if args.provenance else None
    declaration = (
        json.loads(args.first_use_declaration.read_text()) if args.first_use_declaration else None
    )
    inputs, targets, manifest = prepare_records(
        args.source,
        args.mode,
        ledger=ledger,
        protocol_sha256=file_sha(args.protocol),
        run_dir=args.source_run,
        split=args.split,
        source_provenance=provenance,
        first_use_declaration=declaration,
    )
    manifest["exposure_ledger_file_sha256"] = file_sha(args.ledger)
    write_bundle(args.output, inputs, targets, manifest)
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in [
                    "input_count",
                    "source_question_count",
                    "excluded_count",
                    "freshness",
                    "freshness_gate_passed",
                    "overlap_counts",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
