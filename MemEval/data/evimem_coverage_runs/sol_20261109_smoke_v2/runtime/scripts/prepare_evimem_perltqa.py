#!/usr/bin/env python3
"""Prepare the pinned PerLTQA dialogue cohort and exposure audit without APIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agents_memory.evimem_perltqa_data import prepare_perltqa  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--minimum-characters", type=int, default=20)
    args = parser.parse_args(argv)
    manifest = prepare_perltqa(
        args.qa, args.memory, args.ledger, args.protocol, args.output,
        count=args.count, minimum_characters=args.minimum_characters,
    )
    print(json.dumps({
        "status": "prepared_offline", "output": str(args.output.resolve()),
        "input_count": manifest["input_count"], "group_count": manifest["group_count"],
        "character_count": manifest["selected_character_count"],
        "full_pool_candidates": manifest["full_pool_audit"]["audited_candidates"],
        "full_pool_excluded_exposure": manifest["full_pool_audit"]["excluded_any_exposure"],
        "freshness": manifest["freshness"],
        "freshness_gate_passed": manifest["freshness_gate_passed"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
