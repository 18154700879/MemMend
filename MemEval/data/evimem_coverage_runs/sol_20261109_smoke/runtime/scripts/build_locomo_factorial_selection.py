#!/usr/bin/env python3
"""Build a deterministic category-balanced LoCoMo selection."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--per-category", type=int, required=True)
    parser.add_argument("--salt", default="propmem-a5-v1")
    parser.add_argument("--exclude-manifest", type=Path, default=None)
    return parser.parse_args()


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_conversations(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    conversations = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(item, dict) for item in conversations):
        raise ValueError("LoCoMo input must contain conversation objects")
    return conversations


def main() -> None:
    args = parse_args()
    if args.per_category < 1:
        raise ValueError("--per-category must be positive")
    conversations = load_conversations(args.input)
    excluded = set()
    if args.exclude_manifest:
        prior = json.loads(args.exclude_manifest.read_text(encoding="utf-8"))
        excluded = {item["source_id"] for item in prior.get("selected", [])}

    candidates = defaultdict(list)
    for conversation_index, conversation in enumerate(conversations):
        sample_id = str(conversation.get("sample_id", conversation_index))
        for question_ordinal, qa in enumerate(conversation.get("qa", [])):
            source_id = f"{sample_id}:{question_ordinal}:{canonical_hash(qa)}"
            if source_id in excluded:
                continue
            category = str(qa.get("category", "unknown"))
            rank_hash = canonical_hash(
                {
                    "salt": args.salt,
                    "source_id": source_id,
                    "question": qa.get("question", ""),
                }
            )
            candidates[category].append(
                (rank_hash, conversation_index, question_ordinal, source_id)
            )

    selected = []
    for category, rows in sorted(candidates.items()):
        if len(rows) < args.per_category:
            raise ValueError(
                f"Category {category!r} has {len(rows)} eligible rows; "
                f"need {args.per_category}"
            )
        ranked = sorted(rows)
        chosen = []
        seen_conversations = set()
        for row in ranked:
            conversation_index = row[1]
            if conversation_index in seen_conversations:
                continue
            chosen.append(row)
            seen_conversations.add(conversation_index)
            if len(chosen) == args.per_category:
                break
        if len(chosen) < args.per_category:
            chosen_ids = {row[3] for row in chosen}
            chosen.extend(
                row
                for row in ranked
                if row[3] not in chosen_ids
            )
            chosen = chosen[: args.per_category]
        selected.extend((category, *row) for row in chosen)

    selected_coordinates = {(row[2], row[3]) for row in selected}
    output = []
    for conversation_index, conversation in enumerate(conversations):
        copied = copy.deepcopy(conversation)
        copied["qa"] = [
            qa
            for question_ordinal, qa in enumerate(conversation.get("qa", []))
            if (conversation_index, question_ordinal) in selected_coordinates
        ]
        if copied["qa"]:
            output.append(copied)

    manifest_rows = [
        {
            "category": category,
            "rank_hash": rank_hash,
            "conversation_index": conversation_index,
            "question_ordinal": question_ordinal,
            "source_id": source_id,
        }
        for category, rank_hash, conversation_index, question_ordinal, source_id in sorted(
            selected, key=lambda row: (row[2], row[3])
        )
    ]
    manifest = {
        "schema_version": 1,
        "source": str(args.input),
        "source_sha256": canonical_hash(conversations),
        "salt": args.salt,
        "per_category": args.per_category,
        "excluded_manifest": str(args.exclude_manifest) if args.exclude_manifest else None,
        "selection_sha256": canonical_hash(manifest_rows),
        "selected": manifest_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Selected {len(manifest_rows)} questions across {len(candidates)} categories; "
        f"selection_sha256={manifest['selection_sha256']}"
    )


if __name__ == "__main__":
    main()
