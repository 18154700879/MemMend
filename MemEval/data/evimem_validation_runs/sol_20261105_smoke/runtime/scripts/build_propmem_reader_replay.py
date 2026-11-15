#!/usr/bin/env python3
"""Validate historical A3-style navigation and export an answer-free replay file."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem import PropMemSystem, RawSessionSelection
from agents_memory.propmem_retrieval import A3_RAW_SESSIONS_ADJACENT_RETRIEVAL, A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL


def build_replay(source: list[dict], artifact: dict) -> dict:
    config = artifact["gateway_configuration"]
    if config["dataset_sha256"] != content_hash(source):
        raise ValueError("Historical navigation uses a different dataset")
    expected = A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.public_dict()
    actual = config["propmem_retrieval"]
    for key, value in expected.items():
        if key != "name" and actual.get(key) != value:
            raise ValueError(f"Navigation is not A3-compatible: {key}")
    systems = {}
    questions = {}
    for conv in source:
        system = PropMemSystem(retrieval_config=A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL,
                              use_propositions=False, use_clustering=False)
        system.ingest_conversation({"conversation": conv["conversation"]}, object(), "no-model-calls")
        systems[conv["sample_id"]] = system
        for ordinal, qa in enumerate(conv["qa"]):
            qid = f"{conv['sample_id']}:{ordinal}:{content_hash(qa)}"
            questions[qid] = (conv["sample_id"], qa["question"])
    replay = {}
    for row in artifact["results"]:
        qid = row["question_id"]
        if qid in replay or qid not in questions:
            raise ValueError("Duplicate or unknown historical question ID")
        sample_id, question = questions[qid]
        if row["sample_id"] != sample_id or row["question"] != question:
            raise ValueError("Historical question identity changed")
        system = systems[sample_id]
        metadata = row["answer_diagnostics"]
        selected_ids = metadata["selected_session_ids"]
        seeds = metadata["seed_session_ids"]
        context = metadata["context_session_ids"]
        if len(seeds) > 5 or len(set(selected_ids)) != len(selected_ids):
            raise ValueError("Invalid historical seed/selection cardinality")
        ordered = sorted(system.raw_sessions, key=lambda sid: system.raw_sessions[sid].session_index)
        # The current A3 text-v1 reader uses ordinal session indices. Ensure that
        # numeric versus ordinal radius-1 neighborhoods agree on this source.
        expanded = set()
        for seed in seeds:
            position = ordered.index(seed)
            expanded.update(ordered[max(0, position - 1):position + 2])
        if expanded != set(selected_ids) or set(seeds) & set(context) or set(seeds) | set(context) != expanded:
            raise ValueError("Historical evidence is not the A3 seed/radius union")
        selection = RawSessionSelection(
            seeds=tuple(system.raw_sessions[sid] for sid in seeds),
            context=tuple(system.raw_sessions[sid] for sid in context),
            selected=tuple(system.raw_sessions[sid] for sid in selected_ids),
            seed_ranks=(), context_parents=(),
        )
        reconstructed = system._serialize_configured_evidence(selection)
        if hashlib.sha256(reconstructed.encode()).hexdigest() != metadata["evidence_sha256"]:
            raise ValueError(f"Raw source cannot reproduce the historical evidence hash: {qid}")
        replay[qid] = {
            "sample_id": sample_id, "question": question,
            "selected_session_ids": [sid for sid in ordered if sid in expanded],
            "seed_session_ids": seeds,
            "historical_evidence_sha256": metadata["evidence_sha256"],
        }
    if replay.keys() != questions.keys():
        raise ValueError("Historical navigation does not cover the full source dataset")
    return {
        "schema_version": 1, "dataset_sha256": content_hash(source),
        "source_method": actual["name"], "navigation": expected,
        "scope": "Reader-only replay of A3-compatible seeds/radius from the A5 artifact. A3 text-v1 evidence is rebuilt from raw turns; historical answers and scores are excluded.",
        "questions": replay,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--navigation-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_replay(json.loads(args.source.read_text()), json.loads(args.navigation_artifact.read_text()))
    payload["navigation_artifact"] = str(args.navigation_artifact)
    payload["navigation_artifact_sha256"] = hashlib.sha256(args.navigation_artifact.read_bytes()).hexdigest()
    atomic_write_json(args.output, payload)
    print(f"Validated {len(payload['questions'])} source hashes and A3 neighborhoods; wrote {args.output}")


if __name__ == "__main__":
    main()
