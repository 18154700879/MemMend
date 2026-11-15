#!/usr/bin/env python3
"""Unified benchmark runner for memory systems.

Supports multiple benchmarks (LoCoMo, LongMemEval) and any combination of
memory systems with configurable LLM model and optional judge evaluation.

Usage:
    # LoCoMo (default benchmark), single system, 1 conversation
    uv run python scripts/run_full_benchmark.py --systems propmem --num-samples 1 --skip-judge

    # All systems on LoCoMo, gpt-4.1-mini
    uv run python scripts/run_full_benchmark.py \
        --systems all --num-samples 10 --llm-model gpt-4.1-mini --skip-judge

    # LongMemEval oracle split (cheapest), 1 question
    uv run python scripts/run_full_benchmark.py \
        --benchmark longmemeval --split oracle --systems fullcontext --num-samples 1 --skip-judge

    # LongMemEval S split (115k tokens/question)
    uv run python scripts/run_full_benchmark.py \
        --benchmark longmemeval --split s --systems fullcontext --num-samples 1 --skip-judge
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Mapping

import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

from agents_memory.benchmarks import BENCHMARKS
from agents_memory.checkpoint import (
    SCHEMA_VERSION,
    CheckpointPersistenceError,
    atomic_write_json,
    content_hash,
    conversation_path,
    conversation_payload,
    read_json,
    validate_conversation_checkpoint,
    validate_manifest,
    validate_run_id,
)
from agents_memory.gateway import (
    configuration_fingerprint,
    redact_credentials,
    resolve_role_config,
)
from agents_memory.locomo import CATEGORY_NAMES as _DEFAULT_CATEGORIES
from agents_memory.propmem_profiles import (
    PropMemProfile,
    is_published_compatible,
    resolve_propmem_profile,
)
from agents_memory.propmem_retrieval import resolve_propmem_retrieval
from agents_memory.systems import SYSTEMS
from agents_memory.token_tracker import get_stats, get_stats_by_model
from agents_memory.token_tracker import reset as reset_tracker
from agents_memory.token_tracker import restore as restore_tracker
from agents_memory.token_tracker import set_observer as set_token_observer
from agents_memory.token_tracker import snapshot as token_snapshot
from agents_memory.token_tracker import start as start_tracking

DATA_DIR = Path(__file__).parent.parent / "data"

# Ensure unbuffered output
sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified benchmark runner for memory systems"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="locomo",
        choices=list(BENCHMARKS.keys()),
        help=f"Benchmark to run (default: locomo). Available: {', '.join(BENCHMARKS)}",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Benchmark-specific split (e.g., oracle/s/m for longmemeval)",
    )
    parser.add_argument(
        "--systems",
        type=str,
        default="all",
        help="Comma-separated system names or 'all' (default: all)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of conversations to evaluate (default: 10)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="LLM model to use (default: from LLM_MODEL env or gpt-4.1)",
    )
    parser.add_argument("--extraction-model", type=str, default=None)
    parser.add_argument("--reader-model", type=str, default=None)
    parser.add_argument("--embedding-model", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--run-label", type=str, default=None)
    parser.add_argument(
        "--propmem-retrieval",
        choices=(
            "weighted",
            "a1_rrf",
            "a2_raw_sessions",
            "a3_raw_sessions_adjacent",
            "a4_raw_sessions_budgeted",
            "a5_metadata_only",
            "a5_policy_only",
            "a5_exact_source_query_guided",
            "a6_a3_draft_verify",
        ),
        default=None,
        help="PropMem retrieval fusion (default: PROPMEM_RETRIEVAL or weighted)",
    )
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument("--run-id", type=str, default=None)
    checkpoint_group.add_argument("--resume", type=str, default=None, metavar="RUN_ID")
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip LLM-as-judge evaluation (F1 only)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: data/)",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default=None,
        help="Custom data file in LoCoMo format (default: use benchmark registry)",
    )
    return parser.parse_args()


def _retrieval_run_tag(retrieval_name: str | None) -> str:
    return {
        "a1_rrf": "_a1-rrf",
        "a2_raw_sessions": "_a2-raw-sessions",
        "a3_raw_sessions_adjacent": "_a3-raw-sessions-adjacent",
        "a4_raw_sessions_budgeted": "_a4-raw-sessions-budgeted",
        "a5_metadata_only": "_a5-metadata-only",
        "a5_policy_only": "_a5-policy-only",
        "a5_exact_source_query_guided": "_a5-exact-source-query-guided",
        "a6_a3_draft_verify": "_a6-a3-draft-verify",
    }.get(retrieval_name, "")


def _judge_summary(rows: list[dict]) -> dict:
    dimensions = ("judge_relevant", "judge_complete", "judge_accurate")
    judged = [
        row
        for row in rows
        if row.get("judge_status") == "ok"
        and all(row.get(key) in (0, 1) for key in dimensions)
    ]
    total = len(rows)
    successful = len(judged)
    sums = {key: sum(row[key] for row in judged) for key in dimensions}
    if successful:
        successful_only = {
            "relevance": sums["judge_relevant"] / successful,
            "completeness": sums["judge_complete"] / successful,
            "accuracy": sums["judge_accurate"] / successful,
            "mean": sum(sums.values()) / (successful * len(dimensions)),
            "completeness_accuracy_joint": sum(
                row["judge_complete"] and row["judge_accurate"] for row in judged
            )
            / successful,
        }
    else:
        successful_only = {
            "relevance": None,
            "completeness": None,
            "accuracy": None,
            "mean": None,
            "completeness_accuracy_joint": None,
        }
    failure_as_zero = {
        "relevance": sums["judge_relevant"] / total if total else None,
        "completeness": sums["judge_complete"] / total if total else None,
        "accuracy": sums["judge_accurate"] / total if total else None,
        "mean": sum(sums.values()) / (total * len(dimensions)) if total else None,
        "completeness_accuracy_joint": (
            sum(row["judge_complete"] and row["judge_accurate"] for row in judged)
            / total
            if total
            else None
        ),
    }
    return {
        "n_questions": total,
        "n_judged": successful,
        "n_missing_or_failed": total - successful,
        "coverage": successful / total if total else None,
        "successful_only": successful_only,
        "failure_as_zero": failure_as_zero,
    }


def _compute_summary(all_results: list[dict]) -> dict:
    """Compute mean +/- std F1 overall and by category.

    Also computes LongMemEval binary accuracy when ``longmemeval_correct``
    is present in result rows.
    """
    if not all_results:
        return {}

    failed_results = [row for row in all_results if row.get("f1") is None]
    scored_results = [row for row in all_results if row.get("f1") is not None]
    if not scored_results:
        return {
            "n_questions": len(all_results),
            "n_scored": 0,
            "n_failed": len(failed_results),
            "status": "failed",
        }

    # Group by conversation for per-conversation F1
    by_conv: dict[str, list[float]] = {}
    by_category: dict[str, list[float]] = {}
    # LongMemEval accuracy (if present)
    by_category_acc: dict[str, list[int]] = {}
    has_lme_acc = "longmemeval_correct" in scored_results[0]

    for r in scored_results:
        sid = r["sample_id"]
        by_conv.setdefault(sid, []).append(r["f1"])
        cat_name = r.get("category_name", "Unknown")
        by_category.setdefault(cat_name, []).append(r["f1"])
        if has_lme_acc:
            by_category_acc.setdefault(cat_name, []).append(
                r.get("longmemeval_correct", 0)
            )

    # Per-conversation F1
    conv_f1s = {sid: np.mean(scores) for sid, scores in by_conv.items()}
    overall_f1s = list(conv_f1s.values())

    summary = {
        "overall_f1_mean": float(np.mean(overall_f1s)),
        "overall_f1_std": float(np.std(overall_f1s)),
        "n_conversations": len(conv_f1s),
        "n_questions": len(all_results),
        "n_scored": len(scored_results),
        "n_failed": len(failed_results),
        "status": "partial" if failed_results else "complete",
        "per_conversation": {
            sid: {"f1": float(f1), "n_questions": len(by_conv[sid])}
            for sid, f1 in conv_f1s.items()
        },
        "by_category": {},
    }
    if any("judge_status" in row for row in all_results):
        summary["judge"] = _judge_summary(all_results)

    # LongMemEval overall accuracy
    if has_lme_acc:
        all_correct = [r.get("longmemeval_correct", 0) for r in scored_results]
        summary["longmemeval_accuracy"] = float(np.mean(all_correct))
        # Task-averaged accuracy (mean of per-category means)
        cat_accs = [
            float(np.mean(v)) for v in by_category_acc.values()
        ]
        summary["longmemeval_task_avg_accuracy"] = float(np.mean(cat_accs))

    for cat_name, scores in sorted(by_category.items()):
        cat_entry = {
            "f1_mean": float(np.mean(scores)),
            "f1_std": float(np.std(scores)),
            "n": len(scores),
        }
        if has_lme_acc and cat_name in by_category_acc:
            cat_entry["accuracy"] = float(
                np.mean(by_category_acc[cat_name])
            )
        category_rows = [
            row for row in all_results if row.get("category_name", "Unknown") == cat_name
        ]
        if any("judge_status" in row for row in category_rows):
            cat_entry["judge"] = _judge_summary(category_rows)
        summary["by_category"][cat_name] = cat_entry

    return summary


def _annotate_questions(conversations: list[dict]) -> list[dict]:
    """Attach deterministic IDs without mutating benchmark data."""
    annotated = copy.deepcopy(conversations)
    sample_ids = set()
    question_ids = set()
    for conversation in annotated:
        sample_id = str(conversation.get("sample_id", "unknown"))
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
        for ordinal, qa in enumerate(conversation.get("qa", [])):
            question_id = f"{sample_id}:{ordinal}:{content_hash(qa)}"
            if question_id in question_ids:
                raise ValueError(f"Duplicate question_id: {question_id}")
            question_ids.add(question_id)
            qa["question_id"] = question_id
    return annotated


def _limit_questions(conversations: list[dict], maximum: int | None) -> list[dict]:
    if maximum is None:
        return conversations
    if maximum < 1:
        raise ValueError("--max-questions must be positive")
    remaining = maximum
    limited = []
    for conversation in conversations:
        if remaining == 0:
            break
        copied = copy.deepcopy(conversation)
        copied["qa"] = copied.get("qa", [])[:remaining]
        if copied["qa"]:
            limited.append(copied)
            remaining -= len(copied["qa"])
    return limited


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", value.replace(".", ""))
    return slug.strip("-_")


def _validate_profile_model_args(
    args: argparse.Namespace,
    profile: PropMemProfile | None,
    environ: Mapping[str, str] = os.environ,
) -> None:
    if profile is None:
        return
    expected = {
        "extraction_model": profile.extraction_model,
        "reader_model": profile.reader_model,
        "embedding_model": profile.embedding_model,
        "judge_model": profile.judge_model,
    }
    conflicts = []
    env_names = {
        "extraction_model": "RETRIEVAL_AGENT_MODEL",
        "reader_model": "READER_MODEL",
        "embedding_model": "EMBEDDING_MODEL",
        "judge_model": "EVALUATOR_MODEL",
    }
    for field, value in expected.items():
        supplied = getattr(args, field)
        if supplied is not None and supplied != value:
            conflicts.append(
                f"--{field.replace('_', '-')}={supplied!r} "
                f"(profile: {value!r})"
            )
        env_value = environ.get(env_names[field])
        if env_value is not None and env_value != value:
            conflicts.append(
                f"{env_names[field]}={env_value!r} (profile: {value!r})"
            )
    if args.llm_model is not None and args.llm_model != profile.extraction_model:
        conflicts.append(
            f"--llm-model={args.llm_model!r} (profile extraction: "
            f"{profile.extraction_model!r})"
        )
    if conflicts:
        raise ValueError(
            f"PROPMEM_PROFILE={profile.name!r} conflicts with model arguments: "
            + ", ".join(conflicts)
        )


def _source_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent.parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> None:
    args = parse_args()
    load_dotenv()
    start_tracking()

    # Resolve system list before profile/model selection.
    if args.systems.lower() == "all":
        system_names = list(SYSTEMS.keys())
    else:
        system_names = [s.strip() for s in args.systems.split(",")]
        unknown = [s for s in system_names if s not in SYSTEMS]
        if unknown:
            print(f"Error: Unknown systems: {unknown}")
            print(f"Available: {list(SYSTEMS.keys())}")
            return

    if args.propmem_retrieval is not None and "propmem" not in system_names:
        raise ValueError("--propmem-retrieval requires the propmem system")
    profile = resolve_propmem_profile() if "propmem" in system_names else None
    retrieval_config = (
        resolve_propmem_retrieval(args.propmem_retrieval)
        if "propmem" in system_names
        else None
    )
    _validate_profile_model_args(args, profile)
    if profile:
        os.environ["PROPMEM_PROFILE"] = profile.name
    if retrieval_config:
        os.environ["PROPMEM_RETRIEVAL"] = retrieval_config.name
    llm_model = args.llm_model or os.environ.get("LLM_MODEL", "gpt-4.1")
    if profile is None:
        extraction_model = args.extraction_model or os.environ.get(
            "RETRIEVAL_AGENT_MODEL", llm_model
        )
        reader_model = args.reader_model or os.environ.get(
            "READER_MODEL", extraction_model
        )
        embedding_model = args.embedding_model or os.environ.get(
            "EMBEDDING_MODEL",
            os.environ.get("LME_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
        judge_model = args.judge_model or os.environ.get(
            "EVALUATOR_MODEL", os.environ.get("JUDGE_MODEL", "gpt-5.2")
        )
    else:
        extraction_model = profile.extraction_model
        reader_model = profile.reader_model
        embedding_model = profile.embedding_model
        judge_model = profile.judge_model
    os.environ["RETRIEVAL_AGENT_MODEL"] = extraction_model
    os.environ["READER_MODEL"] = reader_model
    os.environ["EMBEDDING_MODEL"] = embedding_model
    os.environ["EVALUATOR_MODEL"] = judge_model
    run_judge = not args.skip_judge
    output_dir = Path(args.output_dir) if args.output_dir else DATA_DIR

    # Resolve benchmark
    benchmark_key = args.benchmark
    bench = BENCHMARKS[benchmark_key]
    bench_name = bench["name"]
    category_names = bench.get("category_names", _DEFAULT_CATEGORIES)
    judge_fn = bench.get("judge_fn", None)

    # Load data
    if args.data_file:
        print(f"Loading custom data from {args.data_file}")
        with open(args.data_file) as f:
            data = json.load(f)
        conversations = data if isinstance(data, list) else [data]
        conversations = conversations[: args.num_samples]
    else:
        conversations = bench["download"](
            split=args.split, num_samples=args.num_samples
        )
    dataset_sha256 = content_hash(conversations)
    conversations = _annotate_questions(conversations)
    conversations = _limit_questions(conversations, args.max_questions)
    output_dir.mkdir(parents=True, exist_ok=True)

    role_configs = {}
    if "propmem" in system_names:
        role_specs = (
            (
                "extraction", extraction_model, "RETRIEVAL_AGENT_BASE_URL",
                "RETRIEVAL_AGENT_API_KEYS", "RETRIEVAL_AGENT_API_KEY",
                os.environ.get("OPENAI_BASE_URL"),
            ),
            (
                "reader", reader_model, "READER_BASE_URL",
                "READER_API_KEYS", "READER_API_KEY",
                os.environ.get("GATEWAY_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            ),
            (
                "embedding", embedding_model, "EMBEDDING_BASE_URL",
                "EMBEDDING_API_KEYS", "EMBEDDING_API_KEY",
                os.environ.get("LME_EMBEDDING_BASE_URL")
                or os.environ.get("GATEWAY_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL"),
            ),
        )
        if run_judge:
            role_specs += ((
                "evaluator", judge_model, "EVALUATOR_BASE_URL",
                "EVALUATOR_API_KEYS", "EVALUATOR_API_KEY",
                os.environ.get("GATEWAY_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            ),)
        for role, model, base_env, keys_env, single_env, default_url in role_specs:
            config = resolve_role_config(
                role,
                model=model,
                base_url_env=base_env,
                keys_env=keys_env,
                single_env=single_env,
                default_base_url=default_url,
            )
            role_configs[role] = config.public_dict()

    runtime_config = {
        "reader_concurrency": (
            profile.answer_concurrency
            if profile
            else int(os.environ.get("READER_CONCURRENCY", "10"))
        ),
        "reader_max_tokens": (
            profile.answer.max_output_tokens
            if profile
            else int(os.environ.get("READER_MAX_TOKENS", "16384"))
        ),
        "judge_concurrency": profile.judge_concurrency if profile else 1,
        "embedding_batch_size": int(os.environ.get("EMBEDDING_BATCH_SIZE", "32")),
        "embedding_parse_retries": int(
            os.environ.get("EMBEDDING_PARSE_RETRIES", "2")
        ),
        "judge_max_output_tokens": (
            None if profile and is_published_compatible(profile.name) else 512
        ),
    }
    public_config = {
        "mode": "separate_reader" if reader_model != extraction_model else "shared_model",
        "source_revision": _source_revision(),
        "benchmark": benchmark_key,
        "split": args.split,
        "dataset_sha256": dataset_sha256,
        "requested_num_samples": args.num_samples,
        "effective_num_samples": len(conversations),
        "systems": system_names,
        "run_judge": run_judge,
        "roles": role_configs,
        "runtime": runtime_config,
        "propmem_profile": profile.public_dict() if profile else None,
        "propmem_retrieval": (
            retrieval_config.public_dict() if retrieval_config else None
        ),
        "max_questions": args.max_questions,
        "selection_sha256": content_hash(
            [
                {
                    "sample_id": conv.get("sample_id", "unknown"),
                    "question_ids": [
                        qa["question_id"] for qa in conv.get("qa", [])
                    ],
                }
                for conv in conversations
            ]
        ),
    }
    public_config["fingerprint"] = configuration_fingerprint(public_config)

    print("=" * 70)
    print("Full Benchmark Runner")
    print("=" * 70)
    print(
        f"  Benchmark: {bench_name}"
        + (f" (split={args.split})" if args.split else "")
    )
    print(f"  Systems: {', '.join(system_names)}")
    if profile:
        print(f"  PropMem profile: {profile.name}")
    if retrieval_config:
        print(f"  PropMem retrieval: {retrieval_config.name}")
    print(f"  Extraction: {extraction_model}")
    print(f"  Reader: {reader_model}")
    print(f"  Embedding: {embedding_model}")
    print(f"  Judge: {'enabled (' + judge_model + ')' if run_judge else 'disabled'}")
    print(f"  Conversations: {len(conversations)}")
    print(f"  Output: {output_dir}")
    print("=" * 70)

    # Build unique run tag: benchmark_model_timestamp (never overwrites)
    model_tag = _slug(extraction_model)
    bench_tag = benchmark_key
    if args.split:
        bench_tag = f"{benchmark_key}_{args.split}"
    if args.data_file:
        bench_tag = Path(args.data_file).stem.replace(".", "")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    reader_tag = _slug(reader_model)
    label_tag = f"_{_slug(args.run_label)}" if args.run_label else ""
    retrieval_tag = _retrieval_run_tag(
        retrieval_config.name if retrieval_config else None
    )
    if profile:
        embedding_tag = _slug(embedding_model)
        run_tag = (
            f"{bench_tag}_{profile.name}_{model_tag}_{reader_tag}_{embedding_tag}"
            f"{retrieval_tag}{label_tag}_{ts}"
        )
    else:
        run_tag = (
            f"{bench_tag}_{model_tag}_{reader_tag}{retrieval_tag}{label_tag}_{ts}"
        )

    ordered_samples = [
        {
            "sample_id": str(conv.get("sample_id", "unknown")),
            "conversation_ordinal": ordinal,
            "question_ids": [qa["question_id"] for qa in conv.get("qa", [])],
        }
        for ordinal, conv in enumerate(conversations)
    ]
    identity = {
        "benchmark_key": benchmark_key,
        "benchmark_name": bench_name,
        "split": args.split,
        "dataset_sha256": dataset_sha256,
        "requested_num_samples": args.num_samples,
        "effective_num_samples": len(conversations),
        "max_questions": args.max_questions,
        "systems": system_names,
        "run_judge": run_judge,
        "ordered_samples": ordered_samples,
        "selection_sha256": content_hash(ordered_samples),
        "configuration_fingerprint": public_config["fingerprint"],
        "source_revision": public_config["source_revision"],
    }
    run_id = validate_run_id(args.resume or args.run_id or run_tag)
    checkpoint_dir = output_dir / ".checkpoints" / run_id
    manifest_path = checkpoint_dir / "manifest.json"
    tokens_path = checkpoint_dir / "tokens.json"
    if args.resume:
        if not checkpoint_dir.is_dir():
            raise ValueError(f"Checkpoint run does not exist: {run_id}")
        manifest = read_json(manifest_path)
        validate_manifest(manifest, identity)
        run_tag = manifest["run_tag"]
        restore_tracker(read_json(tokens_path))
    else:
        if checkpoint_dir.exists():
            raise ValueError(f"Checkpoint run already exists: {run_id}")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "run_tag": run_tag,
            "status": "running",
            "created_at": datetime.now().isoformat(),
            "completed_at": None,
            "identity": identity,
            "public_configuration": public_config,
            "outputs": {
                "summary": f"benchmark_summary_{run_tag}.json",
                "systems": {
                    name: f"{name}_{run_tag}_results.json" for name in system_names
                },
            },
        }
        atomic_write_json(manifest_path, manifest)
        reset_tracker()
        atomic_write_json(tokens_path, token_snapshot())

    token_write_lock = threading.Lock()

    def persist_tokens(_snapshot: dict) -> None:
        with token_write_lock:
            atomic_write_json(tokens_path, token_snapshot())

    set_token_observer(persist_tokens)
    print(f"  Run ID: {run_id}")
    all_summaries = {}

    for sys_name in system_names:
        sys_info = SYSTEMS[sys_name]
        run_fn = sys_info["fn"]

        print(f"\n{'='*60}")
        print(f"  SYSTEM: {sys_name} ({sys_info['architecture']})")
        print(f"{'='*60}")

        all_results = []

        for conv_ordinal, conv in enumerate(tqdm(conversations, desc=sys_name)):
            sample_id = str(conv.get("sample_id", "unknown"))
            expected_ids = [qa["question_id"] for qa in conv.get("qa", [])]
            checkpoint_path = conversation_path(
                checkpoint_dir, sys_name, conv_ordinal, sample_id
            )
            completed_rows = []
            if checkpoint_path.exists():
                completed_rows = validate_conversation_checkpoint(
                    read_json(checkpoint_path),
                    system=sys_name,
                    sample_id=sample_id,
                    ordinal=conv_ordinal,
                    expected_question_ids=expected_ids,
                )
            rows_by_id = {row["question_id"]: row for row in completed_rows}
            pending_qa = [
                qa for qa in conv.get("qa", []) if qa["question_id"] not in rows_by_id
            ]
            all_results.extend(completed_rows)
            if not pending_qa:
                print(f"\n  [{sys_name}] Conv {sample_id}: checkpoint complete")
                continue

            pending_conv = copy.deepcopy(conv)
            pending_conv["qa"] = pending_qa
            print(
                f"\n  [{sys_name}] Conv {sample_id}: {len(pending_qa)}/"
                f"{len(expected_ids)} QA pending"
            )

            def checkpoint_row(row: dict) -> None:
                question_id = row.get("question_id")
                if question_id not in expected_ids:
                    raise ValueError("Adapter returned an unexpected question ID")
                rows_by_id[question_id] = row
                ordered_rows = [
                    rows_by_id[qid] for qid in expected_ids if qid in rows_by_id
                ]
                try:
                    atomic_write_json(
                        checkpoint_path,
                        conversation_payload(
                            system=sys_name,
                            sample_id=sample_id,
                            ordinal=conv_ordinal,
                            expected_question_ids=expected_ids,
                            rows=ordered_rows,
                        ),
                    )
                except Exception as err:
                    raise CheckpointPersistenceError(
                        f"Failed to persist checkpoint for {question_id}: {err}"
                    ) from err

            try:
                adapter_model = extraction_model if sys_name == "propmem" else llm_model
                kwargs = {
                    "category_names": category_names,
                    "judge_fn": judge_fn,
                }
                if sys_name == "propmem":
                    kwargs["on_result"] = checkpoint_row
                    kwargs["retrieval_config"] = retrieval_config
                results = run_fn(pending_conv, adapter_model, run_judge, **kwargs)
                if sys_name != "propmem":
                    for row in results:
                        checkpoint_row(row)
            except CheckpointPersistenceError:
                raise
            except Exception as err:
                error = redact_credentials(str(err))
                print(f"  ERROR on conv {sample_id}: {error}")
                for qa in pending_qa:
                    if qa["question_id"] in rows_by_id:
                        continue
                    checkpoint_row(
                        {
                            "sample_id": sample_id,
                            "question_id": qa["question_id"],
                            "question": qa.get("question", ""),
                            "ground_truth": qa.get("answer", ""),
                            "predicted": None,
                            "category": qa.get("category", 0),
                            "category_name": category_names.get(
                                qa.get("category", 0), str(qa.get("category", 0))
                            ),
                            "f1": None,
                            "answer_status": "error",
                            "answer_error": error,
                        }
                    )

            ordered_rows = [rows_by_id[qid] for qid in expected_ids]
            all_results = [
                row for row in all_results if row.get("sample_id") != sample_id
            ]
            all_results.extend(ordered_rows)
            scored_f1 = [r["f1"] for r in all_results if r.get("f1") is not None]
            if scored_f1:
                print(
                    f"  Running F1: {np.mean(scored_f1):.3f} "
                    f"({len(scored_f1)}/{len(all_results)} questions scored)"
                )

        if not all_results:
            print(f"  No results for {sys_name}, skipping")
            continue

        # Compute summary
        summary = _compute_summary(all_results)
        stats = get_stats()
        model_stats = get_stats_by_model()

        if summary.get("status") == "failed":
            print(f"\n  {sys_name}: all {summary['n_failed']} questions failed")
            failed_payload = {
                "system": sys_name,
                "benchmark": bench_name,
                "split": args.split,
                "llm_model": llm_model,
                "timestamp": datetime.now().isoformat(),
                "gateway_configuration": public_config,
                "summary": summary,
                "token_usage": stats,
                "token_breakdown": model_stats,
                "results": all_results,
            }
            out_path = output_dir / f"{sys_name}_{run_tag}_results.json"
            atomic_write_json(out_path, failed_payload)
            print(f"    Failure details saved: {out_path}")
            all_summaries[sys_name] = {
                "overall_f1_mean": 0.0,
                "overall_f1_std": 0.0,
                "n_questions": summary["n_questions"],
                "n_scored": 0,
                "n_failed": summary["n_failed"],
                "status": "failed",
                "n_conversations": 0,
                "by_category": {},
                "propmem_retrieval": (
                    retrieval_config.public_dict() if sys_name == "propmem" else None
                ),
                "token_usage": stats,
                "token_breakdown": model_stats,
            }
            continue

        # Print results
        print(f"\n  {sys_name} Results:")
        mean, std = summary["overall_f1_mean"], summary["overall_f1_std"]
        print(f"    Overall F1: {mean:.3f} +/- {std:.3f}")
        if "judge" in summary:
            judge = summary["judge"]
            successful = judge["successful_only"]
            fixed = judge["failure_as_zero"]
            print(
                "    Judge: "
                f"R={successful['relevance']:.3f} "
                f"C={successful['completeness']:.3f} "
                f"A={successful['accuracy']:.3f} "
                f"Mean={successful['mean']:.3f}; "
                f"fixed-denominator={fixed['mean']:.3f} "
                f"({judge['n_judged']}/{judge['n_questions']})"
            )
        if "longmemeval_accuracy" in summary:
            print(
                f"    LongMemEval Accuracy: "
                f"{summary['longmemeval_accuracy']:.3f} "
                f"(task-avg: {summary['longmemeval_task_avg_accuracy']:.3f})"
            )
        print(
            f"    Questions: {summary['n_scored']}/{summary['n_questions']} scored"
            + (f"; {summary['n_failed']} failed" if summary["n_failed"] else "")
        )
        for cat, cs in summary.get("by_category", {}).items():
            acc_str = f"  Acc={cs['accuracy']:.3f}" if "accuracy" in cs else ""
            print(
                f"    {cat:28}: F1={cs['f1_mean']:.3f} "
                f"+/- {cs['f1_std']:.3f}{acc_str} (N={cs['n']})"
            )
        print(
            f"    Tokens: {stats['total_tokens']} ({stats['calls']} calls)"
        )

        # Save per-system results
        payload = {
            "system": sys_name,
            "benchmark": bench_name,
            "split": args.split,
            "llm_model": llm_model,
            "timestamp": datetime.now().isoformat(),
            "gateway_configuration": public_config,
            "config": {
                "architecture": sys_info["architecture"],
                "infrastructure": sys_info["infrastructure"],
                "llm_model": llm_model,
                "propmem_profile": profile.name if profile else None,
                "profile_config": profile.public_dict() if profile else None,
                "propmem_retrieval": (
                    retrieval_config.public_dict() if sys_name == "propmem" else None
                ),
                "extraction_model": extraction_model,
                "reader_model": reader_model,
                "embedding_model": embedding_model,
                "judge_model": judge_model if run_judge else None,
            },
            "summary": summary,
            "token_usage": stats,
            "token_breakdown": model_stats,
            "results": all_results,
        }

        out_path = output_dir / f"{sys_name}_{run_tag}_results.json"
        atomic_write_json(out_path, payload)
        print(f"    Saved: {out_path}")

        sys_summary = {
            "overall_f1_mean": summary["overall_f1_mean"],
            "overall_f1_std": summary["overall_f1_std"],
            "n_questions": summary["n_questions"],
            "n_scored": summary["n_scored"],
            "n_failed": summary["n_failed"],
            "status": summary["status"],
            "n_conversations": summary["n_conversations"],
            "by_category": summary.get("by_category", {}),
            "judge": summary.get("judge"),
            "propmem_retrieval": (
                retrieval_config.public_dict() if sys_name == "propmem" else None
            ),
            "token_usage": stats,
            "token_breakdown": model_stats,
        }
        if "longmemeval_accuracy" in summary:
            sys_summary["longmemeval_accuracy"] = summary["longmemeval_accuracy"]
            sys_summary["longmemeval_task_avg_accuracy"] = summary[
                "longmemeval_task_avg_accuracy"
            ]
        all_summaries[sys_name] = sys_summary

    # Save aggregate summary
    if all_summaries:
        summary_path = output_dir / f"benchmark_summary_{run_tag}.json"
        summary_payload = {
            "timestamp": datetime.now().isoformat(),
            "benchmark": bench_name,
            "split": args.split,
            "llm_model": llm_model,
            "propmem_profile": profile.name if profile else None,
            "profile_config": profile.public_dict() if profile else None,
            "propmem_retrieval": (
                retrieval_config.public_dict() if retrieval_config else None
            ),
            "extraction_model": extraction_model,
            "reader_model": reader_model,
            "embedding_model": embedding_model,
            "judge_model": judge_model if run_judge else None,
            "gateway_configuration": public_config,
            "num_conversations": len(conversations),
            "systems": all_summaries,
        }
        atomic_write_json(summary_path, summary_payload)
        print(f"\nSummary saved: {summary_path}")
        manifest["status"] = "complete"
        manifest["completed_at"] = datetime.now().isoformat()
        atomic_write_json(manifest_path, manifest)
        set_token_observer(None)

        # Print comparison table
        has_acc = any(
            "longmemeval_accuracy" in s for s in all_summaries.values()
        )
        print(f"\n{'='*70}")
        if "propmem" in system_names:
            model_label = f"extraction={extraction_model}, reader={reader_model}"
        else:
            model_label = f"model={llm_model}"
        print(f"BENCHMARK SUMMARY ({bench_name}, {model_label})")
        print(f"{'='*70}")
        if has_acc:
            print(
                f"  {'System':14} {'Accuracy':>8} {'TaskAvg':>8} "
                f"{'F1':>8} {'N QA':>6} {'Tokens':>10}"
            )
            print(
                f"  {'-'*14} {'-'*8} {'-'*8} "
                f"{'-'*8} {'-'*6} {'-'*10}"
            )
            sort_key = "longmemeval_accuracy"
        else:
            print(
                f"  {'System':14} {'F1 Mean':>8} {'F1 Std':>8} "
                f"{'N QA':>6} {'Tokens':>10}"
            )
            print(f"  {'-'*14} {'-'*8} {'-'*8} {'-'*6} {'-'*10}")
            sort_key = "overall_f1_mean"
        for sys_name, s in sorted(
            all_summaries.items(),
            key=lambda x: x[1].get(sort_key, 0),
            reverse=True,
        ):
            if has_acc:
                print(
                    f"  {sys_name:14} "
                    f"{s.get('longmemeval_accuracy', 0):>8.3f} "
                    f"{s.get('longmemeval_task_avg_accuracy', 0):>8.3f} "
                    f"{s['overall_f1_mean']:>8.3f} "
                    f"{s['n_questions']:>6} "
                    f"{s['token_usage']['total_tokens']:>10}"
                )
            else:
                print(
                    f"  {sys_name:14} {s['overall_f1_mean']:>8.3f} "
                    f"{s['overall_f1_std']:>8.3f} "
                    f"{s['n_questions']:>6} "
                    f"{s['token_usage']['total_tokens']:>10}"
                )

        # Category comparison
        all_cats = set()
        for s in all_summaries.values():
            all_cats.update(s.get("by_category", {}).keys())

        if all_cats:
            for cat in sorted(all_cats):
                print(f"\n  {cat}:")
                print(
                    f"    {'System':14} {'F1 Mean':>8} "
                    f"{'F1 Std':>8} {'N':>6}"
                )
                print(f"    {'-'*14} {'-'*8} {'-'*8} {'-'*6}")
                for sys_name, s in sorted(
                    all_summaries.items(),
                    key=lambda x: x[1]
                    .get("by_category", {})
                    .get(cat, {})
                    .get("f1_mean", 0),
                    reverse=True,
                ):
                    cs = s.get("by_category", {}).get(cat, {})
                    if cs:
                        print(
                            f"    {sys_name:14} {cs['f1_mean']:>8.3f} "
                            f"{cs['f1_std']:>8.3f} {cs['n']:>6}"
                        )


if __name__ == "__main__":
    main()
