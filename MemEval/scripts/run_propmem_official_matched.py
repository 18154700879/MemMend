#!/usr/bin/env python3
"""Run upstream PropMem with the local A18 evaluator and durable checkpoints."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion

from agents_memory import evaluation, token_tracker
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials
from agents_memory.locomo import CATEGORY_NAMES
from agents_memory.openclaw import MemoryChunk, embed_texts
from agents_memory.propmem_profiles import resolve_propmem_profile, validate_profile_model_environment
from agents_memory.propmem_reader_experiments import capture_reader_client
from probe_propmem_gateway import _role_configs
from run_propmem_paired_benchmark import select_questions, summarize

ROOT = Path(__file__).resolve().parents[1]
JUDGE_KEYS = ("judge_relevant", "judge_complete", "judge_accurate")
UPSTREAM_PATH = "src/agents_memory/propmem.py"
RUNTIME_PATHS = (
    "scripts/run_propmem_official_matched.py",
    "scripts/run_propmem_paired_benchmark.py",
    "scripts/probe_propmem_gateway.py",
    "src/agents_memory/evaluation.py",
    "src/agents_memory/gateway.py",
    "src/agents_memory/openclaw.py",
    "src/agents_memory/locomo.py",
    "src/agents_memory/propmem_profiles.py",
    "src/agents_memory/propmem_reader_experiments.py",
    "src/agents_memory/checkpoint.py",
    "src/agents_memory/token_tracker.py",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_gzip(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{threading.get_ident()}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
    os.replace(temporary, path)


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


class CachedIngestionClient:
    """Cache successful API bodies, preserving upstream extraction/embedding inputs."""

    def __init__(self, client, directory):
        self.client = client
        self.directory = directory
        self.errors = []
        self.lock = threading.Lock()
        self.embedding_lock = threading.Lock()
        self.embedding_items = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_create))
        self.embeddings = SimpleNamespace(create=self.embedding_create)

    def call(self, kind, kwargs, response_type, fn):
        path = self.directory / kind / f"{content_hash(kwargs)}.json.gz"
        if path.exists():
            payload = read_gzip(path)
            if payload["request"] != kwargs:
                raise ValueError("Ingestion cache request mismatch")
            return response_type.model_validate(payload["response"])
        try:
            response = fn(**kwargs)
            if kind == "embeddings":
                count = len(kwargs["input"]) if isinstance(kwargs["input"], list) else 1
                dimensions = {len(row.embedding) for row in response.data}
                if ({row.index for row in response.data} != set(range(count)) or len(response.data) != count
                        or len(dimensions) != 1 or 0 in dimensions
                        or not all(np.isfinite(row.embedding).all() for row in response.data)):
                    raise ValueError("Invalid embedding response; refusing to cache it")
            write_gzip(path, {"request": kwargs, "response": response.model_dump(mode="json")})
            return response
        except Exception as exc:
            message = redact_credentials(str(exc))
            with self.lock:
                self.errors.append({"at": utc_now(), "kind": kind, "error": message})
            raise RuntimeError(message) from None

    def chat_create(self, **kwargs):
        return self.call("chat", kwargs, ChatCompletion, self.client.chat.completions.create)

    def embedding_create(self, **kwargs):
        # Upstream extraction finishes in thread-completion order. Reusing vectors
        # by exact input avoids re-embedding successes when that order changes after
        # an interrupted ingestion. Every new API response is still saved verbatim.
        inputs = kwargs.get("input")
        if not isinstance(inputs, list) or not all(isinstance(text, str) for text in inputs):
            return self.call("embeddings", kwargs, CreateEmbeddingResponse, self.client.embeddings.create)
        options = {k: v for k, v in kwargs.items() if k != "input"}

        def item_key(text, request_options=options):
            return content_hash({"options": request_options, "text": text})

        def absorb(request, response):
            request_options = {k: v for k, v in request.items() if k != "input"}
            texts = request["input"]
            indexed = {r.index: r for r in response.data}
            if set(indexed) != set(range(len(texts))):
                raise ValueError("Embedding response indices are incomplete")
            for index, text in enumerate(texts):
                vector = indexed[index].embedding
                if not vector or not all(np.isfinite(vector)):
                    raise ValueError("Embedding response has non-finite or empty vectors")
                self.embedding_items.setdefault(item_key(text, request_options), (vector, response.model))

        with self.embedding_lock:
            if self.embedding_items is None:
                self.embedding_items = {}
                for path in sorted((self.directory / "embeddings").glob("*.json.gz")):
                    payload = read_gzip(path)
                    absorb(payload["request"], CreateEmbeddingResponse.model_validate(payload["response"]))
            missing = list(dict.fromkeys(text for text in inputs if item_key(text) not in self.embedding_items))
        usage = {"prompt_tokens": 0, "total_tokens": 0}
        if missing:
            request = {**options, "input": missing}
            response = self.call("embeddings", request, CreateEmbeddingResponse, self.client.embeddings.create)
            with self.embedding_lock:
                absorb(request, response)
            usage = response.usage.model_dump(mode="json")
        with self.embedding_lock:
            model = self.embedding_items[item_key(inputs[0])][1] if inputs else kwargs["model"]
            return CreateEmbeddingResponse.model_validate({
                "object": "list", "model": model, "usage": usage,
                "data": [{"object": "embedding", "index": index, "embedding": self.embedding_items[item_key(text)][0]}
                         for index, text in enumerate(inputs)],
            })


def embed_in_parallel(texts, model, client):
    """Preserve input/vector order while allowing slow HTTP batches to overlap."""
    size = int(os.environ.get("EMBEDDING_BATCH_SIZE", "32"))
    if size < 1:
        raise ValueError("Embedding batch size must be positive")
    batches = [texts[index:index + size] for index in range(0, len(texts), size)]
    if not batches:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(batches))) as pool:
        results = pool.map(lambda batch: embed_texts(batch, model=model, client=client), batches)
        vectors = [vector for batch in results for vector in batch]
    if len(vectors) != len(texts):
        raise ValueError("Parallel embedding count differs from input")
    return vectors


class CheckedReaderClient:
    """Surface failures swallowed by upstream, while retaining its JSON answer semantics."""

    def __init__(self, client):
        self.client = client
        self.failure = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        try:
            response = self.client.chat.completions.create(**kwargs)
            payload = json.loads(response.choices[0].message.content or "")
            # Match upstream result.get("answer", "").strip(), including valid empty answers.
            payload.get("answer", "").strip()
            return response
        except Exception as exc:
            self.failure = redact_credentials(str(exc))
            raise RuntimeError(self.failure) from None


def export_memory(system):
    return {
        "entity_names": system.entity_names,
        "propositions": [asdict(p) for p in system.propositions],
        "proposition_embeddings": system.proposition_embeddings,
        "chunks": [asdict(c) for c in system.chunks],
        "chunk_embeddings": system.chunk_embeddings,
        "embedding_cache": system._embedding_cache,
        "cluster_centroids": system._cluster_centroids.tolist() if system._cluster_centroids is not None else None,
        "cluster_to_indices": {str(k): v for k, v in system._cluster_to_indices.items()},
    }


def import_memory(system, state, upstream):
    system.entity_names = state["entity_names"]
    system.propositions = [upstream.Proposition(**p) for p in state["propositions"]]
    system.proposition_embeddings = state["proposition_embeddings"]
    system.chunks = [MemoryChunk(**c) for c in state["chunks"]]
    system.chunk_embeddings = state["chunk_embeddings"]
    system._embedding_cache = state["embedding_cache"]
    centroids = state["cluster_centroids"]
    system._cluster_centroids = np.asarray(centroids, dtype=np.float32) if centroids is not None else None
    system._cluster_to_indices = {int(k): v for k, v in state["cluster_to_indices"].items()}
    if len(system.propositions) != len(system.proposition_embeddings) or len(system.chunks) != len(system.chunk_embeddings):
        raise ValueError("Memory and embedding counts differ")


def judge_valid(row):
    return row.get("judge_status") == "ok" and all(row.get(k) in (0, 1) for k in JUDGE_KEYS)


def run_question(qa, sample_id, system, reader, output, attempts):
    checkpoint = output / "questions" / f"{hashlib.sha256(qa['question_id'].encode()).hexdigest()}.json"
    if checkpoint.exists():
        row = json.loads(checkpoint.read_text())
        if (row["question_id"], row["question"], row["ground_truth"]) != (qa["question_id"], qa["question"], qa.get("answer", "")):
            raise ValueError("Question checkpoint identity mismatch")
    else:
        row = {"sample_id": sample_id, "question_id": qa["question_id"], "question": qa["question"],
               "ground_truth": qa.get("answer", ""), "category": qa.get("category", 0),
               "category_name": CATEGORY_NAMES.get(qa.get("category", 0), "unknown"),
               "answer_status": "pending", "judge_status": "pending", "attempts": []}
    for attempt in range(attempts):
        if row["answer_status"] == "ok":
            break
        captured = capture_reader_client(reader, output / "reader_traces", {
            "sample_id": sample_id, "question_id": qa["question_id"], "phase": "official_reader"})
        checked = CheckedReaderClient(captured)
        began = time.monotonic()
        try:
            result = system.answer_question(qa["question"], checked, "gpt-4.1-mini")
            if checked.failure is not None:
                raise RuntimeError(checked.failure)
            predicted = result["answer"]
            if not isinstance(predicted, str):
                raise TypeError("Upstream answer is not a string")
            row.update(predicted=predicted, answer_status="ok", f1=evaluation.compute_f1(predicted, qa.get("answer", "")),
                       retrieval={k: result[k] for k in ("entity", "num_propositions", "num_chunks", "is_inferential") if k in result})
            row.pop("answer_error", None)
            event = {"role": "reader", "status": "ok"}
        except Exception as exc:
            error = redact_credentials(str(exc))
            row.update(predicted=None, answer_status="error", f1=None, answer_error=error)
            event = {"role": "reader", "status": "error", "error": error}
        row["attempts"].append({**event, "at": utc_now(), "seconds": time.monotonic() - began})
        atomic_write_json(checkpoint, row)
        if row["answer_status"] != "ok" and attempt + 1 < attempts:
            time.sleep(2 * (attempt + 1))
    if row["answer_status"] == "ok":
        for attempt in range(attempts):
            if judge_valid(row):
                break
            began = time.monotonic()
            result = evaluation.evaluate_with_judge(qa["question"], qa.get("answer", ""), row["predicted"])
            if not judge_valid(result):
                result.update(judge_status="error")
            row.update(result)
            row["attempts"].append({"role": "judge", "status": row["judge_status"], "at": utc_now(),
                                    "seconds": time.monotonic() - began})
            atomic_write_json(checkpoint, row)
            if not judge_valid(row) and attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
    return row


def compatibility_audit(revision):
    checks = {}
    for path, names in {
        "src/agents_memory/locomo.py": ("extract_dialogues", "format_as_markdown"),
        "src/agents_memory/openclaw.py": ("chunk_markdown", "cosine_similarity", "bm25_search", "vector_search", "hybrid_search"),
    }.items():
        old = ast.parse(subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT, text=True))
        new = ast.parse((ROOT / path).read_text())
        for name in names:
            a = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == name)
            b = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == name)
            checks[f"{path}:{name}"] = ast.dump(a) == ast.dump(b)
    if not all(checks.values()):
        raise ValueError("An upstream retrieval/data dependency has changed")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "data/a18_reuse_a16_20260913/full1986")
    parser.add_argument("--source-revision", default="807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--import-run", type=Path, help="Import an interrupted official campaign without resampling successes")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.attempts < 1:
        raise ValueError("attempts must be positive")
    output = args.output_dir.resolve()
    source = json.loads(args.data_file.read_text())
    conversations = select_questions(source, source)
    expected = [{**qa, "sample_id": conv["sample_id"]} for conv in conversations for qa in conv["qa"]]
    profile = resolve_propmem_profile("published_concurrent")
    validate_profile_model_environment(profile)
    roles = _role_configs(profile, include_judge=True)
    upstream_source = subprocess.check_output(["git", "show", f"{args.source_revision}:{UPSTREAM_PATH}"], cwd=ROOT)
    dependency_checks = compatibility_audit(args.source_revision)
    reference = json.loads((args.reference_dir / "a18_a16_scope_review_results.json").read_text())
    reference_by_id = {r["question_id"]: r for r in reference["results"]}
    if len(reference_by_id) != len(expected) or set(reference_by_id) != {q["question_id"] for q in expected}:
        raise ValueError("Question set differs from A18")
    for qa in expected:
        reference_row = reference_by_id[qa["question_id"]]
        if (reference_row["question"], reference_row["ground_truth"], reference_row["category"]) != (qa["question"], qa.get("answer", ""), qa["category"]):
            raise ValueError("Question content differs from A18")
    reference_evaluator = args.reference_dir / "runtime_code/src/agents_memory/evaluation.py"
    if file_sha(reference_evaluator) != file_sha(ROOT / "src/agents_memory/evaluation.py"):
        raise ValueError("Local evaluator no longer matches the frozen A18 evaluator")
    identity = {
        "method": "upstream_propmem_default_weighted", "source_revision": args.source_revision,
        "upstream_propmem_sha256": hashlib.sha256(upstream_source).hexdigest(),
        "dependency_ast_checks": dependency_checks, "dataset_sha256": file_sha(args.data_file),
        "questions": len(expected), "selection_sha256": content_hash(expected),
        "profile": profile.public_dict(), "roles": {r.role: r.public_dict() for r in roles},
        "reference_result_sha256": file_sha(args.reference_dir / "a18_a16_scope_review_results.json"),
        "evaluator_matches_a18": True, "attempts_per_invocation": args.attempts,
        "runtime_sha256": {p: file_sha(ROOT / p) for p in RUNTIME_PATHS},
        "execution": {"fresh_ingestion_and_answers": args.import_run is None, "reader_and_judge_workers": 10,
                      "retry_only_execution_failures": True, "successful_answers_never_regenerated": True,
                      "upstream_methods_unmodified": True, "embedding_transport": "local role client",
                      "query_embedding_prewarm": True, "embedding_cache": "first successful vector per exact model/options/input",
                      "embedding_concurrency": 8, "embedding_batch_size": int(os.environ.get("EMBEDDING_BATCH_SIZE", "32")),
                      "failed_rows_remain_in_metric_denominator": True},
    }
    identity = json.loads(json.dumps(identity))
    if args.import_run:
        prior_dir = args.import_run.resolve()
        prior = json.loads((prior_dir / "manifest.json").read_text())
        if prior["status"] == "running":
            raise ValueError("Cannot import a running campaign")
        for key in ("method", "source_revision", "upstream_propmem_sha256", "dataset_sha256", "selection_sha256", "profile", "reference_result_sha256"):
            if prior["identity"][key] != identity[key]:
                raise ValueError(f"Import changes method/data/model identity: {key}")
        if prior["identity"]["runtime_sha256"]["src/agents_memory/evaluation.py"] != identity["runtime_sha256"]["src/agents_memory/evaluation.py"]:
            raise ValueError("Import changes the evaluator")
        for role, config in identity["roles"].items():
            if any(config[k] != prior["identity"]["roles"][role][k] for k in ("model", "base_url")):
                raise ValueError("Import changes a model deployment")
        identity["imported_run"] = {"directory": str(prior_dir), "manifest_sha256": file_sha(prior_dir / "manifest.json")}
    print(json.dumps({"mode": "dry_run" if args.dry_run else "run", "output": str(output),
                      "questions": len(expected), "official_revision": args.source_revision,
                      "evaluator_matches_a18": True, "models": {r.role: r.model for r in roles}}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if not args.resume or manifest["identity"] != identity:
            raise ValueError("Existing run requires --resume with unchanged protocol")
    else:
        manifest = {"status": "running", "created_at": utc_now(), "identity": identity}
        if args.import_run:
            imported_files = {}
            for name in ("questions", "memory", "ingestion_api_cache", "reader_traces", "judge_traces"):
                source_directory = prior_dir / name
                if source_directory.exists():
                    shutil.copytree(source_directory, output / name)
                    for path in source_directory.rglob("*"):
                        if path.is_file():
                            relative = path.relative_to(prior_dir)
                            if file_sha(path) != file_sha(output / relative):
                                raise ValueError("Import copy differs from source")
                            imported_files[str(relative)] = file_sha(path)
            if (prior_dir / "tokens.json").exists():
                shutil.copy2(prior_dir / "tokens.json", output / "tokens.json")
            atomic_write_json(output / "import_audit.json", {"source": identity["imported_run"], "files": imported_files,
                              "question_checkpoints": len(list((output / "questions").glob("*.json"))),
                              "source_status": prior["status"], "all_copies_sha256_match": True})
        atomic_write_json(manifest_path, manifest)
        for path in RUNTIME_PATHS:
            destination = output / "runtime_code" / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / path).read_bytes())
        (output / "official_propmem.py").write_bytes(upstream_source)
    if file_sha(output / "official_propmem.py") != identity["upstream_propmem_sha256"]:
        raise ValueError("Frozen upstream source changed")
    spec = importlib.util.spec_from_file_location("propmem_official_frozen", output / "official_propmem.py")
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)

    token_tracker.start()
    tokens_path = output / "tokens.json"
    if tokens_path.exists():
        token_tracker.restore(json.loads(tokens_path.read_text()))
    else:
        token_tracker.reset()
    token_lock = threading.Lock()

    def persist_tokens(_value):
        with token_lock:
            atomic_write_json(tokens_path, token_tracker.snapshot())

    token_tracker.set_observer(persist_tokens)
    clients = {r.role: create_openai_client(r) for r in roles if r.role != "evaluator"}
    extraction = CachedIngestionClient(clients["extraction"], output / "ingestion_api_cache")
    embedding = CachedIngestionClient(clients["embedding"], output / "ingestion_api_cache")
    upstream.embed_texts = lambda texts, model="text-embedding-3-small": embed_in_parallel(texts, model=model, client=embedding)
    judge_client, _ = evaluation.configure_evaluator()
    evaluation._EVALUATOR_CLIENT = capture_reader_client(judge_client, output / "judge_traces", {"phase": "official_judge"})
    all_rows = {}
    for path in sorted((output / "questions").glob("*.json")):
        row = json.loads(path.read_text())
        all_rows[row["question_id"]] = row

    def save_progress(phase, sample_id):
        recorded = list(all_rows.values())
        status = {"status": phase, "updated_at": utc_now(), "sample_id": sample_id, "n_expected": len(expected),
                  "n_recorded": len(recorded), "n_answered": sum(r.get("answer_status") == "ok" for r in recorded),
                  "n_judged": sum(judge_valid(r) for r in recorded),
                  "answer_failures": sum(r.get("answer_status") == "error" for r in recorded),
                  "judge_failures": sum(r.get("judge_status") == "error" for r in recorded)}
        atomic_write_json(output / "status.json", status)
        ordered = [all_rows[q["question_id"]] for q in expected if q["question_id"] in all_rows]
        atomic_write_json(output / "official_propmem_results.json", {"system": identity["method"],
                          "summary": summarize(ordered, expected), "results": ordered})
        return status

    try:
        for conv in conversations:
            sample_id = conv["sample_id"]
            pending = [qa for qa in conv["qa"] if qa["question_id"] not in all_rows or not judge_valid(all_rows[qa["question_id"]])]
            if not pending:
                print(f"{sample_id}: all {len(conv['qa'])} questions already complete", flush=True)
                continue
            save_progress("ingesting", sample_id)
            memory_path = output / "memory" / f"{sample_id}.json.gz"
            system = upstream.PropMemSystem()
            if memory_path.exists():
                memory = read_gzip(memory_path)
                if memory["conversation_sha256"] != content_hash(conv["conversation"]) or memory["memory_sha256"] != content_hash(memory["state"]):
                    raise ValueError("Frozen conversation memory changed")
                import_memory(system, memory["state"], upstream)
            else:
                for attempt in range(args.attempts):
                    errors_before = len(extraction.errors) + len(embedding.errors)
                    try:
                        system = upstream.PropMemSystem()
                        info = system.ingest_conversation(conv, extraction, profile.extraction_model)
                        if len(extraction.errors) + len(embedding.errors) != errors_before:
                            raise RuntimeError("Upstream suppressed an ingestion API failure; refusing to save incomplete memory")
                        questions = list(dict.fromkeys(qa["question"] for qa in conv["qa"]))
                        vectors = embed_in_parallel(questions, model=profile.embedding_model, client=embedding)
                        if len(vectors) != len(questions):
                            raise ValueError("Question embedding count mismatch")
                        system._embedding_cache = dict(zip(questions, vectors, strict=True))
                        state = export_memory(system)
                        write_gzip(memory_path, {"conversation_sha256": content_hash(conv["conversation"]),
                                   "memory_sha256": content_hash(state), "state": state, "ingestion": info})
                        break
                    except Exception as exc:
                        atomic_write_json(output / "ingestion_errors.json", extraction.errors + embedding.errors)
                        if attempt + 1 == args.attempts:
                            raise
                        print(f"{sample_id}: ingestion retry after {redact_credentials(str(exc))}", flush=True)
                        time.sleep(2 * (attempt + 1))
            print(f"{sample_id}: official memory has {len(system.propositions)} propositions, {len(system.chunks)} chunks; {len(pending)} QA pending", flush=True)
            save_progress("answering_and_judging", sample_id)
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures = {pool.submit(run_question, qa, sample_id, system, clients["reader"], output, args.attempts): qa for qa in pending}
                for count, future in enumerate(as_completed(futures), 1):
                    row = future.result()
                    all_rows[row["question_id"]] = row
                    status = save_progress("answering_and_judging", sample_id)
                    if count % 20 == 0 or count == len(pending):
                        print(f"{sample_id}: {count}/{len(pending)} finished; total judged {status['n_judged']}/{len(expected)}; answer/judge failures {status['answer_failures']}/{status['judge_failures']}", flush=True)
            del system
        status = save_progress("completed", None)
        success = status["n_answered"] == len(expected) and status["n_judged"] == len(expected)
        manifest.update(status="complete" if success else "completed_with_errors", completed_at=utc_now())
        atomic_write_json(manifest_path, manifest)
        status["status"] = manifest["status"]
        atomic_write_json(output / "status.json", status)
        print(json.dumps(status), flush=True)
        if not success:
            raise SystemExit(2)
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            manifest.update(status="interrupted", error=redact_credentials(str(exc)), interrupted_at=utc_now())
            atomic_write_json(manifest_path, manifest)
        raise
    finally:
        persist_tokens(None)
        token_tracker.set_observer(None)
        for client in clients.values():
            client.close()
        judge_client.close()


if __name__ == "__main__":
    main()
