#!/usr/bin/env python3
"""Accept audited structured RSR answers through a deterministic local parser adapter.

Original wire traces stay unchanged. This explicitly changes JSON acceptance for
the listed questions; it is not the original parser protocol or a fresh replicate.
The original transport must replay its audited cache, with all RSR network access
disabled for the adapter. Remaining review and Judge stages keep their protocol.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import recover_propmem_openai_tail_once as tail
import resume_propmem_openai_100rpm as pacing
import resume_propmem_sol_schema_failure as support

ROOT = Path(__file__).resolve().parents[1]
content_hash = support.content_hash
file_hash = support.file_hash
write_new_json = support.write_new_json
utc_now = support.utc_now


def text_hash(value):
    return support.hashlib.sha256(value.encode("utf-8")).hexdigest()


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object keys cannot be normalized losslessly")
        result[key] = value
    return result


def decode_content(content):
    return json.loads(content, object_pairs_hook=unique_json_object)


def string_tree(value):
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value) and all(string_tree(item) for item in value)
    if isinstance(value, dict):
        return bool(value) and all(
            isinstance(key, str) and key.strip() and string_tree(item)
            for key, item in value.items()
        )
    return False


def normalize_payload(payload):
    """Preserve every key, item and string; reject shapes outside the audited rule."""
    if not isinstance(payload, dict):
        raise ValueError("A JSON object is required")
    normalized = copy.deepcopy(payload)
    answer = payload.get("answer")
    if isinstance(answer, (list, dict)) and string_tree(answer):
        normalized["answer"] = json.dumps(answer, ensure_ascii=False)
        rule = "json.dumps(answer, ensure_ascii=False); default separators; preserve original order"
    elif ("answer" not in payload and isinstance(payload.get("answers"), str)
          and payload["answers"].strip()):
        normalized["answer"] = payload["answers"]
        rule = "copy the nonempty answers string verbatim into answer; preserve all other fields"
    else:
        raise ValueError("Not an audited lossless structured-answer normalization")
    return normalized, rule


def normalization_kind(payload):
    if isinstance(payload.get("answer"), list):
        return "structured_answer_list"
    if isinstance(payload.get("answer"), dict):
        return "structured_answer_dict"
    return "plural_answers_string"


def validated_identity(output, campaign):
    module = pacing.importlib.import_module(pacing.CAMPAIGNS[campaign][0])
    return pacing.validated_identity(module, output, campaign)


def validated_trace(output, identity, entry):
    """Independently check raw bytes, request identity and the strict new schema."""
    qid, cache_key = entry["question_id"], entry["cache_key_sha256"]
    if (entry["stage"] != "RSR" or len(cache_key) != 64
            or any(ch not in "0123456789abcdef" for ch in cache_key)):
        raise ValueError("Invalid normalization stage or cache key")
    path = output / "reader_traces" / f"{cache_key}.json.gz"
    if path.is_symlink():
        raise ValueError("An audited cache must not be a symlink")
    raw = path.read_bytes()
    if support.hashlib.sha256(raw).hexdigest() != entry["trace_sha256"]:
        raise ValueError("Original wire cache bytes changed")
    stem = text_hash(qid)
    if (list((output / "stage_checkpoints").glob(f"*/{stem}.json"))
            or list(output.glob(f"*/result_checkpoints/{stem}.json"))):
        raise ValueError("An accepted checkpoint already exists")
    trace = json.loads(gzip.decompress(raw))
    metadata = {"question_id": qid, "stage": "RSR", "sample_id": qid.split(":")[0]}
    identity_sha = content_hash(identity)
    request_sha, response_sha = entry["request_sha256"], entry["response_sha256"]
    if (trace.get("schema_version") != 1 or trace.get("status") != "complete"
            or trace.get("identity_sha256") != identity_sha
            or trace.get("metadata") != metadata
            or trace.get("cache_key_sha256") != cache_key
            or content_hash([request_sha, metadata]) != cache_key
            or trace.get("request_sha256") != request_sha
            or content_hash([identity_sha, trace.get("request")]) != request_sha
            or trace.get("response_sha256") != response_sha
            or content_hash(trace.get("response")) != response_sha):
        raise ValueError("Audited request or response identity changed")
    request, response = trace["request"], trace["response"]
    choices = response.get("choices", [])
    if (request.get("model") != identity["model"]
            or request.get("response_format") != {"type": "json_object"}
            or response.get("model") not in {
                identity["model"], identity.get("observed_response_model")
            }
            or len(choices) != 1 or choices[0].get("finish_reason") != "stop"):
        raise ValueError("Audited model or completion contract changed")
    original = choices[0]["message"]["content"]
    payload = decode_content(original)
    normalized, rule = normalize_payload(payload)
    normalized_content = json.dumps(normalized, ensure_ascii=False)
    if (entry["failure_kind"] != normalization_kind(payload)
            or entry["original_content"] != original
            or entry["original_content_sha256"] != text_hash(original)
            or entry["normalized_content"] != normalized_content
            or entry["normalized_content_sha256"] != text_hash(normalized_content)
            or entry["conversion_rule"] != rule):
        raise ValueError("Normalization plan differs from the lossless deterministic rule")
    return trace


def discover_normalizations(output, identity, progress):
    if progress.get("status") not in tail.TERMINAL_STATUSES:
        return []
    errors = progress.get("errors", {})
    if not isinstance(errors, dict):
        return []
    candidates = {
        qid: [] for qid, error in errors.items()
        if isinstance(qid, str) and isinstance(error, dict)
        and isinstance(error.get("message"), str)
        and tail.ERROR_MESSAGE in error["message"]
    }
    if not candidates:
        return []
    for path in sorted((output / "reader_traces").glob("*.json.gz")):
        if path.is_symlink():
            continue
        try:
            raw = path.read_bytes()
            trace = json.loads(gzip.decompress(raw))
        except (OSError, EOFError, UnicodeError, ValueError):
            continue
        if not isinstance(trace, dict) or not isinstance(trace.get("metadata"), dict):
            continue
        qid = trace["metadata"].get("question_id")
        if (isinstance(qid, str) and qid in candidates and trace.get("status") == "complete"
                and trace["metadata"].get("stage") == "RSR"):
            candidates[qid].append((path, raw, trace))
    entries = []
    for qid, matches in sorted(candidates.items()):
        if len(matches) != 1:
            continue
        path, raw, trace = matches[0]
        try:
            original = trace["response"]["choices"][0]["message"]["content"]
            payload = decode_content(original)
            normalized, rule = normalize_payload(payload)
            normalized_content = json.dumps(normalized, ensure_ascii=False)
            entry = {
                "question_id": qid, "stage": "RSR",
                "cache_key_sha256": trace["cache_key_sha256"],
                "trace_sha256": support.hashlib.sha256(raw).hexdigest(),
                "request_sha256": trace["request_sha256"],
                "response_sha256": trace["response_sha256"],
                "failure_kind": normalization_kind(payload),
                "original_content": original,
                "original_content_sha256": text_hash(original),
                "normalized_content": normalized_content,
                "normalized_content_sha256": text_hash(normalized_content),
                "conversion_rule": rule,
            }
            if path.name != f"{entry['cache_key_sha256']}.json.gz":
                continue
            validated_trace(output, identity, entry)
        except (OSError, EOFError, UnicodeError, ValueError, KeyError, TypeError, IndexError):
            continue
        entries.append(entry)
    return entries


def effective_request(kwargs, args):
    """Mirror the frozen transport overrides solely to reject cache misses early."""
    request = copy.deepcopy(kwargs)
    if request.get("model") != args.model:
        raise ValueError("Model differs from the frozen Reader")
    if args.model.lower().startswith("gpt-5"):
        request.pop("temperature", None)
        if args.max_output_tokens is not None:
            request["max_completion_tokens"] = args.max_output_tokens
            request.pop("max_tokens", None)
        elif "max_tokens" in request:
            if "max_completion_tokens" in request:
                raise ValueError("Conflicting output limits")
            request["max_completion_tokens"] = request.pop("max_tokens")
    elif args.max_output_tokens is not None:
        request["max_tokens"] = args.max_output_tokens
        request.pop("max_completion_tokens", None)
    if args.reasoning_effort is not None:
        request["reasoning_effort"] = args.reasoning_effort
    return json.loads(json.dumps(request))


def with_normalized_bound(original_bound, output, identity, entries):
    by_question = {entry["question_id"]: copy.deepcopy(entry) for entry in entries}
    if len(by_question) != len(entries):
        raise ValueError("Duplicate normalization questions")

    def deny_network(**kwargs):
        raise RuntimeError("Planned RSR normalization permits audited cache replay only")

    def wrapped(instance, qid, stage, judge=False):
        if qid not in by_question or stage != "RSR" or judge:
            return original_bound(instance, qid, stage, judge=judge)
        if (Path(instance.output).resolve() != output.resolve()
                or instance.identity_sha != content_hash(identity)):
            raise ValueError("Campaign differs from the normalization plan")
        entry = by_question[qid]
        validated_trace(output, identity, entry)
        cache_only = copy.copy(instance)
        cache_only.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=deny_network))
        )
        original_client = original_bound(cache_only, qid, stage, judge=judge)

        def create(**kwargs):
            trace = validated_trace(output, identity, entry)
            if effective_request(kwargs, instance.args) != trace["request"]:
                raise ValueError("Request differs from the audited cache; no RSR request allowed")
            response = original_client.chat.completions.create(**kwargs)
            if response.choices[0].message.content != entry["original_content"]:
                raise ValueError("Original bound client did not replay the audited content")
            # This second check also protects against cache changes during replay.
            validated_trace(output, identity, entry)
            normalized = response.model_copy(deep=True)
            normalized.choices[0].message.content = entry["normalized_content"]
            return normalized

        client = copy.copy(original_client)
        client.chat = copy.copy(original_client.chat)
        client.chat.completions = copy.copy(original_client.chat.completions)
        client.chat.completions.create = create
        return client

    return wrapped


def with_normalization_metadata(module, persist, metadata):
    def wrapped(output, identity, records, expected, status, errors, started):
        progress = persist(output, identity, records, expected, status, errors, started)
        progress["parser_normalization_metadata"] = copy.deepcopy(metadata)
        pacing.atomic_write_json(output / "progress.json", progress)
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(parser_normalization_metadata=metadata, progress=progress)
        pacing.atomic_write_json(manifest_path, manifest)
        for arm in module.ARMS:
            path = output / arm / f"{arm}_results.json"
            payload = json.loads(path.read_text())
            payload["parser_normalization_metadata"] = copy.deepcopy(metadata)
            payload.setdefault("experiment_metadata", {})["parser_normalization_metadata"] = (
                copy.deepcopy(metadata)
            )
            pacing.atomic_write_json(path, payload)
        return progress

    return wrapped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--campaign", choices=tuple(pacing.CAMPAIGNS), required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    identity = validated_identity(output, args.campaign)
    identity_sha = content_hash(identity)
    recovery = output / "technical_recovery/rsr_schema_normalization_once"
    recovery.mkdir(parents=True, exist_ok=True)
    with (recovery / ".recovery.lock").open("a+") as guard:
        support.fcntl.flock(guard, support.fcntl.LOCK_EX | support.fcntl.LOCK_NB)
        marker, outcome_path = recovery / "resume_once.json", recovery / "outcome.json"
        if marker.exists():
            return 0 if support.already_complete(output) else 1
        if outcome_path.exists():
            return 0
        sources = [Path(__file__).resolve(), Path(tail.__file__).resolve(),
                   Path(pacing.__file__).resolve(), Path(support.__file__).resolve()]
        hashes = {str(path): file_hash(path) for path in sources}
        write_new_json(recovery / "prepared.json", {
            "prepared_at": utc_now(), "pid": os.getpid(), "campaign": args.campaign,
            "identity_sha256": identity_sha, "source_sha256": hashes,
            "maximum_runner_invocations": 1, "new_rsr_model_requests_allowed": 0,
            "policy": "A crash requires review; never auto-repeat this normalization",
        })
        for index, path in enumerate(sources):
            (recovery / f"source_{index}_{path.name}").write_bytes(path.read_bytes())
        print("Waiting for the tail recovery and original runner to finish", flush=True)
        with ExitStack() as locks:
            locks.enter_context(tail.wait_for_lock(
                output / "technical_recovery/rsr_array_answer_tail_once/.recovery.lock"
            ))
            locks.enter_context(tail.wait_for_lock(
                output / "execution_overrides/.resume100.launcher.lock"
            ))
            locks.enter_context(support.original_run_lock(output))
            if content_hash(validated_identity(output, args.campaign)) != identity_sha:
                raise ValueError("Frozen campaign identity changed while waiting")
            if any(file_hash(Path(path)) != digest for path, digest in hashes.items()):
                raise ValueError("Normalization source changed while waiting")
            progress = json.loads((output / "progress.json").read_text())
            complete = support.already_complete(output)
            entries = [] if complete else discover_normalizations(output, identity, progress)
            pending = progress.get("n_expected", 0) - progress.get("n_complete_all_arms", 0)
            fully_covered = (
                bool(entries) and pending == len(entries)
                and set(progress.get("errors", {})) == {entry["question_id"] for entry in entries}
            )
            if complete or not fully_covered:
                write_new_json(outcome_path, {
                    "finished_at": utc_now(), "status": "no_op",
                    "reason": (
                        "already_complete" if complete else "pending_questions_not_fully_covered"
                    ),
                    "all_answers_and_analysis_complete": complete,
                    "remaining_errors": progress.get("errors", {}),
                    "selected_question_ids": [entry["question_id"] for entry in entries],
                    "additional_runner_invocations": 0,
                    "additional_recovery_invocations_scheduled": 0,
                })
                return 0
            plan_path = recovery / "normalization_plan.json"
            plan = {
                "schema_version": 1, "campaign": args.campaign,
                "identity_sha256": identity_sha, "normalizations": entries,
                "terminal_progress_sha256": file_hash(output / "progress.json"),
                "source_sha256": hashes, "selection_uses_scores": False,
                "new_rsr_model_requests_allowed": 0,
                "content_hash_encoding": "SHA-256 of exact JSON content UTF-8 bytes",
            }
            write_new_json(plan_path, plan)
            metadata = {
                "protocol_deviation": (
                    "JSON parser acceptance changed for the listed RSR questions; "
                    "this is not the unchanged frozen parser protocol"
                ),
                "plan_path": str(plan_path), "plan_sha256": file_hash(plan_path),
                "checkpoint_identity_sha256": identity_sha,
                "applicable_question_ids": [entry["question_id"] for entry in entries],
                "conversion_rules": sorted({entry["conversion_rule"] for entry in entries}),
                "original_string_text_and_container_order_preserved": True,
                "original_wire_body_changed": False, "selection_uses_scores": False,
                "new_rsr_model_requests_allowed": 0, "source_sha256": hashes,
                "independent_experimental_repeat": False,
                "effective_requests_per_minute": 100,
                "maximum_runner_invocations": 1,
            }
            write_new_json(recovery / "parser_normalization_metadata.json", metadata)
            module = pacing.importlib.import_module(pacing.CAMPAIGNS[args.campaign][0])
            original_bound, original_persist = module.Campaign.bound, module.persist_results
            normalized_bound = with_normalized_bound(original_bound, output, identity, entries)
            normalized_persist = with_normalization_metadata(module, original_persist, metadata)
            invocation_args = ["--campaign", args.campaign, "--output-dir", str(output)]
            write_new_json(marker, {
                "committed_at": utc_now(), "callable": "resume_propmem_openai_100rpm.main",
                "argv": invocation_args, "maximum_runner_invocations": 1,
                "plan_sha256": file_hash(plan_path), "checkpoint_identity_sha256": identity_sha,
                "new_rsr_model_requests_allowed": 0,
                "protocol_deviation": metadata["protocol_deviation"],
            })
        module.Campaign.bound, module.persist_results = normalized_bound, normalized_persist
        error_type = None
        try:
            pacing.main(invocation_args)
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            module.Campaign.bound, module.persist_results = original_bound, original_persist
            changed_caches = []
            for entry in entries:
                path = output / "reader_traces" / f"{entry['cache_key_sha256']}.json.gz"
                try:
                    current_hash = file_hash(path)
                except OSError:
                    current_hash = None
                if current_hash != entry["trace_sha256"]:
                    changed_caches.append(entry["question_id"])
            unchanged = not changed_caches
            remaining = json.loads((output / "progress.json").read_text())
            complete = support.already_complete(output)
            write_new_json(outcome_path, {
                "finished_at": utc_now(), "all_answers_and_analysis_complete": complete,
                "error_type": error_type, "original_wire_caches_unchanged": unchanged,
                "changed_cache_question_ids": changed_caches,
                "remaining_errors": remaining.get("errors", {}),
                "additional_runner_invocations": 1,
                "additional_recovery_invocations_scheduled": 0,
            })
        if not unchanged:
            raise ValueError("An original wire cache changed during normalization")
        return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
