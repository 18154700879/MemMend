"""Native-candidate transfer study: EDIT only, with no upstream or AR calls.

The two patch policies call the frozen direct editor. The rewrite calls the
frozen citation-required factorial editor. No labels, scores, source Reader
answers, retrieval, embeddings, or adapters enter this module.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

from agents_memory import evimem_direct_ablation as direct
from agents_memory import evimem_source_edit_factorial as factorial
from agents_memory import evimem_validation_chain as chain
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import content_hash

ARMS = ("native", "native_selective_patch", "native_ungated_patch", "native_selective_rewrite")
EDIT_ARMS = ARMS[1:]
VERSION = 1
CAP = 2


class StageIncomplete(RuntimeError):  # noqa: N818
    """An API/budget failure is missing work, never a completed native/KEEP arm."""


def policy_manifest():
    return json.loads(
        json.dumps(
            {
                "version": VERSION,
                "study": "native_editor_20261115",
                "arms": list(ARMS),
                "candidate": "exact saved native answer",
                "previous": "same exact native answer",
                "evidence": "exact original-source lineage pool saved for that native answer",
                "shared_inputs": [
                    "question",
                    "native answer",
                    "previous=native",
                    "source pool",
                    "entity names",
                    "reader model/snapshot/settings",
                ],
                "upstream_calls": {"retrieval": 0, "SC": 0, "PG": 0, "AR": 0, "verifier": 0},
                "selective_gate": copy.deepcopy(repair.policy_manifest()["VCR"]),
                "patch_rules": direct._edit_rules(True),
                "rewrite_rules": factorial.edit_rules(True, False),
                "edit_proposal_cap": CAP,
                "max_output_tokens": 2400,
                "ungated_scope": "bypass route_vcr only; retain allowed_operations and every guard",
                "rewrite_scope": "same selective gate; citation-required complete-answer rewrite; "
                "factorial issue/refusal/date guards; no patch anchors or word caps",
                "reuse": "patch stages share only identical inputs, rules, execution and exact "
                "replayed request payloads; rewrite has distinct rules and never shares",
                "generation_import": "none from previous runs; "
                "in-run exact payload checkpoint only",
                "proposal_failure": "at most two proposals; "
                "deterministic rejection retains candidate "
                "with explicit invalid_proposal status, never relabeled KEEP",
                "transport_failure": "incomplete, retained failure trace; "
                "resume same logical slots",
                "cost": "actual physical attempts including failures; unique logical work and arm "
                "logical allocations separately; shared patch work is not double counted",
                "source_caveat": "coordinates establish provenance, not semantic entailment",
            }
        )
    )


def _response(record):
    usage = copy.deepcopy(record.get("usage"))
    # Both frozen editors expect SDK usage.model_dump(), while the chain also
    # accepts a dict. Supply the SDK-like form so exact diagnostic replay works.
    sdk_usage = SimpleNamespace(model_dump=lambda: copy.deepcopy(usage)) if usage else None
    return SimpleNamespace(
        model=record.get("model"),
        usage=sdk_usage,
        choices=[
            SimpleNamespace(
                finish_reason=record.get("finish_reason"),
                message=SimpleNamespace(content=record.get("response_text")),
            )
        ],
    )


def _replay_factory(records):
    position = 0

    def bind(stage):
        def create(**request):
            nonlocal position
            if position >= len(records):
                raise ValueError("Stage replay requested an unrecorded proposal")
            record = records[position]
            position += 1
            if (
                record.get("stage") != stage
                or record.get("status") != "complete"
                or record.get("request_sha256") != content_hash(request)
            ):
                raise ValueError("Stage reuse requires the exact original request payload")
            return _response(record)

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return bind, lambda: position


def run_native_edit_arms(
    system, question, native, client_factory, model, behavior, *, stage_store=None, arms=ARMS
):
    """Run the frozen four arms on a single native answer and its original pool.

    A stage_store(name, identity, work) may durably cache complete stages. Every
    returned stage, including fresh results, is independently replayed offline
    through the unchanged editor and compared exactly before it is used.
    """
    if any(not isinstance(x, str) or not x.strip() for x in (question, native, model)):
        raise ValueError("Question, native answer and model must be nonempty strings")
    if (
        not arms
        or len(set(arms)) != len(arms)
        or set(arms) - set(ARMS)
        or behavior.max_output_tokens != 2400
    ):
        raise ValueError("Native study requires declared arms and fixed 2400-token cap")
    sessions = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    common = {
        "version": VERSION,
        "question_sha256": content_hash(question),
        "native_sha256": content_hash(native),
        "previous_sha256": content_hash(native),
        "evidence_sha256": content_hash(system._serialize_raw_sessions(sessions)),
        "entity_names": list(system.entity_names),
        "model": model,
        "behavior": json.loads(json.dumps(asdict(behavior))),
        "max_output_tokens": 2400,
    }
    routed = repair.route_vcr(question, native)
    memo, results = {}, {}
    if "native" in arms:
        results["native"] = {
            "answer": native,
            "stages": [],
            "diagnostics": {
                "status": "complete",
                "variant": "native",
                "logical_calls": 0,
                "ar_calls": 0,
                "verifier_calls": 0,
                "stage_diagnostics": {},
                "usage": chain._usage([]),
                "input_identity": copy.deepcopy(common),
            },
        }

    for arm in arms:
        if arm == "native":
            continue
        rewrite = arm == "native_selective_rewrite"
        gate = arm != "native_ungated_patch"
        execution = "review" if not gate or routed else "unrouted"
        rules = factorial.edit_rules(True, False) if rewrite else direct._edit_rules(True)
        identity = {
            **common,
            "component": "EDIT",
            "stage_call_cap": CAP,
            "execution": execution,
            "rules_sha256": content_hash(rules),
        }
        name = "NATIVE_EDITOR/EDIT/" + content_hash(identity)
        identity["stage"] = name
        digest = content_hash(identity)

        def execute(factory):
            limited = chain._LimitedClient(factory, name, CAP, 2400, model)
            if rewrite:
                answer, diag = factorial.run_factorial_edit(
                    system,
                    question,
                    native,
                    native,
                    limited,
                    model,
                    behavior,
                    require_sources=True,
                    local_edits=False,
                )
            else:
                answer, diag = repair.run_vcr(
                    system,
                    question,
                    native,
                    native,
                    limited,
                    model,
                    behavior,
                    verify_edit=False,
                    apply_route=gate,
                    enforce_edit_addition_limits=True,
                )
            diag.pop("error", None)
            if limited.exhausted:
                diag["status"] = "budget_exhausted"
            diag.update(
                input_identity_sha256=digest,
                logical_calls=len(limited.records),
                request_records=limited.records,
                usage=chain._usage(limited.records),
                component="EDIT",
                stage_call_cap=CAP,
                execution=execution,
                candidate_sha256=content_hash(native),
                previous_sha256=content_hash(native),
                rules_sha256=identity["rules_sha256"],
            )
            return {"answer": answer, "stages": [name], "diagnostics": diag}

        if digest not in memo:
            value = (
                execute(client_factory)
                if stage_store is None
                else stage_store(name, identity, lambda: execute(client_factory))
            )
            if not isinstance(value, dict) or not isinstance(value.get("diagnostics"), dict):
                raise ValueError("Malformed editor checkpoint")
            diag = value["diagnostics"]
            if diag.get("status") in chain.STOP_STATUSES:
                raise StageIncomplete("Editor stage remains incomplete")
            records = diag.get("request_records")
            if (
                not isinstance(records, list)
                or len(records) > CAP
                or diag.get("input_identity_sha256") != digest
            ):
                raise ValueError("Editor checkpoint binding/cap mismatch")
            replay, consumed = _replay_factory(records)
            expected = execute(replay)
            if consumed() != len(records) or expected != value:
                raise ValueError("Editor checkpoint fails exact-payload/output/guard replay")
            memo[digest] = copy.deepcopy(value)
        value = copy.deepcopy(memo[digest])
        # The exact executed patch prompt is gate-independent when routed. On a
        # shared result the original diagnostic routed flag is identical too.
        diag = value["diagnostics"]
        results[arm] = {
            "answer": value["answer"],
            "stages": value["stages"],
            "diagnostics": {
                "status": "complete",
                "variant": arm,
                "logical_calls": diag["logical_calls"],
                "ar_calls": 0,
                "verifier_calls": 0,
                "proposal_call_cap": CAP,
                "original_edit_route": routed,
                "apply_route": gate,
                "stage_diagnostics": {name: diag},
                "usage": copy.deepcopy(diag["usage"]),
                "input_identity": copy.deepcopy(common),
            },
        }
    return {arm: results[arm] for arm in arms}
