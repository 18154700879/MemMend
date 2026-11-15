"""Selected EviMem revision and compute-cap matched comparators on new inputs.

The caller generates one shared SC/PG pair and freezes its original-source
pool. The selected method then runs fresh AR and EDIT proposal requests on
those inference inputs. It never consumes historical proposals or gold labels.
"""

from __future__ import annotations

import copy

from agents_memory import evimem_mechanism_controls as controls
from agents_memory import evimem_validation_chain as chain
from agents_memory.checkpoint import content_hash

VERSION = 1
SELECTED_ARM = "NO_VAR_DIRECT"
STAGE_PREFIX = SELECTED_ARM + "/"
DEFAULT_ARMS = (
    "SC", "PG", SELECTED_ARM, "VAR_AR_VCR", "GENERIC_REVISION", "CRITIQUE_REWRITE",
)
ARMS = DEFAULT_ARMS


def policy_manifest() -> dict:
    """Identity of the selected policy, without changing historical protocols."""
    legacy = chain.policy_manifest()
    return {
        "version": VERSION,
        "arms": list(ARMS),
        "selected_arm": SELECTED_ARM,
        "stage_prefix": STAGE_PREFIX,
        "composition": "shared SC/PG -> verified AR -> source-valid direct EDIT",
        "VAR": "absent from the selected method",
        "AR": {**copy.deepcopy(legacy["repair"]["AR"]), "candidate": "shared PG answer"},
        "VCR": {
            **copy.deepcopy(legacy["repair"]["VCR"]),
            "candidate": "the completed AR answer, or PG if AR is not routed or is vetoed",
            "verification_prompt": None,
            "verify_edit": False,
            "maximum_calls": legacy["repair"]["VCR"]["policy"]["proposal_attempts"],
            "acceptance": (
                "accept only changed EDIT proposals passing the original format, source "
                "resolution, edit application, issue, and answer precision guards"
            ),
        },
        "data_boundary": "question, shared SC/PG answers, named people, and raw sources only",
        "generation": "fresh AR/proposal requests; no historical response replay",
        "budget": "equal additional-call and per-call output caps; report actual usage separately",
        "incomplete_stage": "retain the last completed answer; request_error remains incomplete",
        "comparator_policy": legacy,
    }


def _stage_name(name):
    return STAGE_PREFIX + name


def _selected_identity(identity, policy_sha):
    result = {
        **copy.deepcopy(identity),
        "source_policy_sha256": identity["policy_sha256"],
        "policy_sha256": policy_sha,
        "selected_revision_version": VERSION,
        "stage_prefix": STAGE_PREFIX,
        "selected_arm": SELECTED_ARM,
    }
    if "stage" in result:
        result["stage"] = _stage_name(result["stage"])
    return result


def _stage_value(value, identity, *, external):
    """Translate stage checkpoints at the boundary of the unchanged core."""
    result = copy.deepcopy(value)
    result["stages"] = [identity["stage"]]
    diagnostics = result["diagnostics"]
    diagnostics["input_identity_sha256"] = content_hash(identity)
    for record in diagnostics["request_records"]:
        if external:
            record["stage"] = _stage_name(record["stage"])
        else:
            if not record["stage"].startswith(STAGE_PREFIX):
                raise ValueError("Selected stage checkpoint has an invalid request namespace")
            record["stage"] = record["stage"][len(STAGE_PREFIX):]
    return result


def run_selected_revision(
    system, question, sc_answer, pg_answer, client_factory, model, behavior, *,
    max_calls_per_arm=3, max_output_tokens=2400, stage_store=None,
) -> dict:
    """Execute PG -> verified AR -> valid EDIT under a hard total call cap.

    AR still verifies restoration of the exact SC answer. VCR generates new
    proposals and preserves every deterministic proposal guard, but performs
    no semantic EDIT verification. All requests and checkpoints use a separate
    namespace from historical mechanism experiments. The result uses the same
    answer/stages/diagnostics schema as ``evimem_validation_chain.run_arms``.
    """
    policy_sha = content_hash(policy_manifest())
    stage_identities = {}

    def store(name, identity, work):
        selected_identity = _selected_identity(identity, policy_sha)
        selected_name = selected_identity["stage"]
        stage_identities[name] = selected_identity

        def selected_work():
            return _stage_value(work(), selected_identity, external=True)

        value = (
            selected_work() if stage_store is None
            else stage_store(selected_name, selected_identity, selected_work)
        )
        if (not isinstance(value, dict)
                or value.get("stages") != [selected_name]
                or value.get("diagnostics", {}).get("input_identity_sha256")
                != content_hash(selected_identity)):
            raise ValueError("Selected stage checkpoint does not match the current input")
        return _stage_value(value, identity, external=False)

    result = controls.run_without_var(
        system, question, sc_answer, pg_answer,
        lambda stage: client_factory(_stage_name(stage)), model, behavior,
        max_calls_per_arm=max_calls_per_arm, max_output_tokens=max_output_tokens,
        stage_store=store, verify_vcr_edit=False,
    )
    result = copy.deepcopy(result)
    diagnostics = result["diagnostics"]
    names = result["stages"]
    diagnostics["stage_diagnostics"] = {
        _stage_name(name): _stage_value(
            {"stages": [name], "diagnostics": diagnostics["stage_diagnostics"][name]},
            stage_identities[name], external=True,
        )["diagnostics"]
        for name in names
    }
    result["stages"] = [_stage_name(name) for name in names]
    diagnostics["input_identity"] = _selected_identity(
        diagnostics["input_identity"], policy_sha,
    )
    return result


def run_selected_arms(
    system, question, sc_answer, pg_answer, client_factory, model, behavior, *,
    arms=DEFAULT_ARMS, max_calls_per_arm=3, max_output_tokens=2400, stage_store=None,
) -> dict:
    """Run the selected method and comparators from one identical inference pool.

    Each revision method has its own call allowance. The two unmodified answers
    SC/PG incur zero additional calls. Legacy comparators retain their original
    policy, stage identities, and logical cost accounting.
    """
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("Requested arms must be a nonempty unique subset of selected ARMS")
    legacy = tuple(arm for arm in arms if arm != SELECTED_ARM)
    options = {
        "max_calls_per_arm": max_calls_per_arm,
        "max_output_tokens": max_output_tokens,
        "stage_store": stage_store,
    }
    results = chain.run_arms(
        system, question, sc_answer, pg_answer, client_factory, model, behavior,
        arms=legacy, **options,
    ) if legacy else {}
    if SELECTED_ARM in arms:
        results[SELECTED_ARM] = run_selected_revision(
            system, question, sc_answer, pg_answer, client_factory, model, behavior, **options,
        )
    return {arm: results[arm] for arm in arms}
