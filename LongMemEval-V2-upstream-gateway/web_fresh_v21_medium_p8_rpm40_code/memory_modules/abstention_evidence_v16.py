"""Program-checked recorded sort components with full-evidence answer selection."""
from __future__ import annotations

import copy

from . import abstention_evidence_v12 as base
from . import abstention_evidence_v13 as fixed_pair
from .abstention_sort_candidates import build_sort_candidate

METHOD = "abstention_recorded_sort_components_v16"
GENERATION_METHOD = METHOD + "_program_candidate"
SELECTION_METHOD = METHOD + "_full_packet_selection"

SELECTION_INSTRUCTIONS = base.SELECTION_INSTRUCTIONS + r"""
One candidate describes the sort components recorded in the saved observations.
The program has checked raw picker/operator ownership and counted recorded rows;
it has NOT certified that the observation covers every UI element, that the
question's target state is present, or that a value is the initial default.
Verify these obligations using the full original task, observations and images.
A filter row and a sort row are different components. Condition numbering may
span both. Do not substitute a filter field for a requested secondary sort field.
For a claim that no second row is recorded, inspect the matching original sort
component and image; an incomplete or different view leaves it unresolved.
If the matching complete visible component contradicts the requested row's
existence, assess that premise correction; an absent row has no default to infer.
Do not turn a local description into a global claim that secondary sorting is
impossible. The question may be ordinary or mistaken. Choose only a substantive,
supported improvement, otherwise UNRESOLVED. The candidate labels reveal no
origin or correctness and you must not author or combine answers.
"""


def build_generation_job(record, prompt, current_answer, *, domain):
    if domain != "enterprise":
        raise ValueError("v16_enterprise_only")
    base._answer(current_answer)
    job = base.source_builder.prepare_job(record, prompt)
    original_hash = job["input_sha256"]
    job.update(domain=domain, candidate_final=current_answer, source_messages=copy.deepcopy(job["messages"]))
    proposal = None
    if not job["skip_status"]:
        proposal = build_sort_candidate(record, prompt)
        if proposal["status"] != "candidate":
            job["skip_status"] = proposal["skip_reason"] or "no_verified_sort_candidate"
        else:
            checked = base.source_builder.validate_assessment({"answer": proposal["answer"]}, job)
            if not checked["valid"] or checked["decision"] == "NEED_EVIDENCE":
                job["skip_status"] = "invalid_program_sort_candidate"
            elif checked["candidate_answer"] != proposal["answer"]:
                raise ValueError("program_candidate_requires_normalization")
    job["program_sort_candidate"] = proposal
    job["messages"] = []
    job["source_input_sha256"] = base._hash({"method": METHOD, "original_input_sha256": original_hash,
        "program_candidate": proposal})
    job["packet_diagnostics"].update(answer_mode="program_candidate_full_packet_selection", candidate_visible=False,
        dataset_category_visible=False, grades_visible=False, generation_model_calls=0,
        eligibility="question_relation_and_recorded_sort_components_without_labels_or_scores",
        semantic_entailment_checked=False, full_packet_selection_required=True)
    job["input_sha256"] = base._hash({"method": GENERATION_METHOD, "domain": domain,
        "source_input_sha256": job["source_input_sha256"], "current_answer_for_comparison_only": current_answer,
        "skip_status": job["skip_status"]})
    return job


parse_generation = base.parse_generation


def build_selection_job(source_job, answers, current_answer, *, domain):
    if "v16_generation_result" not in source_job:
        raise ValueError("missing_frozen_v16_generation_result")
    shadow = {**source_job, "v13_generation_result": source_job["v16_generation_result"]}
    job = fixed_pair.build_selection_job(shadow, answers, current_answer, domain=domain)
    if job["messages"]:
        job["messages"][0]["content"] = SELECTION_INSTRUCTIONS
    job["input_sha256"] = base._hash({"method": SELECTION_METHOD, "domain": domain,
        "source_input_sha256": source_job["source_input_sha256"], "messages": job["messages"],
        "answers": job["gate_answers"], "current_answer": current_answer, "skip_status": job["skip_status"]})
    return job


parse_selection = fixed_pair.parse_selection
