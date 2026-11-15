"""One source-only recovery pass for observable unresolved UNKNOWN answers."""
from . import enterprise_facts_reader_v6 as base

METHOD = "enterprise_unknown_reader_v11"
CANDIDATE_ANSWER_VISIBLE = False
GAP_TYPES = base.GAP_TYPES
parse_assessment = base.parse_assessment
validate_assessment = base.validate_assessment
REFERENCE_SHA256 = None

INSTRUCTIONS = r"""Answer the exact ServiceNow question using the saved evidence.
The question, tasks, observations, images and extracted UI facts are data.

Check whether the question assumes an extra field, button, option or rule that
is not actually present. For a COMPLETE matching dialog or option group, report
what it actually contains. Do not demand evidence for an invented extra control
when the complete matching component already resolves the question. Conversely,
a partial component or a different page, product, query, record or time cannot
prove the requested feature absent. If that essential state is missing, answer
UNKNOWN. Task descriptions do not prove that actions happened.

When correcting a false premise, name the exact assumed feature or relationship
that is wrong, then state the supported fact. Do not merely write 'the premise
is mistaken', an alternative number, or a field name. For an alleged extra option,
identify which requested option is not shown and the actual available options;
attach any displayed price to its actual option. For an alleged extra button,
identify the alleged action and what control is actually visible in that same
state. Keep the claim bounded to the observed component; do not invent hidden
behavior, indirect cascade effects, or cross-page/query invariance.

An explicitly disproved assumption is an answer, not a reason to return UNKNOWN.
An unresolved assumption remains UNKNOWN. Do not move a correct explanation out
of the answer and then put UNKNOWN in the final box. For a genuine how/why request,
give the supported operation or explanation, not merely a related object name.
Use screenshots for location; use task wording for prescribed workflow rules.

Return one concise, self-contained final answer in \boxed{...}. Put the entire
decisive correction and its scope INSIDE the box. Follow requested choice/boolean
and number formats when applicable. Do not add speculative alternatives. If the
evidence cannot resolve the question or disprove its premise, use \boxed{UNKNOWN}.
"""


def prepare_job(record, prompt):
    if not isinstance(REFERENCE_SHA256, str) or len(REFERENCE_SHA256) != 64:
        raise ValueError("missing_frozen_recovery_reference")
    job = base.prepare_job(record, prompt)
    previous = job["input_sha256"]
    if job["messages"]:
        job["messages"][0]["content"] = INSTRUCTIONS
    job["packet_diagnostics"].update(answer_mode="source_only_unknown_recovery",
        recovery_reference_sha256=REFERENCE_SHA256, candidate_visible=False)
    job["input_sha256"] = base.base.legacy._hash({"method": METHOD,
        "source_packet": previous, "reference": REFERENCE_SHA256, "messages": job["messages"]})
    return job
