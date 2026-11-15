"""Narrow, grade-independent permission to enrich a bare answer's premise.

This is a text-only scope check, not a semantic-support or correctness check.
Callers must supply parsed final answers from complete, validated generations;
this function cannot establish transport completion from a string.
"""
from __future__ import annotations

import re


METHOD = "enterprise_premise_enrichment_v11"
MAX_BARE_WORDS = 8
MIN_EXPLANATION_WORDS = 6

_WORDS = re.compile(r"\b\w+(?:['’\-]\w+)*\b", re.UNICODE)
_NEGATION = re.compile(
    r"\b(?:no(?!\.\s*\d)|not|cannot|never|neither|nor|none|without|absent|missing|"
    r"unavailable|nonexistent|mistaken|incorrect|false|wrong)\b|\b\w+n['’]t\b", re.I)
_EXPLICIT_CORRECTION = re.compile(
    r"\b(?:no(?!\.\s*\d)|not|cannot|never|none|nonexistent|mistaken|incorrect|false|wrong)\b"
    r"|\b\w+n['’]t\b", re.I)
_EXPLANATION = re.compile(r"\b(?:because|instead|actually|rather\s+than|only|already)\b", re.I)
_CLAUSE = re.compile(r"\b(?:is|are|was|were|has|have|had|can|could|must|should|will|would|"
                     r"requires?|means?|indicates?|refers?)\b", re.I)
_INSTRUCTION = re.compile(r"^(?:please\s+)?(?:click|select|choose|use|open|enter|navigate|go|"
                           r"check|update|create|delete|set|press|type|save)\b", re.I)
_SENTENCE_END = re.compile(r"[.!?;:。！？；：][\s\"'’”\)\]\}]*$")
_CHOICE_LABEL = re.compile(r"(?<!\w)(?:\(([A-Z])\)|([A-Z])[.)])\s+")
_UNKNOWN_PUNCTUATION = " \t\r\n.!?;:。！？；：\"'()[]{}"


def _strict_unknown(text: str) -> bool:
    return text.strip().casefold() == "unknown"


def _abstention(text: str) -> bool:
    if text.strip(_UNKNOWN_PUNCTUATION).casefold() == "unknown":
        return True
    return bool(re.match(r"^(?:i\s+(?:do\s+not|don['’]t)\s+know\b|"
                         r"i\s+(?:cannot|can['’]t|am\s+unable\s+to)\s+answer\b)", text, re.I))


def _boolean(text: str) -> bool:
    if text.strip(_UNKNOWN_PUNCTUATION).casefold() in {"yes", "no", "true", "false"}:
        return True
    return bool(re.match(r"^(?:yes|no|true|false)\s*[,;:]", text, re.I))


def _choice(question: str, answer: str) -> bool:
    # Single labels and label combinations remain protected even if the saved
    # question has lost its option formatting. Ordinary values such as CA do not.
    label_text = re.sub(r"[()\[\]]", "", answer.strip())
    label_text = re.sub(r"^(?:option|choice|answer)\s+", "", label_text, flags=re.I)
    if re.fullmatch(r"[A-Z](?:(?:\s*(?:,|/|&|\band\b|\bor\b)\s*)[A-Z])*[.)]?", label_text, re.I):
        return True
    if re.match(r"^(?:(?:option|choice|answer)\s+)?(?:\([A-Z]\)|[A-Z][.):])\s+", answer, re.I):
        return True
    matches = list(_CHOICE_LABEL.finditer(question))
    if len({m[1] or m[2] for m in matches}) < 2:
        return False
    normalized = answer.strip(_UNKNOWN_PUNCTUATION).casefold()
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        option_text = question[match.end():end].strip()
        option = option_text.splitlines()[0] if option_text else ""
        if option.strip(_UNKNOWN_PUNCTUATION).casefold() == normalized:
            return True
    return False


def accept_revision(question: str, baseline: str, candidate: str) -> tuple[bool, str]:
    """Permit UNKNOWN recovery or a narrow explicit premise clarification.

    UNKNOWN means the entire trimmed token, ignoring case. Accepted strings are
    never rewritten. Reasons describe this scope policy, not evidential support.
    """
    if not all(isinstance(value, str) for value in (question, baseline, candidate)):
        return False, "invalid_text_input"
    old, new = baseline.strip(), candidate.strip()
    if not old:
        return False, "empty_baseline"
    if not new or not _WORDS.search(new):
        return False, "empty_candidate"
    if _abstention(new):
        return False, "candidate_abstains"
    if old == new:
        return False, "unchanged_answer"
    if _strict_unknown(old):
        return True, "strict_unknown_recovery"
    if _boolean(old):
        return False, "protected_boolean_answer"
    if _choice(question, old):
        return False, "protected_choice_answer"
    if _NEGATION.search(old) or _EXPLANATION.search(old):
        return False, "protected_existing_premise_explanation"
    if (len(_WORDS.findall(old)) > MAX_BARE_WORDS or _SENTENCE_END.search(old)
            or len(old.splitlines()) > 1 or _CLAUSE.search(old) or _INSTRUCTION.search(old)):
        return False, "protected_complete_answer"
    if len(_WORDS.findall(new)) < MIN_EXPLANATION_WORDS:
        return False, "candidate_explanation_too_short"
    if not _EXPLICIT_CORRECTION.search(new):
        return False, "candidate_lacks_explicit_premise_correction"
    return True, "bare_answer_premise_enrichment"
