"""Reader-only experiment over unchanged A3 navigation and source evidence."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_retrieval import (
    A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
    A6_A3_DRAFT_VERIFY_RETRIEVAL,
)


A7_NAME = "a7_a3_concise_complete"
A7_RETRIEVAL = replace(A3_RAW_SESSIONS_ADJACENT_RETRIEVAL, name=A7_NAME)
A6_DIAGNOSTIC_NAME = "a6_full_evidence_diagnostic"
A6_DIAGNOSTIC_RETRIEVAL = replace(
    A6_A3_DRAFT_VERIFY_RETRIEVAL, name=A6_DIAGNOSTIC_NAME,
    focus_turn_limit=None, focus_turn_radius=None,
)
A8_NAME = "a8_a3_full_draft_verify"
A8_RETRIEVAL = replace(A6_DIAGNOSTIC_RETRIEVAL, name=A8_NAME)
FULL_DRAFT_VARIANTS = (A6_DIAGNOSTIC_NAME, A8_NAME)
READER_EXPERIMENTS = {
    A7_NAME: A7_RETRIEVAL, A6_DIAGNOSTIC_NAME: A6_DIAGNOSTIC_RETRIEVAL,
    A8_NAME: A8_RETRIEVAL,
}
ORIGINAL_ANSWER_RULE = "4. Give only the direct answer, with no filler or explanation."
CONCISE_COMPLETE_RULE = (
    "4. Give the shortest complete answer to exactly what was asked. Prefer a noun "
    "phrase or comma-separated list rather than a full sentence. Do not repeat the "
    "subject's name or restate the question. Preserve the source's exact terms, "
    "names, numbers, and qualifications that affect meaning. For a list or plural "
    "question, include every distinct supported item within the requested scope. "
    "Do not add plausible examples, background, or unrequested details."
)


class ReaderExperimentSystem(PropMemSystem):
    """Keep canonical A6 intact while diagnosing its citation contract without embeddings."""

    def _focus_raw_turns(self, question, sessions):
        if self.retrieval_config.name not in FULL_DRAFT_VARIANTS:
            return super()._focus_raw_turns(question, sessions)
        return self._serialize_raw_sessions(sessions), {
            "focus_fallback": "explicit_full_evidence",
            "focus_turns": sum(len(session.turns) for session in sessions),
        }


def concise_reader_client(client):
    """Change only A3's final-answer style rule; preserve the evidence verbatim.

    A strict template check fails rather than silently patching a different prompt.
    This proxy has no access to benchmark answers, categories, or Judge results.
    """
    def create(**kwargs):
        messages = kwargs.get("messages")
        if not isinstance(messages, list) or len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("A7 requires the unchanged single-message A3 Reader template")
        prompt = messages[0].get("content")
        if not isinstance(prompt, str) or prompt.count(ORIGINAL_ANSWER_RULE) != 1:
            raise ValueError("A7 cannot identify one unambiguous A3 answer-style rule")
        patched = deepcopy(messages)
        patched[0]["content"] = prompt.replace(ORIGINAL_ANSWER_RULE, CONCISE_COMPLETE_RULE, 1)
        return client.chat.completions.create(**{**kwargs, "messages": patched})
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def capture_reader_client(client, directory: Path, metadata: dict):
    """Persist successful Reader bodies/usage without HTTP headers or credentials."""
    def create(**kwargs):
        response = client.chat.completions.create(**kwargs)
        directory.mkdir(parents=True, exist_ok=True)
        allowed = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "response_format"}
        payload = {"metadata": metadata, "request": {k: v for k, v in kwargs.items() if k in allowed},
                   "response": response.model_dump(mode="json")}
        with gzip.open(directory / f"{uuid4().hex}.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        return response
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
