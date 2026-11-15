"""PropMem: proposition-based memory with entity-centric retrieval.

Extends OpenClaw's chunk-and-search with proposition extraction,
entity-filtered retrieval, and CoT answer generation.
See PROPMEM.md for design details.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from openai import OpenAI

from agents_memory.gateway import (
    chat_completion_kwargs,
    redact_credentials,
    response_message_text,
)
from agents_memory.locomo import extract_dialogues, format_as_markdown
from agents_memory.openclaw import (
    MemoryChunk,
    chunk_markdown,
    cosine_similarity,
    embed_texts,
    hybrid_search,
    vector_search,
)
from agents_memory.propmem_profiles import CompletionBehavior
from agents_memory.propmem_retrieval import (
    WEIGHTED_RETRIEVAL,
    PropMemRetrievalConfig,
    bm25_rank_ids,
    reciprocal_rank_fusion,
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = """\
Extract all facts from this conversation session. For each fact, specify \
which speaker it is about.

Session date: {date}
Speakers: {speaker_a} and {speaker_b}

Conversation:
{turns_text}

Extract EVERY fact mentioned including:
- Personal details, preferences, opinions, decisions
- Events, activities, plans (with temporal details)
- Relationships, feelings, reactions
- Names, places, objects, tools, systems mentioned
- Career, education, family, professional background
- Technical values, parameters, configurations, specifications
- Recommendations, procedures, troubleshooting steps

Return a JSON object:
{{"facts": [
  {{"entity": "{speaker_a}", "fact": "self-contained fact about {speaker_a}"}},
  {{"entity": "{speaker_b}", "fact": "self-contained fact about {speaker_b}"}}
]}}

Rules:
- Each fact must be a COMPLETE sentence starting with the entity name
- Include ALL facts, even minor ones
- Resolve pronouns to actual names
- Convert ALL relative dates to ABSOLUTE dates using the session date. \
Examples: "last week" in a session dated 2023-05-15 → "the week of May 8, 2023"; \
"three months ago" → "approximately February 2023"; "yesterday" → "May 14, 2023"; \
"next Tuesday" → "May 23, 2023". Always include the computed absolute date in the fact.
- Preserve exact technical values (numbers, codes, formulas, URLs) verbatim
- Be specific and factual, not interpretive
- One atomic fact per entry — do NOT combine multiple facts"""

ANSWER_PROMPT = """\
Answer the question using ONLY the evidence below.

{entity_section}

{chunks_section}

Question: {question}

Rules:
1. Reason step by step from the evidence
2. CRITICAL: The conversation context discusses MULTIPLE people. \
If the question asks about {entity_name}, ONLY use facts about {entity_name}. \
Do NOT attribute another person's experiences, activities, or opinions to \
{entity_name}.
3. ONLY answer if the specific fact is DIRECTLY stated in the evidence for \
the person asked about. Do NOT guess or construct answers from vague evidence.
4. For "Would..." questions, infer from {entity_name}'s stated facts only
5. Answer must be a DIRECT listing of facts — NO full sentences, NO "The user...", \
NO explanations. Use commas to separate multiple items. Copy exact words from \
the evidence.
6. For dates, resolve relative references to absolute dates using timestamps
7. Answer in the SAME LANGUAGE as the question
8. If the answer is not clearly about {entity_name} in the evidence, say "None"
9. If NO propositions about {entity_name} are found, answer "None" immediately \
without reasoning.

Return JSON: {{"reasoning": "brief thought process", \
"answer": "direct fact listing, comma-separated"}}"""

ANSWER_PROMPT_INFERENTIAL = """\
Answer this inference question using the evidence below. This question \
requires you to REASON from known facts to draw a logical conclusion.

{entity_section}

{chunks_section}

Question: {question}

Rules:
1. This is an INFERENCE question — you must reason from {entity_name}'s known \
facts, interests, personality, and circumstances
2. Think step by step:
   a) What relevant facts do we know about {entity_name}?
   b) What can we logically infer from these facts?
   c) What is the most reasonable conclusion?
3. ONLY use facts about {entity_name}, not about other people
4. ALWAYS provide an answer — NEVER say "None". These questions always have \
an answer that can be inferred from the evidence
5. For "Would..." questions: reason from {entity_name}'s stated preferences, \
personality, and life circumstances
6. Give a direct answer — no full sentences. Prefer: "Yes", "No", "Likely yes", \
"Likely no", or a brief factual phrase with key details.
7. Answer in the SAME LANGUAGE as the question

Return JSON: {{"reasoning": "step by step inference from known facts", \
"answer": "direct answer, no filler"}}"""

# --- Single-user variants (user-assistant conversations like LongMemEval) ---

ANSWER_PROMPT_SINGLE_USER = """\
Answer the question using ONLY the evidence below. The evidence comes from \
a conversation between a user and an AI assistant.

{entity_section}

{chunks_section}

Question: {question}

Rules:
1. Reason step by step from the evidence
2. The question is about the USER's information — preferences, experiences, \
facts shared during conversation. The assistant's responses provide context.
3. Answer if the fact is stated or clearly implied in the evidence
4. Answer concisely but completely. Copy exact words from the evidence \
where possible. Use commas to separate multiple items.
5. For dates, resolve relative references to absolute dates using timestamps
6. Answer in the SAME LANGUAGE as the question
7. If the answer cannot be found in the evidence, say "None"

Return JSON: {{"reasoning": "brief thought process", \
"answer": "concise but complete answer"}}"""

ANSWER_PROMPT_SINGLE_USER_INFERENTIAL = """\
Answer this inference question using the evidence below. The evidence comes \
from a conversation between a user and an AI assistant.

{entity_section}

{chunks_section}

Question: {question}

Rules:
1. This is an INFERENCE question — reason from the user's known facts, \
interests, personality, and circumstances
2. Think step by step:
   a) What relevant facts do we know about the user?
   b) What can we logically infer from these facts?
   c) What is the most reasonable conclusion?
3. ALWAYS provide an answer — NEVER say "None". These questions always have \
an answer that can be inferred from the evidence
4. For "Would..." questions: reason from the user's stated preferences, \
personality, and life circumstances
5. Give a direct answer. Prefer: "Yes", "No", "Likely yes", "Likely no", \
or a brief factual phrase with key details.
6. Answer in the SAME LANGUAGE as the question

Return JSON: {{"reasoning": "step by step inference from known facts", \
"answer": "direct answer, no filler"}}"""

# --- v4: unified question classifier ---

CLASSIFY_PROMPT = """\
Given this question and the known entities, classify it.

Entities: {entities}
Question: {question}

Return JSON:
{{"entity": "<exact name from list or null>", "is_inferential": true/false, \
"is_temporal": true/false}}

Rules:
- entity: Match pronouns/aliases to entity names. null if unclear.
- is_inferential: Requires reasoning, not direct fact recall \
(would/could/likely/prefer)
- is_temporal: Involves time ordering, recency, dates \
(before/after/when/first/last/latest)"""

# --- v4: unified answer prompt ---

ANSWER_PROMPT_V4 = """\
Answer the question using ONLY the evidence below.

{entity_section}

{chunks_section}

Question: {question}
{classification_info}

Rules:
1. Reason step by step from the evidence
2. {entity_constraint}
3. {answer_style}
4. Answer must be a DIRECT listing of facts — NO full sentences, NO "The user...", \
NO explanations. Use commas to separate multiple items. Copy exact words from evidence.
5. Resolve relative dates to absolute dates using timestamps
6. Answer in the SAME LANGUAGE as the question
{none_rule}

Return JSON: {{"reasoning": "...", "answer": "..."}}"""


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


def _complete_answer_payload(
    client: OpenAI,
    model: str,
    prompt: str,
    behavior: CompletionBehavior,
) -> dict[str, Any]:
    request = chat_completion_kwargs(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_output_tokens=behavior.max_output_tokens,
        json_mode=behavior.json_mode,
        temperature=behavior.temperature,
    )
    last_error: Exception | None = None
    for attempt, delay in enumerate(behavior.retry_delays):
        if delay:
            time.sleep(delay)
        try:
            response = client.chat.completions.create(**request)
            if not response.choices:
                raise ValueError("Reader returned no choices")
            message = response.choices[0].message
            content = (
                (getattr(message, "content", None) or "").strip()
                if behavior.require_json_answer
                else response_message_text(message)
            )
            if not content:
                raise ValueError("Reader returned empty text")
            json_content = content
            if content.startswith("```"):
                lines = content.splitlines()
                if lines and lines[0].strip().lower() in {"```", "```json"}:
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                json_content = "\n".join(lines).strip()
            try:
                result = json.loads(json_content)
            except json.JSONDecodeError:
                if behavior.require_json_answer:
                    raise
                return {"answer": content.strip()}
            if isinstance(result, dict):
                answer = result.get("answer")
                if isinstance(answer, str) and answer.strip():
                    return {**result, "answer": answer.strip()}
                raise ValueError("Reader JSON response has no nonempty answer")
            if behavior.require_json_answer:
                raise ValueError("Reader JSON response must be an object")
            return {"answer": content.strip()}
        except Exception as err:
            last_error = err
            if attempt < len(behavior.retry_delays) - 1:
                error = redact_credentials(str(err))
                print(
                    f"    Reader attempt {attempt + 1} failed: {error}; "
                    f"retrying in {behavior.retry_delays[attempt + 1]}s"
                )
    assert last_error is not None
    error = redact_credentials(str(last_error))
    raise RuntimeError(
        f"Answer generation failed after {len(behavior.retry_delays)} attempts: "
        f"{error}"
    ) from last_error


def _complete_answer(
    client: OpenAI,
    model: str,
    prompt: str,
    behavior: CompletionBehavior,
) -> str:
    return _complete_answer_payload(client, model, prompt, behavior)["answer"]


@dataclass
class Proposition:
    """An atomic fact about an entity, extracted from a conversation session."""

    text: str
    entity: str
    date: str
    session_id: str
    date_ordinal: int = 0  # days since epoch, for temporal boosting


@dataclass(frozen=True)
class RawTurn:
    """One unmodified source turn with deterministic local coordinates."""

    turn_index: int
    speaker: str
    text: str
    dia_id: str | None = None
    img_url: tuple[Any, ...] = ()
    blip_caption: Any | None = None
    query: Any | None = None


@dataclass(frozen=True)
class RawSession:
    """The exact session envelope from which propositions were extracted."""

    session_id: str
    session_index: int
    timestamp: str
    turns: tuple[RawTurn, ...]


@dataclass(frozen=True)
class RawSessionSelection:
    """Exact A5 evidence with navigation provenance kept separate from content."""

    seeds: tuple[RawSession, ...]
    context: tuple[RawSession, ...]
    selected: tuple[RawSession, ...]
    seed_ranks: tuple[tuple[str, int], ...]
    context_parents: tuple[tuple[str, str, int], ...]


def _normalize_img_urls(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def _source_session_index(session_id: str, fallback: int) -> int:
    match = re.fullmatch(r"session_(\d+)", session_id)
    return int(match.group(1)) if match else fallback


def _parse_date_ordinal(date_str: str) -> int:
    """Parse a date string to an ordinal (days since epoch) for temporal ranking.

    Tries common formats, falls back to regex extraction. Returns 0 on failure.
    """
    if not date_str:
        return 0
    from datetime import datetime

    # Common formats from LoCoMo / LongMemEval
    for fmt in (
        "%B %d, %Y",       # "January 15, 2023"
        "%b %d, %Y",       # "Jan 15, 2023"
        "%Y-%m-%d",         # "2023-01-15"
        "%m/%d/%Y",         # "01/15/2023"
        "%d %B %Y",         # "15 January 2023"
        "%B %Y",            # "January 2023"
    ):
        try:
            return datetime.strptime(date_str.strip(), fmt).toordinal()
        except ValueError:
            continue

    # Regex fallback: extract year-month-day components
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", date_str)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal()
        except ValueError:
            pass

    # Year-month only
    m = re.search(r"(\d{4})[/-](\d{1,2})", date_str)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), 1).toordinal()
        except ValueError:
            pass

    return 0


# ---------------------------------------------------------------------------
# PropMemSystem
# ---------------------------------------------------------------------------


@dataclass
class PropMemSystem:
    """PropMem: proposition-based memory with entity-centric retrieval.

    Ingestion:
      1. Chunk + embed raw markdown (OpenClaw) — fallback retrieval
      2. Extract atomic propositions per entity per session (LLM)
      3. Embed all propositions

    Per question:
      1. Identify target entity (string matching)
      2. Retrieve entity-filtered propositions (vector + BM25)
      3. Retrieve raw chunks (broader context)
      4. CoT answer with structured evidence
    """

    embedding_model: str = "text-embedding-3-small"
    embedding_client: OpenAI | None = field(default=None, repr=False)
    extraction_behavior: CompletionBehavior | None = field(default=None, repr=False)
    answer_behavior: CompletionBehavior | None = field(default=None, repr=False)
    retrieval_config: PropMemRetrievalConfig = WEIGHTED_RETRIEVAL
    top_k_props: int = 30
    top_k_chunks: int = 3

    # Ablation flags (all True = v3 behaviour)
    use_propositions: bool = True
    use_chunks: bool = True
    use_entity_filter: bool = True
    use_clustering: bool = True
    use_bm25: bool = True

    # v4 feature flags (all False = v3 behaviour)
    use_llm_classifier: bool = False
    use_temporal_boost: bool = False
    use_knowledge_updates: bool = False

    # Storage — populated during ingestion
    propositions: list[Proposition] = field(default_factory=list)
    proposition_embeddings: list[list[float]] = field(default_factory=list)
    chunks: list[MemoryChunk] = field(default_factory=list)
    chunk_embeddings: list[list[float]] = field(default_factory=list)
    raw_sessions: dict[str, RawSession] = field(default_factory=dict)
    entity_names: list[str] = field(default_factory=list)
    _embedding_cache: dict[str, list[float]] = field(default_factory=dict)
    _raw_turn_embeddings: dict[tuple[str, int], list[float]] = field(
        default_factory=dict
    )
    _embedding_cache_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    # Cluster data for topic-based retrieval (used when entity=None)
    _cluster_centroids: Any = field(default=None, init=False, repr=False)
    _cluster_to_indices: dict[int, list[int]] = field(
        default_factory=dict, init=False
    )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_conversation(
        self,
        conv: dict,
        llm_client: OpenAI | None = None,
        llm_model: str | None = None,
    ) -> dict:
        """Ingest a LoCoMo conversation with proposition extraction."""
        if llm_client is None:
            llm_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        if not llm_model:
            llm_model = os.environ.get("LLM_MODEL", "gpt-4.1")

        conversation = conv["conversation"]
        speaker_a = conversation.get("speaker_a", "User A")
        speaker_b = conversation.get("speaker_b", "User B")
        self.entity_names = [speaker_a, speaker_b]
        session_keys = sorted(
            [
                key
                for key in conversation
                if key.startswith("session_") and not key.endswith("_date_time")
            ],
            key=lambda key: int(key.split("_")[1]),
        )
        self.raw_sessions = {}
        for session_index, session_id in enumerate(session_keys):
            turns = conversation[session_id]
            if not isinstance(turns, list) or not turns:
                continue
            session_num = session_id.split("_")[1]
            timestamp = conversation.get(f"session_{session_num}_date_time", "")
            raw_turns = []
            for turn_index, turn in enumerate(turns):
                if not isinstance(turn, dict):
                    continue
                raw_turns.append(
                    RawTurn(
                        turn_index=turn_index,
                        speaker=turn.get("speaker", ""),
                        text=turn.get("text", ""),
                        dia_id=turn.get("dia_id"),
                        img_url=_normalize_img_urls(turn.get("img_url")),
                        blip_caption=turn.get("blip_caption"),
                        query=turn.get("query"),
                    )
                )
            if raw_turns:
                self.raw_sessions[session_id] = RawSession(
                    session_id=session_id,
                    session_index=(
                        _source_session_index(session_id, session_index)
                        if self.retrieval_config.source_schema == "locomo_exact_v2"
                        else session_index
                    ),
                    timestamp=timestamp,
                    turns=tuple(raw_turns),
                )

        self._raw_turn_embeddings = {}
        if self.retrieval_config.reader_policy == "complete_draft_v1":
            raw_turns = [
                (session.session_id, turn)
                for session in self.raw_sessions.values()
                for turn in session.turns
            ]
            if raw_turns:
                try:
                    embeddings = embed_texts(
                        [turn.text for _session_id, turn in raw_turns],
                        model=self.embedding_model,
                        client=self.embedding_client,
                    )
                except Exception as err:
                    error = redact_credentials(str(err))
                    raise RuntimeError(f"Raw-turn embedding failed: {error}") from err
                self._raw_turn_embeddings = {
                    (session_id, turn.turn_index): embedding
                    for (session_id, turn), embedding in zip(raw_turns, embeddings)
                }

        # 1. Raw chunks (OpenClaw) for fallback
        dialogues = extract_dialogues(conv)
        self.chunks = []
        self.chunk_embeddings = []
        if self.use_chunks and not self.retrieval_config.uses_raw_session_evidence:
            markdown = format_as_markdown(dialogues)
            self.chunks = chunk_markdown(markdown, tokens=400, overlap=80)
            if self.chunks:
                try:
                    self.chunk_embeddings = embed_texts(
                        [c.text for c in self.chunks],
                        model=self.embedding_model,
                        client=self.embedding_client,
                    )
                except Exception as err:
                    error = redact_credentials(str(err))
                    raise RuntimeError(f"Chunk embedding failed: {error}") from err

        # 2. Extract propositions per session
        self.propositions = []
        self.proposition_embeddings = []
        if self.use_propositions:
            # Build extraction tasks
            extraction_tasks = []
            for sk in session_keys:
                session_num = sk.split("_")[1]
                date_key = f"session_{session_num}_date_time"
                date = conversation.get(date_key, "")
                turns = conversation[sk]

                if not isinstance(turns, list) or not turns:
                    continue

                extraction_tasks.append((turns, date, sk, speaker_a, speaker_b))

            # Parallel proposition extraction (10 concurrent LLM calls)
            if extraction_tasks:
                with ThreadPoolExecutor(max_workers=10) as pool:
                    futures = {
                        pool.submit(
                            self._extract_propositions,
                            turns, date, sk, sa, sb, llm_client, llm_model,
                        ): (task_index, sk)
                        for task_index, (turns, date, sk, sa, sb) in enumerate(
                            extraction_tasks
                        )
                    }
                    ordered_results: list[list[Proposition] | None] = [
                        None
                    ] * len(extraction_tasks)
                    for future in as_completed(futures):
                        task_index, session_id = futures[future]
                        try:
                            ordered_results[task_index] = future.result()
                        except Exception as err:
                            error = redact_credentials(str(err))
                            raise RuntimeError(
                                f"Proposition extraction failed ({session_id}): {error}"
                            ) from err
                    for props in ordered_results:
                        if props:
                            self.propositions.extend(props)

            # 3. Embed propositions
            if self.propositions:
                try:
                    self.proposition_embeddings = embed_texts(
                        [p.text for p in self.propositions],
                        model=self.embedding_model,
                        client=self.embedding_client,
                    )
                except Exception as err:
                    error = redact_credentials(str(err))
                    raise RuntimeError(f"Proposition embedding failed: {error}") from err

                # Parse date ordinals for temporal boosting
                if self.use_temporal_boost:
                    for p in self.propositions:
                        p.date_ordinal = _parse_date_ordinal(p.date)

        # 4. Build clusters for topic-based retrieval (fallback when entity=None)
        n_clusters = 0
        if self.use_clustering and self.proposition_embeddings:
            n_clusters = self._cluster_propositions()

        return {
            "num_turns": len(dialogues),
            "num_chunks": len(self.chunks),
            "num_raw_sessions": len(self.raw_sessions),
            "num_propositions": len(self.propositions),
            "num_clusters": n_clusters,
            "entities": self.entity_names,
        }

    @staticmethod
    def _recover_partial_json(content: str) -> list[dict]:
        """Extract complete {"entity": ..., "fact": ...} objects from truncated JSON."""
        pattern = (
            r'\{\s*"entity"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"\s*,'
            r'\s*"fact"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"\s*\}'
        )
        items = []
        for m in re.finditer(pattern, content):
            entity = m.group(1).replace('\\"', '"').replace("\\n", " ")
            fact = m.group(2).replace('\\"', '"').replace("\\n", " ")
            if entity and fact:
                items.append({"entity": entity, "fact": fact})
        return items

    @staticmethod
    def _format_extraction_turn_v2(turn_index: int, turn: dict) -> str:
        fields = [
            f"turn={turn_index}",
            f"speaker={turn.get('speaker', '?')}",
            f"text={json.dumps(turn.get('text', ''), ensure_ascii=False)}",
        ]
        if turn.get("dia_id") is not None:
            fields.append(f"dia_id={json.dumps(turn['dia_id'], ensure_ascii=False)}")
        for name in ("img_url", "blip_caption", "query"):
            if turn.get(name) is not None:
                fields.append(
                    f"{name}={json.dumps(turn[name], ensure_ascii=False, separators=(',', ':'))}"
                )
        return " | ".join(fields)

    def _extract_propositions(
        self,
        turns: list[dict],
        date: str,
        session_id: str,
        speaker_a: str,
        speaker_b: str,
        client: OpenAI,
        model: str,
    ) -> list[Proposition]:
        """Extract atomic propositions from a session using LLM."""
        if self.retrieval_config.source_schema == "locomo_exact_v2":
            turns_text = "\n".join(
                self._format_extraction_turn_v2(turn_index, turn)
                for turn_index, turn in enumerate(turns)
            )
        else:
            turns_text = "\n".join(
                f"{t.get('speaker', '?')}: {t.get('text', '')}" for t in turns
            )

        prompt = EXTRACT_PROMPT.format(
            date=date,
            speaker_a=speaker_a,
            speaker_b=speaker_b,
            turns_text=turns_text,
        )

        behavior = self.extraction_behavior or CompletionBehavior(
            max_output_tokens=8192,
            json_mode=True,
            temperature=0.1,
        )
        try:
            response = client.chat.completions.create(
                **chat_completion_kwargs(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_output_tokens=behavior.max_output_tokens,
                    json_mode=behavior.json_mode,
                    temperature=behavior.temperature,
                )
            )
            content = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason

            # Try normal JSON parse first
            items = []
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    items = parsed.get("facts", parsed.get("propositions", []))
                    if not items:
                        for v in parsed.values():
                            if isinstance(v, list):
                                items = v
                                break
                elif isinstance(parsed, list):
                    items = parsed
            except json.JSONDecodeError:
                # Truncated JSON (finish_reason="length") — recover what we can
                items = self._recover_partial_json(content)
                if items:
                    print(
                        f"  Partial recovery ({session_id}): {len(items)} facts from truncated JSON"
                    )

            propositions = []
            for item in items:
                if isinstance(item, dict):
                    entity = item.get("entity", "")
                    fact = item.get("fact", "")
                    if entity and fact:
                        propositions.append(
                            Proposition(
                                text=fact,
                                entity=entity,
                                date=date,
                                session_id=session_id,
                            )
                        )

            if finish_reason == "length" and propositions:
                print(
                    f"  Truncated output ({session_id}): recovered {len(propositions)} facts"
                )

            return propositions

        except Exception as err:
            error = redact_credentials(str(err))
            raise RuntimeError(
                f"Proposition extraction failed ({session_id}): {error}"
            ) from err

    # ------------------------------------------------------------------
    # Question type detection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_inferential(question: str) -> bool:
        """Detect inferential questions that require reasoning from evidence."""
        q_lower = question.lower().strip()
        # "Would/Could/Should X..." patterns
        if q_lower.startswith(("would ", "could ", "should ")):
            return True
        # "What would/might/could..." patterns
        if re.match(r"^what\s+(would|might|could)\b", q_lower):
            return True
        # "Do you think...", "How would...", "Is it likely...", "Is X the type..."
        if re.match(
            r"^(do you think|how would|is it likely|is \w+ the type)\b", q_lower
        ):
            return True
        # "...likely..." patterns
        if " likely " in q_lower:
            return True
        # "...might..." in question context
        if " might " in q_lower:
            return True
        # "...prefer..." in question form
        if " prefer " in q_lower and "?" in question:
            return True
        return False

    # ------------------------------------------------------------------
    # Entity identification
    # ------------------------------------------------------------------

    def _identify_entity(self, question: str) -> str | None:
        """Identify which entity the question is about via string matching."""
        q_lower = question.lower()

        # Check full names
        for name in self.entity_names:
            if name.lower() in q_lower:
                return name

        # Check first names and word-boundary partial matches (min 4 chars)
        for name in self.entity_names:
            for part in name.split():
                if len(part) >= 4:
                    pattern = r"\b" + re.escape(part.lower()) + r"\b"
                    if re.search(pattern, q_lower):
                        return name

        return None

    # ------------------------------------------------------------------
    # Proposition retrieval (vector + BM25, entity-filtered)
    # ------------------------------------------------------------------

    def prime_query_embeddings(self, questions: list[str]) -> None:
        unique_questions = list(dict.fromkeys(q for q in questions if q))
        with self._embedding_cache_lock:
            missing = [q for q in unique_questions if q not in self._embedding_cache]
        if not missing:
            return
        try:
            embeddings = embed_texts(
                missing,
                model=self.embedding_model,
                client=self.embedding_client,
            )
        except Exception as err:
            error = redact_credentials(str(err))
            raise RuntimeError(f"Query embedding prewarm failed: {error}") from err
        if len(embeddings) != len(missing):
            raise RuntimeError("Query embedding prewarm returned the wrong count")
        with self._embedding_cache_lock:
            self._embedding_cache.update(zip(missing, embeddings, strict=True))

    def _embed_query(self, text: str) -> list[float]:
        with self._embedding_cache_lock:
            cached = self._embedding_cache.get(text)
            if cached is not None:
                return cached
            emb = embed_texts(
                [text], model=self.embedding_model, client=self.embedding_client
            )[0]
            self._embedding_cache[text] = emb
            return emb

    # ------------------------------------------------------------------
    # Embedding clusters (topic-based retrieval for entity=None)
    # ------------------------------------------------------------------

    def _cluster_propositions(self) -> int:
        """K-means cluster proposition embeddings for topic-based retrieval.

        Used when entity matching fails (single-user conversations).
        Clusters serve as implicit topics — no extra LLM calls or embeddings.

        Returns number of clusters created.
        """
        n = len(self.proposition_embeddings)
        if n < 10:
            return 0

        embeddings = np.array(self.proposition_embeddings, dtype=np.float32)

        # Number of clusters: sqrt(n), capped at [5, 40]
        k = min(max(5, int(n**0.5)), 40)

        # K-means++ initialization (deterministic seed)
        rng = np.random.default_rng(42)
        centroid_indices = [rng.integers(n)]
        for _ in range(1, k):
            dists = np.min(
                np.stack(
                    [
                        np.sum((embeddings - embeddings[ci]) ** 2, axis=1)
                        for ci in centroid_indices
                    ]
                ),
                axis=0,
            )
            probs = dists / (dists.sum() + 1e-10)
            centroid_indices.append(int(rng.choice(n, p=probs)))
        centroids = embeddings[centroid_indices].copy()

        # K-means iterations
        for _ in range(30):
            # Squared distances: ||X - C||^2 via expansion
            # dists[i,j] = ||C[i]||^2 - 2*C[i]·X[j] + ||X[j]||^2
            c_sq = np.sum(centroids**2, axis=1, keepdims=True)
            x_sq = np.sum(embeddings**2, axis=1, keepdims=True).T
            dists = c_sq - 2.0 * (centroids @ embeddings.T) + x_sq
            assignments = np.argmin(dists, axis=0)

            new_centroids = np.zeros_like(centroids)
            for i in range(k):
                mask = assignments == i
                if np.any(mask):
                    new_centroids[i] = embeddings[mask].mean(axis=0)
                else:
                    new_centroids[i] = centroids[i]

            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        self._cluster_centroids = centroids
        self._cluster_to_indices = {}
        for i, c in enumerate(assignments.tolist()):
            self._cluster_to_indices.setdefault(c, []).append(i)

        return k

    def _get_cluster_indices(
        self, query_embedding: list[float], top_clusters: int = 5
    ) -> list[int]:
        """Return proposition indices from the most relevant clusters.

        Cosine similarity between query and cluster centroids determines
        which clusters are relevant — no LLM call needed.
        """
        if self._cluster_centroids is None:
            return list(range(len(self.propositions)))

        query = np.array(query_embedding, dtype=np.float32)
        centroids = self._cluster_centroids

        # Cosine similarity against centroids
        c_norms = np.linalg.norm(centroids, axis=1)
        q_norm = np.linalg.norm(query)
        sims = (centroids @ query) / (c_norms * q_norm + 1e-10)

        top_k = min(top_clusters, len(centroids))
        top_ids = np.argsort(sims)[-top_k:][::-1]

        indices = []
        for cid in top_ids:
            indices.extend(self._cluster_to_indices.get(int(cid), []))
        return indices

    # ------------------------------------------------------------------
    # Proposition retrieval (vector + BM25, entity/cluster-filtered)
    # ------------------------------------------------------------------

    def _retrieve_propositions(
        self,
        question: str,
        entity: str | None = None,
        top_k: int = 30,
        is_temporal: bool = False,
    ) -> list[tuple[Proposition, float]]:
        """Hybrid vector + BM25 search over propositions, optionally entity-filtered."""
        if not self.propositions or not self.proposition_embeddings:
            return []

        # Determine which propositions to search
        if entity and self.use_entity_filter:
            indices = [
                i
                for i, p in enumerate(self.propositions)
                if p.entity.lower() == entity.lower()
            ]
            # Use entity-specific results even if few — don't pollute with other entities
        else:
            # For large proposition sets, cluster filtering narrows to relevant
            # topics. For small sets (< 500), direct vector+BM25 search is
            # effective enough and cluster pre-filtering risks excluding
            # relevant propositions.
            n_props = len(self.propositions)
            if (
                self.use_clustering
                and n_props >= 500
                and self._cluster_centroids is not None
            ):
                query_emb = self._embed_query(question)
                indices = self._get_cluster_indices(query_emb, top_clusters=5)
            else:
                indices = list(range(n_props))

        # Vector search
        query_emb = self._embed_query(question)
        vec_scores: dict[int, float] = {}
        for idx in indices:
            score = cosine_similarity(query_emb, self.proposition_embeddings[idx])
            vec_scores[idx] = score

        # Merge with BM25 if enabled
        if self.use_bm25 and self.retrieval_config.uses_proposition_rrf:
            candidate_k = self.retrieval_config.dense_candidate_k
            assert candidate_k is not None
            dense_ids = [
                idx
                for idx, _score in sorted(
                    vec_scores.items(), key=lambda item: (-item[1], item[0])
                )[:candidate_k]
            ]
            bm25_k = self.retrieval_config.bm25_candidate_k
            assert bm25_k is not None
            bm25_ids = self._rank_bm25_propositions(question, indices, bm25_k)
            assert self.retrieval_config.rrf_constant is not None
            assert self.retrieval_config.bm25_weight is not None
            assert self.retrieval_config.dense_weight is not None
            ranked_rrf = reciprocal_rank_fusion(
                bm25_ids,
                dense_ids,
                rrf_constant=self.retrieval_config.rrf_constant,
                bm25_weight=self.retrieval_config.bm25_weight,
                dense_weight=self.retrieval_config.dense_weight,
            )
            merged = dict(ranked_rrf)
        elif self.use_bm25:
            bm25_scores = self._bm25_propositions(question, indices)
            # 0.8 vector, 0.2 BM25 — propositions are ~25 words,
            # too short for BM25 to be highly discriminative
            merged = {}
            for idx in indices:
                vs = vec_scores.get(idx, 0.0)
                bs = bm25_scores.get(idx, 0.0)
                merged[idx] = 0.8 * vs + 0.2 * bs
        else:
            merged = vec_scores

        # Temporal boosting: blend relevance with recency for time-sensitive queries
        if self.use_temporal_boost and is_temporal:
            max_ord = max(
                (self.propositions[i].date_ordinal for i in indices), default=0
            )
            if max_ord > 0:
                for idx in merged:
                    recency = self.propositions[idx].date_ordinal / max_ord
                    merged[idx] = 0.85 * merged[idx] + 0.15 * recency

        # Sort, deduplicate by normalized text, and return top-k
        if self.retrieval_config.uses_proposition_rrf and self.use_bm25:
            ranked = sorted(merged.items(), key=lambda item: (-item[1], item[0]))
        else:
            ranked = sorted(merged.items(), key=lambda item: item[1], reverse=True)
        seen_texts: set[str] = set()
        deduped: list[tuple[Proposition, float]] = []
        for idx, score in ranked:
            norm = re.sub(r"[^\w\s]", "", self.propositions[idx].text.strip().lower())
            if norm not in seen_texts:
                seen_texts.add(norm)
                deduped.append((self.propositions[idx], score))
            if len(deduped) >= top_k:
                break
        return deduped

    def _rank_bm25_propositions(
        self, query: str, indices: list[int], limit: int
    ) -> list[int]:
        return bm25_rank_ids(
            query,
            [(idx, self.propositions[idx].text) for idx in indices],
            limit,
            fallback_to_or=True,
        )

    def _bm25_propositions(self, query: str, indices: list[int]) -> dict[int, float]:
        """BM25 search over a subset of propositions."""
        tokens = re.findall(r"[A-Za-z0-9_]+", query)
        if not tokens:
            return {}

        fts_query_and = " AND ".join(f'"{t}"' for t in tokens)
        fts_query_or = " OR ".join(f'"{t}"' for t in tokens)

        db = sqlite3.connect(":memory:")
        db.execute("CREATE VIRTUAL TABLE prop_fts USING fts5(prop_id, text)")
        for idx in indices:
            db.execute(
                "INSERT INTO prop_fts(prop_id, text) VALUES (?, ?)",
                (str(idx), self.propositions[idx].text),
            )

        try:
            # Try AND first for precise matches
            rows = db.execute(
                "SELECT prop_id, bm25(prop_fts) AS rank "
                "FROM prop_fts WHERE prop_fts MATCH ? "
                "ORDER BY rank ASC LIMIT ?",
                (fts_query_and, len(indices)),
            ).fetchall()
            # Fall back to OR if AND returns nothing
            if not rows:
                rows = db.execute(
                    "SELECT prop_id, bm25(prop_fts) AS rank "
                    "FROM prop_fts WHERE prop_fts MATCH ? "
                    "ORDER BY rank ASC LIMIT ?",
                    (fts_query_or, len(indices)),
                ).fetchall()
        except sqlite3.OperationalError:
            db.close()
            return {}

        scores: dict[int, float] = {}
        for row in rows:
            idx = int(row[0])
            rank = float(row[1])
            scores[idx] = 1.0 / (1.0 + max(0.0, rank))

        db.close()
        return scores

    # ------------------------------------------------------------------
    # Chunk retrieval (OpenClaw hybrid search, fallback)
    # ------------------------------------------------------------------

    def _retrieve_chunks(
        self, question: str, top_k: int = 10, entity: str | None = None
    ) -> list[tuple[MemoryChunk, float]]:
        """Hybrid BM25+vector or vector-only search over raw chunks."""
        if not self.chunks or not self.chunk_embeddings:
            return []
        query_emb = self._embed_query(question)
        if self.use_bm25 and self.retrieval_config.uses_chunk_rrf:
            dense_k = self.retrieval_config.dense_candidate_k
            bm25_k = self.retrieval_config.bm25_candidate_k
            assert dense_k is not None and bm25_k is not None
            dense_ids = [
                idx
                for idx, _score in sorted(
                    (
                        (idx, cosine_similarity(query_emb, embedding))
                        for idx, embedding in enumerate(self.chunk_embeddings)
                    ),
                    key=lambda item: (-item[1], item[0]),
                )[:dense_k]
            ]
            bm25_ids = bm25_rank_ids(
                question,
                [(idx, chunk.text) for idx, chunk in enumerate(self.chunks)],
                bm25_k,
                fallback_to_or=False,
            )
            assert self.retrieval_config.rrf_constant is not None
            assert self.retrieval_config.bm25_weight is not None
            assert self.retrieval_config.dense_weight is not None
            ranked = reciprocal_rank_fusion(
                bm25_ids,
                dense_ids,
                rrf_constant=self.retrieval_config.rrf_constant,
                bm25_weight=self.retrieval_config.bm25_weight,
                dense_weight=self.retrieval_config.dense_weight,
            )
            results = [(self.chunks[idx], score) for idx, score in ranked[:top_k]]
        elif self.use_bm25:
            results = hybrid_search(
                query=question,
                chunks=self.chunks,
                chunk_embeddings=self.chunk_embeddings,
                query_embedding=query_emb,
                top_k=top_k,
                vector_weight=0.7,
                text_weight=0.3,
            )
        else:
            vec_results = vector_search(
                query_emb, self.chunk_embeddings, top_k
            )
            results = [
                (self.chunks[idx], score) for idx, score in vec_results
            ]
        if entity:
            filtered = [(c, s) for c, s in results if entity.lower() in c.text.lower()]
            if filtered:
                return filtered[:top_k]
        return results[:top_k]

    # ------------------------------------------------------------------
    # Answer generation
    # ------------------------------------------------------------------

    def _select_raw_sessions(
        self,
        propositions: list[tuple[Proposition, float]],
    ) -> list[RawSession]:
        seed_limit = (
            self.retrieval_config.seed_session_limit
            or self.retrieval_config.neighborhood_limit
            or self.top_k_chunks
        )
        seeds = []
        seed_ids = set()
        for proposition, _score in propositions:
            session_id = proposition.session_id
            if not session_id or session_id in seed_ids:
                continue
            session = self.raw_sessions.get(session_id)
            if session is None:
                continue
            seed_ids.add(session_id)
            seeds.append(session)
            if len(seeds) >= seed_limit:
                break

        radius = self.retrieval_config.adjacent_session_radius
        if radius is None:
            return seeds

        sessions_by_index = {
            session.session_index: session for session in self.raw_sessions.values()
        }
        budget = self.retrieval_config.evidence_budget_chars
        if budget is None:
            expanded = {}
            for seed in seeds:
                for session_index in range(
                    seed.session_index - radius,
                    seed.session_index + radius + 1,
                ):
                    session = sessions_by_index.get(session_index)
                    if session is not None:
                        expanded[session.session_id] = session
            return sorted(expanded.values(), key=lambda session: session.session_index)

        candidates = {}
        for seed_rank, seed in enumerate(seeds):
            for session_index in range(
                seed.session_index - radius,
                seed.session_index + radius + 1,
            ):
                session = sessions_by_index.get(session_index)
                if session is None or session.session_id in seed_ids:
                    continue
                priority = (
                    seed_rank,
                    abs(session.session_index - seed.session_index),
                    session.session_index,
                    session.session_id,
                )
                current = candidates.get(session.session_id)
                if current is None or priority < current[0]:
                    candidates[session.session_id] = (priority, session)

        admitted = list(seeds)
        for _priority, session in sorted(
            candidates.values(), key=lambda item: item[0]
        ):
            trial = sorted(
                [*admitted, session],
                key=lambda item: (item.session_index, item.session_id),
            )
            if len(self._serialize_raw_sessions(trial)) <= budget:
                admitted.append(session)
        return sorted(
            admitted,
            key=lambda session: (session.session_index, session.session_id),
        )

    def _select_raw_sessions_with_provenance(
        self,
        propositions: list[tuple[Proposition, float]],
    ) -> RawSessionSelection:
        seed_limit = (
            self.retrieval_config.seed_session_limit
            or self.retrieval_config.neighborhood_limit
            or self.top_k_chunks
        )
        seeds = []
        seed_ids = set()
        seed_ranks = []
        for proposition_rank, (proposition, _score) in enumerate(propositions, 1):
            session_id = proposition.session_id
            if not session_id or session_id in seed_ids:
                continue
            session = self.raw_sessions.get(session_id)
            if session is None:
                continue
            seed_ids.add(session_id)
            seeds.append(session)
            seed_ranks.append((session_id, proposition_rank))
            if len(seeds) >= seed_limit:
                break

        radius = self.retrieval_config.adjacent_session_radius
        if radius is None:
            return RawSessionSelection(
                seeds=tuple(seeds),
                context=(),
                selected=tuple(seeds),
                seed_ranks=tuple(seed_ranks),
                context_parents=(),
            )

        sessions_by_index = {
            session.session_index: session for session in self.raw_sessions.values()
        }
        context_by_id = {}
        for seed_rank, seed in enumerate(seeds, 1):
            for session_index in range(
                seed.session_index - radius,
                seed.session_index + radius + 1,
            ):
                session = sessions_by_index.get(session_index)
                if session is None or session.session_id in seed_ids:
                    continue
                priority = (
                    seed_rank,
                    abs(session.session_index - seed.session_index),
                    session.session_index,
                    session.session_id,
                )
                current = context_by_id.get(session.session_id)
                if current is None or priority < current[0]:
                    context_by_id[session.session_id] = (
                        priority,
                        session,
                        seed.session_id,
                    )

        context_entries = sorted(
            context_by_id.values(),
            key=lambda item: (item[1].session_index, item[1].session_id),
        )
        context = tuple(item[1] for item in context_entries)
        selected = tuple(
            sorted(
                [*seeds, *context],
                key=lambda session: (session.session_index, session.session_id),
            )
        )
        return RawSessionSelection(
            seeds=tuple(seeds),
            context=context,
            selected=selected,
            seed_ranks=tuple(seed_ranks),
            context_parents=tuple(
                (session.session_id, parent_id, priority[1])
                for priority, session, parent_id in context_entries
            ),
        )

    @staticmethod
    def _serialize_raw_session(session: RawSession) -> str:
        turn_lines = []
        for turn in session.turns:
            coordinates = f"turn={turn.turn_index}"
            if turn.dia_id is not None:
                coordinates += f" dia_id={turn.dia_id}"
            turn_lines.append(f"[{coordinates}] {turn.speaker}:\n{turn.text}")
        return (
            f"[Source session={session.session_id} "
            f"session_index={session.session_index} "
            f"timestamp={session.timestamp}]\n"
            + "\n".join(turn_lines)
            + f"\n[End source session={session.session_id}]"
        )

    @classmethod
    def _serialize_raw_sessions(cls, sessions: list[RawSession]) -> str:
        return "\n\n".join(cls._serialize_raw_session(session) for session in sessions)

    @staticmethod
    def _serialize_raw_session_v2(session: RawSession) -> str:
        turn_lines = []
        for turn in session.turns:
            coordinates = f"turn={turn.turn_index}"
            if turn.dia_id is not None:
                coordinates += f" dia_id={turn.dia_id}"
            fields = [f"speaker: {turn.speaker}", f"text: {turn.text}"]
            if turn.img_url:
                fields.append(
                    "img_url: "
                    + json.dumps(
                        list(turn.img_url),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            if turn.blip_caption is not None:
                fields.append(
                    "blip_caption: "
                    + json.dumps(turn.blip_caption, ensure_ascii=False)
                )
            if turn.query is not None:
                fields.append(
                    "query: " + json.dumps(turn.query, ensure_ascii=False)
                )
            turn_lines.append(f"[{coordinates}]\n" + "\n".join(fields))
        return (
            f"[Source session={session.session_id} "
            f"session_index={session.session_index} "
            f"timestamp={session.timestamp}]\n"
            + "\n".join(turn_lines)
            + f"\n[End source session={session.session_id}]"
        )

    def _serialize_configured_evidence(
        self, selection: RawSessionSelection
    ) -> str:
        serializer = (
            self._serialize_raw_session_v2
            if self.retrieval_config.source_schema == "locomo_exact_v2"
            else self._serialize_raw_session
        )
        if self.retrieval_config.evidence_layout != (
            "located_seeds_then_adjacent_context"
        ):
            return "\n\n".join(serializer(session) for session in selection.selected)
        located = "\n\n".join(serializer(session) for session in selection.seeds)
        adjacent = "\n\n".join(serializer(session) for session in selection.context)
        return (
            "## Located source sessions\n"
            + (located or "(none)")
            + "\n\n## Adjacent source context\n"
            + (adjacent or "(none)")
        )

    def _a5_diagnostics(
        self,
        selection: RawSessionSelection,
        evidence: str,
        reader_diagnostics: dict[str, Any],
    ) -> dict[str, Any]:
        presentation_sessions = (
            [*selection.seeds, *selection.context]
            if self.retrieval_config.evidence_layout
            == "located_seeds_then_adjacent_context"
            else list(selection.selected)
        )
        seed_ids = {session.session_id for session in selection.seeds}
        roles = [
            {
                "session_id": session.session_id,
                "role": "seed" if session.session_id in seed_ids else "context",
                "presentation_order": order,
            }
            for order, session in enumerate(presentation_sessions, 1)
        ]
        attachment_count = sum(
            len(turn.img_url)
            + int(turn.blip_caption is not None)
            + int(turn.query is not None)
            for session in selection.selected
            for turn in session.turns
        )
        return {
            "source_schema": self.retrieval_config.source_schema,
            "reader_policy": self.retrieval_config.reader_policy,
            "evidence_serializer": self.retrieval_config.evidence_serializer,
            "selected_session_ids": [s.session_id for s in selection.selected],
            "presentation_session_ids": [
                session.session_id for session in presentation_sessions
            ],
            "seed_session_ids": [s.session_id for s in selection.seeds],
            "context_session_ids": [s.session_id for s in selection.context],
            "session_roles": roles,
            "seed_ranks": [
                {"session_id": session_id, "proposition_rank": rank}
                for session_id, rank in selection.seed_ranks
            ],
            "context_parents": [
                {
                    "session_id": session_id,
                    "parent_seed_id": parent_id,
                    "distance": distance,
                }
                for session_id, parent_id, distance in selection.context_parents
            ],
            "evidence_sha256": hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
            "evidence_chars": len(evidence),
            "evidence_turns": sum(len(s.turns) for s in selection.selected),
            "attachment_metadata_count": attachment_count,
            **reader_diagnostics,
        }

    def _focus_raw_turns(
        self,
        question: str,
        sessions: list[RawSession],
    ) -> tuple[str, dict[str, Any]]:
        """Rank exact turns within the frozen A3 session set for drafting."""
        records = [
            (session, turn)
            for session in sessions
            for turn in session.turns
            if turn.text.strip()
        ]
        limit = self.retrieval_config.focus_turn_limit or 24
        radius = self.retrieval_config.focus_turn_radius or 0
        if not records or limit < 1:
            evidence = self._serialize_raw_sessions(sessions)
            return evidence, {
                "focus_fallback": "full_evidence",
                "focus_turns": sum(len(session.turns) for session in sessions),
                "focus_evidence_sha256": hashlib.sha256(
                    evidence.encode("utf-8")
                ).hexdigest(),
            }

        dense_ids = []
        query_embedding = self._embed_query(question)
        dense_scores = {}
        for record_index, (session, turn) in enumerate(records):
            embedding = self._raw_turn_embeddings.get(
                (session.session_id, turn.turn_index)
            )
            if embedding is not None:
                dense_scores[record_index] = cosine_similarity(
                    query_embedding, embedding
                )
        if dense_scores:
            dense_ids = [
                record_index
                for record_index, _score in sorted(
                    dense_scores.items(), key=lambda item: (-item[1], item[0])
                )[:50]
            ]
        bm25_ids = bm25_rank_ids(
            question,
            [(record_index, turn.text) for record_index, (_session, turn) in enumerate(records)],
            50,
            fallback_to_or=True,
        )
        ranked = reciprocal_rank_fusion(bm25_ids, dense_ids)
        if not ranked:
            seed_limit = self.retrieval_config.seed_session_limit or 5
            fallback_sessions = sessions[:seed_limit]
            evidence = self._serialize_raw_sessions(fallback_sessions)
            return evidence, {
                "focus_fallback": "leading_sessions",
                "focus_turns": sum(len(session.turns) for session in fallback_sessions),
                "focus_evidence_sha256": hashlib.sha256(
                    evidence.encode("utf-8")
                ).hexdigest(),
            }

        selected_coordinates = set()
        positions = {
            (session.session_id, turn.turn_index): index
            for index, (session, turn) in enumerate(records)
        }
        for record_index, _score in ranked[:limit]:
            session, turn = records[record_index]
            for turn_index in range(
                max(0, turn.turn_index - radius), turn.turn_index + radius + 1
            ):
                if (session.session_id, turn_index) in positions:
                    selected_coordinates.add((session.session_id, turn_index))

        focused_sessions = []
        for session in sessions:
            turns = tuple(
                turn
                for turn in session.turns
                if (session.session_id, turn.turn_index) in selected_coordinates
            )
            if turns:
                focused_sessions.append(
                    RawSession(
                        session.session_id,
                        session.session_index,
                        session.timestamp,
                        turns,
                    )
                )
        evidence = self._serialize_raw_sessions(focused_sessions)
        return evidence, {
            "focus_fallback": None,
            "focus_turns": len(selected_coordinates),
            "focus_session_ids": [session.session_id for session in focused_sessions],
            "focus_evidence_sha256": hashlib.sha256(
                evidence.encode("utf-8")
            ).hexdigest(),
        }

    @staticmethod
    def _source_ids(sessions: list[RawSession]) -> set[str]:
        identifiers = {session.session_id for session in sessions}
        identifiers.update(
            turn.dia_id
            for session in sessions
            for turn in session.turns
            if turn.dia_id is not None
        )
        return identifiers

    @classmethod
    def _source_citation_aliases(cls, sessions: list[RawSession]) -> dict[str, str]:
        """Normalize explicit citation coordinates without guessing their provenance.

        Readers sometimes copy both displayed coordinates into one citation, e.g.
        ``session_17 dia_id=D17:23``. Accept that pair only when the turn actually
        belongs to that session; a valid session cannot rescue an invalid turn.
        """
        aliases = {identifier: identifier for identifier in cls._source_ids(sessions)}
        for session in sessions:
            aliases[f"session={session.session_id}"] = session.session_id
            for turn in session.turns:
                if turn.dia_id is None:
                    continue
                aliases[f"dia_id={turn.dia_id}"] = turn.dia_id
                aliases[f"{session.session_id} dia_id={turn.dia_id}"] = turn.dia_id
                aliases[f"session={session.session_id} dia_id={turn.dia_id}"] = turn.dia_id
        return aliases

    @staticmethod
    def _validated_claims(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
        claims = payload.get(key, [])
        if not isinstance(claims, list):
            return []
        return [claim for claim in claims if isinstance(claim, dict)]

    def _generate_a6_draft(
        self,
        question: str,
        focused_evidence: str,
        entity: str | None,
        client: OpenAI,
        model: str,
        behavior: CompletionBehavior,
    ) -> dict[str, Any]:
        entity_rule = (
            f"The requested subject is {entity}. Do not transfer facts from anyone else."
            if entity
            else "Resolve the requested subject exactly from the question and records."
        )
        prompt = f"""Draft an answer using ONLY the exact source turns below.
Generated retrieval facts and similarity scores are not evidence.

{focused_evidence}

Question: {question}

Rules:
1. {entity_rule}
2. Identify the exact requested predicate, event, scope, plurality, and time constraint.
3. For list, plural, or count questions, include every distinct supported value of that
   exact predicate. Do not include related biography, activities, or attributes.
4. For a single-value question, return only the requested value. For an inference,
   return the conclusion and at most one necessary supporting clause.
5. Every atomic claim must cite one or more displayed session IDs or dia_ids.
6. Actor, event, object, participant, attribute, and time must belong together.
7. Resolve relative dates against the cited source session timestamp and state the
   requested absolute date, year, or interval without inventing extra precision.
8. If no source satisfies all constraints in the question, answer exactly "None".
9. Answer in the same language as the question. Do not include citations in answer.

Return JSON: {{"answer": "minimal complete answer or None", "claims": [
  {{"text": "one answer item", "supporting_sources": ["dia_id or session_id"]}}
], "abstained": true or false}}"""
        return _complete_answer_payload(client, model, prompt, behavior)

    def _verify_a6_draft(
        self,
        question: str,
        full_evidence: str,
        draft: dict[str, Any],
        client: OpenAI,
        model: str,
        behavior: CompletionBehavior,
    ) -> dict[str, Any]:
        prompt = f"""Act as an evidence verifier and answer reviser.
Use ONLY the exact source sessions below. Generated navigation facts, benchmark labels,
and reference answers are unavailable and must not be inferred.

{full_evidence}

Question: {question}
Draft JSON: {json.dumps(draft, ensure_ascii=False, separators=(',', ':'))}

Tasks:
1. Check each draft claim against its cited source and the complete records. The actor,
   event, object, participant, attribute, and time must all match the question.
2. Remove unsupported, out-of-scope, duplicate, wrong-person, and wrong-event claims.
3. Re-scan all records for omitted values of the exact requested predicate and add every
   directly supported missing item. Do not add merely related facts.
4. Resolve relative dates using the timestamp of the supporting session. State the
   requested absolute precision directly; do not answer only "last year" or "day before".
5. If all constraints of the requested fact or premise are unsupported, answer "None".
6. Keep the final answer minimal but complete. Do not put source IDs in the answer.
7. Every final atomic claim must cite displayed session IDs or dia_ids.

Return JSON: {{"answer": "minimal complete final answer or None",
"verified_claims": [{{"text": "one verified item", "supporting_sources": ["id"]}}],
"removed_claims": ["unsupported draft item"],
"abstained": true or false, "verdict": "accepted or revised or abstained"}}"""
        return _complete_answer_payload(client, model, prompt, behavior)

    def _generate_answer_a6(
        self,
        question: str,
        sessions: list[RawSession],
        entity: str | None,
        client: OpenAI,
        model: str,
        behavior: CompletionBehavior | None = None,
    ) -> tuple[str, dict[str, Any]]:
        behavior = behavior or CompletionBehavior(
            max_output_tokens=500,
            json_mode=True,
            temperature=0.1,
            require_json_answer=True,
        )
        full_evidence = self._serialize_raw_sessions(sessions)
        focused_evidence, focus_diagnostics = self._focus_raw_turns(question, sessions)
        draft = self._generate_a6_draft(
            question, focused_evidence, entity, client, model, behavior
        )
        draft_answer = draft["answer"].strip()
        valid_ids = self._source_ids(sessions)
        citation_aliases = self._source_citation_aliases(sessions)
        draft_claims = self._validated_claims(draft, "claims")

        try:
            verified = self._verify_a6_draft(
                question, full_evidence, draft, client, model, behavior
            )
        except Exception as err:
            fallback_claims = []
            fallback_ids = []
            invalid_ids = []
            for claim in draft_claims:
                sources = claim.get("supporting_sources", [])
                if not isinstance(sources, list):
                    sources = []
                normalized = [
                    citation_aliases.get(str(source).strip(), str(source))
                    for source in sources
                    if isinstance(source, (str, int))
                ]
                valid_sources = [source for source in normalized if source in valid_ids]
                invalid_ids.extend(
                    source for source in normalized if source not in valid_ids
                )
                text = claim.get("text")
                if isinstance(text, str) and text.strip() and valid_sources:
                    fallback_claims.append(claim)
                    fallback_ids.extend(valid_sources)
            abstained = draft_answer == "None" or not fallback_claims
            if abstained:
                fallback_answer = "None"
                fallback_ids = []
            else:
                fallback_answer = ", ".join(
                    str(claim["text"]).strip() for claim in fallback_claims
                )
            return fallback_answer, {
                **focus_diagnostics,
                "reader_calls": 2,
                "draft_claim_count": len(draft_claims),
                "verified_claim_count": len(fallback_claims),
                "removed_claim_count": 0,
                "added_claim_count": 0,
                "cited_source_ids": list(dict.fromkeys(fallback_ids)),
                "invalid_citation_count": len(invalid_ids),
                "verifier_status": "error",
                "verifier_error": redact_credentials(str(err)),
                "verifier_verdict": "draft_fallback",
                "answer_changed": fallback_answer != draft["answer"].strip(),
                "abstained": abstained,
            }

        answer = verified["answer"].strip()
        claims = self._validated_claims(verified, "verified_claims")
        cited_ids = []
        invalid_ids = []
        valid_claims = []
        for claim in claims:
            sources = claim.get("supporting_sources", [])
            if not isinstance(sources, list):
                sources = []
            normalized = [
                citation_aliases.get(str(source).strip(), str(source))
                for source in sources if isinstance(source, (str, int))
            ]
            valid_sources = [source for source in normalized if source in valid_ids]
            invalid_ids.extend(source for source in normalized if source not in valid_ids)
            text = claim.get("text")
            if isinstance(text, str) and text.strip() and valid_sources:
                valid_claims.append(
                    {
                        **claim,
                        "text": text.strip(),
                        "supporting_sources": valid_sources,
                    }
                )
                cited_ids.extend(valid_sources)

        abstained = bool(verified.get("abstained")) or answer == "None"
        if abstained or not valid_claims:
            answer = "None"
            valid_claims = []
            cited_ids = []
            abstained = True
        else:
            answer = ", ".join(claim["text"] for claim in valid_claims)
        removed = verified.get("removed_claims", [])
        if not isinstance(removed, list):
            removed = []
        draft_texts = {
            claim.get("text", "").strip()
            for claim in draft_claims
            if isinstance(claim.get("text"), str)
        }
        final_texts = {claim["text"] for claim in valid_claims}
        return answer, {
            **focus_diagnostics,
            "reader_calls": 2,
            "draft_claim_count": len(draft_claims),
            "verified_claim_count": len(valid_claims),
            "removed_claim_count": len(removed),
            "added_claim_count": len(final_texts - draft_texts),
            "cited_source_ids": list(dict.fromkeys(cited_ids)),
            "invalid_citation_count": len(invalid_ids),
            "verifier_status": "ok",
            "verifier_verdict": str(verified.get("verdict", "revised")),
            "answer_changed": answer != draft_answer,
            "abstained": abstained,
        }

    @staticmethod
    def _generate_answer_from_raw_sessions(
        question: str,
        sessions: list[RawSession],
        entity: str | None,
        client: OpenAI,
        model: str,
        *,
        is_inferential: bool = False,
        is_temporal: bool = False,
        single_user: bool = False,
        behavior: CompletionBehavior | None = None,
        evidence_override: str | None = None,
    ) -> str:
        evidence = evidence_override or PropMemSystem._serialize_raw_sessions(sessions)

        if single_user:
            entity_rule = (
                "The question is about the USER's information. The assistant's "
                "responses provide context."
            )
        elif entity:
            entity_rule = (
                f"ONLY use evidence about {entity}. Do not attribute another "
                f"person's experiences to {entity}."
            )
        else:
            entity_rule = "Use evidence about the person asked about."

        if is_inferential:
            evidence_rule = (
                "This is an inference question. Draw only conclusions supported "
                "by the source turns, and give a direct brief answer."
            )
        else:
            evidence_rule = (
                "Answer only when the requested fact is stated or clearly implied "
                "by the source turns; otherwise answer None."
            )
        temporal_rule = (
            " Pay particular attention to dates and ordering."
            if is_temporal
            else ""
        )
        prompt = f"""Answer the question using ONLY the exact source conversation sessions below.

{evidence}

Question: {question}

Rules:
1. Reason step by step from the exact source turns.
2. {entity_rule}
3. {evidence_rule}{temporal_rule}
4. Give only the direct answer, with no filler or explanation.
5. For dates, resolve relative references using the source session timestamp.
6. Answer in the SAME LANGUAGE as the question.

Return JSON: {{"reasoning": "brief reasoning grounded in source turns", \
"answer": "direct answer"}}"""
        behavior = behavior or CompletionBehavior(
            max_output_tokens=500,
            json_mode=True,
            temperature=0.1,
            require_json_answer=True,
        )
        return _complete_answer(client, model, prompt, behavior)

    def _generate_answer_from_exact_source(
        self,
        question: str,
        selection: RawSessionSelection,
        entity: str | None,
        client: OpenAI,
        model: str,
        *,
        single_user: bool = False,
        behavior: CompletionBehavior | None = None,
    ) -> tuple[str, dict[str, Any]]:
        evidence = self._serialize_configured_evidence(selection)
        if single_user:
            entity_rule = (
                "The question concerns the user's information; assistant turns are "
                "context, not facts about the user unless the user confirms them."
            )
        elif entity:
            entity_rule = (
                f"Use facts about {entity} only; do not transfer another person's "
                f"experience, preference, or action to {entity}."
            )
        else:
            entity_rule = (
                "Resolve the person or event from the question and source turns."
            )
        prompt = f"""Answer the question using ONLY the exact source records below.
The records preserve source text and, when present, source attachment metadata. \
They do not provide image pixels. Generated navigation facts are not evidence.

{evidence}

Question: {question}

Rules:
1. {entity_rule}
2. Determine the answer obligation from the question itself. Never use a benchmark \
category, expected answer, question ID, or evaluator feedback.
3. For list or plural questions, scan every displayed source block and return every \
distinct supported item within the requested scope. Deduplicate; add nothing unsupported.
4. For why/how/would/could/likely questions, give the conclusion plus one concise \
rationale grounded in the displayed source.
5. For temporal questions, anchor relative language to that turn's session timestamp, \
verify event identity, and preserve the source's precision.
6. For multi-event questions, distinguish actor, action, object, participant, and time \
before combining evidence. Adjacent context is not automatically about the located event.
7. If the requested fact or a required inference premise is absent, answer exactly \
"None". Topic similarity, another person, or another event is not support.
8. Answer in the same language as the question. Be concise but complete.
9. supporting_sources must contain only displayed session IDs or dia_ids that directly \
support the answer. If abstaining, use an empty list.

Return JSON: {{"answer": "concise complete answer or None", \
"supporting_sources": ["session_id or dia_id"], \
"abstained": true or false}}"""
        behavior = behavior or CompletionBehavior(
            max_output_tokens=500,
            json_mode=True,
            temperature=0.1,
            require_json_answer=True,
        )
        payload = _complete_answer_payload(client, model, prompt, behavior)
        answer = payload["answer"]
        cited = payload.get("supporting_sources", [])
        if not isinstance(cited, list):
            cited = []
        cited = [str(item) for item in cited if isinstance(item, (str, int))]
        valid_ids = {session.session_id for session in selection.selected}
        valid_ids.update(
            turn.dia_id
            for session in selection.selected
            for turn in session.turns
            if turn.dia_id is not None
        )
        valid_citations = [source for source in cited if source in valid_ids]
        invalid_citations = [source for source in cited if source not in valid_ids]
        diagnostics = {
            "cited_source_ids": valid_citations,
            "invalid_citation_count": len(invalid_citations),
            "abstained": bool(payload.get("abstained")) or answer.strip() == "None",
        }
        return answer, diagnostics

    @staticmethod
    def _generate_answer(
        question: str,
        propositions: list[tuple[Proposition, float]],
        chunks: list[tuple[MemoryChunk, float]],
        entity: str | None,
        client: OpenAI,
        model: str,
        is_inferential: bool = False,
        single_user: bool = False,
        behavior: CompletionBehavior | None = None,
    ) -> str:
        """Generate answer using CoT over propositions + chunks."""
        # Build entity section
        if entity and propositions:
            prop_lines = []
            for p, _score in propositions:
                prop_lines.append(f"- [{p.date}] {p.text}")
            entity_section = f"Known facts about {entity}:\n" + "\n".join(prop_lines)
        elif propositions:
            prop_lines = []
            for p, _score in propositions:
                prop_lines.append(f"- [{p.date}] {p.text}")
            entity_section = "Known facts from conversation:\n" + "\n".join(prop_lines)
        else:
            entity_section = "Known facts: (none extracted)"

        # Build chunk section
        if chunks:
            chunk_text = "\n---\n".join(c.text for c, _s in chunks)
            chunks_section = f"Additional conversation context:\n{chunk_text}"
        else:
            chunks_section = ""

        # Select prompt based on conversation type
        if single_user:
            prompt_template = (
                ANSWER_PROMPT_SINGLE_USER_INFERENTIAL
                if is_inferential
                else ANSWER_PROMPT_SINGLE_USER
            )
            prompt = prompt_template.format(
                entity_section=entity_section,
                chunks_section=chunks_section,
                question=question,
            )
        else:
            entity_name = entity if entity else "the person asked about"
            prompt_template = (
                ANSWER_PROMPT_INFERENTIAL if is_inferential else ANSWER_PROMPT
            )
            prompt = prompt_template.format(
                entity_section=entity_section,
                chunks_section=chunks_section,
                question=question,
                entity_name=entity_name,
            )

        if behavior is None:
            try:
                reader_max_tokens = int(
                    os.environ.get("READER_MAX_TOKENS", "16384")
                )
            except ValueError as err:
                raise RuntimeError("READER_MAX_TOKENS must be an integer") from err
            if reader_max_tokens <= 0:
                raise RuntimeError("READER_MAX_TOKENS must be positive")
            behavior = CompletionBehavior(
                max_output_tokens=reader_max_tokens,
                json_mode=False,
                temperature=None,
                retry_delays=(0, 2, 4, 8),
            )
        return _complete_answer(client, model, prompt, behavior)

    # ------------------------------------------------------------------
    # v4: unified question classifier
    # ------------------------------------------------------------------

    def _classify_question(
        self,
        question: str,
        client: OpenAI,
        model: str,
    ) -> dict:
        """Classify question via LLM: entity, is_inferential, is_temporal.

        Falls back to v3 heuristics on error.
        """
        entities_str = ", ".join(self.entity_names) if self.entity_names else "unknown"
        prompt = CLASSIFY_PROMPT.format(entities=entities_str, question=question)

        try:
            response = client.chat.completions.create(
                **chat_completion_kwargs(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_output_tokens=80,
                    json_mode=True,
                    temperature=0,
                )
            )
            content = response.choices[0].message.content or ""
            result = json.loads(content)

            # Validate entity against known names
            raw_entity = result.get("entity")
            entity = None
            if raw_entity and isinstance(raw_entity, str):
                for name in self.entity_names:
                    if name.lower() == raw_entity.lower():
                        entity = name
                        break

            return {
                "entity": entity,
                "is_inferential": bool(result.get("is_inferential", False)),
                "is_temporal": bool(result.get("is_temporal", False)),
            }
        except Exception as err:
            error = redact_credentials(str(err))
            print(f"  Classifier error (falling back to heuristics): {error}")
            return {
                "entity": self._identify_entity(question),
                "is_inferential": self._is_inferential(question),
                "is_temporal": False,
            }

    # ------------------------------------------------------------------
    # v4: knowledge update handling (contradiction detection)
    # ------------------------------------------------------------------

    def _apply_knowledge_updates(
        self,
        props: list[tuple[Proposition, float]],
    ) -> list[tuple[Proposition, float]]:
        """Penalize older propositions contradicted by newer same-entity props.

        For same-entity propositions with cosine similarity >0.85 (same topic),
        the older one gets a 30% score penalty. O(n^2) only within top-k
        retrieved props (30 items max = 450 dot products).
        """
        if len(props) < 2:
            return props

        # Build local embeddings for the retrieved props
        texts = [p.text for p, _ in props]
        embs = embed_texts(
            texts, model=self.embedding_model, client=self.embedding_client
        )

        penalties: dict[int, float] = {}
        for i in range(len(props)):
            for j in range(i + 1, len(props)):
                pi, si = props[i]
                pj, sj = props[j]
                if pi.entity.lower() != pj.entity.lower():
                    continue
                sim = cosine_similarity(embs[i], embs[j])
                if sim > 0.85:
                    # Penalize the older one
                    if pi.date_ordinal < pj.date_ordinal:
                        penalties[i] = penalties.get(i, 0) + 0.30
                    elif pj.date_ordinal < pi.date_ordinal:
                        penalties[j] = penalties.get(j, 0) + 0.30

        if not penalties:
            return props

        result = []
        for idx, (p, score) in enumerate(props):
            penalty = min(penalties.get(idx, 0), 0.60)  # cap total penalty
            result.append((p, score * (1.0 - penalty)))
        result.sort(key=lambda x: x[1], reverse=True)
        return result

    # ------------------------------------------------------------------
    # v4: unified answer generation
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_answer_v4(
        question: str,
        propositions: list[tuple[Proposition, float]],
        chunks: list[tuple[MemoryChunk, float]],
        entity: str | None,
        client: OpenAI,
        model: str,
        is_inferential: bool = False,
        is_temporal: bool = False,
        single_user: bool = False,
        behavior: CompletionBehavior | None = None,
    ) -> str:
        """Generate answer using the unified v4 prompt template."""
        # Build entity section
        if entity and propositions:
            prop_lines = [f"- [{p.date}] {p.text}" for p, _ in propositions]
            entity_section = f"Known facts about {entity}:\n" + "\n".join(prop_lines)
        elif propositions:
            prop_lines = [f"- [{p.date}] {p.text}" for p, _ in propositions]
            entity_section = "Known facts from conversation:\n" + "\n".join(prop_lines)
        else:
            entity_section = "Known facts: (none extracted)"

        # Build chunk section
        if chunks:
            chunk_text = "\n---\n".join(c.text for c, _ in chunks)
            chunks_section = f"Additional conversation context:\n{chunk_text}"
        else:
            chunks_section = ""

        # Dynamic sections based on classification
        if entity and not single_user:
            entity_constraint = (
                f"ONLY use facts about {entity}. Do NOT attribute another "
                f"person's experiences to {entity}."
            )
        elif single_user:
            entity_constraint = (
                "The question is about the USER's information. "
                "The assistant's responses provide context."
            )
        else:
            entity_constraint = "Use facts about the person asked about."

        if is_inferential:
            answer_style = (
                "This is an INFERENCE question — reason from known facts, "
                "interests, personality, and circumstances. "
                "For 'Would...' questions: reason from stated preferences. "
                "Give a direct answer: 'Yes', 'No', 'Likely yes', 'Likely no', "
                "or a brief factual phrase."
            )
            none_rule = (
                "7. ALWAYS provide an answer — NEVER say 'None'. "
                "These questions always have an answer that can be inferred."
            )
        else:
            answer_style = (
                "ONLY answer if the specific fact is DIRECTLY stated in evidence. "
                "Do NOT guess or construct answers from vague evidence."
            )
            none_rule = (
                "7. If the answer is not clearly stated in the evidence, "
                "say 'None'"
            )

        classification_info = ""
        if is_temporal:
            classification_info = (
                "Note: This is a TEMPORAL question. "
                "Pay attention to dates and time ordering."
            )

        prompt = ANSWER_PROMPT_V4.format(
            entity_section=entity_section,
            chunks_section=chunks_section,
            question=question,
            classification_info=classification_info,
            entity_constraint=entity_constraint,
            answer_style=answer_style,
            none_rule=none_rule,
        )

        behavior = behavior or CompletionBehavior(
            max_output_tokens=500,
            json_mode=True,
            temperature=0.1,
            require_json_answer=True,
        )
        return _complete_answer(client, model, prompt, behavior)

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        llm_client: OpenAI | None = None,
        llm_model: str | None = None,
    ) -> dict[str, Any]:
        """Answer with entity-centric proposition retrieval + CoT.

        Pipeline:
          1. Identify target entity (string matching or LLM classifier)
          2. Retrieve entity-filtered propositions
          3. Retrieve raw chunks (broader context)
          4. CoT answer with structured evidence
        """
        if not question.strip():
            return {
                "answer": "None",
                "entity": None,
                "num_propositions": 0,
                "num_chunks": 0,
            }

        if llm_client is None:
            llm_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        if not llm_model:
            llm_model = os.environ.get("LLM_MODEL", "gpt-4.1")

        # Step 1: Identify entity, question type, and conversation type
        _generic = {"user", "assistant", "system", "bot", "ai"}
        single_user = all(n.lower() in _generic for n in self.entity_names)

        if self.use_llm_classifier:
            classification = self._classify_question(
                question, llm_client, llm_model
            )
            entity = classification["entity"]
            inferential = classification["is_inferential"]
            is_temporal = classification["is_temporal"]
        else:
            entity = self._identify_entity(question)
            inferential = self._is_inferential(question)
            is_temporal = False

        # Step 2: Retrieve entity-filtered propositions
        # Increase top_k when chunks are disabled to compensate
        prop_k = self.top_k_props
        if not self.use_chunks:
            prop_k = int(prop_k * 1.5)

        props = []
        if self.use_propositions:
            props = self._retrieve_propositions(
                question, entity=entity, top_k=prop_k, is_temporal=is_temporal
            )

        # Knowledge update handling: penalize older contradicted propositions
        if self.use_knowledge_updates and props and entity:
            props = self._apply_knowledge_updates(props)

        if self.retrieval_config.uses_raw_session_evidence:
            uses_versioned_source = self.retrieval_config.source_schema is not None
            uses_query_policy = (
                self.retrieval_config.reader_policy == "query_obligations_v1"
            )
            uses_draft_verify = (
                self.retrieval_config.reader_policy == "complete_draft_v1"
            )
            selection = (
                self._select_raw_sessions_with_provenance(props)
                if uses_versioned_source
                else None
            )
            raw_sessions = (
                list(selection.selected) if selection else self._select_raw_sessions(props)
            )
            if not raw_sessions:
                result = {
                    "answer": "None",
                    "entity": entity,
                    "num_propositions": len(props),
                    "num_chunks": 0,
                    "num_raw_sessions": 0,
                    "raw_session_ids": [],
                    "is_inferential": inferential,
                }
                if uses_versioned_source:
                    result["answer_diagnostics"] = {
                        "source_schema": self.retrieval_config.source_schema,
                        "reader_policy": self.retrieval_config.reader_policy,
                        "selected_session_ids": [],
                        "seed_session_ids": [],
                        "context_session_ids": [],
                        "abstained": True,
                        "invalid_citation_count": 0,
                    }
                return result
            if selection is not None:
                evidence = self._serialize_configured_evidence(selection)
                if uses_query_policy:
                    answer, reader_diagnostics = (
                        self._generate_answer_from_exact_source(
                            question,
                            selection,
                            entity,
                            llm_client,
                            llm_model,
                            single_user=single_user,
                            behavior=self.answer_behavior,
                        )
                    )
                elif uses_draft_verify:
                    answer, reader_diagnostics = self._generate_answer_a6(
                        question,
                        raw_sessions,
                        entity,
                        llm_client,
                        llm_model,
                        behavior=self.answer_behavior,
                    )
                else:
                    answer = self._generate_answer_from_raw_sessions(
                        question,
                        raw_sessions,
                        entity,
                        llm_client,
                        llm_model,
                        is_inferential=inferential,
                        is_temporal=is_temporal,
                        single_user=single_user,
                        behavior=self.answer_behavior,
                        evidence_override=evidence,
                    )
                    reader_diagnostics = {
                        "cited_source_ids": [],
                        "invalid_citation_count": 0,
                        "abstained": answer.strip() == "None",
                    }
                answer_diagnostics = self._a5_diagnostics(
                    selection, evidence, reader_diagnostics
                )
            else:
                answer = self._generate_answer_from_raw_sessions(
                    question,
                    raw_sessions,
                    entity,
                    llm_client,
                    llm_model,
                    is_inferential=inferential,
                    is_temporal=is_temporal,
                    single_user=single_user,
                    behavior=self.answer_behavior,
                )
                answer_diagnostics = None
            for prefix in ("Answer:", "A:", "answer:"):
                if answer.startswith(prefix):
                    answer = answer[len(prefix) :].strip()
            result = {
                "answer": answer,
                "entity": entity,
                "num_propositions": len(props),
                "num_chunks": 0,
                "num_raw_sessions": len(raw_sessions),
                "raw_session_ids": [session.session_id for session in raw_sessions],
                "is_inferential": inferential,
            }
            if answer_diagnostics is not None:
                result["answer_diagnostics"] = answer_diagnostics
            return result

        # Step 3: Retrieve raw chunks (more chunks for single-user since
        # entity filtering doesn't apply and chunks provide broader context)
        chunk_k = self.top_k_chunks
        if single_user:
            chunk_k *= 2
        if not self.use_propositions:
            chunk_k = max(chunk_k, 10)

        chunks = []
        if self.use_chunks:
            chunks = self._retrieve_chunks(question, top_k=chunk_k, entity=entity)

        # Step 4: Generate answer (route to appropriate prompt)
        if self.use_llm_classifier:
            answer = self._generate_answer_v4(
                question,
                props,
                chunks,
                entity,
                llm_client,
                llm_model,
                is_inferential=inferential,
                is_temporal=is_temporal,
                single_user=single_user,
                behavior=self.answer_behavior,
            )
        else:
            answer = self._generate_answer(
                question,
                props,
                chunks,
                entity,
                llm_client,
                llm_model,
                is_inferential=inferential,
                single_user=single_user,
                behavior=self.answer_behavior,
            )

        # Clean common prefixes
        for prefix in ("Answer:", "A:", "answer:"):
            if answer.startswith(prefix):
                answer = answer[len(prefix) :].strip()

        return {
            "answer": answer,
            "entity": entity,
            "num_propositions": len(props),
            "num_chunks": len(chunks),
            "is_inferential": inferential,
        }
