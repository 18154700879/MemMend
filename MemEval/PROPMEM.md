# PropMem

PropMem is a simple yet effective proposition-based memory system. It extends [OpenClaw](https://docs.openclaw.ai/concepts/memory)'s chunk-and-search infrastructure with three layers: LLM-extracted propositions, entity-filtered retrieval, and chain-of-thought answer generation.

## Base: OpenClaw

OpenClaw chunks conversations into ~400-token markdown segments with 80-token overlap, indexed into SQLite with both BM25 full-text search and vector embeddings. The unchanged default retrieval merges the two signals (weighted 0.7 vector / 0.3 BM25 for chunks, 0.8 / 0.2 for propositions). No LLM calls at ingestion — only at query time when top-K chunks are fed to the model.

## What PropMem Adds

**1. Proposition extraction (at ingestion)**
For each conversation session, an LLM extracts atomic facts as date-stamped `{entity, fact}` pairs — e.g. "[7 May 2023] Caroline went to the LGBTQ support group". Each proposition is ~25 words vs ~100 words per raw chunk. The extraction prompt covers both social facts (hobbies, relationships, feelings) and technical content (parameters, configurations, specifications), with instructions to preserve exact values verbatim. A `_recover_partial_json()` fallback handles truncated LLM output.

**2. Entity-filtered retrieval (at query time)**
The target entity is identified from the question via word-boundary matching, then both proposition and chunk search are scoped to that entity only. This prevents cross-person contamination — the dominant error mode in base OpenClaw for multi-person conversations. Propositions are deduplicated (case-insensitive, punctuation-stripped) so the top-30 slots contain diverse facts rather than near-identical repeats. BM25 falls back from AND to OR queries when the strict match returns zero results.

**3. Chain-of-thought answer generation**
Structured JSON output with `{reasoning, answer}` fields forces the model to cite specific evidence before committing to an answer. Prompt rules enforce entity discipline ("ONLY use facts about {entity_name}", "If not clearly stated, say None"). An `_is_inferential()` detector routes questions like "would X prefer..." to a specialized prompt that reasons from known facts and preferences rather than requiring literal evidence. All prompts include "Answer in the SAME LANGUAGE as the question" for multilingual support.

## Evaluation profiles

The gateway runner provides three explicit execution profiles without changing retrieval:

```bash
PROPMEM_PROFILE=published \
  scripts/run_propmem_locomo_gateway_foreground.sh --probe-only
PROPMEM_PROFILE=published_concurrent \
  scripts/run_propmem_locomo_gateway_foreground.sh --probe-only
PROPMEM_PROFILE=internal_gateway \
  scripts/run_propmem_locomo_gateway_foreground.sh --probe-only
```

`published` and `published_concurrent` use shared `gpt-4.1-mini` extraction and
answering, `text-embedding-3-small`, and the `gpt-5.2` Judge with the published
request behavior. The former is serial; the latter schedules Reader and Judge at
concurrency 10. `internal_gateway` uses `gpt-5.4-mini`, `userprofile_reader_3`,
`userprofile_gotchas`, and `gpt-5.2`. All retain the same gateway URL and
role-specific credential pools. A missing literal published deployment fails the
probe; it is never replaced by an internal alias.

## A1: rank-based fusion

Retrieval selection is independent of the execution profile. `weighted` remains
the default. A1 replaces both proposition and raw-chunk score fusion with equal-weight
RRF over independently retrieved BM25 Top-50 and dense Top-50 candidates:

```bash
PROPMEM_PROFILE=published_concurrent \
PROPMEM_RETRIEVAL=a1_rrf \
  scripts/run_propmem_locomo_gateway_foreground.sh --max-questions 5
```

A1 uses one-based ranks, `1 / (60 + rank)` contributions, and ascending stable IDs
to break exact score ties. It retains the final Top-30 propositions and Top-3 raw
chunks. It does not add raw neighborhoods, query decomposition, MMR, reranking,
generated notes, prompt changes, or network retry changes. The published profiles
remain frozen controls; A1 is a separately fingerprinted retrieval ablation.

## A2: exact raw-session evidence

A2 preserves A1 proposition RRF but treats propositions only as navigation. It maps
ranked proposition hits through their extraction `session_id`, takes the first three
distinct mapped sessions, and gives the Reader only the exact original turns from
those sessions:

```bash
PROPMEM_PROFILE=published_concurrent \
PROPMEM_RETRIEVAL=a2_raw_sessions \
  scripts/run_propmem_locomo_gateway_foreground.sh --max-questions 5
```

The highest-ranked proposition establishes session order; duplicate or unmapped
session IDs are skipped without score aggregation or heuristic recovery. Proposition
text and independently retrieved chunks are absent from the Reader prompt. A whole
session is the exact extraction-source envelope available under the current extractor;
this does not claim that every turn supports the proposition. A2 adds no query
decomposition, MMR, reranking, generated notes, extraction changes, or network
changes, and is fingerprinted separately from weighted and A1.

## A3: expanded raw-session coverage

A3 keeps A2's raw-only Reader boundary but expands navigation coverage. It selects the
first five distinct valid source sessions represented by ranked proposition hits, then
includes each seed's exact `session_index - 1`, seed, and `session_index + 1` sessions:

```bash
PROPMEM_PROFILE=published_concurrent \
PROPMEM_RETRIEVAL=a3_raw_sessions_adjacent \
  scripts/run_propmem_locomo_gateway_foreground.sh --max-questions 5
```

Missing session indices are not crossed or replaced. Overlapping windows are deduplicated,
and the resulting exact raw sessions are presented to the Reader in ascending source
session order, with a maximum of 15 sessions. A session first included as a neighbor can
still count later as a ranked seed and expand its own neighborhood. A2 remains the frozen
three-session control. A3 does not aggregate session scores, alter the Top-30 proposition
pool, truncate evidence, or change prompts, models, extraction, concurrency, retries, or
network behavior. Adjacent sessions are raw context envelopes, not claims that every turn
directly supports the proposition hit.

## A4: budgeted adjacent raw sessions

A4 keeps A3's proposition RRF, first five distinct valid seed sessions, exact radius-1
neighbor candidates, and raw-only Reader boundary. It reduces adjacent-context cost with
a frozen 16,000-character evidence budget:

```bash
PROPMEM_PROFILE=published_concurrent \
PROPMEM_RETRIEVAL=a4_raw_sessions_budgeted \
  scripts/run_propmem_locomo_gateway_foreground.sh --max-questions 5
```

The five seeds are always retained, even when their canonical serialized blocks already
exceed the budget. Unique non-seed neighbors retain their best parent and are considered
by parent seed rank, distance, source index, then session ID. A candidate is admitted
only when the complete chronologically joined evidence fits; an oversized candidate is
skipped without preventing a later smaller candidate from being tested. Sessions and
turns are never truncated. The Reader receives admitted blocks in source-index order.
The budget measures the exact headers, coordinates, timestamps, turn text, end markers,
and separators inserted into the prompt. It is a deterministic character budget, not an
exact model-token ceiling. A3 remains unchanged as the unbudgeted control.

## Cost

Each question prompt uses ~30 propositions (~1,000 tokens) + 3 fallback chunks (~1,200 tokens) + template (~300 tokens) ≈ 2,500 tokens. Total across the full LoCoMo benchmark (1,986 QA pairs, 10 conversations): 5.3M tokens — 68% fewer than base OpenClaw (16.5M).
