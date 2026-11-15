# External-baseline reuse audit — 2026-11-14

**Result: reuse is valid under the conditions below.** No models were called. Only this report and its [machine-readable companion](external_baselines_reuse_audit_20261114.json) were written; historical data and runs were preserved.

## Verified cohort and current results

- All **10 raw conversations, 272 sessions, 5,882 turns and 1,986 questions** agree with the current cohort after the existing allowlist/ordinal-source conversion. Questions, categories, references, native IDs and conversation group membership were checked individually. There are 444 empty references, across 446 category-5 questions.
- The raw file `data/locomo10.json` has SHA256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`, matching both current EviMem and historical official PropMem manifests.
- Current bundle: `data/evimem_direct_validation_20261109/locomo_full1986/{inputs,targets}.jsonl`. **Generation must never load targets or raw QA annotations.**
- Current run: `data/evimem_direct_runs/sol_20261109_locomo1986/evaluation/`; identity `3a0c24519fced387decaa4b6182dab10f927490a910a4309a9f393fede3e8180`. All 17,874 result/score answer hashes, F1 values and Judge prompt fingerprints were checked; all 1,986 main-arm score checkpoints passed their envelope/value hashes.
- The main `NO_VAR_DIRECT` row remains **67.1706 conversation-macro F1, 88.3518 mean Judge, 938 revision calls**. It can be reused as the recorded EviMem reference row, with its original upstream and costs. It is not an external-system answer or a fresh replication.
- All 1,986 `upstream/<case_id>.json` files passed input/value checks. Their `value.SC`, `value.PG`, source lists and stage diagnostics are reusable **within that original pipeline**. Every review pool contains the complete conversation; the initial Reader selected only 6–19 sessions. Do not import those SC/PG answers as external-system candidates.
- Current runner/analysis files differ from the frozen run (`scripts/run_evimem_validation.py`, `evimem_validation_analysis.py`). Core editor, scorer and transport hashes remain unchanged. Use a new campaign/import record rather than rerunning the current CLI inside the old directory.

## Historical official PropMem: what can be reused

Base directory: `data/official_propmem_matched_20260914/full1986_parallel_embeddings/`.

| Artifact | Verified inventory | Reuse condition |
|---|---:|---|
| `memory/<sample_id>.json.gz` | 10 snapshots; 10,252 propositions; 889 chunks | Keep original extraction, data, memory order, vectors and clustering; rerun the Reader. |
| `state.embedding_cache` in each snapshot | 1,974 distinct question strings cover all 1,986 questions; 1,536 dimensions | Exact query text/preprocessing and `text-embedding-3-small` options must match. Changing only the Reader does not invalidate vectors. |
| `ingestion_api_cache/chat/*.json.gz` | 272 exact request-key/response records checked | Frozen extraction is `gpt-4.1-mini-2025-04-14`, JSON, temperature 0.1, output cap 8,192. |
| `ingestion_api_cache/embeddings/*.json.gz` | 452 files; envelope/model/options sampled | Cache by exact model/options/input; snapshot/state hashes were checked for every conversation. |
| `questions/*.json`, old Reader traces | GPT-4.1-mini answers, 500-token cap | **Do not reuse as Sol-generated answers.** |
| Historical Judge values | Different Reader answers and old run namespace | Not certified for blanket import; require exact current question/target/answer/rubric/snapshot proof. |

Every snapshot's `conversation_sha256` matches its original raw conversation, and `memory_sha256` matches its entire state. Per-file hashes are in the companion JSON. Original source revision is `807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4`; frozen `official_propmem.py` SHA256 is `833301aca3e35bb6783be94cdbb83adc7df01d2540e32d22bfbbf8d075989e3d`.

This supports **a new Sol Reader over frozen official PropMem memory**. It does not support an all-models-Sol claim: changing extraction model/prompt/source requires rebuilding propositions; changing embeddings requires rebuilding affected vectors/clusters. The checked extraction responses retain 267,067 input + 322,590 output tokens (589,657 total). Retain that logical ingestion cost even when new physical extraction calls are zero; report embedding/Judge costs separately.

Load state using `scripts/run_propmem_official_matched.py::import_memory(system, state, upstream)` (line 212), with the frozen official class. Preserve and verify dependency versions/hashes. The old CLI forces `published_concurrent`; do not use it unchanged for the new protocol.

## Pairing and source access

1. Freeze each external system's **own exact candidate answer** and an explicitly defined original-evidence packet before splitting `system` / `system + EviMem`.
2. The transferred editor has **no VAR, no AR, and no post-edit semantic verifier**. Set its previous answer equal to its candidate. Historical `DIRECT_NO_AR` still passed the earlier SC answer, so its outputs cannot automatically stand in for this transferred variant.
3. Persist ordered source IDs, original speaker/date/text, coordinate mapping and serialized evidence hash. Original and augmented arms must share the declared accessible source packet. Do not silently replace a retrieved-record packet with current EviMem's broader full-conversation pool; if source access changes, retain a control with the same packet when isolating editing.
4. PropMem propositions expose `session_id`; chunks expose markdown `start_line/end_line/hash`. These locate original records but do not identify an exact supporting turn or prove entailment. Resolve sources deterministically; never use `qa.evidence`, categories or reference answers to choose them.
5. Current `clean_conversation` retains observation fields, but `build_system` + `_serialize_raw_sessions` used by the conversational editor serialize **text, speaker, date, turn and dia_id only**. Keep this visibility explicit.

## Scoring/cache import

There are **4,158 unique case/target/answer/Judge keys** across the current nine arms, including 1,986 verified main-arm checkpoints. Reuse an existing score only when exact question, full target, answer, benchmark, rubric/prompt bytes, Judge snapshot and settings match. The current protocol is `gpt-5.2-2025-12-11`, reasoning `none`, cap 512, strict three-binary-dimension JSON, with the existing empty-reference refusal shortcut.

The original lookup key is:

```python
content_hash([case_id, question, target_row, answer, "gpt-5.2", "locomo"])
```

That key alone omits rubric/snapshot settings; these are validated by the old run identity. Cross-run imports must additionally record the old file SHA256, run identity, value hash, matched settings and new run identity. **Do not copy or relabel run-bound checkpoints.** Score new answers normally. F1 is the equal-weight mean of 10 conversation means; Judge dimensions are question averages; use paired whole-conversation uncertainty.

## Integration entry points

- `evimem_validation_upstream.build_system(conversation, behavior)`: original-record construction, no ingestion. Restrict `raw_sessions` to the frozen accessible packet.
- `sol_improvement.run_vcr(system, question, candidate, candidate, client, model, behavior, verify_edit=False, apply_route=True, enforce_edit_addition_limits=True)`: the transferred editor; allow at most two proposals.
- `evimem_direct_ablation.run_direct_ablation_arms(..., sc_answer=candidate, pg_answer=candidate, arms=("DIRECT_NO_AR",), max_calls_per_arm=3, max_output_tokens=2400)`: alternative bounded wrapper. Its mandatory legacy three-slot budget leaves AR unused; **actual editing cap is two**.
- `propmem_profiles.CompletionBehavior(2400, True, None, retry_delays=(0,), require_json_answer=True)`.
- `evimem_validation_transport.make_client("reader"|"evaluator", model, requests_per_minute=100)` and `bound_client(..., new_output_dir, new_identity_sha, ..., response_model=...)`: current paced, snapshot-checked transport and logical/physical accounting.
- `evimem_validation_scoring.score_answer(question, reference, answer, benchmark="locomo", category=..., native_id=..., client=bound_judge, model="gpt-5.2", max_output_tokens=512)`: scorer-only target access.

Reader/editor settings are `gpt-5.6-sol-2026-07-09`, `low`, cap 2,400. Frozen PropMem's native request still says 500 tokens/temperature 0.1; the bound transport must apply the registered effective settings. Its native answer method catches request errors and returns an empty string, so the adapter must surface transport/parse failures rather than award refusal credit. Report total logical system cost, incremental editing cost, and newly billed physical calls separately; unavailable usage/latency remains unknown.

