# PropMem retrieval experiments

This document records the controlled LoCoMo retrieval/evidence experiments run with the `published_concurrent` execution profile. Full-run and smoke-test results are reported separately. Unless noted otherwise, F1 values are taken from stored benchmark summaries and are computed over successfully scored rows; runs with different failure sets are not strictly paired comparisons.

## Fixed evaluation configuration

| Role | Configuration |
|---|---|
| Dataset | LoCoMo-10, 1,986 QA pairs |
| Extraction | `gpt-4.1-mini` |
| Reader | `gpt-4.1-mini` |
| Embedding | `text-embedding-3-small` |
| Judge | `gpt-5.2` |
| Execution | Reader concurrency 10, Judge concurrency 10 |
| Gateway source revision | `807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4` |
| Full selection SHA-256 | `17bd50deb898a6c0465d4bc391a9905d35e2a27b87a6bd8148da9626cef285cd` |

The top-level result field `llm_model` says `gpt-4.1`; the role-specific configuration is authoritative and records `gpt-4.1-mini` for extraction and answering.

## Experiment definitions

| Run | Navigation | Reader evidence |
|---|---|---|
| Weighted | Historical weighted dense/BM25 score fusion | Top-30 propositions plus Top-3 chunks |
| A1 `a1_rrf` | Equal-weight RRF over BM25 Top-50 and dense Top-50, `c=60` | Top-30 propositions plus Top-3 chunks |
| A2 `a2_raw_sessions` | A1 proposition RRF | First three distinct proposition-hit source sessions |
| A3 `a3_raw_sessions_adjacent` | A1 proposition RRF; first five distinct source-session seeds | Exact radius-1 source sessions around seeds, deduplicated and source ordered |
| A4 `a4_raw_sessions_budgeted` | Frozen A3 navigation and five protected seeds | Complete radius-1 neighbor blocks admitted under a 16,000-character canonical-evidence budget |
| A5 metadata-only `a5_metadata_only` | Frozen A3 RRF, seeds, and radius | Exact source turns including LoCoMo attachment metadata; direct-v1 Reader |
| A5 policy-only `a5_policy_only` | Frozen A3 RRF, seeds, and radius | A3 text-v1 source turns; query-obligations-v1 Reader |
| A5 full `a5_exact_source_query_guided` | Frozen A3 RRF, seeds, and radius | Exact source turns including metadata; seed/context layout; query-obligations-v1 Reader |
| A6 `a6_a3_draft_verify` | Frozen A3 RRF, five seeds, radius-1, and source ordering | Focused exact-turn draft followed by full-A3-evidence claim verification/revision; both calls use `gpt-4.1-mini` |

A2 through A6 treat generated propositions as navigation only. Their Readers receive source-session turns rather than proposition text or independently retrieved chunks. A4 was rejected after its five-question smoke. A5 full completed but regressed substantially, so A6 returns to A3's text-only evidence contract and adds a separate verifier/reviser rather than extending A5.

## Full-run results

The overall value is the mean of the ten per-conversation F1 means. The standard deviation is across those conversation means.

| Run | Overall F1 | Conv. SD | Scored / 1,986 | Failed | Coverage | Calls | Total tracked tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weighted | 53.8569 | 5.0799 | 1,832 | 154 | 92.25% | 3,687 | 5,495,426 |
| A1 RRF | 54.7547 | 3.3784 | 1,883 | 103 | 94.81% | 3,752 | 5,641,602 |
| **A3 raw adjacent** | **62.3742** | **2.4930** | **1,984** | **2** | **99.90%** | 3,908 | 23,936,881 |
| A5 exact-source query-guided | 37.9784 | — | 1,986 | 0 | 100.00% | 4,001 | 34,528,192 |

A3 exceeds the published PropMem result of 60.5 Token F1 by 1.87 percentage points. If its two failed rows are assigned F1 zero, its all-1,986 question micro mean is approximately 62.31; this is a sensitivity value, not the stored conversation-macro summary.

### A3 Judge metrics

The successful A3 artifact already contains row-level GPT-5.2 Judge fields. Offline aggregation gives:

| Metric | Successful-only | Failure-as-zero |
|---|---:|---:|
| Relevance | 93.4980% | 93.4038% |
| Completeness | 71.7742% | 71.7019% |
| Accuracy | 77.3690% | 77.2910% |
| Three-dimension mean | 80.8804% | 80.7989% |

Judge coverage is 1,984 / 1,986 (99.90%). The published historical comparison is 60.5 Token F1 / 82.3 Judge: A3 is +1.87 points on Token F1 but approximately −1.42 points on successful-only Judge (−1.50 with failures as zero). The historical 82.3 artifact and denominator policy are unavailable, so this is not a fully auditable matched comparison; A5 must be compared primarily with a fresh A3 run under the same Judge protocol.

Judge by category (successful-only):

| Category | Judge | N |
|---|---:|---:|
| Adversarial | 84.1555% | 446 |
| Factual | 65.2482% | 282 |
| Inferential | 61.4583% | 96 |
| Multi-hop | 88.3592% | 839 |
| Temporal | 76.3240% | 321 |

### Category F1

Category means are question-level means over successfully scored rows. The changing denominators, especially for Adversarial, must be retained when comparing runs.

| Category | Weighted F1 (N) | A1 F1 (N) | A3 F1 (N) |
|---|---:|---:|---:|
| Adversarial | 78.93 (318) | 81.48 (351) | 74.89 (446) |
| Factual | 36.44 (281) | 35.50 (282) | 44.30 (282) |
| Inferential | 21.37 (96) | 20.00 (96) | 35.93 (96) |
| Multi-hop | 53.90 (816) | 53.47 (833) | 64.15 (839) |
| Temporal | 56.18 (321) | 57.40 (321) | 62.55 (321) |

### Token accounting

| Run | Prompt | Completion | Total | `gpt-4.1-mini` | `gpt-5.2` |
|---|---:|---:|---:|---:|---:|
| Weighted | 4,919,958 | 575,468 | 5,495,426 | 5,136,681 | 358,745 |
| A1 | 5,063,938 | 577,664 | 5,641,602 | 5,279,389 | 362,213 |
| A3 | 23,340,259 | 596,622 | 23,936,881 | 23,586,147 | 350,734 |

These totals include tracked extraction, Reader, and Judge calls. They exclude embeddings because the token tracker instruments chat/response APIs rather than embedding requests. Failed requests that return no response may not be represented completely. They are therefore not a clean Reader-only cost comparison. A3 used 4.24 times A1's tracked tokens, motivating a budgeted A4.

## Common-success paired analysis

Rows are joined by deterministic `question_id`; each pair includes only questions with non-null F1 in both runs. These are descriptive offline calculations, not significance tests.

| Comparison | Paired N | Mean F1 delta | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|
| A1 − Weighted | 1,764 | −0.00257 | 367 | 1,039 | 358 |
| A3 − Weighted | 1,830 | +0.06992 | 713 | 698 | 419 |
| A3 − A1 | 1,881 | +0.06585 | 733 | 713 | 435 |

On the 1,762 question IDs successfully answered and judged by all three full runs, the mean F1 values are:

| Weighted | A1 | A3 |
|---:|---:|---:|
| 0.536782 | 0.534774 | **0.610343** |

The paired analysis confirms that A3's gain is not solely an artifact of its higher answer coverage. No statistical-significance claim is made from this single execution per configuration.

## Five-question smoke tests

All smoke runs use the same five deterministic question IDs from `conv-26`: two Factual, one Inferential, and two Temporal. They contain no Multi-hop or Adversarial questions and are mechanism checks rather than benchmark estimates.

| Run | F1 | Factual | Inferential | Temporal | Failed | Total tokens |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 31.18 | 15.46 | 25.00 | 50.00 | 0 | 57,187 |
| A2 | 37.14 | 28.57 | 28.57 | 50.00 | 0 | 59,604 |
| A3 | 57.14 | 78.57 | 28.57 | 50.00 | 0 | 103,995 |
| A4 | 31.43 | 14.29 | 28.57 | 50.00 | 0 | 69,739 |

Paired smoke outcomes:

- A2 − A1: +5.96 points; 2 wins, 2 ties, 1 loss.
- A3 − A1: +25.96 points; 3 wins, 2 ties, 0 losses.
- A3 − A2: +20.00 points; 1 win, 4 ties, 0 losses.
- A4 − A3: −25.71 points; 0 wins, 3 ties, 2 losses.

A3's gain over A2 came from recovering the exact raw evidence for “What did Caroline research?” and changing the answer from an unrelated counseling statement to `adoption agencies`. A4's 16,000-character budget removed that recovery: the answer returned to `counseling and mental health career options` (F1 1 → 0). It also changed the identity answer from `Caroline is a transgender woman.` to the semantically equivalent `Caroline is a trans woman.`, reducing token F1 from 0.5714 to 0.2857 despite both answers receiving a fully positive Judge assessment.

A4 reduced tracked smoke tokens by 32.94% relative to A3 (103,995 → 69,739), meeting the cost target on this sample, but its F1 fell below A1, A2, and A3. The fixed 16,000-character policy therefore fails the smoke quality gate and should not proceed directly to a full campaign.

## Failure analysis

- Weighted: 154 answer failures—152 HTTP 429 failures and two malformed/truncated JSON responses. The missing rows were concentrated in Adversarial and Multi-hop.
- A1: 103 answer failures, all HTTP 429, including 95 Adversarial rows.
- Successful A3 run: two HTTP 429 answer failures, both Multi-hop rows in `conv-43`.
- An earlier A3 full attempt (`20260906_182556`) failed all 1,986 questions following extraction/embedding connection failures. It has the same configuration fingerprint as the successful A3 run and is excluded from performance conclusions. A fingerprint identifies a configuration, not a successful execution attempt.

## Interpretation

The controlled sequence supports the evidence-preserving design:

1. A1 repairs rank fusion while retaining generated propositions and chunks as Reader input.
2. A2 uses propositions only for navigation and returns to exact source sessions.
3. A3 expands source coverage with five seeds and exact radius-1 session neighborhoods.
4. A3 reaches 62.37 F1 with near-complete coverage, but at substantially higher input cost.

A4 showed that deterministic truncation is not a safe improvement: it reduced tracked smoke tokens by 32.94% but lost 25.71 F1 points, so it remains a negative smoke-only ablation.

A5 did not improve A3. Its artifact-derived metrics were Token F1 37.9784%, Relevance 94.2598%, Completeness 71.4502%, and Accuracy 74.0181%. Compared with A3, this is −24.3958 F1 points, −0.3241 Completeness points, and −3.3509 Accuracy points. The main observed failures were substantive answers to adversarial questions, unresolved or misanchored relative time, and unsupported extras introduced by longer answers.

The next experiment is A6, designed directly on A3. A question-to-turn BM25+dense focus over exact turns supplies a completeness-oriented draft; a second `gpt-4.1-mini` call sees the unchanged full A3 evidence, removes unsupported or out-of-scope claims, and restores omitted supported items. Successful final answers are reconstructed from source-ID-validated atomic claims, while verifier transport/parse failures fall back only to source-ID-valid draft claims. A6 must first pass deterministic smoke and frozen category-balanced validation gates before any full campaign.

## Source artifacts

### Full runs

- [Weighted summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_gateway_20260905_192122.json)
- [Weighted results](data/propmem_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_gateway_20260905_192122_results.json)
- [A1 summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a1-rrf_gateway_20260906_125659.json)
- [A1 results](data/propmem_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a1-rrf_gateway_20260906_125659_results.json)
- [A3 summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a3-raw-sessions-adjacent_gateway_20260907_101217.json)
- [A3 results](data/propmem_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a3-raw-sessions-adjacent_gateway_20260907_101217_results.json)
- [Failed A3 attempt summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a3-raw-sessions-adjacent_gateway_20260906_182556.json)
- [A5 summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a5-exact-source-query-guided_gateway_20260908_191626.json)
- [A5 results](data/propmem_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a5-exact-source-query-guided_gateway_20260908_191626_results.json)

### Smoke runs

- [A1 smoke summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a1-rrf_gateway_20260906_121647.json)
- [A2 smoke summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a2-raw-sessions_gateway_20260906_162040.json)
- [A3 smoke summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a3-raw-sessions-adjacent_gateway_20260906_175219.json)
- [A4 smoke summary](data/benchmark_summary_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a4-raw-sessions-budgeted_gateway_20260907_120205.json)
- [A4 smoke results](data/propmem_locomo_published_concurrent_gpt-41-mini_gpt-41-mini_text-embedding-3-small_a4-raw-sessions-budgeted_gateway_20260907_120205_results.json)

### Fingerprints

| Artifact | Fingerprint |
|---|---|
| Weighted full | `1eccd6b6f5ad3af319264af60940682bc3778a52a1ea37920ea65d166c1c3956` |
| A1 full | `c3f962112644c5ae35f3642305ceda130ca0681bdbfd5062c48266c7b7ed959b` |
| A2 smoke | `8e25bbc3d90a1292771b8c65919ed6f15f3133434f08c905f22911eb8820e8c5` |
| A3 smoke | `c0ca8e1c51a010fba027e7f5777de5ba4f6abfd5a8a467df7bfc4f5b4b0b7a64` |
| A3 full | `835f60861bf05f08863d6adac0a6ff7375b81a334733c805dfad0ae0002281ac` |
| A4 smoke | `1b957a7609d6651cd47e1eaddcc640fce6b78636ea42260dedb68fd3755d8418` |
