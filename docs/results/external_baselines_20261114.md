# External baselines: saved-run analysis

Display name updated to MemMend. The frozen arm ID `source_evimem` is retained
to match the recorded runs; only the project display name changed.

Status: **complete**. Declared cohort: 1,986 questions per system, 10 conversations.

F1 is conversation-macro. Judge averages three binary dimensions per question. Values are percentages; deltas and confidence limits are percentage points. Missing work is excluded and shown in the counts.

| System | Arm | Generated / expected | Scored | F1 | Judge |
|---|---|---:|---:|---:|---:|
| propmem | native | 1986/1986 | 1986 | 62.13 | 80.72 |
| propmem | source_reader | 1986/1986 | 1986 | 51.06 | 84.09 |
| propmem | source_evimem | 1986/1986 | 1986 | 51.64 | 85.16 |
| propmem | source_ungated | 1986/1986 | 1986 | 51.51 | 85.68 |
| mem0 | native | 1986/1986 | 1986 | 48.14 | 74.77 |
| mem0 | source_reader | 1986/1986 | 1986 | 51.95 | 84.94 |
| mem0 | source_evimem | 1986/1986 | 1986 | 52.65 | 86.15 |
| mem0 | source_ungated | 1986/1986 | 1986 | 52.19 | 86.74 |
| simplemem | native | 1986/1986 | 1986 | 46.95 | 76.85 |
| simplemem | source_reader | 1986/1986 | 1986 | 50.96 | 84.54 |
| simplemem | source_evimem | 1986/1986 | 1986 | 51.74 | 85.82 |
| simplemem | source_ungated | 1986/1986 | 1986 | 51.53 | 86.39 |

Paired contrasts use only cases scored in both arms. With fewer than two conversations, no bootstrap interval is estimated.

| System | Candidate minus baseline | Pairs / conversations | Δ F1 [95% CI] | Δ Judge [95% CI] |
|---|---|---:|---:|---:|
| propmem | source_evimem − source_reader | 1986 / 10 | +0.59 [+0.22, +0.98] | +1.07 [+0.58, +1.63] |
| propmem | source_ungated − source_reader | 1986 / 10 | +0.46 [-0.16, +1.13] | +1.59 [+0.97, +2.15] |
| propmem | source_evimem − source_ungated | 1986 / 10 | +0.13 [-0.24, +0.49] | -0.52 [-0.87, -0.19] |
| propmem | source_reader − native | 1986 / 10 | -11.07 [-13.25, -8.88] | +3.37 [+1.17, +5.80] |
| propmem | source_evimem − native | 1986 / 10 | -10.48 [-12.41, -8.61] | +4.45 [+2.53, +6.60] |
| mem0 | source_evimem − source_reader | 1986 / 10 | +0.70 [+0.36, +1.04] | +1.21 [+0.63, +1.74] |
| mem0 | source_ungated − source_reader | 1986 / 10 | +0.24 [-0.16, +0.63] | +1.80 [+0.94, +2.49] |
| mem0 | source_evimem − source_ungated | 1986 / 10 | +0.46 [+0.30, +0.63] | -0.59 [-1.04, -0.19] |
| mem0 | source_reader − native | 1986 / 10 | +3.81 [+1.55, +5.95] | +10.17 [+7.97, +12.68] |
| mem0 | source_evimem − native | 1986 / 10 | +4.51 [+2.49, +6.44] | +11.38 [+9.33, +13.56] |
| simplemem | source_evimem − source_reader | 1986 / 10 | +0.79 [+0.37, +1.24] | +1.28 [+0.69, +1.90] |
| simplemem | source_ungated − source_reader | 1986 / 10 | +0.57 [+0.25, +0.95] | +1.85 [+1.19, +2.36] |
| simplemem | source_evimem − source_ungated | 1986 / 10 | +0.21 [-0.02, +0.52] | -0.57 [-1.05, -0.10] |
| simplemem | source_reader − native | 1986 / 10 | +4.01 [+1.97, +6.03] | +7.69 [+6.36, +9.23] |
| simplemem | source_evimem − native | 1986 / 10 | +4.79 [+3.04, +6.67] | +8.96 [+7.79, +10.30] |

Native-to-source comparisons also change the representation and Reader. Source Reader versus source MemMend uses identical expanded evidence. Bootstrap intervals describe conversation sampling, not independent model reruns.

New physical attempts: **55,108**; completed 53,103, errors 1,994, in flight 11. Known input/output/reasoning tokens: 291,968,499/5,124,153/965,106. Unknown usage on 2,003 attempts makes these lower bounds.

Logical invocations: 55,031; unique valid successes: 53,103; invalidated successes: 0; cache hits: 1,685. Shared Judge requests are counted once.

Frozen PropMem ingestion, recorded separately: 272 successful GPT-4.1-mini extraction cache records; 267,067 input and 322,590 output tokens. This is the full frozen cohort's retained cache cost. Historical retries and embedding token costs are not certified; new reuse ingestion calls are zero.

Recorded original MemMend reference: **67.17 F1 / 88.35 Judge**, 1,986 questions. Its original retrieval, upstream candidates, and review access differ from these external-source arms. It is excluded from the matched contrasts and is not a new run.
