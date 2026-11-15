# Cross-task reuse audit addendum — 2026-11-14

This is a separate, read-only extension of `external_baselines_reuse_audit_20261114.{md,json}`. The original audit, frozen runs, manuscript, and Overleaf were not changed. No model calls were made. The only additional derived artifact is `external_baselines_original_evimem_prefix100_20261114.json`.

**Decision:** retain the completed LongMemEval-V2 and PerLTQA studies as distinct evidence about transfer and method boundaries. None supplies a native Mem0/SimpleMem/PropMem answer, matched evidence packet, or missing arm for the new LoCoMo open-source comparison. Their original results can be cited with their original protocols. Cache reuse across a newly run arm requires a separate exact-input/protocol audit; similarity of model names or method labels is insufficient.

## Verified current paper evidence

All seven report hashes in `iclr2026_draft/tables/revision_tables_manifest_20261112.json` still match their source files. The current LongMemEval-V2, PerLTQA, and factorial table files match their generated hashes. Both current manuscript entrypoints use the new `revision_*` tables and `appendices/revision_evaluation_20261112.tex`; the older Small/Medium `.756/.714` table remains on disk but is not imported by these entrypoints.

This addendum independently recomputed all canonical trajectory arm counts/calls from 3,157 rows, all PerLTQA point estimates/calls from 1,200 joined result/score rows, and the LongMemEval-S budget-3 results from its complete 2,544-row study. The PerLTQA and LongMemEval-S manifest, result, and score hashes match their reports, with exact answer-hash joins. This is a report/row audit, not a newly certified cross-run Judge-cache importer for those datasets.

### LongMemEval-V2 Small: strongest retained cross-task efficiency evidence

451 questions: 211 Enterprise, 240 Web. Seven arms share fixed historical multimodal evidence and a newly generated Reader answer. Reader: `gpt-5.6-sol-2026-07-09`, low reasoning, 2,400 output tokens. Model-graded items use `gpt-5.2-2025-12-11`, **medium reasoning / 2,048 tokens**, native evaluation prompts and rules. The cohort contains 295 rule-graded and 156 model-graded items. Every arm uses one uniform native final-answer extraction; `UNKNOWN` is incorrect under these native rules.

| Original arm | Correct / 451 | Accuracy | Extra calls | Reader + revision tokens/question |
|---|---:|---:|---:|---:|
| BASE | 183 | 40.58% | 0 | 14,561 |
| SELECTIVE_PATCH | 186 | 41.24% | 57 | 16,359 |
| ALL_PATCH | 185 | 41.02% | 451 | 29,916 |
| SELECTIVE_REWRITE | 184 | 40.80% | 58 | 16,399 |
| GENERIC_1 | 152 | 33.70% | 451 | 29,254 |
| GENERIC_2 | 148 | 32.82% | 902 | 43,946 |
| CRITIQUE_REWRITE | 166 | 36.81% | 902 | 43,942 |

Selective patching scores 72/211 Enterprise and 114/240 Web. Its three answer changes are all wrong-to-correct. Relative to ALL_PATCH it saves 87.36% of revision calls and 45.32% of Reader-plus-revision tokens for a one-question accuracy difference. Relative to BASE the difference is three questions; the reported conditional intervals touch zero. This supports efficiency more clearly than accuracy superiority. All 13 empty-evidence questions remain and all arms score 0/13.

Directly retain these native-score/cost rows as a **fixed-evidence trajectory transfer** study. Do not call them fresh retrieval, an end-to-end PG/AR system, a Label-aware joint evaluation, a Medium evaluation, or independent new-source validation. The transfer has no separate PG, AR, VAR, or semantic-verifier stage. It preserves 988 memory-image occurrences and 29 query images: the new text-record baseline adapters cannot silently flatten/drop these images and claim matched input access. A new trajectory comparison would need an explicit multimodal baseline interface and freshly generated baseline memory/answers.

Only canonical scoring is current: identity `951df0c76ee39d32f3c2ab92860e5bce0e1ff297cb49a27149768571a66fbf50`, scored-row SHA-256 `67fc04a66d27583e37d4b7fc2d911e1cd62961052d6062535154efef9380fa3f`. The older ALL_PATCH **174/451** was superseded by uniform boxed-answer extraction; **185/451** is the verified value. The correction preserved generation and costs. Expected-cost mixture controls are retrospective policies over fixed outputs, not new realized-equal-budget runs.

Sources: `EVIMEM_LMEV2_TRANSFER_20261112.md`; `artifacts/evimem_lmev2_transfer_canonical_20261112/summary.json` (SHA-256 `9057a3025cc09e9d98c511385fd0d2f8224c3da1d29d2a7d3d81a895064eaaba`); `data/evimem_lmev2_transfer_runs/sol_small451_20261112/evaluation_canonical/`; existing independent canonical audit.

### PerLTQA: retained external dialogue boundary

200 preselected dialogue questions from 31 characters, 713 distinct sessions and 10,857 turns. Reader: the same Sol snapshot / low / 2,400; Judge: GPT-5.2 snapshot / none / 512. F1 is character-macro; Judge is the question mean of the three binary dimensions. This is the project's common rubric, **not official PerLTQA benchmark scoring**. Original dialogue observations are available; gold Reference Memory, anchors, profile/event summaries are excluded from inference.

| Original arm | F1 | Judge | Extra calls |
|---|---:|---:|---:|
| SC | 19.89 | 44.17 | 0 |
| PG | 18.54 | 41.50 | 0 |
| NO_VAR_DIRECT | 20.65 | 46.83 | 133 |
| VAR_AR_VCR | 20.07 | 44.67 | 286 |
| GENERIC_REVISION | 25.92 | 51.50 | 600 |
| CRITIQUE_REWRITE | 21.21 | 45.50 | 600 |

The selected chain improves over PG while using fewer calls than generic revision; generic revision is higher by 5.27 F1 and 4.67 Judge points. Preserve this adverse accuracy comparison. The 200 questions were externally selected before this study; the 31 source histories have since been observed, so additional questions from them are not fresh-source confirmation.

Retain the table as external method-boundary evidence. For a future PerLTQA open-source comparison, raw dialogue observations can be re-adapted, but Mem0/SimpleMem/PropMem memories and native answers must be produced under the new declared protocol. The old SC/PG/AR answers are not their baseline answers. The LoCoMo Judge importer does not import these values: case/target identities and the `external-conversations` rubric identity differ even though the nominal Judge snapshot and token cap coincide.

Source: `data/evimem_selected_runs/sol_20261109_perltqa200/evaluation/report.json`, SHA-256 `419abfe9da9664c0d5a6e5d771ecaab9d2519d3d46966a3c3a2f0351e47e1a50`; run identity `f4f59b025963340899d29f46a6e23918d76efd89fe9dfa20b31535faa6b1a603`.

### Original LongMemEval-S: older method evidence, not LongMemEval-V2

The 2026-11-05 study covers 106 questions × eight arms × three call caps (1, 3, 7), totaling 2,544 scored cells. Reader is Sol / low / 2,400; Judge is GPT-5.2 / none / 512, using original LongMemEval native yes/no rubrics. The 106 questions form **one connected source group** through shared histories; no source-group generalization interval is supported.

At the three-call cap, SC is 87/106 (82.08%), PG 84/106 (79.25%), VAR_AR_VCR 92/106 (86.79%; 146 extra calls), generic revision 93/106 (87.74%; 318 calls), and critique/rewrite 91/106 (85.85%; 318 calls). This older study has **no NO_VAR_DIRECT arm**. Do not relabel its verified chain as the current selected direct editor or pool its native accuracy with the 451-question trajectory task. All 500 original LongMemEval-S questions are now covered by observed exposure/exclusion records; re-running them cannot supply new-data confirmation.

Source: `data/evimem_validation_runs/sol_20261105_full/longmemeval_candidate/RESULTS.md` and `report.json`; identity `de01bc6f7412cf5846251026e9a962538cf28781ac76faca89b87ea43fcafca7`.

## Other studies and historical numbers that must remain separate

- **Fresh source/locality factorial:** 1,986 LoCoMo questions, six reported arms / 11,916 cells; separately generated upstream. SOURCE_PATCH is 66.8593 F1 / 88.0329 Judge, not the direct study's 67.1706 / 88.3518. Locality's marginal F1 effect is +0.819 points; its Judge interval crosses zero. The source obligation's F1 effect is -0.183 points and its Judge interval crosses zero. Retain within-study component evidence; do not substitute a factorial corner for a missing external-system arm or combine independently generated corners.
- **Fixed-output routing:** the old direct cohort, 143 masks / twenty seeds / seven coverages; no new generation. Selective routing gives 67.17 / 88.35 at 938 revision calls; random routing at matching expected calls gives 65.21 / 85.59. All-route gives 67.09 / 89.02 at 2,046 calls. These conditional estimates support selection efficiency, not a fresh baseline replication or a claim of uniformly higher Judge quality.
- **Blinded audit:** 250 primary questions plus 50 reversed-order packets from the factorial cohort; GPT-5.2 / none / 4,096. These are source-grounded model adequacy/support judgments without benchmark references, not the LoCoMo three-dimension Judge. Neither source adequacy nor unsupported-addition marginal effects establishes a reliable independent source-obligation benefit. Do not import these values into the new answer scorer.
- **Coverage calibration:** 150 LoCoMo questions, eight arms; new upstream. Coverage planning 60.46 / 84.89 versus its matched direct comparator 66.16 / 89.78, with 305 versus 77 calls. This negative candidate remains separate and was not promoted to the main method.
- **Legacy LongMemEval-V2 Small summaries:** FULL 339/451, NSTR 338/451, NIV 341/451; separate navigation ST-10 337/451 and LA-10 339/451. The five final runs are available here as remote summary/transcription, not complete locally verified per-question manifests. The 341/451 value belongs to **semantic revision without independent later-stage selection**, not Label-aware navigation or the new selective-patching chain. Legacy controller/Reader budgets differ; exact model snapshots for these five final summaries cannot be certified from the local summary alone.
- **Older local Small export:** 340/451 combines Enterprise V21 156/211 and Web V11 184/240. Its Enterprise later revisions use benchmark abstention labels to decide applicability. Preserve it only as labeled development history, not a label-free current system. The related fresh-V21 protocol names retrieval `gpt-5.4-mini` / xhigh and a `userprofile_reader_2` Reader with much larger stage budgets; that protocol is not proof of the exact identity of every legacy run.
- **Legacy Medium:** 322/451 is screenshot-reported Enterprise V21 140/211 plus Web V11 182/240. It is not a matched Medium run of Small NIV, Label-aware, or current selective patching. Native per-question/manifest verification is unavailable locally. Neither `.756` Small nor `.714` Medium is interchangeable with the canonical `.4124` fixed-evidence Sol transfer score. These answer different protocol questions.

Historical source: `iclr2026_draft/tables/RESULTS_PROVENANCE.md` and the named `LongMemEval-V2-upstream-gateway` result notes. Its October statements about “current main tables” are dated history; the November manuscript import graph is authoritative.

## Same-question reference for the new fixed 100-case prefix

The new sealed protocol was fixed before this computation. Its first 100 cases contain ten questions per original conversation, chosen by opaque-case hashing and round-robin conversation order. The original direct study's **NO_VAR_DIRECT** answers on exactly these cases score:

| N | Conversation-macro F1 | Judge mean | Accurate | Relevant | Complete | Old extra calls | Old upstream calls |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 66.8968 | 93.3333 | 89.00 | 99.00 | 92.00 | 42 | 189 |

All 100 lookups passed the certified exact Judge importer, including original response provenance. The JSON artifact stores ordered cases, answers, per-question metrics/costs, the new cohort protocol hash, old result/score hashes, and evidence identities. No question was selected using its answer or score.

This is explicitly a **same-question, different-protocol historical reference**: the old chain has BM25/RSR/LR/SC/PG, conditional verified AR, and its original full-conversation review pool. The new external arms use each baseline's native memory/retrieval lineage and a common source Reader; their editor sets previous=candidate and makes no AR call. The two settings cannot support a matched causal baseline claim merely because the 100 question IDs and model snapshots agree.

Artifact: `experiments/external_baselines_original_evimem_prefix100_20261114.json`.
