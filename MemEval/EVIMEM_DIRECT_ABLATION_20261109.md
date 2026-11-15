# EviMem selected direct revision: full LoCoMo and component ablations

Status: **COMPLETE**. All **1,986 questions × nine arms = 17,874 answers and scores**
finished on **2026-11-10 at 11:20 China time**, including paired statistical
analysis. Independent audit passed **1,554,969 checks, zero failures and zero
pending items**. The full campaign began on 2026-11-09 at approximately 16:46.

The main method remains the previously selected **PG → conditional verified AR →
selectively routed, source/format/precision-valid direct EDIT**. A completed and
fully retained 150-question coverage-planning experiment did not improve this
method. See `EVIMEM_COVERAGE_REVISION_20261109.md` for every arm and the decision.

The full result supports selective direct editing for conversational-memory QA:
the registered main method improves both F1 and Judge mean over PG, the original
VAR/AR/VCR chain, and both generic revision controls. Component deletions show
that AR has no independent benefit here, routing trades some Judge quality for
fewer calls, and added-word bounds have an uncertain small benefit. These findings
do not support claiming that every component improves accuracy.

## Registered full experiment

- Protocol: `experiments/evimem_direct_ablation_sol_v1.json`.
- SHA256: `bbf357bec7efe38f0bf7a33b16d2a273be3c5a90b9da5050167f99994d3a6690`.
- Design: `experiments/evimem_direct_ablation_design_20261109.json`.
- Data: `data/evimem_direct_validation_20261109/locomo_full1986`.
- All 1,986 questions, ten conversations, nine arms: 17,874 result cells.
- LoCoMo has already been exposed for development. This is a matched mechanism
  experiment, not fresh independent or source-disjoint validation.
- Reader `gpt-5.6-sol`, snapshot `gpt-5.6-sol-2026-07-09`, reasoning low, output cap 2400.
- Judge `gpt-5.2`, snapshot `gpt-5.2-2025-12-11`, reasoning none, output cap 512.
- Initially 12 workers, reduced to four for recovery on November 10; the rate
  limit remained 100 RPM. All arms share freshly generated SC/PG and review evidence.
- A four-question interface/equivalence smoke precedes the full run. There is no
  further 150-question parameter search before full execution.

| Arm | Difference from selected method or comparator role |
|---|---|
| SC | Common self-consistent upstream answer |
| PG | Common premise-guarded upstream answer |
| NO_VAR_DIRECT | Main selected method; original prompts and checks preserved |
| DIRECT_NO_AR | Remove independent AR restoration; editor retains prior SC |
| DIRECT_NO_ROUTE | Remove the selective VCR gate; retain quality-stage protection and operation permissions |
| DIRECT_NO_BOUNDS | Remove only issue-specific added-word limits, from both prompt and validator; retain all other source, anchor, operation and answer checks |
| VAR_AR_VCR | Original VAR → AR → proposed edit plus semantic VCR verification |
| GENERIC_REVISION | Three generic revision calls |
| CRITIQUE_REWRITE | Generic critique followed by rewrite under the same call cap |

## Controls and interpretation

The additional Reader cap is three calls per arm. Direct variants have fixed
slots of at most one AR call and two EDIT proposal attempts; omitted calls are
not transferred to another component. Report actual tokens and calls separately.

AR results are shared across direct variants. When candidate, prompt, validation
rules and call limit are identical, the downstream EDIT stage is also shared,
including main/NO_AR and main/NO_ROUTE comparisons. Thus removing a component
cannot create differences merely by independently resampling an unchanged stage.
Changed NO_BOUNDS prompts and validation use a separate stage.

Main comparisons are NO_VAR_DIRECT versus PG and VAR_AR_VCR. Report all component
and strong-control comparisons, group-macro word-set F1, question-mean Judge
accuracy/relevance/completeness and their mean, with 50,000 paired whole-conversation
bootstrap draws. Intervals are exploratory and unadjusted for multiple comparisons.
Zero or negative component effects are retained and may support simplification.

Source-ID existence establishes provenance, not semantic entailment. Removing
the selective gate does not remove all quality-stage safeguards. Removing added-word
limits does not turn the method into unrestricted rewriting. Each standalone
pipeline pays the shared upstream cost once; shared experimental stages are charged
to every arm logically but counted only once in physical experiment costs.

## Completed results

Scores below are percentages. F1 is the equally weighted mean across ten
conversation groups; Judge dimensions are question averages. Judge mean averages
accuracy, relevance and completeness. On empty references, the frozen benchmark
scoring rules include a recognized-refusal shortcut. Additional calls exclude the
common SC/PG upstream and are logical standalone allocations, not a sum of physical
experimental requests.

| Arm | F1 | Accuracy | Relevance | Completeness | Judge mean | Additional Reader calls |
|---|---:|---:|---:|---:|---:|---:|
| SC | 63.96 | 81.37 | 91.49 | 77.74 | 83.53 | 0 |
| PG | 63.40 | 80.31 | 89.68 | 76.94 | 82.31 | 0 |
| **NO_VAR_DIRECT — registered main** | **67.17** | **85.40** | **96.12** | **83.53** | **88.35** | **938** |
| DIRECT_NO_AR | 67.20 | 85.40 | 96.12 | 83.59 | 88.37 | 909 |
| DIRECT_NO_ROUTE | 67.09 | 85.80 | 96.37 | 84.89 | 89.02 | 2,046 |
| DIRECT_NO_BOUNDS | 66.83 | 85.30 | 95.92 | 83.33 | 88.18 | 937 |
| VAR_AR_VCR | 66.35 | 84.54 | 94.66 | 82.12 | 87.11 | 2,493 |
| GENERIC_REVISION | 48.22 | 75.38 | 87.36 | 70.39 | 77.71 | 5,958 |
| CRITIQUE_REWRITE | 61.97 | 83.03 | 93.96 | 81.12 | 86.04 | 5,958 |

Bold identifies the pre-specified main method, not the highest entry in each
column. Generic revision and critique/rewrite are implemented controls under the
same additional-call cap; they are not reproductions of published SOTA systems.

The following differences are **main minus comparator**, in percentage points.
Intervals use 50,000 paired whole-conversation bootstrap draws, seed 20261104.
They are exploratory, unadjusted intervals over ten conversation groups; they do
not measure variation over independent model runs or correct for prior development.

| Comparator | F1 difference [95% CI] | Judge mean difference [95% CI] |
|---|---:|---:|
| SC | +3.21 [2.47, 4.02] | +4.82 [3.79, 5.85] |
| PG | +3.78 [2.92, 4.60] | +6.04 [4.86, 7.11] |
| VAR_AR_VCR | +0.82 [0.12, 1.56] | +1.24 [0.69, 1.90] |
| GENERIC_REVISION | +18.95 [17.65, 20.32] | +10.64 [9.41, 11.97] |
| CRITIQUE_REWRITE | +5.20 [4.32, 6.10] | +2.32 [1.63, 3.05] |
| DIRECT_NO_AR | −0.03 [−0.09, 0.00] | −0.02 [−0.05, 0.00] |
| DIRECT_NO_ROUTE | +0.08 [−0.36, 0.53] | −0.67 [−1.09, −0.24] |
| DIRECT_NO_BOUNDS | +0.34 [−0.03, 0.74] | +0.17 [−0.19, 0.56] |

Differences are computed before rounding, so they need not equal subtraction of
the two-decimal table entries. The unrounded upper F1 interval endpoint for the
AR comparison is +0.00164 percentage points.

## What the component experiment establishes

**Independent AR restoration is redundant in this run.** It changes the candidate
on 35 questions, but only three final answers differ from the no-AR variant.
On the 1,951 unchanged-candidate cases, both variants share exactly the same EDIT
stage. Deleting AR slightly improves the point estimates and saves 29 net calls;
there is no evidence here for presenting AR as a necessary source of improvement.
The no-AR editor still sees the previous SC answer, so this deletion tests the
independent restoration stage, not all access to SC or all restoration behavior.

**Selective routing primarily saves work.** Keeping the gate saves 1,108 calls
versus removing it: 938 versus 2,046 additional calls, or 4,802 versus 5,910 for
the full pipeline. That is 54.15% less additional work and 18.75% fewer full-pipeline
calls. F1 differs by only +0.08 points with an interval spanning zero; Judge mean
is 0.67 points lower with the gate, including 1.36 points lower completeness.
The main gate suppresses EDIT on 1,109 questions; removing it incurs extra calls
on 1,103, with other quality protections still active. The two variants share
exact EDIT stages on all 877 cases already admitted by the main gate.

**Added-word bounds have a small, uncertain effect.** Keeping them improves F1 by
0.34 points and Judge mean by 0.17, but both intervals include zero. Removing them
changes both the prompt and the matching validator, so the 115 differing final
answers cannot all be attributed to rejected proposals. Only one main-path final
proposal is recorded as rejected for a word-limit violation. Source, anchor,
operation and other legality checks remain in both variants.

## Relevance to conversational-memory QA

The gain over PG is present in the 1,540 questions from categories 1–4, all with
nonempty references: F1 rises **54.07 → 59.97 (+5.90)** and Judge mean rises
**77.81 → 86.19 (+8.38)**. Against the original VAR/AR/VCR chain, this subset gains
1.33 F1 and 1.73 Judge points. Thus the improvement over these two baselines is
not driven by gaining refusal credit on empty references.

There is a tradeoff: on category 5, the main method scores 92.28 F1 / 95.81 Judge,
below PG's 95.77 / 97.83. Category 5 has 446 questions, of which 444 have empty
references and two have nonempty references. Category splits and reference-state
splits are therefore not identical; the detailed diagnostics report both.

Generic revision and critique/rewrite score lower on overall F1 and Judge mean,
but their category 1–4 Judge means are **88.25** and **86.58**, versus **86.19**
for the main method. The main method has higher category 1–4 F1 (59.97 versus
56.28 and 57.81) and retains much higher category 5 scores. The evidence supports
a balance of concise answers, useful corrections and refusal preservation; it
does not establish uniformly better completeness or quality on every question type.
These subset comparisons are descriptive, with no additional confidence intervals.

The final diagnostic tables use the original category numbers. The repository's
legacy English names for categories 1 and 4 conflict with the upstream LoCoMo
evaluation code. The corrected diagnostic export changes labels only; category
assignments, scores, frozen inputs and statistical results are unchanged.

## Method decision and scope

Keep **NO_VAR_DIRECT (67.17 F1 / 88.35 Judge)** as this experiment's registered
main row. For the paper, the supported contribution is selective, source-constrained
minimal editing that improves the matched conversational-memory result while
reducing work relative to the original verifier-heavy chain.

An ablation-informed simplification is **PG → selective EDIT proposal → source
and edit-legality checks → accept a legal edit**, retaining prior SC as editor
context and removing the separate AR verifier. DIRECT_NO_AR already implements
and evaluates this configuration (67.20 / 88.37). Treat it as a development
recommendation; do not silently rename its score as the pre-specified main result.
Keep routing when prioritizing fewer calls; the no-route variant demonstrates
the available Judge-quality tradeoff. Do not promote added-word bounds to an
independently established accuracy contribution.

All ten LoCoMo conversations were previously exposed during development. This
completed matched experiment does not establish fresh-data generalization,
Label-aware navigation gains, or a published SOTA comparison. The earlier external
PerLTQA result remains in `EVIMEM_SELECTED_REVISION_20261109.md`, including the
generic-revision baseline that outperformed the selected chain there. The failed
coverage-planning calibration and every ablation remain separately available in
`EVIMEM_COVERAGE_REVISION_20261109.md`. Neither study is relabeled or merged into
the present matched comparison.

## Measured work and recovery

The shared SC/PG upstream costs **3,864 calls**, 48,332,043 input tokens and
661,910 output tokens (including 248,179 reasoning tokens).

| Revision arm | Additional calls | Full-pipeline calls | Additional input tokens | Additional output tokens |
|---|---:|---:|---:|---:|
| NO_VAR_DIRECT | 938 | 4,802 | 29,180,159 | 122,179 |
| DIRECT_NO_AR | 909 | 4,773 | 28,276,546 | 111,468 |
| DIRECT_NO_ROUTE | 2,046 | 5,910 | 63,576,370 | 208,869 |
| DIRECT_NO_BOUNDS | 937 | 4,801 | 29,118,382 | 122,430 |
| VAR_AR_VCR | 2,493 | 6,357 | 76,893,921 | 269,007 |
| GENERIC_REVISION | 5,958 | 9,822 | 158,278,166 | 473,701 |
| CRITIQUE_REWRITE | 5,958 | 9,822 | 158,315,839 | 579,994 |

Relative to the original chain, the main method reduces additional calls by
**62.37%** and full-pipeline calls by **24.46%**. All successful logical usage
records are complete. These are request/token measurements, not currency costs
or wall-clock speedups. The shared upstream includes PG work and should not be
presented as the minimal cost of deploying SC alone.

Physical execution made **26,949 requests: 24,953 successful and 1,996 failed**,
including Reader and Judge. The audit matches every failed attempt to a later
successful attempt with the same request hash, cache key and metadata, and to
the final logical result. There are 991 distinct failed request keys and **zero
unrecovered attempts**. Failures comprise 1,986 connection errors, two transport
errors, six HTTP 500, one HTTP 502 and one HTTP 400. Usage is absent on 1,994 failed
attempts, so total physical token consumption remains unknown; partial token sums
must not be reported as a complete bill.

Network/machine interruptions required checkpointed recovery. On November 10,
workers changed from 12 to four while the rate limit remained 100 RPM. Successful
cached requests were reused; the protocol, data, prompts, model parameters and
budgets were unchanged. The only campaign configuration difference is the worker
count. Six separate diagnostic model calls outside the campaign all succeeded,
using 15,112 input and 66 output tokens. They are excluded from arm costs.

Recovery records: `artifacts/evimem_direct_recovery_20261109_2239.json` and
`artifacts/evimem_direct_recovery_20261110_workers4.json`. Diagnostic records:
`artifacts/evimem_direct_gateway_probe_20261109_2129.json`,
`artifacts/evimem_direct_gateway_probe_20261109_2149.json`, and
`artifacts/evimem_direct_gateway_probe_20261109_large.json`.

## Artifacts and verification

- Full campaign: `data/evimem_direct_runs/sol_20261109_locomo1986`.
- Readable full results: [RESULTS.md](data/evimem_direct_runs/sol_20261109_locomo1986/evaluation/RESULTS.md).
- Machine-readable analysis: [report.json](data/evimem_direct_runs/sol_20261109_locomo1986/evaluation/report.json).
- Component, category and cost diagnostics (corrected category labels): [SUMMARY.md](artifacts/evimem_direct_locomo1986_diagnostics_v2/SUMMARY.md)
  and [summary.json](artifacts/evimem_direct_locomo1986_diagnostics_v2/summary.json).
- Category-label correction and verification that all 10,083 numeric fields are
  unchanged: [LABEL_CORRECTION.md](artifacts/evimem_direct_locomo1986_diagnostics_v2/LABEL_CORRECTION.md).
- Independent final audit: [audit JSON](artifacts/evimem_direct_locomo1986_audit.json).
- Recovery/configuration and external diagnostic accounting: [audit notes](artifacts/evimem_direct_locomo1986_audit_notes.json).
- Per-question answers, scores, request ledgers, physical usage, checkpoints and
  frozen implementation are retained under the campaign directory.

Manifest identity SHA256:
`3a0c24519fced387decaa4b6182dab10f927490a910a4309a9f393fede3e8180`.
Final report SHA256:
`0a7d318239988c965817f49715a0ec959e7f405e9cffc5d4d627082dcdf24d88`.

Preflight evidence retained from before the full run:

- 250 core, selected, quality, Sol and coverage tests passed; the runner integration
  suite also passed (135 tests, overlapping existing regression coverage).
- Ten boundary scenarios were replayed in an independent Python process using the
  old frozen runtime. The main method's request kwargs, answers, status and costs
  exactly matched the new orchestration. Frozen request hashes are retained in tests.
- `data/evimem_direct_runs/sol_20261109_smoke` completed all 36 results and scores
  with 56 successful physical requests and no failures.
- `artifacts/evimem_direct_smoke_audit.json`: 4,693 checks passed in the current audit,
  including shared stages, model snapshots, costs, 45 metric estimates and paired
  confidence intervals.

The final audit independently recomputes metrics and paired intervals and checks
all result/score cells, stage sharing, usage, request recovery, model snapshots and
frozen hashes. This completion updates experimental records only; the manuscript
and Overleaf are unchanged.
