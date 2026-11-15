# EviMem coverage revision: LoCoMo main experiment and component ablations

Status: the 150-question calibration, all eight arms, independent scoring and
paired analysis are complete. Coverage planning is not adopted; this candidate
will not be expanded to the full dataset after the negative calibration.

This experiment addresses the paper's main task: concise, evidence-grounded question
answering over conversational memory. Prior development results motivated checking
the information required by the question before editing an answer. The previously
selected direct-edit chain often left incomplete answers unchanged; unrestricted
generic rewriting improved completeness on PerLTQA but damaged LoCoMo word-set F1.

## Frozen design

- Protocol: `experiments/evimem_coverage_revision_sol_v1.json`.
- Protocol SHA256: `4758bb59cf218f001dcda733d7f0c1d1a4afeaa7e3dde804aac1a8e2452225f4`.
- Pre-run design: `experiments/evimem_coverage_design_20261109.json`.
- Reader: `gpt-5.6-sol`, expected response snapshot `gpt-5.6-sol-2026-07-09`, low reasoning.
- Judge: `gpt-5.2`, expected response snapshot `gpt-5.2-2025-12-11`, no reasoning.
- Reader/Judge output caps: 2400/512 tokens; 12 workers; 100 RPM.
- Every question gets fresh common SC/PG answers. No historical response replay.
- Each arm has at most three additional Reader calls. Omitted or unused stages
  cannot spend their saved call elsewhere. Actual calls and tokens are reported.

The candidate chain is **PG → conditional independently verified AR → question-only
coverage plan → source-coordinate-legal exact edit**. The planner receives only the
question and original records. Python resolves its source IDs to the actual records;
the editor reads these records before proposing minimal corrections or additions.
Source-coordinate checks establish provenance, not semantic entailment. There is no
VAR stage or additional semantic verifier after EDIT.

| Arm | Meaning |
|---|---|
| SC | Common self-consistent upstream answer |
| PG | Common premise-guarded upstream answer |
| COVERAGE | Full candidate chain |
| COVERAGE_NO_PLAN | Remove coverage planning; editor retains original records |
| COVERAGE_NO_SOURCE_TEXT | Remove original/resolved source text from editor; retain the same plan, summaries, source IDs and deterministic source checks |
| COVERAGE_NO_AR | Remove independent verified restoration; editor can still see previous SC |
| NO_VAR_DIRECT | Previously selected revision method, freshly generated |
| GENERIC_REVISION | Three generic revision calls using the same upstream answers and evidence |

Coverage arms share exactly the same AR result and question-only plan where those
components are enabled. Their editors make independent calls. Shared computation is
charged to every participating arm in logical deployment costs. NO_VAR_DIRECT uses
its own fresh AR and is a method comparator, not a single-component ablation.

## Data and analysis

The primary dataset has 1,986 LoCoMo questions from ten conversations. It has already
been used for development, so this is a matched mechanism experiment, not independent
new-data validation. The 150-question calibration slice selects 15 questions per
conversation by a fixed hash of case ID, without looking at answers or scores.
Calibration is not a replacement for the full experiment. All runs and any later
protocol amendments are retained.

Report group-macro word-set F1, question-mean accuracy/relevance/completeness from the
Judge, and their three-dimension mean. Pair comparisons within each question and
bootstrap entire conversations (50,000 draws). Intervals are exploratory and not
adjusted for multiple comparisons. Main comparisons are COVERAGE versus PG and
NO_VAR_DIRECT; all component and control comparisons are retained.

Before API execution, additionally specify a descriptive AR-active analysis on the
input-defined route where PG abstains and SC has a restorable answer. This addresses
the dilution caused by zero-call AR on other questions; it is not a new primary
endpoint and is not selected using observed quality scores.

Cost reports distinguish additional-stage logical calls/tokens, shared upstream
deployment cost, and physical experimental requests/retries. Budget caps are not
equal consumed-token budgets. Reference answers are opened only during scoring;
numeric reference values are converted losslessly to strings during bundle prep.

## Validation

- 196 coverage, selected-method, runner, analyzer, transport, upstream and scoring
  tests passed before live execution.
- Independent code review found no blocking issues.
- Full artifacts, code snapshots, protocol, design record and input hashes are kept
  with each campaign. API credentials are not serialized.

The first smoke run (`data/evimem_coverage_runs/sol_20261109_smoke`) exposed an
interface error: PLAN requested JSON output but did not explicitly mention JSON
in its prompt. All four PLAN calls were rejected with HTTP 400; automatic retries
were also retained. The frozen runtime and failed trace records were preserved.
The prompt now explicitly requests a JSON object, and a regression test checks all
JSON-mode prompts. This changed no method component, data, budget or scoring rule.

The corrected run (`data/evimem_coverage_runs/sol_20261109_smoke_v2`) completed all
32 outputs and scores, with 57 successful physical Reader/Judge requests and no
failed requests. All four plans were structurally valid; the full candidate made
two accepted direct edits. This is an interface/path check, not quality evidence.

## Completed calibration results

Run: `data/evimem_coverage_runs/sol_20261109_calibration150` (150 questions from
ten conversations, 1,200 complete outputs and scores). The independent audit
passed 81,904 checks: `artifacts/evimem_coverage_calibration150_audit.json`.

| Arm | F1 (%) | Judge mean (%) | Additional Reader calls |
|---|---:|---:|---:|
| SC | 64.13 | 85.56 | 0 |
| PG | 63.70 | 84.89 | 0 |
| COVERAGE | 60.46 | 84.89 | 305 |
| COVERAGE_NO_PLAN | 62.64 | 86.67 | 155 |
| COVERAGE_NO_SOURCE_TEXT | 63.11 | 88.00 | 305 |
| COVERAGE_NO_AR | 61.10 | 86.44 | 300 |
| NO_VAR_DIRECT | 66.16 | 89.78 | 77 |
| GENERIC_REVISION | 48.17 | 80.22 | 450 |

COVERAGE versus the previously selected NO_VAR_DIRECT loses 5.70 F1 points
(95% paired group-bootstrap CI [-8.75, -2.47]) and 4.89 Judge-mean points
([-8.00, -1.78]). It also costs more: 599 total pipeline calls versus 371,
including the 294 common upstream calls. All 150 plans were structurally valid;
thus this negative result is not explained by planner format failures.

The candidate accepted 31 edits; their F1 changes relative to PG were 8 wins,
3 ties and 20 losses. Ten edits lowered F1 without changing Judge accuracy or
completeness, consistent with unnecessary wording. Five unsupported-abstention
edits lowered all three Judge dimensions. Detailed positive and negative cases
are retained in `artifacts/coverage_calibration150_diagnostics`.

AR was called on only five questions and restored one. Main versus NO_AR EDIT
requests were identical on 149 questions, but independent generation produced
21 different answers among them. Therefore the overall NO_AR difference cannot
be attributed entirely to AR. The next direct-chain study shares exact EDIT
outcomes whenever candidate, prompt and validation rules are unchanged.

The campaign made 1,888 physical requests (1,886 successful, two Judge HTTP 502
failures subsequently recovered). The failed attempts lack token usage, so the
physical token total is incomplete; successful logical deployment costs are
complete. Reader requests used 33,958,896 input and 175,205 output tokens.

The decision is to retain the previously selected method and test its own
components on all 1,986 LoCoMo development questions. The new, separately frozen
protocol is `experiments/evimem_direct_ablation_sol_v1.json`. This does not relabel
the coverage candidate as a successful main method or hide any of its ablations.
