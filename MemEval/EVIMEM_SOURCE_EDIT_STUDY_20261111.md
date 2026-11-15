# Selective source-constrained editing: routing and factorial experiments

Status: experiment 1 complete and independently checked. Experiment 2 completed
generation, benchmark scoring and ordinary analysis at **18:05:59 China time**
on 2026-11-11. Its independent full audit passed 626,407 checks with zero failures.
The fixed 250-question plus 50 reversed-order blinded model audit is also
complete: all 300 V2 packets validated, followed by the complete paired
factorial analysis. No old V1 judgments enter V2.
The full 1,986-question campaign started at **14:48 China time** that day.
The user authorized both experiments, including model execution and recovery,
through completed results. No manuscript or Overleaf changes are part of this run.

## Experiment 1: fixed-output routing evaluation

The original full LoCoMo campaign is read-only:
`data/evimem_direct_runs/sol_20261109_locomo1986`.
Every random gate uses its exact shared AR and all-route EDIT outcomes. Skipped
questions retain the AR-stage candidate, which may differ from PG. Quality guards
and call slots remain fixed. This estimates routing policies conditional on saved
model outputs, not fresh end-to-end generations.

- Frozen design: `experiments/evimem_routing_fixed_outputs_20261111.json`.
- Design SHA256: `b3552c54a58a920a1da1be009988bba30270d833e6ebc739aeb09c83466f1a50`.
- Evaluator: `scripts/evaluate_evimem_routing_fixed_outputs.py`.
- Outputs: `artifacts/evimem_routing_fixed_outputs_20261111`.
- Twenty predeclared seeds and seven nested selection counts per seed, plus
  AR-only, current main gate and all-route references. Masks are materialized
  before score records are parsed (files may first be byte-read for SHA256).
  All seeds and results are retained.
- Compare current routing with random coverage and separately with randomized
  mixtures at matched expected calls or input-plus-output tokens. Mixture weights
  use costs alone. Equal coverage is not equal consumed token cost; matched expected
  cost does not mean a single realized run spends exactly that budget.
- F1 is conversation-macro; Judge scores are question averages. Paired bootstrap
  resamples whole conversations and conditions on fixed outputs, masks and weights.

Completed without new Reader or Judge calls. All 2,293 unique answer scores were
matched to existing same-case, same-answer scoring records. The 143 fixed masks
and 1,986 AR/EDIT inputs and outcomes were independently checked. Thirty-five
AR candidates differ from PG; preserving AR on unselected questions matters.

| Policy | F1 (%) | Judge mean (%) | Additional calls |
|---|---:|---:|---:|
| Current selective route | 67.17 | 88.35 | 938 |
| Random mixture at matching expected calls | 65.21 | 85.59 | 938 (expected) |

Current minus the matched-expected-call random mixture is **+1.96 F1 points**
(95% CI [1.50, 2.42]) and **+2.76 Judge points** ([2.17, 3.25]). Matching expected
input-plus-output tokens gives +1.96 [1.50, 2.41] and +2.76 [2.16, 3.24]. All
twenty seeds and coverage points remain in the output. These are conditional
fixed-output policy estimates, not fresh repetitions or realized exact-budget runs.

Editing every routed candidate uses 2,046 additional calls and scores 67.09 F1 /
89.02 Judge. Current routing uses 938 additional calls (54.15% fewer), with a
F1 difference of +0.08 [-0.37, 0.53] and a Judge difference of **-0.67**
[-1.10, -0.24] versus all-route. Thus the gate improves selection at a given
expected budget; it does not uniformly outperform the all-route quality scores.

Full tables and vector figures: [routing SUMMARY](artifacts/evimem_routing_fixed_outputs_20261111/SUMMARY.md),
[SVG](artifacts/evimem_routing_fixed_outputs_20261111/quality_cost.svg) and
[PDF](artifacts/evimem_routing_fixed_outputs_20261111/quality_cost.pdf).

## Experiment 2: source requirement by local-edit policy

All 1,986 LoCoMo questions from ten previously exposed development conversations.
Shared SC/PG and AR are generated afresh; all four EDIT policies run afresh from
the same candidate, evidence, previous SC and selective routing decision. There
are six reported arms including SC and PG, hence 11,916 result/score cells.

| Arm | EDIT source-coordinate requirement | Editing policy |
|---|---|---|
| SC | Upstream control | Fresh initial SC |
| PG | Upstream control | Fresh shared PG |
| SOURCE_PATCH | Required | Existing local-edit policy |
| NO_SOURCE_PATCH | Not required | Existing local-edit policy |
| SOURCE_REWRITE | Required | Complete-answer rewrite |
| NO_SOURCE_REWRITE | Not required | Complete-answer rewrite |

Removing the EDIT source requirement removes its prompt citation obligation and
coordinate resolution, while leaving all original records and focused turns in
the input. Shared AR remains source-grounded. Resolving a coordinate establishes
provenance, not semantic entailment.

The local-edit factor is a policy bundle: minimal-repair instructions, exact
unique nonoverlapping patches, and added-word caps versus complete-answer rewriting
without anchor or added-word caps. Both retain actual-gap, supported-information,
issue, refusal and exact-calendar-date guards. This is not merely an output-format
test, and neither arm is instructed to rewrite already adequate answers.

- Implementation: `src/agents_memory/evimem_source_edit_factorial.py`.
- Design: `experiments/evimem_source_edit_factorial_design_20261111.json`.
- Design SHA256: `67c4369165a7fcb46a767feab219a3be772f0ca95a78ae4216e4392689258076`.
- Protocol: `experiments/evimem_source_edit_factorial_sol_v1.json`.
- Protocol SHA256: `598b9c276346195d4a4ddfe7f01946db71e0a43f6e46b5e2a5c23e64873d3a83`.
- Data: `data/evimem_source_edit_validation_20261111/locomo_full1986`.
- Reader: `gpt-5.6-sol`, snapshot `gpt-5.6-sol-2026-07-09`, low reasoning, output cap 2400.
- Benchmark Judge: `gpt-5.2`, snapshot `gpt-5.2-2025-12-11`, no reasoning, output cap 512.
- Each arm has AR <= 1 and EDIT proposals <= 2, total <= 3; unused slots are not
  reallocated. Actual logical usage and physical requests are accounted separately.
- Operational limit: 100 RPM; initially four workers, then twelve after the
  documented stopped-state concurrency override described below.

The current SOURCE_PATCH corner delegates to the unchanged selected method.
Offline equivalence tests compare prompts, request arguments, decisions and usage
on boundary paths. Four-question live smoke precedes the full run; smoke is an
interface check and is not used for selecting favorable parameter settings.

Preflight: 66 method tests, 27 runner regression tests and 16 existing analysis
tests passed. The live smoke completed 24/24 result/score cells with 14 successful
requests and zero failures. It exercised one proposal per EDIT arm (KEEP), plus
three unrouted cases; it did not exercise live accepted EDIT or active restoration.
Those branches were covered by offline tests. Strengthened independent smoke audit:
1,562 checks, zero failures; the separate factorial statistics/audit suite has
53 passing tests including the interruption-accounting extension. The real
interruption evidence passed 33,150 read-only checks with zero failures. Retain [preflight evidence](artifacts/evimem_source_edit_smoke_20261111_preflight.json)
and the separately generated smoke audit under
`artifacts/evimem_source_edit_factorial_smoke_20261111`.

Full campaign: `data/evimem_source_edit_runs/sol_20261111_locomo1986`.

Operational recovery was prepared after one RSR response returned JSON
`answer: null` despite the requested string answer. The frozen Reader parser
rejects this response, so ordinary cache replay cannot complete that question.
The recovery policy is recorded in
`experiments/evimem_reader_schema_recovery_amendment_20261111.json` (SHA256
`e6888c5de3b093802a0c95593bcdb0dc6c47dbbaaaa4ed5f2ecb1106166281ea`).
It permits at most three additional physical attempts using identical request
arguments, only after the supervisor and generation locks are free. It preserves
the original cache, logical trace and physical billing record, stops at the first
structurally valid answer, and never selects by answer quality.
Recovery completed at **17:00:56 China time** with one additional, structurally
valid response. The original physical attempt and recovery attempt together used
two requests, 22,032 input tokens and 130 output tokens (including 30 reasoning
tokens). Logical method budgets and physical costs including operational retries
are reported separately. Recovery archives are retained under the campaign's
`schema_recovery_v1/` directory; plan SHA256 is
`59b9a6e5c43566ef5c4eb1f49c42c38b3a67e69e2c995795cdf46ed701a9c6f8`.

At **16:52:02 China time**, the existing minimum-free-space guard stopped the
original generation process after disk free space fell below 1 GiB. Before any
restart, the original status, campaign, evaluation manifest, and inventory of
4,140 saved physical attempts were archived at
`artifacts/evimem_source_edit_disk_stop_20261111T085202/`. Evidence SHA256 is
`278092f04c87a74bc3108f7163de0c356776404bb05a45f81107c91ce1a45cbd`.
The interruption may have left **zero to four** in-flight physical Reader requests
without saved accounting. This is a bound, not a measured missing count. Recorded
physical costs are therefore observed lower bounds; the complete physical token
bill is unknown. No missing request or usage record is synthesized.

After both campaign locks were free, the concurrency override changed only
workers from four to twelve at **17:03:18 China time**, preserving 100 RPM and
all 147 checked frozen runtime/protocol/data files. The before/after campaign
bytes, hashes and stopped-state checks are stored in
`operational_overrides/workers_4_to_12_20261111/` under the campaign. Generation
resumed at **17:04:33 China time** using the existing checkpoints. The recovery,
worker-override and blind-audit helper suite passed 51 tests, with Ruff checks
passing; no method or answer-selection rule changed during recovery.

Report all four simple effects, both marginal effects and the interaction:
`SOURCE_PATCH - NO_SOURCE_PATCH - SOURCE_REWRITE + NO_SOURCE_REWRITE`.
Use 50,000 paired whole-conversation bootstrap draws for the factorial contrasts,
with seed 20261111. Intervals are exploratory, unadjusted, and do not capture
independent model regeneration variance. Retain null and negative results.

## Separate blinded model audit

The planned primary sample is 250 questions: 25 per conversation by fixed hash,
without consulting reference answers or quality scores. Keep inclusion probabilities
and population weights. Fifty preselected questions also receive reversed answer
presentation order to assess position sensitivity.

Each audit input contains the actual Reader-visible source-session pool, question,
shared AR candidate and four final answers. Method names, proposal citations,
diagnostics, old scores and references are hidden. Model judgments cover factual
support, answering the requested information, unsupported added/changed claims,
and preservation of supported information. Claim-level support and answer-level
error rates have separate denominators.

This is a **blinded LLM audit**, not human annotation. A human-readable blind packet
may be exported, but it cannot be described as completed human review. Its larger
output cap, own protocol, request costs and order-reversal checks are kept separate
from the benchmark Judge scores.

Protocol: `experiments/evimem_edit_blind_audit_20261111.json`.
Frozen sample: `artifacts/evimem_edit_blind_audit_20261111/sample.json`, SHA256
`6b401a103dc56d1ed3894b9feb25a7d1dcc0bccafde2c83b1d38342c97ec09f3`.
The sample was fixed before full factorial generation completed. The paired audit
adequacy diagnostic labels an answer adequate when it is sufficient and either
supported or a no-factual-claim refusal. Unsupported or insufficient answers are
inadequate; other cases remain uncertain. This is a derived model judgment, not
reference-based correctness.

Before any blind judgments, the separate analysis supplement was frozen at
`experiments/evimem_edit_blind_factorial_analysis_plan_20261111.json` (SHA256
`39a897b8f83976e26035e4549d5d9cf592d211debdc5f012878f67428c4bd943`).
It specifies all seven factorial contrasts for audit adequacy, changed answers
with unsupported new claims, and changed-answer adequate/inadequate transitions.
The latter also have secondary rates conditional on the common AR status.
All-question estimates use the 250 fixed questions and their inclusion weights;
zero denominators remain undefined. The 50,000 paired whole-conversation draws
(seed 20261111) are conditional on the fixed audit sample and one judge realization,
not design-based within-conversation sampling or repeated-judge uncertainty.

Same-question, identical-answer judgment consistency is reported separately.
Adequacy transitions are split by whether the answer actually changed; inconsistent
judgments of unchanged text are not attributed to editing. The 50 reversed-order
packets remain a separate diagnostic. The independent analysis script is
`scripts/summarize_evimem_edit_blind_factorial.py`; its offline synthetic-fixture
checks are implementation validation, not experimental results.

## Results

Full factorial generation and scoring completed all **11,916/11,916** cells,
with no failed questions or final failed scoring items. Same-question, same-answer
deduplication produced 2,642 unique score records. The complete independent report
is [factorial SUMMARY](artifacts/evimem_source_edit_factorial_full_20261111/SUMMARY.md),
with all seven contrasts, category/reference splits, mechanisms, costs and source
bindings in the accompanying `summary.json` and `audit.json`.

| Arm | F1 (%) | Judge mean (%) | Additional logical Reader calls |
|---|---:|---:|---:|
| SC | 63.788 | 83.283 | 0 |
| PG | 62.987 | 81.672 | 0 |
| SOURCE_PATCH | 66.859 | 88.033 | 948 |
| NO_SOURCE_PATCH | 67.003 | 88.117 | 949 |
| SOURCE_REWRITE | 66.000 | 88.251 | 950 |
| NO_SOURCE_REWRITE | 66.223 | 88.419 | 948 |

The cost column includes shared AR and each arm's EDIT work, excluding the common
3,879-call upstream pipeline. It is logical algorithmic cost, not physical billing.
All four EDIT policies route the same 886 questions. SOURCE_PATCH accepts 204
edits; NO_SOURCE_PATCH 202; SOURCE_REWRITE 248; NO_SOURCE_REWRITE 237.

SOURCE_PATCH versus SC improves F1 by **3.071 points** (95% conversation-bootstrap
CI [2.254, 4.070]) and Judge mean by **4.750** [3.702, 5.883]. Against PG, the
differences are +3.873 [3.166, 4.605] and +6.361 [5.410, 7.327]. These compare
the full revision chain with upstream outputs, not EDIT alone.

The locality-policy marginal effect is **+0.819 F1 points** [0.391, 1.242], while
its Judge effect is **-0.260** [-0.498, 0.028]. At fixed source requirement,
SOURCE_PATCH minus SOURCE_REWRITE is +0.859 F1 [0.357, 1.427] and -0.218 Judge
[-0.503, 0.072]. Local editing therefore improves lexical F1 here; a semantic
Judge advantage over rewriting is not established.
The locality marginal Judge-relevance effect is -0.277 [-0.492, -0.028].
The four policies have nearly identical call counts and no consistent overall
input-plus-output token savings from patching; the routing experiment supplies
the main evidence for call-budget efficiency.

The source-coordinate requirement has no measured quality advantage: its marginal
effect is **-0.183 F1 points** [-0.386, -0.019] and **-0.126 Judge points**
[-0.343, 0.067]. Within patching it is -0.144 F1 [-0.292, -0.001] and -0.084
Judge [-0.350, 0.197]. The source-by-locality interaction is +0.079 F1
[-0.363, 0.574] and +0.084 Judge [-0.186, 0.368]. These exploratory, unadjusted
contrasts do not establish source/locality synergy or a source-induced accuracy
improvement. Any source-support benefit must be evaluated separately by the
blinded audit; source-coordinate legality alone is not evidence of entailment.

There are **9,705 recorded physical requests**, plus a shared uncertainty bound
of zero to four possibly unrecorded Reader requests from the disk interruption.
The complete physical token bill remains unknown. The recorded requests include
the one schema-invalid response and its successful recovery.

Blind review was attached once to the final generated/scored run; attachment
SHA256 is `6f5380bce7fb91ce37e1003c995a6a90e718114801d7d991c2fc6ac05570cd8e`.
The original audit began with twelve workers and 100 RPM after benchmark scoring
finished. The separately declared V2 audit and paired factorial analysis are
now complete; their final results appear below.

The first blind pass saved 176/300 valid packets. Its 392 recorded physical
attempts contain 300 transport-successful responses and 92 transport failures
(60 connection errors and 32 rate-limit responses). Thirty-two packets exhausted
both schema attempts; 92 others had a transport failure. Frozen validation also
checks answer identity and internal consistency, so these are not all merely
JSON syntax errors. Original partial results and physical usage were archived
under `operational_resumes/pass_001_after_failure/` in the blind audit directory.
An inventory supplement binds all 392 pre-resume physical traces, correcting the
initial nonrecursive inventory glob while retaining the original manifest.
Normal resumption reduces pacing to four workers and 30 RPM, preserving every
valid checkpoint, all question/answer packets and the complete scoring rubric.

A separate post-hoc descriptive stage decomposition reconstructs all 1,986 AR
answers from exact SC/PG matches, with no new model calls or missing scores:
1,924 SC/PG pairs are identical, 33 retain PG, and 29 restore SC. AR scores
63.629 F1 / 82.645 Judge, so AR-minus-PG is +0.643/+0.973 points and
SOURCE_PATCH-minus-AR is +3.230/+5.388. No confidence interval from the complete
pipeline comparison is reassigned to this stage decomposition. See
`artifacts/evimem_source_edit_factorial_full_20261111/posthoc_stage_decomposition.json`.

On the 1,542 nonempty-reference questions, SOURCE_PATCH scores 59.682 F1 /
85.884 Judge, versus SC 55.596/79.680 and PG 53.552/77.108. On the 444
empty-reference questions it scores 91.944/95.495 versus SC 92.521/95.796
and PG 95.955/97.523. These are descriptive subgroup means; category 5 has
446 questions and is not interchangeable with the empty-reference subgroup.

Routing results are complete as above. The existing LoCoMo, coverage-planning
and PerLTQA results remain unchanged and separately retained.


## Uniform blind audit V2

The ordinary V1 resumptions reached 249/300 validated checkpoints. A bounded,
same-request schema recovery was then stopped at a packet boundary after it
processed ten packets: six first-valid responses and four exhausted five-attempt
bounds. The eleventh recovery invocation refused to run because a cooperating
process held the audit lock; no in-flight request was killed. Original checkpoints,
raw responses, errors, caches and recovery sidecars remain intact.

The diagnosed recurring error was preservation=uncertain for text exactly
identical to the baseline, although the frozen rule requires yes. An occasional
array/object mismatch also occurred. V2 therefore uses native strict JSON Schema
with all five anonymous A–E keys required and no extra properties. Baseline and
exact-identity preservation/new-claim fields encode mechanically known facts;
factual support and sufficiency, including uncertainty, remain independently
judged. No semantic verdict is silently normalized.

V2 is a separate uniform rerun of all 300 original packets: the same 250 sampled
questions and 50 reversed-order repetitions, weights, evidence, anonymous answers
and order. No V1 successful judgments or caches are pooled with V2. The protocol
was declared after inspecting structural failures and before inspecting aggregate
blind outcome estimates. The original semantic rubric and statistical endpoints
are retained. A separate synthetic packet checks gateway schema support before
production calls; its judgment is excluded from study results.

- V2 protocol: `experiments/evimem_blind_structured_v2_protocol_20261111.json`.
- Runner: `scripts/audit_evimem_edit_blind_v2.py`.
- Output: `artifacts/evimem_edit_blind_audit_v2_20261111`.
- Judge: `gpt-5.2-2025-12-11`, reasoning none, output cap 4096, no temperature.
- Pacing: four workers and 30 RPM, below the authorized 100 RPM ceiling after
  high-rate transport errors in V1.
- Native schema interface checked against official documentation:
  https://developers.openai.com/api/docs/guides/structured-outputs.

Independent metadata-only accounting verified **560 recorded V1 physical calls**:
523 before bounded recovery plus 37 recovery calls. Those 37 have complete usage:
988,212 input and 27,875 output tokens. Across V1, 467 calls completed at the
transport layer and 93 failed; 92 calls lack complete usage, so its total token
bill remains unknown. Observed lower sums are 12,001,772 input and 238,470 output
tokens. Hash-bound evidence and safe-stop timing are saved in
`artifacts/evimem_blind_v1_stop_review_20261111/accounting.json`.

V2 synthetic smoke passed in one physical call, with no retry. The independently
reviewed implementation SHA256 is
`7b611303c051fccf27b207235d037f08b155b5fa857ae98859324ab384b71478`;
protocol SHA256 is
`0ba75ffc58c7422f3d6f116209dec9e2ed7e0d35b85de16149370ea5e01851fe`.
The new attachment SHA256 is
`25bccc1d3fc0381c1ca975885eaefb67f7d7c55d865abdaeae79de32074d8074`.
Uniform production judging started at **19:35 China time on 2026-11-11**.

All 300 V2 judgments validated before any aggregate estimates were inspected. This remains
a blinded language-model audit on previously exposed LoCoMo conversations,
not human annotation or new-data validation.


During V2, one packet exhausted the two ordinary attempts because its aggregate
factual-support label contradicted its listed claim judgments
(`aggregate_support_disagrees_with_claims`). Before additional requests, a
separate bounded physical-recovery amendment was frozen at
`experiments/evimem_blind_v2_schema_recovery_amendment_20261111.json`
(SHA256 `616e6b2b35cafe42699e9ee6663ffb339cde3f56a655460c8d29056b79f871be`).
It allows at most three extra physical attempts, including transport failures,
with the identical attempt-2 prompt, strict schema, model and settings. It stops
at the first response passing the unchanged validator, preserves original bytes
and all physical records, and cannot write judge checkpoints. Both output locks
must be free before credential bootstrap. Independent review and nine focused
tests passed before use; no score- or verdict-based response selection is allowed.


## Completed V2 blind-audit results

All **300/300** packets are complete (250 primary questions and 50 reversed-order
diagnostics). Ordinary judging yielded 299 valid packets in 305 physical calls.
The sole unresolved packet recovered on its first additional physical call; the
independent recovery proof passed 3,347 checks. Normal cache replay then created
the final checkpoint without another request. The full recovered-analysis
integrity audit passed 21,215 checks.

V2 used **306 physical calls**, all transport-complete, including five ordinary
schema retries and one additional operational recovery. It consumed 8,157,913
input and 133,702 output tokens (8,291,615 total; known usage). The one-call
synthetic smoke and the 560-call incomplete V1 audit remain separate costs; none
is included in the Reader algorithm-cost comparisons. Physical calls and logical
stages are not interchangeable.

An answer is audit-adequate when it is sufficient and either supported or makes
no factual claim. All rates below use the frozen inverse-inclusion weights and
all 250 primary questions as denominator; these are model-audit estimates, not
gold-reference accuracy. Changed-question counts are unweighted.

| Policy | Changed questions | Audit-adequate (%) | Changed with unsupported new claim (%) | Changed inadequate → adequate (%) | Changed adequate → inadequate (%) |
|---|---:|---:|---:|---:|---:|
| Source + local edit | 16 | 55.972 | 1.231 | 2.016 | 0.000 |
| Local edit without source obligation | 22 | 56.870 | 1.718 | 2.914 | 0.000 |
| Source + whole-answer rewrite | 24 | 57.178 | 1.795 | 2.822 | 0.000 |
| Rewrite without source obligation | 20 | 56.860 | 1.718 | 2.504 | 0.000 |

The shared AR baseline is audit-adequate on 53.956% of the weighted sample
(134 of 250 unweighted questions). Source + local edit increases that descriptive
rate to 55.972%, with five observed inadequate-to-adequate repairs. The four
policies respectively have 5, 7, 7 and 6 such repairs. All have zero observed
adequate-to-inadequate edits in this sample; this is neither a source-specific
advantage nor proof of zero risk. The degenerate zero-event bootstrap intervals
are not population upper bounds. Other transitions involving uncertain judgments
are retained separately in the detailed JSON.
Source + local edit changed none of the 134 AR-adequate sampled answers; the
other policies changed 1, 4 and 1 respectively. Consequently, its zero observed
harm does not demonstrate that editing already adequate answers is robust.

The source requirement changes the all-question unsupported-new-claim rate by
**-0.487 percentage points** [-1.460, 0.000] within local editing: four observed
cases versus five without the source obligation. Averaging over both editing
policies gives **-0.205** [-0.890, 0.438]. This does not establish a reliable
source-induced reduction in unsupported additions. Conditioning only on changed
answers gives a different descriptive denominator (16 versus 22 questions for
the two local-edit policies); it must not replace the all-question endpoint.
Among changed answers, the unsupported-new-claim rate is 20.013% for source +
local edit and 18.443% for source + rewrite. The lower all-question point estimate
therefore must not be relabeled as better evidence precision per edit.

The marginal source effect on audit adequacy is **-0.290 points** [-0.946, 0.348];
the marginal local-edit effect is **-0.598** [-1.635, 0.334]. For unsupported new
claims, the local-edit marginal effect is -0.282 [-0.942, 0.348]. Thus this blind
audit does not establish an adequacy advantage, a robust reduction in unsupported
additions, or a beneficial source/locality interaction. The full report retains
all 42 contrasts (six endpoints × seven contrasts), including adverse directions.

Same-text anonymous judgments agree on support, sufficiency and adequacy for all
2,320 within-packet pairs; this agreement was observed, not imposed on semantic
fields. Reversing answer order yields 90–94% support agreement and 94% sufficiency
agreement over the separate 50 questions. The latter demonstrates remaining
judge variability. All 50,000 whole-conversation bootstrap intervals condition
on the fixed sample and this one judge realization and do not cover that
repeated-judge variation or establish new-data transfer.

Complete audit: [V2 raw audit summary](artifacts/evimem_edit_blind_audit_v2_20261111/audit_summary.json).
Paired statistics: [V2 factorial report](artifacts/evimem_edit_blind_factorial_v2_recovered_20261111/SUMMARY.md)
and [machine-readable estimates/provenance](artifacts/evimem_edit_blind_factorial_v2_recovered_20261111/summary.json).
Recovery proof: [independent audit](artifacts/evimem_blind_v2_recovery_review_20261111.json).
Final independent reconstruction: [review](artifacts/evimem_blind_v2_final_review_20261111/REVIEW.md).
This reconstruction imports no production analyzer and passed 2,641 checks of
point estimates, denominators, all 42 contrasts, consistency, edit counts, costs
and 1,249 provenance hashes.

## Implications for the paper

The strongest supported contribution is selective allocation of revision calls:
it improves F1 and the benchmark Judge against random routing at matched expected
budgets, conditional on fixed outputs. It saves 54.15% of additional calls against
all-route, with similar F1 but lower Judge mean. That percentage applies only to
additional revision calls; it is not a whole-pipeline call reduction.

Fresh factorial generation supports the full chain over SC/PG and supports a
lexical-F1 benefit of the local-edit policy over whole-answer rewriting. It does
not show a semantic Judge advantage of patching or consistent patch-token savings.
The source-coordinate obligation is a traceability/acceptance mechanism; neither
benchmark results nor this blind audit currently establishes a separate accuracy
or factual-support benefit. Do not claim source/locality synergy, elimination of
hallucinations, or generalization to new data from these experiments.

A defensible emphasis is: selective local editing improves the observed quality
versus revision-call-cost tradeoff in conversational memory QA, with source
coordinates providing explicit provenance whose incremental quality benefit
remains unestablished. All results here are on previously exposed LoCoMo
development conversations.
