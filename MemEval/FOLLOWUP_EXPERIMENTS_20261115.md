# Two authorized follow-up studies

The user authorized both studies on 2026-11-15, **after the existing external
baseline campaign finishes its generation, Judge scoring, and final analysis**.
Implementation and synthetic tests may be prepared first. Neither new model
generation nor the actual gate sensitivity analysis starts before that barrier.

Current setup status (2026-11-15 13:16, Asia/Shanghai): **the automatic queue
is running and waiting for the prerequisite campaign**. The prerequisite is
now scoring. Neither follow-up study has started its actual result computation
or model generation yet. Queue PID at launch: 81783; authoritative live state:
`data/evimem_followup_runs/sol_20261115/state.json`.

The sealed queue plan SHA-256 is
`9d01a53be4b50d4d94b3793c834b14fd3f51558a18f5ca21b5f7b36a0464581f`.
One hundred focused tests (40 native-editor, 36 gate-analysis, 24 queue) and
Ruff pass. The native implementation also passed its combined 164-test suite
with the existing direct/factorial regressions. Preparation checked all 5,958
native inputs and their source pools, 10,415 gate-source bindings, and old Judge
response provenance without making model calls. Independent review found no
remaining blocker in the queue or native editing/cache/scoring path.

Preparation receipts:
`artifacts/native_editor_preparation_20261115.json` and
`artifacts/evimem_gate_sensitivity_preparation_20261115.json`.

## Native-answer editing

Source campaign: `data/external_baselines_runs/sol_20261114_locomo1986`.
Output: `data/native_editor_runs/sol_20261115_locomo1986`.

All three methods (PropMem, Mem0, SimpleMem) retain their own previously generated
native answers on the entire frozen 1,986-question, ten-conversation cohort.
The four arms are native answer, selective local edit, ungated local edit,
and selective whole-answer rewrite. The three revision arms share the native
candidate, original-source ancestry packet, model, and permitted proposal budget.
No common Reader replaces the candidate. Previous answer equals candidate;
there is no SC, PG, AR, VAR, or post-edit semantic verifier in this adapter.

The rewrite control keeps the same gate and citation requirement as selective
patching. Ungated patching retains the explicit-negative and edit-validity
protections. It uses the existing validated local-edit implementation. Identical
patch requests share physical responses only when their effective payloads match.

Original sources are expanded through each method's recorded retrieval lineage.
They are not replaced by EviMem's broader historical whole-conversation pool.
The native-to-revised comparison therefore includes reading these original
sources again; comparisons among the three revision arms hold that access fixed.

Reader/editor and Judge settings remain the existing frozen Sol and GPT-5.2
snapshots, with one shared 100 RPM limiter. The Judge uses the same three binary
dimensions. Old scores may be reused only after exact case, full target, answer,
rubric, model snapshot and settings checks. Failed requests never become KEEP
or successful refusals. Logical standalone costs, physical attempts, tokens,
and unknown failed-request usage are retained separately.

All three methods and all configurations are reported, including adverse results.
The prior EviMem 67.17 F1 row remains its separately audited historical result;
it does not become an output of this new native-answer study.

## Gate branch and threshold sensitivity

Output: `artifacts/evimem_gate_sensitivity_20261115`.

This is a **retrospective offline analysis** of the original 1,986-question
direct-revision study's fixed AR candidates and ungated EDIT outcomes. It is
not a fresh model run and not the new native-answer adapter.

The nine configurations are the original G20 gate; deletion of the abstention,
list-question, or answer-length branch; thresholds 10, 30, and 40 words;
AR-only; and ungated review. G20 remains the primary configuration. The
explicit-negative protection and all EDIT legality rules stay fixed. Skipping
editing preserves the same AR candidate. All configurations are retained.

Outputs report coverage, word-set F1, the three Judge dimensions and their mean,
revision and full-pipeline calls/tokens, repairs/harms, and paired differences
against G20 and AR-only. Confidence intervals resample whole conversations
(50,000 draws). They condition on fixed generated outputs and do not describe
new model-generation variability. Branch overlap is reported so that deleting
one OR branch is not mistaken for removing every question that matches it.

## Automatic order and recovery

Queue: `data/evimem_followup_runs/sol_20261115`.
Controller: `scripts/evimem_followup_campaign_20261115.py`.

The prerequisite verifier requires all 23,832 unique current-answer score
bindings, all generation/scoring/analysis stages, and matching cohort and source
hashes. A historical `completed_at`, an old summary, or a notification receipt
does not release the queue. A shared lock keeps the prerequisite stable.

After verification the queue runs the offline gate analysis, then native
preparation, generation, scoring and analysis. Each step has a durable attempt
ledger and independent completion verification; command exit code alone is not
sufficient. At most three invocations per new stage are allowed, without
resetting failed attempts. The old campaign's exceptional recovery allowance
does not apply to these new stages. Existing live children are identified by
their command, PID, process start time and working directory before adoption.

The gate analysis publishes a completed, verified staging directory atomically;
interrupted staging directories remain preserved, and retries use a new staging
directory. Native generation and scoring stop new work immediately on structural
errors, or after three consecutive transient failures. Successful checkpoints
remain available for the next bounded invocation.

The controller prevents idle system sleep during its lifetime and sends a local
notification on verified completion or when attention is needed. It does not
change persistent system power settings or send external messages.

No manuscript, figures, or Overleaf files are changed by this workflow.

Read live queue status from the MemEval directory:

```sh
.venv/bin/python scripts/evimem_followup_campaign_20261115.py status
```

The `start` subcommand resumes the same sealed queue when it is not already
running; it preserves attempt limits and identifies existing children before
launching any new work.
