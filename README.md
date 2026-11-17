# MemMend

**MemMend: A Selective Revision Framework for Memory Question Answering**

Repository: [18154700879/MemMend](https://github.com/18154700879/MemMend).

The project was renamed from its former working name, EviMem. The name
MemMend combines memory and mend. Experimental module filenames, protocol
identifiers, and historical source snapshots retain `evimem` to preserve exact
replay and source hashes. These identifiers refer to MemMend in this archive;
they do not refer to Li et al.'s separate [EviMem paper](https://arxiv.org/abs/2604.27695).

MemMend studies when to revise a memory-based answer and how to make a small,
traceable correction. It routes candidates for review, proposes edits tied to
original source records, and accepts changes only after source-coordinate and
edit-validity checks. These checks establish provenance and edit legality;
they are not a guarantee of semantic entailment.

This repository contains the complete research code snapshot as of
**15 November 2026**: the current dialogue-memory implementation, trajectory
navigation experiments, open-source baseline adapters, ablations, evaluation
tools, tests, and historical frozen execution code. Historical source is
retained so that later implementations are not confused with earlier runs.

## Code map

| Directory | Contents |
|---|---|
| [`MemEval/`](MemEval/) | Current MemMend implementation and dialogue-memory experiments |
| [`MemEval/src/agents_memory/`](MemEval/src/agents_memory/) | Revision policies, routing, patch validation, transport, scoring, and baseline adapters |
| [`MemEval/scripts/`](MemEval/scripts/) | Experiment runners, queue controllers, audits, and analyses |
| [`MemEval/experiments/`](MemEval/experiments/) | Frozen designs, model settings, and protocol amendments |
| [`MemEval/tests/`](MemEval/tests/) | Unit, regression, and synthetic protocol tests |
| [`MemEval/data/`](MemEval/data/) | Historical **source code only**, including frozen execution runtimes |
| [`LongMemEval-V2-upstream-gateway/`](LongMemEval-V2-upstream-gateway/) | AgentRunbook-C integration, semantic and label-aware navigation, LongMemEval-V2 evaluation, and historical Medium variants |
| [`docs/`](docs/) | Setup guidance, release provenance, and completed experiment summaries |

The source inventory is in [`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json).
Each of its 3,985 entries records the original relative path, file size, and
SHA-256. The exported research files are byte-identical to their source files.
Release documentation is recorded separately in `RELEASE_MANIFEST.json`.

## Main implementation

Start with these files:

- [`evimem_selected_revision.py`](MemEval/src/agents_memory/evimem_selected_revision.py): selected revision chain and its public policy manifest.
- [`evimem_validation_chain.py`](MemEval/src/agents_memory/evimem_validation_chain.py): review stages, source resolution, guards, and proposal handling.
- [`evimem_direct_ablation.py`](MemEval/src/agents_memory/evimem_direct_ablation.py): component-deletion controls.
- [`evimem_source_edit_factorial.py`](MemEval/src/agents_memory/evimem_source_edit_factorial.py): source-obligation × local-edit policy experiment.
- [`native_editor_20261115.py`](MemEval/src/agents_memory/native_editor_20261115.py): edits the exact native answers of PropMem, Mem0, and SimpleMem.
- [`evaluate_evimem_gate_sensitivity_20261115.py`](MemEval/scripts/evaluate_evimem_gate_sensitivity_20261115.py): gate-branch deletions and threshold sensitivity on frozen outputs.

The selected full-system chain uses a shared source-derived candidate, premise
handling, answer restoration, and selectively routed edits. The native-answer
adapter is a separate experiment: it starts from each external method's exact
answer and does not insert the full upstream MemMend chain.

## Setup

Use Python 3.11 or newer; the recorded environment uses separate environments
for the two subprojects. From `MemEval/`:

```sh
uv sync --extra dev
uv run python -c 'from agents_memory.evimem_selected_revision import policy_manifest; print(policy_manifest()["composition"])'
```

See [`docs/RUNNING.md`](docs/RUNNING.md) for baseline dependency pins, dataset
preparation, credential configuration, experiment entry points, and the limits
of replaying a source-only archive. The original subproject READMEs are retained
as upstream documentation; this page describes the integrated MemMend snapshot.

## Experiment status

The external-baseline campaign and the gate-sensitivity analysis are complete.
The native-answer editing follow-up has complete answers and F1 scores for all
1,986 LoCoMo questions; Judge evaluation of the edited answers remains incomplete.

The completed full-system comparison on the same 1,986 LoCoMo questions is:

| System | Word-set F1 | Judge mean |
|---|---:|---:|
| MemMend, audited historical full-system run | 67.17 | 88.35 |
| PropMem, native answer | 62.13 | 80.72 |
| Mem0, native answer | 48.14 | 74.77 |
| SimpleMem, native answer | 46.95 | 76.85 |

F1 is token-set overlap, averaged within conversations and then equally across
ten conversations; it is not the percentage of correct answers. Judge is the
mean of binary accuracy, relevance, and completeness. Scores are on a 0–100
scale. The full systems differ in representation, retrieval, source access,
and revision, so this table does not isolate an editing effect or equalize total
cost. PropMem retains recorded GPT-4.1-mini memory extraction; its native answer
generation uses the newer Reader. The MemMend row is audited reuse, not a new run.

The native-answer follow-up applies the editing interface to each backend's
original answers. SP is MemMend selective patching, UP is ungated patching, and SR
is selective rewriting with the same gate and source records as SP.

| Backend | Native F1 | SP F1 | UP F1 | SR F1 | Editing calls (SP / UP / SR) | SP call reduction vs. UP |
|---|---:|---:|---:|---:|---:|---:|
| PropMem | 62.13 | 65.92 | 66.47 | 64.88 | 916 / 1,998 / 910 | 54.15% |
| Mem0 | 48.14 | 54.58 | 56.58 | 53.72 | 997 / 1,988 / 996 | 49.85% |
| SimpleMem | 46.95 | 47.37 | 48.12 | 46.95 | 324 / 1,990 / 325 | 83.72% |

SP improves native F1 by 3.79, 6.44, and 0.42 points and exceeds same-gate
rewriting on all three backends. UP retains higher F1 while using more editing
calls. These are incremental logical editor calls, excluding native memory
construction and querying; the reductions do not measure total system cost.
Some SP/UP calls share cached responses, so call allocations cannot be summed
as physical API requests. Gains over native answers include rereading original
source records. The follow-up does not add the upstream full-system MemMend chain.

All completed external-baseline auxiliary arms and paired differences, including
adverse differences, are retained in the [external-baseline report](docs/results/external_baselines_20261114.md).
The [gate report](docs/results/gate_sensitivity_20261115.md) preserves all nine
policies; G20 remains the original main setting. Older dated research notes
describe their status at the time they were written.

## Scope and attribution

This is a **code archive**, not a release of all evaluation data. Credentials,
private environment files, raw conversations, per-question model responses,
databases, logs, virtual environments, and the manuscript are excluded.
Download benchmark data from its original provider and follow its terms.
Historical runtime source under `data/` is intentionally included.

The dialogue-memory package includes code from
[ProsusAI/MemEval](https://github.com/ProsusAI/MemEval); trajectory experiments
include code from [LongMemEval-V2](https://github.com/xiaowu0162/LongMemEval-V2).
Original licenses, notices, and source attribution are preserved. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md),
[`MemEval/LICENSE`](MemEval/LICENSE), [`MemEval/NOTICE`](MemEval/NOTICE), and
[`LongMemEval-V2-upstream-gateway/LICENSE`](LongMemEval-V2-upstream-gateway/LICENSE).
