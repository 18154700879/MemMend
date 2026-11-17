# Running the MemMend research code

Canonical repository: https://github.com/18154700879/MemMend.
The commands below intentionally keep the frozen `evimem` module and protocol
names. The project and paper are named MemMend; renaming those internal
identifiers would change the recorded execution and source-integrity checks.

## Environments

Install Python 3.11 or newer and `uv`, then run `uv sync --extra dev` from
`MemEval/`. The checked-in `uv.lock` preserves the base dependency resolution.
Do not combine the two subprojects' environments implicitly; trajectory code
has its own `requirements.txt`, `requirements-torch.txt`, and `environment.yml`.

The November external-baseline adapters validate these distribution versions:

```text
mem0ai==1.0.11
simplemem==0.1.0
```

SimpleMem additionally needs `dateparser`, `lancedb`, `pylance`, `pyarrow`, and
`tantivy`; consult the adapter and its offline protocol for the recorded
interfaces. The broad optional `benchmark` extra is inherited from the upstream
package and is not itself an exact lock of the November external-baseline
environment. Create a separate environment and pin the two adapters when
reproducing that comparison.

## Data and saved-run dependencies

This repository intentionally contains source files under `MemEval/data/`,
but no full benchmark datasets or saved model-response caches. Data preparation
entry points include:

- `MemEval/scripts/prepare_evimem_validation_data.py`
- `MemEval/scripts/prepare_evimem_perltqa.py`
- `MemEval/scripts/prepare_evimem_lmev2_revision_20261112.py`
- `LongMemEval-V2-upstream-gateway/data/download_data.py`
- `LongMemEval-V2-upstream-gateway/data/prepare_data.py`

Run an entry point with `--help` and supply the benchmark inputs named in its
protocol. Native-answer editing additionally requires the completed external
baseline campaign and recorded source ancestry. Gate sensitivity requires the
original AR candidates, ungated edits, and their bound Judge records. Those
studies cannot reconstruct their published numbers from code alone.

## Credentials and machine-specific launchers

No credentials are distributed. `MemEval/.env.example` documents the upstream
configuration variables. Core transports accept the role-specific
`READER_API_KEY` / `READER_API_KEYS`, `READER_BASE_URL`,
`EVALUATOR_API_KEY` / `EVALUATOR_API_KEYS`, and `EVALUATOR_BASE_URL` variables.

The frozen operational wrapper `scripts/evimem_gateway_runtime.py` is preserved
exactly: it loads an external, machine-specific key file and verifies the
original authorized application identity. Several historical launchers have
similar `KEY_ENV_FILE` or `keys_file` dependencies. Setting `OPENAI_API_KEY`
alone does **not** replace that wrapper's bootstrap. On a different machine,
configure a local copy of the operational wrapper for your own credential
provider, or call the core implementation with your own compatible client.
Do not place secrets in versioned files or commit a populated `.env`.

The paired subproject layout preserves the default relative path used by the
November LongMemEval-V2 preparation script. The historical trajectory scorer
still contains its original absolute `NATIVE_ROOT`; configure that path in a
local copy for a new machine. Keep the native grader's SHA-256 check enabled.

The recorded Reader/editor snapshot is `gpt-5.6-sol-2026-07-09`, with low
reasoning and a 2,400-token output cap. The Judge snapshot is
`gpt-5.2-2025-12-11`, with no reasoning and a 512-token output cap. These are
the identifiers recorded by the original gateway; their availability through
another provider is not assumed. A different model or changed operational
source must have a new experiment identity and output directory.

## Experiment entry points

Run these from `MemEval/`; inspect their `--help` before setting input paths:

| Study | Entry point |
|---|---|
| Full chain and selected revision | `scripts/evimem_gateway_runtime.py` and `scripts/evimem_selected_campaign.py` |
| Component controls | `scripts/run_evimem_mechanisms.py` |
| Source-obligation × local-edit policy | `scripts/evimem_selected_campaign.py` with `experiments/evimem_source_edit_factorial_sol_v1.json` |
| Routing at matched expected costs | `scripts/evaluate_evimem_routing_fixed_outputs.py` |
| LongMemEval-V2 transfer | `scripts/run_evimem_trajectory_transfer.py` |
| External baselines | `scripts/run_external_baselines_20261114.py` |
| Native-answer edits | `scripts/run_native_editor_20261115.py` |
| Gate sensitivity | `scripts/evaluate_evimem_gate_sensitivity_20261115.py` |
| Sequential follow-up queue | `scripts/evimem_followup_campaign_20261115.py` |

Dated designs under `experiments/` define the allowed branches, coverage,
budget, retry rules, and analysis. Historical runtime copies under `data/`
describe the code actually frozen for those runs. Do not combine a modified
runtime with old score manifests or treat a recovered subset as a full run.

## Offline checks

Core and synthetic tests do not require paid model requests. The three recent
follow-up suites can be run from `MemEval/`:

```sh
uv run pytest -q tests/test_native_editor_20261115.py tests/test_evimem_gate_sensitivity_20261115.py tests/test_evimem_followup_campaign_20261115.py
```

Some historical integration tests require the original saved artifacts or
environment; the repository does not claim that every historical integration
test is self-contained. Release syntax and source-integrity checks are
documented in `RELEASE_MANIFEST.json`.
