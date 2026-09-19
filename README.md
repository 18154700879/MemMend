# LongMemEval-V2


<p align="center">
  <a href="https://xiaowu0162.github.io/longmemeval-v2/"><img src="https://img.shields.io/badge/🌐-Website-2a75d0?style=flat-square" height="23"></a>
  <a href="https://arxiv.org/pdf/2605.12493.pdf"><img src="https://img.shields.io/badge/📝-Paper-d03c36?style=flat-square" height="23"></a>
  <a href="https://huggingface.co/datasets/xiaowu0162/longmemeval-v2" ><img src="https://img.shields.io/badge/🤗-Data-167f5f?style=flat-square" height="23"></a>
  <a href="https://xiaowu0162.github.io/longmemeval-v2/#leaderboard" ><img src="https://img.shields.io/badge/🏆-Leaderboard-d89216?style=flat-square" height="23"></a>
</p>

**LongMemEval-V2: Evaluating Long-Term Agent Memory Toward Experienced Colleagues**

[Di Wu](https://xiaowu0162.github.io/),
[Zixiang Ji](https://www.linkedin.com/in/zixiang-ji-56902624b/),
[Asmi Kawatkar](https://www.linkedin.com/in/asmi-kawatkar),
[Bryan Kwan](https://www.linkedin.com/in/kwan-bryan),
[Jia-Chen Gu](https://jasonforjoy.github.io/index.html),
[Nanyun Peng](https://vnpeng.net/), and
[Kai-Wei Chang](https://kwchang.net/)



This is the official LongMemEval-V2 repository. It contains the public
evaluation harness, data preparation tools, leaderboard packaging utilities,
and the memory baselines reported with the benchmark.

## Overview

LongMemEval-V2 evaluates whether memory systems can help agents acquire the
experience needed to become knowledgeable colleagues in customized
environments. The benchmark pairs manually curated questions with long
histories of multimodal web-agent trajectories. A memory system consumes the
trajectory history and returns compact evidence for downstream question
answering; evaluation targets both answer accuracy and query latency.

LongMemEval-V2 contains:

- 451 manually curated questions.
- 5 memory abilities.
- Up to 500 trajectories per haystack.
- Up to 115M tokens in the largest haystacks.
- Two domains: web and enterprise.
- Two public leaderboard tiers: small and medium.

The benchmark tests five core memory abilities:

- **Static state recall**: remembers important landmarks, page layouts, module
  affordances, and subtle state differences.
- **Dynamic state tracking**: understands how states and actions change the
  environment over time.
- **Workflow knowledge**: knows the steps needed to complete recurring tasks in
  customized environments.
- **Environment gotchas**: recognizes recurring local failure modes and avoids
  environment-specific traps.
- **Premise awareness**: detects assumptions that are valid elsewhere but wrong
  in the current deployment.

## Repository Layout

```text
data/                 download, preparation, and validation scripts
evaluation/           evaluation runner, scoring code, configs, and shell wrappers
leaderboard/          metric merging, LAFS scoring, and submission packaging
memory_modules/       memory backend implementations
```

The repository implements the following memory modules:

- `no_retrieval`: no memory context.
- `rag_query_to_slice`: RAG query to raw state slices.
- `rag_query_to_slice_notes`: RAG query to raw state slices plus trajectory
  notes.
- `agentrunbook_r`: AgentRunbook-R.
- `codex`: vanilla Codex coding-agent memory baseline.
- `agentrunbook_c`: AgentRunbook-C.

## Setup: Environment

LongMemEval-V2 uses Python 3.11. The default conda environment installs
PyTorch through `requirements-torch.txt`. For CUDA 12.4 machines, the torch
install command is:

```bash
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --extra-index-url https://download.pytorch.org/whl/cu124
```

Create the environment and install the package:

```bash
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda activate lme-v2-release
pip install -e .
```

Researchers using a different CUDA or CPU setup should install the appropriate
PyTorch build first, either with a direct `pip install` command or by editing
`requirements-torch.txt` before creating the environment.

The environment does not include vLLM. Start or forward your own
OpenAI-compatible model servers, then point the scripts to them. The paper runs
use Qwen3.5-9B as the fixed reader and Qwen3-Embedding-8B for embedding-based
methods. For `codex` and `agentrunbook_c`, download Codex v0.117.0 separately
and set `CODEX_BINARY`.

## Setup: Data

Download and prepare:

```bash
python data/download_data.py --data-root data/longmemeval-v2
export DATA_ROOT="$(pwd)/data/longmemeval-v2"
python data/prepare_data.py --data-root "$DATA_ROOT" --mode symlink
python data/validate_data.py --data-root "$DATA_ROOT" --tier small
```

The default dataset repository is
`xiaowu0162/longmemeval-v2`. Screenshot bundles are stored as `.tar.gz`
archives under `trajectory_screenshots/`; `prepare_data.py` extracts them when
needed and links the resulting directories into:

```text
screenshots/<trajectory_id>/<step>.png
```

## Setup: Model Endpoints and Software

Example endpoint settings:

```bash
# for all experiments
export READER_BASE_URL=http://localhost:8023/v1
export READER_MODEL=Qwen/Qwen3.5-9B

# additionally for RAG and AgentRunbook-R
export LME_CONTROLLER_BASE_URL=http://localhost:8023/v1
export LME_CONTROLLER_MODEL=Qwen/Qwen3.5-9B
export LME_EMBEDDING_BASE_URL=http://localhost:8114/v1
export LME_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
```

Set for LLM judge (default `gpt-5.2` with `medium` reasoning):

```bash
export OPENAI_API_KEY=...
```

For Codex and AgentRunbook-C:

```bash
export CODEX_BINARY=/path/to/codex-binary
export CODEX_MODEL=gpt-5.4-mini
export CODEX_REASONING_EFFORT=xhigh
```

Codex also expects common command-line tools such as `rg` and `find`.

For the gateway-backed official-runtime lane, use exactly Codex CLI v0.117.0 and
the Responses protocol. Credentials stay in environment variables and are copied
into an isolated per-run `CODEX_HOME`; they are never included in command-line
arguments or run provenance:

```bash
export CODEX_BINARY=/path/to/codex-0.117.0
export CODEX_GATEWAY_BASE_URL=https://gateway.example/v1
DOMAIN=enterprise QUESTION_IDS=id1,id2 bash run_agentrunbook_c_codex_foreground.sh
```

The launcher runs `agentrunbook_c`, not `agentrunbook_c_v2`, and writes to a
distinct `agentrunbook_c_codex-v0117` run directory. Use
`RESUME=1 RUN_DIR=/path/to/run` to resume. First validate one non-image question
and one image-bearing question; Chat Completions compatibility alone does not
establish that the gateway supports Codex's Responses transport.

## Reproducing Baselines

Each shell script accepts extra argparse flags after the environment variables:

```bash
export DATA_ROOT=/path/to/longmemeval-v2
export OUTPUT_ROOT=runs
export TIER=small

evaluation/scripts/run_no_retrieval.sh
evaluation/scripts/run_rag_query_to_slice.sh
evaluation/scripts/run_rag_query_to_slice_notes.sh
evaluation/scripts/run_agentrunbook_r.sh
evaluation/scripts/run_codex.sh
evaluation/scripts/run_agentrunbook_c.sh
```

Each script runs both the web and enterprise domains for the selected tier, writing
outputs such as `runs/no_retrieval_web_small` and
`runs/no_retrieval_enterprise_small`. Set `TIER=medium` to run LME-V2-Medium.

For the matched AgentRunbook-C v2 navigation experiment, `userprofile_reader_2` is the gateway deployment alias for the same Qwen3.5-9B Reader used by the official setup. Run one domain and one mode at a time in the foreground:

```bash
DOMAIN=enterprise NAVIGATION_MODE=agent_only bash run_navigation_mode_foreground.sh
DOMAIN=enterprise NAVIGATION_MODE=semantic_top10 bash run_navigation_mode_foreground.sh
DOMAIN=enterprise NAVIGATION_MODE=label_aware_top10 bash run_navigation_mode_foreground.sh
DOMAIN=web NAVIGATION_MODE=agent_only bash run_navigation_mode_foreground.sh
DOMAIN=web NAVIGATION_MODE=semantic_top10 bash run_navigation_mode_foreground.sh
DOMAIN=web NAVIGATION_MODE=label_aware_top10 bash run_navigation_mode_foreground.sh
```

The three modes share one frozen runtime configuration. Semantic and label-aware modes use the same raw-question embedding query and differ only in structural reranking; both treat Top-10 as navigation hints and retain full-haystack fallback. The launcher does not automatically start a multi-run campaign.

For experiment B (complete UI/event evidence inside the same semantic Top-10), run
`DOMAIN=enterprise bash run_complete_evidence_foreground.sh`.
Set `BASELINE_RUN_DIR=/absolute/path/to/A_run` to replay A's exact shortlist.
See [COMPLETE_EVIDENCE_B.md](COMPLETE_EVIDENCE_B.md) for smoke tests, budgets, resume, and diagnostics.

For the experimental evidence-first refinement of `semantic_top10`, run
`DOMAIN=enterprise bash run_evidence_first_foreground.sh` (or `DOMAIN=web`).
It keeps the semantic shortlist and full-haystack Agent search, supplies complete
source units for navigation, aligns recorded actions with their observations,
and retains candidate evidence after exhausted retrieval attempts. Reader/Judge
settings match the baseline launcher. See [EVIDENCE_FIRST_20260910.md](EVIDENCE_FIRST_20260910.md)
for validation and matched comparisons; no accuracy improvement has yet been measured.

The focused Top-10 variant adds local state search, complete control inspection,
and action timelines while retaining the original Agent-selected Reader spans.
It also offers independently selectable question-image input and validated output
checkpoints. Run `TOP10_VARIANT=focused bash run_semantic_top10_focused_foreground.sh`;
use `TOP10_VARIANT=control` with the same Reader for a comparison without the local tools.
See [SEMANTIC_TOP10_FOCUSED_20260912.md](SEMANTIC_TOP10_FOCUSED_20260912.md)
for deployment, the original/control/focused profiles, and validation limits.

Each run writes `aggregated_metrics.json`. To combine matching enterprise and web runs for the same method and tier:

```bash
python leaderboard/combine_aggregated_metrics.py \
  runs/agentrunbook_r_enterprise_small/aggregated_metrics.json \
  runs/agentrunbook_r_web_small/aggregated_metrics.json \
  -o runs/agentrunbook_r_small_combined_metrics.json
```

## Implementing Your Method

Memory backends inherit from `memory_modules.memory.Memory`. For a minimal
example, see `memory_modules/no_retrieval.py`; for indexed retrieval examples,
see `memory_modules/rag.py` and `memory_modules/agentrunbook_r.py`.

A backend should:

- decorate the class with `@register_memory`;
- set a unique `memory_type`;
- implement `insert(self, trajectory)`, which receives each full trajectory
  object selected for the current haystack;
- implement `query(self, query, query_image=None)`, which receives the question
  text and optional question screenshot path.

`query` must return a list of memory context items:

```python
[
    {"type": "text", "value": "retrieved notes or evidence"},
    {"type": "image", "value": "/absolute/or/relative/path/to/image.png"},
]
```

Text values must be non-empty strings. Image values must point to existing
files. The harness appends these items to the reader prompt and enforces
`--memory-context-max-tokens` before calling the answer model.

During `query`, the backend can call `self.get_query_context()` to access
`question_id`, `question_type`, and the raw question item. Optional hooks include
`post_query_hook(...)` for per-query metadata and `_save_backend(...)` /
`_load_backend(...)` for persisted memory state.

To run a new backend directly, create a memory config JSON:

```json
{
  "memory_type": "your_memory_type",
  "memory_params": {}
}
```

Then pass it to `evaluation/harness.py` with `--memory-config-path`. To expose
the method through `evaluation/run_eval.py` and the shell wrappers, add the
method name and config construction there as well.

## Submitting to Leaderboard

Leaderboard entries measure how much a memory system improves the released
baseline + AgentRunbook accuracy-latency frontier. The score is LAFS gain over
the fixed reference frontier, and a submission may include multiple latency
operating points for the same method and tier.

See [leaderboard/README.md](leaderboard/README.md) for the full packaging
instructions.

Submit leaderboard packages through the
[submission form](https://forms.gle/rxUpiuRKDERqpqSi9). Please do not submit
leaderboard entries as GitHub issues. Informal submission issues will be closed
or deleted.

## Citation


```bibtex
@article{wu2026longmemevalv2,
      title={LongMemEval-V2: Evaluating Long-Term Agent Memory Toward Experienced Colleagues}, 
      author={Di Wu and Zixiang Ji and Asmi Kawatkar and Bryan Kwan and Jia-Chen Gu and Nanyun Peng and Kai-Wei Chang},
      year={2026},
      eprint={2605.12493},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.12493}, 
}
