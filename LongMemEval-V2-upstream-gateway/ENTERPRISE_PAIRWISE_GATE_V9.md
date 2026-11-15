这套流程先用已有 Enterprise 证据生成 v6 答案，再由 v9 在两个固定答案中匿名选择，最后独立确认初次评分发生变化的案例。三个阶段都不修改原始答案或原始成绩，`applied_revisions=0`；不重新检索。

2026-09-18 full80 已完成：配对评分 **38/80→39/80，1 改善、0 退步**；全部56拒答19→20，普通对照19→19。唯一变化题双侧复评一致，但仍有目标查询状态证据缺口；另有同候选跨阶段Judge分歧，不能据此宣称稳健提升。完整数据、成本和边界见[结果报告](analysis/ENTERPRISE_PAIRWISE_GATE_V9_RESULT_20260918.md)。此前 dev16/dev24 是开发诊断，不能作为 Enterprise 全集提升的结论。这里的 80 题包括全部 56 道 benchmark abstention 题和 24 道普通对照题，是诊断队列，不是新 holdout；其中 44 道非 dev24 abstention 题也不保证从未在其他历史实验中出现。

在本地仓库根目录、conda `longmemeval` 环境运行：

```bash
conda activate longmemeval
cd /Users/ss/projects_0915/LongMemEval-V2-upstream-gateway
export KEYS_FILE="$PWD/keys_pool/set_keys.sh"
```

三个 CLI 入口会静默加载 `KEYS_FILE`；默认就是仓库下的 `keys_pool/set_keys.sh`，相对路径按仓库根目录解析。需要 Reader/Evaluator 的凭证；若未分别配置，bootstrap 会尝试从 `OPENAI_API_KEYS` / `OPENAI_API_KEY` 补齐。

依次执行，每一步正常退出后再进入下一步：

1. **v6 full80 生成**：只看保存的证据及从来源提取的 UI 事实，不看旧答案。程序在生成后比较新旧答案，并评分有效的新候选。

   ```bash
   python run_enterprise_facts_abs.py
   ```

2. **v9 匿名固定答案选择**：读取已完成的 v6 输出。只有有效且与旧答案不同的候选才触发 gate 请求，路由不使用候选得分。两个答案按输入哈希确定 A/B 顺序，不向模型透露哪个是旧答案；gate 只能选 A、B 或 TIE，不能改写或生成第三个答案。

   ```bash
   python run_enterprise_pairwise_gate_abs.py
   ```

   输出只接受严格的 `A` / `B` / `TIE`，或单个完整的 `\boxed{A}`、`\boxed{B}`、`\boxed{TIE}`；额外解释或重复标签判为无效。超时、截断、格式无效、TIE，以及没有有效新候选的题，均保留旧答案。**保留不代表已确认旧答案正确或证据充分**，`no_changed_candidate` 也不等于检索缺失。程序不验证语义蕴含。

3. **独立评分确认**：v9 完成后，可先预检，再正式运行。预检不加载凭证、不调用 Judge。

   ```bash
   python analysis/confirm_enterprise_pairwise_gate_scores.py --dry-run
   python analysis/confirm_enterprise_pairwise_gate_scores.py
   ```

   只对初次结果为 improved/regressed 的全部案例，以原 Judge 配置分别复评 baseline 和候选各一次。这是评分稳定性检查，不是重新评分整个 full80；所有分歧都会保留，不择优取分，也不覆盖初次成绩。

默认源目录名 `S` 为：

```text
upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050
```

下表的 `S` 表示上述完整目录名，所有路径均相对仓库根目录。

| 阶段 | 默认目录 | 主要报告 |
| --- | --- | --- |
| 原始结果 | `runs/S` | 保存的源数据 |
| v6 生成 | `runs/S_facts_reader_v6_abs56_control24_20260918` | `aggregated_metrics.json`、`cohort_metrics.json` |
| v9 选择 | `runs/S_pairwise_gate_v9_abs56_control24_20260918` | `aggregated_metrics.json`、`cohort_metrics.json` |
| 独立确认 | `analysis/enterprise_pairwise_gate_v9_abs80_score_confirmation_20260918` | `confirmation.json` |

v6 和 v9 均为并发 4、`max_tokens=16384`、显式开启 thinking、450 秒绝对 Reader 截止时间、SSE、SDK 重试为 0；每次执行对每道待处理题只请求一次。独立确认沿用原 Judge 的 SDK 重试策略。

重复执行相同命令会检查身份指纹并恢复：已完成的评估和评分缓存复用；未完成的 Reader/gate 请求可在下一次显式执行时重试。已完成但格式无效的 `invalid_review` 是终态，不自动修复或重试。独立确认按题、按 baseline/candidate 两侧复用评分缓存，只补尚未完成的一侧。输入、方法或配置不匹配时拒绝复用，应换新输出目录；首次使用的目录须不存在或为空。生成、gate、确认目录必须分开。

**启动 gate 后，要冻结它绑定的 generation 目录。** gate 要求 v6 最新 invocation 已完整结束，持有 generation 的共享锁，并绑定 `pilot_manifest.json`、`review_outputs.jsonl`、`aggregated_metrics.json` 和每题 `review_checkpoints/<qid>/result.json` 的哈希；同时核验来源、方法和输入身份。单题失败不妨碍一次 generation invocation 正常结束，失败题会保留旧答案。重新执行 generation 即使没有新增模型请求，也可能更新运行记录和文件哈希，因此之后必须使用新的 gate 输出目录，不能继续复用旧 gate 目录。独立确认同样要求 v9 完成、v6/v9 均未运行，并验证两阶段身份。

新实验目录通过 Python 函数传入，不要修改已冻结的代码。两个主 launcher 没有 `--resume`、`--output-dir` 等 CLI 参数。真实接口为：

```python
# run_enterprise_facts_abs
def run_review(*, run_dir=None, output_dir=None, dry_run=False): ...
# run_enterprise_pairwise_gate_abs
def run_review(*, run_dir=None, generation_dir=None, output_dir=None, dry_run=False): ...
# analysis.confirm_enterprise_pairwise_gate_scores
def run_confirmation(*, run_dir=None, output_dir=None, dry_run=False): ...
```

直接调用函数会跳过 CLI 的凭证 bootstrap：**调用进程必须已经加载并导出 Reader/Evaluator 凭证，仅设置 `KEYS_FILE` 不够。** 在已配置凭证的 Python 进程中，新实验可按下例执行；目录名可自行替换：

```python
from pathlib import Path
from run_enterprise_facts_abs import SOURCE_NAME, run_review as generate
from run_enterprise_pairwise_gate_abs import run_review as select
from analysis.confirm_enterprise_pairwise_gate_scores import run_confirmation

source = Path("runs") / SOURCE_NAME
generation = Path("runs/enterprise_facts_v6_full80_rerun01")
gate = Path("runs/enterprise_pairwise_v9_full80_rerun01")
confirmation = Path("analysis/enterprise_pairwise_v9_full80_rerun01_confirmation")

generate(run_dir=source, output_dir=generation)
select(run_dir=source, generation_dir=generation, output_dir=gate)
run_confirmation(run_dir=gate, output_dir=confirmation)
```

每个函数均支持 `dry_run=True`，但 gate/confirmation 的预检仍要求前一阶段已经完成。恢复已开始的 gate 时，只执行 `select(...)`，不要先重复执行 `generate(...)`；恢复确认时只执行 `run_confirmation(...)`。

成本分别查看 `stage_costs.generation` 和 `stage_costs.gate` 的请求量、Reader 用时和评分用时；gate 报告中的 `transport` 仅表示 gate 阶段。复用的完整 generation 成本仍单独列出，不能把 gate 用时当作全流程成本。独立确认还会额外调用 Judge，新增与复用评分数量见其 `confirmation.json`。成效应同时报告改善、退步、覆盖率和回退题数，保留旧答案后的配对成绩不等于独立回答准确率。
