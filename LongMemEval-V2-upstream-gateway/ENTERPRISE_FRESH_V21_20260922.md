# Enterprise 从原始数据重新检索、回答及修正

入口：`run_enterprise_fresh_v21.py`。用于检验此前 Enterprise **156/211**、其中拒答题 **30/56**，在重新检索和生成后能否复现。运行结果尚未产生，这两个数字只是比较目标。

本次复跑保留当前方法的**题类分流**：v13/v17/v21 根据数据集拒答标签决定是否应用修正；普通题最终保留本次 v11 的答案。标签和评分不发送给 Reader。全部 211 题参与各阶段的机制预检，满足阶段条件时才调用模型。因此这是按已知题类分流的开发集复现，不能作为无需题类标签的通用系统成绩。

## 远端启动

在 `LongMemEval-V2-upstream-gateway` 仓库目录执行。数据目录需包含 `questions.jsonl`、`trajectories.jsonl`、`haystacks/lme_v2_small.json` 及 Enterprise 引用的截图；原有数据目录是软链接也可使用。

```bash
tar -xzf enterprise_fresh_v21_update_20260922.tar.gz
sha256sum -c ENTERPRISE_FRESH_V21_SHA256SUMS

export KEYS_FILE="$PWD/keys_pool/set_keys.sh"
export DATA_ROOT="$PWD/data/longmemeval-v2"
FRESH_RUN="runs/enterprise_fresh_v21_$(date +%Y%m%d_%H%M%S)"

python -u run_enterprise_fresh_v21.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$FRESH_RUN" \
  --dry-run

set -o pipefail
python -u run_enterprise_fresh_v21.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$FRESH_RUN" \
  2>&1 | tee "${FRESH_RUN##*/}.log"
```

若原始数据仍放在相邻仓库，改为：

```bash
export DATA_ROOT="$(realpath ../LongMemEval-V2/data/longmemeval-v2)"
```

`--dry-run` 检查原始数据、211/56 分母、截图路径和完整配置，不调用模型、不创建输出目录。正式运行要求输出目录不存在。新入口暂不提供续跑参数；中断时保留当前文件，并在顶层 manifest 标记中断阶段。

## 实际执行的阶段

| 目录 | 输入与行为 |
| --- | --- |
| `00_source` | 原始数据 → 重新嵌入/semantic Top-10 → focused 检索，保留来源与截图 → 首轮 Reader → Judge |
| `01_full_v11` | 读取本次 `00_source`，依次运行 v5/v6/v9/v10 与符合条件的 UNKNOWN recovery |
| `02_v13` | 读取本次 source/v11，重新生成与选择 |
| `03_v17` | 读取本次 source/v11/v13，重新生成与选择 |
| `04_v21` | 读取本次 source/v11/v13/v17，程序构造候选并由 Reader 选择 |

每道题的初始答案和检索证据都在本次重新产生。后续失败、跳过或拒绝修正时，保留的是本次较早阶段的答案。相同答案的 Judge 评分可在本次阶段间复用。没有任何历史 run 目录作为输入，也不加载旧的 Web 结果。

检索设置沿用当前 `run_semantic_top10_focused_foreground.sh` 的 focused 配置：`agentrunbook_c_v2`、`semantic_top10`、保存原始来源、问题截图输入。检索模型为 `gpt-5.4-mini`，reasoning effort 为 `xhigh`，Embedding 为 `userprofile_gotchas`；检索 worker 为 8，完整 agent attempt 上限 1200 秒、最多 2 次，内部 HTTP retry 为 1。1200 秒覆盖包含多次模型/工具调用的整段检索，并不提高部署端单请求的 500 秒限制。

Reader 均为 `userprofile_reader_2`，显式开启 thinking，8 并发，SSE，每次接受答案的截止时间为 450 秒，SDK 自动重试为 0。

| Reader 阶段 | 输出预算 |
| --- | ---: |
| 初始 source Reader | 20,000 tokens |
| v11 内的 blind v5 | 131,072 tokens |
| v6、v9、v10、recovery、v13、v17、v21 | 16,384 tokens |

这些是不同阶段原有的预算，128k 预算不会延长部署端的 500 秒上限。Judge 使用当前评估器与 `gpt-5.2`，保留各冻结阶段的评分/重试逻辑；Reader 的单次尝试政策不代表 Judge 也只调用一次。

初始 Reader 相比旧 source 的运行方式有明确差异：并发从 4 调至 8；thinking 从依赖服务端默认改为显式开启；使用严格 SSE 完整性检查、450 秒截止和一次尝试。初始回答提示词、采样设置和 20k 预算保持当前来源方法。后续 v11/v13/v17/v21 的冻结方法文件未修改。历史 source 中没有足够的检索模型记录来证明当前模型与历史完全相同，本次会保存实际配置。

## 结果与核验

完成后读取顶层 `aggregated_metrics.json`：

- `enterprise`：全部 211 题。
- `abstention`：56 道拒答题。
- `ordinary`：155 道普通题，按真正应用的最终答案统计。
- `matches_or_exceeds_target`：分别与 156/211、30/56 比较。

顶层 `predictions.jsonl` 保存全部最终答案。`fresh_manifest.json` 绑定代码、原始 JSON 元数据、配置、软件版本、各阶段文件和最终文件哈希；应与整个运行目录一起保留。source 检索工作区包含合法软链接，manifest 记录链接目标而不递归遍历它们；真正提供给模型的图片内容记录在提示词文件中。截图预检只检查可用性，未对整个原始截图库逐像素制作快照。

普通题的后续修正仍有独立诊断结果；`04_v21` 的 `normal_controls.final` 不是已应用的普通题成绩。顶层汇总会核对最终预测等于各题的 `applied_answer`，并与 v21 的全量/拒答指标交叉校验。

## 文件与离线验证

新增执行文件只有：

- `run_enterprise_fresh_v21.py`
- `evaluation/fresh_enterprise_reader.py`
- `evaluation/fresh_enterprise_stages.py`

代码包同时携带冻结依赖、检索模板及配置，便于远端版本一致；不含凭证、数据集或实验输出。

```bash
python -m unittest \
  tests.test_fresh_enterprise_reader \
  tests.test_fresh_enterprise_stages \
  tests.test_enterprise_fresh_v21 -q
```

验证使用合成 211 题与模拟 HTTP，涵盖调用参数、8 并发、流完整性、超时、阶段隔离和最终汇总。本地没有启动实际模型评估；能否达到目标必须以这次远端完整运行的结果为准。
