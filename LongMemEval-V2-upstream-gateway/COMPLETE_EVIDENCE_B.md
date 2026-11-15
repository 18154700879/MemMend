# B：固定 Semantic Top-10，构造完整控件与事件证据

B 复用 `semantic_top10` 的 trajectory embedding 文档、query、排序和 K=10。
只在这些候选中读取原始 states，构造完整字段、选项集合、列头集合和连续事件证据。
不运行旧 radius-1 embedding slicing，不调用 Retrieval Agent，不扩展到 Top-10 外。
局部单元采用确定性的词项匹配、页面和证据类型特征排序，没有新增 embedding/reranker/LLM 调用。
路由不读取答案、question_type、category、evaluator 或历史分数。

## 远端启动

在项目根目录运行，沿用已有 `keys_pool/set_keys.sh` 和 `data/longmemeval-v2`：

```bash
# Enterprise 211 题
DOMAIN=enterprise bash run_complete_evidence_foreground.sh

# Web 240 题
DOMAIN=web bash run_complete_evidence_foreground.sh
```

结果目录带 `_semantic_top10_complete_units_b_`，与 A 分开，不会自动启动下一组。
Reader/Judge、采样参数、并发、completion 上限和 harness 的 200,000-token memory 上限
继承同一个 `run_navigation_mode_foreground.sh`。

推荐先做五题 smoke test（只检查运行，不用于估计准确率增益）：

```bash
DOMAIN=enterprise QUESTION_IDS='19935d2d,247bf724,329742b1,2d4e08b9,eb3cfd03' \
  bash run_complete_evidence_foreground.sh
```

## 复用 A 的确切候选

```bash
DOMAIN=enterprise BASELINE_RUN_DIR=/absolute/path/to/A_run \
  bash run_complete_evidence_foreground.sh
```

从 A 的 `query_traces/<qid>/attempt_*/summary.json` 读取最后一次 attempt 的
`hybrid_prefilter.candidate_trajectories`，保持 ID 和顺序一致，不调用 embedding。
校验题目原文、semantic 模式、候选数量/顺序、当前 haystack 成员和 state count。
缺失或不兼容会显式报错，不会静默重算 shortlist。最后一次 Agent 即使超时，
只要保存了成功的 semantic prefilter，仍可复用。

不要在 B 运行或断点续跑期间改动 A 的目录。使用相同数据集；旧日志没有轨迹内容 hash，
state count 校验不能证明源数据完全一致。较早的混合 Reader/选择性补跑结果也不能视为严格单变量对照。

不传 `BASELINE_RUN_DIR` 时，B 执行现有 semantic prefilter：保证同一算法和输入处理，
但不会声称等同于某次历史运行的候选。每题都会保存实际候选 ID 和 hash。

```bash
# 需要时重新建立同配置 A
DOMAIN=enterprise NAVIGATION_MODE=semantic_top10 bash run_navigation_mode_foreground.sh

# 续跑 B；保留原来的 BASELINE_RUN_DIR 和 B_MAX_* 设置
DOMAIN=enterprise RESUME=1 RUN_DIR=/absolute/path/to/interrupted_B_run \
BASELINE_RUN_DIR=/absolute/path/to/A_run bash run_complete_evidence_foreground.sh
```

## 证据与预算

- 控件：保留完整 recorded subtree，不按查询词删除选项或字段属性。
- 列头：保留同一 table/grid 下全部记录到的 columnheader subtree 及顺序，明确声明排除了 data rows。
- 表单：投影同一 form/root 的全部内容控件及祖先，排除导航栏；不宣称包含整页全部文本。
- 事件：按操作对象生成至提交/更新/页面变化等边界的片段，保留区间内全部 actions 和完整观察投影，最多六步。
  沿用当前 Reader packet 的约定：state i 的 action 位于 observation i 和 i+1 之间。
  局部事件不代表整个 workflow，不能据此否定未观察到的其他步骤。
- 页面：解析 ServiceNow `/target/` 真实页面和 record ID，保留完整 URL 与控件祖先路径，区分 form/list/filter/dialog。
- 图片：附上已选 states 的截图并去重，紧邻来源单元和 caption；不新增视觉召回模型。
- 预算：完整接受或跳过一个单元，继续尝试后面的较小单元；不截断单元正文。最多使用 20 个不同源 states。

默认额外 packing 上限：24 单元、每单元 60,000 字符、总文本 200,000 字符。
实际 Reader 输入通常比 A 短，这是本实验的上下文构造变化；相同 harness token 上限不等于相同实际 token 消耗。
截图沿用 harness 图片 token 计数。检查 `memory_context_was_truncated`，识别最后一层 harness 截断。

```bash
DOMAIN=enterprise B_MAX_ITEMS=24 B_MAX_UNIT_CHARS=60000 \
B_MAX_TOTAL_CHARS=200000 B_MAX_EVENT_STEPS=6 \
  bash run_complete_evidence_foreground.sh
```

完整 recorded subtree 不等于完整数据库或所有可能选项。Reader 要结合展开状态、数量、分页、过滤条件和问题范围判断缺失。
原始数据若已有 `[truncated]`，会明确标记，不能据其得出完整集合的结论。
无匹配且能装入预算的单元时返回空 memory，记录 `no_fitting_evidence`，不启动 Agent 或扩召回。
文本匹配和 AXTree 结构提取是启发式；视觉主导的问题需要单独验证。

## 诊断

每题 `query_traces/<qid>/attempt_*/sandbox/complete_evidence.json` 以及最终逐题结果的
`memory_post_query_metadata.complete_evidence` 保存：

- 候选 ID、顺序 hash、候选来源与 A summary hash；
- 所选单元的页面/控件范围、canonical state positions、零基原文行范围和文本 hash；
- 单元/state 数、总字符、截图数、缺失截图数；
- 因单元/总字符/state/item 预算跳过的数量，以及重复和无匹配数量；
- `truncated_units=0`（B 自身不截断）和各单元原始截断标记。

比较总分、七类得分、UNKNOWN、空 memory、失败、Reader tokens、检索耗时和截图数量。
失败分析按：正确轨迹是否在 Top-10 → 正确控件是否提取 → 是否被预算排除 → Reader 是否正确使用。

## 验证

```bash
python -m pytest tests/test_complete_evidence.py -q
```

测试覆盖候选一致性/复用、长 AXTree 中部列头、完整选项、form/list 区分、动作链、预算、来源坐标、元数据隔离和启动参数。
模型准确率需要远端评测，本地测试不代表已获得增益。
