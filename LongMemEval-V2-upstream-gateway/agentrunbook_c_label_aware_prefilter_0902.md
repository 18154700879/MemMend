# AgentRunbook-C 标签感知预筛方案（0902）

## 1. 背景与目标

当前 `agentrunbook_c_v2` 的 trajectory prefilter 将每条轨迹压缩成一个最多 16,000 字符的文档，用 `userprofile_gotchas` 生成向量后按余弦相似度给 Retrieval Agent 提供候选列表。候选只用于导航，完整 `trajectories/` 始终可访问。

这类整轨迹语义相似度适合直接事实，但不显式区分：

- 某操作只是被尝试，还是确实完成；
- 页面明确显示不存在、不可用或失败；
- 操作前后状态没有变化；
- 前置条件、连带影响和局部 gotcha；
- 问题前提与轨迹观察是否冲突。

当前探索性结果中，Combined 的答案形式表现为：

| 答案形式 | 正确数 | 准确率 |
|---|---:|---:|
| Multiple-choice | 54/69 | 78.3% |
| Short answer | 202/226 | 89.4% |
| Free-form | 76/156 | 48.7% |

其中 Enterprise Free-form 为 `24/70 = 34.3%`。因此本方案的主要目标是让 Top-10 同时覆盖直接语义命中和负向/失败/状态转换证据，减少 Agent 的盲目浏览，同时保持召回兜底。

> 注意：以上 Combined 数字混合了 Enterprise 的 Reader 2 局部修复和 Web 的 UNKNOWN 选择性重采样，只能用于定位薄弱项，不能作为严格 A/B 基线。可信 clean baseline 仍为 `327/451 = 72.5%`。

## 2. 数据泄漏边界

### 离线轨迹元数据允许读取

只读取已规范化的 `trajectory.json`：

```text
id, goal, outcome, start_url, actions[]
states[].state_index / step / url / action / thoughts / text / screenshot
```

### 查询路由允许读取

仅使用：

```text
question text + has_image
```

### 明确禁止

- gold answer 或 answer-bearing annotation；
- `question_type`、评测 category、evaluator 名称；
- question ID 或人工维护的 question→trajectory 映射；
- 某题的 haystack 排名、gold span、历史得分；
- 图片文件名携带的隐含分类信息。

Matched `semantic_top10` 与 `label_aware_top10` 都只将原始 question text 输入 embedding；`question_type` 与合成的图片提示均不进入 semantic query。历史结果按其原运行配置解释，不用新的 matched 实现冒充复现。

## 3. 标签不是事实

元数据分为两层：

### 3.1 可直接重算的结构观察

- URL host 与前两级路径（UI surface）；
- action operation 与可解析的 accessibility object ID；
- AXTree 中出现的对象 ID/词项；
- 相邻状态的 URL、文本、对象增删；
- 连续 action→next-state 区间；
- `state_index` 与实际位置不一致、缺少 screenshot 等完整性信号。

### 3.2 启发式证据信号

- `negative_evidence`
- `failure_gotcha`
- `no_effect`
- `precondition`
- `side_effect`

每个启发式信号必须包含：

```json
{
  "label": "no_effect",
  "kind": "heuristic",
  "confidence": 0.7,
  "rule": "action_then_near_identical_state",
  "source": "adjacent_states",
  "state_indices": [12, 13]
}
```

它们只是检索假设，不得被当作问题答案或已经证实的 premise mismatch。Agent 仍需用 `scripts/inspect_trajectory.py` 检查原始状态。

## 4. 查询意图

通过固定词法规则从问题文本推断：

- entity/UI terms；
- operations：如 save、edit、delete、search；
- evidence kinds：`static_fact`、`dynamic_transition`、`procedure_sequence`、`existence_check`、`negative_evidence`、`failure_gotcha`、`no_effect`；
- `premise_sensitive`；
- `comparison`；
- `has_image`（作为轨迹含截图的轻量偏好，不向 embedding query 注入额外文本）。

输出显式标注：

```json
{"source": "query_text_and_image_only"}
```

## 5. 软融合

普通查询：

```text
final_score =
    0.70 × semantic_similarity
  + 0.15 × entity_or_surface_match
  + 0.10 × evidence_kind_match
  + 0.05 × operation_match
```

前提敏感、负向或 gotcha 查询：

```text
final_score =
    0.55 × semantic_similarity
  + 0.15 × entity_or_surface_match
  + 0.20 × negative_or_gotcha_match
  + 0.10 × operation_match
```

所有 label 分数均限制在 `[0, 1]`。标签不作为硬过滤条件，即使没有任何标签的轨迹也保留进入 Top-10 的机会。

## 6. 多样化 Top-10

普通查询优先组合：

- 6 个 semantic；
- 最多 2 个 entity/operation；
- 最多 1 个 failure/partial；
- 最多 1 个新的 evidence kind；
- 某桶不足时按 final score 补满。

前提敏感/gotcha 查询优先组合：

- 4 个 semantic；
- 最多 2 个 negative/no-effect；
- 最多 2 个 failure/gotcha；
- 最多 1 个正常 transition 对照；
- 最多 1 个新的 evidence kind；
- 某桶不足时按 final score 补满。

候选全程去重；各桶确定候选集合后按 `final_score` 输出最终顺序，同分时按原 haystack 插入顺序稳定决胜。

## 7. Hint 格式与回退

Label-aware 模式扩展 `retrieval_hints.json`：

```json
{
  "mode": "label_aware",
  "metadata_version": 1,
  "query_intent": {
    "source": "query_text_and_image_only",
    "evidence_kinds": ["negative_evidence", "no_effect"],
    "operations": ["save"],
    "premise_sensitive": true,
    "has_image": false
  },
  "candidate_trajectories": [
    {
      "rank": 1,
      "trajectory_id": "abc123",
      "semantic_score": 0.82,
      "label_score": 0.17,
      "final_score": 0.621,
      "selection_reasons": ["semantic"],
      "matched_labels": ["negative_evidence"],
      "recommended_spans": [
        {
          "start_state_index": 12,
          "end_state_index": 13,
          "signal": "no_effect",
          "kind": "heuristic",
          "source": "adjacent_states"
        }
      ]
    }
  ]
}
```

保证：

1. hint 只是导航，不是证据；
2. `trajectories/` 完整 symlink 不变；
3. Agent 可随时检索 Top-10 外轨迹；
4. metadata、embedding 或 reranking 任一步异常均脱敏后 `fallback_to_agent_only`；
5. 关闭 label-aware 后，旧 semantic prefilter 输出和排序不变；关闭整个 prefilter 后，不生成 hint，也不改变 baseline prompt。

## 8. 正式评测设计

严格 A/B 应固定：

- Retrieval：`gpt-5.4-mini`, `xhigh`；
- Reader：`userprofile_reader_2`；
- Judge：`gpt-5.2`；
- embedding：`userprofile_gotchas`；
- Top-K：10；
- max trajectory chars：16,000；batch：8；
- tool output：24,000 chars；
- timeout、context compaction、并发与 credential pool；
- 同一批 Small 451 题和相同评测代码。

对照组为 semantic Top-10，实验组只新增 label-aware reranking。至少报告：总准确率、三种答案形式、七类 category、UNKNOWN/空响应/超时、Retrieval token/耗时、最终 span 是否来自 Top-10。

## 9. 启动方式

本地补丁只准备前台脚本，不自动启动远端评测：

```bash
DOMAIN=enterprise bash run_label_aware_top10_foreground.sh
DOMAIN=web bash run_label_aware_top10_foreground.sh
```

脚本静默加载凭据，不打印 key，不使用 `tmux`、`nohup` 或后台进程。

## 10. 2026-09-02 Enterprise 最新结果

标签感知 Top-10 完整跑完 211 题后的结果为：

| 方案 | Correct | Accuracy | UNKNOWN | Empty response |
|---|---:|---:|---:|---:|
| Clean Enterprise baseline | 140/211 | 66.4% | - | - |
| Semantic Top-10（选择性修复后） | 146/211 | 69.2% | 13 | 0 |
| Label-aware Top-10 | 147/211 | 69.7% | 13 | 1 |

相对 clean baseline，label-aware 增加 7 题、提高 3.3 个百分点；相对已修复的 semantic Top-10 增加 1 题、提高 0.5 个百分点。后一个比较不是严格的同批单变量 A/B：semantic 的 `146/211` 包含选择性 Reader 重跑，而 label-aware 仍有 1 条 Reader 空响应，因此不能仅依据 `147 vs 146` 宣称统计显著提升。后续应固定同一 Retrieval/Reader/Judge 配置并做逐题 paired A/B。

## 11. 论文指向的后续提升方向

LongMemEval-V2 的分析说明，“命中正确 trajectory”并不等于“能从整条 trajectory 中稳定读取正确证据”。论文中的 oracle 实验尤其直接：Qwen3.5-9B 从完整 oracle trajectories 的 59.6% 提升到 oracle slices + notes 的 82.5%，GPT-5.4-mini 从 65.3% 提升到 86.3%。据此，后续方向按优先级整理如下：

1. **精确 state evidence slicing + grounded notes**：先按 trajectory 粗召回，再按 state/window 精召回；保留可追溯 state 坐标，降低长轨迹阅读和 grounding 难度。
2. **多粒度 memory pools**：联合 raw state slices、state-transition events、procedure notes 和 failure/gotcha hints，而不是只索引整条 trajectory。
3. **动态 Top-K 与 evidence sufficiency**：根据候选分差、问题复杂度、证据一致性和负向证据需求决定是否继续扩召回，兼顾 recall、延迟和 token 成本。
4. **Premise/Gotcha 反证支路**：对“为什么没有发生”“是否存在”等问题优先寻找失败、无效果、前置条件和相互矛盾的证据，减少错误接受问题前提。
5. **Reader-facing evidence packet**：把短证据片段、来源坐标、局部动作和截图作为原子组打包，避免 context 截断时留下文字却丢失对应图片或后续 span。
6. **多模态索引**：让截图/UI 视觉特征参与 state-level 召回，同时保留文本和 trajectory provenance。
7. **AgentRunbook-R → C 级联与自适应 reasoning effort**：简单题由低成本 slice retrieval 直接处理，候选不足、冲突或 gotcha 问题再升级到 coding agent 深度探索。
8. **定制或 learned memory controller**：把 memory、planning、execution 更紧密地集成，并学习不同环境/问题对应的存储粒度、检索策略和预算。
9. **在线可更新 memory**：支持新增、修正、失效和过期，避免旧环境状态长期污染召回。

这些方向均应保持同一原则：摘要、标签和排序只负责导航，原始 trajectory/state 才是可验证证据；完整 haystack 必须保持可访问。

## 12. 精确 evidence slicing：本轮实现

本轮新增一个默认关闭的二阶段检索：

```text
现有 semantic / label-aware trajectory Top-K
    → 只在已选 trajectory 中构造每个 center state 的 radius-1 window
    → 用原始 question text 单独做 state-window embedding/ranking
    → 稳定排序、同轨迹重叠抑制、预算截断
    → retrieval_hints.json.evidence_slices
    → Agent 用 inspect_trajectory.py 验证
    → Agent 仍输出原 trajectory_spans
```

默认参数：

- radius：1；
- 全局 slice Top-K：12；
- 每条 trajectory 最多：3；
- 每个 window embedding document：最多 6,000 chars；
- 同一 trajectory 内，低分窗口若与已选窗口共享任一 state，则跳过而不合并。

泄漏边界：state-stage 的 query 只接收 question text；不读取 answer、`question_type`、question ID、category/evaluator、图片文件名或历史结果。窗口坐标使用规范化 states 列表的零基位置，而不是源数据中可能不一致的 `state_index`。窗口文档仅包含 goal、局部 URL、destination-state action 和 AXTree 文本，不包含 outcome、thoughts、截图路径或完整动作历史。

`evidence_slices` 仍是未验证导航 hint，不直接进入 Reader。Agent 必须查看原始 state，自主生成最终 `trajectory_spans`；20-state 总预算和 Reader 展开逻辑不变。完整 `trajectories/` symlink 始终保留。state-stage 构造或 embedding 失败时只回退到已选 trajectory candidates；trajectory-stage 失败时仍回退到 full-haystack Agent 检索。

开关和前台启动方式：

```bash
EVIDENCE_SLICING=1 DOMAIN=enterprise bash run_label_aware_top10_foreground.sh
```

该实现尚未进行远端完整评测，不能把设计预期写成已获得增益。正式实验应以当前 label-aware Top-10 为对照，在相同题目、模型、凭据池、并发和 Reader/Judge 设置下做 strict paired A/B，并同时报告准确率、UNKNOWN/空响应、slice 命中与验证率、Retrieval 时延和 embedding 成本。
