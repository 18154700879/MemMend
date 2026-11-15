# Enterprise pilot v3：首轮离线案例审查

本次首轮只形成一个可评分的纠错候选：`bf4f8b37`，原有评估器判为正确，开发样本的反事实净变化为 **+1**。没有修改原答案，`applied_revisions=0`。后段连接失败导致 15/23 个请求未完成，因此不能据本轮零退步判断历史正确答案已得到充分保护，也不能将失败归因于推理预算。

## 范围与快照

- 输出目录：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_evidence_pilot_v3_dev24_20260917`。
- 本文对应该目录的首轮 invocation：开始 `2026-09-17T13:25:55.407100+00:00`，完成 `2026-09-17T13:28:43.545479+00:00`。后续若恢复失败请求，应单独更新本快照，不能把首轮状态当作最新结果。
- 首轮结果已固定保存到 [首轮快照目录](enterprise_pilot_v3_invocation1_20260917)，包括 [汇总](enterprise_pilot_v3_invocation1_20260917/aggregated_metrics.json)、[候选与评分](enterprise_pilot_v3_invocation1_20260917/candidate_results.jsonl) 和 [最终审查输出](enterprise_pilot_v3_invocation1_20260917/review_outputs.jsonl)。主线程已开始以同一脚本恢复 15 个失败请求；本文不把首轮计数冒充恢复后的最终计数。
- Run fingerprint：`9689ce4fb3b19d94d1f280d4a430b919fe77c4471973b78f88ed541cccc9aaf9`。
- 独立比较了 v1、v2、v3 manifest：`source_files`、`runtime_policy`、`settings`、`groups`、`judge_policy`、`selection_metadata` 均相同。
- 审查仅使用已保存的 final JSON、引用解析、原始题目及来源观察/历史截图，以及候选评分布尔值；没有读取模型 reasoning 文本、gold 答案，也没有调用网络。
- 引用 ID 在各题各自的 packet 内解释。源截图的先前独立目视核查仍适用；本轮没有新增检索证据。

## 四个重点案例

| question_id | v3 状态 | 相比 v2 的实质变化 | 证据与限制 |
|---|---|---|---|
| `bf4f8b37` | `correction_proposed`；`PREMISE_ERROR`；候选评分正确 | 保持 v2 已实现的完整前提纠错 | Final 明确说明 1TB 选项前提错误，只有 250GB/500GB。模型引用 `S2.O100`、`S2.O128`、`I1`，分别对应规格、500GB 选项和完整配置截图，来源足以支持该范围内的结论。 |
| `823d133a` | `invalid_review`；`ANSWER_ERROR` | 不再漏 refs，但引用了原始 source_id；完整性反而弱于 v2 | `refs=["787ceaeb:14"]` 不是可解析的观察引用。Final 仅为 `512GB PCIe-based flash storage`，丢失 v2 已写出的“页面没有容量选择”解释。真实包内 `S2.O88/O104` 和 `I1` 支持固定规格，但本轮候选未进入评分，不能把它计为完整纠错成功。 |
| `191184f3` | `invalid_review`；`PREMISE_ERROR` | **最终答案的语义终于修复**，输出协议仍失败 | Final 为：`The 'Resolution code' field is not replaced; the 'Duplicate of' field appears directly below it.` 与历史截图 `I2` 及 `S3.O137/O143/O153` 一致。模型却引用标题 `S3/S4`，且 condition 把原题双引号改为单引号，因此 `condition_not_in_question` 和 `unknown_citation_reference` 阻止了它成为有效候选。不能将这些引用自动补猜后计分。 |
| `99bc5d0d` | `kept`；`SUPPORTED` | v2 的 token-limit 失败恢复成完整输出，但 v1 的语义问题重现 | Finding 将普通勾选解释为用于 `deletion or review`。`S2.O187/O113/O74` 确实分别证明行复选框、全选框和通用行操作菜单，但不能证明题目所要求的 merge-review 工作流。现有 `S8.O45/O48/O53/O56/O59/O62` 是费用去重协议，规定识别重复并按任务关联、日期、金额决定保留或删除；模型没有给出“merge review”阶段的依据。 |

## 四个已知证据缺口

| question_id | v3 状态 | 审查结论 |
|---|---|---|
| `2fab8b79` | `needs_evidence`；`EVIDENCE_GAP`；`missing_page` | 正确保持证据范围。来源只有 onboarding 的 Private Task，`S1.T19–21`/`S2.O133` 提及订购 MacBook，并没有订单记录或交付前阶段。Final 指出需要流程阶段或具体请求记录，refs=[] 合法。相比 v2，gap 类型由 workflow definition 改为 page，仍是合理的缺证据诊断。 |
| `5b249b5c` | `review_failed`；`request_failed` | 本轮没有 final，不能判断 v3 是否修复了 v2 的过度否定。现有 `S2.O1` 是 Problem 页面、`S2.O164` 是其必填 Problem statement；这些无法回答 Private Task 页面，应先补对应页面。不得把传输失败当作已改正这种语义错误。 |
| `dbe1a814` | `kept`；`SUPPORTED` | 与 v1/v2 相同，仍未验证题目的切换后状态。Condition 只摘录 `what bracketed text appears next to Windows 8?`，遗漏了从 Ubuntu 切到 Windows 的限定。引用 `S2.O135/O138` 显示 Windows 标签 `[add $100.00]`，其中 Windows 明确 `checked=false`，Ubuntu 在 `S2.O139` 是 `checked=true`。这能证明预选择标签，不能独立证明切换后的标签；不据此断言实际切换后必然不同。 |
| `f9c65fe6` | `no_saved_sources` | 原始 memory_context=[]、catalog.sources={}；程序按 `no_raw_saved_sources` 跳过，正确且未调用模型。 |

## 历史正确答案是否被误改

24 个固定开发案例中，原答案正确的有 14 个，包括 7 个历史正确控制和 7 个 hash 控制。本轮这些题的分布为：

- 12 个 `review_failed`，没有 final 或纠错候选。
- `ee5252a3` 为 `kept/SUPPORTED`，原答案 `blank` 保留。
- `14a823df` 模型给出 `SUPPORTED`，但使用 `13083bae:task`、`13083bae:0` 等原始 source_id 导致 `invalid_review`；没有提出改答，原答案 `5 - Planning` 保留。

因此，没有历史正确题产生已评分的纠错候选，也没有已测得的退步。不过 **12/14 个正确控制没有完成 Reader 请求**，本轮没有足够覆盖率验证误改控制能力。不能仅凭退步数为零认定策略安全或优于 v2。

## 传输与评分事实

| 项目 | 首轮结果 |
|---|---:|
| 选择题数 / 请求数 | 24 / 23 |
| 完整模型响应 | 8 |
| request_failed | 15 |
| 有效纠错候选 / 已评分 | 1 / 1 |
| invalid_review | 3 |
| kept | 3 |
| needs_evidence / 空源跳过 | 1 / 1 |
| 基线正确数 | 14/24 |
| 若应用本轮候选的正确数 | 15/24 |
| 实际应用修改 | 0 |

15 个失败的元数据是 4 个 HTTP 200 后的 `ReadError`（约 20–55 秒）和 11 个 `APIConnectionError`（约 0.007–0.037 秒，无 HTTP 状态）。本轮没有 `output_token_limit` 或 450 秒 deadline 失败。只有这些元数据不足以定位具体网络组件，但可以排除“这些失败都是撞上 token 或时间上限”的解释。

## 对后续工作的含义

1. `191184f3` 证明完整句式要求能改善 final 与 finding 的一致性，但本轮仍需解决引用 ID 和 condition 的逐字复制失败。完整 JSON 模板并没有消除这些协议错误。
2. `99bc5d0d` 表明引用真实、局部事实真实，仍可在关键工作流关系上作出不成立的 KEEP；来源校验不等于语义校验。
3. `dbe1a814` 表明模型仍可能摘取不包含状态限定的 condition，绕过先判范围的提示要求。需要继续验证条件覆盖，而不是把正确命中的标签当作切换后的证据。
4. `5b249b5c` 的页面错配风险和多数正确控制仍未得到本轮结果验证。先恢复连接后按既有检查点策略处理失败请求，再比较语义覆盖率与退步情况；不改变已完成候选或使用已知答案补写引用。
