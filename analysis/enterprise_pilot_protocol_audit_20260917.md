# Enterprise pilot：三道协议拒绝案例审计

审计对象为本地 `enterprise_evidence_pilot_v1_dev24_20260917` 运行中已经落盘的三道 `invalid_review`。三题请求均为 `ok`，最终 JSON 均成功解析；下述结论来自保存的最终响应、来源文本与当前校验代码的只读复验。未读取原始 reasoning，未调用模型或 Judge，未修改本轮冻结代码、检查点、答案或评分。

| 题目 | 拒绝原因 | 核查结论 |
|---|---|---|
| `2fab8b79` | `unknown_citation_reference` | `NEED_EVIDENCE` 的 `refs=["S1","S2"]` 使用了来源标题别名。当前协议要求具体 `S1.Tn`、`S2.On` 或图片引用，按该契约拒绝合理。保存的是任务说明与 Private Task 页面，缺少订单阶段定义的报告与该来源范围相容；不能把引用错误当作模型没有生成缺证判断。 |
| `5849c18b` | `unknown_citation_reference` | 模型把五张表单图对应的来源重编号为 S1–S5，但真实编号包含交错的 task/state。Problem、Change Request、Incident 的数字行分别为 `S2.O86`、`S4.O88`、`S6.O66`。它提交的 `S1.O86`、`S3.O66` 不存在，`S2.O88` 虽存在却是无关 note。拒绝合理，不能仅删除错误引用后放行剩余引用。 |
| `5b249b5c` | `premise_correction_needs_explicit_explanation` | 存在词表误拒：最终答案明确解释“问题指向 Private Task，但证据显示 Problem”，随后给出 Problem statement；并非没有解释。校验只查固定否定词，未识别这种对照句式。与此同时，检索到 Problem 页面不能证明 Private Task 问题前提错误，候选据此纠正问题前提的语义推断仍不成立。 |

**词表误拒与语义不成立是独立问题。** `5b249b5c` 不应以“没有明确解释”为由拒绝，但修正这一错误也不等于该候选得到证据支持，更不意味着应采用或提高评分。对于缺少目标 Private Task 页面的情况，应保留“目标页面证据不足”的可能性，不能把错误页面当成否定问题前提的证据。本审计不推测重新评分结果。

代码位置：

- `memory_modules/enterprise_evidence_pilot.py:268`：错误前提纠正的解释检查仅匹配 `no/not/cannot/wrong/false/...` 等词；其指令第 48–49 行要求明确说明错误与纠正，并未要求固定否定词。
- `memory_modules/condition_evidence.py:56`：`resolve` 只接收索引中的具体引用单元，来源根别名不是引用单元。
- `memory_modules/web_review_packet.py:211`：来源标题显示 `SOURCE S1/S2/...`，task 与 state 都占据编号。
- `memory_modules/enterprise_evidence_pilot.py:33`：指令解释 O/T/I/Q 并展示具体引用示例，但未明确禁止单独使用来源标题或按图片重编号。`NEED_EVIDENCE` 的空引用示例已存在。

后续通用修正建议，仅记录、不在本轮实施：

1. 明确要求复制输入中已有的方括号引用 ID；说明 `SOURCE S1` 只是标题，task/state 共用编号，图片使用独立 I/Q 引用。禁止自行重编号或猜测行号。
2. 对 `NEED_EVIDENCE` 明确说明可以使用空 `refs`，不必为报告缺口强填来源根别名。保留原始响应及引用错误，不通过删除未知引用使校验“通过”。
3. 不以固定否定词充当“纠正已解释”的充分或必要条件；将表达格式与证据支持分开。允许对照句式也不能把缺少目标页面解释为错误前提。
4. 在新的方法版本和独立输出目录验证这些改动；本轮代码、检查点和评分保持冻结，不回写已完成结果。
