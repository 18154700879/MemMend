# Enterprise fresh v21 medium：本轮结果记录

2026-10-09 用户截图报告：Enterprise medium v21 已跑完，指标文件位于远端
`runs/enterprise_fresh_v21_medium_p8_rpm40_40b45w3v/result/aggregated_metrics.json`。
本地尚未取得该运行的 JSON、逐题预测或 manifest；下表是截图转录，
不是对远端产物的独立复核。

| 分组 | 正确数 | 准确率 |
| --- | ---: | ---: |
| Enterprise 全部 | 140/211 | 66.35% |
| 普通题 | 113/155 | 72.90% |
| 拒答题 | 27/56 | 48.21% |

分组算术一致：113 + 27 = 140，155 + 56 = 211。该运行使用的入口预期从
medium haystack 重新检索，依次执行 source → v11 → v13 → v17 → v21；
实际运行身份、指纹、五阶段完成态与最终文件哈希仍须读取远端产物确认。

截图另报告 **193/211 题回退为 agent-only 检索**，以及 **6 题 Reader 未返回有效内容**。
这两个数字及其逐题依据尚未独立核验。如果 193 是按每题最终 attempt 的
`hybrid_prefilter.status=fallback_to_agent_only` 统计，则约 91.47% 的题未成功
获得 Semantic Top-10 预筛候选，应把 140/211 视为含大量回退的诊断分数。
`retrieval_route=agent` 在预筛成功时也会出现，不能单凭它统计回退。
预筛失败后 Agent 会继续查完整轨迹池；若 Agent 正常完成，后续 Reader、Judge
和纠错流程照常运行。因此“回退”不等于只有 Agent 独立作答。失败的具体原因需按逐题
`hybrid_prefilter.error_type` 和脱敏错误信息核对；检索模型的每 key 40 RPM
限速不覆盖 Embedding 请求，不能在未看到错误前直接归因于 429。

待核验的远端材料：`result/fresh_manifest.json`、顶层
`aggregated_metrics.json` 与 `predictions.jsonl`，以及
`result/00_source/query_traces/<question_id>/attempt_*/summary.json` 中每题最后一次
attempt 的 `hybrid_prefilter.status/error_type` 和 Reader 的逐题请求产物。

此前用户报告的 Enterprise small fresh 实跑为 **150/211（71.09%）**；
**156/211（73.93%）** 是更早的 small 开发结果。它们与本轮 medium 的 haystack
不同，且旧结果的预筛回退比例尚不可核验，不能据此推断降分原因。
本轮 **140/211** 也恰与更早文档中的 clean Enterprise baseline 同分，
但不是同一次运行。2026-10-10 后续 Web fresh Medium V11 的截图报告
**182/240**，与本轮 Enterprise V21 算术合并为 **322/451（71.40%）**；
见 [Web 结果转录](WEB_MEDIUM_V11_RESULT_20261010.md)。这仅是跨阶段诊断，
仍没有已核验的 Enterprise + Web Medium V21 完整 451 题总分。
旧 Small Web V11 结果不应混入。
