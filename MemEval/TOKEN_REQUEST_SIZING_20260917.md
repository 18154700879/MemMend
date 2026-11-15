# 单次请求 token 用量与模型申请建议

日期：2026-09-17。本次仅审计已保存日志，没有新模型调用。

## 可填写数字

以下仅覆盖本轮 **LoCoMo 的 Reader/修正/VAR 复核**。抽取、embedding、Judge、LongMemEval-V2 controller 不混入统计。

| 申请口径 | 单次输入 tokens | 单次输出 tokens |
|---|---:|---:|
| 当前历史实测平均 | 17,613.29 | 137.74 |
| 平均用量取整填写 | 18,000 | 150 |
| 当前历史 P95（nearest-rank） | 34,129 | 356 |
| 当前历史观测最大 | 36,691 | 1,139 |
| **新模型建议申请的单次容量** | **65,536** | **16,384** |

申请容量为规划预留，不是实际平均消耗或已验证硬上限。输入留有模型 tokenizer 差异的余量；输出预留用于新模型的 reasoning/thinking。新模型尚未实测，不能将当前 150 tokens 的平均输出当作开启 thinking 后的已知平均值。输入与输出上限同时使用时，共需至少 81,920 tokens 的上下文容量。

GPT 候选已更新为 **`gpt-5.6-sol`**。根据 2026-09-17 实际获取的 [OpenAI Docs](https://developers.openai.com/api/docs/models/gpt-5.6-sol)，Sol 支持最多 922,000 输入 tokens、128,000 输出 tokens、1,050,000 总上下文。因此本表申请的 **65,536 输入 / 16,384 输出**在其公布能力范围内；这是型号能力核对，实际网关额度和 Sol 平均消耗尚未验证。

## 统计依据

从 8,089 份 Reader trace 按 `response.id` 去重，排除 SC 目录复制的 2,133 条上游记录，得到 **5,956 条唯一、已保存成功响应的 API 调用**。这是一题内各生成阶段的单次请求池，不是把每题多轮总量当作一次请求。

所有响应为 `gpt-4.1-mini-2025-04-14`，`reasoning_tokens=0`，`finish_reason=stop`。使用 `prompt_tokens` 和 `completion_tokens`；网关同时附带的 `input_tokens/output_tokens=0` 是占位字段，未据此计算。输入包含缓存 token，计算上下文需求不减去缓存。

| 环节 | 调用数 | 输入均值 | 输入最大 | 输出均值 | 输出最大 | 请求配置输出上限 |
|---|---:|---:|---:|---:|---:|---:|
| RSR | 1,986 | 11,592.90 | 17,245 | 73.98 | 361 | 500 |
| LR | 147 | 14,495.90 | 19,352 | 72.35 | 234 | 500 |
| SC | 147 | 14,778.51 | 19,621 | 164.69 | 594 | 1,200 |
| PG | 2,015 | 13,247.77 | 20,532 | 252.19 | 1,139 | 1,600 |
| VAR proposer | 1,530 | 30,642.21 | 36,691 | 73.37 | 352 | 2,400 |
| VAR verifier | 131 | 30,542.59 | 35,849 | 138.85 | 245 | 2,400 |

现有非推理配置的输出上限最高为 2,400，和建议申请的 16,384 是不同口径。逐环节、总体的中位数、两种 P95、总量与源目录保存在 [聚合审计 JSON](artifacts/request_token_sizing_20260917.json)。

源目录：

- [RSR/LR](data/a16_full_20260912/full1986_paced90/reader_traces)
- [SC（包含复制上游记录，已去重）](data/a18_reuse_a16_20260913/full1986/reader_traces)
- [PG](data/a19_premise_guard_20260914/full1986/reader_traces)
- [Full VAR](data/a20_path_ablation_20260915/full1986_p1_p2/a20_p1_abstain_only/reader_traces)

## LongMemEval-V2 另行核算

当前本地缺近期 Label-aware controller/Reader 的完整逐请求记录，不能确认其单次平均或最大输入。LoCoMo 的 64K 输入建议不应直接套用于这个多模态任务。

- [历史 Enterprise Reader 汇总](../LongMemEval-V2-upstream-gateway/enterprise_semantic_top10_focused_result_20260913.json) 为 211 题保留响应输入总量 3,198,623 / 输出 364,431，即每题 15,159.35 / 1,727.16；这是历史每题保留响应均值，不包含全部 HTTP 重试，也不是新方法实测。
- [harness 默认配置](../LongMemEval-V2-upstream-gateway/evaluation/harness.py) 的 Reader 输出上限为 20,000；memory evidence 上限为 200,000，但它使用估算文本/图片 tokens，不是精确完整请求输入上限。
- 当前 c_v2 controller 的 [OpenAISDKRunner](../LongMemEval-V2-upstream-gateway/memory_modules/oai_agents_sdk.py) 未显式设置每次输出 token 上限。SDK 顶层 usage 可为多轮累计，须展开 `raw_response_usage` 才能用于单次统计。

如果申请还需覆盖该主实验，应另取逐请求记录并明确预算，不能声称此处 LoCoMo 数字覆盖所有工作负载。
