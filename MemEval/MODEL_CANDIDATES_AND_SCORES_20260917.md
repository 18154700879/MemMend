# 跨模型候选与已核实分数

核对日期：2026-09-17。GPT-5.6 Sol 首轮已于 19:55 完成全部 1,986 题、单题技术补跑和最终分析；DeepSeek V4.1 Flash 与 Gemini 3.8 Flash 首轮仍在并行运行。

## 建议选择

LoCoMo 首轮保留已测 GPT-4.1-mini，新增 **DeepSeek-V4.1-Flash、Gemini 3.8 Flash**，覆盖三个模型族。资源允许再补 **GPT-5.6 Sol**，检验 GPT 旗舰档上方法增益是否仍然存在。模型选择依据是家族差异、图文与工具接口能力、服务版本和实验成本，不是未经评估的成绩排名。

| 模型 | 官方调用 ID | 在本研究中的用途 | 我们方法的分数状态 |
|---|---|---|---|
| GPT-4.1-mini | `gpt-4.1-mini-2025-04-14` | 已有 LoCoMo Reader 基准，保留比较锚点 | 已测，见下表 |
| DeepSeek-V4.1-Flash | 本次网关请求 `deepseek-v4-flash`；返回 `deepseek-flash`，用户声明路由 V4.1 | 首选新模型族；当前评估文本 Reader | 全量运行中 |
| Gemini 3.8 Flash | 请求 `gemini-3.8-flash`，实测返回 `google/gemini-3.8-flash` | 首选新模型族；当前评估文本 Reader | 全量运行中 |
| GPT-5.6 Sol | `gpt-5.6-sol` | GPT 旗舰对照；实际响应 `gpt-5.6-sol-2026-07-09` | 全量及最终分析已完成 |

GPT 新增候选已确定为 Sol，申请及后续运行使用明确 ID `gpt-5.6-sol`。不要把不同档位的模型当成等算力比较。Gemini 2.5 Pro（`gemini-2.5-pro`）也是稳定备选，但首轮无需再增加一个 Gemini 配置。

Sol 已使用用户指定 appid 启动全量 LoCoMo：`low` 推理、16K 输出，所有 Reader/Judge HTTP 尝试合计 28 RPM；三题接入 canary 已通过，按相同配置续跑 1,986 题。三个条件为 PG / Full VAR / VAR without Verification。详见 [运行协议](data/cross_model_sol_20260917/PROTOCOL.md) 和 [实时进度](data/cross_model_sol_20260917/sol_low_r1/progress.json)。

Sol 全量和最终统计已于 19:55:27 完成，三组各 1,986 题均成功；唯一 SC 格式错误已按保留原始响应的技术恢复方案补跑，额外技术重试记录见运行协议。最终分析见 [RESULTS.md](data/cross_model_sol_20260917/sol_low_r1/analysis/RESULTS.md)。

DeepSeek 已按用户提供的 `deepseek-v4-flash` 于 18:04 启动同样 1,986 题和三组条件，显式关闭 thinking、16K 输出，沿用 GPT-5.2 Judge。实际接口返回 `deepseek-flash`，因此 V4.1 路由记录为用户提供的信息，返回别名本身不验证 checkpoint。模型独立额度后续提高到 100 RPM，19:41 已自动恢复为固定 98 RPM；此前的 438 题继续复用，并保留 28 RPM 阶段的完整审计记录。详见 [DeepSeek 运行协议](data/cross_model_deepseek_20260917/PROTOCOL.md) 和 [实时进度](data/cross_model_deepseek_20260917/deepseek_nothinking_r1/progress.json)。

Gemini 于 18:50 完成三题接入检查并以相同身份继续全量，使用 low 推理、16K 输出和同一 GPT-5.2 Judge。用户给定独立额度 100 RPM，本地固定节流 98 RPM，不等待另两个模型。三组仍为 PG / Full VAR / VAR without Verification。详见 [Gemini 运行协议](data/cross_model_gemini_20260917/PROTOCOL.md) 和 [实时进度](data/cross_model_gemini_20260917/gemini_low_r1/progress.json)。

截至 2026-09-17，OpenAI Docs 的 Sol 页面列出文本输入 $4 / 百万 tokens、缓存输入 $0.40 / 百万 tokens、输出 $20 / 百万 tokens；当前优惠价至少持续至 2026-11-21。相较所查 Terra 的 $2 / $12，Sol 的输入单价为 2 倍、输出单价约 1.67 倍；实际任务总成本还取决于生成及 reasoning 用量、缓存和网关收费。Sol 支持图文输入、结构化输出、工具调用，以及 Chat Completions / Responses；现已核验本次授权 appid 的 Sol 和 GPT-5.2 Judge 接口可用。

上列新增优先模型都支持图像输入，具备后续多模态主任务的接口条件；当前已验证 Sol、DeepSeek 和 Gemini 的文本 completion，尚未验证这些模型的多模态工具协议兼容性。模型卡支持工具调用不等于现有 controller launcher 可直接替换模型。

## 实际已有成绩：LoCoMo，GPT-4.1-mini Reader

以下均为百分数；宏 F1 和 Judge 覆盖 1,986 题，普通 QA F1 和 BLEU-1 覆盖其中 1,540 题。该数据已用于开发，不是独立测试集。Judge 为 GPT-5.2；不能将 Judge 模型写成被测 Reader。

| 方法 | MemEval 宏 F1 | Judge | Nemori 普通 QA F1 | BLEU-1 |
|---|---:|---:|---:|---:|
| PG pipeline | 62.6007 | 80.9500 | 56.7332 | 47.7981 |
| **Full VAR（冻结基准）** | **63.5226** | **81.5374** | **56.5903** | **47.6778** |
| VAR without independent verification | 62.0335 | 78.9862 | 52.9770 | 44.6266 |

Full VAR 相比 PG 的宏 F1 为 +0.9219 个百分点、Judge 为 +0.5874 个百分点；普通 QA F1 为 −0.1429、BLEU-1 为 −0.1203 个百分点。因此不能把它描述为所有指标均提升。

这些数值表示“模型 + 方法 + 数据 + 评分协议”的结果，不是模型的通用能力分数。Sol 全量已完成，DeepSeek 和 Gemini 仍在运行；上表仍是历史 GPT-4.1-mini 成绩。本次核对的官方模型卡与技术报告也没有提供可直接替代本地同协议实验的成绩；LongBench-V2、MRCR 等其他任务的成绩不能替代 LoCoMo F1/Judge。

启动新任务之前，审计范围包括最新 18 个配置的来源 manifest、data 下 74 个 manifest 和 15 个顶层 benchmark summary；当时没有发现 DeepSeek/Gemini Reader 运行记录。旧报告中的 `gpt-5.4-mini` 是 extraction，Reader 为 `userprofile_reader_3`；Gemini 在 Nemori 说明中出现为 embedding，这些都不是相应模型的 Reader 成绩。

本地数值与角色证据：

- [metric_summary.json](data/mechanism_extension_20260916/final_analysis/metric_summary.json)：PG 宏 F1/Judge 第 420/425 行；Full VAR 第 559/564 行；无核验第 1427/1432 行。
- [Reader 与 Judge 配置](data/a20_path_ablation_20260915/full1986_p1_p2/manifest.json)：`identity.roles.reader.model=gpt-4.1-mini`；evaluator 为 `gpt-5.2`。
- [已保存模型响应](data/a20_path_ablation_20260915/full1986_p1_p2/a20_p1_abstain_only/a20_p1_abstain_only_results.json)：第 2396 行记录 `gpt-4.1-mini-2025-04-14`。
- [历史网关角色](src/agents_memory/propmem_profiles.py)：`internal_gateway` 下 extraction 与 Reader 是不同角色。

## 补充：公开评测成绩与 SOTA 范围

2026-09-17 根据用户追问补充。以下为公开报告值，均为百分数，不是本地运行结果，不是 LoCoMo F1；各来源的代理框架、推理预算和结果采集方式并不完全相同，不能视作统一环境重跑。

| 模型 | DeepSWE v1.1（Resolved） | Terminal-Bench 2.1 | Terminal-Bench 4.0 | HLE-Verified |
|---|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash | 74.2 | 90.6 | — | — |
| Gemini 3.8 Flash | 73.7 | 89.4 | 19.1 | 54.9 |
| GPT-5.6 Terra（原候选历史参考） | 69.6 | 87.4 | 23.6 | 51.1 |

“—”表示所查资料没有该口径的数字，不表示零分。原版 HLE 与 HLE-Verified、Terminal-Bench 2.1 与 4.0 是不同评测，禁止跨版本补值或排序。表中保留此前查到的 Terra 数字作为历史参考，它们不是新候选 Sol 的成绩。

来源及评测条件：

- **DeepSeek**：[技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) p33 Table 3，设置见 p32 §5.3.1、p35 Table 4。表中为 Max 推理档，DeepSeek 的 `reasoning_effort=100`。TB2.1 使用 DeepSeek Harness Minimal；DeepSWE 使用 mini-SWE harness。TB2.1 每题 3 次、DeepSWE 每题 8 次用于估计报告指标，不是 pass@3/pass@8。不能把这些成绩解释为关闭 thinking 后的成绩。
- **Gemini 与 Terra**：[Google 官方模型卡的 Evaluation → Results](https://deepmind.google/models/model-cards/gemini-3-8-flash/)，[评测方法 PDF](https://deepmind.google/models/evals-methodology/gemini-3-8-flash/) pp2–3、p4 结果表。Terra 数字来自 Google 的比较表，本次获取的 OpenAI API 模型页没有提供这组评测分数。
- Google 的 DeepSWE 中 Gemini 为 high thinking + mini-SWE，其竞品结果来自 Datacurve；TB2.1 的 Gemini 自算、竞品来自公榜与 Artificial Analysis，使用 Terminus 2；TB4.0 取官方公榜的最高 scoring thinking 档位。HLE-Verified 全部模型由 Google 自算，1,811 题，工具条件未在所查方法材料中明确披露。不能称整张表来自独立第三方统一评测。
- DeepSWE 的 Opus 5 分数存在来源自身的舍入更正说明，而结果表仍载 74.0；本表没有将其列为无争议的 SOTA 标尺。DeepSeek README 与 PDF 的 NL2Repo 数字不一致，本次不采用该指标。

DeepSeek 另报告 GPQA Diamond **90.9**、原版 HLE 无工具全量 **36.8**（文本子集 **39.1**）、原版 HLE 带工具 **63.9**。其 LongBench-V2 **45.2** 出自 p24 Table 1 的 **Base 模型、1-shot EM**，不能冒充 API Instruct 模型的记忆成绩。

SOTA 的可支持范围：

- DeepSeek 的 TB2.1 90.6 和 DeepSWE 74.2 在其 Table 3 所列对照组中最高；该表没有 Gemini 3.8 Flash 或 GPT-5.6 Terra，也不是当前全部模型的独立排行榜。GPQA、原版 HLE 等项目它并非表内最高。
- Gemini 3.8 Flash 在其六模型表中的 HLE-Verified、TB2.1、CharXiv 无工具任务领先；该表没有 DeepSeek。Terra 在 TB4.0 高于 Gemini 3.8 Flash，但低于表中旗舰模型。不能将任一模型概括为所有任务的 SOTA。
- 本次核对的 LoCoMo、LongMemEval、LongMemEval-V2 官方材料及 MemEval、Nemori、SimpleMem 公开结果中，没有找到三个精确新型号的同任务可比成绩。普通网页搜索覆盖有限，这不是“全球不存在”的证明。

与论文直接相关的公开参考仍是 [MemEval 的 PropMem / GPT-4.1-mini](https://github.com/ProsusAI/MemEval#locomo)：F1 60.5%、Judge 82.3%；以及 [LongMemEval-V2 Table 2](https://arxiv.org/html/2605.12493#S5.T2) 的完整 AgentRunbook-C：GPT-5.4-mini controller（xhigh）、Qwen3.5-9B Reader，Small 74.9% / 108.3 s，Medium 70.1% / 139.9 s。这些是对应模型与方法的已发布参考，不是上面三个模型的分数，也不构成当前全球 SOTA 认证；LME-V2 的 Medium 还有 71.8% 的消融配置。

## 最小实验矩阵

### LoCoMo：Reader 与复核机制泛化

每个新增模型运行 **PG pipeline / Full VAR / VAR without independent verification**，共三个条件。DeepSeek 与 Gemini 第一轮新增六个配置，不需要把 18 个机制消融全部复制到每个模型。

每个模型必须重新生成自己的初始回答、适用的修正、前提审查、VAR 提案与核验；不能直接把 GPT-4.1-mini 的旧答案接到新模型的核验器上。无核验条件使用同一模型、同一次 Full VAR 的提案，保留格式/引用检查，关闭独立语义核验。

允许冻结相同抽取、索引和检索以减少成本，但此时结论限于 Reader/复核机制迁移；若声称整个系统跨模型，需要连抽取阶段也重新运行。主对比预先固定为 Full VAR − PG，并记录 no-verifier 对比。完成全量首次运行后，为主要对比补足三次独立生成，报告全部运行，沿用既定的配对统计方案。

论文用按模型分组的柱形图显示 PG 与 Full VAR，另画各模型的增量及配对区间。主看方法增益是否在各族一致出现，同时报告绝对分数、延迟与成本。

### LongMemEval-V2：论文主方法 Label-aware Top-10

这与 LoCoMo VAR 是不同实验。应以候选模型替换 **controller**，每个模型比较 **Agent-only / Semantic Top-10 / Label-aware Top-10**，固定官方 Qwen3.5-9B Reader、GPT-5.2 Judge 与相同工具/预算，跑 Small 的全部 451 题。三族共九个配置；资源有限时按既有方案先完成两族六个配置。

只替换 Reader 属于另外的 Reader 稳健性实验，不能当作主导航方法的 controller 泛化或官方排行榜结果。当前 LoCoMo GPT-4.1-mini 分数也不能充当主方法的 GPT 基准成绩。历史 Enterprise 147/211 不构成主方法两域匹配结果。

完整设计与统计边界见 [CROSS_MODEL_EVALUATION_PLAN_20260917.md](CROSS_MODEL_EVALUATION_PLAN_20260917.md)。

## 版本与设置

- OpenAI Docs：GPT-4.1-mini 提供上述日期快照。Sol 当前页面仅列 `gpt-5.6-sol`，另说明 `gpt-5.6` 为其别名；运行时使用明确的 Sol ID，不能杜撰日期快照。Sol 支持 `reasoning.effort=none/low/medium/high/xhigh/max`，默认 medium。
- DeepSeek：`deepseek-flash` 是服务别名，当前官方映射 V4.1-Flash；没有核验到可锁定该版本的日期调用 ID。保存请求模型、响应模型、运行时间与提供方的版本证据；若服务不返回精确 checkpoint，明确记录限制。thinking 默认开启/high，可显式关闭；开启时 temperature 无效。
- Gemini：使用稳定 `gemini-3.8-flash`，避免 `gemini-flash-latest`。其 thinking 支持 low/medium/high，`minimal` 会报错，不能照搬其他 Gemini 的配置。稳定 ID 也不等于不可变 checkpoint。
- 在各模型内固定方法间的模型、推理设置、输入信息、输出与工具预算、失败处理。不同模型的同名推理档位不等价，应记录实际 token、调用数和成本。先做不用于选分数的小规模接口核验，再冻结配置跑全量。

## 已实际获取的官方来源

查询日期均为 2026-09-17；模型可用性与服务映射以实际运行时记录为准。

1. [OpenAI 模型目录](https://developers.openai.com/api/docs/models)：各 GPT 档位与能力定位。
2. [GPT-4.1-mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini)：日期快照、图文输入、无独立推理阶段。
3. [GPT-5.6 Terra](https://developers.openai.com/api/docs/models/gpt-5.6-terra)：兼顾能力与成本、图文输入、结构化输出和工具调用、1,050,000 上下文。
4. [GPT-5.6 Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna)：成本敏感/高吞吐定位。
5. [DeepSeek 模型列表](https://api-docs.deepseek.com/quick_start/pricing)：`deepseek-flash` → DeepSeek-V4.1-Flash、1M 上下文、视觉/JSON/工具支持。
6. [DeepSeek 视觉](https://api-docs.deepseek.com/guides/vision)、[思考设置](https://api-docs.deepseek.com/guides/thinking_mode)、[版本变更](https://api-docs.deepseek.com/updates)：输入能力与别名/设置限制。
7. [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash)：稳定 ID、1,048,576 输入/65,536 输出、多模态、工具与 thinking 支持。
8. [Gemini 模型版本规则](https://ai.google.dev/gemini-api/docs/models)、[Gemini 2.5 Pro](https://ai.google.dev/gemini-api/docs/models/gemini-2.5-pro)：稳定版本与备选。
9. [DeepSeek V4.1 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)、[Gemini 3.8 Flash model card](https://deepmind.google/models/model-cards/gemini-3-8-flash/)：没有可直接替代当前实验表的同协议分数。
10. [LongMemEval-V2 官方项目页](https://xiaowu0162.github.io/longmemeval-v2/)：固定 Reader 的记忆系统评估与准确率/延迟口径，其方法结果不等于不同模型的通用分数。
11. [GPT-5.6 Sol](https://developers.openai.com/api/docs/models/gpt-5.6-sol)：当前选定 GPT 对照，旗舰定位、图文与工具支持、推理设置、输入/输出限制和现行价格。
