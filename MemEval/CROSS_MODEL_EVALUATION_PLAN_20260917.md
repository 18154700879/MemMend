# 跨模型与强基线评估建议

日期：2026-09-17。状态：本地证据与研究设计审查；没有运行模型实验。

**建议做跨模型，但先补齐主方法的匹配对照。** 论文第 4.1 节的主方法是
Label-aware Top-10 / LongMemEval-V2；第 4.2 节是 PropMem / LoCoMo 的辅助
机制研究。后者已有充分消融，不能替代前者的有效性、标签贡献或跨模型证据。
需要补的是同协议强基线；只有协议和竞争范围都明确时，才讨论 SOTA。

## 优先顺序

| 优先级 | 工作 | 最小完成标准 |
|---|---|---|
| 1 | 主方法匹配有效性 | LongMemEval-V2 Small 的 Enterprise + Web 全部 451 题：Agent-only、Semantic Top-10、Label-aware Top-10；模型、工具、预算、重试与代码版本匹配 |
| 1 | 主方法组件归因 | 基准模型下补 label matching × diversification 四格；明确关闭的是评分、候选分配还是提示中的标签信息，避免一次删除多个未声明因素 |
| 2 | 主方法跨模型 | 第二个模型族复现三个核心方法；优先改变 controller，固定官方 Reader；工程条件不足时先做明确标注的 Reader 稳健性 |
| 2 | 同协议强基线 | 重跑官方 AgentRunbook-C，并核对其与本地 Agent-only v2 的差别；再选择可复现、同任务的强竞争方法 |
| 3 | LoCoMo 跨模型机制 | 只复现原始证据回答/前提审查、完整独立复核、关闭核验等核心对比，无需先把 18 个配置全部重跑 |
| 3 | 未触碰数据与规模 | 在不继续调参的条件下评估新任务/对话；Medium 用于历史规模变化，不能把相同问题算成独立新测试题 |

主方法目前的 147/211 是历史 Enterprise 报告；缺少本次与其他方法完全匹配的
两域逐题运行及模型响应证据。Enterprise Label-aware 与 Web Agent-only 的分数不可拼成
Label-aware 的 Small 结果。旧方案涉及的 complete-units 等变体也不是当前主方法。

## 最小模型 × 方法矩阵

**主方法首选：2 个 controller 模型族 × 3 个方法，共 6 个全量配置。**

| Controller | Agent-only | Semantic Top-10 | Label-aware Top-10 |
|---|---|---|---|
| 已验证的基准 controller | 新匹配运行 | 新匹配运行 | 新匹配运行 |
| 不同族、支持相同工具协议的 controller | 新匹配运行 | 新匹配运行 | 新匹配运行 |

固定 Reader、embedding、Judge、原始数据、截图处理、状态预算与工具接口。
每格重新执行在线检索代理、选取来源和回答；不能沿用另一个 controller 选出的
spans 或答案来声称检索导航跨模型有效。确定性文本索引、规则标签与相同输入的
embedding 可以共享。基准模型下的四格组件实验只需在 Semantic 和完整方法之外
补 matching-only、diversification-only 两臂，且需先核实开关定义和实现。

官方 LongMemEval-V2 当前仓库要求 Reader 为 Qwen3.5-9B、Judge 为 GPT-5.2；
其 leaderboard 打包流程也检查这两个模型。因此更换 Reader 的结果应放在
单独的 robustness 表，不能直接当作官方协议下的排行榜结果。

如果第二个 controller 尚不支持现有工具协议，可以先做 **2 个 Reader 模型族
× 相同 3 个方法**：每个方法保留自己在基准 controller 下的来源与截图，再用
两个 Reader 重新回答。它检验的是“固定检索后的 Reader 稳健性”。不能把三个
方法都换成同一套证据，否则会消除导航方法的干预；也不能把这种重放记作完整
查询延迟或 controller 泛化。当前 launcher 固定 controller 模型，换族不是
只更改 Reader 环境变量即可完成。

LoCoMo 可先用 2 个不同模型族，各做以下三个条件：

| 条件 | 比较用途 |
|---|---|
| PG pipeline (RSR+LR+SC+PG) | 原始证据回答及已有前提审查，尚未加入独立拒答复核 |
| Full VAR (Verified Abstention Review) | 在对应模型自己的 PG pipeline 答案上生成提案并独立核验 |
| VAR without independent verification | 固定 Full VAR 中该模型该次运行的同一批提案，保留格式/引用检查，关闭语义核验 |

前两项测量复核阶段的总体增量；后两项测量给定提案的核验作用。若还要声称
PropMem 全系统竞争力，再在同一模型和数据协议下加入原始 PropMem、Full Context
与一个可复现强基线。这些系统比较不等于单模块消融。

模型选择以已验证的稳定服务和可记录的版本为准。两族是最小迁移证据，资源允许
时扩至三族，并覆盖一个开放权重模型及不同能力/成本档位。GPT、Qwen、Llama、
Claude、Gemini 等仅是模型族候选，不代表其当前最新版本、可用性或排名。
多模态主任务要求相同图像可见性；文本模型另做文本轨道。记录实际响应模型、
上下文和输出限制、工具支持、推理设置。README 已说明 `userprofile_reader_2`
对应 Qwen3.5-9B；本次实际响应 checkpoint 仍须由运行记录确认，部署 alias
及相同 temperature 不能证明 checkpoint 或有效推理预算相同。不把跨模型重跑
理解成所有角色必须同时更换。

## 冻结到哪里，结论就到哪里

| 实验目标 | 可冻结内容 | 必须新生成的内容 |
|---|---|---|
| LoCoMo Reader/审查机制迁移 | 原始对话、固定抽取/索引/检索结果 | 目标模型的初始回答及全部适用的修正、前提审查、提案、核验 |
| LoCoMo 全管线迁移 | 原始数据、规则与配置；固定 embedding 模型 | 目标模型的抽取及所有生成阶段；抽取变化后重建受影响索引和检索 |
| LME controller 迁移 | 原始轨迹、规则元数据、确定性索引 | 每个方法/模型自己的工具调用、来源 spans、辅助分析和最终回答 |
| LME Reader 迁移 | 每种方法各自的来源、截图及辅助分析 | 每个目标 Reader 的完整最终回答 |

**不可把 GPT-4.1-mini 的旧初始答案或旧前提审查结果直接接到新模型的复核器，
然后称为新模型上的完整方法。** 如果专门研究这种组合，应命名为跨模型审查器
迁移，并写明上游固定为 GPT-4.1-mini。同一模型、同一重复内部可以共享未改变
阶段，以形成配对对照；不同模型的生成缓存必须隔离。缓存键纳入角色、实际模型
版本、请求参数、提示和输入哈希。精确相同的 Judge 请求可以复用，但不构成
独立 Judge 重复。历史复用结果与新的全链运行成本分别报告。

## 强基线与 Judge

SOTA 需要在冻结日期核对公开论文/排行榜和实现，再预先选择竞争方法。
当前本地材料只能证明“仓库发布参考”，不能证明实时最强。LongMemEval-V2
优先官方 AgentRunbook-C；LoCoMo 可从原始 PropMem、Full Context、OpenClaw
以及具备可复现实作的公开方法选择。Nemori 现有分数是公开类别均值推算，未经
同环境重跑；不能对它计算逐题配对显著性。

系统竞争保留各基线的必要原生机制，统一数据、生成模型角色、评分、预算政策与
运行条件；提示不必强行统一成我们的方法提示。若某方法依赖专用模型/embedding，
原生配置与统一模型版本分开报告。既报告原生 operating point，也报告相近
资源区间的质量；不能只给我们的多轮方法更多成本。LoCoMo 统一覆盖 1,986 题，
且将 MemEval 宏 F1、Nemori 普通 QA F1/BLEU-1、Judge、拒答指标分列。
LME 报官方准确率与 memory-query latency/LAFS，另报端到端延迟和成本。
失败采用统一的预定处理，保留全分母；不因答案低分或 UNKNOWN 重采样。

主 Judge 固定模型版本、提示与规则，隐藏方法/模型身份。再用不同于主 Judge
的模型族进行抽检，条件允许时也与被测模型不同族；两者均不是人工真值。
建议预先按 domain/题型或 conversation 分层抽取 100–200 个问题，对同一清单
中的所有核心方法和模型评分，报告一致率及方法差值是否反向，并对分歧作少量
盲审。只抽提升题不能估计总体偏差；额外的翻转案例须单列为定向诊断。

## 泄漏、重复与统计边界

现有 LoCoMo 和 LME Small 已多轮用于开发和方法选择。现在随机拆一部分出来
不能消除先前反馈；应披露开发使用，并冻结全部设置后评估未触碰数据。Small/
Medium 若共享问题，只提供 haystack 扩展证据。gold 答案、标注 evidence 与
Judge 结果不能进入检索、标签、提示调优或重试规则。

主要对比预先固定为 Label-aware − Semantic、Full VAR − PG pipeline，
以及需要时的 Full VAR − VAR without independent verification。每个模型先全量运行一次，
随后为主要对比补足三次独立生成，全部报告均值与波动，不挑最好 seed。重复答案
不是新增独立题目；接口不支持 seed 时只记录独立 run ID。

LoCoMo 按 10 个对话共同重采样，保留宏 F1 与逐题 Judge 的各自权重；只有 10 个
独立簇，区间不能反映全部泛化不确定性。LME 做逐题配对，并在可预定义的原始
来源组上检查聚类相关性；不要以方法检索到的结果临时定义簇。比较方法增益在
模型间是否变化，应用配对的 model × method 交互，而非“一边显著、一边不显著”。
确认性多重对比控制错误率；其余标记探索性。只有两三个模型族时，结论限制为
这些被测模型，不能推断任意大模型；无显著差异也不代表等价或非劣。

本地依据：

- [当前论文第 4 节](../iclr2026_draft/iclr2026_conference.tex)
- [主方法及历史结果边界](../iclr2026_draft/METHOD_EVIDENCE.md)
- [LME-V2 官方设置](../LongMemEval-V2-upstream-gateway/README.md)
- [Leaderboard 模型与完整性校验](../LongMemEval-V2-upstream-gateway/leaderboard/README.md)
- [LoCoMo 冻结机制协议](data/mechanism_extension_20260916/PROTOCOL.md)
- [LoCoMo 最新结果](data/mechanism_extension_20260916/final_analysis/RESULTS.md)

本文是建议方案，没有验证候选服务可用性，也没有读取凭据、调用模型或改变现有实验。
