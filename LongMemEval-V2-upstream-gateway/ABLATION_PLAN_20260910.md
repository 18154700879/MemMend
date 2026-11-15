# 消融实验设计：LongMemEval-V2 主实验，MemEval / LoCoMo 补充实验

日期：2026-09-10。状态：实验设计与既有结果离线复核，未启动新的模型评测。

建议围绕一个可检验的主张组织论文：**检索表征负责定位，Reader 使用保留范围与必要上下文的原始证据。** LongMemEval-V2 用完整控件及事件证据 B 验证这一点；MemEval 用 A3 的原始会话及邻接扩展验证它能否迁移到对话记忆。两个实现共享设计原则，不能写成完全相同的算法，也不能合并它们的分数。

## 1. 已有证据与需要收紧的结论

已阅读两个目录的实验 MD、README、主实验提交说明及相关实现，并核对 MemEval 逐题 JSON。数字复核、输入文件 SHA-256 和统计口径保存在 [ablation_evidence_audit_20260910.json](ablation_evidence_audit_20260910.json)。

| 记录 | 已知结果 | 对消融设计的含义 |
|---|---|---|
| LME-V2 clean baseline | 327/451，72.5% | 可作历史参考，需要同配置复现 |
| Semantic Top-10，选择性修复后 | 332/451，73.6% | 混合 Reader、按 UNKNOWN 重采样，不能作为严格单次对照 |
| Evidence slicing | 329/451，72.9%；仍有 52 个 unresolved Retrieval timeout | 同时受运行策略影响，不能证明 slicing 的纯效果 |
| 旧 direct packet，schema v1 | 本地诊断导出为 Enterprise abs 0/56，49 UNKNOWN、2 空响应 | 属于旧 label-aware packet，不能代表当前 schema v2 或 complete-units B |
| Complete-units B | 有实现与补丁包；本地主项目没有 `runs/`，未找到 B 全量结果 | 主实验先建立有效性基线，不能先声称 B 已提升 |
| 仓库随附 Small 参考前沿 | AgentRunbook-C：74.9%，query latency 108.3 秒 | 来自发布时的固定前沿，不是实时排行榜；主实验还需报告 LAFS |
| MemEval Weighted / A1 / A3 | 成功题会话宏平均 F1：53.86 / 54.75 / 62.37；失败 154 / 103 / 2 题 | A3 有明确增益信号，但旧组间失败率和抽取随机性未严格控制 |
| A3 对仓库公布 PropMem | Token F1 62.37 vs 60.5；Judge 80.88 vs 82.3 | 目前支持“超过仓库公布的 F1”，不支持“所有指标均超过 SOTA” |
| A3 成本 | tracked tokens 23.94M，为 A1 的约 4.24 倍 | 必须检验是否只是扩大输入预算；tracked tokens 含 Judge，不宜直接对比 README 成本列 |

**一个需要纠正的数值口径：** A3 两道失败题记零后，会话宏平均 F1 为 **62.3210**，逐题微平均为 **62.0566**。原 `PROPMEM_RETRIEVAL_EXPERIMENTS.md` 中“全 1,986 题 micro 约 62.31”的说法不准确。本方案记录纠正值，不覆盖旧实验文档。

共同成功题的复核支持继续研究 A3：A3 − A1 在 1,881 个共同成功问题上，微平均增加 6.59 pp；10 个会话各自的平均差均为正，会话宏平均差为 7.15 pp，描述性的会话 cluster bootstrap 95% CI 为 [5.03, 9.29] pp。A1 − Weighted 的共同成功微平均差则为 −0.26 pp。这说明优先验证原始证据和覆盖范围，比优先堆叠 RRF 改进更有依据；上述区间仍不能消除历史运行的提示、抽取和基础设施混杂。

MemEval 补充实验指 **LoCoMo-10 的 1,986 题**。README 中另一个 LongMemEval 102 题实验使用不同数据、模型和评分协议，不能与 LongMemEval-V2 或本轮 A3 混称。

## 2. 预先确定要验证的四件事

| 假设 | 必要实验 | 什么结果才支持它 |
|---|---|---|
| H1：完整的原始证据改善回答 | B 去掉完整控件信息；A3 同来源 raw / proposition 对照 | 在来源、提示和预算受控时，原始完整证据仍有增益 |
| H2：连续上下文补齐了必要信息 | B 去掉动作链；LoCoMo 的 seed × radius 实验 | 增益集中在需要状态转换、跨会话证据的问题，且证据覆盖同步提高 |
| H3：收益并非只来自 Reader 提示或更多 token | B 的完整性 × 提示 2×2；A3 等长度非邻接对照 | 控制提示和实际输入量后，结构信息/邻接关系仍有额外贡献 |
| H4：整体系统更有竞争力 | B 对同协议 AgentRunbook-C 与本地 Agent；A3 对新跑 PropMem | 完整题集表现、运行稳定性和成本一起支持结论 |

主要指标预先固定：LME-V2 为 451 题 `overall_full_set`，并报告官方 LAFS；LoCoMo 为**失败记零的 10 会话宏平均 Token F1**。保留成功题口径便于追溯历史表，Judge 三维及均值为补充指标。任何未改善或退化的预注册对照都应报告。

## 3. 主实验：LME-V2 Small，Enterprise 211 + Web 240

### 3.1 固定运行条件

沿用当前 matched launcher：Reader `userprofile_reader_2`（文档映射为 Qwen3.5-9B）、Judge `gpt-5.2` / medium；Agent 组使用 `gpt-5.4-mini` / xhigh；embedding 为 `userprofile_gotchas`。保存实际服务模型版本、上下文容量和请求参数，不能只靠 alias 证明部署一致。

Reader temperature=0.6、top-p=0.95、top-k=20、thinking 开启、completion 上限 20,000；harness memory 上限 200,000 tokens。B 保持 Top-10、最多 20 个源 states、24 单元、每单元 60,000 字符、合计 200,000 字符、事件最多 6 步。**字符上限、harness token 上限和实际 Reader 输入量是三个不同量。**

timeout、outer attempts、HTTP retry、并发、截图处理、评测器版本和空响应策略在运行前写入同一 manifest。主表中保留官方 baseline 的方法配置；用于机制归因的本地对照统一运行策略。若为稳定网关而调整并发/重试，应建立一套新配置并应用到所有对应组，不拼接选择性修复的历史结果。

先冻结每题 semantic Top-10 的 ID、顺序、query 文本 hash、轨迹内容 hash，再生成 B 的候选单元和选中单元清单。B 的渲染消融复用该清单，不重新 embedding、不重新排序、不因删除内容而补入新单元。

### 3.2 核心矩阵

| ID | 配置 | 改变什么 | 主要回答的问题 |
|---|---|---|---|
| L0 | 官方 AgentRunbook-C，同 Reader/Judge 与数据协议 | 完整外部基线 | 是否达到发布参考方法的质量与速度水平 |
| L1 | 当前 matched `semantic_top10` → Agent → spans | 本地系统对照 | B 相比当前方法的端到端质量、超时和时延如何 |
| L2 | **B：完整控件/观察 + 事件链 + 当前证据决策提示** | 完整方案 | 主结果 |
| L3 | L2 去掉控件集合的完整性 | 同一批来源，只给命中行及固定局部行 | 保留完整字段、选项及列头集合是否有贡献 |
| L4 | L2 去掉事件中的动作链信息 | 保留同一事件的所有观察，将其呈现为独立状态，删除动作及连接说明 | before/action/after 中动作链的贡献 |
| L5 | L2 去掉额外前提判断提示 | 完全相同 evidence，只移除 packet 额外的三分决策规则 | 是否主要是 Reader 提示在提高分数 |
| L6 | 同时执行 L3 与 L5 | 不完整局部证据 + 基础提示 | 补齐完整性 × 决策提示的 2×2 |

L0、L1 与 L2 是**系统比较**。其中 L1 仍可搜索 Top-10 外，而 B 仅限 Top-10，所以 L2 − L1 不能直接解释为“删除 Agent”的单变量收益。若要作这一主张，补一个 L1-restricted：Agent 只能访问冻结 Top-10，其他设置不变；同时报告 L1 实际使用 Top-10 外证据的比例。`agent_only` 对 `semantic_top10` 可以作为初筛的独立附加对照，优先级低于上述核心矩阵。

L3 的实现预先固定：对每个完整静态投影，以及事件中的每个观察投影，只保留问题词命中行及上下各一行，保留必要来源头；无命中时保留确定的锚点行，不能看答案决定保留什么。明确标注“局部节选、其余省略”；不能继续声称选项集合完整。保留 L2 的单元顺序、来源清单、事件动作、截图附件和其他规则。该组测量额外结构证据的总贡献；它天然会减少文本量，需结合预算实验解释。

L4 保留事件涉及的每一个源 state 观察、其原始坐标和截图，禁止补入其他证据。它检验**动作信息与动作链的整体贡献**，不是纯粹的排版实验。若需区分“动作事实”和“组织顺序”，再补保留全部动作/观察、只去掉分组或置乱呈现次序的诊断组；不得改写真实源时间或源坐标。

L5 只移除 packet 额外的 SUPPORTED / CONTRADICTED / INSUFFICIENT 决策引导；所有组继续使用相同 harness Reader prompt、答案格式和最基本的证据不足说明。来源截断、分页、观察范围等真实元信息仍保留。把现有 `PROTOCOL` 拆成“事实性证据格式说明”和“额外决策规则”，避免去掉提示时顺带删掉来源信息，或给 L3 的片段套上错误的完整性说明。

### 3.3 用 2×2 区分证据与提示

| | 基础提示 P=0 | 额外决策提示 P=1 |
|---|---|---|
| 局部证据 E=0 | L6 | L3 |
| 完整控件证据 E=1 | L5 | L2 |

以逐题配对分数计算：

- 完整性效应：`[(L5−L6) + (L2−L3)] / 2`。
- 决策提示效应：`[(L3−L6) + (L2−L5)] / 2`。
- 交互效应：`(L2−L3) − (L5−L6)`。

若只有提示有效，应将贡献写成 Reader 决策策略；若完整性在两种提示下均有效，更支持证据表示的贡献；若只有组合有效，应报告依赖关系，不能分别宣称两个独立提升。

### 3.4 主实验的必要诊断与附加对照

| 对照/诊断 | 控制方式 | 解释范围 |
|---|---|---|
| 去掉 evidence 截图 | 固定 L2 的文本、单元和来源，仅删记忆截图；保留问题自带截图 | 检验截图能否补回文字消融删除的内容；L2/L3 同时做无记忆截图版本可检验文字完整性 |
| 局部排序消融 | 固定可用候选单元，用预先固定的随机排序替换 query-based ranking；预算与筛选条件不变 | 验证本地排序，而非只要从 Top-10 随便打包就有效 |
| Top-K=5/10/20 | 共享同一完整语义排名，仅改候选截取；其他条件不变 | 召回上限与速度，不属于固定候选的核心消融 |
| 完整轨迹 / fixed-window packet | 同一 shortlist，统一提示和硬预算，保留真实来源 | 作为有实际意义的替代方案；其与 B 的比较包含排序和打包差异 |

按七类分别报告，优先看 `static-abs`、`dynamic-abs`、`procedure-abs` 和 gotchas。三类 abs 合计为 128 题；不能只在 Enterprise 56 道 abs 上得出整体领先结论。Free-form 按 evaluator 的 156 题与按 abs+gotchas 的 157 题是不同口径，保留定义和分母。

## 4. 补充实验：MemEval / LoCoMo-10

### 4.1 固定模型及中间产物

采用 `published_concurrent`：抽取和 Reader 均为 `gpt-4.1-mini`，embedding `text-embedding-3-small`，Judge `gpt-5.2`；抽取 temperature=0.1 / max output=8192，Reader temperature=0.1 / max output=500，Reader/Judge 并发均为 10。继承冻结的 JSON、重试和网关设置，不混入 `internal_gateway`。

**同一模型不等于同一检索输入。** 当前 `systems/propmem.py` 在每次运行时会调用 `ingest_conversation()`；新旧运行 fingerprint 一致也不能证明 propositions 相同。每个配对重复先抽取一次，再让该重复的全部变体共享 raw sessions、propositions、entity 结果、embedding 与 BM25 索引。跨重复可以重新抽取，以衡量抽取波动；同时保留一次冻结索引的 Reader-only 重复，区分两个随机性来源。

2×2 变体共享同一 Top-30 proposition ranking、entity filter、时间解析规则、raw text-v1 schema、Reader direct-v1 prompt，以及按源 session index 升序的呈现方式。抽取出来的 proposition 只用于导航，不出现在这四组的 Reader evidence 中。

### 4.2 核心矩阵：种子数 × 邻接扩展

| ID | 配置 | 种子数 | 半径 | Reader evidence |
|---|---|---:|---:|---|
| M0 | 新跑原始 PropMem Weighted | 原始设置 | — | Top-30 propositions + Top-3 chunks，保留原始 prompt |
| M1 | 新跑 A1 RRF | 原始设置 | — | 同 M0，仅改为 RRF |
| M2 | Raw-3，不扩邻居 | 3 | 0 | 三个种子会话，按源顺序 |
| M3 | Raw-3，扩邻居 | 3 | 1 | 三个种子的原始邻接会话并集，最多 9 个 |
| M4 | Raw-5，不扩邻居 | 5 | 0 | 五个种子会话，按源顺序 |
| M5 | **A3** | 5 | 1 | 五个种子的原始邻接会话并集，最多 15 个 |

M2 是 **A2 的顺序控制版本**，不是未经修改的历史 A2。代码中历史 A2 在 radius=None 时按 proposition 命中顺序返回种子；A3 则按源 session index 排序。若直接用历史 A2 对 A3，就同时改变了种子数、邻域和顺序。给 M2 单独的名称和 fingerprint，保留原 A2。

配对计算：

- 增加种子效应：`[(M4−M2) + (M5−M3)] / 2`。
- 邻接扩展效应：`[(M3−M2) + (M5−M4)] / 2`。
- 交互效应：`(M5−M4) − (M3−M2)`。

M5 − M4 是最直接的 A3 邻接消融；M4 − M2 检验是否只需更多种子。若 M4 已接近 M5，应将主要贡献归于种子覆盖，不能把历史 A3 − A2 的提升全归给 radius-1。

M0/M1 与 M2–M5 的 Reader prompt 不完全相同，属于系统比较，不能仅用 M1 对 M2 证明“换回原文”的纯效果。M1 − M0 则可检验 RRF，但必须共享抽取和索引。

### 4.3 建议纳入最终验证的两个强对照

**A. 同来源 raw 与 proposition 表示。** 冻结 M5 所选会话 ID、顺序及源范围；一组给原始 turns，另一组给这些会话中已有的全部抽取 propositions，禁止重新查询检索或按 gold 挑选。两组使用同一个中性的“依据以下证据回答”提示，保留一致的来源/时间头；增加 M5 使用该中性提示的桥接组，才能与原 A3 区分。若要比较 props+raw，也固定这批来源，不扩召回。该对照测量压缩表示损失，需结合 token 曲线解释，不能仅靠不同长度的两个数证明同成本优势。

**B. 等输入量的非邻接会话。** 保留 M5 的五个种子，把邻接补充替换为同一 conversation 中的非种子、非邻接原始会话。选择过程只看长度及固定随机种子，不看问题答案或效果，尽量匹配补充会话数，并将实际 Reader 输入 tokens 控制在 M5 的 ±5%。按源顺序呈现，两组使用同一提示。对无法用完整会话满足匹配的题显式报告，不截断会话、不填无意义 padding、不静默丢题。匹配子集的结果只解释机制，全题系统分数仍使用全分母。

建议该随机对照使用 3 个预定随机种子，全部报告均值与波动；不得挑效果最差的随机组。若真实邻接显著优于这些相近长度的非邻接补充，才更能支持“恢复相关上下文”，而不是“给 Reader 更多文字”。

进一步的低优先级消融可包括：同一 M5 evidence 隐藏会话日期、保持内容但打乱呈现次序、关闭 entity filtering、用 raw-session 检索替代 proposition 导航。前两者测试读取机制；后两者改变导航候选，需明确区别。

A4 只有五题 smoke，足以暴露具体丢证据问题，不足以证明预算方法普遍无效；A5 全量退化说明新增 metadata/提示并非必然有利；A6 改成两次 Reader 调用，若后续研究应加入同调用次数的修订对照，暂不作为验证 A3 的核心消融。

## 5. 预算与故障控制：把收益解释清楚

### 5.1 同时报告原生配置和受限预算

原生配置主表保留 B、A3 的真实运行方式。另做 4k / 8k / 16k / 32k **memory evidence tokens** 的预算曲线，问题、系统提示和 completion 预算另计；含截图时计入同一 harness 的图片 token 开销。每个预算点报告实际输入 tokens 的均值、p50/p95，而不只报告允许的最大值。

预算版本按固定优先级接受完整单元/会话，放不下则跳过并继续尝试后续单元，不切断单元或会话。预算版本使用单独名称：B 的原生字符限制仍保留；A3 原生无邻接预算，而旧 A4 会强制保留种子、允许超过 16,000 字符，二者都不能冒充严格的 token 上限实验。预算版若无法放入种子或任何完整单元，必须记录种子覆盖损失/空 evidence。

等上限只能控制资源许可，不能证明实际输入量相同。进一步做第 4.3 节的逐题 ±5% token 匹配，且比较相同成本区间的质量。主实验 L2/L3 可报告各预算下的差异；不能靠重复文字或无意义 padding 制造“等 token”。

### 5.2 统一失败与重试定义

- 传输超时、429、解析失败按预先冻结的次数和退避策略处理；所有组执行相同规则，保留全部 attempts、失败率和成本。
- 不因 UNKNOWN、答案不好或 Judge=0 重新生成。有效的 UNKNOWN 是模型行为，不是传输失败。
- 主结果使用全题分母。MemEval 无有效回答时直接赋数值 F1=0，**不能把 `None` 转成字符串后交给 `compute_f1`**：空 gold 的 adversarial 题可能把它误判为正确拒答。
- 已有有效回答、仅 Judge 调用失败时，保留其 F1，独立修复 Judge；不能把 Judge 是否成功作为 F1 入表条件。Judge 全题保守记零和 Judge coverage 同时报告。
- LME Retrieval timeout 后若 Reader 仍给出可评分答案，按官方答案评分保留，不因检索失败再强行把该题判零。最终无有效回答或无评分的情况显式记录，并使用全分母保守报告。
- 如发生事先定义的全局服务事故，暂停整块实验；恢复后按冻结规则处理所有受影响配置，保留原始记录，不用覆盖旧文件的方式挑更好的答案。

### 5.3 区分重放实验和部署成本

固定候选、固定证据的 Reader 重放适合机制分析。它跳过 embedding、检索和部分构造过程，不能直接提供部署 LAFS 的 latency。

系统主表需实际测量标准缓存条件下从 query 到 memory 返回的时延，包含 query embedding、搜索、packing、必要 I/O、重试和 Agent 调用；索引构建成本另列。报告 mean（官方 LAFS 使用它）、p50、p95、timeout，以及端到端回答时延。冷/暖缓存分别标记，不能把复用 A 候选的 B 耗时直接与完整 A 查询耗时当作同口径结果。

成本分开列：离线抽取/索引、在线 embedding、在线 Retrieval/Agent、Reader、Judge。MemEval 现有 tracker 的总量包含 Judge、未完整统计 embedding 与部分失败请求，不应直接称为 Reader 成本或完整系统账单。

## 6. 指标、机制证据与统计方法

### 6.1 结果表必须包含的列

| 主实验 LME-V2 | 补充实验 LoCoMo |
|---|---|
| 全 451 题准确率，两个 domain 分数 | 全 1,986 题失败记零 macro F1，micro F1 |
| 七类分数、三类 abs 总分、gotchas | 五类 F1，尤其 Multi-hop / Temporal / Adversarial |
| 按 evaluator 定义的答案形式分数 | Judge relevance / completeness / accuracy 与均值 |
| UNKNOWN、空 memory、无有效回答、timeout | 过度拒答、无证据作答、回答失败、Judge 缺失 |
| query mean/p50/p95、LAFS、Reader tokens | Reader tokens、抽取/在线成本、回答长度 |
| 单元/state/截图数及 harness 最终截断 | 种子/邻居数、源覆盖、邻域命中、预算跳过 |

LoCoMo 使用仓库当前 `compute_f1`，记录代码 hash：它采用词集合重叠，并有对空 gold 的拒答规则。跨外部论文或排行榜比较时需核对其 tokenizer、归一化、类别和 adversarial 政策；不能直接将 MemEval 的 F1 当成所有 LoCoMo 评测协议下的同一分数。日期、同义表达和答案长度敏感的翻转要同时看 Judge，避免单凭 F1 把语义等价改写解释成机制失败。

### 6.2 记录证据是否真正进入 Reader

诊断链固定为：**候选覆盖 → 原始单元提取 → 预算保留 → Reader 使用 → 最终判断。**

LME-V2：记录正确来源是否位于 Top-10、被选控件/表单/表格是否与问题一致、选项/列头集合是否保留、before/action/after 是否齐备、是否因预算或 harness 截断丢失、Reader 是否跨页面混用证据。premise 题不能把“局部片段没出现目标词”直接标成充分反证；需核对展开状态、分页、过滤、实际观察范围。

LoCoMo：数据中的 QA `evidence` 只供离线评估，与 raw turns 的 `dia_id` 对齐，计算 source-turn recall 和“所有标注证据是否齐全”的覆盖率。重点统计 seed 未命中、邻居补回证据的比例，以及覆盖由不全变全后是否伴随 F1/Judge 提升。gold 为空、标注缺失或不能表达完整反证的题单列，不把它们混入普通 evidence recall 分母。

建议补充人工盲审：LME 两域各随机分层 40 题，LoCoMo 五类各 10 题；预先抽样，不只挑提升案例。审阅者不知道变体名称。对 win/loss 翻转再做额外案例分析，但标为定向诊断，不能用它估计全体错误比例。若缺少可用 gold spans，人工来源标注只存在于评估侧，不回流到检索或打包。

gold/oracle trajectory 或 evidence 可作为单独上限诊断，必须标明 oracle，不能纳入无 gold 方法主表。

### 6.3 配对重复与不确定性

正式核心结论建议每组 **3 次独立配对运行**。同一个重复内，各组共享数据、抽取/索引快照和规定的中间结果；不同重复使用独立生成请求。按配置和题目块交错安排执行顺序，避免把方法与某一天网关负载绑定。模型接口不支持 seed 时记录独立 run ID，不声称设置脚本随机种子就固定了模型采样。

LME-V2：在每个重复上做逐题 paired accuracy delta、win/loss 计数和 exact McNemar；报告 domain 分层 paired bootstrap CI。三次重复另报均值和波动，可先对每题的重复差求均值，再在题目层 bootstrap。**不能把 451×3 当成 1,353 个独立问题**，也不能把平均后的非二元得分直接送进 McNemar。

LME 共享任务或轨迹会使问题相关。若原始数据提供可预先定义的来源组，补按来源组的 cluster bootstrap；不要按各方法检索出来的轨迹临时分组。无法建立独立来源组时，明确题目级区间只描述当前 benchmark，跨 domain 报告一致性，不能仅用两个 domain 估计可靠的 cluster 方差。

LoCoMo：先计算每个 conversation 内的**全题**平均配对 F1 差，再等权汇总 10 个 conversation，做 conversation cluster bootstrap（建议 20,000 次，固定统计随机种子）。报告 10 个会话各自的差值，必要时补 conversation-level paired permutation。微平均作为另一个估计目标独立报告，不能用 micro 的 CI 解释 macro 主分数；只有 10 个独立会话，结论范围应与之匹配。

主实验的预定主要对比组成一组 Holm 多重检验，补充实验单独一组；子类别和额外诊断标记为次要/探索性。交互项同样用配对差的 CI，不凭两列分数“看起来不同”判断。历史 60.5 没有可审核逐题 artifact，不能与它做虚假的配对显著性检验；需要新跑 M0。

若主打效率，预先设非劣界限，例如准确率差的单侧 95% 下界高于 −2 pp，同时 query mean 至少缩短一半，并报告 LAFS 是否增加。不能用“差异不显著”冒充非劣。若达不到准确率第一、但扩展了官方准确率–时延前沿，应准确表述为前沿改进。

小增益需要谨慎解释：理想独立问题、451 题、约 10% paired 翻转率时，双侧 5% 显著性与 80% power 对应的可检测差异粗略为 4.2 pp。1–2 pp 的改善可能检验力不足；增加 Reader 重复可降低采样噪声，但不能创造新的独立问题。

## 7. 执行顺序与工作量

| 阶段 | 规模 | 完成标准 |
|---|---|---|
| 0：冻结与复核 | 无模型评测 | 固定代码、数据、模型、协议、候选/索引快照和评分口径；确认日志不串题 |
| 1：功能 smoke | LME 两域×七类各 1 题，共 14；LoCoMo 五类各 5，共 25 | 可运行、来源正确、结构消融真的生效、完整单元不被悄悄截断 |
| 2：小规模预演 | LME 两域×七类各 8，共 112；LoCoMo 各类 50，共 250 | 估计成本、失败率、翻转方差和证据匹配率；冻结最终配置 |
| 3：全量核心矩阵 | L0–L6 各 451；M0–M5 各 1,986 | 所有预定组按同一全分母报告，不删除负结果 |
| 4：确认与机制补充 | 核心对照补足 3 次；同来源表示、等 token 邻接对照、预算曲线 | 支持正式因果解释及质量/成本结论 |

smoke 只作功能门槛；故意删证据的消融变差不能成为取消它的理由。小样本可以暴露错误，但不用于宣布优于 SOTA。若预演后改方法或提示，重新冻结并完整运行全部受影响对照，不只补跑新版成功题。

上述 benchmark 已被多轮全量实验使用，重新划出 112/250 题不等于获得了从未触碰的验证集。应披露已有测试集反馈，并将后续实验表述为冻结方案在已知 benchmark 上的复测。若需要更强泛化证据，另用未触碰的任务/对话集；LME Medium 可检验更大 haystack 下的稳定性，但相同问题不能当作全新的独立测试集。

首轮全量下限：主实验 `7×451=3,157` 个 Reader 回答，补充 `6×1,986=11,916` 个，合计 **15,073**。若全部核心配置各做三次，合计 **45,219** 个 Reader 回答；尚未包含抽取、Agent 多轮调用、Judge、重试和附加组。先按预演得到的实际 tokens/latency 估算预算，不用一个固定单价估算所有角色。

预算紧时，优先主实验 L0/L1/L2 和完整性×提示四格，再做 M2–M5 及新跑 M0；先完成每个核心组一次全量，再补预先选定的主要对比。未补足重复的结果标为单次运行，不能把最好的一个 seed 报成方法分数。

## 8. 现有支持、需要新增的部分与可复现产物

| 位置 | 现有能力 | 为本方案需要补齐 |
|---|---|---|
| `run_agentrunbook_c_codex_foreground.sh` | 官方 CLI runtime lane | 核对固定版本、Reader/Judge 和完整数据协议；不把本地 v2 冒充原始 C |
| `run_navigation_mode_foreground.sh` | agent_only / semantic_top10 / label_aware_top10；B 共用模型配置 | 把冻结配置写入 manifest；机制用缓存和完整查询测速分开 |
| `memory_modules/complete_evidence.py` | 完整 unit、局部排序、预算、来源；B 可以重放 A 候选 | 导出固定单元清单；增加 L3–L6 的独立渲染变体及 prompt 拆分 |
| `memory_modules/agentrunbook_c_v2.py` | B 截图拼装、旧 slice/direct packet、query diagnostics | 无记忆截图开关；必要时增加 hard Top-10 Agent 对照；记录真实 query 计时 |
| MemEval `propmem_retrieval.py` / `propmem.py` | A1–A6 配置、raw sessions、seed/radius 逻辑 | 新增 Raw-3/r0、Raw-3/r1、Raw-5/r0 三个注册配置，统一源顺序且不覆盖旧 A2/A3 |
| MemEval `systems/propmem.py` | 当前每次运行重新 ingest | 导出/重放共享抽取、索引与命中结果；每个重复共享一次快照 |
| MemEval `build_locomo_factorial_selection.py` | 固定类别抽样和 manifest | 使用原始 source identity 对齐全量与子集，不能依赖过滤后新序号 |
| MemEval `compare_benchmark_runs.py` | common-success 配对、bootstrap、McNemar | 增加 failure-zero 与 conversation-macro；当前 cluster 重采样后仍按所有题微平均，不能直接当 macro 检验 |

新增变体均需新名称和 configuration fingerprint。目前 launcher 没有暴露任意 seed/radius 和 L3–L6 开关，不能把表里的 ID 当成现成命令参数。实现时冻结源文件 hash；两个工作区有未提交改动，只记 Git commit 不足以复现。

现有 L1 / L2 的启动模板如下；需在有完整数据、凭据和依赖的环境运行，并为每个 domain 和重复使用独立目录。本次没有执行它们。

```bash
# L1：一个 domain 的新同配置系统基线
DOMAIN=enterprise NAVIGATION_MODE=semantic_top10 \
  bash run_navigation_mode_foreground.sh

# L2：重放该 domain 的确切候选，供受控质量比较
DOMAIN=enterprise BASELINE_RUN_DIR=/absolute/path/to/frozen_L1_enterprise \
  bash run_complete_evidence_foreground.sh

# MemEval 当前 M5 / A3：原生配置复现入口
PROPMEM_PROFILE=published_concurrent \
PROPMEM_RETRIEVAL=a3_raw_sessions_adjacent \
  scripts/run_propmem_locomo_gateway_foreground.sh
```

上述 A3 入口本身尚不实现跨变体共享抽取；L2 的 replay 计时也不是完整部署 query 计时。只有补齐表中的冻结/测量条件，才能得到本方案要求的受控比较。

每个运行建议保存：`manifest.json`、数据/代码/模型/评分器 hash、`candidate_cache`、原始 source hash、`evidence_packets.jsonl`、Reader 原始请求/响应、所有 attempt 状态、`per_question`、分角色 tokens/latency，以及按固定统计规则输出的 `paired_report.json`。凭据不进入 manifest 或导出请求。

检索接口只接受问题文字及允许的问题图片。question ID 仅用于存储和对齐；`answer`、QA `evidence`、category、question_type、evaluator、历史分数均不进入路由。LoCoMo 的 `event_summary` / `session_summary` 等额外字段不能在新变体中悄悄加入 Reader。启动前做元数据扰动检查：保持问题和原始记忆不变，修改 gold/category 后，候选与 evidence hash 应不变。

## 9. 论文最终应呈现的证据

建议主文给出一张 LME-V2 同协议主结果表、一张完整性×提示及事件消融表、一张质量–成本曲线；补充给 LoCoMo 的种子×邻接四格、同来源表示和等长度非邻接对照。

如果最终只有 M5 的 F1 提高，结论限定为这一协议下的 Token F1 改善；如果 Judge、跨 domain 或成本有取舍，直接报告。只有在新跑基线、完整分母、重复实验和机制对照共同支持时，才将贡献扩展为稳定的记忆方法改进。若主实验 B 未优于对照，保留负结果并利用候选/提取/预算/Reader 四段诊断定位原因，不用补充实验的高分代替主实验验证。

主要依据：

- [B 方法说明](COMPLETE_EVIDENCE_B.md)、[slicing 结果](evidence_slicing_results_0904.md)、[Top-10 结果](enterprise_prefilter_top10_results_0901.md)、[label-aware 结果](agentrunbook_c_label_aware_prefilter_0902.md)。
- [旧 direct packet 诊断](reader_packet_diagnostics.json)、[官方提交协议](leaderboard/README.md)、[固定参考前沿实现](leaderboard/compute_lafs.py)。
- [PropMem 方法](../MemEval/PROPMEM.md)、[MemEval 实验结果](../MemEval/PROPMEM_RETRIEVAL_EXPERIMENTS.md)、[MemEval 公布对比](../MemEval/README.md)。
- [本次离线数值复核及来源哈希](ablation_evidence_audit_20260910.json)。
