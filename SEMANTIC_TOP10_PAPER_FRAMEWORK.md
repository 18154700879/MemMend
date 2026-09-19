# 论文主体框架：以 Semantic Top-10 为核心的长期轨迹记忆检索

> 编写日期：2026-09-12。依据当前工作区的实现与已有实验记录整理，未启动新的模型评测。
>
> 本文将需求中的 `semantic_10` 对应为代码中的 `semantic_top10`。论文主方法固定为 `agentrunbook_c_v2 + semantic_top10 + agent_spans`；label-aware、evidence slicing、complete-units B 和 evidence-first 分别作为扩展或诊断对象，不合并为一个已经验证有效的方法。

## 1. 论文定位与核心叙事

### 1.1 建议题目

**中文：面向长期智能体记忆的语义导航与证据核查：基于轨迹 Top-10 的检索框架**

**英文：Semantic-Guided Agentic Retrieval for Long-Term Memory over Multimodal Trajectories**

正文可简称 **Semantic Top-10**。Top-10 是当前操作点，不应包装成具有普适最优性的常数。

### 1.2 一句话概括

在 AgentRunbook-C 的轨迹检索流程上，引入整轨迹语义候选作为查询时的导航入口，由检索 Agent 核查原始状态、必要时扩展到整个候选库，再将带来源的状态片段和截图交给独立 Reader 回答。

### 1.3 论文应围绕什么问题展开

长期网页智能体记忆同时面临两个问题：**从大量历史轨迹中找到值得检查的任务，以及从这些任务中选出真正支持回答的局部证据。** 语义相似度适合解决前一个问题，但无法直接证明某个字段存在、某次操作成功，或问题前提成立。

因此，论文主线是：

```text
长轨迹带来搜索负担
    → 用压缩轨迹表征生成语义候选
    → 用 Agent 检查原始观察并定位证据
    → 候选不足时继续搜索整个 haystack
    → 用独立 Reader 根据来源回答
    → 同时检验答案质量、搜索成本和失败路径
```

当前材料适合支撑一篇**方法与系统分析相结合**的论文。已有历史结果尚未证明稳定的跨域准确率提升，也没有完整的同配置效率对照。论文的效果主张应由补充实验决定。

### 1.4 建议的贡献表述

1. **语义引导的轨迹检索流程。** 在现有 AgentRunbook-C 框架上加入基于整轨迹向量的候选导航，明确区分用于定位的压缩表征和用于回答的原始证据。
2. **保留全库搜索能力的候选机制。** Top-10 提供优先检查顺序；Agent 可在证据不足或冲突时检查其他轨迹，预筛失败时也可继续执行原有检索流程。
3. **分阶段的实证分析。** 分别分析候选覆盖、Agent 证据选择、Reader 读取和运行失败对结果的影响。完整的准确率、延迟及消融结论需在同协议实验完成后写入。

Agent 工具检查、状态片段输出、多模态证据展开和独立 Reader 等机制继承自上游框架，需要明确归属。当前新增方法不涉及训练新的检索器，也不能表述为首次提出 Agent 检索或已经实现自适应记忆学习。

## 2. 摘要草稿

长期网页智能体需要从大量历史交互中恢复环境事实、状态变化、操作流程和局部失败经验。直接浏览长轨迹会增加查询成本，而仅依赖语义相似度又难以保证回答所需证据的准确性与完整性。本文基于 AgentRunbook-C 构建一种语义引导的轨迹记忆检索框架。该框架将每条轨迹编码为包含任务目标、动作序列与状态文本节选的检索文档，利用问题与轨迹之间的向量相似度生成 Top-10 导航候选；随后由检索 Agent 核查原始观察、选择带来源坐标的状态片段，并在候选不足时继续搜索整个轨迹库。独立 Reader 根据展开后的状态文本与截图生成答案。我们以 LongMemEval-V2 Small 的 Enterprise 和 Web 两个领域为评估对象，从回答准确率、查询延迟、证据使用与失败路径四个方面分析该流程。已有探索性记录显示，不同领域的变化方向并不一致，错误前提识别和检索长尾仍是主要问题。正式实验将进一步检验语义导航在受控运行条件下能否改善质量与成本之间的权衡。

**定稿方式：** 将摘要末尾替换为同协议全量实验的实际结果，写清准确率变化、延迟变化和置信区间。历史修复后的 `73.6%` 不宜直接作为摘要中的主结果。

## 3. 主体章节安排

| 论文章节 | 需要回答的问题 | 建议内容 |
|---|---|---|
| 1. Introduction | 为什么长期轨迹记忆需要语义导航与原始证据核查？ | 任务背景、三个瓶颈、核心思路、贡献 |
| 2. Related Work | 与现有记忆、RAG 和 Agent 检索方法有什么关系？ | 长期记忆评测、轨迹/切片检索、工具驱动检索、多模态证据 |
| 3. Problem Formulation | 输入、输出和预算分别是什么？ | 轨迹库、问题与图片、来源片段、Reader、质量与成本 |
| 4. Method | Semantic Top-10 实际如何工作？ | 轨迹文档、向量导航、Agent 核查、扩展搜索、证据展开 |
| 5. Experimental Setup | 如何保证比较可解释？ | 数据、基线、模型、预算、失败处理、统计协议 |
| 6. Results and Analysis | 哪些问题改善、哪些没有，原因是什么？ | 主结果、K 消融、提示控制、来源与失败分析 |
| 7. Discussion and Limitations | 方法在哪些条件下可能失效？ | 表征损失、候选偏置、时序问题、负向证据、跨域泛化 |
| 8. Conclusion | 已经验证了什么？ | 依据正式实验收束设计结论，说明适用范围 |
| Appendix | 如何复现和审计？ | 完整提示、配置、轨迹示例、运行记录、扩展方案 |

方法与实验分析应占正文主要篇幅。Gateway 适配、凭据轮换、断点续跑等工程细节放入复现附录；只有当它们影响延迟或失败率解释时才进入正文。

## 4. Introduction：建议的论证顺序

### 4.1 从任务需求出发

智能体需要回答的历史问题不仅是“用户说过什么”，还包括“某个界面有哪些字段”“某次操作前后发生了什么”“在这个定制环境里应如何执行流程”。这些信息分布在网页状态、动作、截图和跨步骤依赖中。

LongMemEval-V2 提供了这一问题的评估场景。本文研究如何使用其中的轨迹记忆，不声称构建了该基准。

### 4.2 提出三个具体瓶颈

- **搜索负担：** 整个轨迹库的信息量大，Agent 的自由探索可能产生重复检查、较多工具输出和长尾延迟。
- **相关性与证据之间的差距：** 与问题相似的任务目标不一定对应相同页面或控件；任务要求和尝试动作也不能证明执行结果。
- **错误前提识别：** “没有检索到”无法证明“不存在”。静态缺失需要有范围的完整观察，动态与流程问题需要动作和结果之间的对应关系。

### 4.3 引出方法假设

语义候选可能减少初始搜索的不确定性；原始证据核查保留事实判断所需的细节；全库扩展则保留发现候选外证据的机会。

这里的“减少成本”和“改善回答”均为待检验假设。保留全库搜索权限并不保证 Agent 一定会找到所有相关证据。

### 4.4 主动交代创新边界

论文贡献落在**如何将轨迹级语义导航接入工具驱动检索，以及如何评估这种连接的收益与代价**。单独的 cosine Top-K 是成熟组件；应通过清楚的流程设计、受控实验和可复核分析建立论文价值。

## 5. Related Work：建议组织方式

| 方向 | 应讨论的区别 |
|---|---|
| 长期智能体记忆与 LongMemEval-V2 | 本文关注网页交互轨迹中的环境知识，使用既有评测协议 |
| 文本 RAG 与轨迹切片检索 | 直接检索 Reader 输入片段，与先检索导航候选再由 Agent 核查，具有不同的信息流 |
| AgentRunbook-R / AgentRunbook-C | 交代继承的存储、工具、输出和 Reader 机制，重点解释新增的语义候选入口 |
| 多模态记忆与证据组织 | 当前向量索引使用文本；截图参与核查和 Reader 阅读，尚未建立视觉向量召回 |

可直接引用的基准入口为仓库 [README](README.md) 中的 [LongMemEval-V2 论文](https://arxiv.org/abs/2605.12493)。其余相关工作在定稿时核对原论文和书目信息，避免将本仓库的工程分支描述成独立已发表方法。

## 6. Problem Formulation

### 6.1 输入与输出

对一个问题，给定其允许访问的历史轨迹集合：

$$
\mathcal{H}_q=\{\tau_1,\ldots,\tau_N\}.
$$

每条轨迹包含任务目标、起始 URL、执行结果、动作序列，以及按记录顺序排列的状态：

$$
\tau_i=(g_i,u_i,r_i,A_i,S_i),\qquad
S_i=(s_{i,0},\ldots,s_{i,T_i-1}).
$$

状态包含 URL、AXTree 文本、截图及记录的动作/思考等字段。这里的记录顺序不自动决定动作属于前一个还是后一个观察；动作方向是需要单独核对的数据约定。

输入问题为文本 \(q\)，可附带图片 \(v_q\)。检索模块返回说明文本 \(n_q\) 和状态区间集合：

$$
\mathcal{E}_q=\{(i_j,l_j,r_j)\}_{j=1}^{m},
\qquad
\sum_{j=1}^{m}(r_j-l_j+1)\leq 20.
$$

区间使用规范化 `states` 列表的零基、闭区间位置。上式对应主路径按 span 长度累计的预算；不能将 20 个状态与 10 条导航候选混为一谈。

Reader 接收问题、问题图片及展开后的记忆上下文：

$$
C_q=\operatorname{Render}(n_q,\mathcal{E}_q,\mathcal{H}_q),\qquad
\hat y_q=R(q,v_q,C_q).
$$

### 6.2 研究目标

在固定模型和运行预算下，同时考察完整题集上的回答质量与记忆查询成本：

$$
\operatorname{Accuracy}
=\frac{1}{|\mathcal Q|}\sum_{q\in\mathcal Q}\operatorname{Score}(\hat y_q,y_q).
$$

延迟使用官方 `memory_query_avg_seconds`，另报告 p50/p95 和端到端耗时；不得把 Reader 或 Judge 的耗时混称为记忆检索延迟。这里只定义评价目标，没有训练损失或已学习的最优策略。

## 7. Method：以 Semantic Top-10 为主的方法章节

### 7.1 总体架构

```mermaid
flowchart TD
    H["当前问题允许访问的轨迹库"] --> D["轨迹文档：目标、动作、状态节选"]
    D --> E["文本向量索引"]
    Q["问题文本"] --> QE["固定检索指令 + 问题编码"]
    E --> K["余弦相似度排序：Top-10"]
    QE --> K
    K --> A["检索 Agent：核查原始状态"]
    H --> A
    Q --> A
    V["可选的问题图片"] --> A
    A --> S["memory_markdown + trajectory_spans"]
    S --> C["校验来源并展开状态文本、截图"]
    H --> C
    C --> R["独立 Reader"]
    Q --> R
    V --> R
    R --> Y["回答、具体前提纠正或 UNKNOWN"]
```

图中轨迹库直接连向 Agent，表示完整 haystack 仍可访问。Top-10 的文档不是直接交给 Reader 的最终证据。

### 7.2 轨迹存储与检索文档

规范化存储保留 `trajectory.json` 和逐状态截图。主方法的语义索引文档包含：

| 部分 | 当前实现写入的内容 |
|---|---|
| 轨迹头部 | trajectory ID、goal、start URL、outcome、完整 action sequence |
| 状态条目 | state index、URL、action、thoughts、AXTree excerpt |
| 文档预算 | 每条最多 16,000 字符 |

令文档预算为 \(B_d=16000\)，头部长度为 \(h_i\)，状态数为 \(T_i\)，每个状态文本的节选预算近似为：

$$
b_i=\max\left(200,\left\lfloor
\frac{\max(B_d-h_i,0)}{\max(T_i,1)}
\right\rfloor\right).
$$

过长的 AXTree 文本保留头尾，并标记省略；拼接全部状态条目后，再对整个文档实施 16,000 字符截断。

这是一种确定性的文本构造过程，没有额外调用 LLM 生成轨迹摘要。它也不保证每个状态最终都有完整代表：头部、状态元信息和截断标记都会占空间，末尾状态可能被整体截断移除。论文应把这种信息损失作为设计权衡。

轨迹库另有 concise/full 导航摘要文件，供 Agent 浏览；它们与 embedding 文档是不同产物。

### 7.3 问题编码与 Top-10 导航

对轨迹文档 \(D_i\) 和问题分别编码并归一化：

$$
z_i=\operatorname{norm}(f_E(D_i)),\qquad
z_q=\operatorname{norm}(f_E(I\oplus q)).
$$

\(I\) 是固定检索指令。当前代码实际包装为：

```text
Instruct: Given a question about past agent trajectories, retrieve relevant memory entries that help answer it.
Query: <原始问题文本>
```

`raw_question_text` 指可变查询内容仅来自问题原文，并不表示 embedding 请求没有固定指令前缀。问题类别、参考答案、历史得分及图片提示不进入 semantic query；截图本身也不参与此阶段的向量编码。

相似度与候选为：

$$
s_i=z_i^\top z_q,\qquad
\mathcal C_{10}(q)=\operatorname{TopK}_{i\in\mathcal H_q}(s_i,\min(10,N)).
$$

实现采用稳定排序，同分时保留索引顺序。`retrieval_hints.json` 保存候选 ID、排名、分数、目标、起始页面等导航信息。分数仅表示检索相关性，不是答案可信度。

当前通过矩阵点积计算相似度，没有证据表明使用了近似最近邻索引。轨迹向量在 memory 实例内缓存，索引由查询路径按需构建；不能直接把所有文档 embedding 成本算作查询之前已经完成的离线成本。

### 7.4 Agent 核查与全库扩展

Agent 读取问题和候选后，使用 `inspect_trajectory.py` 定位具体轨迹、状态或短区间。核查重点包括：

- 问题指向的页面、控件、对象和工作流是否与来源一致；
- 比较问题的双方是否都存在对应证据；
- 动作是否只是被尝试，还是有结果状态支持；
- 当前观察能支持正常回答、具体前提纠正，还是只能说明证据不足。

当候选较弱、不完整或互相冲突时，Agent 可以检查 Top-10 外的轨迹。这个过程由模型根据指令决定，当前没有学习得到的扩展策略，也没有以校准概率为基础的自动停止阈值。

当 embedding 或预筛发生异常时，代码记录 `fallback_to_agent_only` 并继续使用完整轨迹库。需要区分这一回退与“Agent 检索全部失败后保留候选证据”：后者属于 evidence-first 扩展，主方法并不具备相同的候选恢复路径。

### 7.5 来源输出与 Reader 上下文

检索 Agent 输出结构为：

```json
{
  "memory_markdown": "与问题有关的分析、观察范围和限制",
  "trajectory_spans": [
    {
      "trajectory_id": "example_trajectory",
      "start_state_index": 3,
      "end_state_index": 5
    }
  ]
}
```

上例仅展示 schema。系统检查 JSON、跨度预算、轨迹可加载性和状态边界，再从源数据展开证据。当前主入口使用 `evidence_mode=both`，Reader 可获得所选状态的文本和截图。

当前 v2 renderer 将 Agent 的说明移到来源之后，并标为 `Unverified Retrieval-Agent Analysis`，提示原始观察优先。该标记有助于区分分析与来源，但不保证 Reader 不受错误分析影响，也不能假定历史运行均已使用这一新版呈现方式。

Reader 按固定评测协议输出：

| 证据情况 | 回答行为 |
|---|---|
| 足以支持答案 | 按要求生成 `\boxed{...}` |
| 足以证明问题存在具体错误前提 | 在答案中解释矛盾及实际情况 |
| 无法支持答案或前提纠正 | 输出 `\boxed{UNKNOWN}` |

主路径展开所选状态，不进行完整控件单元提取或自动动作端点补齐。20-state 预算之外，harness 还有 200,000-token 记忆上限；最终截断按上下文 item 前缀进行，可能丢失后续图片或来源，需要单独统计。

### 7.6 算法伪代码

```text
输入：问题 q、可选图片 v、当前 haystack H、固定运行预算
1. 在需要时为 H 构造或复用轨迹文档向量索引
2. 用固定检索指令包装 q，编码问题并计算相似度
3. 生成最多 10 条轨迹的导航提示；若预筛失败，记录错误并继续
4. 在配置的尝试次数与时限内运行检索 Agent
   - 核查候选的原始状态和图片
   - 必要时访问 H 中的其他轨迹
   - 输出说明与总跨度不超过 20 状态的来源区间
5. 校验并展开有效输出；若全部尝试无有效输出，则记忆为空
6. 应用统一的 harness 记忆预算
7. 独立 Reader 使用问题与记忆回答，由固定评测器评分
```

这是运行流程的概括。完整尝试策略、有效输出的判定及失败状态应以运行版本和 manifest 为准。

## 8. Experimental Setup

### 8.1 数据集与分组

主实验采用 **LongMemEval-V2 Small，共 451 题**，Enterprise 为 211 题，Web 为 240 题。

| 类别 | Enterprise | Web | 合计 |
|---|---:|---:|---:|
| static | 74 | 60 | 134 |
| dynamic | 35 | 51 | 86 |
| procedure | 32 | 42 | 74 |
| gotchas | 14 | 15 | 29 |
| static-abs | 24 | 31 | 55 |
| dynamic-abs | 20 | 21 | 41 |
| procedure-abs | 12 | 20 | 32 |
| **全部** | **211** | **240** | **451** |

五种记忆能力与上表七个统计类别是不同层次：premise awareness 在 static/dynamic/procedure 的 `-abs` 子类中体现。`-abs` 要求识别具体错误前提，通用 UNKNOWN 按当前规则不能得分。

答案形式可补充报告 Multiple-choice、Short answer、Free-form。按 evaluator 定义的 Free-form 为 156 题，而 `abs + gotchas` 为 157 题，不应混用分母。

本地题集已被用于探索，正式论文需要说明这一事实。条件允许时增加未用于调整规则的验证集或 Medium tier，以检验泛化；不能把后续全量重跑称为未见测试集。

### 8.2 主方法的当前配置

以下为 `run_navigation_mode_foreground.sh` 的当前默认设置，不是对历史运行实际参数的追认。

| 项目 | 配置 |
|---|---|
| 主方法入口 | `agentrunbook_c_v2`，`semantic_top10`，`agent_spans` |
| Retrieval Agent | `gpt-5.4-mini`，reasoning effort 为 `xhigh` |
| Reader | `userprofile_reader_2`；仓库说明其为 Qwen3.5-9B 的部署别名 |
| Embedding | `userprofile_gotchas`；需另记录实际服务模型版本 |
| Judge | `gpt-5.2`，reasoning effort 为 `medium` |
| Trajectory Top-K / 文档长度 / batch | 10 / 16,000 字符 / 8 |
| Reader 采样 | temperature 0.6，top-p 0.95，top-k 20，thinking 开启 |
| Reader completion / memory 上限 | 20,000 / 200,000 tokens |
| 证据状态预算 / 工具输出上限 | 20 状态 / 24,000 字符 |
| Agent context compaction | soft 500,000 字符，hard 750,000 字符 |
| 检索时限 / 总尝试数 / HTTP retries | 默认每次 1,800 秒 / 1 次 / 每请求 2 次重试 |
| 并发 | prompt workers 8，Reader workers 4 |

服务别名、字符预算、harness 估算 token 数和服务实际 usage 应分别记录。当前 harness 按每张图片 2,000 tokens 估算记忆预算；这不等于 Reader 服务对图片的实际计费或容量计算。

主方法可通过以下命令分别运行；本文档仅给出复现入口：

```bash
DOMAIN=enterprise NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=agent_spans \
  bash run_navigation_mode_foreground.sh
DOMAIN=web NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=agent_spans \
  bash run_navigation_mode_foreground.sh
```

### 8.3 基线设计

| 基线 | 用途 | 需要控制的条件 |
|---|---|---|
| No retrieval | 衡量不提供历史记忆时的表现 | 同 Reader、问题与评测协议 |
| RAG query-to-slice / slice+notes | 对比直接片段检索 | 同 Reader，报告各自索引与查询成本 |
| AgentRunbook-R | 对比另一类已实现的记忆检索流程 | 遵循其方法配置，按系统比较解释 |
| 官方 AgentRunbook-C | 对照上游方法 | 固定其 runtime、版本和协议 |
| 当前 v2 `agent_only` | 测量加入 semantic 导航的系统变化 | 同 v2 runtime、模型、预算及运行策略 |
| **当前 v2 `semantic_top10`** | 本文主方法 | 冻结实现与全部配置 |

当前 v2 运行 OpenAI Agents SDK 的 Chat Completions 路径；官方运行通道使用独立的 Codex CLI。两者不能仅凭相同模型名称视作同一 runtime。官方方法比较与本地机制消融应分别解读。

### 8.4 指标与统计协议

1. **准确率：** 以全部 451 题的 `overall_full_set` 为主要指标，报告两域及七类结果。失败题不得从分母中移除。
2. **效率：** 报告记忆查询平均耗时、p50/p95、工具调用、检索输入/输出 tokens、Reader tokens、索引成本和端到端耗时。
3. **稳定性：** 分开统计预筛失败、最终检索失败、空 memory、Reader 空回复、UNKNOWN 和上下文截断。这些状态可以重叠，不能简单相加。
4. **官方质量—延迟指标：** 使用仓库脚本计算 LAFS gain，输入为准确率百分数及平均 memory query latency；不得从准确率单独推算 LAFS。
5. **统计比较：** 对同一题集做配对收益/退步统计，采用配对 bootstrap 或 McNemar 检验；共享 haystack 的题目应考虑相应分组依赖。报告预先固定的重复次数与波动，不挑选最佳种子。

原始完整运行、失败修复运行和按回答内容选择的重采样必须分别报告。调整并发、超时或重试时，应对对应比较组统一应用新配置。

## 9. 现有结果：可放入探索性分析的证据

### 9.1 Semantic Top-10 的历史结果

| 历史配置 | Enterprise | Web | Combined | 解释边界 |
|---|---:|---:|---:|---|
| 无预筛 clean baseline | 140/211，66.4% | 187/240，77.9% | 327/451，72.5% | 历史参考，仍需当前配置复现 |
| Semantic Top-18 | 143/211，67.8% | — | — | Enterprise Reader 与 baseline 不同 |
| Semantic Top-10 原始运行 | 144/211，68.2% | 183/240，76.2% | 327/451，72.5% | Combined 为两域原始值相加；Enterprise 用 Reader 3，Web 用 Reader 2 |
| Semantic Top-10 选择性修复后 | 146/211，69.2% | 186/240，77.5% | 332/451，73.6% | Enterprise 混合 Reader；Web 对 UNKNOWN 选择性重采样 |

来源：[Enterprise 初筛结果](enterprise_prefilter_results_0830.md)、[Top-10 结果与补跑记录](enterprise_prefilter_top10_results_0901.md)。

这些结果支持以下描述：

- 原始 Top-10 相比历史无预筛参考，Enterprise 多答对 4 题，Web 少答对 4 题，合计正确数相同。由于配置混杂，这不是对语义导航纯效果的因果估计。
- 原始 Enterprise Top-10 相比 Top-18 净多答对 1 题，同时存在 11 道变好、10 道变差，尚不能证明 K=10 稳定更优。
- `332/451` 是探索性修复结果。它包含额外 Reader 调用与部署差异，不能写成“单次实验提高到 73.6%”。

### 9.2 Top-10 的候选使用证据

历史 Enterprise Top-18 运行中，168 道具有成功 Retrieval attempt 的题目里：

| 最终来源位置 | 题数 |
|---|---:|
| 所有证据均位于 Top-10 | 126 |
| 使用 rank 11–18 | 12 |
| 使用 Top-18 外的轨迹 | 30 |

这说明最终使用的来源较多集中在排名前部，并且全库扩展确实被使用过。**126/168=75.0% 是成功检索题的最终来源覆盖统计，不是相对于 gold evidence 的 Recall@10。** 另有 43 道未成功检索的题不在这一分母中。

### 9.3 主要薄弱项

选择性修复后的 Semantic Top-10 在 evaluator-based Free-form 上为 **76/156=48.7%**，其中 Enterprise 为 **24/70=34.3%**。它可用于定位错误前提识别和 gotchas 的薄弱环节，不能替代受控分类结果。

历史 Web 原始 Top-10 出现 10 个 UNKNOWN，其中部分题在不改变 memory 的 Reader-only 重采样后答对。这提示检索、证据呈现和 Reader 行为应分开分析，不能把所有 UNKNOWN 都归为召回失败。

### 9.4 已实现扩展及其当前位置

| 扩展 | 相对主方法的变化 | 已有记录与论文安排 |
|---|---|---|
| Label-aware Top-10 | 用问题词法意图和轨迹结构信号软重排、增加候选多样性 | Enterprise 147/211；与修复后 semantic 的差异不是严格配对效果，作为扩展分析 |
| Evidence slicing | 在候选轨迹内对局部状态窗口再次 embedding 排序，仍作为 Agent hint | 合并结果 329/451；运行策略和补跑不同，未证明稳定增益 |
| Complete-units B | 固定 Top-10，直接打包完整控件/列头/局部事件，不运行 Agent，不搜索候选外 | 有实现，当前项目未见可核对的全量 B 结果；作为替代证据构造路线 |
| Evidence-first | 保留 semantic 和全库 Agent 搜索，加入原文单元、动作对齐、端点补齐与失败恢复 | 后续 Enterprise 记录为 132/211；有 25 个 Reader 空回复，实际部署/版本记录不足，不能作为 matched 效果结论 |
| Reader replay / sources_only | 固定已保存 Reader 输入来源，修复空回复或检验 Agent 分析的影响 | 属于诊断手段；现有本地验证不代表新增模型准确率 |

来源：[Label-aware](agentrunbook_c_label_aware_prefilter_0902.md)、[Slicing](evidence_slicing_results_0904.md)、[B](COMPLETE_EVIDENCE_B.md)、[Evidence-first 实现说明](EVIDENCE_FIRST_20260910.md)、[后续 Enterprise 复盘](ENTERPRISE_EVIDENCE_FIRST_REVIEW_20260911.md)、[Reader replay](READER_REPLAY_20260911.md)。

9 月 10 日 evidence-first 文档中的“尚无新准确率”是当时状态；应与 9 月 11 日的后续记录区分。后续复盘中，候选恢复路径有 45 题、其中 22 个 Reader 空回复；该分组按检索成败形成，不能与 Agent 成功路径直接做因果比较。

## 10. 正式实验与消融：优先验证主方法

### 10.1 研究问题

| 编号 | 研究问题 |
|---|---|
| RQ1 | 在同一 v2 runtime、Reader 和预算下，semantic 导航如何影响质量与成本？ |
| RQ2 | Top-K 如何改变来源覆盖、探索量、延迟及错误前提识别？ |
| RQ3 | Top-10 外的搜索带来多少有用证据，又增加多少成本？ |
| RQ4 | 收益来自语义候选本身，还是额外核查指令和上下文变化？ |
| RQ5 | 主要失分发生在候选定位、Agent 来源选择、Reader 理解还是运行失败？ |

### 10.2 建议的核心矩阵

| ID | 配置 | 检验内容 |
|---|---|---|
| M0 | 当前 v2 `agent_only` | 当前无预筛系统参考 |
| M1 | **当前 v2 Semantic Top-10** | 主方法系统结果 |
| M2 | Semantic Top-K，K=5/18/20 | K 敏感性；共享完整语义排名 |
| M3 | Top-10 内限制搜索的 Agent | 全库扩展的贡献；需要实际工具访问限制 |
| M4 | 与 M1 相同核查指令，但不提供候选 ID/排名 | 在指令受控时检验候选导航 |
| M5 | 与 M1 相同提示模板，提供固定种子的随机 Top-10 | 检验语义选择相对于少量候选的作用 |
| M6 | 固定 M1 最终来源，Reader 仅接收原始来源 | 检验 Agent 分析文本对读取的影响 |

M0/M1 可直接使用现有模式运行；其余组需要确认或补齐对应实验支持，不能将这张表当作已有结果。

**两项关键控制：**

- 目前 semantic 模式增加了候选文件相关 prompt 和 `PREFILTER_INSTRUCTION_SUFFIX`，其中包含更具体的核查规则；M1−M0 是系统变化。要归因于候选排序，需加入 M4/M5，并检查实际 prompt diff。
- 当前显式 `--c-v2-navigation-mode semantic_top10` 会将 K 固定为 10。做 K 消融时必须确认最终解析配置及保存的候选数，不能只覆盖旧 Top-K 参数便认定生效。

M3 必须约束 Agent 实际可访问的数据，而不能只在提示中要求它不要扩展。M6 需固定来源、图片、问题、Reader 采样与格式规则，避免同时重跑 Retrieval；文本长度变化也要报告。

### 10.3 成本与来源诊断

建议逐题保存并关联：

- 实际 semantic 候选 ID、顺序、分数及问题/轨迹内容 hash；
- 最终有效来源区间，以及来自 Top-10 外的状态或轨迹；
- 所有检索 attempts 的耗时、状态、工具调用和可用 token usage；
- Reader 实际输入、空回复原因、finish reason、截断标记；
- 运行模型版本、提示与源码版本、预算和重试策略。

将“成功题的来源覆盖率”和“全部问题的成功检索比例”同时报告。缺少独立证据标注时，不把模型自己选择的 spans 当作 gold recall。

### 10.4 建议的正文图表

| 图表 | 内容 |
|---|---|
| Figure 1 | 本文方法图，突出候选导航、全库访问和 Reader 原始来源 |
| Table 1 | 同协议主结果：两域准确率、Combined、查询平均延迟、p95、LAFS |
| Figure 2 | K 对准确率、查询成本及候选外证据使用的影响 |
| Table 2 | 提示控制、随机候选、搜索范围和 sources_only 消融 |
| Figure 3 | 七类问题的结果与失败分布 |
| Figure 4 | 真实案例：候选内成功、候选外补充、错误前提/来源错配 |

Figure 4 应使用真实可追溯的轨迹与最终输出，并同时展示成功和失败案例。案例分析可参考评分定位问题，但方法运行不得使用题号、gold 或历史得分进行路由。

## 11. Discussion and Limitations

1. **压缩会损失信息。** 16,000 字符文档可能遗漏长 AXTree 中部控件或后期状态；goal、outcome、thoughts 等又可能强化“任务相似但证据不同”的匹配。
2. **候选会影响探索。** Top-10 可能加快初始定位，也可能使 Agent 过早接受相近来源。保留扩展权限仍需实测扩展行为。
3. **状态预算不等于上下文完整。** 20 个状态可以包含很长的文本和多张截图，仍可能超过服务容量或被 harness 截断。
4. **动作时序尚有数据约定风险。** 旧说明采用 outgoing 表述，已有来源审计发现 incoming 导出格式；主方法没有 evidence-first 的自动对齐与补齐，动态/流程题需单独检查。
5. **缺失判断需要限定范围。** 单个片段没有出现某字段，不能证明整个环境不存在它；局部动作链也不能否定完整工作流。
6. **Reader 与基础设施会改变最终分数。** 检索有来源不等于 Reader 能成功返回；空 memory、空回复和 UNKNOWN 是不同问题。
7. **泛化证据有限。** 当前探索主要基于 Small、固定模型和定制网页环境；规则在同一题集上调整过，需披露开发过程并补充外部验证。

## 12. 结论段落模板

本文在 AgentRunbook-C 的工具驱动轨迹检索流程上引入 Semantic Top-10 导航，将轨迹级相关性筛选与原始状态证据核查结合，并保留候选外搜索能力。通过同协议实验，我们观察到该设计在【数据范围】上的准确率变化为【结果】，平均记忆查询耗时变化为【结果】。消融分析表明【由实验支持的机制】，同时在【失败类别或条件】下仍存在局限。这些结果说明【有证据支持的适用条件与设计结论】。

在上述实验完成前，可写明实现结构和探索性观察；不得将占位内容替换为预期收益，或用离线验证结果推算准确率。

## 13. 写作与实现对照

| 论文内容 | 可核对的实现或记录 |
|---|---|
| Benchmark 定义、已有方法 | [README.md](README.md) |
| 当前模式、K 解析和 evidence_mode | [evaluation/run_eval.py](evaluation/run_eval.py) |
| 文档、embedding、候选、回退与 v2 Reader 呈现 | [memory_modules/agentrunbook_c_v2.py](memory_modules/agentrunbook_c_v2.py)：`_trajectory_prefilter_document`、`_embed_hybrid_texts`、`_hybrid_prefilter_query`、`_build_agent_memory_context` |
| 上游 AgentRunbook-C 的摘要、问题 payload 和工具 | [memory_modules/agentrunbook_c.py](memory_modules/agentrunbook_c.py) |
| 轨迹规范化存储 | [memory_modules/trajectory_store.py](memory_modules/trajectory_store.py) |
| 来源 schema、20-state 校验、原始状态展开 | [memory_modules/codex.py](memory_modules/codex.py) |
| 原始检索指令与检查工具 | [INSTRUCTION.md](memory_modules/assets/agentrunbook_c/INSTRUCTION.md)、[inspect_trajectory.py](memory_modules/assets/agentrunbook_c/scripts/inspect_trajectory.py) |
| 当前匹配运行配置 | [run_navigation_mode_foreground.sh](run_navigation_mode_foreground.sh) |
| Reader、记忆截断、统计与评测 | [evaluation/harness.py](evaluation/harness.py)、[evaluation/qa_eval_metrics.py](evaluation/qa_eval_metrics.py) |
| 官方 LAFS | [leaderboard/compute_lafs.py](leaderboard/compute_lafs.py) |
| 扩展方案的动作时序与恢复 | [memory_modules/evidence_first.py](memory_modules/evidence_first.py)、[memory_modules/action_timing.py](memory_modules/action_timing.py) |
| Reader 诊断与固定来源重读 | [evaluation/replay_reader.py](evaluation/replay_reader.py)、[evaluation/analyze_evidence_results.py](evaluation/analyze_evidence_results.py) |

既有 [ABLATION_PLAN_20260910.md](ABLATION_PLAN_20260910.md) 以 complete-units B 为主，并包含其他项目的补充实验；本文依照当前需求将 **Semantic Top-10 放回主体**。其他数据集、B 的完整性实验及更复杂的记忆方案仅在实际完成并能支持本文论点时纳入。
