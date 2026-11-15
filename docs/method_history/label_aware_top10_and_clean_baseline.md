# AgentRunbook-C v2：Label-aware Top-10 与 Clean Baseline 方法记录

> 本文记录当前两份已确认汇总结果所对应的方法与配置：
>
> - **Enterprise Small：Label-aware Top-10，147/211 = 69.7%**；
> - **Web Small：Clean baseline（无 trajectory prefilter），187/240 = 77.9%**。
>
> 两者不是同一检索配置。将它们相加得到的 `334/451 = 74.1%` 只是一项跨 domain 的**混合配置算术汇总**，不是一个方法在完整 Small 451 题上的正式 Combined 成绩。

---

## 1. 任务范围与结果口径

LongMemEval-V2 Small 共 451 题，由两个 domain 组成：

| Domain | 题数 |
|---|---:|
| Enterprise | 211 |
| Web | 240 |
| **Small 合计** | **451** |

本文中的两个结果分别是：

| Domain | 方法 | Correct | Accuracy | 汇总完成时间 |
|---|---|---:|---:|---|
| Enterprise | AgentRunbook-C v2 + Label-aware Top-10 | 147/211 | 69.668%（报告为 69.7%） | 2026-09-02 |
| Web | AgentRunbook-C v2 clean baseline，无 prefilter | 187/240 | 77.917%（报告为 77.9%） | 2026-08-29 |

这里的 accuracy 均按题目数进行 micro average：

```text
accuracy = correct questions / all questions
```

因此不能对两个 domain 的百分比直接取简单平均，必须先相加正确题数和总题数。

---

## 2. 共同的 AgentRunbook-C v2 主流程

两个结果都采用 `agentrunbook_c_v2`，共同的高层流程是：

```text
Question
  ↓
为当前问题创建独立 Retrieval workspace
  ↓
向 workspace 暴露规范化 trajectories/ 与 inspect_trajectory.py
  ↓
Retrieval Agent 使用 OpenAI Chat Completions 检索、检查原始轨迹状态
  ↓
Retrieval Agent 输出带 trajectory/state provenance 的 evidence spans
  ↓
系统从原始 trajectory states 展开 Reader memory context
  ↓
Reader 根据问题与 memory 生成最终 \boxed{...} 答案
  ↓
Judge（gpt-5.2）按 LongMemEval-V2 evaluator 评分
```

### 2.1 轨迹是最终可验证证据

每条规范化 trajectory 可以包含：

```text
id
start_url
goal
outcome
actions[]
states[].state_index
states[].url
states[].action
states[].thoughts
states[].text
states[].screenshot
```

其中检索排名、自动标签、trajectory goal、outcome 和 Agent 分析都不能自动视为答案事实。最终支持答案的内容应来自原始 state observation，以及必要时与之相邻的 action 和 next observation。

### 2.2 Retrieval 与 Reader 的职责分离

- **Retrieval Agent**：查找相关轨迹、检查原始 state、选择 evidence spans。
- **Reader**：读取问题和展开后的证据，生成 benchmark 要求的最终答案。
- **Judge**：独立评判最终答案，不参与检索或路由。

对于错误前提问题，Reader 应区分：

```text
SUPPORTED      证据支持问题前提，可以正常回答
CONTRADICTED   证据明确否定前提，需在 \boxed{} 内解释冲突及实际情况
INSUFFICIENT   证据既不能支持也不能否定，只输出 \boxed{UNKNOWN}
```

只输出 `\boxed{UNKNOWN}` 通常不能通过 `-abs` 类别的 premise-rejection 评分，因为它没有说明错误前提具体错在哪里。

### 2.3 完整 haystack 始终保留

无论是否启用 prefilter，fallback Retrieval Agent 都保留对完整 `trajectories/` 的访问。Top-K 只是优先导航，不是硬裁剪后的唯一证据集合。这一设计避免 embedding 召回失败直接变成不可恢复的答案失败。

---

## 3. Web Clean Baseline：无 trajectory prefilter

Web 的 `187/240` 对应 clean AgentRunbook-C v2 baseline。

### 3.1 方法

```text
Question
  ↓
Retrieval Agent 直接搜索完整 trajectories/
  ↓
使用 inspect_trajectory.py 检查相关 state/span
  ↓
Agent 输出 trajectory_spans
  ↓
Reader 读取原始证据并回答
```

该配置不构建 trajectory embedding index，不生成语义 Top-K，也不生成 label-aware `retrieval_hints.json`。因此：

- 不存在 `top_k` 参数；
- 不使用 `userprofile_gotchas` embedding 参与检索；
- 不使用标签 reranking；
- 不使用后续 evidence slicing；
- 不使用 Reader-facing deterministic evidence packet。

### 3.2 已确认配置

| 配置项 | 值 | 置信来源 |
|---|---|---|
| Dataset | LongMemEval-V2 Web Small，240 题 | aggregate/report |
| Method | `agentrunbook_c_v2` | experiment report |
| Trajectory prefilter | **关闭** | clean-baseline definition/report |
| Retrieval model | `gpt-5.4-mini` | experiment report |
| Retrieval reasoning effort | `xhigh` | experiment report |
| Reader | `userprofile_reader_2` | experiment report |
| Judge | `gpt-5.2` | experiment report |
| Evidence slicing | 关闭/不适用 | method definition |
| Reader evidence packet | 关闭/不适用 | method definition |

历史 run 的 timeout、outer attempts、HTTP retries、并发、Reader sampling 和 context-compaction 参数，应以该 run 自己的 `run_args.json` 与 `runtime_inputs/memory_config.json` 为准，不能由当前 launcher 的默认值倒推。

### 3.3 结果

```text
Correct:  187
Total:    240
Accuracy: 187 / 240 = 0.779166... = 77.917% ≈ 77.9%
UNKNOWN:  2
```

该结果是后续 Web Top-10 实验的 clean 对照。Semantic Top-10 的原始 Web 结果为 `183/240`，并未超过此 baseline。

---

## 4. Semantic Trajectory Prefilter

Label-aware Top-10 建立在 semantic trajectory prefilter 之上，因此先记录公共的语义预筛阶段。

### 4.1 整轨迹索引文档

系统为每条 trajectory 构建一个 embedding 文档，主要包括：

```text
Trajectory ID
Goal
Start URL
Outcome
Full action sequence
各 state 的 URL、action、thoughts 与 AXTree text
```

文档最大长度为 16,000 个 Python 字符。为了避免长轨迹前部完全挤占预算，每个 state 获得近似均分的字符额度；超长 state text 采用保留头尾的 middle truncation。

### 4.2 Query embedding

系统将问题文本包装为 embedding query：

```text
Instruct: <retrieval instruction>
Query: <question text>
```

然后计算 query embedding 与所有 trajectory embedding 的归一化点积。向量均归一化后，该值等价于 cosine similarity。

### 4.3 Semantic-only Top-K

若只启用 semantic prefilter，则按 semantic similarity 稳定降序选取 Top-K，并写入：

```text
<attempt>/sandbox/retrieval_hints.json
```

候选项包含 trajectory ID、相似度、goal、start URL、outcome 和 state count。Retrieval Agent 被明确告知：

1. shortlist 只用于 recall-oriented navigation；
2. 必须使用 `inspect_trajectory.py` 核验原始 state；
3. 候选弱、不完整或互相矛盾时，应搜索 Top-K 之外的完整 haystack。

---

## 5. Enterprise Label-aware Top-10

Enterprise 的 `147/211` 在 semantic score 上加入了由轨迹结构和问题文本推导的导航特征，并使用多样化 Top-10，而不是简单取语义相似度最高的十条轨迹。

### 5.1 数据泄漏边界

#### 离线 trajectory metadata 可以读取

Label-aware 索引只从规范化 trajectory 本身计算结构与启发式元数据，例如：

- URL host/path 对应的 UI surface；
- action operation；
- accessibility object ID；
- AXTree 中的对象和词项；
- 相邻 state 的 URL、文本与对象变化；
- action 到 next-state 的结构关系；
- screenshot 是否存在；
- state 完整性信号。

#### Runtime query intent 只允许读取

```text
question text + has_image
```

其中 `has_image` 只作为轻量结构信号，不能通过图片文件名提取隐式类别。

#### 明确禁止进入检索、切片或路由

- gold answer；
- answer-bearing annotation；
- question ID；
- `question_type`；
- category 或 evaluator 名称；
- 人工维护的 question→trajectory 映射；
- gold span；
- 历史得分或历史对错；
- 任何由答案反推的标签。

运行时 intent 会显式记录：

```json
{"source": "query_text_and_image_only"}
```

### 5.2 轨迹标签

标签分为两类。

#### 可直接重算的结构标签

- `static_fact`
- `existence_check`
- `dynamic_transition`
- `procedure_sequence`

#### 启发式导航标签

- `negative_evidence`
- `failure_gotcha`
- `no_effect`
- `precondition`
- `side_effect`

每个启发式 signal 应携带 rule、source、state positions 和 confidence，例如：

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

这些标签的作用是“建议去哪里检查”，不是“证明发生了什么”。即使标签显示 `no_effect`，Agent 仍必须检查 action 前后原始 observation 才能据此否定状态变化。

### 5.3 从问题文本推断 query intent

固定词法规则从问题文本推断：

- entity/UI terms；
- operations，例如 `save`、`edit`、`delete`、`search`；
- evidence kinds；
- premise-sensitive/negative/gotcha 倾向；
- comparison；
- 是否是静态比较；
- 是否显式询问 action effect 或状态变化。

这一阶段的重要原则是区分静态比较和动态效果：仅出现 `compare`、`difference`、`both`、`respectively` 等比较词，不能自动要求 dynamic transition；只有问题明确询问 “what happened”“result”“effect”“persist”“changed”等结果时，才应形成动态效果义务。

### 5.4 软融合评分

#### 普通问题

```text
final_score =
    0.70 × semantic_similarity
  + 0.15 × entity_or_surface_match
  + 0.10 × evidence_kind_match
  + 0.05 × operation_match
```

#### Premise-sensitive、negative 或 gotcha 问题

```text
final_score =
    0.55 × semantic_similarity
  + 0.15 × entity_or_surface_match
  + 0.20 × negative_or_gotcha_match
  + 0.10 × operation_match
```

各 label match 分数限制在 `[0, 1]`。标签不作为硬过滤条件；即使一条轨迹没有任何 negative/gotcha 标签，只要语义或实体匹配足够强，仍可进入候选集。

### 5.5 多样化 Top-10

简单按 final score 排序仍可能让十条候选高度同质，因此系统按问题类型从多个候选桶中选取。

#### 普通问题

```text
6 个 semantic candidates
最多 2 个 entity/operation candidates
最多 1 个 failure/partial candidate
最多 1 个新增 evidence-kind candidate
不足的名额按 final score 补满
```

#### Premise-sensitive/gotcha 问题

```text
4 个 semantic candidates
最多 2 个 negative/no-effect candidates
最多 2 个 failure/gotcha candidates
最多 1 个 normal-transition contrast
最多 1 个新增 evidence-kind candidate
不足的名额按 final score 补满
```

候选全程去重。完成桶式选择后，输出顺序仍按 final score 排列；同分按原 haystack 插入顺序稳定决胜。

该策略的目的不是直接判定问题前提真假，而是让 Top-10 同时覆盖：

- 最直接的语义命中；
- 匹配实体和操作的轨迹；
- 失败、无效果和负向观察；
- 能作为状态转换对照的正常轨迹；
- 不同 evidence kind，减少十条候选重复表达同一信息。

### 5.6 `retrieval_hints.json`

Label-aware 输出在 semantic hint 基础上增加：

```text
mode = label_aware
metadata_version
query_intent
semantic_score
label_score
final_score
selection_reasons
matched_labels
matched_terms
matched_operations
scopes
evidence_kinds
recommended_spans
```

文件内同时写入警告：labels 和 recommended spans 都是 deterministic retrieval hints，而不是事实或结论。

### 5.7 Fail-open 行为

Label-aware prefilter 不替代 Agent 的完整搜索能力：

1. 完整 `trajectories/` symlink 始终存在；
2. Agent 可以检查 Top-10 外轨迹；
3. metadata、embedding 或 reranking 任一阶段异常时，错误信息先脱敏；
4. 当前 attempt 随即进入 `fallback_to_agent_only`；
5. fallback 继续使用完整 haystack，而不是返回空答案；
6. 关闭 label-aware 后，semantic-only 排序保持可复现；
7. 关闭整个 prefilter 后，恢复 clean baseline 流程。

### 5.8 已确认配置

| 配置项 | 值 | 置信来源 |
|---|---|---|
| Dataset | LongMemEval-V2 Enterprise Small，211 题 | aggregate/report |
| Method | `agentrunbook_c_v2` | report/launcher |
| Trajectory prefilter | 开启 | report/launcher |
| Label-aware reranking | 开启 | report/launcher |
| Retrieval model | `gpt-5.4-mini` | formal experiment config |
| Retrieval reasoning effort | `xhigh` | formal experiment config |
| Embedding model | `userprofile_gotchas` | formal experiment config |
| Trajectory Top-K | 10 | formal experiment config |
| Max trajectory document | 16,000 chars | formal experiment config |
| Embedding batch size | 8 | formal experiment config |
| Max Retrieval tool output | 24,000 chars | formal experiment config |
| Reader | `userprofile_reader_2` | formal experiment config |
| Judge | `gpt-5.2` | formal experiment config |
| Evidence slicing | **关闭，不属于 0902 方法** | report/current switch default |
| Reader evidence packet | **关闭，不属于 0902 方法** | report/current switch default |

### 5.9 当前 launcher 中记录的其余参数

`run_label_aware_top10_foreground.sh` 当前还设置：

| 配置项 | 当前值 |
|---|---:|
| Prompt workers | 8 |
| Reader concurrent requests | 4 |
| Reader temperature | 0.6 |
| Reader top-p | 0.95 |
| Reader top-k | 20 |
| Reader thinking | enabled |
| Reader max completion tokens | 20,000 |
| Memory context max tokens | 200,000 |
| Judge reasoning effort | medium |
| Judge max completion tokens | 4,096 |
| Retrieval context soft chars | 500,000 |
| Retrieval context hard chars | 750,000 |
| Recent tool outputs retained | 4 |
| Context receipt chars | 1,200 |
| Reader/Judge timeout | 43,200 seconds |

当前 launcher 的默认 Retrieval 参数是：

```text
Retrieval timeout per outer attempt: 1800 seconds
Retrieval outer attempts:            1
HTTP retries per request:            2
```

**重要：这些是当前脚本默认值，不能自动认定为 2026-09-02 历史 run 的实际值。** 0902 run 的 timeout、attempt 和 retry 必须从它自己的 `run_args.json` 与 `runtime_inputs/memory_config.json` 核验后才能写进论文实验表。

### 5.10 Enterprise 结果

```text
Correct:  147
Total:    211
Accuracy: 147 / 211 = 0.696682... = 69.668% ≈ 69.7%
UNKNOWN:  13
Empty:    1
```

与文档中保存的 clean Enterprise baseline 对照：

```text
Clean baseline:       140/211 = 66.4%
Label-aware Top-10:   147/211 = 69.7%
Difference:            +7 questions, +3.3 percentage points
```

这个对比可作为当前结果描述，但若要把全部差值严格归因于 label-aware reranking，仍应核验两个 run 的全部参数和代码 revision，并进行 matched paired A/B。

---

## 6. 为什么 `147 + 187` 不是正式 Combined 方法成绩

### 6.1 正确的算术

```text
Enterprise correct + Web correct = 147 + 187 = 334
Enterprise total   + Web total   = 211 + 240 = 451
Combined arithmetic accuracy     = 334 / 451
                                 = 0.740576...
                                 = 74.0576%
                                 ≈ 74.1%
```

不能用 `(69.668% + 77.917%) / 2`，因为 Enterprise 和 Web 的题目数不同。

### 6.2 混合 aggregate 的分类算术

若仅将两份 aggregate 的计数相加，可得到以下诊断性分解：

| 口径 | Correct/Total | Accuracy |
|---|---:|---:|
| Overall | 334/451 | 74.1% |
| Non-abstention | 265/323 | 82.0% |
| Abstention | 69/128 | 53.9% |
| Static | 118/134 | 88.1% |
| Dynamic | 76/86 | 88.4% |
| Procedure | 60/74 | 81.1% |
| Gotchas | 11/29 | 37.9% |
| Static-abs | 35/55 | 63.6% |
| Dynamic-abs | 17/41 | 41.5% |
| Procedure-abs | 17/32 | 53.1% |

这些值可以用于观察不同类别的难度，但仍然继承“两个 domain 使用不同方法”的限制。

### 6.3 不可称为正式 Combined 的原因

Enterprise 使用：

```text
Label-aware semantic Top-10 → Retrieval Agent → Reader
```

Web 使用：

```text
No prefilter → full-haystack Retrieval Agent → Reader
```

所以 `334/451` 回答的是：

> 如果对 Enterprise 采用 Label-aware Top-10、对 Web 采用 clean baseline，两份既有结果的正确题数相加是多少？

它不回答：

> Label-aware Top-10 在完整 Small 451 题上的准确率是多少？

正式的完整方法分数必须在 Enterprise 和 Web 都使用同一套方法、同一配置、同一代码 revision 和预先确定的运行协议后计算。除非论文明确提出并在运行前固定了“按 domain 选择不同检索策略”的 router，而且该 router 不使用 benchmark 标签泄漏，否则不能把混合结果包装成一个统一方法。

论文中建议写作：

> The Enterprise label-aware Top-10 run achieved 147/211 (69.7%), while the independently evaluated Web clean baseline achieved 187/240 (77.9%). Their arithmetic sum is 334/451 (74.1%), but this is a mixed-configuration diagnostic rather than a matched full-benchmark result.

不建议写作：

> Our label-aware method achieves 74.1% on LongMemEval-V2 Small.

---

## 7. 与其他已记录分数的区分

### 7.1 Semantic Top-10 及选择性 Reader 重跑

已记录的 semantic-only Top-10 结果包括：

```text
Enterprise Top-10 original:                 144/211 = 68.2%
Enterprise after six selected Reader reruns:146/211 = 69.2%
Web Top-10 original:                        183/240 = 76.2%
Web after four UNKNOWN-selected reruns:      186/240 = 77.5%
```

对应的组合为：

```text
Enterprise repaired 146 + Web original 183 = 329/451 = 72.9%
Enterprise repaired 146 + Web repaired 186 = 332/451 = 73.6%
```

其中：

- Enterprise `146/211` 混用了 Reader 3 与六题 Reader 2；
- Web `186/240` 是根据首轮 `UNKNOWN` 状态选择四题再次采样；
- `332/451` 因而带有 selective rerun / best-of-two 偏差；
- 它们都不是本文 `147/211 + 187/240` 的同一对配置。

### 7.2 Evidence slicing 的 `329/451`

Evidence slicing 报告中的 `329/451 = 72.9%` 来自另一套实验流程：slice 只作为 Agent navigation hint，并未直接控制 Reader evidence，而且存在 52 个 unresolved Retrieval timeouts 及选择性补跑。它不能与本文的 `334/451` 当作同配置直接比较。

### 7.3 历史 `76.3%`

历史 `76.3%` 是旧 checkout/旧实验记录中的 **Enterprise-only 211 题结果**，不是 Small 451 题 Combined：

```text
Scope:       Enterprise Small only
Method:      older no-prefilter AgentRunbook-C v2 baseline
Retrieval:   vertex.claude-opus-4.8, medium
Reader:      userprofile_reader_3
Judge:       gpt-5.2
```

现有记录不足以证明这个 `76.3%` 精确等于“统一补跑所有 1200 秒超时题之后的无偏结果”。它涉及旧 resume/修复流程，但每题替换历史仍需从原 run 目录审计。因此不能将其与当前 `69.7%` 或混合 `74.1%` 直接作方法优劣结论。

### 7.4 历史 `84.3%`

旧记录中的：

```text
runs/cv2_notes_small_combined_20260810_103822.json
380/451 = 84.3%
```

来自另一 checkout/version 和历史 mixed/model-specific 实验。使用前必须核验：

- 两个 domain 是否采用完全相同方法；
- 是否包含 notes、oracle 信息或选择性替换；
- Reader/Retrieval 模型；
- 代码 revision；
- timeout 与 rerun 协议；
- 逐题结果如何合并。

在完成审计前，它不能作为当前方法的复现分数或 SOTA 结论。

---

## 8. Rerun、超时与结果替换规范

### 8.1 三类情况必须分开报告

#### 完整单次运行

按照预先固定的配置运行所有题目，不根据初次答案选择重采样。这是最适合作为主表结果的口径。

#### 基础设施恢复

例如请求未发出、服务端 500、Reader 空响应、进程中断。如果补跑是为了恢复缺失输出，应：

- 在运行前明确失败判定；
- 对所有满足规则的失败统一处理；
- 保存替换前结果；
- 报告补跑题数和原因；
- 不根据答案正确性决定是否替换。

#### 选择性答案重采样

例如只挑 `UNKNOWN` 或首轮答错的题再次运行，并保留更好的结果。这会引入 best-of-two 偏差，只能作为探索性分析，不能静默覆盖主结果。

### 8.2 Retrieval timeout

历史 Web Semantic Top-10 曾有六题耗尽 `1200 seconds × 3 outer attempts`。后续实验又使用过 `1800 seconds × 1 attempt` 等不同策略。两种设置不仅总预算不同，独立 outer attempt 还会重置 Agent 上下文和搜索路径，因此不能把它们当成等价配置。

论文中至少应报告：

```text
timeout per outer attempt
number of outer attempts
HTTP retries per request
prompt-build concurrency
最终无有效 Retrieval memory 的题数
是否以及如何补跑
```

### 8.3 推荐的正式结果策略

1. 在运行前冻结配置和代码 revision；
2. Enterprise 与 Web 使用同一方法；
3. 不依据首轮答案内容选择补跑；
4. 基础设施失败统一按预注册规则处理；
5. 同时保留 original 与 repaired 两套 aggregate；
6. 主文使用 original single-run 或预注册 repair 结果；
7. selected best-of-two 仅放在分析或附录中。

---

## 9. 历史 run 的权威 provenance 文件

不要只根据 Markdown 报告或当前 launcher 猜测历史配置。每个 run 应按以下层级审计。

### 9.1 `run_args.json`

位置：

```text
<run>/run_args.json
```

记录 evaluation CLI 参数，通常用于核验：

- domain/tier/method；
- output directory；
- prefilter、label-aware、slicing 和 packet 开关；
- Top-K、max chars、batch size；
- Reader sampling 与 token limits；
- concurrency；
- evaluator reasoning/token 参数；
- context compaction；
- question subset；
- resume 设置。

### 9.2 `runtime_inputs/memory_config.json`

位置：

```text
<run>/runtime_inputs/memory_config.json
```

这是 `run_eval.py` 保存的实际 memory runtime 配置，适合核验：

- Retrieval model 与 reasoning effort；
- Retrieval timeout、attempts、API retries；
- Chat Completions transport 相关参数；
- embedding model 和 prefilter 参数；
- label-aware/evidence-slicing/packet 是否真正启用；
- context limits；
- credential **环境变量名映射**。

报告中只能记录环境变量名或角色映射，绝不能复制 API key、App ID 或其他 credential value。

### 9.3 `aggregated_metrics.json`

位置：

```text
<run>/aggregated_metrics.json
```

用于读取总分和类别汇总。总体分数通常位于：

```text
data["overall"]["overall_full_set"]
data["overall"]["count_all_questions"]
```

该文件体积小，查找最高分或比较 run 时应优先扫描它，而不是递归解析所有 `per_question.jsonl`。

### 9.4 `per_question.jsonl`

位置：

```text
<run>/per_question.jsonl
```

用于逐题审计：

- question ID；
- final answer；
- judge score；
- category/evaluator（仅用于离线结果分析）；
- Reader 输出；
- memory context 或引用；
- timeout/error 状态。

其中 question ID、category、evaluator 和历史 score 可以用于离线分析，但不得回流到 runtime retrieval、slicing 或 routing。

### 9.5 Query trace

典型位置：

```text
<run>/query_traces/<question_id>/attempt_<n>/summary.json
<run>/query_traces/<question_id>/attempt_<n>/sandbox/retrieval_hints.json
<run>/query_traces/<question_id>/attempt_<n>/sandbox/memory_module_output.json
```

用于核验：

- 每题实际执行了几次 attempt；
- 每次 attempt 的开始、完成和失败原因；
- prefilter 是否成功或 fail-open；
- Top-10 候选、semantic/label/final score；
- Agent 是否搜索 shortlist 之外；
- Agent 最终选择了哪些 trajectory/state spans；
- timeout、空 memory 或 missing output 的具体来源。

### 9.6 建议保存的 run manifest

为避免后续再次依赖口头记忆，每个论文用 run 最好额外保存：

```text
git commit 或 source snapshot hash
questions/data revision
run_args.json
runtime_inputs/memory_config.json
aggregated_metrics.json
per_question.jsonl
原始运行日志
补跑规则与补跑前备份
最终合并脚本及其输入文件清单
```

---

## 10. 复现 Enterprise Label-aware Top-10 的方法入口

当前前台 launcher 为：

```bash
DOMAIN=enterprise bash run_label_aware_top10_foreground.sh
```

它：

- 在前台运行并输出实时日志；
- 不使用 `tmux`；
- 不使用 `nohup`；
- 静默加载 credential；
- 使用角色隔离的 Retrieval、Reader、Embedding 和 Judge 环境变量；
- 默认启用 trajectory prefilter 与 label-aware Top-10；
- 默认关闭 evidence slicing 和 Reader evidence packet。

如果要做新的正式复现，应先显式固定 timeout/attempt/retry，而不是依赖脚本未来可能改变的默认值。例如运行前记录：

```text
RETRIEVAL_TIMEOUT_SECONDS
RETRIEVAL_MAX_ATTEMPTS
RETRIEVAL_API_MAX_RETRIES
PROMPT_WORKERS
```

本文只记录方法，不自动启动任何本地或远端评测。

---

## 11. 严格 matched A/B 设计

若要回答“Label-aware reranking 是否优于 semantic-only 或 clean baseline”，应采用以下实验矩阵：

| 组别 | Prefilter | Reranking | Enterprise | Web |
|---|---|---|---:|---:|
| A | off | — | 211 | 240 |
| B | semantic Top-10 | semantic only | 211 | 240 |
| C | semantic Top-10 | label-aware | 211 | 240 |

除目标变量外全部固定：

```text
Retrieval model and reasoning effort
Reader model, sampling and thinking mode
Judge model and reasoning effort
embedding model
trajectory document construction
Top-K
timeout / outer attempts / HTTP retries
prompt and Reader concurrency
context compaction
code revision and dataset revision
credential-pool policy
```

报告内容至少包括：

- Overall 与两个 domain 的 correct/total；
- 七类 category；
- multiple-choice、short answer、free-form；
- `UNKNOWN`、empty response、Retrieval timeout；
- 平均/中位/p95 latency；
- Retrieval token 与 tool-call 数；
- 最终 evidence 是否来自 Top-10；
- paired question-level flips；
- 必要时置信区间或 paired significance test。

只有 C 在两个 domain 都按同一协议完成后，才能把其 `correct_enterprise + correct_web` 称为 Label-aware Top-10 的正式 Small Combined score。

---

## 12. 当前可以支持的论文表述

### 可以支持

1. Label-aware Top-10 使用问题文本与结构化 trajectory metadata，对语义候选进行软融合和多样化，而不是把标签当作答案。
2. 完整 haystack 始终可访问，prefilter 失败时 fail-open 到 Retrieval Agent。
3. Enterprise 运行得到 `147/211 = 69.7%`。
4. Web clean baseline 得到 `187/240 = 77.9%`。
5. 两份结果算术相加为 `334/451 = 74.1%`，但这是 mixed configuration。
6. 既有实验表明 relevant trajectory retrieval 不等于 evidence sufficiency；只把 precise slices 当 Agent hints 并未稳定改善最终结果。
7. Static absence、dynamic contradiction 和 procedure contradiction 需要不同证据结构：完整静态范围、before/action/after、连续步骤链。

### 当前不能支持

1. “Label-aware Top-10 在完整 Small 上达到 74.1%。”
2. “74.1% 是正式 SOTA。”
3. “147 vs 146 证明 label-aware 有统计显著提升。”
4. “选择性 Reader 重跑后的 332/451 是无偏单次运行结果。”
5. “历史 76.3% 是当前 451 题方法结果。”
6. “历史 84.3% 已与当前代码和方法严格匹配。”
7. “Evidence packet v2 已在完整 benchmark 上带来提升。”

---

## 13. 一句话方法摘要

> AgentRunbook-C v2 Label-aware Top-10 首先对规范化 coding-agent trajectories 建立整轨迹语义索引，再仅依据 question text（及是否含图）推断 entity、operation 与 evidence-kind intent，将 semantic similarity 与可重算的结构/启发式导航标签进行软融合，并通过多样化配额选择十条 recall-oriented hints；Retrieval Agent 仍须从完整 trajectory haystack 中核验原始 states 并输出有 provenance 的 evidence spans，最终由独立 Reader 和 Judge 完成回答与评分。

---

## 14. 关联实现与实验记录

- Label-aware 实现：`memory_modules/agentrunbook_c_v2.py`
- 当前前台 launcher：`run_label_aware_top10_foreground.sh`
- Label-aware 设计与 0902 Enterprise 结果：`agentrunbook_c_label_aware_prefilter_0902.md`
- Semantic Top-10 与 Web clean baseline：`enterprise_prefilter_top10_results_0901.md`
- Enterprise clean baseline 与 Top-18：`enterprise_prefilter_results_0830.md`
- Evidence slicing 结果与局限：`evidence_slicing_results_0904.md`
- Run 配置保存逻辑：`evaluation/run_eval.py`
- Aggregate/run-args 保存逻辑：`evaluation/harness.py`
