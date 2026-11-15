# MemEval A3 改进实测记录（2026-09-10）

**本轮没有验证出可以替换 A3 的改进。建议保留 A3。** 在 conda `MABench` 中完成了 A7 的 100 题配对测试、A8 的 25 题配对筛选，以及 A6 引用接口诊断；修复了一处会把有效引用误判为无效的实现问题。全部完成的正式配对测试均无回答失败或 Judge 评分失败。

这次测的是 **LoCoMo 上固定检索结果的 Reader 对照**。历史 A3 的全量 F1 62.3742 是另外一次、另外一组检索结果上的成绩，不能与下面的小样本分数直接相减。本轮没有重新完成 1,986 题端到端评测，也不能据此宣称新的 SOTA。

| 测试 | 题数 / 会话数 | 同轮 A3 宏平均 F1 | 候选宏平均 F1 | 差值（pp） | 同轮 A3 Judge → 候选 Judge | 结论 |
|---|---:|---:|---:|---:|---:|---|
| A7：只改最终答案表达规则 | 100 / 10 | 61.0507 | 58.6632 | −2.3875 | 78.6667 → 77.6667 | 未显示整体提升，不采用 |
| A8：完整来源草稿 + 完整来源复核 | 25 / 10 | 52.0430 | 23.7325 | −28.3106 | 70.6667 → 69.3333 | 未通过预设筛选门槛，停止扩大 |

F1 主指标为**失败记零的会话宏平均**：先对每个会话的题目取平均，再对 10 个会话等权平均。Judge 为仓库现有 Relevance、Completeness、Accuracy 三维的逐题均值。仓库会对空参考答案且正确拒答的题目直接判分，因此“所有题目均完成 Judge 评分”不等于每题都调用了 GPT-5.2。

对应的逐题微平均 F1：A7 对照为 **59.5175 → 58.1004**；A8 对照为 **53.1523 → 23.2846**。类别、会话、失败率、成本和延迟的完整数据保存在各测试目录的 `paired_audit.json`。

对会话平均差做 50,000 次配对 bootstrap，A7 宏平均差的描述性 95% 区间为 **[−9.9677, +4.7763] pp**，包含零；不能断言 A7 在总体上显著更差，更不能声称有可靠提升。A8 为 **[−43.1830, −15.4782] pp**，但它仍只是 25 题筛选结果。这里只有 10 个会话簇；区间没有估计不同模型执行轮次的随机波动，也没有提供未见会话上的泛化证据。

**固定设置与对照范围。** Python 为 `/opt/anaconda3/envs/MABench/bin/python`（3.10.16）；执行配置为 `published_concurrent`。Reader 请求 `gpt-4.1-mini`，保存的 275 次正式测试 Reader 响应均报告 `gpt-4.1-mini-2025-04-14`；Judge 请求 `gpt-5.2`。Reader temperature 为 0.1，每次输出上限 500 tokens，Reader / Judge 并发均为 10，HTTP timeout 为 90 秒、SDK max retries 为 1，两组设置相同。网关为 `https://aigc.sankuai.com/v1/openai/native`。

最初尝试 A3 / A6 共享新抽取结果的端到端对照，但批量 embedding 长时间无进展，未能完成。随后改为以下可审计的固定检索回放：

1. 从历史 A5 全量结果读取记录的 seed session IDs 和邻接扩展后的 session IDs。该运行使用与 A3 相同的 RRF、五个 seed、半径 1 导航配置；它**不是历史 A3 那次执行的实际 shortlist**。
2. 对全部 1,986 题验证数据 SHA-256、导航配置、邻接集合，以及重建的历史 A5 evidence SHA-256。全部通过。回放文件仅导出问题身份、来源 ID 与哈希，不携带历史回答或分数。
3. 回答时从原始 LoCoMo 数据重新构建 **A3 text-v1** 证据，按原会话顺序排列，不采用 A5 的附件元数据或 Reader 提示。
4. 每个候选与其新跑的 A3 对照共享来源；100 / 100 和 25 / 25 个问题的完整 A3 evidence hash、memory hash 分别一致。按会话固定种子打乱两组执行顺序。

因此可以比较固定来源上的 Reader 行为，但不能把结果解释成重新抽取、embedding、检索全部重跑后的系统成绩。回放构建器见 [build_propmem_reader_replay.py](scripts/build_propmem_reader_replay.py)，来源记录见 [verified_navigation_replay.json](data/a3_improvement_20260910/verified_navigation_replay.json)。

**A7 改了什么。** 保留 A3 的证据、推理规则、拒答规则和日期规则，只替换“给出直接答案、不要解释”这一条，要求尽量使用完整而简短的名词短语或列表，保留来源术语与必要限定，列举问题包含范围内全部项目。每题仍只有一次 Reader 调用，不读取 gold、类别或 Judge 反馈。

100 题在评分前固定，每个类别 20 题，排除了原 25 题 smoke，覆盖 10 个会话。A7 有 28 胜、50 平、22 负，但收益幅度不足以抵消损失。下表类别名称沿用当前仓库映射，并附类别 ID 以免歧义：

| 类别（ID） | N | A3 F1 | A7 F1 | 差值（pp） |
|---|---:|---:|---:|---:|
| Factual（1） | 20 | 42.5131 | 29.1952 | −13.3179 |
| Temporal（2） | 20 | 67.4722 | 60.9670 | −6.5052 |
| Inferential（3） | 20 | 52.0082 | 51.4137 | −0.5945 |
| Multi-hop（4） | 20 | 50.5941 | 58.9263 | +8.3322 |
| Adversarial（5） | 20 | 85.0000 | 90.0000 | +5.0000 |

Judge 三维分别为 **93 / 68 / 75 → 93 / 67 / 73**。类别有局部增益，但不能事后按 gold 类别选择 A3 或 A7 来报告“融合提升”。

**A6 的引用故障与修复。** 未完成的原始 A6 smoke 中，前 5 题最终都成为 `None`；其中 4 题出现无效引用计数，不能把这次不完整运行当成 A6 的正式负结果。随后两题无 embedding 诊断捕获了具体原因：模型输出 `session_17 dia_id=D17:23`，原校验器只接受单独的 `session_17` 或 `D17:23`，把有效组合引用误删。

现在只对真实存在的来源坐标生成别名，组合引用必须同时满足“session 存在、turn 存在、turn 属于该 session”。修复同时覆盖复核成功与复核失败后回退草稿两个分支。不存在的 turn、把一个真实 turn 配给另一个真实 session 等情况仍被拒绝；没有关闭来源校验。改动位于 [propmem.py](src/agents_memory/propmem.py) 的 `_source_citation_aliases` 和 A6 引用解析路径，A3 默认回答逻辑不变。测试保留了实际触发格式的回归用例。

**A8 为什么仍失败。** A8 是单独命名的 Reader 实验：沿用 A6 的草稿 / 复核提示和校验，修复引用格式，同时让两次调用均读取完整 A3 来源。它去掉了 A6 的 BM25+dense turn focus，不应写成“原版 A6 已完成测试”。25 题每类别 5 题；运行前已保存 [筛选协议](data/a3_improvement_20260910/a8_protocol.json)，要求宏平均 F1 至少提升 1 pp、Judge 下降不超过 1 pp、没有调用失败、来源哈希一致。

这组回答的平均词数由 A3 的 **6.88** 增至 **27.00**。程序最终拼接 `verified_claims[].text`，而模型常把证据性句子写进 claims：例如金标准 `The dog park`，A3 返回同一短语，A8 返回三段描述狗公园的原话，F1 从 1 降至 0.0968。时间题还会输出“昨天做瑜伽”及来源时间戳，丢掉已经需要给出的绝对日期。另有拒答行为变化，因此问题不只是词数。

为区分输出组装与模型回答，做了一次**离线解码诊断**：仅在没有无效引用、所有 claim 有效且未拒答时，改用同一复核响应已有的 `answer` 字段。21 / 25 个输出发生变化，宏平均 F1 恢复至 **37.7363**，仍低于 A3 的 **52.0430**。这没有新增模型调用，也没有对新输出重新跑 Judge，不能作为另一个完整候选成绩。见 [诊断记录](data/a3_improvement_20260910/a8_smoke25/verified_answer_decoder_diagnostic.json)。

A8 正式筛选有 2 胜、7 平、16 负；没有回答失败或复核调用失败，仍出现 1 次无效引用计数。已选好、同时排除 smoke25 和 A7 validation100 的 [后续 100 题](data/a3_improvement_20260910/a8_confirmation100_manifest.json) 因筛选失败而**未运行**。

**质量与成本一起看。** 下列 tokens 只计 Reader，便于比较；不包含 Judge、embedding、启动 probe 或没有返回 usage 的失败请求。API 报价及网关实际结算价格未核实，因此不换算金额。

| 对照 | Reader 调用数 | Reader tokens | 平均回答耗时（秒） |
|---|---:|---:|---:|
| A7 组的 A3 | 100 | 1,162,303 | 3.99 |
| A7 | 100 | 1,170,055 | 4.25 |
| A8 组的 A3 | 25 | 294,369 | 3.65 |
| A8 | 50 | 600,202 | 8.50 |

A7 没有节约总 Reader tokens；A8 使用 **2.04 倍 tokens**、平均回答耗时约 **2.33 倍**，也没有换来质量收益。

**还有哪些提升空间有证据值得研究。** 额外完成了不进入模型输入的标注来源覆盖审计。在全部数据中，1,529 个可精确解析支持标注的可回答问题里，1,312 个完整覆盖、140 个部分覆盖、77 个未覆盖任何标注支持，即 **14.19%** 仍有标注支持缺口。另有 4 题无支持标注、9 题标注不能按原始 turn ID 精确匹配，单列而不猜测修正；444 题按空参考答案归为不可回答。

在本轮 A3 的 100 题中，完整覆盖标注支持的 58 题微平均 F1 为 **58.92**，部分覆盖的 14 题为 **37.48**，完全未覆盖的 6 题为 **28.29**。这些分组说明补齐来源和改善证据读取都值得研究；标注不一定穷尽所有可用证据，不能将其解释为准确率上限。完整记录及脚本见 [evidence_coverage.json](data/a3_improvement_20260910/evidence_coverage.json)、[analyze_propmem_evidence_coverage.py](scripts/analyze_propmem_evidence_coverage.py)。

下一轮优先做一个明确的检索消融：固定抽取缓存、Reader 和 token 预算，比较 A3 的五个 seed 与按问题子目标补召回的 seed；补召回只能读取问题和记忆，不能读取 gold evidence。再加等 token 的非邻接来源对照，区分“覆盖到必要证据”与“输入更长”的收益。这个方向目前是建议，**本轮未证明它会提升**。整体论文的主 / 补实验安排仍见 [LongMemEval-V2 消融方案](../LongMemEval-V2-upstream-gateway/ABLATION_PLAN_20260910.md)。

**运行记录与复现。** 已完成结果、未完成诊断都保留，未拼接选择性重试结果：

| 目录（均在 `data/a3_improvement_20260910/` 下） | 状态 | 用途 |
|---|---|---|
| `smoke25/` | 中断，每组仅 5 / 25 题 | 原 A3 / A6 共享新抽取测试；批量 embedding 阻塞，不作完整成绩 |
| `a6_citation_diagnostic2/` | 中断，尚无回答 | raw-turn embedding 阻塞 |
| `a7_functional2/` | 完成，2 题 | 接口连通性检查，不用于准确率结论 |
| `a6_full_citation_diagnostic2/` | 完成，2 题，无 Judge | 修复前的原始组合引用证据；完整来源诊断，不等同原 A6 |
| `reader_validation100/` | 完成，每组 100 题 | A3 / A7 正式配对验证 |
| `a8_smoke25/` | 完成，每组 25 题 | A3 / A8 筛选及离线组装诊断 |

完成的配对目录中包含逐题结果、`comparison_summary.json`、`paired_audit.json`、manifest、分阶段 usage，以及 `reader_traces/*.json.gz` 和关键运行代码快照。引用诊断不运行 Judge，不能把它结果里的默认零值当作 Judge 实测。追踪文件保存请求正文与响应，不保存 HTTP 认证头或密钥。

在 MemEval 目录运行以下命令即可新建一次 A7 对照；输出目录必须使用新名字。脚本默认使用 MABench 与已有的 `LongMemEval-V2_old/keys_pool/set_keys.sh` 凭据引导，可用 `PROPMEM_PYTHON` / `KEYS_FILE` 指定其他位置。

```bash
bash scripts/run_propmem_a3_comparison_foreground.sh \
  --data-file data/a3_improvement_20260910/validation100.json \
  --replay-navigation data/a3_improvement_20260910/verified_navigation_replay.json \
  --compare-with a7_a3_concise_complete \
  --output-dir data/a3_improvement_20260910/reader_validation100_rerun \
  --memory-cache data/a3_improvement_20260910/memory_cache
```

A8 的对应参数为 `--data-file data/locomo_a5_smoke_25.json`、`--compare-with a8_a3_full_draft_verify` 和新的输出目录。A7 / A8 注册在独立实验模块，通过配对 runner 使用，不是默认生产配置。`--resume` 要求代码、数据和配置哈希相同；本轮已保存旧代码快照，修复后的源码不会静默续跑修复前的实验。

离线重算置信区间和分组结果：

```bash
/opt/anaconda3/envs/MABench/bin/python scripts/analyze_propmem_paired.py \
  data/a3_improvement_20260910/reader_validation100 \
  --candidate a7_a3_concise_complete
```

本轮相关检查 **65 passed**：包括来源与问题身份保持、失败记零、会话宏平均 bootstrap 的等权性、拒绝把中断实验当成完整结果、A7 仅修改指定规则、组合引用真实归属检查及复核失败回退。测试命令：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONNOUSERSITE=1 PYTHONPATH=src \
  /opt/anaconda3/envs/MABench/bin/python -m pytest \
  tests/test_propmem_retrieval.py tests/test_propmem_paired_benchmark.py \
  tests/test_propmem_paired_analysis.py tests/test_propmem_profiles.py \
  tests/test_propmem_probe.py -q
```

关闭 pytest 第三方插件自动加载，是为避免 MABench 中无关插件在沙箱内绑定 socket 的问题。相关 shell launcher 语法检查通过；1,986 题的来源回放重建校验通过。所有本轮启动的模型评测进程已结束或明确中断。
