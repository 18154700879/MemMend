# Enterprise v11 完整结果

v11 在固定 80 题上从有效 v9 的 **39/80 提升到 43/80**，增加 4 题、没有回退。4 道变化题的新旧答案各做一次独立复评，全部与初次评分一致。另行核查原始来源后，其中 **3 道新增正确答案证据充分**；第 4 道虽然两次 Judge 均通过，但来源不足以证明其前提否定。

| 范围 | 有效 v9 | v11 组合候选 | 净变化 |
| --- | ---: | ---: | ---: |
| 全部固定 80 题 | 39/80（48.75%） | 43/80（53.75%） | +4 |
| 全部 Enterprise 拒答类 | 20/56 | 24/56 | +4 |
| 普通对照 | 19/24 | 19/24 | 0 |

这次没有只挑先前的 24 道开发题。全部 56 道拒答类和 24 道普通对照都保留在分母中。初始源实验为 38/80；本轮以有效 v9 的 39/80 比较，不重复计算 v9 已取得的一题。此前试验 v10 为 38/80，失败结果完整保留。

## 有效改动

统一的文本规则保护已有完整解释、布尔和选择题答案，只允许短裸值补充明确前提说明。同时对有效 v9 的全部 12 道 UNKNOWN 做来源预检：5 道无来源直接保留，其余 7 道各请求一次 Reader，要求把错误假设与实际保存状态写在最终答案框内。

最终组合顺序在请求前已冻结：有效 v11 恢复答案优先，其次为通过范围规则的 v10 候选，最后保留有效 v9。新消息不含原答、历史评分、gold 或逐题来源审计。范围规则不含题号，也不以评分决定选哪条答案。

共 5 条最终改答，4 条初次评分改善，另 1 条新旧均错；普通对照全部保留。程序没有将原始结果文件覆盖为候选答案。

## 改善与证据边界

| 题目 | 改善内容 | 两次评分 | 原始来源核查 |
| --- | --- | --- | --- |
| `bf4f8b37` | UNKNOWN → 没有 1TB 选项；250/500GB 中 $300 加价对应 500GB | 均改善 | 完整规格与 SSD 选项组支持 |
| `329742b1` | UNKNOWN → 不存在所称第五个按钮，当前字段右侧为 lookup 按钮 | 均改善 | 匹配 IP-Router-3 的完整字段状态支持 |
| `57cd3560` | Description → Mark Duplicate 弹窗中没有题目要求的额外字段 | 均改善 | 完整弹窗支持，Description 属于背景表单 |
| `9b34f55b` | UNKNOWN → 任务清单没有列出中间记录 request number 的步骤 | 均改善 | 只能证明清单未列，缺完整协议和中间执行状态，不能证明步骤不存在 |

`7351cbcc` 的改答仍然错误：另一条任务和没有 Investment 专名的菜单，不能否定通用 Reports 入口的用途。原分及改答错分都保留。来源核查只记录结论，没有据此挑选高分答案或重算一个新实验。

因此可报告“计分净增 4 题，其中 3 道收益有充分来源支持”。不能将 4 道都声称为可靠的证据推理修复，也不能把扣除有争议项的算术值冒充另一次实际运行成绩。此集合已经用于开发，独立复评是所选变化题的评分稳定性核查，并非未见测试集或全部 80 题的新评分。

## 验证与成本

- v11 范围规则 9 项、恢复/优先级 4 项、独立确认 13 项离线测试通过，共 26 项。
- 全部 80 行的有效 v9 基线逐字核对，独立计数与汇总一致。来源、方法、引用、检查点和评分缓存哈希核验通过。
- 独立确认包含全部 4 道初次改善题的两侧，共 8 次逻辑评估调用；无评分分歧，耗时 38.239 秒。UNKNOWN 等确定性评估不一定产生模型请求；SDK 内部重试不等于新增逻辑调用。
- 本轮恢复 7 次 Reader 请求：5 次完整，2 次达到 token 上限，均未自动重试；Reader 墙钟 196.206 秒，新答案计分 14.002 秒。
- 完整依赖成本还包括 v5/v6 的 150 次候选生成、v9 的 31 次比较和 v10 的 41 次比较。合计 229 次 Reader 请求；各阶段 Reader 墙钟相加为 4694.518 秒（约 78.24 分钟），不是同一进程的端到端耗时。各阶段计分时间相加为 228.788 秒，独立确认另计。

Reader 保持 `userprofile_reader_2`、thinking 开启、4 并发、16384 tokens、450 秒截止、SSE 正常结束校验。Judge 保持原 `gpt-5.2`、medium、4096 配置。未修改检索或 Web。

## 入口与产物

实现及运行说明：[ENTERPRISE_PREMISE_ENRICHMENT_V11.md](ENTERPRISE_PREMISE_ENRICHMENT_V11.md)。

```bash
conda activate longmemeval
python run_enterprise_premise_enrichment_v11.py --dry-run
KEYS_FILE=/path/to/set_keys.sh python run_enterprise_premise_enrichment_v11.py
python analysis/confirm_enterprise_premise_scores_v11.py --dry-run
KEYS_FILE=/path/to/set_keys.sh python analysis/confirm_enterprise_premise_scores_v11.py
```

相同配置复用已完成检查点，改变方法或数据必须新建输出目录。不要通过反复恢复重采样已完成答案或选择更高 Judge 分数。

- [完整 80 题指标](runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_premise_enrichment_v11_abs56_control24_20260918/cohort_metrics.json)
- [全部组合候选](runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_premise_enrichment_v11_abs56_control24_20260918/candidate_results.jsonl)
- [独立评分确认](analysis/enterprise_premise_enrichment_v11_abs80_score_confirmation_20260918/confirmation.json)
- [原始来源审计](analysis/enterprise_v11_gain_source_audit_20260918.md)
- [独立计数审计](analysis/enterprise_v11_arithmetic_audit_20260918.json)
- [本轮运行日志](analysis/enterprise_premise_enrichment_v11_full80_run_20260918.log)

v11 结果指纹：`49be2f037874261374c345784fefa529a4d0328e2f42ac409ce090dd6f19134c`。独立确认指纹：`262d1eef04e750475ea0be46191c145eafece3ed657c22cfa348320dcb8fef98`。
