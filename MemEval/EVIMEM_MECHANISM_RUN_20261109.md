# VAR 删除与 VCR 核验对照（2026-11-09）

本轮用于确定修订链的组成，不修改论文或 Overleaf。代码与输入在调用模型前冻结，正式结果写入独立目录；11 月 5 日实验保持只读。

## 数据和模型

- 原实验：`data/evimem_validation_runs/sol_20261105_full/locomo_development`。
- 本轮：LoCoMo 开发集全部 **1,986 题 / 10 个 conversation groups**，四臂共 **7,944 个结果单元**。
- Reader：`gpt-5.6-sol`，响应快照 `gpt-5.6-sol-2026-07-09`，reasoning `low`，每次最多 2,400 输出 tokens。
- Judge：`gpt-5.2`，响应快照 `gpt-5.2-2025-12-11`，reasoning `none`，每次最多 512 输出 tokens。
- 每题在共享 SC/PG 之后最多追加 **3 次** Reader 调用；全局请求上限 **100 RPM**，**12 workers**。实际调用量和 token 用量单独报告。
- 同一 SC、PG、源会话集合及原始证据内容均用哈希核对。生成阶段不读取参考答案或评分；评分阶段才读取 targets。

## 四个对照

| 实验臂 | 执行方式 | 能回答的问题 |
|---|---|---|
| `FULL` | 原实验 `VAR_AR_VCR` 的答案和评分逐项复用 | 完整修订链基准 |
| `NO_VAR` | 从同一 PG/SC 重新运行 `AR → VCR` | 删除 VAR 后，链条质量和实际成本怎样变化 |
| `VCR_DIRECT` | 固定原 VCR 编辑提案，保留提案格式和来源合法性检查，删除整个 verifier 后直接接受 | 原核验整体会拦住有益还是有害的编辑 |
| `VCR_GENERIC` | 固定相同提案、待修订答案、原始记录和 focus，仅改用普通证据支持核验 | 专门的必要性、最小修改和优劣比较规则是否有增益 |

`NO_VAR` 会释放原 VAR 占用的预算，因此测得的是模块删除及后续预算重新分配的综合效果。后续生成是新的模型请求；不是把原结果简单改名。

两个 VCR 对照的可干预集合在评分前固定为 **211 题**：原核验接受 149 题、否决 55 题、核验格式/程序校验无效 7 题。它们均有合法 EDIT 提案，并在原三次调用上限内实际执行了核验。另一个产生合法 EDIT 但已无预算执行核验的案例不纳入。其余 **1,775 题**保持原 FULL 答案不变。

`VCR_DIRECT` 删除整个 verifier policy（包括其 lexical subject-binding guard）；`VCR_GENERIC` 保留引用解析和 subject-binding，但不要求修改有必要、修改幅度最小或优于旧答案。二者是固定提案的条件干预，不是重新生成提案的完整部署流水线。

## 评分、成本和判断

- 全部 1,986 题为主分析；211 题条件集合另报机制诊断。
- F1 是 conversation 内题目平均、再对 conversations 等权平均；Judge accuracy/relevance/completeness 及三项均值对题目平均。
- 三项 `control − FULL` 差值都用 50,000 次配对 conversation bootstrap 报告 95% CI。该区间度量 source-group 抽样变化，不包含重复模型运行的变化；跨零不能证明等价。
- 同题、同答案、同 Judge 协议复用既有评分。既有缓存的 run/key/value 哈希及其值必须匹配冻结的 `scores.jsonl`；新的相同答案跨臂只评一次。失败请求保留缺项并重试，不记作零分。
- 每臂逻辑 Reader 成本仅计算共享 SC/PG 之后的追加工作。DIRECT 从 FULL 减去原 211 次核验；GENERIC 再加本轮 211 次普通核验。固定臂的耗时是阶段耗时的重构值。
- `physical_usage.json` 单独记录本轮真正发出的 Reader/Judge 请求和失败尝试；历史重放不作为新调用收费量。
- 方法取舍同时看全部题目的质量差值、错误变好/变坏数和实际成本；不凭某个条件子集或单个最高分宣称优越。若存在质量与成本权衡，明确报告后再给出工程选择建议。

## 实现与运行

- 核心：`src/agents_memory/evimem_mechanism_controls.py`。
- 编排：`scripts/run_evimem_mechanisms.py`，含冻结、预检、断点续跑、评分及汇总。
- 分析：`src/agents_memory/evimem_mechanism_analysis.py`。
- 网关入口：`scripts/evimem_gateway_runtime.py mechanism`，私下加载已有凭据。
- 每个运行目录含 `runtime/`、`manifest.json`、`preflight.json`、逐阶段/逐题 checkpoint、请求轨迹、`results.jsonl`、`scores.jsonl`、`report.json`、`RESULTS.md`。
- 完成后发送 Mac 系统通知；连续重试失败也通知，不把失败标为完成。

小批量 `data/evimem_mechanism_runs/sol_20261109_smoke` 已完成 16/16 个生成和评分单元，8 次物理请求全部成功，两个模型快照符合设置。样本按推理路径选择，仅验证程序能运行，不用于方法选型。

正式目录：`data/evimem_mechanism_runs/sol_20261109_full`。北京时间 11:43 完成 7,944/7,944 个生成和评分单元，1,436 次物理请求全部成功（1,365 Reader + 71 Judge），Mac 通知已提交。

| 方法 | Group-macro F1 | Judge 三项均值 | 追加 Reader 调用 |
|---|---:|---:|---:|
| FULL | 66.50 | 87.13 | 2,512 |
| NO_VAR | 66.37 | 86.99 | 1,154 |
| VCR_DIRECT | 66.94 | 88.13 | 2,301 |
| VCR_GENERIC | 66.39 | 87.01 | 2,512 |

NO_VAR 相对 FULL 的 F1 差值为 −0.12 pp，95% CI [−0.47, +0.25]；Judge 差值 −0.13 pp，CI [−0.48, +0.27]。追加调用减少 54.06%，但不能由区间跨零声称质量等价。其 88 个变答中 84 个原 VAR 未改答，因而差值也包含后续模型重生成的变化。

VCR_DIRECT 的 F1 差值 +0.45 pp，CI [+0.17, +0.70]；Judge 差值 +1.01 pp，CI [+0.58, +1.39]。这表明本轮专门 verifier 整体上拦截了较多有益修改，但逐题并不全好：62 个变答中 F1 改善 34、下降 25、持平 3。普通核验没有观察到净提升。

## 联合候选确认

看过上述四臂结果后，另行选择 `NO_VAR_DIRECT`（`PG → AR → 合法 VCR EDIT 直接接受`）作为联合候选。它是**后验选择的开发集候选**，不是预先指定的独立测试集验证；不能直接把两个消融收益相加。

新增可执行配置是 `run_without_var(..., verify_vcr_edit=False)`。默认参数仍保留原方法，AR 的核验不受影响；VCR 只跳过在格式、来源、编辑范围等原检查全部通过之后的 semantic verifier。

联合实验单独冻结于 `data/evimem_mechanism_runs/sol_20261109_joint_v2`。对原 NO_VAR 轨迹逐题执行新流程，要求每个保留调用的 prompt 哈希完全一致，唯一允许省略的是 VCR semantic verification。NO_VAR 的 207 个合法 EDIT 均执行过原核验，所有必要 AR/提案响应齐全，因此不需新 Reader 请求。参考答案仅用于随后独立评分，新增答案仍由相同 Judge 评估。

联合结果与 FULL、NO_VAR 同题比较；执行和分析代码为 `scripts/run_evimem_joint.py`、`src/agents_memory/evimem_joint_analysis.py`。三臂 5,958/5,958 个生成与评分单元全部完成，仅新增 29 次 Judge 请求，全部成功。首次 `sol_20261109_joint` 快照在纯离线检查时因调用编号接口不匹配停止，未发出任何模型请求；修正后在上述 v2 新快照完成全量，保留初版供溯源。

| 方法 | Group-macro F1 | Judge 三项均值 | 追加 Reader 调用 |
|---|---:|---:|---:|
| FULL | 66.50 | 87.13 | 2,512 |
| NO_VAR | 66.37 | 86.99 | 1,154 |
| NO_VAR_DIRECT | 66.77 | 88.05 | 947 |

联合候选相对 FULL：F1 +0.28 pp，95% CI [−0.25, +0.73]；Judge +0.92 pp，CI [+0.33, +1.41]；追加调用减少 **62.30%**。相对 NO_VAR：F1 +0.40 pp，CI [+0.10, +0.69]；Judge +1.06 pp，CI [+0.53, +1.54]。上述区间描述已选开发集候选的配对结果，不校正后验选型，也不包含重复模型运行的不确定性。

**建议的修订链：`PG → AR → 来源与编辑合法性约束下的直接修订`（NO_VAR_DIRECT）。** 它去掉 VAR 以及 VCR 的额外 semantic verifier，保留 AR 核验、原始证据、引用解析和编辑合法性检查。推荐依据是质量与成本的综合表现；并不声称 F1 已显著优于完整链，也不把它当作独立新数据上的确认。

实现入口：`agents_memory.evimem_mechanism_controls.run_without_var(..., verify_vcr_edit=False, max_calls_per_arm=3, max_output_tokens=2400)`。原接口默认值仍为 `verify_vcr_edit=True`，要使用所选配置必须显式指定 False。配置记录为 `experiments/evimem_final_revision_20261109.json`。

在正式声明跨数据泛化前，应锁定本配置再验证独立的新数据。现有原始四臂与联合报告、逐题预测、评分、成本及源码快照全部保留。最终代码相关离线测试 **151 项通过**，Ruff 通过；全量执行回放逐题核对通过。

```sh
.venv/bin/python scripts/evimem_gateway_runtime.py mechanism launch \
  --directory data/evimem_mechanism_runs/sol_20261109_full
```

上述命令也可在监督进程停止后恢复同一冻结运行；已有完整请求/结果会复用。运行期间不要再次启动同目录，或修改其 `runtime/` 与输入文件。
