# Enterprise：先验证已有证据，再定位补检索需求

入口为 `run_enterprise_evidence_pilot.py`，直接运行，无需命令行参数。方法名为 `enterprise_evidence_pilot_v1`，与原 A2、Web B1/Lite 独立。

本版实现第一阶段的小型验证：复用固定源运行的证据，检查旧答案是否有具体错误，分别记录 KEEP、CORRECT、NEED_EVIDENCE。CORRECT 仅生成独立评分的候选；正式答案和原分数不被修改。NEED_EVIDENCE 输出后续补检索清单，不直接启动新检索，也不把证据缺失当作题目前提错误。

## 运行

将更新包解压到现有 `LongMemEval-V2-upstream-gateway` 项目根目录后：

```bash
python run_enterprise_evidence_pilot.py
```

也可将入口文件复制为同目录的 `test.py` 后运行 `python test.py`；两个新增模块仍须放在包内对应目录。入口自动使用现有 `keys_pool/set_keys.sh`（也支持已有 `KEYS_FILE` 环境变量），不打印凭证。继续使用现有 Python 环境及依赖，无新增第三方依赖。

默认来源：

```text
runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050
```

需要该目录内的 `per_question.jsonl`、`prompt_rows.jsonl`、`run_args.json`。这批 focused 源答案此前为 **144/211**；后续 A2 的 146/211 属于另一阶段，本版不会用缺少完整逐题产物的汇总数替代本次 baseline。启动时会打印实际读取的源正确数。

输出新目录为同一 `runs` 下的：

```text
upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_evidence_pilot_v1_dev24_20260917
```

再次运行同一命令会恢复检查点：已完成的 KEEP/CORRECT/NEED_EVIDENCE 和协议无效结果保留；仅未完整生成的请求会在新 invocation 尝试一次。成功请求已保存但评分未完成时，只补评分，不重复 Reader。输出由文件锁保护。来源、模型、提示、方法代码、样本或配置改变会拒绝复用；改方法需更改 `OUTPUT_NAME`。

如需只检查输入，将入口顶部 `DRY_RUN = False` 改为 `True`，在尚未开始正式运行时执行。预检不读凭证、不联网、不创建输出；能验证源记录/提示、样本、图片顺序及检查点身份。该开关是代码变更，已开始的运行应保持启动脚本不变。Python 调用 `run_pilot(dry_run=True)` 不需要改代码。

## 为什么只跑 24 题

| 组别 | 题数 | 用途 |
|---|---:|---|
| 已审计来源解读问题 | 4 | SSD 选项、页面总结冲突、字段新增/替换、普通选择与 merge-review 混淆 |
| 已审计证据缺口 | 4 | 缺订单时间线、错表单、缺操作后态、空来源 |
| 历史正确对照 | 7 | 检查是否破坏各类已有正确回答 |
| 固定 hash 对照 | 9 | 从其余 Enterprise 题号中按固定种子选取，冻结名单 |

这是有历史诊断信息的开发集，不是无偏准确率样本。程序执行时只按固定题号取题，不按 gold、新分数、模型结果重选或重试。分组与人工选题理由保存在 manifest，绝不传给 Reader，也不会强迫某组输出预定结论。缺任一固定题会明确报错。

Web 不进入样本。后续可用其检验冻结方法能否跨域推广；由于 Web 已用于前面的开发审计，不能把它描述为从未看过的严格独立测试集。

## 输入与判断

Reader 看到：问题、保存的原始任务规范/状态/图片、旧最终答案。检索生成的 Support Analysis 和旧 Reader 推理正文不进入请求；gold、评分、类别、开发分组也不进入请求。本方法明确是旧答案可见的纠错诊断，不宣称独立盲答。

- **KEEP**：保留旧答案，不重写措辞，不重新评分。
- **CORRECT**：给出完整新答案、旧答案中的具体错误片段、题面关键条件片段、一句纠正理由和来源引用。旧片段与题面片段必须能在输入原文中找到；引用必须可解析。格式规范化只做确定的等价转换，不补造或删除未知证据。
- **NEED_EVIDENCE**：明确指出缺哪一页、哪一步之后的状态、哪侧比较、哪个完整选项组或工作流定义。它是待核证据缺口，不是 UNKNOWN 得分策略。

任务规范可以支持规范性流程问题，不能直接证明 UI 必填、实际执行成功或操作后状态。规范性题面识别仍是保守启发式。只有规范而缺少所需 UI 观察的预检状态单独记录为 `source_scope_requires_observation`。

图片从原始已保存请求取字节并核对来源顺序；程序分配历史图片引用 `I1…` 和问题图片引用 `Q1…`。问题图不能单独证明历史状态；不读取本地路径替换旧图，也不将 AXTree 行序当作屏幕布局。

程序校验仍只检查协议、片段和来源可追溯性，**不宣称自动证明语义正确**。这也是本轮候选只评分、不自动覆盖 baseline 的原因。真正的前提纠正和 Gotchas 必须把必要解释写在最终答案里；布尔/选项的解释放在 reason，最终值遵守题目格式。

## 请求与耗时

- 模型及采样参数沿用源运行；请求显式发送 `chat_template_kwargs.enable_thinking=true`。
- Reader 并发 4，completion 上限 20,000，SSE，单次绝对截止 450 秒，响应体上限 32 MiB。
- 每个待处理题每次 invocation 最多一次 Reader 请求；没有模型修复轮和即时自动重试。必须同时有正常 stop、DONE 和非空最终内容才进入协议校验。
- token 上限包含思考预算，仍可能在思考结束前耗尽；这类请求单列为 transport failure，不能从不完整内容生成候选，也不加入补检索清单。
- 候选 Judge 沿用原评测器，仅评分新候选。原 Judge 的 SDK 重试上限为 10，超时参数上限设为 450 秒/请求；它没有本脚本 Reader 那样的总墙钟截止。这项行为单独记录在 `judge_policy`，不能把 Reader 的“零重试”宣传为整个流程零重试。

20k/450 秒是本次开发验证配置，不是保证完成的设置；本轮不承诺 24 题固定几分钟完成。统计会区分本次和累计调用、Reader 墙钟、Judge 墙钟及各失败类型。

## 结果怎么看

| 文件 | 内容 |
|---|---|
| `aggregated_metrics.json` | 源 baseline、24 题分组结果、候选改对/改错、反事实净变化、覆盖与耗时 |
| `candidate_results.jsonl` | 每题旧答/旧分、候选/候选分、improved/regressed 等结果；`candidate_applied=false` |
| `review_outputs.jsonl` | 原诊断输出、校验、解析引用、全部请求元数据 |
| `retrieval_backlog.jsonl` | 缺页面/状态/规范等任务；包边界异常标为先修保存包，不混作语义检索缺口 |
| `validation_backlog.jsonl` | 协议或引用错误；不混入补检索需求 |
| `pilot_manifest.json` | 输入/源码/设置哈希、冻结样本及选择依据、每次 invocation |

`if_proposals_applied_*` 是“若采纳全部合格候选，其余保留旧答”的配对反事实；实际 `applied_revisions` 始终为 0。不导出一个混合后的全量 `per_question.jsonl`，不报告新全量准确率。

优先检查已审计来源问题是否产生有证据的改善，同时检查历史正确对照的退化。之后核查补检索清单中的缺口是否真实，再针对目标页面/状态修改检索。题号及开发组别仅用于此次分析，不应变成正式模型的答题规则。

## 验证边界

本地以真实 SDK 的模拟 SSE 传输、实际来源构包/协议校验和确定性评分器验证了请求参数、失败分类、并发、截止、取消、续跑、评分缓存和源结果不变性。

2026-09-17 已导入真实源运行，在 conda `longmemeval` 完成 24 题开发试验：23 次 Reader 调用中 18 次完整结束、5 次耗尽 20k 输出上限，Reader 总墙钟约 7 分 23 秒；1 个纠正候选评分仍错，净正确数变化为 0，未应用修改。详见 [本地试验报告](analysis/ENTERPRISE_PILOT_RESULT_20260917.md)。运行时的格式通过率、证据充分性判断与净正确数须分别看，本轮结果不构成全量提升证据。
