# EviMem 真实实验运行记录（2026-11-05）

全量实验已于北京时间 **2026-11-06 17:20** 完成：LongMemEval 候选验证 106 题、2,544 项结果，LoCoMo 开发集 1,986 题、47,664 项结果，合计 50,208 项均完成生成、评分和分析。2026-11-09 再次核验，报告覆盖和文件哈希一致，两个数据集均无未处理的生成或评分错误。完成通知于 11 月 6 日 17:20:45 提交给 Mac 系统；这只表示通知已提交，不表示用户已读。

完整结果见 `data/evimem_validation_runs/sol_20261105_full/COMPLETION.md` 及两个数据集目录的 `RESULTS.md`、`report.json`。本记录后面的 PID、启动和修复进度为运行历史。

小批量端到端检查同样通过：72/72 个结果完成生成、评分及分析，98 次请求（86 次 Reader、12 次 Judge）零失败。

## 固定配置

| 角色 | 请求标识 | 网关返回版本 | 推理设置 | 每次输出上限 |
| --- | --- | --- | --- | --- |
| Reader | gpt-5.6-sol | gpt-5.6-sol-2026-07-09 | low | 2,400 tokens |
| Judge | gpt-5.2 | gpt-5.2-2025-12-11 | none | 512 tokens |

协议：`experiments/evimem_validation_sol_v1.json`，SHA256：`b94c362c485a946b3827045b57ed495d8b5e039e7904f0cf38b4c7d346b81ed9`。

## 实验范围

- 8 组：SC、PG、VAR、VAR_AR、VAR_VCR、VAR_AR_VCR、GENERIC_REVISION、CRITIQUE_REWRITE。
- 每组采用 1、3、7 次增量 Reader 调用上限；同时报告实际调用和 token 消耗。
- LoCoMo：1,986 题，明确标为开发集。
- LongMemEval：106 题，标为外部验证候选；尚未确认跨服务器使用史，不称为已确认的首次使用测试集。
- 全量设计共 50,208 个“问题 × 方法 × 预算”结果。相同问题的相同答案复用 Judge 结果；它们不是 50,208 次独立 Judge 请求。
- 新共同上游采用 session BM25，重新生成同一 Reader 的 SC/PG；不直接与历史不同检索配置的分数作等设置比较。

## 运行与恢复

小批量目录：`data/evimem_validation_runs/sol_20261105_smoke/`，包含 1 题 LongMemEval 和 2 题 LoCoMo，共 72 个结果。

全量目录：`data/evimem_validation_runs/sol_20261105_full/`。最近于 2026-11-06 16:03 恢复，监督进程 PID 为 `47712`，每阶段使用 12 个 worker、最多 100 RPM。先执行 LongMemEval 的生成、评分和分析，再执行 LoCoMo。以实时进度为准。

每次启动都先复制完整源码快照至 `runtime/`；推理与评分都从快照运行。逐请求、逐阶段和逐答案评分均有检查点。网络错误保留为错误，不转为成功或零分。监督器对失败阶段最多运行三次；格式不合格但已缓存的响应需要单独审查，不能保证自动恢复。

`status.json` 随运行进度更新；各数据集的 `RESULTS.md`、`report.json` 和 `physical_usage.json` 在相应阶段完成后自动生成。无网关价格表，因此先记录实际 tokens，不虚构金额。

查看全量实时阶段：

```sh
cat data/evimem_validation_runs/sol_20261105_full/status.json
```

若监督进程已经退出，需要继续同一快照任务：

```sh
.venv/bin/python scripts/evimem_gateway_runtime.py campaign -- supervise \
  --directory data/evimem_validation_runs/sol_20261105_full
```

锁会阻止第二个监督进程重复执行。恢复同一任务不会重新请求已经成功并验证通过的检查点。

## 运行参数调整

北京时间 11:38，按用户要求将两个数据集及后续评分的 RPM 从 60 调至 100。通过原源码快照和检查点重新启动，118 个快照文件哈希均未变化；恢复后已复用完成的 41 题，新请求正常返回。详情见全量目录的 `rpm_change_20261105T033804860474Z.json`。

重启时最多 12 个在途请求的返回和用量可能尚未落盘；该部分请求数未知。实际网关账单应单独核对，已有物理 trace 不代表这次中断期间的完整计费记录。

## 核验记录

- 小批量审计通过：`artifacts/evimem_validation_sol_smoke_audit_20261105.json`。
- 网关探测：`artifacts/evimem_gateway_probe_20261105_network.json`。
- 并发评分按相同问题和答案先去重，再分配线程；按原顺序重建结果，相关 51 项测试通过。
- 本次不修改论文结果、Overleaf 或 arXiv 发布状态。

## 2026-11-05 评分兼容修复与续跑

12:14，LongMemEval 已完成全部生成，但 9 题的整数 reference 被仅接受字符串的评分类型检查拒绝，影响 12 个去重答案、216 行评分；监督器三次尝试后退出。12:45 查询进度时发现并定位。

已通过独立适配器把数字 reference 转成对应文本，验证与原始提示词 `.format` 的结果完全相同；只补评 12 个答案，原 181 个分数复用。原 targets、生成答案、代码快照和 run identity 均未修改。补评后 2,544/2,544 项齐全，完整报告在 `longmemeval_candidate/RESULTS.md`。修复来源和脚本快照保存在 `operational_repairs/numeric_references_v1/`，结果 manifest 记录了修复信息。

12:51 已启动 LoCoMo。其参考答案也有 6 个整数，自动补评监督器已启动（PID `10630`，每 30 秒检查，状态见 `watch_status.json`），将在评分阶段处理同类兼容问题；Reader 持续运行，速率上限仍为 100 RPM、并发 12。

## 完成通知

按用户要求已启动 Mac 系统通知监控（初始 PID `72770`，每 30 秒检查）。只有两套实验均完成生成、评分与汇总，且报告覆盖及文件哈希核验通过，才提交带声音的完成通知，并生成全量目录下的 `COMPLETION.md`。状态记录于 `completion_notification.json`。

## 2026-11-06 最后一题的无效响应缓存修复

16:00 查询时确认：LoCoMo 于前一日 23:37 在第三轮生成后停止，已有 1,985/1,986 题、47,640/47,664 行有效结果；评分尚未启动。最后一题 `case_1c6159e594d1a554ac2fa87e` 的 RSR 接口返回了 `answer: null`。该响应通过传输校验并缓存，但不符合冻结 Reader 要求的非空字符串，随后两次重试均重复读到同一响应。数字 reference 监控器不处理生成阶段错误，因此未恢复；完成通知也没有提前触发。

已用独立脚本 `scripts/repair_evimem_invalid_reader_cache.py` 核验并归档这一个无效请求缓存及对应逻辑轨迹。冻结源码、有效结果和原始物理请求记录均保持不变。原响应仍计入物理总调用成本，并在修复记录中明确标注为“接口成功、答案类型无效”；重新请求属于额外物理调用。没有根据参考答案选择或编辑模型答案。

原始记录及哈希保存在 `operational_repairs/invalid_reader_cache_v1/case_1c6159e594d1a554ac2fa87e/`。16:03 已从同一快照恢复队列，继续使用完全相同的请求、模型和参数。数字 reference 监控器已重新启动（PID `47848`）；完成通知监控仍在运行。已有成功检查点会复用，恢复时的 `completed_cases` 是本轮缓存重放进度，不代表丢失了原结果。

16:10 核验确认：最后一题 24 项结果全部补齐，LoCoMo 生成覆盖达到 47,664/47,664，已进入 6,367 个去重答案的评分阶段。修复前 47,640 项答案的逐题/方法/预算/答案哈希集合完全一致，原无效响应的物理轨迹也保持不变；验证记录为上述修复目录中的 `recovery_verification.json`。
