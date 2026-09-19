# 条件核验 A2：证据 ID、补读预算与全量入口

A2 已实现并通过 236 项本地测试，其中 51 项是本轮新增测试，包含用户上传的 16 题诊断导出的离线重放。下一步由用户在服务器运行真实 enterprise 评测；本地没有产生新的模型答案或准确率结果。

本包按上一轮实验继续复用 `RUN_DIR` 中的检索、原答案、分析和图片，默认核验全部 211 题。候选答案来自原始 `RUN_DIR`，`--compare-review-dir` 用于报告与上一轮核验的差异。

**实现位置**

| 新增文件 | 内容 |
|---|---|
| `memory_modules/condition_evidence.py` | 为来源建立 `S1.O12` 等引用 ID；程序恢复原文、偏移、哈希和控件归属；公平分配补读预算。 |
| `memory_modules/answer_conditions_v2.py` | A2 提示与校验：固定条件 ID、显式最终答案、定位到字段的修复反馈、搜索条件检查及时间/任务约束。 |
| `evaluation/review_reader_conditions_v2.py` | 全量/抽样运行、补读与修复、断点、评分隔离、与旧抽样核验的对照报告。 |
| `run_reader_review_conditions_v2_foreground.sh` | 服务器前台入口，沿用现有密钥加载与模型配置方式。 |

这四个运行文件以外，更新包包含新增测试、本文档、验证记录和文件校验和。运行依赖此前已安装的条件核验 A 与 answer review V2；依赖哈希记在验证 JSON 中。A/V2 的实现文件、归档包和运行结果均保留，哈希核对通过。

**本次修复的机制**

- 模型只返回证据 ID。程序从绑定的来源和字段提取连续原文；分散片段引用多个 ID，省略号、改写、控件编号补猜不参与匹配。无效 ID 会定位到具体 `/checks/.../refs/...`。
- 条件短语、必需条件 ID 和格式检查由程序管理。模型返回判断、理由和证据位置。修核验元数据仍可用 KEEP；REVISE 必须明确提供 `answer`。四个完整提示示例均通过实际校验器。
- 一批补读最多四个目标，共 24,000 字符，按目标分配份额并转移未用份额。每项返回原文长度、返回长度、原文非空标志、截断原因和原文哈希。真实四表单案例中，每份原文均获得 6,000 字符，Incident/Hardware 不再被前两份耗尽预算。
- 搜索题要求核验实际运算符与结果。对于已引用列表中相应搜索字段的范围条件，程序拦截仅以 `Press Enter` 解释其他员工仍出现在结果中的判断；无关字段、无关列表的范围过滤不会触发该拦截，较新的等值条件也会覆盖较旧的范围条件。
- 控件属性由引用所绑定的来源提取。同编号的其他表单控件不能补出属性；缺失的 required/readonly 等属性保持未知。任务规则可使用任务定义；UI 事实需要观察。普通 change 接受同一已识别记录的有序非相邻状态，causal 继续要求动作时序证据。否定结论保留有界覆盖要求。

以上是出处、属性和部分矛盾检查。它们不等于通用语义蕴含证明；具体实体匹配、问题限定条件和证据是否足以回答仍需要模型正确判断。新增实现不使用题号或标准答案选择纠正结果。

**服务器操作：每个代码块均为单行命令**

把 `semantic_top10_condition_review_a2_update_20260914.tar.gz` 上传到服务器的 `LongMemEval-V2-upstream-gateway` 根目录，在该目录解压：

```bash
tar -xzf semantic_top10_condition_review_a2_update_20260914.tar.gz
```

可核对包内文件与所需冻结依赖：

```bash
sha256sum -c SEMANTIC_TOP10_CONDITION_REVIEW_A2_UPDATE_SHA256SUMS
```

沿用之前指向原始 211 题运行目录的 `RUN_DIR`。需要重新设置变量时：

```bash
export RUN_DIR='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/shisheng02/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050'
```

启动全量核验：

```bash
bash run_reader_review_conditions_v2_foreground.sh "$RUN_DIR" --output-dir "${RUN_DIR}_review_conditions_a2_enterprise_20260914" --compare-review-dir "${RUN_DIR}_review_dev40_v2_20260914" --selection all --reader-model userprofile_reader_2 --max-completion-tokens 20000 --concurrency 8
```

`selection=all` 且未设置 sample-size，表示将原运行中的全部题纳入核验；没有可用原证据的题会单列 skip，并保留在总分母。预期原运行的 `source_questions` 和 `selected_questions` 均为 211，`sample_target` 为 null。

需要先检查文件及配置时，在同一启动命令末尾加 `--dry-run`。同一个 A2 输出目录若遇到中断或留下可重试失败，在相同启动命令末尾加 `--resume`；已完成的模型轮次、补读和评分会复用。改变方法文件或模型参数后应使用新的输出目录。

请求策略继续使用并发 8、单题 300 秒、单请求 180 秒、每轮最多两次传输尝试、SDK 自动重试关闭；每题最多两轮模型调用，共享一次补读/修复机会。上游 HTTP 200 空响应仍按传输失败记录，可通过 resume 重试；本次没有证据证明上游约 50 秒空响应问题已经解决。

**结果查看**

输出目录内主要文件：

- `aggregated_metrics.json`：看 `net_correct_change`、`improved_ids`、`regressed_ids`、`statuses`，以及 `kept_supported_wrong_ids` 和 `retained_unresolved_wrong_ids`。
- `comparison_to_previous_review.full_set`：本轮全量结果与 V2 那次输出在全部 211 题上的比较；`previous_reviewed_subset` 单独比较双方都核验过的旧 40 题。`selected_sample` 是兼容保留的字段名，全量模式下其 count 为 211。
- `review_outputs.jsonl`：实际两轮返回、具体错误位置，以及程序恢复的引文/原文哈希/控件归属。`lookup_budget_empty_nonempty_sources` 等新增指标区分真实缺失与补读预算耗尽。
- `review_checkpoints/<question_id>/lookup.json`：实际补读内容和逐来源预算信息。

评分只处理有效改答，其余答案沿用原评分；标准答案和评分只用于最终 Judge 与汇总，不进入 reviewer，也不用于决定是否应用修改。关注净新增正确数，而不是仅看 invalid 数量下降。

**本地验证记录**

`semantic_top10_condition_review_a2_validation_20260914.json` 记录 236 项测试结果、代码与冻结依赖哈希，以及合成 211 题数据通过真实 shell 入口的 dry-run。该 dry-run 验证全量选择、参数与无写入/无模型请求，不代表真实 enterprise 已运行。

16 题重放覆盖：32 个实际返回可解析且原 A 的终轮错误仍可复现；全部新引用恢复到原文切片；真实四表单预算分配；三次缺 answer 的返回；范围搜索反例；同记录非相邻状态；跨表单控件编号与任务规则分类。导出不包含完整原始提示、所有图片或新的评分，故不据此报告准确率提升。

运行新增回归测试：

```bash
python3 -m unittest tests.test_condition_evidence tests.test_answer_conditions_v2 tests.test_reader_conditions_v2 tests.test_reader_conditions_v2_launcher tests.test_condition_review_a2_audit
```

实际 16 题回归需要原始 `quote_mismatch_cases.json`；测试默认寻找项目上级目录的同名文件，也可通过 `QUOTE_MISMATCH_CASES` 指定。该文件未包含在更新包中；缺少时只跳过这七项实际数据回归，其余合成测试照常执行。
