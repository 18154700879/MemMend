Web B1：基于原始证据独立回答，再与旧答案比较

本版本针对 Web A2 审计暴露的摘要锚定、错引用、错控件/页面范围与前提误判，实现一个独立的方法 `saved_web_evidence_review_b1`。A2、原始检索和原始答案文件保持不变。B1 的效果需要在远端实际运行后测量；本次实现与离线测试没有产生新实验分数。

**运行过程**

1. 读取原始 source run 的 `prompt_rows.jsonl`、`per_question.jsonl`、`run_args.json`。仅接受从问题文本或原始来源URL识别的 Magento/Postmill Web 环境。
2. 重新构造来源输入：保留原问题、原始任务规范、URL、AXTree、存储动作和原请求内的图片；移除所有生成分析，包括本次旧Web使用的 `## Support Analysis`。原Reader系统提示、span末尾总结和旧答案不送入模型。
3. 模型独立输出 `ANSWER`、`INSUFFICIENT` 或 `NEED_EVIDENCE`。检查scope、premise、answer及题目明确要求的数量、顺序、属性、时间或比较条件。程序恢复真实ref并检查结构化事实绑定，不把一句“supported”当作完整证明。
4. 最多一次补读/修复，总共最多两轮模型调用；第二轮同样没有旧答案或检索分析。补读只覆盖已有保存来源，不会检索整个Top-10或重新访问网站。
5. 只有通过校验的独立答案才与原boxed文本逐字比较。相同则KEEP，不同则REVISE并使用原Judge评分。文本改写即使语义相同也会重新评分，不假装做了语义等价判断。证据不足、校验失败、HTTP失败或无来源时保留原答案和原评分。

与A2一样，每题最多两轮、一个24,000字符的本地补读批次，修复与补读共享第二轮。默认并发1、单题300秒、请求180秒、每轮最多2次传输尝试，SDK隐式重试关闭；Reader/Judge模型及生成参数继承原run_args。新方法的提示与输入长度不同，因此成本和耗时仍须按实际结果报告。

**校验范围**

- 引用对应控件的真实名称、角色、值和布尔属性；缺少value或属性不等于空值或false。
- 数量和顺序限定在同一有界容器；支持实际控件包装关系，避免把正文、旁栏或另一页面的控件混成一个集合。
- 否定前提需有完整相关范围、明确矛盾或端点/数量关系；关闭菜单、未展开内容、分页及截断来源不能证明功能不存在。
- 前提被证伪后，只有有明确依赖证据的下游条件可不适用；scope和纠正后的答案仍需支持。
- 题目只问Search Terms Report表头时，不强制要求搜索比较符。用户称tab的控件也可能是link/radio，不能机械强制ARIA tab。

这些是来源和有限结构关系校验，不能证明所有自由文本的语义蕴含。当前答案事实绑定以保存的文本ref为依据；图片完整传给模型作上下文，但没有引入可机器核验的像素坐标或视觉属性绑定。只有图片能证明的前缀、位置等事实，以及复杂工作流、动作因果或缺失目标页面，可能只能保持未解决。答案中的具体词、值和数量需与绑定事实相符，复杂改写也可能被保守拒绝。提高校验通过率或输出更多否定答案不等于提高准确率；泛化UNKNOWN也不是当前拒答评测的有效改进。

**服务器运行**

更新包只包含本次新增文件，不覆盖A2或论文。服务器需已有能运行A2的仓库与Python环境，凭据沿用 `keys_pool/set_keys.sh`（或原有 `KEYS_FILE`）。在项目根目录解压并核对新增文件：

```bash
tar -xzf web_evidence_b1_update_20260916.tar.gz
sha256sum -c WEB_EVIDENCE_B1_UPDATE_SHA256SUMS
```

使用原始Web运行目录，不能把A2派生目录或脱敏诊断JSON当作输入；诊断JSON不含原始图片data URL。

```bash
export WEB_RUN_DIR="runs/upstream_gateway_web_prefilter_top10_20260901_130444"
export WEB_B1_DIR="${WEB_RUN_DIR}_review_web_evidence_b1_20260916"
bash run_web_evidence_review_foreground.sh "$WEB_RUN_DIR" --output-dir "$WEB_B1_DIR" --reader-model userprofile_reader_2 --max-completion-tokens 20000 --dry-run
```

dry-run不读凭据、不调用模型、不写运行结果。对本次240题源运行，预期233题有来源、7题无来源；`packet_diagnostics.questions_with_analysis_removed`应为233，`invalid_saved_prompt`应为0。离线导出只能确认结构兼容，远端这一步才会核对真正的原请求与图片。如果数量不同，先看实际预检诊断。

以下命令显式使用与现有A2相同的Reader模型和20,000输出token上限。运行完整Web集：

```bash
bash run_web_evidence_review_foreground.sh "$WEB_RUN_DIR" --output-dir "$WEB_B1_DIR" --reader-model userprofile_reader_2 --max-completion-tokens 20000 --concurrency 1
```

中断或调用失败后，使用相同参数加resume：

```bash
bash run_web_evidence_review_foreground.sh "$WEB_RUN_DIR" --output-dir "$WEB_B1_DIR" --reader-model userprofile_reader_2 --max-completion-tokens 20000 --concurrency 1 --resume
```

已完成的问题、成功的前一轮与已有评分会复用。模型参数、源文件或方法源码变化时拒绝续写旧结果，需要新目录。仅改变并发/超时等运行预算可续跑。`invalid_review`和`retained_unresolved`是完成状态，不会通过resume重复采样。

如需与现有A2作报告层面的配对比较，在首次运行和之后resume时均加上同一参数：

```text
--compare-review-dir runs/upstream_gateway_web_prefilter_top10_20260901_130444_review_conditions_a2_web_20260915
```

比较目录仅用于报告，不参与模型判断。可用 `--sample-size 40` 做固定种子的开发冒烟测试，且应使用另一个输出目录；选择不依据题号、abs标签、gold或原答对错。主结果仍使用完整分母并报告所有回退状态。

**结果与诊断**

结果目录含 `aggregated_metrics.json`、`per_question.jsonl`、`review_outputs.jsonl`、`answer_review_manifest.json` 和可续跑的checkpoints。优先查看：

- 全量/拒答/普通题得分、improved/regressed及净变化。
- `statuses`、`kept_supported_wrong_ids`、`unresolved_evidence_gaps`。
- `questions_proposing_answer`与实际`applied_revisions`；两者不应混为一谈。
- `packet_diagnostics`的分析移除数量、图片和来源数。
- HTTP 200空body、重试次数、已知token成本、当前调用wall time。各题耗时分位数包括此前已完成题的最近一次耗时，不能直接解释为本次resume新执行题的延迟。

代码入口：`evaluation/review_web_evidence.py`；协议：`memory_modules/web_evidence_review.py`；证据输入：`memory_modules/web_review_packet.py`。136项协议、输入、集成及原有方法回归测试通过，命令行无凭据dry-run通过。测试记录见包内 `web_evidence_b1_validation_20260916.json`；打包后的归档核验另存为 `web_evidence_b1_bundle_verification_20260916.json`。
