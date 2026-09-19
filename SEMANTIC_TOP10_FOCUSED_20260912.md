# semantic_top10：精确查找、原图输入和可靠保存

本版在原来有效的 `semantic_top10` 上增加局部查找工具，继续由检索 Agent 选择最终来源。
新增工具用于减少长页面漏读、控件范围混淆和操作时序误判。**尚未跑出新版准确率**；
80% 对 Enterprise 211 题意味着至少答对 169 题，需要远端完整对照验证。

## 已实现的方法

1. **Top-10 内按需定位状态。** 原始问题的 embedding 输入、Top-10 排序保持原样。
   Agent 可运行本地 BM25 风格查找，结合原始页面文本、URL、浏览器动作及单独标记的任务规范。
   默认局部查找去掉选项块，减少干扰选项带来的导航偏移；这不改变 embedding 查询或 Reader 问题。
   比较题分别查两侧对象；Top-10 没找到时仍可显式查完整当前 haystack。
2. **按控件名称读取完整原文。** 展示控件、对应标签、全部子选项和祖先范围。
   同名控件可以逐个查看，长文本可以连续翻页；每页标明偏移、总长度、是否完整和原文 SHA-256。
   不把“可见”“空白”解释成必填，不为图标字符硬编码含义。
3. **核对动作时序。** 显示操作前后状态、动作实际存放位置；只用操作前页面解析控件 ID。
   无法确认 incoming/outgoing 时明确保留未知状态，不从别的页面借用 ID。
   任务描述与实际执行区分呈现，流程题先对齐任务，失败题先核对失败页面及相关操作。
4. **把题目原图传入检索 Agent。** 旧 SDK 路径只收到字符串，`question.json` 中的图片文件名
   并不等于模型收到图片。新开关将原始图片字节作为多模态输入传入 SDK，保留高细节和原尺寸。
   Reader 原本已有图片；本次补齐的是检索端。图片传输的 base64 字节不再误计入文本字符保护预算；
   实际模型上下文仍受网关限制，此处不是图像 token 预算估算。
5. **及时保存有效来源。** 原来的 Agent-span 路径可以调用已有的 `save_memory` 工具，
   先保存有用结果再继续核对。超时时已保存的有效结果仍能使用；严格校验的最终 JSON 也可恢复落盘。
   该工具保存的仍是原始 span schema，最多 20 个 inclusive source states。

局部查找没有新增模型请求。其分数和片段只给 Agent 导航，不直接拼成 Reader 的证据包。
Reader 的来源渲染、系统提示、Judge 规则与 20-state 预算沿用原版。
实现不读取参考答案、题型标签、thoughts、outcome 或顶层动作总结来做检索决策。

## 为什么优先做这几项

已审计的 132/211 运行里，Agent 选择来源路径是 129/166，候选包回退是 3/45；
25 道 Reader 空回复中有 22 道来自回退。这个分组包含题目难度差异，不能作为因果估计，
但说明应先保留原版 Agent 选择证据的路径，再核对其来源质量。

本地审计中可提取 56 份完整页面记录，42 份超过旧查看工具默认的 12,000 字符上限，
最长 49,850 字符。已确认过必填属性被凭空补充、失败题选中不同工作流的案例。
新工具支持 Agent 检查这些问题；不能因此推断某个案例已被新版模型答对。

## 三个可对照的运行档位

| TOP10_VARIANT | 原始 Agent spans | 局部查找 | save_memory / 最终 JSON 恢复 | 题目原图输入 |
|---|---|---|---|---|
| original | 是 | 关 | 关 | 关 |
| control | 是 | 关 | 开 | 开 |
| focused（默认） | 是 | 开 | 开 | 开 |

`control` 对 `focused` 测局部工具和核对指令的增量；`original` 对 `control` 测原图传入与保存机制的联合变化。
CLI 的三个开关可以分别开启，进一步拆分原图和保存的贡献：
`--c-v2-focused-search`、`--c-v2-memory-output-tool`、`--c-v2-query-image-input`。

三个档位共同使用检索 `gpt-5.4-mini / xhigh`、embedding `userprofile_gotchas`、Judge `gpt-5.2`；
共同默认 4 个检索 worker、每次 1200 秒、最多 2 次 Agent 尝试、每个 HTTP 请求最多 1 次重试。
这不是 1200 秒的单题总上限。Reader 仍默认 `userprofile_reader_2`，可显式指定同一个别名做对照。

历史 Enterprise 原始 Top-10 的 144/211 使用 Reader 3；后续 146/211 混入了选择性补跑。
下面 Enterprise 示例两组都显式使用 `userprofile_reader_3`。若当前实验固定 Reader 2，
将两组都设为 Reader 2。不要将不同 Reader 或选择性补跑后的历史分数当成同配置对照。

## 远端更新

新包为 `semantic_top10_focused_update_20260912.tar.gz`，配套 `.sha256`。
包含之前 Reader 补跑包的运行依赖以及本次修改，不含数据集、密钥或运行结果。
没有新增第三方依赖，继续使用原来的 `tool_rubrics` 环境及 `keys_pool/set_keys.sh`。

核心实现文件如下，建议整体解压配套包：

```text
memory_modules/focused_search.py
memory_modules/agentrunbook_c_v2.py
memory_modules/oai_agents_sdk.py
evaluation/run_eval.py
run_navigation_mode_foreground.sh
run_semantic_top10_focused_foreground.sh
```

`memory_modules/action_timing.py` 和 `memory_modules/memory_output.py` 是随包提供的已有依赖。
新测试为 `tests/test_focused_search.py`、`tests/test_focused_config.py`。

将压缩包和 `.sha256` 放到远端项目根目录后执行：

```bash
sha256sum -c semantic_top10_focused_update_20260912.tar.gz.sha256
tar -xzf semantic_top10_focused_update_20260912.tar.gz
sha256sum -c SEMANTIC_TOP10_FOCUSED_UPDATE_SHA256SUMS
python -m unittest tests.test_focused_search tests.test_focused_config -q
```

启动脚本调用 `python3`，测试使用的 `python` 与它应指向同一环境。
离线测试会通过本机安装的 Agents SDK 和模拟 HTTP 响应检查图片请求格式，不调用真实网关。

可以先用审计中的四个问题检查运行链路。这是针对已知问题的功能检查，不是准确率抽样：

```bash
DOMAIN=enterprise TOP10_VARIANT=focused READER_MODEL=userprofile_reader_3 \
QUESTION_IDS='5b249b5c,45d1e7f1,756a7434,285db8ec' \
bash run_semantic_top10_focused_foreground.sh
```

检查包含图片的问题，其 attempt `summary.json` 应记录 `sdk_input.question_image_attached: true`。
这表示图片已组装进 SDK 输入，不表示网关已确认支持或模型已正确理解它。
真实网关兼容性需要上述远端运行确认。如果网关拒绝图片，可在 control 和 focused 两组都显式加
`TOP10_QUERY_IMAGE_INPUT=0` 做纯文本对照；代码不会静默切换输入形式。

完整对照分别前台运行，两次都不设置 `QUESTION_IDS`：

```bash
DOMAIN=enterprise TOP10_VARIANT=control READER_MODEL=userprofile_reader_3 \
bash run_semantic_top10_focused_foreground.sh

DOMAIN=enterprise TOP10_VARIANT=focused READER_MODEL=userprofile_reader_3 \
bash run_semantic_top10_focused_foreground.sh
```

两次都有独立输出目录，启动时打印 `Output:`。若要比较原版路径，再用 `TOP10_VARIANT=original`
运行同一域、同一 Reader；Web 可用 `DOMAIN=web`，与历史 Web 比较时两组都固定 Reader 2。

中断后保持相同档位、Reader 和题目集合，指定该次输出目录：

```bash
DOMAIN=enterprise TOP10_VARIANT=focused READER_MODEL=userprofile_reader_3 \
RESUME=1 RUN_DIR=/absolute/path/from/Output \
bash run_semantic_top10_focused_foreground.sh
```

新开关进入 checkpoint 身份；不能把旧 original/evidence-first 目录作为 focused 运行续跑。

## 看哪些结果

将两次完整运行日志的 `Output:` 目录填入变量，不要沿用未设置的 `$RUN_DIR`：

```bash
CONTROL_RUN=/absolute/path/to/control_run
FOCUSED_RUN=/absolute/path/to/focused_run
test -f "$CONTROL_RUN/per_question.jsonl"
test -f "$FOCUSED_RUN/per_question.jsonl"
python evaluation/analyze_evidence_results.py "$FOCUSED_RUN" \
  --baseline-run "$CONTROL_RUN" --include-cases \
  --output semantic_top10_focused_comparison_20260912.json
```

重点看全量正确题数、两组逐题收益与退步、procedure/gotchas/错误前提题、空回复和超时。
不能只挑提升案例，也不能把“有 checkpoint 的超时”算成 Agent 正常完成。
运行的 `run_args.json`、`run_provenance.json`、memory config 和逐次 summary 保存配置及来源信息。

## 本地验证范围

- 新增 28 项测试通过，包括 Top-10 排序和 Reader 渲染不变、范围查看、分页、动作时序、
  完整 SDK 图片请求、保存后超时、档位参数一致和拒绝混用 checkpoint。
- 全量回归 257 项，249 项通过，保留修改前已存在的同样 8 项失败/错误；没有新增回归失败。
  明细见 `semantic_top10_focused_validation_20260912.json`，未包含可能带环境凭据的失败正文。
- 56 份真实来源全文和 168 个控件片段通过原文分页一致性核对，见 `focused_source_audit_20260912.json`。
- 本机没有完整数据集或对应截图，没有真实网关评测结果；本地检查不能证明提分或超时率下降。

