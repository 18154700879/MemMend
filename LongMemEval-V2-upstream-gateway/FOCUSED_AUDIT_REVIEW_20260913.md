**Enterprise semantic_top10 focused：完成结果的逐题审计，2026-09-13**

后续sources_only重放已得到用户提供的汇总：125/211（59.24%），原focused基线为
144/211（68.25%）；非拒答类125→116，拒答类19→9，Reader空回复5→19。
结果保存在 `enterprise_semantic_top10_sources_only_result_20260913.json`。
评分复用194题、新评17题，覆盖全部211题；这两个数字不是Reader请求成功/失败数。
目前尚无这轮逐题结果，不能将19个空回复等同于净减少的19道正确题。
即使这19个空回复全变正确且其他答案不变，也只有144/211；这是修空回复的计数上限，
不代表实际修复后的得分预测。这轮没有验证出全量删除检索总结的收益，继续保留原focused基线。

下一步先导出离线逐题对比。`evaluation/analyze_evidence_results.py` 新增同题配对统计，
分别列出正确变空回复、正确变UNKNOWN、正确变非空错误；用两轮都非空的同一批题比较分数，
避免比较不同分母的“成功请求准确率”。有案例导出时，额外附上同题基线的答案、记忆和
过滤后的诊断，便于检查删除总结丢失的信息。16项分析器测试通过，没有调用模型。
远端仅需更新这个分析脚本，然后在项目根目录执行：

```bash
BASE_DIR="$PWD/runs/upstream_gateway_enterprise_semantic_top10"
BASE_DIR+="_saved_focused_vision_20260912_081115_3186050"
python evaluation/analyze_evidence_results.py \
  "${BASE_DIR}_reader2_sources_only_20260913" \
  --baseline-run "$BASE_DIR" --all-wrong-cases \
  --output "sources_only_pair_audit_$(date +%Y%m%d_%H%M%S).json"
```

来源为 `/Users/ss/projects_0915/focused_result_audit_20260913.json`。
审计文件 SHA-256 为 `4fbfd3d1fa0fbb3ae080b59e77a706d7f435db393595b3cf874a66485b3ec2c6`，
对应结果 SHA-256 见该文件的 `result_sha256`。审计包含211题统计、全部67道错题和每类一道正确题，
合计74个完整记忆样例。以下错因来自保存的文本、答案和结构化调用记录；没有重新调用模型。
截图只有路径，尚未核对图像内容；不能据此判定所有视觉题的具体原因。

本轮144/211，68.25%。比前一轮 evidence-first 多12题，但实际 Reader 是
`userprofile_reader_2`：首次启动和恢复启动的 provenance 均如此，保存的 run_args 也一致。
原始 semantic_top10 的144/211使用 Reader 3；两轮总分相同不构成同配置方法对照。
两次启动的 source snapshot 相同，focused/save/image 三个开关均开启，检索并发从4变为8，
Reader 并发均为4。所有保留的230次 attempt 都记录了 focused version 1。
14道含图片的题目均至少有一次 `question_image_attached: true`，这证明SDK组装了图片输入，
不能证明模型正确理解了图片。结果行缺少 retrieval_route，审计显示 unknown 并不代表 focused 未生效。

| 观察 | 结果 | 含义 |
|---|---:|---|
| 曾发生检索超时的题目 | 43/211 | 共保留59次超时 attempt；不能把耗时直接当超时标签 |
| 超时后仍交付非空记忆 | 36题 | 其中14题最终正确；非空不代表证据充分 |
| 最终空记忆 | 7题 | 全部答错 |
| Reader 空回复 | 5题 | 全部答错；原运行未记录失败诊断，原因未知 |
| 空记忆或空回复的题目并集 | 11题 | 两组在 ce9aa351 上重叠 |
| 其余错题 | 56题 | 有记忆、也有 Reader 回复，仍需处理证据和判断 |
| abs 与 gotchas 错题 | 48/67 | 占全部错题71.6% |

在其他题完全不变的前提下，即使11道空输出相关问题全部修复，也只有155/211（73.46%）。
达到80%需要169/211，即从当前结果净增25题。这个计算是计数上限，不是对修复效果的预测。

下面这些案例区分了不同问题，不能用同一种“更谨慎”或“多搜索”指令解释：

| 题号 | 保存的来源与回复 | 已确认的问题 |
|---|---|---|
| 823d133a | `787ceaeb:14` 是 Developer Laptop (Mac)，规格写512GB，页面没有SSD尺寸选择控件；生成总结却写有250GB/500GB选项，Reader明确引用该总结回答 | 生成总结加入来源没有的控件和选项 |
| 18b91103 | 同一Mac配置页有 Optional Software / Adobe Photoshop；总结把页面称为 Adobe Creative Cloud，Reader随后建议在Creative Cloud页添加Photoshop | 生成总结混淆商品与页面身份 |
| 45d1e7f1 | `16eb5333:5` 的Justification没有required标记；总结承认没验证必填属性却仍给出该答案，Reader明确依赖总结忽略这个条件 | 请求属性没有得到证据支持 |
| 5b249b5c | 问Private Task，但保存的是 `52836f8d:4` 的 `problem.do` / Create Problem 页面，Reader回答Problem statement | 检索选择了不同表单，且总结错误地重命名了来源 |
| 756a7434 | 保存的任务描述列出创建用户、订购设备、创建硬件；总结和Reader将其扩展成通用HR/Employee Center流程 | 用通用流程替代当前工作流 |
| dbe1a814 | 问切换到Windows 8之后的标注；所选 `096432bf:24` 仍是Ubuntu checked=true、Windows checked=false | 选中了操作之前的状态，不能据此判断切换后的文案 |
| bf4f8b37 | 来源的SSD选项为250GB和500GB；Reader正文也说明没有1TB选项，最终却给UNKNOWN | 正文识别了错误前提，最终答案没有作出具体纠正 |
| 285db8ec | 问删除投资记录，所选 `f92c1020:43` 属于用户离职/删除用户的流程 | 相同删除页面不足以证明是相同失败原因 |
| 95ae824f | 问题要求英文数量，Reader推理得到three/two，最终输出 `3; 2` | 最终格式不符合问题要求 |

其中前三例说明生成总结会误导Reader，后几例说明只删除总结也不足以解决所有问题。
尤其是“找不到一个字段”和“完整的相关控件集合证明没有该字段”需要区分；不能将所有UNKNOWN自动改成否定答案。
当前系统提示已经要求对错误前提给出具体解释，这次没有修改提示、参考答案或评分规则。

检索记录中有8192次shell调用、3232次focused helper命令提及，其中1566次带
`--all-trajectories`，147次helper相关命令返回非零状态。命令计数不证明执行内容或证据质量，
这份导出也没有原始命令和输出，尚不能给147次失败指定一个共同原因。
错题组的attempt工具数中位数为46，正确题组为24；这是含题目难度差异的观察，不能据此推断少查一定更准。
后续检索改动应先验证来源页面、目标工作流和操作前后状态，再限制重复的全库搜索。

现在已修复 `evaluation/replay_reader.py` 的一个实际兼容问题：旧 `sources_only` 只识别
evidence-first 的分析标题，不识别本轮使用的 `## Unverified Retrieval-Agent Analysis`。
因此旧脚本对审计中的67份非空记忆会删除0段；修复后删除67段，原始来源项和213个截图路径项全部保留。
另7个样例本来就是空记忆。匹配只针对renderer生成项的开头，不删除原文内部提及相同标题的内容。
正式重放仍使用远端保存的原始messages和图片字节，不从审计文件重建评测输入。
34项相关测试通过；在20260910旧包加之前8个focused运行文件的隔离目录中，同样34项测试通过。
这些检查没有产生新准确率。验证记录在 `focused_sources_only_validation_20260913.json` 和
`focused_reader_replay_legacy_validation_20260913.json`。

本次远端只需覆盖/新增以下3个文件。harness用于补齐较早远端版本缺少的Reader检查点和空回复诊断；
其依赖的qa_eval_metrics、prompt_checkpoints、credential_pool与旧包一致，无需重传。

```text
evaluation/replay_reader.py
evaluation/harness.py
run_reader_replay_foreground.sh
```

随后修复了补跑启动脚本遗漏的凭据别名映射：与原评测入口相同，加载
`keys_pool/set_keys.sh` 后，将已有的 `OPENAI_API_KEYS / OPENAI_API_KEY` 作为
Reader、Judge对应变量的回退值；已设置的对应变量保持原值。
这项修复只需重新上传 `run_reader_replay_foreground.sh`，不改变保存的模型或重放身份。
25项启动脚本和Reader补跑测试通过，Bash语法检查通过，测试没有调用真实模型。
如果此前因缺少凭据失败，但已打印重放计划并创建目录，用相同参数加 `--resume`；
用户本次已经选定8并发，因此该目录恢复时继续传 `--concurrency 8`。

随后本轮Reader生成达到211/211，但有多次JSONDecodeError导致空回复，评分阶段出现
临时文件FileNotFoundError，并伴随两次Ctrl+C。日志不完整，不能判定最初的文件错误
由中断引起，也不能将请求错误归因于8并发。211/211说明每题结果都已通过Reader
检查点回调；空回复也会被保存，不能据此视为211次成功回答。

恢复补丁只需上传以下两个文件：

```text
evaluation/prompt_checkpoints.py
evaluation/replay_reader.py
```

JSON/JSONL写入成功后不再检查或删除已重命名的临时路径；失败时使用missing-ok清理，
清理的OSError不会遮蔽原始写入异常。对FileNotFoundError最多使用新临时文件写入3次，
等待0.5/1秒，并记录失败阶段。权限、磁盘空间等其他错误和中断直接传播；不会为重写
同一份数据而重新调用Reader/Judge。该容错处理没有证明远端最初的文件错误来源。

重放入口打印已复用、空回复、待补题数；生成后立即导出reader_outputs.jsonl，评分显示
独立Scoring进度与当前题号。恢复保留非空答案（包括UNKNOWN）和输出哈希匹配的评分，
只补空/缺失答案及缺失/失效评分。模型、提示、评分规则及运行身份计算均未改变。

60项相关测试通过，覆盖临时文件丢失、父目录消失、陈旧元数据、持续写入失败、清理错误、
Ctrl+C传播、评分失败恢复、提示检查点及已有分析器/启动脚本。另用补丁前的两个模块
生成旧检查点并模拟提交后的清理错误，验证新入口保留原fingerprint、两个已有评分，
只补一题空回复和对应评分。全部为本地模拟，没有调用模型或测出新准确率。

在远端项目根目录恢复本次已有输出：

```bash
RUN_DIR="$PWD/runs/upstream_gateway_enterprise_semantic_top10"
RUN_DIR+="_saved_focused_vision_20260912_081115_3186050"
bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_reader2_sources_only_20260913" \
  --selection all \
  --evidence-policy sources_only \
  --reader-model userprofile_reader_2 \
  --concurrency 8 \
  --resume
```

Reader仍为8并发，Scoring沿用原有逐题评分。JSONDecodeError的网关原因尚未确定，
本次补丁不改变请求参数或重试策略；若补跑后仍有空回复，会打印数量，最终按错误计分。

先固定Reader 2和当前211题检索结果做Reader-only试验。以下命令在远端项目根目录执行；
先做dry-run检查，不调用模型、不写输出目录：

```bash
RUN_DIR="$PWD/runs/upstream_gateway_enterprise_semantic_top10"
RUN_DIR+="_saved_focused_vision_20260912_081115_3186050"
SOURCES_DIR="${RUN_DIR}_reader2_sources_only_20260913"

python evaluation/replay_reader.py "$RUN_DIR" \
  --output-dir "$SOURCES_DIR" --selection all \
  --evidence-policy sources_only --reader-model userprofile_reader_2 \
  --concurrency 8 --dry-run
```

应看到 `selected_questions: 211`、`reader_model: userprofile_reader_2` 和大于0的
`changed_prompts` / `removed_analysis_items`。正式运行会调用Reader和Judge，复用全部检索结果：

```bash
bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "$SOURCES_DIR" --selection all \
  --evidence-policy sources_only --reader-model userprofile_reader_2 \
  --concurrency 8
```

它使用新的结果目录，所有题目都重新作答，包括原本正确的题目，因此可以检查退步。
与已有144/211逐题比较可以先看实际变化，但新harness的重试与随机采样也会影响结果。
如需判断删除总结本身的增量，再运行同一重放程序的original组：

```bash
CONTROL_DIR="${RUN_DIR}_reader2_original_20260913"
bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "$CONTROL_DIR" --selection all \
  --evidence-policy original --reader-model userprofile_reader_2 \
  --concurrency 8

python evaluation/analyze_evidence_results.py "$SOURCES_DIR" \
  --baseline-run "$CONTROL_DIR" --all-wrong-cases \
  --output focused_reader2_sources_comparison_20260913.json
```

两组Reader、Judge和运行实现相同，只有是否删除生成总结不同；一次对照仍有采样波动。
本轮没有运行新的远端评测，不能把这些代码验证或错因案例视为已达到更高分数。
