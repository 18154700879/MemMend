# semantic_top10 第一阶段：有来源约束的答案核验

这是 `SEMANTIC_TOP10_NEXT_STEPS_20260914.md` 中优先方案的实现。复用 focused 的144/211
（68.25%）运行，保留候选答案、原始来源、检索总结与图片，增加一次独立核验实验。
不重新生成候选答案、不运行检索。Reviewer 默认继承来源运行保存的 Reader 配置；
这个参照运行的审计配置为 Reader 2。模型调用与准确率尚未在远端验证，不能承诺达到80%。

## 实际变化

- 核验输出 `KEEP`、`REVISE` 或 `NEED_EVIDENCE`。只有通过引用、范围与格式检查的
  `REVISE` 才能替换原答案。每条依据必须引用原始 trajectory 和状态位置，并给出可匹配的原文。
  检索总结仍提供背景，但不能充当原始观测；任务定义只能支持预期步骤，不能证明执行成功。
- 前提纠正需要矛盾证据和范围完整性说明。展开控件的完整集合检查会核对选项数量；变化题
  要求引用相邻且身份一致的前后观测。缺少标记、没有检索命中都不能直接证明“不存在”。
- 最多一次本地补证批次，每批最多4个控件或状态读取，之后最多再核验一轮。读取仅限该题
  已保存的记忆；没有的邻接状态会明确标成缺失。不会扫描其他题的记忆或重新搜索100条轨迹。
- 服务失败、无效JSON、引用不成立、补证后仍不确定，都保留原答案及其原评分。
  辅助阶段不会产生新的空答案。原本空白或UNKNOWN的题也必须取得有效证据才能修改。
- 修改后的最终答案单独交给原 Judge；不把候选答案、核验JSON或验证意见交给 Judge。
  未改答案复用原评分。即使新评分更低也不自动撤销修改，结果会如实记录误改数量。

这些检查验证来源和结构，**不证明语义蕴含**。对象是否真的相符、原文是否充分支持结论、
完整页面是否足以支持否定结论，仍部分依赖核验模型。所谓“完整”只描述已保存的快照，
不代表隐藏控件、关闭的下拉列表或其他分页已经被观察。不能把检查通过当作准确率保证。

首版还有两项明确边界：截图会按原始消息保留，但不能仅凭未建立文本来源的视觉判断通过
修改；保存记忆里的动作时间方向不明时不会推断因果。缺失的页面、控件与跨页面变化需要后续
状态索引阶段处理。第一阶段本身不会加速新问题的原始检索。

## 远端增量文件

运行只需新增3个文件，按同名路径放入仓库：

```text
memory_modules/answer_verification.py
evaluation/review_reader.py
run_reader_review_foreground.sh
```

复用现有 `evaluation/replay_reader.py`、`evaluation/harness.py`、
`evaluation/prompt_checkpoints.py`、`memory_modules/focused_search.py` 和 `action_timing.py`；
这些是上一版 focused/replay 已有的依赖。本次没有修改它们，也没有增加包依赖。
核验脚本使用原有 `keys_pool/set_keys.sh`，优先保留 Reader/Judge 专用变量，未配置时回退到
已有的 `OPENAI_API_KEYS` / `OPENAI_API_KEY`。无需更换 key 变量。

增量包为 `semantic_top10_answer_review_update_20260914.tar.gz`，包含上述3个运行文件、
本说明、设计状态、离线验证报告与文件校验清单。上传到远端仓库根目录后可执行：

```bash
tar -xzf semantic_top10_answer_review_update_20260914.tar.gz
sha256sum -c SEMANTIC_TOP10_REVIEW_UPDATE_SHA256SUMS
```

本地新增测试位于 `tests/test_answer_verification.py`、`tests/test_reader_review.py`、
`tests/test_reader_review_launcher.py`，共用 `tests/review_fixtures.py`。远端运行不需要上传测试。

## 先跑固定开发样本

在远端项目根目录设置原始68.25%运行的路径。两行拼接避免把换行混进路径：

```bash
RUN_DIR="$PWD/runs/upstream_gateway_enterprise_semantic_top10"
RUN_DIR+="_saved_focused_vision_20260912_081115_3186050"
```

先检查输入、模型、样本数量及预算；这一步不需要凭据、不写文件、不调用API：

```bash
bash run_reader_review_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_dev40_20260914" \
  --selection auto --sample-size 40 --sample-seed 20260914 \
  --concurrency 8 --dry-run
```

开跑命令：

```bash
bash run_reader_review_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_dev40_20260914" \
  --selection auto --sample-size 40 --sample-seed 20260914 \
  --concurrency 8
```

`auto` 使用问题文字、图片是否存在、候选答案和来源解析异常决定是否核验；
题号、`-abs`后缀、category、gold和原评分都不参与路由或模型输入。
样本按问题文字、图片标识和固定seed的哈希选取。同样的输入会一起入选，所以重复输入
可能使实际样本略多于40。`--selection all` 可以改为统一核验所有题，须使用新的输出目录。

默认参数如下：

| 参数 | 默认行为 |
|---|---|
| `--concurrency 8` | 本进程统一最多8个核验任务，第二轮也使用同一限制；候选 Reader 已复用，评分随后进行 |
| `--question-timeout 300` | 每题辅助核验阶段的期限，排队时间不计入 |
| `--request-timeout 180` | 单次核验请求期限 |
| `--transport-attempts 2` | 每次启动、每轮最多2次传输尝试；SDK内部重试为0 |
| 模型、采样参数、回答token上限 | 继承来源运行；不因为增加核验而降低原 Reader 的生成预算 |

两轮合计每题每次启动最多4次模型请求，同时受整题期限约束。失败后的显式恢复可继续补跑，
累计请求与token会保留。40题按8并发和每题300秒估算，核验阶段预算约25分钟；
评分、文件写入与取消清理另计，实际时间写入结果。这里的期限仅用于新增核验，未修改原检索
的1200秒配置。若核验超时过多，可在恢复命令里调高这两个期限，同时观察收益与成本。

## 恢复与全量确认

中断后，或核验服务恢复后，在相同命令末尾加 `--resume`：

```bash
bash run_reader_review_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_dev40_20260914" \
  --selection auto --sample-size 40 --sample-seed 20260914 \
  --concurrency 8 --resume
```

完成的KEEP、REVISE和无效模型决策都复用；只补未完成或服务失败的请求，不按新旧正确率
选择重跑。第一轮已经返回时，其原始输出会立即保存，第二轮超时或中断后只补第二轮。
评分也逐题保存，评分阶段中断不会重跑核验。HTTP 400/401等错误在单次启动中不自动重试，
修正外部配置后可通过 `--resume` 再试。

运行时并发、期限与传输尝试上限可以在恢复时调整，并写入调用记录。原始文件、模型生成参数、
样本选择、核验协议或相关代码改变时，恢复会拒绝混用结果，要求新的输出目录。
同一个输出目录由一个运行进程使用。

开发样本确认后，完整配对实验使用新的输出目录，不传 `--sample-size`：

```bash
bash run_reader_review_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_all_20260914" \
  --selection auto --concurrency 8
```

这仍然是复用已保存检索与候选答案的配对实验。开发样本和看过的案例不能当作独立泛化证据。
全量分母保持211，未触发、没有证据或服务失败的题均保留在分母里。

## 查看结果

- `aggregated_metrics.json`：总分、原正确数、新正确数、`improved`、`regressed`、
  `net_correct_change`、提议修改数、拒绝数、实际修改数、空答案、失败、请求和用量。
  例如新增8道正确、误改3道时只计净增5道，不计成8道提升。
- `review_outputs.jsonl`：原答案、各轮核验输出、检查结果、本地补证和完整传输尝试记录。
- `per_question.jsonl`：保留所有原题及证据的最终配对结果。
- `review_checkpoints/` 与 `score_checkpoints/`：逐题恢复信息；原始运行文件不被覆盖。
- `answer_review_manifest.json`：来源文件和实现哈希、继承的配置、每次启动的运行预算。

HTTP解析失败记录状态码、规范化Content-Type、响应字节数、响应类型及请求ID的哈希。
不会记录错误响应正文或完整请求头。Reader空choices、空响应和HTTP非JSON响应分别记录；
模型返回了文字但不符合核验JSON协议会记成 `invalid_review`，不会混为网络JSON错误。

逐题原有 `usage` 保持候选 Reader 的用量，新增用量位于 `answer_review.additional_usage`；
汇总 `tokens` 分列 `baseline_reader`、`reviewer_known` 和 `combined_known`。
KEEP的核验也计费，所有传输尝试累计统计。没有返回usage的请求计入 `attempts_without_usage`，
不能把这部分当作0消耗。汇总不包含原始检索和Judge成本。

## 离线验证

验证使用本地Python 3.11、OpenAI Python SDK 2.54.0及模拟HTTP传输，没有真实模型调用。
测试覆盖来源/控件范围、元数据隔离、原图保留、错误前提、前后状态、错误JSON、HTTP重试次数、
统一8并发、取消清理、第一轮和评分恢复、样本分母以及如实保留退步结果；相关旧流程也做回归检查。
实际测试数量与代码哈希见 `semantic_top10_answer_review_validation_20260914.json`。

对本地审计文件的74个案例做了结构检查：67个非空记忆均能解析，共213个状态来源，
未发现跨度数量或状态引用冲突；其余7个没有记忆。这是解析兼容性检查，没有重新判断这些题，
也没有验证图片中的视觉细节或产生新准确率。
