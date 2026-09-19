# 同一40题：条件核验实验A

更新于2026-09-14。实现与离线验证已完成；**真实40题评测尚未执行，没有新的准确率**。
本地没有原始运行目录和保存的完整提示/图片，执行需要连接保存该运行的服务器。

本次只做既定方案的A：使用原有记忆、检索总结、来源图、问题图和候选答案，
要求KEEP与REVISE都提供条件核验记录。B的Top-10补证和C的候选隔离尚未加入。
依据和后续设计见 `SEMANTIC_TOP10_NEXT_STEPS_20260914.md`。

## 实现与输出

新增入口为 `run_reader_review_conditions_foreground.sh`，运行
`evaluation/review_reader_conditions.py`，协议和属性检查在
`memory_modules/answer_conditions.py`。V2代码、启动脚本、结果目录和检查点保持原样。

- `kept_supported`：核验记录通过，保留原答案；依然可能存在语义误判。
- `revised_supported`：核验记录通过，应用改答，并用原Judge评分。
- `retained_unresolved`：保留原答案，明确记录证据缺口，不算核验通过。
- 无来源、协议无效或调用失败也保留原答案和原分数，继续计入分母。
- `format_only`只接受能机械验证等价的英文计数格式转换，单独统计。

条件至少覆盖对象范围、答案和问题明确要求的属性/时间/比较/计数等维度。
required、readonly等属性绑定到原始控件及其关联标签，缺失属性不能当成false。
工作流要求与UI必填分开，页面标题不能单独支持控件行为，
有范围的前提纠正需要反证和覆盖说明。保存的动作时序未知时不证明因果。
这些校验核对结构、出处、显式属性和最小覆盖，不证明自然语言结论蕴含关系。

每题至多2轮核验，补读原保存来源与协议修复共享第二轮，最多一次补读批次。
沿用8并发、Reader 2、20,000 completion token上限、300秒题目期限、180秒请求期限、
每轮2次传输尝试及SDK零重试。原有HTTP空正文诊断、检查点恢复逻辑继续使用。
不会因为某题是已知错题而触发核验或决定改答。

## 在原服务器运行

将新增文件放到远端原项目目录。先激活原来的 `tool_rubrics` 环境，确认 `RUN_DIR`
仍指向原focused + Reader 2运行，而不是任何review输出目录：

```bash
RUN_DIR="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/shisheng02/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050"
```

预检不调用模型、不创建结果目录、不读取密钥：

```bash
bash run_reader_review_conditions_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_conditions_dev40_20260914" \
  --compare-review-dir "${RUN_DIR}_review_dev40_v2_20260914" \
  --selection auto --sample-size 40 --sample-seed 20260914 \
  --reader-model userprofile_reader_2 --max-completion-tokens 20000 \
  --concurrency 8 --dry-run
```

预期源题211、路由154、选择40、可用来源38；比较目录同时验证原始结果哈希和40题ID集合。
若不一致，先查原始目录或版本，不更换样本来凑40题。

实际运行：

```bash
bash run_reader_review_conditions_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_conditions_dev40_20260914" \
  --compare-review-dir "${RUN_DIR}_review_dev40_v2_20260914" \
  --selection auto --sample-size 40 --sample-seed 20260914 \
  --reader-model userprofile_reader_2 --max-completion-tokens 20000 \
  --concurrency 8
```

新目录首次运行不加 `--resume`。中断或服务失败后，在相同命令末尾加 `--resume`。
已完成轮次、补读结果和评分会复用。比较目录的结果哈希也是恢复身份的一部分；
实验A期间不要同时恢复并改写该V2目录，A完成后可独立恢复V2的4题失败。
不要把A入口用于V2原输出目录。

## 结果判定

`aggregated_metrics.json`保留完整211题分母，并提供：

- `selected_sample`：相对原始25/40的改善、退步和净变化。
- `comparison_to_previous_review`：相对V2的26/40增量，避免重复计算此前那1题收益。
- `previous_wrong_keep_corrected_ids`：V2错误KEEP在A中改对的题目，位于上述比较字段下。
- `kept_supported_wrong_ids`、`retained_unresolved_wrong_ids`和未解决条件类型。
- `selected_by_revision_kind`：普通改答、前提纠正和格式转换分别改善/退步多少。
- `selected_original_correct_retention`：原正确样本的保留情况。
- 补读后支持性决策数、模型调用/token、失败、每题最近一次实际处理时延分位数及本次墙钟时间。

补读后通过核验不证明收益由补读造成；每题时延不包含并发排队，墙钟时间包含。
Judge只接收原评测输入和最终改答，不接收核验理由、旧答案或前次评分。
即使改答被判错也不会按gold自动撤回。未改答案沿用原分数。

只有净新增正确才表示准确率收益；把错误KEEP改名为unresolved只改善诊断。
这40题已经参与方法设计，只能用于开发验证。

## 已完成的本地验证

185项离线检查通过，其中新增31项；包含同样211/154/40/38数量结构的**合成夹具**，
通过真实启动脚本执行dry-run。它不是原始40题，没有调用远端Reader或Judge。
验证涵盖属性归属、缺失与否定、KEEP证据、任务与UI区别、时间条件、等价格式、
原文/总结/图像保留、选样不受标签影响、两轮共享预算、失败恢复、评分隔离及V2增量比较。
V2实现文件、原检查点相关依赖和历史交付物的哈希校验通过。
详情见 `semantic_top10_condition_review_a_validation_20260914.json`。
