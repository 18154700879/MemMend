# B1-Lite：45 道校验拒绝案例审计

数据文件：`web_b1_lite_diagnostic_cases_20260917T095945_229329Z.json`。所有 45 道 `invalid_review` 均已逐案读取，包括实际 `attempts.response_raw`、proposal、问题格式及已保存引用。全部是 transport `ok` 后被校验拒绝；这组不是调用超时。

**这里同时存在协议输出错误、校验规则误拦和答案语义错误。放宽格式不能直接解释为提分。** 本审计没有修改任何实验输出，没有调用 Reader/Judge，拒绝答案仍然保持原始评分。

## 数量与互斥主类

45 道题产生 52 个错误标签；错误标签计数重叠，不能相加当题数。下表主类互斥，总数为 45。

| 主类 | 题数 | 说明 |
|---|---:|---|
| decision错位 | 17 | 仅保义规范化decision；冲突不能选边 |
| 答案包装/花括号 | 10 | 完整boxed可解包；字面花括号应保留 |
| 引用别名/类型 | 5 | 明确别名协议，不能删除/编造引用 |
| 重复引用 | 2 | 稳定去重；仍需检查答案语义 |
| 非单一JSON | 5 | 唯一完整JSON可提取；纯解释不能补造refs |
| 引用超过8条 | 3 | 检查全部现有引用；不能任意截断到8条 |
| 仅引用动作 | 1 | 动作计数与最短路径证据另行判断 |
| 数字+名称格式 | 2 | 按问题允许数字前缀+名称列表 |

原始错误标签：`invalid_decision=17`、`invalid_answer_fields=10`、`invalid_choice_format=5`、`unknown_citation_reference=6`、`duplicate_citation_reference=2`、`invalid_review_json=5`、`invalid_citation_references=3`、`invalid_answer_kind=1`、`observation_reference_required=1`、`invalid_english_number_format=2`。

## 17 个 invalid_decision 实际是什么

不是大小写。模型把答案或答案类型填进了 decision：`False×2`、`Yes×2`、`A×2`、`C×4`、`D×2`、`click×1`、`premise_correction×4`。另外 23 个正常解析对象使用 `ANSWER`；5 个未解析为单一 JSON。40 个已解析对象全部有非空 answer，不能归因为没有生成答案。

可仅在不改变答案含义时规范化：decision 与 answer 重复、choice 字母与完整选项文本一致、或将错位的 `premise_correction` 移到 answer_kind。`06e965cf` 的 decision 是 A、answer 是 B，存在明确冲突；审计保留拒绝，不能因为 gold=B 就选 answer 字段。

## 明确的输出契约和校验问题

- 10 个 `invalid_answer_fields` 中：7 个完整 `\boxed{...}` 包装、2 个 JSON 将 `\b` 解码成退格后形成的 U+0008+`oxed{...}` 包装、1 个合法查询文字花括号。题目要求 boxed、系统要求不要 boxed，导致可预见的格式冲突。完整外包装可由程序无损去除；不能全局删除花括号。
- `0574c69a` 的 `author:{author_name}` 是问题中的字面语法，程序因禁止任何花括号而拒绝。允许字面花括号不会证明该纠正语义充分；此题需要 LLM Judge，审计未评分。
- `40758d8b` 明确要求三个选项，候选 `A,B,F` 符合题目与 `mc_choice_set_match`，但 `_format_errors` 只允许一个选项字母；另外它有13条有效引用，同时被8条上限拒绝。
- `a59d50f7` 的 `three, Proceed to Checkout, Next, Place Order` 符合“英文数字+名称列表”，却被当成纯英文数字拒绝。`b5a25676` 的 `3, Submissions` 还需把显式数字3规范为three；不能仅移除数字格式检查。
- 复合格式问题还被其他早期错误遮住：解包或提取JSON后，`1b43f7df`、`bdf0e84b`、`ee68431d`、`6a5bbcdb` 也触发同一错误。
- 2 个重复引用可稳定去重，但 `e71f7c92` 的答案仍是错误的 `Save`，并非所问 `Edit biography`。引用去重是语法修复，不是答案纠正。
- 5 个非单一JSON中，`6a5bbcdb`、`dae9f7e9`、`f13eb38d` 含唯一完整 JSON，可在没有竞争答案的条件下确定性提取；`31f146ba`、`9cae869c` 只有解释与boxed答案，不能凭空构造refs。

## 引用需要区别处理

- `10003186` 的 `Image.Toolbox`、`2ee130d2` 的 `S3.Image`、`6feb33d4` 的 `S2.Image`、`f61a096f` 的 `Image` 是4个图片引用别名案例。图片确实在输入里，但没有对应可用的程序引用协议。不能把图片主张随意绑定到一条无关AXTree文本，也不能直接删除未知引用。
- `c36b0d68` 的 `S2.S1` 是未知字段/别名，无法只凭字符串证明其意图。
- `99b6e22f` 的 `S3.O815`、`S7.O754` 把AXTree控件ID当成了索引行号。相同source内可定位到 `S3.O113`（控件815，Edit）和 `S7.O73`（控件754，Ship）。这是可诊断的别名混淆；如支持转换，需明确唯一source+control_id条件并记录映射。该题候选C按原选择题评估仍错，转换引用也不会纠正答案。
- `40758d8b`、`8cb3280c`、`90dc7e66` 分别引用13、16、9条，全部可解析。固定8条上限误拒了较长列表证据。可设计较宽但有限的引用数量契约；不要为了通过校验任意截断有效引用。
- `99fa7c96` 七个真实动作引用给出seven，但缺少观察引用而被拒。对于“最少动作”题，动作序列能证明存在一条路径，不能单凭执行轨迹证明最短路径；这不是简单语法别名问题。

## 纯离线规范化与评分对照

所有规范化规则只读当前回答、引用及问题的格式要求；不读取gold、不按question_id修答案。逐案规则和结果保存在 `invalid_cases.json`。规范化仅在内存中执行，然后调用未修改的现有validator。

| 对照口径 | 题数 | 原来正确 | 候选正确 | 改善 | 退化 | 净变化 |
|---|---:|---:|---:|---:|---:|---:|
| 通过现有校验的规范化候选，仅非LLM题 | 19 | 16 | 13 | 1 | 4 | -3 |
| 全部可本地评分候选，仅答案文本诊断 | 37 | 32 | 30 | 3 | 5 | -2 |

第一行另有6个通过格式/引用校验的候选需要LLM Judge，未评分；全部45题中共有8个LLM评估案例未评分。25道可通过现有validator，20道仍因引用、冲突或格式规则被拒。第二行包含仍被拒、纯解释和decision冲突案例，仅为答案文本质量观察，不能当成可应用的修复方案或正式新分数。

第一行唯一改善为 `be541aa6`；四个退化为 `07fff330`、`5387d23d`、`e71f7c92`、`f13eb38d`。第二行另外出现 `6a5bbcdb`、`bdf0e84b` 的候选改善，但还被复合格式规则拦住；另有 `99b6e22f` 的错误候选。

`90dc7e66` 候选列出9个列名，而gold仅要求Name、SKU、Attributes。原始 `norm_phrase_set_match` 实现检查所需短语是否出现，不拒绝额外列名，所以本地评估给True；这个结果不代表答案范围精确。

8个LLM案例保持未评分。尤其 `1d864942` 的Yes、`4cb090a9` 的click、`81180ae9` 的独立地址推断、`f078f429` 的页面范围解释，仍有明显的错误前提/行为证据风险；`57817b87` 的纠正则有不同情况。不能把规范化成功统一称为“有证据的纠正恢复”。

## 可复用修改方向

1. 统一模型输出契约：程序负责boxed包装；对完整重复包装、稳定重复refs和不冲突的字段错位做确定性规范化，记录原文与转换。
2. 按题目要求区分单选、多选、纯计数、计数加名称、自由文本；合法字面花括号不应被boxed包装规则误伤。
3. 为实际提供的图片设计程序拥有的来源引用，或明确告诉模型可用图片引用ID；不要要求它把视觉事实硬塞进无关文本行。
4. 处理长列表的有效引用上限与明确的AXTree别名转换；仍保留未知引用、竞争答案、缺少可读来源的拒绝。
5. 将语法通过率和答案正确率分开评估。上述无需新增模型修复轮，但已有样本说明仅放宽校验可能引入退化；不能直接重写既有分数。

## 45题逐案索引

“通过”仅指本审计的保义规范化后通过未修改validator；未评分均为LLM题。原→候选为离线答案文本评分，所有正式结果保持未变。

| question_id | 主类 | 规范化后现校验 | 本地评分 原→候选 | 剩余错误/说明 |
|---|---|---|---|---|
| `00aa905a` | decision错位 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `0574c69a` | 答案包装/花括号 | 仍拒绝 | 未评分（LLM） | invalid_answer_fields |
| `06e965cf` | decision错位 | 仍拒绝 | 1→1 | invalid_decision |
| `07fff330` | decision错位 | 通过 | 1→0 | 仅格式/引用通过，语义未自动证明 |
| `0c6b0c60` | 答案包装/花括号 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `0fe2c676` | decision错位 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `10003186` | 引用别名/类型 | 仍拒绝 | 1→1 | unknown_citation_reference |
| `10466872` | 重复引用 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `1b43f7df` | 答案包装/花括号 | 仍拒绝 | 1→1 | invalid_english_number_format |
| `1d864942` | decision错位 | 通过 | 未评分（LLM） | 仅格式/引用通过，语义未自动证明 |
| `238c3621` | 答案包装/花括号 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `2ca2d443` | decision错位 | 通过 | 0→0 | 仅格式/引用通过，语义未自动证明 |
| `2ee130d2` | 引用别名/类型 | 仍拒绝 | 1→1 | unknown_citation_reference |
| `31f146ba` | 非单一JSON | 仍拒绝 | 1→1 | no_complete_machine_readable_answer_and_refs |
| `40758d8b` | 引用超过8条 | 仍拒绝 | 1→1 | invalid_choice_format,invalid_citation_references |
| `48ab5c3d` | decision错位 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `4cb090a9` | decision错位 | 通过 | 未评分（LLM） | 仅格式/引用通过，语义未自动证明 |
| `5387d23d` | decision错位 | 通过 | 1→0 | 仅格式/引用通过，语义未自动证明 |
| `549c0657` | decision错位 | 通过 | 未评分（LLM） | 仅格式/引用通过，语义未自动证明 |
| `57817b87` | decision错位 | 通过 | 未评分（LLM） | 仅格式/引用通过，语义未自动证明 |
| `6a5bbcdb` | 非单一JSON | 仍拒绝 | 0→1 | invalid_english_number_format |
| `6cb662d7` | 答案包装/花括号 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `6feb33d4` | 引用别名/类型 | 仍拒绝 | 未评分（LLM） | invalid_answer_kind,unknown_citation_reference |
| `7c8efee5` | 答案包装/花括号 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `81180ae9` | decision错位 | 通过 | 未评分（LLM） | 仅格式/引用通过，语义未自动证明 |
| `8cb3280c` | 引用超过8条 | 仍拒绝 | 1→1 | invalid_citation_references |
| `90dc7e66` | 引用超过8条 | 仍拒绝 | 1→1 | invalid_citation_references |
| `96497069` | 答案包装/花括号 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `99b6e22f` | decision错位 | 仍拒绝 | 1→0 | unknown_citation_reference |
| `99fa7c96` | 仅引用动作 | 仍拒绝 | 1→1 | observation_reference_required |
| `9cae869c` | 非单一JSON | 仍拒绝 | 1→1 | no_complete_machine_readable_answer_and_refs |
| `a59d50f7` | 数字+名称格式 | 仍拒绝 | 1→1 | invalid_english_number_format |
| `b5a25676` | 数字+名称格式 | 仍拒绝 | 1→1 | invalid_english_number_format |
| `bdf0e84b` | 答案包装/花括号 | 仍拒绝 | 0→1 | invalid_english_number_format |
| `be541aa6` | decision错位 | 通过 | 0→1 | 仅格式/引用通过，语义未自动证明 |
| `c36b0d68` | 引用别名/类型 | 仍拒绝 | 1→1 | unknown_citation_reference |
| `c39f6edf` | decision错位 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `c56e69ca` | decision错位 | 通过 | 0→0 | 仅格式/引用通过，语义未自动证明 |
| `dae9f7e9` | 非单一JSON | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `e71f7c92` | 重复引用 | 通过 | 1→0 | 仅格式/引用通过，语义未自动证明 |
| `edea0219` | 答案包装/花括号 | 通过 | 1→1 | 仅格式/引用通过，语义未自动证明 |
| `ee68431d` | 答案包装/花括号 | 仍拒绝 | 1→1 | invalid_english_number_format |
| `f078f429` | decision错位 | 通过 | 未评分（LLM） | 仅格式/引用通过，语义未自动证明 |
| `f13eb38d` | 非单一JSON | 通过 | 1→0 | 仅格式/引用通过，语义未自动证明 |
| `f61a096f` | 引用别名/类型 | 仍拒绝 | 1→1 | unknown_citation_reference |

实际应用修改：0；Reader调用：0；Judge调用：0；正式分数变化：0。
