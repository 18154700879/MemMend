# 保存状态字段索引：离线实现与验证

新增独立模块 `memory_modules/abstention_state_index.py`。未接入 Reader、选择器或当前 v12，未修改既有方法文件，未发起模型、评分或检索请求。

## API 与输出边界

```python
from memory_modules.abstention_state_index import build_state_index
index = build_state_index(record, prompt)
```

`record` 只检查 question_id 与 prompt 一致；索引不读取问题文本、旧答案、gold、类别或分数。`build_state_index` 复用原始 source catalog、reference index 和 `build_packet` 校验保存图片/来源的一致性，返回一个可附加的数据索引，不替代原始包。`index_catalog(catalog)` 提供低层纯函数；调用者自行保留原图和原文。

输出包含来源/位置/原观察 SHA-256、明确对象身份、两端控件原文引用、字段名保留、显式值变化、只在第一次或第二次观察中记录到的字段名。原始图像 bindings 与哈希保留在高层返回值中；没有图片重编码、截图筛选或文件加载。坏的/空的原始包仍由已有校验器抛出 ValueError。

同对象身份要求同一轨迹、相同站点/端点和唯一的持久化身份参数组合，支持 `sys_id`、`sysparm_sys_id`、`sysparm_pworker_sysid`。参数顺序和 `sysparm_nostack` 等导航参数不影响身份；`-1`/缺失/重复参数、未解出的导航目标均省略。控件按文档与具名组件归属、唯一字段名称匹配，不按 AX node ID 配对。控件角色变化仍可保留同字段名称，但不自动赋予任何业务含义。

对两个相同名称表单（包括其中一个暂时为空）、多个输入文档、重复字段名、重复 ID、无法严格解析的属性采取保守省略。弹窗和导航控件不并入外层记录；任一侧出现 dialog/alertdialog（即使空弹窗），都禁止两端比较中的单边字段清单，共有字段和值变化仍可保留。动态 accessible-name 前缀只有在紧邻原始 LabelText 明确记录完全匹配的 note 和字段名时才去除。值未记录就是 unknown，不等于空字符串。

输出刻意使用 `only_in_first_observation` / `only_in_second_observation`，不声明“新增、删除、替换”；`action_alignment=unknown`，`causal_relationship_inferred=false`。不连续观测记录 position gap，不能据此归因某个动作。字段出现在 AXTree 不等于一定可见；各字段保留显式 visible 状态，缺失仍为 null。

## 全部保存 prompt 的覆盖

使用原始 Enterprise 来源 `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl`，211 题顺序本地读取约 3.38 秒：

| 指标 | 数量 |
| --- | ---: |
| 原始问题 | 211 |
| 通过原包校验 | 204 |
| 无原始来源 | 7 |
| 校验并保留的 source-image bindings | 509 |
| question-image bindings | 12 |
| 产生同对象对比的题 | 21 |
| 两次观测对 | 46 |
| 同名字段两端保留项 | 720 |
| 显式值变化项 | 26 |
| 单边观察字段项 | 18 |

这些是每题包中的出现次数，跨问题会重复引用同一保存状态；不是新增来源数或质量得分。主要省略原因：345 次状态缺明确对象 ID、27 次为非持久化身份、13 次导航目标未可靠解析。18 次可解析观测出现弹窗，禁止单边字段推断。保守覆盖只有约 10% 的问题，所以该工具不是完整的新 Reader 方案。

机器可核查结果：`analysis/abstention_state_index_offline_20260921.json`，保存 module/source 哈希、全部题的提取覆盖与 6 个指定保存案例的完整索引；题号仅用于审计追踪，不进入提取规则。

## 已核对的保存案例

| 案例 | 程序结果 | 原始证据核对 |
| --- | --- | --- |
| `11cc7ac2` | 识别 `3fafa5c3:69 → :70` 为相同 worker/record；State/Name/Message 都保留且值改变；Completion code 仅见于第二次观察 | State 为 Starting → Complete（S2.O69 / S3.O69）；两端 URL 的身份参数相同，只是顺序/导航标记不同。2 张源图都保留。 |
| `191184f3` | `110d48d3:50 → :51 → :52` 主记录的 Resolution code/State/Assigned to 保留；Duplicate of 的 combobox→searchbox 与 renderer 标签变化不会被当作换了字段 | Resolution code 两端均 Duplicate；主记录 Duplicate of 从部分输入 PRB004256 变 PRB0042568。预览弹窗的同名字段被排除。3 张源图保留。 |
| `c4c0e117` | `110d48d3:20 → :53` gap=33；Assignment group/Assigned to 保留，State 为 Assess→Closed；第二次观察多记录 Resolution code/Duplicate of | Assigned to 为同一值；Assigned group 两端没有显式 value，保持 unknown，未伪造空值。只报告观察差异，不称中间动作导致新增。4 张源图保留。 |
| `12f8cfd2` | 在有明确记录身份的已存硬件状态间配对，保留 State 字段及其值；无动作/规范推断 | 能用于定位“字段仍存在”的证据，不回答 offboarding 应该设什么状态。13 张源图保留。 |
| `329742b1` | 不产生 pair | 只有一个新建表单状态，sys_id=-1；不能伪造前态。1 张源图保留。 |
| `50bfa714` | 不产生 pair | 列表页面没有明确记录 ID；相同 Assets 标题不作为记录身份。排序行问题应依靠原图/组件判断。2 张源图保留。 |

## 测试与剩余限制

`tests/test_abstention_state_index.py` 的 **17 个离线测试通过，另经独立复跑确认**，覆盖值变化与名称保留分离、worker 参数、编码伪身份、跨轨迹/记录隔离、角色/ID变化、重复字段、弹窗/多文档、同名空组件、严格属性解析、未知值、截断/无锚点、省略策略、图片与原包不变、gold/分数/旧答案不影响索引。新增独立测试包含 dialog/alertdialog × 前后侧 × 空/带字段共 8 个弹窗子例，以及第二侧重复名称/ID、高层原始 prompt 截断标记。

这只是可复查的观察索引。独一字段名加组件路径仍不构成对应用语义的证明；隐藏页签、异步加载、权限/视图变化可能改变“本次记录到的字段”，所以单边出现不能转译成真实新增/删除/替换。没有读取未保存页面或动作时序，也不补齐证据缺口。

完整索引会重复保留两端引用和字段值，不能未经预算设计就整段塞入未来模型请求；未来若采用，应在保留原包和截图的前提下只附加相关、仍可溯源的比较项。当前不修改 v12，也不承诺该索引比 v12 最终结果更好。
