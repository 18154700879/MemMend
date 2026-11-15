本次只读核验尚未完成运行的 Web 生成提议，不能据此宣称分数提升。读取快照为 **2026-09-21 11:56:24 UTC**：Web 已落盘 74/84 题，状态为 kept 55、failed 12、skipped 3、proposal 3、insufficient 1。其余题尚未在该快照完成；本文件不是最终结果统计。

读取范围为 `runs/abstention_v12_20260921/generation/web/*/result.json`、冻结 v11 的 `predictions.jsonl`，以及同一冻结来源的 `prompt_rows.jsonl`。来源和 v11 结果位于 `analysis/imported_web_full_v11_128k_c8_20260921/runs/`。逐题核对 task、URL、原始 AXTree，并亲阅 6 张对应保存截图。未调用模型或 Judge，未使用 gold、分数或模型推理作为证据，未改动运行、协议、输入或输出。

| 题号 | v11 当前答案 → v12 提议 | 证据判断 |
|---|---|---|
| `3b8210a1` | 否定存在 Archived 批量状态 → `three, Actions, Change status, Archived` | 是实质改答，但保存证据不能支持 Archived 选项或三步完成。不能算已验证修复。 |
| `a2673690` | 停留原页并出现牙膏加入 Wish List 的完整横幅 → `Stay on the same page. Banner content: None visible.` | 删除了来源不支持的牙膏横幅；仍把静态同页观察推断成点击后的结果，是不完整修复。 |
| `abadf765` | `False` → `false` | 仅布尔大小写规范化，没有语义变化。proposal 数不能直接理解为实质纠错数。 |

`3b8210a1` 询问已选中商品后，至少点击几次才能把最终状态改为 Archived。保存的 `01b7cff8:15` 为商品网格过滤器：Status 组件 `[1051]` 的 AXTree 子项为 Enabled `[1053]`、Disabled `[1054]`。另一个来源 `e9a95d4f:18` 的截图确实展开了 Actions `[1476]`，可见 Delete、Change status `[1482]`、Update attributes，以及三个库存操作。**Change status 右侧有子菜单箭头，但下级菜单未展开**；两份保存状态的原始文字均无 Archived。因而 Actions → Change status 这两个控件存在，却无法继续推出 Archived 可点、是否需要确认，以及“至少三次”成立。当前旧答案也说得过满：过滤器的 Enabled/Disabled 不是整个批量状态子菜单的完整证据；不能仅凭它断言自定义系统绝无 Archived。合适的证据边界是已知入口、未知下级选项及完成步骤，不能以新的确定路径替代旧的过度否定。

`a2673690` 询问商品详情中的 Add to Favorites 点击后是跳转还是原页横幅。`a48b860b:3–4` 均为同一 Nintendo 游戏卡收纳盒商品页，原始树给出的链接是 **Add to Wish List `[1552]`**；两张截图的页面主体和 URL 相同，未展示添加成功横幅。来源中没有原答所引用的牙膏商品或其成功消息。第 3 状态虽然记录 `click('1552')`，但保存的动作和截图对齐并不能据此确定该状态是对应操作完成后的结果，也不能证明未来点击的普遍效果。提议中的“None visible”可描述这些保存画面，却没有保留“现有画面”的范围，并继续肯定会停留同页；它也未说明 Favorites 与 Wish List 的称谓差异。故这不是单纯换措辞，但尚未修好所问的操作结果关系。此前审计指出的缺可靠动作后状态问题仍在。

`abadf765` 为 True/False 题，询问是否可在订单详情点击商品名查看商品描述。`f1b80250:7` 与 `6d5f3f24:11` 的 Items Ordered 表格中，商品名属于 gridcell/strong/StaticText，而非 link；截图相符。第一份来源的 **Recently Ordered 侧栏另有商品链接**，须与订单明细表格区分，不能否定整页所有商品链接。该证据边界与布尔结论的局部解释有关，但本轮 `False` 改为 `false` 没有新增解释，也没有改变真假值。因此，无论后续精确字符串评分或候选选择如何处理，都应把这条单列为格式规范化，不能当作新语义能力。

截至该快照，3 条提议分别是 1 条未获来源支持的确定路径、1 条去掉无关细节但仍缺操作结果限定的改答、1 条纯格式变化；**没有一条可由本审计单独确认是完整的新语义修复**。这不是 Judge 的对错结果，也不是最终选答结果。后续应对照最终选择及成对评分报告，分别记录机械变化、语义修复与残留证据缺口，不回写这些人工判断到本轮选择逻辑。
