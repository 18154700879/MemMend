# B1-Lite：2 道改善与 6 道保留错答

本文件补充退化题审计，避免只检查失败案例。来源为上传的 240 题导出；没有 Reader/Judge 调用，没有改分。截图仅有远端路径，不具备本地像素证据。

## 2 道得分改善

| 题号 | 旧答 → 新答 | 审计结论 |
|---|---|---|
| `4329b535` | Price, Quantity, and Weight → Image, Price, Quantity, Weight | 保存 Current Variations 表中 Image 单元格有 Upload Image，其他三列有空输入框。旧分析把可上传的 Image 排除在可补填列外，新答补上它，有明确文本依据。关键引用 S4.O678/O703/O716/O721/O724，来源 366f17da:35。 |
| `8f70bc0e` | Save Review → Reset | 按保存评分确为改善，但“位于 Previous 与 Delete Review 之间”是视觉关系。AX 顺序为 Back、Reset、Delete Review、Save Review、Previous…，不证明新答案的屏幕位置。需要截图 6ea56646/36.png，不能仅因匹配 gold 就宣布证据已经证明。 |

## 6 道 unchanged_wrong

| 题号 | 保留答案 | 观察与结论 |
|---|---|---|
| `0a4a47e6` | Most commented | 题目问论坛目录排序，来源 8012d4f3:2 是 /f/DIY 内帖子排序；S2.O41 的 Sort by: Hot、S2.O57 的 Most commented 属于错误对象。相关词存在不能消除来源错位。 |
| `4b0c5275` | Search | 题目声称进入 inline edit 后新出现 Search，但编辑前后均有该按钮。单引 S3.O67 只证明存在，不能证明由编辑动作新增。 |
| `6a2e74de` | true | 保存账户首页 Recent Orders 的 Ship To 列与收件人文字是真实的（S2.O129/O137 等）；题目是否专指 My Orders 页面有范围歧义。不能只按 gold=false 把保存文本的列抹掉。 |
| `a42071db` | zero | 两个保存 profile 侧栏 AX 均有 profile card 和 Toolbox 两个 Section，Toolbox 内链接不同。题目“额外 section”的视觉/语义口径未解决；原答案和 gold=one 均需更明确截图依据。 |
| `a62de1f1` | True | 观察到先进入商品再评论的路径，不证明不存在一步到评论的路径。现有局部引用 S2.O116/O120/O122/O124 不足以支持不能单击这一否定判断。 |
| `cdb47c5d` | Print receipt | S2.O72 确认 Print receipt 链接存在，但不能证明它是题目指定的“旁边第二个灰色按钮”。颜色、位置须看截图；也不能仅凭 ARIA link 角色排除按钮外观。 |

这些控制案例进一步说明：引用完整性、答案得分和证据充分性是三个不同检查结果。本轮只复现已保存得分；视觉题未做像素裁决。

## 优先补核材料

- `8f70bc0e`：`6ea56646/36.png`，改善题的工具栏位置。
- `eff00409`：`bfd28157/11.png`，退化题的工具栏位置。
- `dea446d0`：`78f5c752/6.png`，Reviews 面板与整页显示范围。
- `6a7f0d24`：原始 Judge 输入和判分理由（若有保存）；新答已经明确说 Summary 而非 Result，不能通过猜测 Judge 意图归因。

上述路径标识保存的 trajectory/state；导出只含远端引用，本轮没有查看这些截图。
