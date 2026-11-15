建议在可靠同记录比较紧凑化之后，单独增加一个很小的**单状态关系索引**。优先提取“字段的原始标记”和“明确指向某字段的控件”，再扩展独立计数组。它应帮助 Reader 检查题目条件，不替模型生成前提错误结论，也不因为 abstention 标签而运行。

本次只读复核了当前 Enterprise 既有审计、source catalog/tree 代码和指定类型的原始保存状态，未调用模型、未改冻结代码。题号仅用于下面的离线实例定位；评分只用来选择正常题反例，不进入索引或规则。原始来源为 `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`，基线为冻结 v11。

| 优先级 | 统一可提取事实 | 当前错误的例子 | 明确边界 |
|---|---|---|---|
| 1 | 同字段的 accessible name、原始 required/disabled/readonly 属性，以及紧邻唯一 LabelText 中的 note | `45d1e7f1` 的 Justification、`eb8cf28b` 的 Planned start date、`a58c5548` 的共有必填/只读条件 | 标记未出现表示 unknown，不等于 false；clickable 不等于可编辑，disabled 不应直接改名为 readonly。 |
| 1 | 控件名明确写出 `for field: X`，并在同文档/组件内匹配唯一字段 X；或有唯一且显式的 controls/owns 目标 | `329742b1` 把 Assignment group 的 preview 借给 Configuration item | 只报告已记录归属，不推断“新出现”、右侧顺序或第五个。无名字的图标仍需原图。 |
| 2 | 每个独立 tablist、radiogroup、明确 editor 局部容器的成员与 observed count | `bdfef1b9` 相加两个 tablist；`50bfa714` 把 Condition 2 当第二条 sort | source 内节点实例是计数单位，不能按相同组名合并；提取数不是 UI 完整性证明。 |
| 2 | 静态文本叶节点的角色、所属规格列表，以及独立的真实输入/选项组 | `823d133a` 把 512GB 固定规格当可选 SSD 容量 | 可说该值来自 StaticText；不能由未提取到输入组就生成“全站不可配置”。 |

**三个主例。**

`329742b1` 的 `16eb5333:10` 中，Configuration item `[a298]` 的值为 IP-Router-3，紧邻按钮 `[a301]` 明示 `Look up value for field: Configuration item`。另一个字段 Assignment group `[a484]` 的 lookup `[a487]`、preview `[a492]` 都在名字中指向 Assignment group；Model 的 lookup/preview 同样指向 Model。用 `source + document/frame + component + exact canonical field name` 匹配这种明确目标，可以阻止跨字段凑数。这是归属证据，不能仅用 AXTree 顺序证明哪个按钮在视觉右边第几位，也不能用单张后态证明按钮是填写后新增。

`823d133a` 的 `787ceaeb:14` 在 Technical Specs 列表 `[a156]` 的 listitem `[a160]` 下显示 `StaticText '512GB PCIe-based flash storage'`。实际可选控件来自另一组 Optional Software（Adobe Acrobat、Adobe Photoshop、Eclipse IDE），还有 Quantity 的选项。不能把一页“确有可选项”当成 SSD 有可选容量；也不能把静态规格本身包装为容量 radiogroup。最小事实是保留原文、StaticText/listitem 角色、规格块与可选软件组的不同归属，不必做通用技术规格语义抽取。

`50bfa714` 的 `49f98e9e:5–6` 同时包含：filter 字段 `[a1153]`、其 `Operator For Condition 1`；sort 字段 `[a1279]` 的完整名称 `Order results by the following fields. Acquisition method`，其 operator `[a1368]` 写 `Operator For Condition 2: Acquisition method a to z`。同状态 live region 还记录 `New sort order condition added, 1 of 1`。这些证据支持区分一条 filter 和一条 sort，**Condition 2 是总条件编号，不是第二个排序字段**。嵌套 table/row 只是布局包装，不能直接按所有 row 节点计数。初步只针对有明确排序字段名称/标题且能定位同局部容器的 picker/operator 输出结构片段；配对不唯一就不归纳行数。原始公告单独标为 announcement，不把它当成动作发生或完整计数的唯一证明。

**正确题必须保留直接答案。**

| 已保存正确普通题 | 同样机制下的正面证据 | 应防止的过度否定 |
|---|---|---|
| `0d07143c`：默认 sort 字段，原答 Acquisition method | 与上述 `50bfa714` 是同一份 `49f98e9e:5–6`；只问现有 sort 行的默认字段，不要求第二行 | 索引不能看到 Condition 2 的歧义就否定整个排序功能；应仍支持唯一 sort 字段的正常回答。 |
| `106c321b`：iPad 颜色/容量组合，原答 six | `91870469:20` 的颜色 radiogroup `[a172]` 有 Space Grey/Silver；存储 radiogroup `[a195]` 有 128/256/512 GB | 这些是真实独立选项组，不能套用 MacBook 的“只见静态规格”。索引报告 2 和 3 组内选项；组合约束或动态可用性仍不能脱离页面推断。 |
| `2e90de97`：不可修改字段，原答 Number, State | `f92c1020:43` 的 Number `[a188]`、State `[a200]` 各自前一 LabelText 都有 `Read only - cannot be modified`；State 同时 disabled=True | Number 仍标记 clickable，不能据此说它可修改；原始 readonly note 是独立重要证据。 |
| `3a131a42`：Incident 中独有的单词必填字段，原答 True | Incident 的 Caller 有独立 mandatory note 和带相同提示的 accessible name；Short description 也明确 required。Change 的 Justification 没有该标记 | 不能因为某些题把普通字段误称 mandatory，就统一否定必填字段；也不能把“字段存在”“为空”和“mandatory”合成一个猜测。 |

另一个已有局部正例是 `93d0613b`：虽然其旧答案评分有未解决问题，保存 Caller 图中确实存在 lookup、open/show record、preview 三类控件。不能为了拒绝“第三个”或“新增”前提，否定实际存在的控件。普通题 `6cb8ce37` 的现有答案 two 亦有正分；其新增关系需要前后状态，这不是单状态索引应接管的结论。

**现有 API 足够支持一个小扩展，但不宜直接拼接原 facts 输出。**

- `answer_verification.build_source_catalog` 和 `condition_evidence.build_index/resolve` 已提供来源身份、原始观察、带偏移的引用。新索引继续使用这些引用，不从物理行号假造 `Sx.Oy`，也不重新读取未绑定页面。
- `focused_search.tree_nodes` 已给出 parent、start/end、角色和节点 ID，适合保留文档、容器和精确子树边界；遇到不合法或无法解析的声明不能跳过后再接续成看似完整分组。
- `abstention_state_index._declaration` 能严格区分 quoted name 与紧跟的 `value=` 等属性；`_field_name` 已谨慎处理带 note 前缀的字段名。新扩展可沿用同等规则，再把原始 LabelText/note 作为有引用的独立属性证据。notes 与字段只有在同 parent、前一唯一 LabelText、标签一致且无歧义时才配对。
- `enterprise_ui_facts._choice_groups` 的同 frame、唯一 ID 和显式 owns/controls 的限制值得保留。但其旧 `_parse_node` 不适合直接作新字段解析器：本次纯离线调用观察到 `Risk' value='Moderate`、`Quantity' value='1` 被吸收到 label。冻结文件不动，新索引应使用严格声明解析，不在这个结果上推导字段等同关系。
- 当前 facts 更接近全页选项清单，不包含上述字段按钮/marker/静态规格归属。对 `50bfa714`，其 12,000 字符上限实际发出 15/188 个 choice states、11/49 个组，173 项被省略；对 `823d133a` 却花费约 4,881 字符列出软件/Quantity 选项。继续追加完整旧 facts 很可能增加输入而没有突出所问关系。新索引应以短关系行和完整小组件为单位，不重复长 ancestry/元数据，不把大型数量下拉和整张列表的逐行 checkbox 都展开。

**最小结构建议。** 每个 source 仅存一次 document/frame、URL/观察摘要与证据完整性信息；每个关系块存 `component_ref`，再用短行存“字段 ref、角色、名字、value_recorded/value、原始 flags、note refs、明确 owned-control refs”。独立组选项/计数另外按节点实例存，不能与字段行混算。允许 `unknown` 和 `association_not_proven`；不要输出 `premise_false`、`answer`、`globally_absent` 等裁决字段。

单状态索引不需要持久 record ID：新建表单的 `sys_id=-1` 仍可以在已验证的单张 source 内说明 Caller 的 mandatory note。应以 source_id、文档/frame、组件和节点身份定位；只有跨状态比较才需要稳定 object identity。不能为了复用 v13 配对入口而把这类表单都丢弃，也不能反过来放宽跨状态匹配。

计数组应完整输出或明确整组省略，并保留 observed/emitted/omitted 和 parse diagnostics。对 `bdfef1b9`，同一 Change 页面两个同名 `Section Tab Lists` 分别是 5 个主表单 tab 和 7 个 related-list tab；Hardware 单独为 7 个。相同组名不是同一组，`controls=section_tab...` 与 `controls=change_request...task_list` 可作为原始关联提示，但不应被改造成无来源的业务分类。单页所见 7 也不等于“多于 7”。

建议实施顺序是：完成主线同记录索引压缩；以新模块增加严格 marker 和明确 for-field 关联；随后独立评估 tablist/editor 分组；静态规格仅保留原文角色及上下文，不急于自动判定不可配置。验证至少同时覆盖上表四个正确普通题、原始声明有歧义/重复字段/同名多 tablist、缺少 mandatory 标记、以及单状态新建表单。这样扩展的是证据可读性，不能预先承诺这些错误题一定改对。
