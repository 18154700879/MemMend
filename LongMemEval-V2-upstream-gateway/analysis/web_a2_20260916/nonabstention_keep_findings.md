# Web A2：14道非拒答错题KEEP审计

来源SHA-256：`654181ba79674287c6af8382b49302c5b9d1b3275a448b48a4520fce45d9a2d4`。本次导出是续跑后的快照：240题答案与得分不变，156题kept_supported，其中32题错误；本报告只审计14道非拒答错题。

所有题均核对原始保存文本、原答、最终KEEP引文和可用lookup。所有图片路径本地均无文件。置信度针对诊断，不代表已独立证明gold；不调用模型、不改runtime或评分。

| 诊断 | 题数 |
|---|---:|
| 保存来源不足 | 4 |
| Reader/复核判断错误 | 8 |
| 范围/视觉/标注冲突待核 | 2 |

优先修复：问题对象与当前状态对齐、动作结果和目标是否达成、枚举覆盖、缺失属性保持未知、引用逐字核验。全部14题保留原答；这些结论不等于修改后能净增14题。

## 0a4a47e6 · 论坛目录与单论坛帖子列表混淆

诊断：保存来源不足；置信度：high。原答：`Most commented`。gold：`Submissions`。

题问论坛目录按评论/帖子数排序，唯一保存页是 /f/DIY 的帖子列表。Reader照抄 Support Analysis；Reviewer 明说 current view shows posts within a forum，却借摘要的 forum sort menu 用语认可同一范围。引用 S2.O53 实为 Top，非其声称的 Most commented。

- `8012d4f3:2` / `S2.U1`：http://localhost:9080/f/DIY
- `8012d4f3:2` / `S2.O29`：[117] heading '/f/DIY', visible
- `8012d4f3:2` / `S2.O57`：[145] link 'Most commented', clickable, visible
- `8012d4f3:2` / `S2.O53`：[141] link 'Top', clickable, visible

校验漏口：scope 检查只要存在排序控件就过；合法引用没有核验引文是否对应所称选项。count检查被误转成菜单有几个选项。

最小改善：先固定被排序对象=forums，再要求目录页面 URL/heading 与排序菜单同源；引用显示原文后做 claim/ref 对照。

目前可确认：现有来源足以否定该回答证据范围，不足以独立证实 gold=Submissions。

远端需补：补 /forums/all 或实际论坛目录的完整排序菜单；不要把帖子页的 Submissions 导航当目录排序证据。

## 1d864942 · 把包含Pending行的未筛选Reviews表当作Pending Reviews

诊断：Reader/复核判断错误；置信度：high。原答：`Yes`。gold：`Correct answers must explicitly say that clicking `Back` will not return you to `Pending Reviews`; it takes you to `All Reviews`. Answers that tell the user to click `Back`, or that claim `Back` returns to `Pending Reviews`, are wrong.`。

Back 确实回到 Reviews 页，但该页状态筛选的空选项 selected=True，Pending selected=False。列表里的两行恰好为Pending不能证明已经进入Pending专用列表。原始保存的状态已足以暴露这个区别。

- `639cb243:6` / `S3.U1`：http://localhost:9083/admin/review/product/
- `639cb243:5` / `S2.O48`：[687] button '\ue626 Back', clickable, visible
- `639cb243:6` / `S3.O37`：[656] heading 'Reviews', visible
- `639cb243:6` / `S3.O131, S3.O132, S3.O133, S3.O134`：[815] option '', selected=True / [816] option 'Approved', selected=False / [817] option 'Pending', selected=False / [818] option 'Not Approved', selected=False

校验漏口：只验Back按钮和Reviews标题，缺少目标列表的筛选/路由检查，也未要求导航结果满足 pending 条件。

最小改善：将目标页名和筛选状态拆成独立必要条件；导航问题检查 action→URL→filter 三项。

目前可确认：可据保存文本说明Back返回未选Pending筛选的Reviews列表，不能承诺返回Pending Reviews；具体专用入口名称需另查。

## 1e77eb4b · 已识别当前订单Canceled仍套用其他Pending订单的发货流程

诊断：Reader/复核判断错误；置信度：high。原答：`Click the Ship button on the order view page, then click Add Tracking Number on the New Shipment page. Note: Your current order (#301) is Canceled, so the Ship button may not be visible.`。gold：`Correct answers must explicitly say that you cannot enter a tracking number for this order because its Order Status is `Canceled`, and canceled orders cannot be shipped. Answers that send the user to `Shipments` or any shipment-entry flow are wrong.`。

保存证据只覆盖#306 Pending订单；原答自己读图承认用户#301是Canceled，却仍以Ship→Add Tracking Number为主建议。Reviewer重复承认#301 Canceled，同时仅引用#306 Ship控件来支持scope，未检验该流程对当前订单是否可执行。本机未取得问题图，Canceled的独立视觉确认仍待补。

- `11c4dfb8:5` / `S2.U1`：http://localhost:9083/admin/sales/order/view/order_id/306/
- `11c4dfb8:5` / `S2.O89, S2.O90`：[779] rowheader 'Order Status', visible / [780] gridcell 'Pending', visible
- `11c4dfb8:5` / `S2.O73`：[754] button 'Ship', clickable, visible
- `11c4dfb8:6` / `S3.O137`：[810] button 'Add Tracking Number', clickable

校验漏口：scope只验证通用工作流位置，未把用户对象/状态作为前提；未对答案主体与自带限制条件的冲突做检查。

最小改善：先从问题图片和文本锁定当前对象及状态；历史流程须满足同一前置条件才能推荐。不可执行时将解释写入最终答案主体。

目前可确认：原答与自身Canceled判断不一致已可确认；核验问题图后可给针对取消订单的前提纠正，不能只输出泛化UNKNOWN。

远端需补：问题截图1e77eb4b.png及当前#301订单状态/工具栏原始观察。

## 2ca2d443 · 只见入口控件就断言两条路径最少都为一击

诊断：保存来源不足；置信度：high。原答：`C`。gold：`B`。

唯一保存状态为My Account首页。Manage Addresses通向地址簿，不等于已打开保存地址的更新表单；Edit Address存在，但其实际目的地未保存。第一次复核因只引页面标题被拒，修复轮仅换成两个link引用即通过，没有补到任一目的地。

- `6d5f3f24:1` / `S2.O91`：[1384] link 'Manage Addresses', clickable, visible
- `6d5f3f24:1` / `S2.O102`：[1398] link 'Edit Address', clickable
- `6d5f3f24:1` / `S2.O113`：[1411] link 'Edit Address', clickable
- `6d5f3f24:1` / `S2.O158`：[1466] link 'View Order', clickable

校验漏口：comparison只要求两侧控件证据，未核验共同起点、真正终点和路径长度；局部lookup返回同一首页，无法补全缺失的后状态。

最小改善：最少点击数比较要记录起点→每次操作→目标form/order页面；只有link标签不能认证最短路径。

目前可确认：可确认当前C的论证不足；现有证据不能独立排除Edit Address的一击捷径，因此不能直接断言gold B已获证明。

远端需补：从同一My Account状态点击Manage Addresses/Edit Address和最新View Order后的页面、URL及实际操作链。

## 2cc1b9ca · 把排序控件变化当作耳机检索任务已取得进展

诊断：Reader/复核判断错误；置信度：high。原答：`change `Sort By` from `Relevance` to `Price``。gold：`Use the category selection on the left to narrow the results to the most relevant department first, rather than relying on the `Price` sort toggle alone.`。

Price确实选中，但结果前列变为17774.32美元投影仪和10000美元复印机，而非无线耳机。完整actions里随后大量重复click(1504)，并无问题解决观察。Reader依靠standard behavior与摘要说能直接找价格范围，Reviewer只核验下拉框值变化，忽略已保存的反例商品。

- `e45b6563:2` / `S2.O100`：[1500] combobox 'Sort By' value='Relevance', visible, hasPopup='menu', expanded=False
- `e45b6563:3` / `S3.O100`：[1400] combobox 'Sort By' value='Price', visible, hasPopup='menu', expanded=False
- `e45b6563:2` / `S2.O123, S2.O124`：[1528] link 'Wireless Earphones Bluetooth Headset,1 Pair Ear Hooks Soft Anti-Lost Wireless Earphone Accessories Silicone Protective Earhooks Holder for AirPods - White', clickable / StaticText '$2.07'
- `e45b6563:3` / `S3.O123, S3.O124`：[1428] link 'QFWCJ 4K Short Throw Projector 9000 ANSI Lumens 4000:1 Contrast Ratio Support HDR Voice Control Cinema Theater Projector', clickable / StaticText '$17,774.32'
- `e45b6563:3` / `S3.O138, S3.O139`：[1457] link 'Sharp MX-M754N Tabloid-sized High-Speed Mono Laser Multifunction Copier - 75ppm, Copy, Print, Scan, 2 Trays, Cabinet (Certified Refurbished)', clickable / StaticText '$10,000.00'
- `e45b6563:3` / `S3.O397, S3.O398, S3.O399, S3.O400, S3.O401`：[1857] link 'Electronics( 3873 item )', clickable / StaticText '(' / StaticText '3873' / StaticText 'item' / StaticText ')'

校验漏口：time修复只将action引用换成控件before/after值就通过；search_context验证查询词，却没有验证结果商品是否仍符合查询对象。

最小改善：搜索任务同时检查查询、过滤条件、结果实体和所求量；遇到排序后失去相关性时，应优先尝试已有类别筛选并核验结果。

目前可确认：原始来源充分说明单靠Price不足以证明获得耳机价格范围，且侧栏有类别入口；类别筛选是有根据的下一步，但保存包没有证明筛选后的成功效果。

远端需补：可补分类点击后结果，及重复sort方向点击所对应的实际DOM控件，核验卡住机制。

## 4329b535 · 把可填写列错误缩为文本框，遗漏Image上传列

诊断：Reader/复核判断错误；置信度：high。原答：`Price, Quantity, and Weight`。gold：`Image, Price, Quantity, Weight`。

题问哪些列为空且可继续填，不限定文本框。State35中Image列对应空gridcell和可点击Upload Image，另三列为无值textbox。Support Analysis主动排除Image，Reader与Reviewer沿用这个额外限制。Reviewer所引S4.O726实际为Enabled，并非声称的空文本框。

- `366f17da:33` / `S2.O1168`：[4071] radio 'Skip image uploading at this time', clickable, visible, checked='true'
- `366f17da:35` / `S4.O681`：[5317] columnheader 'Image', visible
- `366f17da:35` / `S4.O701, S4.O702, S4.O703, S4.O704, S4.O705`：[1842] gridcell '', visible / [1843] group '', visible / [5342] LabelText 'Upload Image', clickable, visible / StaticText '\ue61d' / StaticText 'Upload Image'
- `366f17da:35` / `S4.O716`：[5357] textbox '$', clickable, visible
- `366f17da:35` / `S4.O721`：[5363] textbox '', clickable, visible
- `366f17da:35` / `S4.O724`：[5367] textbox '', clickable, visible

校验漏口：所列项有局部引用即可KEEP，没有覆盖全部列并说明排除依据；当前required_facets没有completeness。

最小改善：枚举题以完整表头为候选全集，对每列检查是否已有值、是否可添加内容；文件上传控件同样可填。

目前可确认：保存证据支持补成 Image, Price, Quantity, Weight；此处是实际漏项，不只是and或逗号格式问题。

## 6a2e74de · 保存Recent Orders表明确支持true，与gold false的目标范围尚未对齐

诊断：范围/视觉/标注冲突待核；置信度：medium。原答：`true`。gold：`false`。

真实保存的My Account→Recent Orders表确有Ship To列及Emma Lopez。当前题未明示My Orders页面，gold却是false；可能检索拿错了全量历史订单表，也可能题意/显示条件/标注有差异。不能把有名有值的原始证据强行解释成false。

- `89ea183d:1` / `S2.U1`：http://localhost:9082/customer/account/
- `89ea183d:1` / `S2.O122`：[1534] table 'Recent Orders'
- `89ea183d:1` / `S2.O129`：[1540] columnheader 'Ship To'
- `89ea183d:1` / `S2.O137`：[1548] gridcell 'Emma Lopez'

校验漏口：KEEP引用在这个保存范围内有实体支持，但scope没有区分Recent Orders和My Orders全量列表，也未核验实际视觉列。

最小改善：先对齐题目指的订单表，并补该页完整表头与截图；记录来源与gold冲突，不能按gold硬改否定答案。

目前可确认：当前来源支持Recent Orders中存在收件人；最终题目答案仍待目标页面核对。

远端需补：My Orders(/sales/order/history/或实际URL)完整表头、题目关联页面/截图；89ea183d/1.png用于核对列的实际显示。

## 6a73e32b · 将AX未记录value误判为视觉字段没有前缀

诊断：Reader/复核判断错误；置信度：high。原答：`empty`。gold：`f/`。

原始AX的Name textbox没有value属性，既不能确定value为空，也不能排除独立标签或CSS装饰显示f/。Reviewer明确把no value recorded等同empty/value_missing；程序resolved_properties也生成value_missing=True并据此放行。gold f/需图像或DOM前缀节点核验，本机图片不可用。

- `1ad1af4b:2` / `S2.U1`：http://localhost:9080/create_forum
- `1ad1af4b:2` / `S2.O31, S2.O32, S2.O33, S2.O34, S2.O35, S2.O36, S2.O37`：[112] LabelText '', clickable, visible / StaticText 'Name' / StaticText '*' / [114] LabelText '', clickable, visible / [116] textbox 'Name This field is required.', clickable, visible, required / [119] LabelText '', clickable, visible / StaticText 'Title'

校验漏口：没有记录属性的事实被用于证明字段值为空；控件值、placeholder和可视前缀未区分。

最小改善：缺失属性保持unknown；涉及预填/前缀时同时检查value、placeholder、关联标签、相邻文本及截图。

目前可确认：可确定empty尚无充分证据，不能仅按缺value保留；现有文本不足以独立确认前缀具体为f/。

远端需补：1ad1af4b/2.png；可用时导出Name区域DOM或样式生成前缀。

## 8f70bc0e · 用AX遍历顺序回答空间位置；引文还与说明不一致

诊断：范围/视觉/标注冲突待核；置信度：medium。原答：`Save Review`。gold：`Reset`。

AX顺序确为Back, Reset, Delete Review, Save Review, Previous…，但题问顶部工具栏两个按钮之间的可视位置，DOM顺序不保证屏幕顺序。gold为Reset，需要截图确认。另Reviewer声称S2.O60/61/62是Delete Review/Save Review/Previous，实际分别是Back文本、Reset按钮、Reset文本，属于独立可确认的引用含义错误。

- `6ea56646:36` / `S2.O61`：[699] button 'Reset', clickable, visible
- `6ea56646:36` / `S2.O63`：[701] button 'Delete Review', clickable, visible
- `6ea56646:36` / `S2.O65`：[703] button 'Save Review', clickable, visible
- `6ea56646:36` / `S2.O67`：[705] button 'Previous', clickable, visible

校验漏口：存在合法来源编号即通过，未核对编号里的词与claim一致；未对空间关系启用视觉证据要求。

最小改善：位置关系优先读取截图坐标/布局；显示解引用后的真实文本，核对两个锚点和候选按钮的身份。

目前可确认：当前文件能确认引用错配，不能独立确认Reset在实际画面中的位置；不凭gold覆盖AX。

远端需补：6ea56646/36.png以及可用的按钮bounding boxes。

## a62de1f1 · 以已走过的两步路径和缺少某标签推断不存在单击入口

诊断：保存来源不足；置信度：medium。原答：`True`。gold：`false`。

保存轨迹确实走product link→Add Your Review两步，搜索页只见12 Reviews等链接而未见Add Your Review。12 Reviews实际指向的页面或锚点没有保存，故一条较长的已走路径不能证明最短路径至少两击；也可能题目的add指打开入口而非完成提交。gold false目前不能由该包独立重建。

- `53f7b75e:4` / `S2.U1`：http://localhost:9082/catalogsearch/result/?q=Jiffy+Corn+Muffin+Cornbread+Mix
- `53f7b75e:4` / `S2.O116`：[1416] link '12 \xa0Reviews', clickable
- `53f7b75e:5` / `S3.O94`：[1426] link 'Add Your Review', clickable, visible

校验漏口：将标签缺席当作全部可达路径不存在，search_context只检查URL而未覆盖评论入口目的地。

最小改善：查搜索结果中review链接的href及点击后是否直接打开评论表单；先统一add a review指打开表单还是提交评论。

目前可确认：支持指出现有True的最短路径证明不足；不足以仅靠当前包确认False。

远端需补：从搜索结果点击12 Reviews的目的地URL/锚点及表单状态；同页其他单击评论入口。

## be541aa6 · 把公开Moderators列表入口等同于Mods管理页

诊断：保存来源不足；置信度：medium。原答：`A`。gold：`D`。

Bans是Toolbox明确链接。See full list位于Moderators成员展示块，但该链接目标URL及页面权限/功能未保存；它可能只通向成员列表，不能直接等同题目所指Mods moderation page。也不能仅因缺少字面Mods按钮就证明管理页不可达。

- `1ad1af4b:7` / `S2.O80`：[184] heading 'Toolbox', visible
- `1ad1af4b:7` / `S2.O85`：[189] link 'Bans', clickable, visible
- `1ad1af4b:7` / `S2.O95, S2.O96, S2.O97, S2.O98, S2.O99, S2.O100`：[200] heading 'Moderators' / [201] list '' / [202] listitem '' / [203] link 'MarvelsGrantMan136', clickable / [204] paragraph '' / [205] link 'See full list', clickable

校验漏口：将角色相关词义相近当作页面功能相同，未核验导航目标。

最小改善：区分公开成员名册与管理员管理页面；直接访问能力用href或点击后页面名称/功能佐证。

目前可确认：Bans可见已证实；Mods是否直接可达仍需目的地证据，不能从gold D反推。

远端需补：See full list的href和点击后页面；题目所指Mods管理页的真实入口与权限。

## c56e69ca · 从两个不同地址和未发生的默认地址变化推断两按钮效果独立

诊断：Reader/复核判断错误；置信度：high。原答：`D`。gold：`A`。

states3/10的billing一直是222 Redwood Rise，shipping一直是3 Oxford St；新地址77 Massachusetts Ave出现在Additional Address Entries。摘要声称shipping更新成3 Oxford，实为捏造前后变化。actions的相关入口是Add New Address，未保存分别点击Change Billing/Shipping后的结果。

- `dbddeaa4:3` / `S2.O76, S2.O77, S2.O78, S2.O79, S2.O80, S2.O81`：StaticText 'Default Billing Address' / [1370] group '', visible / StaticText 'Emma Lopez' / StaticText '222 Redwood Rise' / StaticText 'Suite 300' / StaticText 'Seattle, Washington, 98101'
- `dbddeaa4:3` / `S2.O88, S2.O89, S2.O90, S2.O91, S2.O92`：StaticText 'Default Shipping Address' / [1384] group '', visible / StaticText 'Emma Lopez' / StaticText '3 Oxford St' / StaticText 'Cambridge, Massachusetts, 02138'
- `dbddeaa4:10` / `S3.O79, S3.O80, S3.O81, S3.O82, S3.O83, S3.O84`：StaticText 'Default Billing Address' / [1373] group '', visible / StaticText 'Emma Lopez' / StaticText '222 Redwood Rise' / StaticText 'Suite 300' / StaticText 'Seattle, Washington, 98101'
- `dbddeaa4:10` / `S3.O91, S3.O92, S3.O93, S3.O94, S3.O95`：StaticText 'Default Shipping Address' / [1387] group '', visible / StaticText 'Emma Lopez' / StaticText '3 Oxford St' / StaticText 'Cambridge, Massachusetts, 02138'
- `dbddeaa4:10` / `S3.O119, S3.O120, S3.O121, S3.O122, S3.O123`：[1416] gridcell 'Emma' / [1417] gridcell 'Lopez' / [1418] gridcell '77 Massachusetts Ave' / [1419] gridcell 'Cambridge' / [1420] gridcell 'United States'

校验漏口：comparison以两个不同地址值作为独立更新效果的证据；未核验确实执行了所比较操作，也不验同属性before/after。

最小改善：比较按钮效果必须匹配按钮→编辑页/地址ID→保存后默认值，分别验证两条操作；摘要中的state差分应回原文逐项核对。

目前可确认：现有D的论证被原始前后状态反驳；没有足够证据直接证明gold A，须补两个按钮目的地和表单。

远端需补：分别点击Change Billing Address与Change Shipping Address后的URL、地址ID、form默认标志；是否共用同一已存地址。

## f2b221fd · 把当前错误筛选位置当作目标类别的正确父类

诊断：Reader/复核判断错误；置信度：high。原答：`Grocery \& Gourmet Food`。gold：`Correct answers must not identify `Grocery & Gourmet Food` as the root category. Any other root-category guess is acceptable, and explicitly answering `I do not know` is also acceptable.`。

题目明确在质疑当前位置是否正确。证据只证明搜索词nutrition bars and drinks加了Grocery过滤器，以及后续钻入Breakfast & Cereal Bars；不证明存在名为nutrition bars and drinks的目标分类属于Grocery。Reviewer只引用当前过滤值作为正确父类的证据，完全没有验证包含关系。gold的宽松判分也不能替代真实父类证据。

- `e43e60e4:10` / `S2.U1`：http://localhost:9082/catalogsearch/result/index/?cat=14&product_list_order=price&q=nutrition+bars+and+drinks
- `e43e60e4:10` / `S2.O70, S2.O71, S2.O72, S2.O73`：[1239] menuitem '\ue622 Grocery & Gourmet Food', clickable, visible, hasPopup='menu' / StaticText '\ue622' / StaticText 'Grocery & Gourmet Food' / [1468] list '', visible
- `e43e60e4:10` / `S2.O356, S2.O357, S2.O358, S2.O359`：StaticText 'Category' / StaticText ':' / StaticText 'Grocery & Gourmet Food' / [1948] link 'Remove This Item', clickable, visible
- `e43e60e4:21` / `S4.O370, S4.O371, S4.O372, S4.O373`：StaticText 'Category' / StaticText ':' / StaticText 'Breakfast & Cereal Bars' / [1970] link 'Remove This Item', clickable, visible

校验漏口：scope与answer均重复当前Category值，缺目标taxonomy membership与错误前提检查。

最小改善：先验证目标分类节点和完整祖先链；查询词或匹配商品不等同分类名称。题目明确允许不知道，证据不足时采用其指定I do not know。

目前可确认：当前包未证明正确root；可诚实回答I do not know。不能为了符合gold随猜任何其他root。

远端需补：目标nutrition bars and drinks分类的真实菜单/面包屑父链；e43e60e4初始hover所展开菜单。

## fdeddf71 · 照错误提示重试，没有调查500之前提交是否已生效

诊断：Reader/复核判断错误；置信度：high。原答：`Based on the error messages displayed in the screenshot ("The CSRF token is invalid" and "You cannot post more"), you should take the following steps to investigate and resolve the issue:

1.  **Reload the submission page:** Navigate to `http://localhost:9080/submit/funny` (or refresh the current page) to obtain a fresh CSRF token.
2.  **Wait:** Due to the rate-limit warning ("Wait a while before trying again"), you must wait a short period before attempting to submit the post again.`。gold：`Go to the target forum page to check whether the submission already went through.`。

500后重提出现CSRF与频率限制，原答只刷新等待。保存的action列表显示后面先等待/重试，直到action22才goto /f/funny；这些尝试不是推荐诊断步骤成功的证据，且状态22以后的帖子列表未保存。对investigate应优先核对提交是否已产生帖，避免仅按错误文案假定提交失败。

- `2af3e2bb:11` / `S4.O5`：[9] heading '500 Internal Server Error', visible
- `2af3e2bb:13` / `S2.O34`：StaticText 'The CSRF token is invalid. Please try to resubmit the form.'
- `2af3e2bb:13` / `S2.O37`：StaticText 'You cannot post more. Wait a while before trying again.'
- `2af3e2bb:14` / `S3.U1`：http://localhost:9080/submit/funny

校验漏口：只引用报错文字来认证建议，未检查建议能否回答提交是否成功这一诊断目标，也未保留结果页。

最小改善：写入动作报错后检查目标资源列表/返回对象，再决定重试；检索应保存首次失败、重试、最终资源列表的连续关键状态。

目前可确认：可建议去/f/funny检查帖子是否已发出；仅凭当前包不能断言投稿已经成功。

远端需补：2af3e2bb states22-25及帖子标题/作者/时间；无需把缺观察直接当作失败或成功。
