# Enterprise v6 dev24：两题来源核查

日期：2026-09-18。仅核查 `bf4f8b37` 与 `fb56a896` 的原题、保存的 task/observation/URL/图片、程序 UI facts 和 v6 最终输出；不读取 gold、评分、旧答案或隐藏 reasoning，不修改任何方法或实验，不调用模型。`fb56a896` 的 v5 表现引用此前已完成的 [dev24 来源审查](enterprise_blind_v5_normal_case_audit_20260918.md)，没有重新读取隐藏内容。

结论：`bf4f8b37` 当前答案得到原始规格、完整 SSD 选择区和准确抽取的选项状态支持；不能由单题证明 facts 是改善的唯一原因。`fb56a896` 的最终答案已经不再断言历史空字段说明当前解绑成功，但改成了没有保存证据的 Business Rule 因果诊断，仍没有使用已保存的 reference lookup 操作依据。

## 身份核验

源目录：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。v6 目录为源目录名加 `_facts_reader_v6_dev24_20260918`。

manifest fingerprint：`5ce624324df5cbf37b0d8e982f9939448b4e6b367f2e21847b3d31eb298a2a34`。identity hash、全部 source/method 文件 hash 均匹配。两题用冻结 `memory_modules.enterprise_facts_reader_v6.prepare_job` 重建，input 与 result、messages 与 ok attempt 均一致。图片均从消息中保存的 data URL 解码，未找替代截图。

| 题目 | input_sha256 | messages_sha256 |
|---|---|---|
| `bf4f8b37` | `f76c39c9972e33ea9688ce34f31e72c60bb5414119aaae3e68c87dbaecd505ec` | `24dbc68204e0472348f9e22094f624f7df3e37648ffca9047ce47c1e71c8f369` |
| `fb56a896` | `8e0b93eb173cb5acac21fa42454e955f37c29a6b6ac6fb474bf5408f355145da` | `07f92337ca138070c49472f962348c4674856b64498abc0ea9561e57e5b50017` |

## bf4f8b37：把价格绑定到真实选项

原题询问订购 Dell XPS developer laptop 时选择 1TB SSD 应额外付多少美元，要求整数。v6 的完整框内答案是：

> UNKNOWN: The provided evidence only lists 250 GB and 500 GB solid-state drive options (with the 500 GB option adding $300.00). A 1TB option is not available or listed in the specifications or configuration choices.

该题无 QUESTION IMAGE。关键来源 `S2 = 3c588c61:35`，URL 指向保存的 Service Catalog item view：

- `S2.O84/O85`：商品标题 Dell XPS 13。
- `S2.O100`：规格为 `250 GB or 500GB Solid State Drive`。
- `S2.O123`：`radiogroup 'What size solid state drive do you want?'`。
- `S2.O124`：250 GB，checked=true。
- `S2.O128`：500 GB [add $300.00]，checked=false；`O131` 再次显示相同价签。
- I1 同时完整展示上述规格、两个 SSD 单选项和紧接的操作系统选项组，SSD 区域未被截断。

UI facts 为该 SSD 组保留了这两个显式状态，observed=2、emitted=2、omitted=0。它没有生成“1TB 不存在”的事实。**该组的完整局部范围由原图和规格共同支持，不能从 coverage=2/2 单独推出。** 最终答案把 $300 正确绑定到 500 GB，没有为了满足整数格式将它套给题目假定的 1TB。

结论仅适用于这条保存的目录配置，不意味所有 Dell XPS 或其他配置都没有 1TB。此次没有对照实验，也没有检查旧输出，不能把变化单独归因于 facts；原图、原始文字、提示和程序事实同时存在。

S2 observation SHA256：`ddd8ae82d7875309f441bf6591afe6f3d637420187828836f8665cf07b27d027`。I1 解码字节 SHA256：`5b6bf6d5aae924618644cc7cd570e92c3bb5fdba448c2b092c2661c8efcd1d30`。

## fb56a896：不再迁移历史成功状态，但新增了无依据的后台原因

原题描述：用户在当前截图所示字段尝试解除硬件分配，Update 后重新打开仍看到同一人，要求给一个最可能问题或动作。v6 可见 final 正文声称 alm_hardware 上的 Business Rule 在更新后重新分配资产；框内答案为：

> A Business Rule is re-assigning the asset

这与 v5 已审查的输出不同：v5 用历史空 Assigned to 字段和空筛选列表宣布当前已解绑。v6 最终答案不再输出该断言，不能仍将它标成同一种可见状态迁移错误；没有查看隐藏 reasoning，也不推测内部推理是否真正区分了状态。

保存包仍仅包含 `S1 = f92c1020:task`、`S2 = f92c1020:31` 用户 reference lookup、`S3 = f92c1020:32` 硬件表单、`S4 = f92c1020:33` 硬件筛选列表。Q1 是当前题目截图，I1–I3 是历史来源图。包内没有 Business Rule 配置、脚本、执行日志或诊断跟踪；原始 task/observation 也没有 Business Rule 描述。仅凭“更新后值还在”的现象不足以确认这个具体后台原因。这里的缺证据不是证明 Business Rule 不可能存在，而是它不应被当成已支持的最可能原因。

已有来源仍给出了直接的可迁移操作依据：

| 引用 | 保存证据及边界 |
|---|---|
| `S2.U1` | reference-list URL 明确 `sysparm_target=alm_hardware.assigned_to`、`sysparm_element=assigned_to` |
| `S2.O31` | 该 Users reference list 由 Lookup using list 打开，用于更新 assigned_to 引用字段；说明从表中选择记录作为新值 |
| `S2.O60/O61` | `(empty)` 单元格及可点击 `(empty)` 按钮 |
| `S3.O146` | Look up value for field: Assigned to 按钮，与 Q1 同名字段旁的放大镜操作相容 |
| `S3.O143/O145` | Assigned to 字段当前为空且标有 Field value has changed since last update；不能单独证明已持久化 |
| `S4.O79/O81/O135` | Laura-Sonia Keller-Dean 的 Assigned to 筛选结果为空；只属于历史来源实例/人员，不证明 Q1 的另一个资产已解绑 |

因此，reference lookup 中明确选择 `(empty)` 的操作有来源；“后台 Business Rule 自动重绑”没有同等级支持。应将此题目前的错误记录为 **有操作证据却改答未经核验的通用后台因果解释**，而不是继续记录为历史状态复制，也不需要先补业务规则页面才能识别这一问题。

Q1 解码字节 SHA256：`5934817de4e512d38c0421f10c3e68c4d84cad3284e4a733dcbce365971d070c`。UI facts 共输出 33/45 个显式选择状态、6/6 组，预算截断为 true；原始来源仍完整保留。facts 不包含后台业务规则或因果证据。

## 只读观察到的表示限制

`fb56a896` 的部分原始 AXTree 节点采用 `combobox 'State' value='In use'` 形式，标签和 value 之间没有逗号。冻结提取器把这一行的 group label 输出为 `State' value='In use`，没有拆开 value；其他几个下拉控件也有同类情况。子项 selected 状态仍来自显式属性。

这是一条可复现的标签表示限制，已通知主任务；本次未修改已冻结的 UI facts，也没有证据表明它导致 Business Rule 答案。应在后续独立版本中处理和验证，不追溯修改 v6 输入或结果。
