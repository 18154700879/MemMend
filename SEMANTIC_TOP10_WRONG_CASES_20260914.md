# 错题复核与方案依据，2026-09-14

这次复核支持的首要调整是：先核对已有证据和问题条件，再按缺口补读。
部分错误已有足够的相关原文，另一些确实缺目标页面；还有评分与保存证据不一致或题意有歧义的情况。
不能把三者合成“多查一次”或“全部改为前提错误”。

修订方案见 [SEMANTIC_TOP10_NEXT_STEPS_20260914.md](SEMANTIC_TOP10_NEXT_STEPS_20260914.md)。
可复查的数据见 [semantic_top10_error_plan_audit_20260914.json](semantic_top10_error_plan_audit_20260914.json)。

## 审计范围

原始材料为 `../focused_result_audit_20260913.json`，SHA256：
`4fbfd3d1fa0fbb3ae080b59e77a706d7f435db393595b3cf874a66485b3ec2c6`。
已浏览全部67道基线错题的题干、候选和参考答案，另有7道评分正确的对照。
其中26道代表错题形成详细记录：25道有原始来源摘录，1道核对格式；共保存65条精确来源引文。
其余题目只有清单，不冒充已经逐条完成证据归因。机制标签可能重叠，不报告虚假的全量错因占比。

本地可读保存的AXTree和生成总结，没有完整轨迹库和原图；不能确认所有截图细节、动作因果或隐藏控件。
引文经过精确匹配，来源解析遵循保存的span边界；这不证明语义蕴含，也没有验证原Top-10成员。
引文和离线gold有明确区分，该JSON不能作为运行时查答案或路由的输入。

V2数据来自用户提供的汇总，同一输出粘贴两次只计一次实验。当前结果145/211，
只有40题接受核验；样本剩余错误是8个KEEP、4个服务失败、2个无来源。
只确认 `18b91103` 被改对；完整日志行确认 `2975030d`、`93d0613b`、`c4c0e117` 服务失败。
第四个失败题号和8个错误KEEP的逐题理由不能从被覆盖的控制台文本推断。

## 一、已有证据或条件被错误使用

| 案例 | 原文核对结果 | 对方案的要求 |
|---|---|---|
| `fa504f5e` | `170f5570:8` 的Hardware过滤条件明确写 `Assigned to Name greater than or equal …`；候选仍答Press Enter | 优先核对结果条件。这里是同一Hardware组件、另一个员工的示例，**不是Users列表**；不需要靠新增检索才能发现>= |
| `823d133a` | `787ceaeb:14` 标题为Developer Laptop (Mac)，规格512GB；总结添入250/500GB选择器，Reader直接引用 | 检查被答案使用的总结结论是否有来源，不能把总结当自己的证明 |
| `18b91103` | 同一Mac页的 `[a201] checkbox 'Adobe Photoshop'` 与总结的Creative Cloud页名冲突 | 页面与控件一起核对；V2已改对此开发案例，不重复计作新方案收益 |
| `45d1e7f1` | `16eb5333:5` 的Justification只有textbox属性；总结承认没验证required却继续推荐 | 每个AND条件都要有依据；这里mandatory尚未证实，不能宣称optional，更不能直接推导没有任何满足的字段 |
| `756a7434` | `2ebe08f4:task` 明确创建User→订购Mac→创建Hardware；候选正文读懂后仍改用泛化的HR请求/分派流程 | 工作流答案优先对应任务规范，区分规范定义与执行完成 |
| `99bc5d0d` | `435237ce:3` 有去重协议，`1cf3ac18:17` 的勾选名为Select record for action；候选把其称为merge review | 业务步骤不能由普通控件名称或相似操作代替；否定限于相关规范/流程 |
| `50bfa714` | `49f98e9e:5` 写 `New sort order condition added, 1 of 1`。Condition 1是过滤行，Condition 2是排序行 | 数排序行，不数条件编号；若问更早默认状态仍需相应状态 |
| `191184f3` | `110d48d3:52` 的State之后仍是Resolution code，随后才是Duplicate of；候选将后者说成替代字段 | 校验“位于后面”和“替换”的关系，不能只核对字段出现 |
| `668f7b74` | Source ID与Source section不同；页面底部另有Update/Delete | 不能将section问题改成同名前缀字段。底部按钮在树上是Source tabpanel兄弟节点，视觉归属需原图确认 |
| `95ae824f` | 题目要求英文数量，候选最终输出 `3; 2` | 可以做 `three; two` 的语义等价格式转换；不据此声称成功运行条件也已核实 |

`507a0fe8` 需要特别避免“修错又修过头”。原回答把“工作流通常要求手填”换成UI强制必填，
这个语义偏移是明确的。`2ebe08f4:task` 和 `:4` 都含Locked out、Mobile phone、Business phone，
但任务也含Language、Date format、Title、Active等其他选项的字段。
所以“任务提到+表单存在”仍不足以证明参考选项A是唯一的“重要/手填”集合；需要对应协议的范围依据。
仅修改提示为“看任务字段”不能保证解决此题。

## 二、有范围的否定与真正缺证据

| 案例 | 可确认的范围 | 不能推出的结论 |
|---|---|---|
| `bf4f8b37` | `3c588c61:35` 的SSD radiogroup显示250GB/500GB，候选正文已承认所见状态没有1TB | 不能编造1TB价格；否定仅限该状态的选项组 |
| `6c285a23` | `f92c1020:46` 的影响弹窗列Notification Device、Expense Line、User Preference，没有VPN-token选项 | 弹窗另写这些记录可能触发自己的cascade deletions，不能断言VPN-token永远不受影响 |
| `2fab8b79` | 只保存 `2ebe08f4:0` 的onboarding Private Task，无Mac订单阶段表 | UNKNOWN可能符合当前证据边界；gold的“无额外阶段”不能替代订单时间线 |
| `5b249b5c` | 问Private Task，来源 `52836f8d:4` 却是Create Problem | 可指出对象错配，不能由此生成Private Task的Owner答案 |
| `2975030d` | `1c29cf20:4` 提供report designer/view的导航链接，没有建立目标记录页Related Links范围 | 缺相应section不等于题干错误；不能靠参考答案填Launch Dependency Assessment |
| `dbe1a814` | `096432bf:24` 中Windows 8 unchecked、Ubuntu checked | 不能回答切换后标签；需取已选Windows的状态 |
| `285db8ec` | 来源是offboard用户的删除作业，问题是投资删除失败 | 同一Delete Job页面不能证明相同原因，当前也不能确认“点Update”这个修复 |
| `48a52262` | `4db02b16:14–15` 展示列搜索和输入，仍显示Unfiltered | 输入过不等于替代成功；漏斗按钮可见也不等于已观察成功效果 |
| `ecdb7d5e` | `1cf3ac18:43–45` 显示History返回原Task并关闭；原Reader答案为空 | 已走History不能排除global search选项，需要该搜索路径自己的证据 |
| `ebad58ed` | 所存知识搜索是Managing Your Existing Expenses，题目问team leaders | 需要确认查询上下文/组件不变性，不能直接将没找到目标状态解释为不存在额外选项 |

基线中空记忆7题、空Reader答案5题，并集11题，均按原评分算错。
这些可机械识别，但没有证据说明修复交付后11题都会答对。
V2样本的2道无来源也不能靠重读空记忆改善；需要可用的原Top-10检查点和原轨迹。

## 三、先复核范围或题意，不能按评分强改

| 案例 | 原始证据 | 必须保留的不确定性 |
|---|---|---|
| `bdb825a3` | `11c0fff6:4` 的filter builder确实显示 `Assigned to is` | 题干未指明搜索组件；>=属于另一个组件。不能将真实is证据改写成>= |
| `ca8e070b` | `013696c4:42` 有预设时长选项，`:44` 的日期textbox已有2026-02-18 | “能输入日期”与“有日期picker”不同；现有文本不能单独证明gold false或宣布gold错误 |
| `93d0613b` | `96131e7b:7` 的direct incident.do页面确有Look up、Show related incidents、Preview | Lookup不是open referenced record；问题的第三个/新增图标和目标表单入口需确认，不能直接删掉真实按钮 |
| `7ea13f14` | `110d48d3:37` 的Mark Duplicate dialog内部iframe确有disabled State、disabled Resolution code和可填Duplicate of | 这两个只读字段并非只出现在背景。题干“实际字段”与“需收集的信息”可能有歧义，不能直接套gold A |
| `901b7d17` | `cfd9c5e9:3–4` 的文章打开后确有Create Incident按钮 | 与gold Attach to Private Task不同，需对齐文章入口/任务上下文，不能把来源按钮重命名 |

官方得分与参考答案保持原样。这些标记只是离线证据审计，不能用于在运行时跳过难题，
也不能从实验分母中删除这些题以提高成绩。

## 四、正确对照用于防止校验过严

| 对照题 | 需要保留的能力或边界 |
|---|---|
| `14a823df` | Low/Low状态下Priority显示5 - Planning可支持取值回答；单状态不证明自动变更的因果规则 |
| `ee5252a3` | 当前Managed by没有显示值可表述blank；不外推所有新表单的默认行为 |
| `07ffeedf` | 表单字段存在性与任务只要求填写哪些字段可组合，但Assigned to不能混为Assignment group |
| `7df9e2ff` | 关于规范规则的问题可以用任务规范；不因含before/after强制要求实际操作截图 |
| `ff311d07` | 未见required标记继续记未确认，不能由更严格的门槛凭空修改原正确答案或证明optional |
| `5849c18b` | 比较五个表单时保留五侧证据，不能把单页没有某字段当作多对象结论 |
| `fb56a896` | Judge判正确不等于lookup empty与手动清空的机制完全一致；原图缺失时保留这一限制 |

## 对新方案的验收含义

先验证条件记录能否减少**有证据却误判**，再验证补读是否修复**明确缺口**。
仅把错误KEEP改名为unresolved没有准确率收益；仅多出合法引用也不证明答案正确。
候选隔离可作为后续等调用预算对照，不能仅从本轮KEEP数量就认定锚定是唯一原因。

本次只写审计和方案，没有新模型调用、评分或代码实现。
