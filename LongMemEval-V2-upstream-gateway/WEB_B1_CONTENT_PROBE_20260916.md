Web B1 首次真实HTTP对照结论及最终正文采集

来源：用户提供的 `report.json`，题号 `05cce9b3`，2026-09-16 19:55–19:57（北京时间）。

| 调用 | 耗时 | 结果 |
| --- | ---: | --- |
| demo / Requests | 0.95s | 合法HTTP/JSON，50 token耗尽，仅reasoning |
| demo / SDK | 1.43s | 合法HTTP/JSON，50 token耗尽，仅reasoning |
| 原Reader输入 / Requests | 5.19s | 完整最终答案，584 completion tokens |
| B1输入 / Requests | 50.66s | HTTP 200、0字节正文 |
| B1输入 / SDK非流式 | 50.57s | HTTP 200、0字节正文 |
| 同一B1输入 / SDK SSE | 33.68s | stop及DONE齐全；正文1708字符，但复核解析/校验未通过 |

六次都核实了实际URL、选定APP_ID及预期请求JSON。两组Requests/SDK分别保持JSON相同；B1 SSE的消息与生成参数相同，仅增加stream=true。此次六项HTTP/HTTPS/ALL_PROXY环境变量均未设置，代理环境变量假设未得到本次证据支持。Requests也出现空正文，因此单纯换Python客户端没有解决该题。

这只是同题的一次顺序对照。SSE在33.68秒已完成，早于50秒，因此不能据此证明固定50秒网关超时，也不能说已证明SSE能越过这个边界；不同路由、负载和随机生成仍未控制。流式完整返回是有价值的方向，但尚未证明全量稳定恢复或提升得分。

旧诊断把parse_review和validate_assessment的部分异常都折叠为invalid_review_json，因此该错误不一定是JSON语法错。本次新诊断分别记录：

- `stage=parse`：JSON解析或顶层对象要求失败；保留重复键、NaN/Infinity等具体码，JSONDecodeError记录行列及偏移。
- `stage=validation`：正常执行校验，返回原有格式/条件/证据错误码。
- `stage=validation_exception`：校验器运行异常，记录异常类型，避免误报JSON语法错。

原报告没有保存1708字符的最终正文，不能从字符数或hash恢复它。需要一次新的同条件SSE调用来采集具体格式；这次新生成可能与先前回复不同。

**安装与单次采集**

此增量包要求已经安装并运行过 `web_b1_http_comparison_20260916.tar.gz`。它只更新独立诊断入口并增加输出诊断helper、测试和说明；不修改B1/A2运行代码、解析规则、方法指纹、实验答案或评分。

在远端项目根目录逐行执行：

```bash
tar -xzf web_b1_content_probe_update_20260916.tar.gz
sha256sum -c WEB_B1_CONTENT_PROBE_SHA256SUMS
export WEB_B1_DIR="runs/upstream_gateway_web_prefilter_top10_20260901_130444_review_web_evidence_b1_20260916"
bash probe_web_evidence_http.sh "$WEB_B1_DIR" --question-id 05cce9b3 --key-index 1 --only b1_sdk_sse --save-b1-content --live
```

这次最多调用一次模型，仍是userprofile_reader_2、20000-token上限和原采样参数，不调用Judge。省略demo和原Reader对照，保留原B1消息hash核验。不会从B1断点复用诊断回复，也不会把此次回复写成实验答案。

默认诊断不保存正文；显式 `--save-b1-content` 才在独立目录写最终content，不保存reasoning channel或请求消息。文件中保留是否完整返回的标记；部分流不能被当作完整答案。已配置的凭据若意外出现在正文中会被替换，原始正文hash另行记录。

结束后会打印两个文件的路径：

- `report.json`：完整的请求及解析/校验阶段诊断。
- `b1_sdk_sse.final_content.json`：最终正文及其关联hash、校验结果。

分享这两个文件即可。尚不应把“流式返回成功”直接当作“复核有效”。

可选的后续传输对照：`--only b1_sdk_raw` 保持原来的stream字段省略；`--only b1_sdk_false` 只改成显式stream=false；`--only b1_sdk_sse` 显式stream=true。每次只请求一次，均保持其余参数。若要比较稳定性，需要同题同key的多次交错对照及服务端记录，不能依据一次结果判断根因。
