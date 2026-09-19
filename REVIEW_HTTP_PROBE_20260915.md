# Web A2 空 HTTP 响应诊断

当前日志显示 `HTTP 200`、`response_bytes=0`，因此 JSON 解析失败发生在空 HTTP 响应上。它不能证明模型生成了不合法的核验 JSON。降为单并发后仍失败，两次尝试约 104 秒，与之前单次空响应集中在 50–54 秒的现象相近，需要对照服务端的请求处理和超时记录。

`evaluation/probe_review_http.py` 是独立诊断工具。它重建一题尚未成功的第一轮 A2 请求，核对原运行清单、源码、输入和消息哈希，再输出独立报告。选择依据为传输失败记录，不读取标准答案决定探测题目。

## 安装和运行

先按 `Ctrl+C` 停止当前长时间重试。在服务器的 `LongMemEval-V2-upstream-gateway` 项目目录，上传并解压诊断包，然后逐行执行以下完整命令。使用原运行的 Python 环境与已设置的 `WEB_RUN_DIR`。

```bash
tar -xzf review_http_probe_20260915.tar.gz
WEB_OUT="${WEB_RUN_DIR}_review_conditions_a2_web_20260915"
bash probe_review_http.sh "$WEB_OUT" --live
```

每一行都是独立命令，没有续行反斜杠。脚本直接从核验清单读取模型及参数，不需要再输入 `--reader-model` 等选项。默认使用 Reader 密钥池的第一个密钥；四次探测固定使用同一个密钥。历史请求没有记录密钥索引，因此无法证明选中的密钥与当时失败的请求相同。

不带 `--live` 时，只检查本地保存文件、生成输入大小与历史耗时统计，发出零次模型请求：

```bash
bash probe_review_http.sh "$WEB_OUT"
```

最后会打印独立 `report.json` 的完整路径。默认位置为核验目录旁边的 `..._http_probe_<时间>_<进程号>/report.json`。需要查看结果时分享这一文件即可。

## 探测顺序

所有探测使用保存的 reviewer 模型（本次为 `userprofile_reader_2`）、同一密钥、原采样参数与 20000 输出 token 上限。共至多四次调用，单并发，SDK 重试为零，每次总超时默认 180 秒。第一步失败就结束。

| 名称 | 请求输入 | 目的 |
| --- | --- | --- |
| `short_control` | 仅要求回复 OK | 检查当前模型、密钥路径与共同参数是否能完成短请求 |
| `saved_reader_prompt` | 该题原 Reader 保存的完整消息 | 对照原输入在当前 reviewer 配置下的表现 |
| `a2_nonstream` | 哈希核对通过的失败 A2 第一轮消息 | 重放相同模型输入与参数 |
| `a2_stream` | 同一 A2 消息，仅增加 `stream=true` | 检查 SSE 传输是否有不同表现 |

`saved_reader_prompt` 是输入对照；如果原 Reader 与 reviewer 配置不同，它不等于重跑原 Reader 的全部历史配置。

流式成功要求收到非空最终正文、`finish_reason=stop` 和 `[DONE]`。只返回思考内容、部分输出、token 用尽或中途断流，都不算完整成功。若网关忽略流式开关而返回普通 JSON，会单独标为 `stream_not_returned`。

## 如何解读

| 结果 | 下一步 |
| --- | --- |
| `short_control_failed` | 优先检查服务、鉴权/路由及共同请求参数；此时没有继续发送大输入 |
| 原 Reader 输入完成，A2 输入失败 | 排查新增输入、图片、输出复杂度和处理时间；不能仅凭此认定超过上下文上限 |
| 同一 A2 非流式失败、流式完整成功 | 排查响应缓冲与等待限制；一次对照不足以证明流式能稳定解决 |
| A2 两种方式都完成 | 当前选中密钥可以完成该输入，结合历史密钥路由和请求时间查失败记录 |
| 流式有片段但不完整 | 根据首字节、首正文、结束时间及错误码检查中断位置 |

重点查看 `http_status`、`body_bytes`、`headers_seconds`、`first_body_byte_seconds`、`first_content_seconds`、`elapsed_seconds`、`finish_reason`、`request_ids` 和 `upstream_error`。请求 ID 若未由服务返回会为空。`message_categories` 仅根据明确返回的错误信息分类，不是根因结论。

报告还记录输入字符/字节数、图片数量、实际请求体大小和哈希。字符数不是 token 数；已有 `memory_context_token_count` 也不等于完整 A2 请求的模型输入 token 数。真实 token 用量仅在服务返回 usage 时记录。

探测按固定顺序执行，各次请求发生时间不同；服务负载、缓存和随机采样都可能影响表现。若确认传输方式需要调整，应以新版本单独验证，再决定恢复全量运行。

## 输出与验证范围

报告保存在独立目录。请求与回复正文仅在内存中用于计数及可选 A2 格式校验；报告包含诊断元数据，不包含密钥、请求头全文、消息或回复正文。探测产生模型调用费用，但不运行 Judge、不应用答案修订。

安装包仅新增诊断脚本、启动器、本文档及相应离线测试/验证记录。现有 A/V2/A2 源码与实验断点维持原哈希；本工具也会在精确重放前核验方法与输入哈希。不匹配时先恢复清单记录的版本，不绕过哈希检查。

本地验证使用合成断点和 `httpx.MockTransport`，覆盖空 HTTP、完整 SSE、UTF-8 分块、超时/取消、部分输出、错误元数据、固定密钥、请求体比较及源文件保持。没有在本地访问真实私有网关；最终判断依赖服务器生成的报告。

SSE 协议实现参考 [OpenAI Python Chat Completions 官方参考](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)。官方接口文档不能证明私有网关支持流式，也没有给出该网关的超时阈值。
