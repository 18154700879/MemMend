Web B1 与 requests demo 的调用对照

此工具排查 HTTP 200 空正文，不重跑实验，不运行 Judge，也不修改原答案、B1断点或方法指纹。当前本地没有可用的APP_ID，无法完成私有网关鉴权实测；交付中的测试全部使用mock。真实结论以远端 `report.json` 为准。

已由代码确认：命令行的 `--max-completion-tokens 20000` 在网关请求中发送为 `max_tokens: 20000`，不会误发为 `max_completion_tokens`。SDK根据保存的base URL追加 `/chat/completions`，不会自动补 `/openai/native`，因此必须核对原run_args。普通Reader与B1都未在JSON中设置 `stream`；用户demo显式设置 `stream: false`。`requests.post(..., stream=True)`只让客户端按块读取响应，与JSON中的模型流式开关是两件事。

另有一个待实测的环境差异：旧 `run_web_eval_top10_foreground.sh` 会清除HTTP/HTTPS代理变量，B1 launcher没有清理。若远端存在这些环境变量，HTTP链路可能不同。工具默认保留环境并只报告代理变量是否存在，绝不打印代理URL或凭据；`--without-proxy` 在诊断进程完成密钥bootstrap之后清除HTTP/HTTPS/ALL三类代理的大小写六个变量。该选项不改变父shell或B1实现。

**安装和运行**

在远端项目根目录解压更新包。包内包括独立诊断入口、transport helper、launcher、测试及旧HTTP诊断公共helper；不包含或覆盖B1/A2实验运行代码、数据或密钥。

```bash
tar -xzf web_b1_http_comparison_20260916.tar.gz
sha256sum -c WEB_B1_HTTP_COMPARISON_SHA256SUMS
export WEB_B1_DIR="runs/upstream_gateway_web_prefilter_top10_20260901_130444_review_web_evidence_b1_20260916"
bash probe_web_evidence_http.sh "$WEB_B1_DIR" --live
```

每条命令均独占一行，无需续行。启动器沿用 `KEYS_FILE` 或 `keys_pool/set_keys.sh`；APP_ID留在远端，不需要粘贴到对话。若只想生成输入、参数、路径与历史失败统计，去掉 `--live`。离线模式不读取凭据、不调用模型，但会创建独立诊断报告目录。

工具选择一题第一轮仍未成功的空HTTP请求，核对源文件、方法源码、题目输入和消息hash后才重放。所有调用均单并发、零重试、固定同一个密钥。默认取Reader密钥池第一个条目，可用 `--key-index 2`选择另一个；密钥索引不是后端实例索引，固定密钥也不能保证固定实例。

| 顺序 | 名称 | 输入和调用方式 |
| --- | --- | --- |
| 1 | `demo_requests` | 用户demo的短中文问题、max_tokens=50、stream=false，直接requests.post并分块读正文 |
| 2 | `demo_sdk` | 与第一步相同的URL和JSON，通过SDK raw-response调用 |
| 3 | `saved_reader_requests` | 保存的原Reader消息，使用本次B1的模型和生成参数，requests直接调用 |
| 4 | `b1_requests` | hash验证通过的B1第一轮完整消息与参数，requests直接调用 |
| 5 | `b1_sdk_raw` | 与第四步相同的URL和JSON，通过与生产相同的SDK raw-response入口调用 |
| 6 | `b1_sdk_sse` | 同一B1输入，仅增加JSON stream=true，检查SSE是否完整返回 |

前两步均未返回有效Chat JSON envelope时，停止后续大请求。50个token可能只产生reasoning或以length结束，因此“HTTP有完整合法envelope”和“有完整最终答案”分别统计；不会因短demo的token预算不足就误判服务不可用。最多六次请求，无Judge费用。默认每次timeout=180秒；requests连接/读取超时不是严格总墙钟截止，脚本也会在收到chunk时检查累计耗时。

两个短demo固定使用用户提供的native地址。其余四步使用B1保存地址，报告明确标明 `saved_endpoint_matches_demo`。如果地址不同，不能把短请求和完整请求的差异仅归因于输入长度。

**看哪些结果**

- `saved_endpoint`、`saved_endpoint_matches_demo`、`generation_settings`、`original_reader_generation_settings`：核对地址、实际字段及历史参数。
- `proxy_environment_before_option`、`proxy_environment_set`：核对当前进程是否存在环境代理。
- 每次调用的 `http_status`、`body_bytes`、`headers_seconds`、`elapsed_seconds`、`request_ids`、`upstream_error`：定位哪个阶段结束或报错。
- `wire_request`：实际发送的请求体大小和hash。原始字节hash可能因JSON空格/转义不同而不同，应结合统一的JSON hash比较语义。
- `authorization_matches_selected_credential`：从实际请求头核对选定密钥，只输出布尔值。可发现requests被.netrc等环境配置覆盖认证的情况，不输出请求头。
- `response_envelope_valid`：传输层是否拿到完整协议响应；`complete`要求非空最终正文、正常结束，SSE还需DONE。
- `review_validation`：仅对完整B1回复运行本地证据校验，区分传输完成与协议/证据校验通过，不应用答案。

requests按demo的10KB块读取，记录的是客户端交付chunk的时间，不能当作网线上第一个字节到达的精确时间。SDK raw-response缓冲完整响应，无法观测首chunk；SSE统计也是客户端观测值。

若报告显示代理存在，可保持同一题、同一密钥做一次清除代理的对照。将下面的题号替换为第一次报告打印的question_id：

```bash
bash probe_web_evidence_http.sh "$WEB_B1_DIR" --question-id 实际题号 --key-index 1 --without-proxy --live
```

只比较一次结果不能证明根因。顺序调用的时间、缓存、负载和实例分配都可能变化：同一B1输入requests成功而SDK失败，提示查客户端/连接差异；原Reader输入成功而B1失败，提示查输入、输出工作量和处理时限；非流式失败而SSE完整成功，提示查缓冲和响应等待限制。GPU聚合负载和四个实例数量都不足以证明请求等权分配或只有一个实例失败。

最终控制台打印独立 `report.json` 路径，分享该文件即可。报告不包含密钥、完整请求/回复正文或图片字节。若需要逐条检查校验拒绝，仍使用实验的 `review_outputs.jsonl`。

官方SDK协议参考：[Chat Completions create](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)。该文档说明JSON stream=true请求SSE，不能证明私有网关的路由、时限或SSE支持。
