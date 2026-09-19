Web B1：单次关闭 thinking 的诊断

最新证据来自用户贴出的2026-09-16 12:27:34 UTC报告，题号05cce9b3。该报告的final_content_file_sha256与本地正文文件匹配。

- 请求1.313秒开始返回reasoning；共收到7157个SSE事件、约2MB响应、22125个reasoning字符。
- 50.875秒结束，最终content为0；收到DONE，但没有finish_reason，也没有usage。
- 客户端超时为180秒，本次状态是missing_or_unexpected_finish，未进入JSON解析或证据校验。
- 结合此前非流式约50–56秒空返回，此结果更强地指向服务链中的约50秒时限或异常结束处理。不能仅靠客户端报告定位到网关、模型服务或实例。

DONE是流结束标记，不等于模型正常stop。也没有证据表明耗尽了20000 tokens：没有finish_reason=length或usage，事件数、字符数不能代替token数。流式曾在33.68秒内完成一次，但这次同一请求仍未完成，说明它不是已验证的稳定修复。

为了减少长推理带来的开销，此诊断只增加已有请求builder支持的一项参数：

```json
"chat_template_kwargs": {"enable_thinking": false}
```

原模型userprofile_reader_2、题目、来源、图片、temperature/top_p/top_k、max_tokens=20000、stream=true、同一key和180秒客户端超时都不变。程序复制参数，不修改原run_args、manifest、B1方法或校验规则。会核对实际发送JSON及原请求hash的差异。私有服务是否支持并执行此自定义字段，仍待远端实测；工具不会把“发送了字段”写成“服务已确认支持”。

**远端运行**

此前的HTTP诊断包和最终正文采集包应已安装。将本增量包上传到项目根目录，逐行执行：

```bash
tar -xzf web_b1_no_thinking_probe_update_20260916.tar.gz
sha256sum -c WEB_B1_NO_THINKING_PROBE_SHA256SUMS
export WEB_B1_DIR="runs/upstream_gateway_web_prefilter_top10_20260901_130444_review_web_evidence_b1_20260916"
bash probe_web_evidence_http.sh "$WEB_B1_DIR" --question-id 05cce9b3 --key-index 1 --only b1_sdk_sse_no_thinking --save-b1-content --live
```

这次最多调用一次模型、零重试、不调用Judge。诊断目录仍独立创建，不复用旧结果。最终打印：

- `report.json`
- `b1_sdk_sse_no_thinking.final_content.json`

检查actual wire JSON匹配、reasoning/content数量、finish_reason、DONE、耗时，以及分阶段review_validation。只有完整的最终回复通过B1校验才说明本题产生了有效复核结果；仍不等于已经提分。

该模式改变了生成设置，不能直接并入原B1的resume结果。若单条恢复，再用新的实验配置评估稳定性与质量；若字段被拒绝或仍在50秒附近终止，应优先查服务端时限/异常处理。

**服务端可用的定位信息**

- 请求地址：`https://aigc.sankuai.com/v1/openai/native/chat/completions`
- 模型：`userprofile_reader_2`
- 北京时间约20:27:34.905至20:28:25.780；对应UTC 12:27:34.905至12:28:25.780。
- 本次选定Reader凭据池第1项；凭据池索引不等于后端实例索引。
- HTTP200、event-stream、最终DONE，但缺失finish_reason/usage/final content；服务未返回request ID。

可据此核对网关或推理服务的请求/生成时限、取消原因，以及异常结束时是否只发送了DONE。直接增大本地request-timeout不能解除独立的上游时限；若服务配置需要调整，应由服务端确认具体参数。
