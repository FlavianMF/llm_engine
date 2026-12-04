# Research: OpenAI HTTP+SSE Wire Contract & GGUF Chat Framing

`labels: wayfinder:research`
`status: closed`
`assignee: research-subagent`
`blocked_by: []`

## Question

What is the exact minimal HTTP/1.1 + SSE wire contract for `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` (request/response JSON fields, `data: {...}\n\n` streaming chunks, `data: [DONE]\n\n`, usage/finish_reason, and error payloads), and how should `build/engine_serve` handle multi-turn chat message framing across Qwen3 dense and Qwen3.6 MoE GGUFs?

## Resolution

Answered in [Research Report: OpenAI SSE Wire Contract & Qwen3 / Qwen3.6 Chat Framing](../research/serve-01-openai-sse-and-gguf-chat-template.md).
- JSON endpoints use `Content-Length`; SSE (`stream: true`) uses `Content-Type: text/event-stream; charset=utf-8` + `Connection: close`, buffering partial UTF-8 bytes from `fn_decode_token` before JSON-escaping.
- Multi-turn `messages` resolve special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`) via `fn_ht_lookup_tok` and frame each turn sequentially without BOS.
