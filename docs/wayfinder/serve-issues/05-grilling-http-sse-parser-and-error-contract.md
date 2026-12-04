# Grilling: Raw x86-64 JSON Parser, SSE Framing, Auth & Error Contract

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: [01-research-openai-sse-and-gguf-chat-template.md]`

## Question

Given the wire contract in [Research: OpenAI HTTP+SSE Wire Contract & GGUF Chat Framing](01-research-openai-sse-and-gguf-chat-template.md), which subset of JSON fields must the hand-emitted x86-64 parser/serializer support, how should `--api-key` bearer auth and CORS headers work, and what HTTP status codes (`400`, `401`, `429`, `503`) apply when slots are full or inputs are malformed?

## Resolution

- **JSON parser subset**: Extract `model`, `messages` (`role`, `content`), `prompt`, `stream`, `stream_options.include_usage`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop` (string or array up to 4 strings), and `chat_template_kwargs.enable_thinking`. Skip any other valid JSON fields without returning `400`.
- **Sampling & thinking defaults**: Default `temperature = 0.0` (deterministic greedy decode) and `enable_thinking = false`; apply `top_p` and `seed` when `temperature > 0`.
- **Auth & CORS**: No `--api-key` bearer authentication in v1 (bound to `127.0.0.1` only; `--api-key` moved to Out of scope). Include `Access-Control-Allow-Origin: *` on responses and reply `204 No Content` to `OPTIONS` preflight requests.
- **Capacity & limits**: Return `503` (`Retry-After: 1`) immediately when all slots are busy (no internal wait queue in v1). Enforce a `4 MiB` max HTTP request body (`413` if exceeded) and return `400` on malformed JSON or missing required fields.
