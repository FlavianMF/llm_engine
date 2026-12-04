# Research Report: OpenAI SSE Wire Contract & Qwen3 / Qwen3.6 Chat Framing

Ticket: [Research: OpenAI HTTP+SSE Wire Contract & GGUF Chat Framing](../serve-issues/01-research-openai-sse-and-gguf-chat-template.md)

## 1. Current Chat Framing & GGUF Token Handling

### `src/bpe_emit.py`
- Hardcoded single-turn `user` framing (`enable_thinking=false`):
  - **Qwen3 dense** (`151,936` vocab): `QWEN3_PREFIX = [151644, 872, 198]`, `QWEN3_SUFFIX = [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]`.
  - **Qwen3.5 / Qwen3.6 MoE** (`248,320` vocab): `QWEN35_PREFIX = [248045, 846, 198]`, `QWEN35_SUFFIX = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]`.
- `fn_encode_prompt` branches on `tok_count > 200000`, emits no BOS, and supports only a single `user` turn.

### `src/gguf_emit.py`
- Parses `tokenizer.ggml.eos_token_id` (`m_eos_id`), `tokenizer.ggml.tokens`, and `tokenizer.ggml.merges`.
- Does not parse `bos_token_id`, `add_bos_token`, or `tokenizer.chat_template`.
- Special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`) are already in `tok_ht_ptr` via `fn_ht_lookup_tok`.

## 2. Minimal OpenAI-Compatible HTTP/1.1 + SSE Wire Contract

- **JSON endpoints**: `HTTP/1.1 200 OK`, `Content-Type: application/json`, explicit `Content-Length: <n>`.
- **SSE endpoints (`stream: true`)**: `HTTP/1.1 200 OK`, `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `Connection: close` (avoids `Transfer-Encoding: chunked`). Buffer partial UTF-8 bytes from `fn_decode_token` until valid codepoints form, then JSON-escape (`\"`, `\\`, `\n`, `\r`, `\t`, `\u00XX`).
- `GET /health` -> `200 OK` `{"status":"ok"}` (`503` while loading).
- `GET /v1/models` -> `200 OK` `{"object":"list","data":[{"id":"<model_id>","object":"model","created":0,"owned_by":"local"}]}`.
- `POST /v1/chat/completions`:
  - Required: `model`, `messages` (`role`, `content`). Optional: `stream`, `stream_options.include_usage`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `chat_template_kwargs.enable_thinking`.
  - Non-streaming: `chat.completion` object with `choices[0].message.{role,content}`, `finish_reason` (`"stop"` or `"length"`), and `usage`.
  - Streaming: role delta (`""`), content deltas, final chunk (`delta: {}`, `finish_reason`), optional usage chunk (`choices: []`), and `data: [DONE]\n\n`.
- `POST /v1/completions`:
  - Raw `prompt` without chat framing (`text_completion`), `choices[0].text`, same streaming/usage/stop rules.
- Error JSON (`400`, `401`, `404`, `413`, `503`): `{"error":{"message":"...","type":"...","param":null,"code":null}}`.

## 3. Multi-Turn Qwen3 / Qwen3.6 Token Framing

1. Resolve `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`, `"system"`, `"user"`, `"assistant"`, `"Ċ"`, `"ĊĊ"` dynamically at `fn_bpe_init` via `fn_ht_lookup_tok`.
2. Emit no BOS (`add_bos_token=false`).
3. Frame each message `m` sequentially: `[<|im_start|>] + BPE(role) + [198] + BPE(m.content) + [<|im_end|>, 198]` (stripping `<think>...</think>` from historical assistant messages).
4. Append generation prompt: `[<|im_start|>] + BPE("assistant") + [198, <think>, 271, </think>, 271]` (`enable_thinking=false` default) or `[..., <think>, 198]` (`enable_thinking=true`).
5. Stop on `m_eos_id` (`<|im_end|>`) or `<|endoftext|>`.
