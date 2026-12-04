# Specification: `build/engine_serve` (Raw Machine Code OpenAI API Server)

Status: **Locked** (Wayfinder Map: [serve-map.md](wayfinder/serve-map.md))

## 1. Binary & ELF64 Contract

- **Output binary**: `build/engine_serve` emitted directly from Python (`Zero-Toolchain`, zero `gcc`/`clang`/`nvcc`/`ld`/`as`).
- **ELF64 layout**: Dynamic W^X ELF64 (`PT_LOAD` RX + RW, `PT_INTERP`, `PT_DYNAMIC`, `PT_GNU_STACK` non-exec).
- **Dynamic linking**: Single `DT_NEEDED: libcuda.so.1`, zero `libc.so.6`, zero `DT_VERNEED`. Every GOT call preserves 16-byte `RSP` alignment.
- **PTX embedding & lazy CUDA init**: Embeds both `PTX_QWEN3_Q8_0` and `PTX_QWEN35_MOE` alongside CPU AVX2 kernels. Calls `cuInit` only when the selected **Execution Tier** is `gpu` or `hybrid` (`peak_vram = 0 MiB` on `cpu`).

## 2. CLI & Execution Tier Auto-Routing

`build/engine_serve <model.gguf> [options]`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind IPv4 address (`127.0.0.1` only in v1) |
| `--port` | `8080` | TCP listen port |
| `--tier` | `auto` | `auto\|cpu\|gpu\|hybrid` |
| `--slots` | `auto` | Concurrent slots (`auto` maximizes within VRAM up to `MAX_SLOTS = 16`) |
| `--ctx-size` | `4096` | Per-slot context length (`kv_len`) |
| `--prefill-chunk` | `16` (`64` on `hybrid`) | Prompt tokens per prefilling slot per round-robin cycle (`<= 64` cap on `hybrid`) |
| `-t` / `--threads` | auto | CPU worker thread count (for `cpu` / `hybrid`) |

### Tier Selection (`--tier auto`)

1. Inspect GGUF metadata at startup (`m_n_experts`, tensor sizes).
2. If `m_n_experts > 0`: select **Hybrid Split MoE** (`hybrid`).
3. Else if dense weights + at least 1 slot KV cache fit within `cuMemGetInfo_v2` `live_free - 512 MiB` (`<= 7639 MiB` ceiling): select **GPU-only** (`gpu`).
4. Else: fall back to **CPU-only** (`cpu`, `0 MiB` VRAM).
5. Explicit `--tier gpu` fails fast at startup if weights + 1 slot exceed `live_free - 512 MiB`.

## 3. Multi-Slot VRAM Budget & CUDA Graphs

- **Measured per-slot state (`ctx=4096`)**:
  - `Qwen3-0.6B-Q8_0`: `448.00 MiB` FP16 KV cache (`0` GDN, `0.6387 MiB` shared scratch).
  - `Qwen3.6-35B-A3B-UD-IQ4_XS`: `80.00 MiB` FP16 KV + `60.00 MiB` `d_ssm_state` + `2.8125 MiB` `d_conv_state` = `142.8125 MiB` (`4.947 MiB` shared scratch).
- **Slot count sizing**: `--slots auto` computes `N = min(16, floor((live_free - 512 MiB) / slot_bytes))` after loading model weights (`<= 7639 MiB` hardware ceiling). Explicit `--slots <N>` overrides up to `MAX_SLOTS = 16` and fails fast if exceeding `live_free - 512 MiB`.
- **Eager allocation**: Allocate all `N` slots' KV and GDN device buffers at startup (guaranteed zero mid-stream `CUDA_ERROR_OUT_OF_MEMORY`).
- **CUDA Graph strategy**: Lazily capture one CUDA Graph per slot on that slot's first decode step (up to `MAX_SLOTS = 16`), falling back to direct `cuLaunchKernel` if graph capture fails due to memory limits.

## 4. Round-Robin Scheduling & Slot Lifecycle

- **Round-robin step loop**: Each cycle steps every `DECODE` slot by `1` token (`B = 1` forward pass with per-slot KV/GDN base pointer swap) and every `PREFILL` slot by up to `--prefill-chunk` (`16`) prompt tokens.
- **Slot reset**: On slot acquisition, reset `pos = 0` and zero GDN `d_ssm_state` and `d_conv_state`. No cross-request prefix KV/GDN caching in v1.
- **Disconnect detection**: Register `EPOLLIN | EPOLLRDHUP` on every client `cfd`. Run `epoll_wait(epfd, events, 16, 0)` once per round-robin cycle when any slot is active (`timeout = -1` when all slots are `FREE`). Treat `EPOLLRDHUP | EPOLLHUP | EPOLLERR` or `-EPIPE` / `-ECONNRESET` from `sendto(..., MSG_NOSIGNAL)` as immediate disconnect.
- **Slot reclamation**: Reclaim disconnected slots only at round-robin step boundaries (after the current step finishes). Call `epoll_ctl(EPOLL_CTL_DEL)` + `close(cfd)`, mark slot `FREE`, and preserve preallocated KV/GDN buffers and any captured CUDA Graph.
- **Backpressure timeout**: On `-EAGAIN` during `sendto`, arm `EPOLLOUT` with a `10s` idle write timeout; close `cfd` and reclaim the slot if no write progress occurs within `10s`.

## 5. Linux x86-64 Socket & Epoll ABI

- **Syscalls**: `read=0`, `write=1`, `close=3`, `socket=41`, `sendto=44`, `recvfrom=45`, `bind=49`, `listen=50`, `setsockopt=54`, `epoll_wait=232`, `epoll_ctl=233`, `accept4=288`, `epoll_create1=291`, `exit_group=231`.
- **Flags**: `AF_INET=2`, `SOCK_STREAM=1`, `SOCK_NONBLOCK=0x800`, `SOCK_CLOEXEC=0x80000`, `SOL_SOCKET=1`, `SO_REUSEADDR=2`, `IPPROTO_TCP=6`, `TCP_NODELAY=1`, `MSG_NOSIGNAL=0x4000`, `EPOLLIN=1`, `EPOLLOUT=4`, `EPOLLERR=8`, `EPOLLHUP=16`, `EPOLLRDHUP=0x2000`, `EPOLL_CTL_ADD=1`, `EPOLL_CTL_DEL=2`, `EPOLL_CLOEXEC=0x80000`.
- **Structs**: `struct sockaddr_in` = `16 B`; `struct epoll_event` = `12 B` packed (`+0: u32 events`, `+4: u64 data`).

## 6. HTTP/1.1 + SSE Wire Contract & Chat Framing

- **Common headers**: Include `Access-Control-Allow-Origin: *` and `Connection: close`. Reply `204 No Content` to `OPTIONS` preflight requests.
- **Limits & errors**: Max HTTP request body `4 MiB` (`413 payload_too_large` if exceeded). OpenAI error JSON format: `{"error":{"message":"...","type":"...","param":null,"code":null}}`.
  - `400`: Malformed JSON, missing `model`/`messages`/`prompt`, or `prompt_tokens >= ctx_size` (`context_length_exceeded`).
  - `404`: `request.model` not matching GGUF basename/`general.name`, `"default"`, or `"*"` (`model_not_found`).
  - `503`: Model still loading (`/health`) or all `N` slots busy (`Retry-After: 1`).
- **Endpoints**:
  - `GET /health` -> `200 OK` `{"status":"ok"}` (`503` while loading).
  - `GET /v1/models` -> `200 OK` `{"object":"list","data":[{"id":"<model_id>","object":"model","created":0,"owned_by":"local"}]}`.
  - `POST /v1/chat/completions` & `POST /v1/completions`:
    - **JSON parser subset**: Extract `model`, `messages` (`role`, `content`), `prompt`, `stream`, `stream_options.include_usage`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop` (string or array up to 4), `chat_template_kwargs.enable_thinking`. Skip unknown valid JSON fields without error.
    - **Defaults**: `temperature = 0.0` (greedy deterministic), `enable_thinking = false`.
    - **SSE streaming (`stream: true`)**: `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `Connection: close`. Buffer partial UTF-8 bytes from `fn_decode_token` until valid codepoints form, then JSON-escape (`\"`, `\\`, `\n`, `\r`, `\t`, `\u00XX`). Emit role delta (`""`), content deltas, final delta (`finish_reason`: `"stop"` or `"length"`), optional usage chunk (`choices: []`), and `data: [DONE]\n\n`.
- **Multi-turn Qwen3 / Qwen3.6 framing**: Resolve `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`, `"system"`, `"user"`, `"assistant"` via `fn_ht_lookup_tok` (no BOS). Frame each message `[<|im_start|>] + BPE(role) + [198] + BPE(content) + [<|im_end|>, 198]` (stripping `<think>...</think>` from historical assistant turns), then append `[<|im_start|>] + BPE("assistant") + [198, <think>, 271, </think>, 271]` (`enable_thinking=false`) or `[..., <think>, 198]` (`enable_thinking=true`).

## 7. Verification Contract (`bench/serve_harness.py`)

`bench/serve_harness.py` validates `build/engine_serve` against:
1. **Binary audit**: `ldd build/engine_serve` shows `libcuda.so.1` only (zero `libc.so.6`, zero `DT_VERNEED`, W^X `PT_LOAD`).
2. **Lifecycle & routing**: `/health` (`200`), `/v1/models` (`<model_id>`), `404` on unknown model, `400` on malformed JSON / context overflow, `204` on `OPTIONS`.
3. **Completion & SSE**: Non-streaming and streaming (`data: {...}\n\n` + `data: [DONE]\n\n`) on `/v1/chat/completions` (multi-turn) and `/v1/completions`, plus UTF-8 multi-byte token boundaries.
4. **Concurrency & disconnect**: Parallel requests up to `N` slots interleaving cleanly, `503` + `Retry-After: 1` when `N+1` arrives, and mid-stream client disconnect releasing the slot for immediate reuse.
5. **VRAM ceiling**: `peak_vram <= 7639 MiB` on `gpu`/`hybrid` and `0 MiB` on `--tier cpu`.

## 8. Out of Scope (v1)

- `--api-key` bearer authentication (server binds `127.0.0.1` only).
- Native TLS/HTTPS inside the ELF64 binary.
- Anthropic `/v1/messages`, embeddings, or multimodal/vision endpoints.
- Multi-GPU, tensor-parallel, or cross-request prefix KV/GDN caching.
- Cross-slot batched decode (`B > 1` decode across active slots) and internal `fn_prefill_batch_hybrid` GPU sync-pipeline rewrites.

## 9. Hybrid Multi-Slot Optimization Addendum

Status: **Locked** (Wayfinder Map: [hybrid-multislot-map.md](wayfinder/hybrid-multislot-map.md))

### 9.1 Shared CUDA Graphs via Device-Pointer Indirection

- **32-byte `d_tok_pos` / `h_tok_pos` slot context**: Widen the existing 256-byte `d_tok_pos` device buffer and `h_tok_pos` pinned staging struct from `8 B` to `32 B`:
  - `+0: u32 tok_id`, `+4: u32 pos`, `+8: u64 d_kv_cache`, `+16: u64 d_ssm_state`, `+24: u64 d_conv_state`.
  - Update the 3 existing `cuMemcpyHtoDAsync_v2` host pack sites in `src/hybrid_runtime_emit.py` (`fn_forward_token_hybrid` and `fn_prefill_batch_hybrid`) from `8 B` to `32 B`.
- **PTX indirection (4 kernels only)**: Update `gdn_conv1d_silu`, `gdn_recurrence`, `split_qg_qknorm_rope_kv`, and `gqa_attention_fp16_hd256_gated` in `src/ptx_moe_kernels.py` and their 4 call sites in `fn_h_rec_pre_moe` (`src/hybrid_runtime_emit.py`) to pass layer byte offsets and add the base pointer loaded from `d_tok_pos`.
- **Zero extra graph VRAM**: Keep the single startup-captured `64`-graph set (`0 B` VRAM/slot, `0` new `CUDA_SYMS`, `0 ms` capture stall). Delete `.sft_hyb_direct` in `src/serve_runtime_emit.py` and route all slots `0..N-1` through `fn_forward_token_hybrid` and `fn_prefill_batch_hybrid`. Keep `hybrid_vram_reserve = 150 MiB * (cfg_slots - 1)` and existing `live_free - 512 MiB` / `<= 7639 MiB` checks unchanged.

### 9.2 Hybrid Batched Prefill Dispatch & Immediate First-Token Emit

- **Hybrid chunk sizing**: Default `--prefill-chunk` to `64` when `active_tier == TIER_HYBRID` (keep `16` on `cpu`/`gpu`). Always clamp each hybrid batched prefill call to `batch_len = min(remaining, cfg_prefill_chunk, 64)`.
- **`fn_serve_prefill_hybrid` wrapper contract (`src/serve_runtime_emit.py`)**:
  - Route `batch_len == 1` remainders directly to `fn_serve_forward_token`.
  - Swap `d_kv_cache`, `d_ssm_state`, and `d_conv_state` for `slot_idx` before calling `fn_prefill_batch_hybrid(tok_buf, start_pos, batch_len, compute_logits)`.
  - When `compute_logits == 1` (final prompt chunk), sync `cfg_greedy = 0`, `cfg_temp = slot[S_TEMP]`, `cfg_top_p = slot[S_TOP_P]`, and `cfg_seed = slot[S_SEED]` before the call, and write back `slot[S_SEED] = cfg_seed` after return.
  - Leave `fn_prefill_batch_hybrid`'s layer-39 partial-chunk loop untouched.
- **Immediate first-token emission (`src/emit_serve.py`)**: Upon `SLOT_PREFILL -> SLOT_DECODE`, emit `S_NEXT_TOK` immediately (subject to stop-token and `max_tokens` checks) before advancing to the next round-robin slot, removing the deferred-emit TTFT penalty.

### 9.3 Hybrid Multi-Slot Verification Contract (`bench/serve_harness.py`)

Add/enforce these checks on `Qwen3.6-35B-A3B-UD-IQ4_XS` (`c=4`, Lenovo LOQ):
1. **Hybrid `c=4` TTFT**: Average TTFT `<= 4800 ms` (down from `9124 ms` baseline).
2. **Aggregate decode parity**: Slots `1..N-1` match slot `0` decode throughput (zero direct-launch penalty; aggregate `c=4` decode tracks single-slot CUDA Graph rate).
3. **Greedy-Decode Parity**: Exact token sequence match across all slots `0..N-1` under `temperature = 0.0` against the single-slot **Benchmark Baseline** (`llama.cpp`).
4. **VRAM ceiling**: `peak_vram <= 7639 MiB` with `0 B` additional graph VRAM per slot.
