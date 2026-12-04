# Wayfinder Map: Raw Machine Code API Server (`engine_serve`)

`labels: wayfinder:map`

## Destination

Lock an implementation-ready specification ([docs/serve-spec.md](../../serve-spec.md)) for `build/engine_serve`: a standalone, Zero-Toolchain, W^X raw x86-64 ELF64 HTTP/1.1 + SSE API server (`127.0.0.1:8080`) that loads any supported GGUF and serves OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) with multi-slot concurrent KV/GDN batching within the Lenovo LOQ `7639 MiB` VRAM ceiling.

## Notes

- Domain & constraints: [GLOSSARY.md](../../../GLOSSARY.md) (**Raw Machine Code Engine**, **Host Binary**, **GPU Kernel**, **Zero-Toolchain Rule**, **Execution Tier**, **Greedy-Decode Parity**).
- Skills every session should consult: `grilling`, `domain-modeling` (for `wayfinder:grilling`), `research` (for `wayfinder:research`), `prototype` (for `wayfinder:prototype`).
- Hardware target: Lenovo LOQ (Intel i7-13650HX, DDR5-4800, NVIDIA RTX 5050 8 GB, `peak_vram <= 7639 MiB`).
- Binary contract: single dedicated W^X dynamic ELF64 **Host Binary** (`build/engine_serve`) linked only to `DT_NEEDED: libcuda.so.1` (zero `libc.so.6`, zero `DT_VERNEED`, 16-byte `RSP` alignment before GOT calls).

## Decisions so far

<!-- one line per closed ticket: - [Title](link): one-line gist -->

- [Research: OpenAI HTTP+SSE Wire Contract & GGUF Chat Framing](serve-issues/01-research-openai-sse-and-gguf-chat-template.md): HTTP/1.1 + SSE (`Connection: close`) wire contract for `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, plus dynamic special-token lookup for multi-turn Qwen3/3.6 framing ([report](research/serve-01-openai-sse-and-gguf-chat-template.md)).
- [Research: Multi-Slot KV/GDN VRAM Budget & Linux x86-64 Socket/Epoll ABI](serve-issues/02-research-multi-slot-vram-and-linux-socket-abi.md): Per-slot VRAM (`448 MiB` Qwen3-0.6B / `142.8 MiB` Qwen3.6 @ 4096) and header-verified x86-64 socket/epoll ABI (`epoll_event` = 12 B packed, `sockaddr_in` = 16 B) ([report](research/serve-02-multi-slot-vram-and-linux-socket-abi.md)).
- [Grilling: Unified `engine_serve` Binary & Execution Tier Auto-Routing](serve-issues/03-grilling-unified-serve-binary-and-tier-routing.md): Support `--tier auto|cpu|gpu|hybrid`, lazy `cuInit` (0 MiB VRAM on CPU), and GGUF basename / `"default"` / `"*"` model validation (`404` otherwise).
- [Grilling: Multi-Slot Concurrent KV/GDN Batching & VRAM Budget](serve-issues/04-grilling-multi-slot-kv-gdn-batching-and-vram-budget.md): Auto-maximize `--slots` via `cuMemGetInfo_v2` (up to `MAX_SLOTS = 16`, default `ctx=4096`), eager KV/GDN allocation, round-robin 1-token-step scheduling, and lazy per-slot CUDA Graph capture with direct launch fallback.
- [Grilling: Raw x86-64 JSON Parser, SSE Framing, Auth & Error Contract](serve-issues/05-grilling-http-sse-parser-and-error-contract.md): Extract OpenAI JSON subset (skip unknown fields), default `temperature=0.0` and `enable_thinking=false`, CORS `*` + `OPTIONS 204`, `503` when full, `4 MiB` body cap (`413`), and no `--api-key` in v1.
- [Prototype: Minimal Raw ELF64 HTTP/1.1 + SSE Echo Server](serve-issues/06-prototype-raw-elf64-http-sse-echo.md): Validated zero-libc `9520` B static W^X ELF64 `socket`/`epoll`/`TCP_NODELAY` server streaming `GET /health` and OpenAI SSE `data: {...}\n\n` chunks + `[DONE]` via `curl` ([proto_sse_echo.py](../../src/proto_sse_echo.py)).
- [Grilling: Multi-Slot Prefill Chunking & Active Decode Interleaving](serve-issues/07-grilling-prefill-chunking-and-slot-interleaving.md): Chunk prefill at `--prefill-chunk 16` per round-robin cycle alongside 1-token decode steps, reject `prompt_tokens >= ctx_size` with `400`, and zero slot state per request (no prefix cache in v1).
- [Grilling: Client Disconnect Detection & Mid-Stream Slot Reclamation](serve-issues/08-grilling-client-disconnect-and-slot-reclamation.md): Detect disconnects via `epoll_wait(timeout=0)` (`EPOLLRDHUP`) + `MSG_NOSIGNAL` (`EPIPE`), reclaim slot at step boundary preserving CUDA Graph, and drop `EAGAIN` clients after `10s`.
- [Task: Lock `docs/serve-spec.md` & `bench/serve_harness.py` Verification Contract](serve-issues/09-task-lock-serve-spec-and-harness-contract.md): Locked implementation-ready specification in [docs/serve-spec.md](../../serve-spec.md).

## Not yet specified

<!-- all fog graduated to tickets -->

## Out of scope

- `--api-key` bearer authentication in v1 (server binds `127.0.0.1` only).
- Native TLS/HTTPS inside the ELF64 binary (terminate TLS via reverse proxy).
- Anthropic `/v1/messages`, embeddings, or multimodal/vision endpoints in v1.
- Multi-GPU, tensor-parallel, or distributed cluster serving.
