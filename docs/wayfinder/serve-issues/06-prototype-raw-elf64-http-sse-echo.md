# Prototype: Minimal Raw ELF64 HTTP/1.1 + SSE Echo Server

`labels: wayfinder:prototype`
`status: closed`
`assignee: agent`
`blocked_by: [02-research-multi-slot-vram-and-linux-socket-abi.md, 05-grilling-http-sse-parser-and-error-contract.md]`

## Question

Does a throwaway raw x86-64 ELF64 HTTP/1.1 + SSE echo server using `socket`/`bind`/`listen`/`epoll` and `TCP_NODELAY` stream `data: {...}\n\n` chunks cleanly to `curl` and the official OpenAI Python SDK without `libc.so.6`?

## Resolution

- **Validated**: Throwaway static W^X ELF64 server ([src/proto_sse_echo.py](../../../src/proto_sse_echo.py) -> `build/proto_sse_echo`, `9520` bytes, `ldd`: `not a dynamic executable`) using raw Linux x86-64 syscalls (`socket`, `setsockopt(SO_REUSEADDR, TCP_NODELAY)`, `bind`, `listen`, `epoll_create1`, `epoll_ctl`, `epoll_wait`, `accept4`, `recvfrom`, `sendto(MSG_NOSIGNAL)`, `close`).
- **Observed**: `curl -sS -N -i` received `HTTP/1.1 200 OK` JSON on `GET /health` and streamed all 5 OpenAI SSE `data: {...}\n\n` chunks + `data: [DONE]\n\n` cleanly on `POST /v1/chat/completions`.
- **Gap noted**: `openai` Python SDK is not installed in the system Python (`ModuleNotFoundError: No module named 'openai'`), so SDK-level streaming will be verified in `bench/serve_harness.py`.
