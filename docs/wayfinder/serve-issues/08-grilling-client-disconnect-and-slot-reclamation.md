# Grilling: Client Disconnect Detection & Mid-Stream Slot Reclamation

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: [05-grilling-http-sse-parser-and-error-contract.md]`

## Question

With the HTTP/1.1 + SSE wire contract and `503` busy behavior settled in [Grilling: Raw x86-64 JSON Parser, SSE Framing, Auth & Error Contract](05-grilling-http-sse-parser-and-error-contract.md), how should `build/engine_serve` detect client disconnects (`EPOLLRDHUP`, `EPOLLHUP`, `EPIPE`) mid-stream, abort generation, and reclaim the KV/GDN slot without leaking fds or corrupting CUDA Graph state?

## Resolution

- **Disconnect detection**: Register `EPOLLIN | EPOLLRDHUP` on every client `cfd`. Run `epoll_wait(timeout=0)` once per round-robin cycle when any slot is active (`timeout=-1` when idle), and treat `-EPIPE` / `-ECONNRESET` from `sendto(..., MSG_NOSIGNAL)` as immediate disconnect.
- **Slot reclamation & CUDA Graph safety**: Reclaim disconnected slots only at round-robin step boundaries (after the current step finishes). Call `epoll_ctl(DEL)` + `close(cfd)`, mark the slot `FREE`, and preserve its preallocated KV/GDN buffers and captured CUDA Graph (next acquisition resets `pos = 0` and zeroes GDN states).
- **Slow-client backpressure**: On `-EAGAIN` during `sendto`, arm `EPOLLOUT` with a `10s` idle write timeout; if no write progress occurs within `10s`, close `cfd` and reclaim the slot.
