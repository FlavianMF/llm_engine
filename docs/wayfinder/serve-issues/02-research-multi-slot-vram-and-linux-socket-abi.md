# Research: Multi-Slot KV/GDN VRAM Budget & Linux x86-64 Socket/Epoll ABI

`labels: wayfinder:research`
`status: closed`
`assignee: research-subagent`
`blocked_by: []`

## Question

1. What is the exact per-slot VRAM footprint (KV cache + GDN `ssm_state` + `conv_state` + scratch) for `Qwen3-0.6B-Q8_0.gguf` and `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` on the RTX 5050 (`<= 7639 MiB` ceiling), and how many concurrent slots `N` fit without evicting GPU-resident expert layers?
2. What are the exact Linux x86-64 syscall numbers, struct layouts (`sockaddr_in`, `epoll_event`), and non-blocking I/O flags (`SOCK_NONBLOCK`, `SO_REUSEADDR`, `TCP_NODELAY`, `MSG_NOSIGNAL`) needed for a zero-libc raw ELF64 HTTP/1.1 + SSE server?

## Resolution

Answered in [Research Report: Multi-Slot VRAM Footprint & Linux x86-64 Socket/Epoll ABI](../research/serve-02-multi-slot-vram-and-linux-socket-abi.md).
- Per-slot state (KV + GDN): `448.00 MiB` (`Qwen3-0.6B` @ 4096) and `142.81 MiB` (`Qwen3.6-35B-A3B` @ 4096, up to 13 arithmetic slots in `7639 MiB`, gated by live `cuMemGetInfo_v2`).
- Header-verified x86-64 syscall numbers (`socket=41`, `bind=49`, `listen=50`, `accept4=288`, `epoll_create1=291`, `epoll_ctl=233`, `epoll_wait=232`, `sendto=44`, `recvfrom=45`) and packed `12 B` `struct epoll_event` / `16 B` `struct sockaddr_in`.
