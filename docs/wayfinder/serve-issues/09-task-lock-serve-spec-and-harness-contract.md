# Task: Lock `docs/serve-spec.md` & `bench/serve_harness.py` Verification Contract

`labels: wayfinder:task`
`status: closed`
`assignee: agent`
`blocked_by: [03-grilling-unified-serve-binary-and-tier-routing.md, 04-grilling-multi-slot-kv-gdn-batching-and-vram-budget.md, 05-grilling-http-sse-parser-and-error-contract.md, 06-prototype-raw-elf64-http-sse-echo.md, 07-grilling-prefill-chunking-and-slot-interleaving.md, 08-grilling-client-disconnect-and-slot-reclamation.md]`

## Question

With all design, VRAM budget, ABI, HTTP/SSE, batching, prefill chunking, and disconnect decisions closed, synthesize the implementation-ready specification in `docs/serve-spec.md` and lock the verification contract for `bench/serve_harness.py`.

## Resolution

Locked implementation-ready specification in [docs/serve-spec.md](../../serve-spec.md) covering the zero-libc ELF64 contract, `--tier auto|cpu|gpu|hybrid`, `cuMemGetInfo_v2` auto-maximized `--slots` (`MAX_SLOTS = 16`), eager KV/GDN allocation, lazy per-slot CUDA Graph capture, round-robin 1-token decode + `--prefill-chunk 16` interleaving, `epoll` disconnect reclamation, HTTP/1.1 + SSE wire contract, and `bench/serve_harness.py` verification gates.
