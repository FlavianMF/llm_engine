# Grilling: Multi-Slot Concurrent KV/GDN Batching & VRAM Budget

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: [02-research-multi-slot-vram-and-linux-socket-abi.md]`

## Question

Given the per-slot VRAM measurements from [Research: Multi-Slot KV/GDN VRAM Budget & Linux x86-64 Socket/Epoll ABI](02-research-multi-slot-vram-and-linux-socket-abi.md), what should the maximum concurrent slot count `N`, per-slot context length, scheduling policy (continuous batching vs. round-robin token-step), and CUDA Graph strategy be for `build/engine_serve`?

## Resolution

- **Concurrent slots & context length**: `--ctx-size 4096` default per slot; `--slots auto` (default) auto-maximizes `N = floor((live_free - 512 MiB) / slot_bytes)` via `cuMemGetInfo_v2`, capped at `MAX_SLOTS = 16` (`13` slots on `Qwen3.6-35B-A3B`, `15` slots on `Qwen3-0.6B` before WDDM overhead). Explicit `--slots <N>` overrides up to `MAX_SLOTS = 16` and clamps/fails fast if exceeding `live_free - 512 MiB`.
- **Allocation timing**: Eagerly allocate KV/GDN buffers for all `N` slots at startup (after `cuMemGetInfo_v2` sizing) to guarantee zero mid-stream `CUDA_ERROR_OUT_OF_MEMORY` and keep a fixed slot pointer table.
- **Scheduling policy**: Round-robin 1-token-step across active slots in v1, reusing existing `B = 1` forward pass and PTX kernels with per-slot KV/GDN base pointer swap.
- **CUDA Graph strategy**: Lazily capture one CUDA Graph per slot on that slot's first decode step (up to `MAX_SLOTS = 16`), falling back to direct `cuLaunchKernel` if graph capture fails due to memory limits.
