# Grilling: Multi-Slot Prefill Chunking & Active Decode Interleaving

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: [04-grilling-multi-slot-kv-gdn-batching-and-vram-budget.md]`

## Question

With round-robin 1-token-step decode established in [Grilling: Multi-Slot Concurrent KV/GDN Batching & VRAM Budget](04-grilling-multi-slot-kv-gdn-batching-and-vram-budget.md), how should `build/engine_serve` chunk long prompt prefills and interleave prefill work with active decode streams so TTFT and inter-token latency stay bounded?

## Resolution

- **Prefill chunk size**: `--prefill-chunk 16` default (up to 16 prompt tokens per round-robin cycle per prefilling slot).
- **Round-robin interleaving**: Each round-robin cycle steps every `DECODE` slot by 1 token and every `PREFILL` slot by up to `--prefill-chunk` tokens, preventing TTFT starvation under continuous load.
- **Context overflow**: Reject requests where `prompt_tokens >= ctx_size` with `400` (`context_length_exceeded`) before mutating any slot state (no silent truncation).
- **Slot state reset**: Reset `pos = 0` and zero GDN `ssm_state`/`conv_state` on every slot acquisition; no cross-request prefix caching in v1.
