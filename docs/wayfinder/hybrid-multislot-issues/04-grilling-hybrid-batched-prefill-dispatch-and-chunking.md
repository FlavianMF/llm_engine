# Grilling: Hybrid Batched Prefill Dispatch, Chunk Sizing & Sampling Isolation

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: [02-research-hybrid-batched-prefill-audit.md, 03-grilling-per-slot-graph-architecture-and-vram-fallback.md]`

## Question

Based on [Research: Hybrid Batched Prefill (`fn_prefill_batch_hybrid`) Audit & Chunk Sizing](02-research-hybrid-batched-prefill-audit.md) and [Grilling: Per-Slot Graph Architecture, VRAM Headroom & Capture Fallback](03-grilling-per-slot-graph-architecture-and-vram-fallback.md), decide how `engine_serve` dispatches hybrid prefill chunks into `fn_prefill_batch_hybrid` across slots `0..N-1`: default `--prefill-chunk` on hybrid (`16` vs `32` vs `64`), TTFT vs decode ITL trade-off, partial vs final chunk `compute_logits` handling, per-slot sampling isolation (`S_TEMP`, `S_TOP_P`, `S_SEED`), and fallback when a slot has no captured graph.

## Resolution

- **Default `--prefill-chunk`**: Default to `64` on `hybrid` tier (keep `16` on `cpu` and `gpu`). Always clamp each hybrid batched prefill call to `min(remaining, cfg_prefill_chunk, 64)`.
- **Immediate first-token emission**: Upon `SLOT_PREFILL -> SLOT_DECODE` in `src/emit_serve.py`, emit `S_NEXT_TOK` immediately (after stop-token and `max_tokens` checks) before advancing to the next slot, eliminating the `~2.1–2.8 s` deferred-emit penalty.
- **`c=4` TTFT acceptance bar**: Set to `<= 4800 ms` (down from `9124 ms`, matching measured `fn_prefill_batch_hybrid` throughput). Internal `fn_prefill_batch_hybrid` sync-pipeline rewrites are out of scope.
- **`fn_serve_prefill_hybrid` wrapper contract**:
  - Route `batch_len == 1` remainders directly to `fn_serve_forward_token`.
  - Swap `d_kv_cache`, `d_ssm_state`, and `d_conv_state` for `slot_idx` before calling `fn_prefill_batch_hybrid` (relies on Option B 32 B `d_tok_pos` indirection; no graph-capture fallback needed).
  - Sync `cfg_greedy = 0`, `cfg_temp`, `cfg_top_p`, and `cfg_seed` before `compute_logits == 1`, and write back `slot[S_SEED] = cfg_seed` after return.
  - Leave `fn_prefill_batch_hybrid`'s layer-39 partial-chunk loop untouched.
