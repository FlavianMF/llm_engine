# Research: Hybrid Batched Prefill (`fn_prefill_batch_hybrid`) Audit & Chunk Sizing

`labels: wayfinder:research`
`status: closed`
`assignee: research-subagent`
`blocked_by: []`

## Question

Audit `fn_prefill_batch_hybrid` in [src/hybrid_runtime_emit.py](../../../src/hybrid_runtime_emit.py) and the prefill loop in [src/emit_serve.py](../../../src/emit_serve.py) to list every assumption `fn_prefill_batch_hybrid` makes about slot 0 globals (`d_kv_cache`, `d_ssm_state`, `d_conv_state`, `cu_graph_*`, the 8 MiB `pf_*` host arena, `cfg_temp`/`cfg_top_p`/`cfg_seed`, `batch_len <= 64`, and `compute_logits` on partial vs final chunks). Estimate `c=4` TTFT and active-decode ITL impact on `Qwen3.6-35B-A3B-UD-IQ4_XS` for chunk sizes `16`, `32`, and `64`.

## Resolution

Answered in [Research Report: Hybrid Batched Prefill (`fn_prefill_batch_hybrid`) Audit & Chunk Sizing](../research/hybrid-multislot-02-hybrid-batched-prefill-audit.md).

- **Slot-specific vs shared graphs**: Only `cu_graph_prefix` (`L1912`) and `cu_graph_step[L]` (`L2187`) bake slot 0 `d_kv_cache`/`d_ssm_state`/`d_conv_state`. `cu_graph_shexp[L]` and `cu_graph_last_logits` are slot-independent and shareable across all slots.
- **8 MiB `pf_*` host arena**: Uses `7.258 MiB` (`batch_len <= 64` hard cap for `Qwen3.6-35B-A3B`) and is 100% reusable across slots in `engine_serve`'s single-threaded round-robin loop with zero per-slot duplication.
- **Sampling & edge cases**: Wrapper must sync `S_TEMP`/`S_TOP_P`/`S_SEED` into `cfg_*` before final chunks (`compute_logits = 1`) and write back `cfg_seed -> S_SEED`. Clamp `batch_len` to `min(rem, cfg_prefill_chunk, 64)`, pass `S_PROMPT_PTR + S_POS * 4`, and route `batch_len == 1` to `fn_serve_forward_token` to avoid 8-expert thread starvation.
- **`c=4` TTFT vs ITL trade-off (`P ≈ 38`)**: Current deferred first-token emission (`emit_serve.py:555-561`) yields `~5.4–7.4 s` at `chunk=64` (`~5.9–8.0 s` at `16`, `~5.6–7.6 s` at `32`). Emitting `S_NEXT_TOK` immediately on `SLOT_PREFILL -> SLOT_DECODE` cuts `chunk=64` `c=4` TTFT to `~3.3–4.6 s` (vs `~2.3–3.1 s` active-decode ITL spike), flagging a risk against the `<= 3000 ms` target for grilling ticket `04`.
