# Grilling: Per-Slot Graph Architecture, VRAM Headroom & Capture Fallback

`labels: wayfinder:grilling`
`status: closed`
`assignee: agent`
`blocked_by: [01-research-per-slot-graph-vs-indirection.md]`

## Question

Based on [Research: Per-Slot CUDA Graph Capture vs Device-Pointer Indirection](01-research-per-slot-graph-vs-indirection.md), choose between lazy per-slot `CUgraphExec` capture and device-pointer indirection for hybrid slots `0..N-1`, and lock startup VRAM reservation (`live_free - 512 MiB`, `<= 7639 MiB`) and per-slot direct-launch fallback behavior when graph capture fails.

## Resolution

- **Graph architecture (Option B — Device-Pointer Indirection)**:
  - Widen the existing 256-byte `d_tok_pos` and `h_tok_pos` staging buffer from `8 B` to `32 B`: `{+0: u32 tok_id, +4: u32 pos, +8: u64 d_kv_cache, +16: u64 d_ssm_state, +24: u64 d_conv_state}`.
  - Update the 4 state-touching PTX kernels in `src/ptx_moe_kernels.py` (`gdn_conv1d_silu`, `gdn_recurrence`, `split_qg_qknorm_rope_kv`, `gqa_attention_fp16_hd256_gated`) and their 4 call sites in `fn_h_rec_pre_moe` (`src/hybrid_runtime_emit.py`) to pass layer byte offsets and add the base pointer loaded from `d_tok_pos`.
  - Keep a single shared startup-captured graph set (`64` graphs total, `0 B` VRAM/slot, `0` new `CUDA_SYMS`, `0 ms` capture stall).
- **Direct-launch removal & fallback**:
  - Delete `.sft_hyb_direct` in `src/serve_runtime_emit.py` and route all slots `0..N-1` through `fn_forward_token_hybrid` (and `fn_prefill_batch_hybrid` in ticket 04).
  - Keep startup `fn_hybrid_capture_graphs` failure fatal (matching single-slot `engine_hybrid`); no per-slot runtime capture fallback is needed.
- **VRAM headroom**:
  - Keep `hybrid_vram_reserve = 150 MiB * (cfg_slots - 1)` and existing `live_free - 512 MiB` / `<= 7639 MiB` ceiling checks unchanged.
