# Research: Per-Slot CUDA Graph Capture vs Device-Pointer Indirection

`labels: wayfinder:research`
`status: closed`
`assignee: research-subagent`
`blocked_by: []`

## Question

Compare two hybrid multi-slot CUDA Graph strategies for slots `1..N-1` in [src/hybrid_runtime_emit.py](../../../src/hybrid_runtime_emit.py) and [src/serve_runtime_emit.py](../../../src/serve_runtime_emit.py):
1. **Lazy per-slot `CUgraphExec` capture**: capture `prefix`, `step[L]`, and `last_logits` per slot while sharing `cu_graph_shexp[L]`.
2. **Device-pointer indirection**: capture one shared graph set whose PTX kernels read the active slot's `d_kv_cache`, `d_ssm_state`, and `d_conv_state` pointers from a small device struct updated via `cuMemcpyHtoDAsync`.

Surface the exact VRAM cost per slot (`n_cpu_layers` graphs on `Qwen3.6-35B-A3B-UD-IQ4_XS`), which kernels in [src/ptx_moe_kernels.py](../../../src/ptx_moe_kernels.py) touch KV/SSM/Conv pointers, and the capture/launch overhead and implementation complexity of each option.

## Resolution

Report: [hybrid-multislot-01-per-slot-graph-vs-indirection.md](../research/hybrid-multislot-01-per-slot-graph-vs-indirection.md)

- **Recommendation**: **Option B (Device-pointer indirection)** via the existing 256-byte `d_tok_pos` device buffer (`{ u32 tok_id, u32 pos, u64 d_kv_cache, u64 d_ssm_state, u64 d_conv_state }`, 32 bytes total).
- **Exact kernel surface**: Only 4 PTX kernels in `src/ptx_moe_kernels.py` (`gdn_conv1d_silu`, `gdn_recurrence`, `split_qg_qknorm_rope_kv`, `gqa_attention_fp16_hd256_gated`) called from one function (`fn_h_rec_pre_moe` in `src/hybrid_runtime_emit.py`) consume KV/SSM/Conv pointers. The two KV kernels already receive `p_tp` (`d_tok_pos`).
- **Measured overhead (RTX 5050, CUDA 13.4 WSL2)**:
  - **Option A**: `31`–`33` graphs/slot at `n_gpu=9, n_cpu=31` (`cu_graph_last_logits` and `cu_graph_step[39]` are also slot-independent), costing **`3.60 MiB/slot`** untracked VRAM and **`4.20 ms/slot`** first-use capture+upload stall, plus per-slot graph arrays and fallback paths.
  - **Option B**: **`0 bytes`** VRAM/slot, **`0`** extra graphs, **`0`** new `CUDA_SYMS`, **`0 ms`** capture stall, and **`+0.32 us/token`** (`8.94 us` -> `9.26 us`) to widen the existing `cuMemcpyHtoDAsync_v2(d_tok_pos, h_tok_pos, 32)`. Unlocks shared graphs for both decode and `fn_prefill_batch_hybrid` across all slots and deletes `.sft_hyb_direct` in `src/serve_runtime_emit.py`.
  - **Option C (`cuGraphExecKernelNodeSetParams`)**: Rejected under Zero-Toolchain (requires 4 new `CUDA_SYMS` and hand-assembled patching of 80 kernel nodes per slot switch).
