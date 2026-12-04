# Research Report: Per-Slot CUDA Graph Capture vs Device-Pointer Indirection

Ticket: [Research: Per-Slot CUDA Graph Capture vs Device-Pointer Indirection](../hybrid-multislot-issues/01-research-per-slot-graph-vs-indirection.md)

## Recommendation

**Use Option B (Device-pointer indirection via the existing `d_tok_pos` device struct).**

Option B adds **0 bytes** of VRAM per slot, **0** extra CUDA Graphs, **0** new `libcuda.so.1` imports, **0 ms** lazy capture stall, and **+0.32 us** per token on the existing `cuMemcpyHtoDAsync_v2` call. It requires editing only **4 PTX kernels** in `src/ptx_moe_kernels.py` and **4 call sites** inside a single function (`fn_h_rec_pre_moe` in `src/hybrid_runtime_emit.py`), unlocks shared-graph execution for both `fn_forward_token_hybrid` and `fn_prefill_batch_hybrid` across all slots `0..N-1`, and deletes the ~85-line `.sft_hyb_direct` fallback in `src/serve_runtime_emit.py`.

---

## 1. Exact Kernels & Call Sites Consuming Per-Slot State

All hybrid GPU-side consumers of `d_kv_cache`, `d_ssm_state`, and `d_conv_state` live in **one** function (`fn_h_rec_pre_moe`, [src/hybrid_runtime_emit.py](../../../src/hybrid_runtime_emit.py#L948-L1216)) and **four** PTX kernels in [src/ptx_moe_kernels.py](../../../src/ptx_moe_kernels.py). None of these four kernels are called by the dense GPU tier (`src/gpu_runtime_emit.py`).

| State Pointer | PTX Kernel (`src/ptx_moe_kernels.py`) | Call Site (`src/hybrid_runtime_emit.py`) | Current Params | Indirection Delta |
| :--- | :--- | :--- | :--- | :--- |
| `d_conv_state` | `gdn_conv1d_silu` ([L361-L382](../../../src/ptx_moe_kernels.py#L361-L382)) | `fn_h_rec_pre_moe` ([L995-L1014](../../../src/hybrid_runtime_emit.py#L995-L1014)) | 7 (`p_st` = abs ptr) | Add `p_tp` (8th param); pass `sub_idx * conv_state_stride` in `p_st`; `+2` PTX ops (`ld.global.u64` + `add.u64`) |
| `d_ssm_state` | `gdn_recurrence` ([L659-L685](../../../src/ptx_moe_kernels.py#L659-L685)) | `fn_h_rec_pre_moe` ([L1045-L1064](../../../src/hybrid_runtime_emit.py#L1045-L1064)) | 8 (`p_s` = abs ptr) | Add `p_tp` (9th param); pass `sub_idx * ssm_state_stride` in `p_s`; `+2` PTX ops (`ld.global.u64` + `add.u64`) |
| `d_kv_cache` | `split_qg_qknorm_rope_kv` ([L16-L65](../../../src/ptx_moe_kernels.py#L16-L65)) | `fn_h_rec_pre_moe` ([L1114-L1146](../../../src/hybrid_runtime_emit.py#L1114-L1146)) | 18 (`p_kc`/`p_vc` = abs ptr; **already has `p_tp`**) | 0 new params; pass K/V byte offsets in `p_kc`/`p_vc`; `+3` PTX ops (`ld.global.u64` + 2x `add.u64`) |
| `d_kv_cache` | `gqa_attention_fp16_hd256_gated` ([L220-L251](../../../src/ptx_moe_kernels.py#L220-L251)) | `fn_h_rec_pre_moe` ([L1148-L1165](../../../src/hybrid_runtime_emit.py#L1148-L1165)) | 10 (`p_kc`/`p_vc` = abs ptr; **already has `p_tp`**) | 0 new params; pass K/V byte offsets in `p_kc`/`p_vc`; `+3` PTX ops (`ld.global.u64` + 2x `add.u64`) |

- `k_args` / `k_ptrs` already hold **20** entries ([src/gpu_runtime_emit.py:66-67](../../../src/gpu_runtime_emit.py#L66-L67), [src/hybrid_runtime_emit.py:278](../../../src/hybrid_runtime_emit.py#L278)), so all four kernels stay within the existing parameter array (`<= 18` params).
- `fn_h_shexp_launch` ([L913-L941](../../../src/hybrid_runtime_emit.py#L913-L941)), `fn_h_rec_gpu_moe_and_combine` ([L1222-L1318](../../../src/hybrid_runtime_emit.py#L1222-L1318)), `fn_h_rec_post_moe` ([L1324-L1353](../../../src/hybrid_runtime_emit.py#L1324-L1353)), and `fn_h_rec_tail_logits` ([L1359-L1401](../../../src/hybrid_runtime_emit.py#L1359-L1401)) touch **zero** KV/SSM/Conv state.

---

## 2. Graph Inventory on `Qwen3.6-35B-A3B-UD-IQ4_XS`

`Qwen3.6-35B-A3B-UD-IQ4_XS` has `40` layers (`30` GDN recurrent + `10` Full-Attention). On the RTX 5050 (`7639 MiB` cap), 1-slot base places `n_gpu = 9` routed-expert layers in VRAM and `n_cpu = 31` on DDR5 (`n_gpu` decreases and `n_cpu` increases when `--slots > 1` raises `hybrid_vram_reserve` in [src/serve_runtime_emit.py:589-593](../../../src/serve_runtime_emit.py#L589-L593)).

| Graph (`fn_hybrid_capture_graphs`, [L1411-L1504](../../../src/hybrid_runtime_emit.py#L1411-L1504)) | Count (`n_gpu=9, n_cpu=31`) | Nodes / Graph | Touches KV/SSM/Conv? | Option A (Per-Slot) | Option B (Indirection) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `cu_graph_prefix` ([L1416-L1454](../../../src/hybrid_runtime_emit.py#L1416-L1454)) | `1` | `~155` | Yes (layers `0..n_gpu`) | Per-slot (`1`) | Shared (`1`) |
| `cu_graph_shexp[L]` ([L1462-L1471](../../../src/hybrid_runtime_emit.py#L1462-L1471)) | `31` (`n_cpu`) | `2` | No | Shared | Shared |
| `cu_graph_step[n_gpu..38]` ([L1473-L1486](../../../src/hybrid_runtime_emit.py#L1473-L1486)) | `30` (`n_cpu - 1`) | `12-14` | Yes (layer `L+1`) | Per-slot (`n_cpu - 1`) | Shared (`n_cpu - 1`) |
| `cu_graph_step[39]` ([L1473-L1486](../../../src/hybrid_runtime_emit.py#L1473-L1486)) | `1` | `2` (`post_moe[39]` only) | No | Shared (or per-slot if naive) | Shared |
| `cu_graph_last_logits` ([L1491-L1499](../../../src/hybrid_runtime_emit.py#L1491-L1499)) | `1` | `6` | No | Shared (or per-slot if naive) | Shared |
| **Total graphs for `N` slots** | `64` (1-slot) | — | — | `64 + (N-1) * n_cpu` (min) or `64 + (N-1) * (n_cpu + 2)` (naive) | **`64` (constant)** |

Note: `cu_graph_last_logits` and `cu_graph_step[n_layers - 1]` do not touch KV/SSM/Conv, so even Option A only strictly needs `n_cpu` (`31` at `n_gpu=9`, up to `40` at `n_gpu=0`) graphs per extra slot.

---

## 3. Measured VRAM, Capture, and Launch Overhead (RTX 5050, CUDA 13.4 WSL2)

Direct `ctypes` probe against `/usr/lib/wsl/lib/libcuda.so.1` (`sm_120`, CUDA `13040`, `2026-12-04`) capturing 10 slots x (`1` 115-node prefix + `30` 12-node step graphs = `310` graphs, `4750` nodes) and timing 10,000 iterations of `cuMemcpyHtoDAsync_v2`:

| Metric | Option A (Lazy Per-Slot Capture) | Option B (Device-Pointer Indirection) | Option C (`cuGraphExecKernelNodeSetParams`) |
| :--- | :--- | :--- | :--- |
| **VRAM overhead / slot** | **`3.60 MiB/slot`** (`36.00 MiB` / 10 slots; `~54 MiB` at 15 extra slots; untracked by `vram_alloc_bytes`) | **`0 bytes`** (reuses existing 256 B `d_tok_pos` at [L664](../../../src/hybrid_runtime_emit.py#L664) and 64 KiB `h_staging` at [L700-L701](../../../src/hybrid_runtime_emit.py#L700-L701)) | `0 bytes` VRAM (host BSS structs only) |
| **First-use capture + upload stall** | **`4.20 ms/slot`** (`3.66 ms` capture/instantiate + `0.54 ms` 1st launch) | **`0 ms`** | `0 ms` |
| **Per-token launch delta** | `0 us` | **`+0.32 us`** (`cuMemcpyHtoDAsync_v2`: `8.94 us` for 8 B vs `9.26 us` for 32 B) | `80` driver calls / slot switch (`30*2` GDN + `10*2` Full-Attn nodes) |
| **New `CUDA_SYMS` (`src/cuda_emit.py`)** | `0` (optional `cuGraphDestroy` to avoid leaking template `CUgraph`) | **`0`** | `4` (`cuGraphGetNodes`, `cuGraphNodeGetType`, `cuGraphKernelNodeGetParams`, `cuGraphExecKernelNodeSetParams`) |
| **Zero-Toolchain complexity** | High: `slot_graph_prefix[16]`, `slot_graph_step[16][64]`, non-fatal lazy capture, VRAM reserve adjustment, keep `.sft_hyb_direct` fallback, update `fn_prefill_batch_hybrid` | **Low**: 32-byte `d_tok_pos` layout, 4 PTX edits (~10 instructions total), 4 call sites in `fn_h_rec_pre_moe`, delete `.sft_hyb_direct` | Very high: hand-assembled 88-byte `CUDA_KERNEL_NODE_PARAMS` patching for 80 nodes |

---

## 4. Option B Layout & Integration Sketch

Extend `d_tok_pos` (already 256 bytes, [src/hybrid_runtime_emit.py:664](../../../src/hybrid_runtime_emit.py#L664)) and `h_tok_pos` (at `h_staging + 46144`, 64-byte aligned, `19,392` bytes free, [src/hybrid_runtime_emit.py:700-L701](../../../src/hybrid_runtime_emit.py#L700-L701)) from 8 bytes to a 32-byte slot context:

```text
+0:  u32 tok_id
+4:  u32 pos
+8:  u64 d_kv_cache
+16: u64 d_ssm_state
+24: u64 d_conv_state
```

1. **Host pack sites** (3 places in `src/hybrid_runtime_emit.py`: `fn_forward_token_hybrid` [L1719-L1728](../../../src/hybrid_runtime_emit.py#L1719-L1728) and `fn_prefill_batch_hybrid` [L1903-L1910](../../../src/hybrid_runtime_emit.py#L1903-L1910), [L2150-L2157](../../../src/hybrid_runtime_emit.py#L2150-L2157)): store `d_kv_cache`, `d_ssm_state`, `d_conv_state` at `[h_tok_pos + 8/16/24]` and change the existing `cuMemcpyHtoDAsync_v2` length from `8` to `32`.
2. **Capture & call sites** (`fn_h_rec_pre_moe`): pass layer byte offsets (`sub_idx * stride`) instead of adding `d_conv_state` / `d_ssm_state` / `d_kv_cache` on the host; append `d_tok_pos` as the last param of `gdn_conv1d_silu` and `gdn_recurrence`.
3. **PTX kernels** (`src/ptx_moe_kernels.py`): load the base pointer from `[%tp + 8/16/24]` once per thread (L1/L2 cached, uniform across CTA) and add the baked layer byte offset.
4. **Serve router** (`src/serve_runtime_emit.py:863-956`): after swapping `d_kv_cache` / `d_ssm_state` / `d_conv_state` for `slot_idx`, dispatch **all** slots `0..N-1` directly to `fn_forward_token_hybrid` and remove `.sft_hyb_direct`. Standalone `engine_hybrid` continues to work unchanged.
