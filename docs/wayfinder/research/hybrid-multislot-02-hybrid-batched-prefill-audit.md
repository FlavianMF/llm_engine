# Research Report: Hybrid Batched Prefill (`fn_prefill_batch_hybrid`) Audit & Chunk Sizing

Ticket: [Research: Hybrid Batched Prefill (`fn_prefill_batch_hybrid`) Audit & Chunk Sizing](../hybrid-multislot-issues/02-research-hybrid-batched-prefill-audit.md)

## 1. Slot 0 Globals & CUDA Graph Classification

`fn_prefill_batch_hybrid` ([src/hybrid_runtime_emit.py:1871-2288](../../../src/hybrid_runtime_emit.py#L1871-L2288)) never reads `d_kv_cache`, `d_ssm_state`, or `d_conv_state` directly. Those pointers enter only through `fn_h_rec_pre_moe` ([src/hybrid_runtime_emit.py:997,1047,1116](../../../src/hybrid_runtime_emit.py#L997-L1116)), which `fn_hybrid_capture_graphs` ([src/hybrid_runtime_emit.py:1411-1504](../../../src/hybrid_runtime_emit.py#L1411-L1504)) bakes by value into CUDA Graphs at startup. Swapping those three globals in `serve_runtime_emit.py` does not redirect already-captured graphs.

| Graph Handle | Captured Contents | Touches KV/SSM/Conv? | Shareable Across Slots? | Launch Sites in `fn_prefill_batch_hybrid` |
| :--- | :--- | :--- | :--- | :--- |
| `cu_graph_prefix` | `kf_embed_q8_0` + GPU layers `0..n_gpu-1` + `fn_h_rec_pre_moe(n_gpu, dtoh=1)` | **Yes** (slot 0 baked) | **No** (per-slot or direct fallback) | [L1912-1913](../../../src/hybrid_runtime_emit.py#L1912-L1913) |
| `cu_graph_step[L]` | `fn_h_rec_post_moe(L)` + `fn_h_rec_pre_moe(L+1, dtoh=1)` (`L < n_layers-1`) | **Yes** (slot 0 baked) | **No** (per-slot or direct fallback) | [L2187-2189](../../../src/hybrid_runtime_emit.py#L2187-L2189) |
| `cu_graph_shexp[L]` | `fn_h_shexp_launch` ([L913-941](../../../src/hybrid_runtime_emit.py#L913-L941)) | **No** (weights + shared scratch) | **Yes** (already shared at `serve_runtime_emit.py:910`) | [L1916-1918](../../../src/hybrid_runtime_emit.py#L1916-L1918), [L2191-2193](../../../src/hybrid_runtime_emit.py#L2191-L2193) |
| `cu_graph_last_logits` | `fn_h_rec_post_moe(last)` + `fn_h_rec_tail_logits()` ([L1324-1401](../../../src/hybrid_runtime_emit.py#L1324-L1401)) | **No** (weights + shared scratch) | **Yes** | [L2271-2272](../../../src/hybrid_runtime_emit.py#L2271-L2272) |

Key implications:
- Multi-slot batched prefill only needs per-slot dispatch (or a direct-launch fallback using swapped `d_kv_cache`/`d_ssm_state`/`d_conv_state`) at two sites: `cu_graph_prefix` ([L1912](../../../src/hybrid_runtime_emit.py#L1912)) and `cu_graph_step[L]` ([L2187](../../../src/hybrid_runtime_emit.py#L2187)).
- `cu_graph_shexp[L]` and `cu_graph_last_logits` need zero per-slot duplication.
- All transient GPU/pinned scratch (`h_tok_pos`, `d_tok_pos`, `d_x`, `d_xb`, `d_shexp_out`, `h_xb`, `h_topk_ids`, `h_topk_w`, `h_moe_out`, `d_logits`, `h_next_tok`, `mc_*`) is overwritten inside a single synchronous call and synced via `fn_gpu_stream_sync`.

## 2. The 8 MiB `pf_*` Host Arena Reusability & Capacity

`fn_hybrid_init` allocates one `8 MiB` host RAM arena via `fn_mmap_anon` (`0 MiB` VRAM, [src/hybrid_runtime_emit.py:704-726](../../../src/hybrid_runtime_emit.py#L704-L726)). Total carved bytes equal `7,610,368 B` (`7.258 MiB`).

Verified against `Qwen3.6-35B-A3B-UD-IQ4_XS` GGUF metadata (`block_count=40`, `embedding_length=2048`, `expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=512`):
- `pf_x`, `pf_xb`, `pf_shexp`, `pf_moe_out`: `512 KiB` each = exact fit for `64 * 2048 * 4 B`.
- `pf_ids`, `pf_w`: `4 KiB` each (`t * 64` byte stride at [L1945,2008,2056,2215](../../../src/hybrid_runtime_emit.py#L1945)) = exact fit for `batch_len <= 64`, `topk <= 16`.
- `pf_xb_q15` (`256 KiB`), `pf_xb_scales` (`16 KiB`): exact fit for `batch_len = 64`, `d_model = 2048`.
- `pf_hidden` (`1024 KiB`), `pf_hid_q15` (`512 KiB`), `pf_hid_scales` (`32 KiB`), `pf_down_pair` (`4096 KiB`): exact fit for `batch_len * topk = 64 * 8 = 512`.
- `pf_exp_cnt`, `pf_exp_off`, `pf_active_exps`, `pf_pairs`: `4 KiB` each (supports `n_experts <= 1024`, `batch_len * topk <= 1024`).

**Multi-slot safety:** The arena is **100% reusable across slots `0..N-1` with zero per-slot duplication**. `engine_serve` executes a single-threaded round-robin loop ([src/emit_serve.py:520-620](../../../src/emit_serve.py#L520-L620)), worker threads join at `fn_pool_barrier_run` inside `fn_dispatch_moe_prefill_batch` ([src/threads_emit.py:502-505](../../../src/threads_emit.py#L502-L505)), and every `pf_*` buffer is fully overwritten on the next chunk.

## 3. Sampling Globals & `fn_hybrid_pick_token`

`fn_prefill_batch_hybrid` invokes `fn_hybrid_pick_token` ([src/hybrid_runtime_emit.py:1511-1706](../../../src/hybrid_runtime_emit.py#L1511-L1706)) only at [L2274](../../../src/hybrid_runtime_emit.py#L2274) when `compute_logits != 0`. `fn_hybrid_pick_token` reads `cfg_greedy`, `cfg_temp`, `cfg_top_p`, and `cfg_seed`, and **mutates `cfg_seed` in place** ([L1669](../../../src/hybrid_runtime_emit.py#L1669)) on sampled requests.

Required wrapper discipline in `serve_runtime_emit.py` (matching `fn_serve_forward_token` at [src/serve_runtime_emit.py:858-861,959](../../../src/serve_runtime_emit.py#L858-L861)):
1. Before calling `fn_prefill_batch_hybrid` (when `compute_logits != 0`): set `cfg_greedy = 0`, `cfg_temp = slot[S_TEMP]`, `cfg_top_p = slot[S_TOP_P]`, `cfg_seed = slot[S_SEED]`.
2. After return (when `compute_logits != 0`): write back `slot[S_SEED] = cfg_seed` so concurrent sampled slots keep isolated RNG streams.
3. Greedy parity: when `S_TEMP == 0.0f` (default at [src/serve_http_emit.py:1262](../../../src/serve_http_emit.py#L1262)), `fn_hybrid_pick_token` returns GPU argmax `h_next_tok[0]` without touching `cfg_seed`. `fn_moe_cpu_prefill_reduce` ([src/moe_cpu_emit.py:1061-1127](../../../src/moe_cpu_emit.py#L1061-L1127)) sums `pf_down_pair` in exact `k = 0..topk-1` order, preserving exact **Greedy-Decode Parity**.

## 4. `batch_len`, `start_pos`, `compute_logits`, and `emit_serve.py` Loop Edge Cases

- **`batch_len <= 64` hard cap:** Exceeding `64` overflows `pf_*` buffers immediately. `src/emit_serve.py:164-166` currently clamps `cfg_prefill_chunk >= 1` with no upper clamp. The hybrid prefill dispatcher must clamp each call to `min(remaining, cfg_prefill_chunk, 64)` (mirroring [src/emit_stage2.py:497-499](../../../src/emit_stage2.py#L497-L499)).
- **`batch_len == 0` guard:** `.hpfb_last_layer` ([L2242-2243](../../../src/hybrid_runtime_emit.py#L2242-L2243)) computes `batch_len - 1`, which underflows to `-1` if `batch_len == 0` and `compute_logits != 0`. Callers must enforce `batch_len >= 1`.
- **`batch_len == 1` edge case:** Functionally correct, but **slower than single-token decode**. `OP_MOE_PREFILL_BATCH` ([src/threads_emit.py:181-188](../../../src/threads_emit.py#L181-L188)) steals 1 active expert per thread. At `batch_len == 1`, `pf_n_active == 8`, leaving 2 of 10 threads idle and adding extra `pf_x`/`pf_shexp` PCIe copies and `pf_down_pair` reduction. Route `batch_len == 1` remainders directly to `fn_serve_forward_token`.
- **`start_pos` and `tok_buf` offset:** `fn_prefill_batch_hybrid` indexes `tok_buf[0..batch_len-1]` and writes `pos = start_pos + t` into `d_tok_pos[1]` ([L1899-1905,2146-2152](../../../src/hybrid_runtime_emit.py#L1899-L1905)). Multi-chunk callers must pass `rdi = slot[S_PROMPT_PTR] + slot[S_POS] * 4`, `rsi = slot[S_POS]`, and advance `slot[S_POS] += batch_len`.
- **`compute_logits` (`0` vs `1`):** Set `rcx = 1` iff `S_POS + batch_len == S_PROMPT_LEN`, else `0`.
  - When `compute_logits == 0`, `.hpfb_last_layer` ([L2239-2240](../../../src/hybrid_runtime_emit.py#L2239-L2240)) skips `post_moe[last]` and `cu_graph_last_logits`. This is safe because layer 39's KV/GDN state already updated during `cu_graph_step[38]`.
  - Minor inefficiency noted: on layer 39 with `compute_logits == 0`, `fn_prefill_batch_hybrid` still runs CPU MoE ([L1971-2135](../../../src/hybrid_runtime_emit.py#L1971-L2135)) before discarding `pf_moe_out` at [L2240](../../../src/hybrid_runtime_emit.py#L2240) (~`1/31` = `3.2%` wasted CPU MoE work on partial chunks).
- **Deferred first-token SSE emission (`emit_serve.py:555-561`):** When prefill finishes, `emit_serve.py` stores `S_NEXT_TOK`, switches to `SLOT_DECODE`, sends the SSE `role` chunk, and jumps to the next slot. It does not emit `delta.content` (`S_NEXT_TOK`) until the **next** round-robin pass. Because `bench/serve_harness.py:211-213` measures `ttft_ms` on the first `delta.content`, slot 0 waits behind slots `1..3` even after finishing prefill in round 1.

## 5. `c=4` TTFT & Active-Decode ITL Estimates (`Qwen3.6-35B-A3B-UD-IQ4_XS`)

**Measured anchors** ([README.md:27,83-85](../../../README.md#L27), Lenovo LOQ i7-13650HX + RTX 5050, `-t 10`, `9` GPU + `31` CPU expert layers):
- `build/engine_serve` (1-token prefill, slot 0 graph, slots 1..3 direct): `c=1` TTFT `2429.17 ms` (`15.76 tok/s`, `63.45 ms/tok`), `c=4` TTFT `9124.55 ms` (`13.77 tok/s`, `72.62 ms/tok` avg; implied slots `1..3` direct = `75.7 ms/tok`).
- `build/engine_hybrid` (`fn_prefill_batch_hybrid`, Stage 3 pre-VNNI): `tg = 16.71 tok/s` (`59.84 ms/tok`), `pp = 19.97 tok/s` (`50.1 ms/tok` at `B ≈ 24`).
- `bench/serve_harness.py:593-609` prompt (`P ≈ 38` tokens including 12-token Qwen3.6 framing).

**Throughput model:** `T(B) = B * t_lin + E_active(B) * t_exp`, where `E_active(B) ≈ 0.78 * 256 * (1 - (1 - 8/256)^B)` accounts for skewed MoE routing (`E_active(16) ≈ 79.5`, `E_active(32) ≈ 127.4`, `E_active(64) ≈ 173.5`). DDR5 expert streaming amortizes with `B`, but `31 * B` sequential GPU graph launches, `31 * B` `fn_gpu_stream_sync()` calls ([L1935,2206](../../../src/hybrid_runtime_emit.py#L1935)), extra `pf_x`/`pf_shexp` PCIe copies, and AVX-VNNI compute still scale linearly `O(B)`.

- **Calibrated bound (Stage 3 `pp = 20 tok/s`):** `t_lin = 37.95 ms/tok`, `t_exp = 2.74 ms/expert`.
- **Optimistic bound (post-Stage 4 AVX-VNNI `~30 tok/s`):** `t_lin = 26.0 ms/tok`, `t_exp = 2.40 ms/expert`.

Assumes per-slot CUDA Graphs (`60 ms/tok` decode on all slots) and `P = 38` tokens per slot at `c=4`:

| `--prefill-chunk` | Single Chunk `T(chunk)` | `c=4` Avg TTFT (Current Deferred Emit) | `c=4` Avg TTFT (Immediate 1st-Token Emit) | Active-Decode ITL Spike (`3` decode + `1` prefill chunk) |
| ---: | ---: | ---: | ---: | ---: |
| **16** | `607–825 ms` | `5901–7981 ms` (`-13%` to `-35%`) | `5453–7407 ms` (`-19%` to `-40%`) | `787–1005 ms` |
| **32** | `1138–1563 ms` | `5597–7634 ms` (`-16%` to `-39%`) | `5149–7060 ms` (`-23%` to `-44%`) | `1318–1743 ms` |
| **64** | `2080–2904 ms` | `5385–7392 ms` (`-19%` to `-41%`) | **`3310–4564 ms`** (`-50%` to `-64%`) | `2260–3084 ms` |

### Key Risk for Grilling Ticket 04

- **Target gap (`<= 3000 ms` `c=4` TTFT):** Per-slot `fn_prefill_batch_hybrid` with current deferred first-token emission projects `5.4–7.4 s` even at `--prefill-chunk 64`. Emitting `S_NEXT_TOK` immediately upon `SLOT_PREFILL -> SLOT_DECODE` (before moving to the next slot) cuts `chunk=64` `c=4` avg TTFT to `~3.3–4.6 s` because `P=38 <= 64` finishes each slot in one chunk.
- **Chunk sizing trade-off:**
  - `chunk=16` bounds decode ITL jitter to `~0.8–1.0 s` but forces 3 rounds on `P=38` (`c=4` TTFT `5.5–8.0 s`).
  - `chunk=32` gives `~1.3–1.7 s` ITL spikes and still forces 2 rounds on `P=38` (`c=4` TTFT `5.1–7.6 s`).
  - `chunk=64` maximizes DDR5 expert reuse (`~2.95x` vs `1.61x` at `16`), finishes `P <= 64` prompts in 1 round (enabling `~3.3–4.6 s` `c=4` TTFT with immediate emit), but introduces a `~2.3–3.1 s` ITL pause for concurrent decode slots when a new `64`-token chunk arrives.
- **To hit `<= 3000 ms` `c=4` TTFT reliably:** Grilling ticket 04 must weigh (a) immediate first-token emit + `--prefill-chunk 64`, (b) pipelining/reducing the `31 * B` `fn_gpu_stream_sync()` barriers inside `fn_prefill_batch_hybrid`, or (c) revising the `<= 3000 ms` threshold to reflect measured post-VNNI `fn_prefill_batch_hybrid` throughput on `Qwen3.6-35B-A3B-UD-IQ4_XS`.
