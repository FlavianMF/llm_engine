# Wayfinder Map: Hybrid Multi-Slot Performance Optimization (`engine_serve`)

`labels: wayfinder:map`

## Destination

Lock an implementation-ready optimization addendum to [docs/serve-spec.md](../serve-spec.md) for hybrid multi-slot serving in `build/engine_serve` (per-slot CUDA Graphs and batched expert-grouped prefill for slots `0..N-1`) that cuts `c=4` hybrid TTFT on `Qwen3.6-35B-A3B-UD-IQ4_XS` from `9124 ms` to `<= 4800 ms`, matches slot `1..N-1` decode speed to slot `0`, and preserves exact **Greedy-Decode Parity** within the Lenovo LOQ `7639 MiB` VRAM ceiling.

## Notes

- Domain & constraints: [GLOSSARY.md](../../GLOSSARY.md) (**Raw Machine Code Engine**, **Host Binary**, **GPU Kernel**, **Zero-Toolchain Rule**, **Execution Tier**, **Greedy-Decode Parity**).
- Skills every session should consult: `grilling`, `domain-modeling` (for `wayfinder:grilling`), `research` (for `wayfinder:research`).
- Hardware target: Lenovo LOQ (Intel i7-13650HX, DDR5-4800, NVIDIA RTX 5050 8 GB, `peak_vram <= 7639 MiB`).
- Planning mode: resolve decisions into a locked spec addendum and harness contract; hand off implementation to a build session after the map closes.

## Decisions so far

<!-- one line per closed ticket: - [Title](link): one-line gist -->

- [Research: Per-Slot CUDA Graph Capture vs Device-Pointer Indirection](hybrid-multislot-issues/01-research-per-slot-graph-vs-indirection.md): Only 4 PTX kernels in `fn_h_rec_pre_moe` touch KV/SSM/Conv; device-pointer indirection via widened 32 B `d_tok_pos` costs `0 B` VRAM/slot and `+0.32 us`/token vs `3.60 MiB/slot` and `31–33` graphs/slot for per-slot capture ([report](research/hybrid-multislot-01-per-slot-graph-vs-indirection.md)).
- [Research: Hybrid Batched Prefill (`fn_prefill_batch_hybrid`) Audit & Chunk Sizing](hybrid-multislot-issues/02-research-hybrid-batched-prefill-audit.md): `cu_graph_shexp[L]`, `cu_graph_last_logits`, and the 8 MiB `pf_*` arena are shareable; wrapper must clamp `batch_len <= 64`, route `batch_len == 1` to single-token path, sync `S_TEMP`/`S_TOP_P`/`S_SEED`, and address deferred first-token emit (`emit_serve.py:555-561`) that impacts the `<= 3000 ms` `c=4` TTFT target ([report](research/hybrid-multislot-02-hybrid-batched-prefill-audit.md)).
- [Grilling: Per-Slot Graph Architecture, VRAM Headroom & Capture Fallback](hybrid-multislot-issues/03-grilling-per-slot-graph-architecture-and-vram-fallback.md): Lock Option B (device-pointer indirection via 32 B `d_tok_pos` for the 4 state-touching PTX kernels in `fn_h_rec_pre_moe`), delete `.sft_hyb_direct`, route all slots `0..N-1` through the shared graph set (`0 B` VRAM/slot), and keep `hybrid_vram_reserve = 150 MiB * (cfg_slots - 1)`.
- [Grilling: Hybrid Batched Prefill Dispatch, Chunk Sizing & Sampling Isolation](hybrid-multislot-issues/04-grilling-hybrid-batched-prefill-dispatch-and-chunking.md): Default `--prefill-chunk 64` on `hybrid` (clamped `<= 64`, `batch_len == 1` routed to `fn_serve_forward_token`), emit `S_NEXT_TOK` immediately upon `SLOT_PREFILL -> SLOT_DECODE`, sync `S_TEMP`/`S_TOP_P`/`S_SEED`, and set `c=4` TTFT target to `<= 4800 ms`.
- [Task: Lock Hybrid Multi-Slot Spec Addendum & `serve_harness.py` Contract](hybrid-multislot-issues/05-task-lock-hybrid-multislot-spec-and-harness-contract.md): Locked Section 9 addendum and `bench/serve_harness.py` verification contract in [docs/serve-spec.md](../serve-spec.md).

## Not yet specified

<!-- all fog resolved; remaining decisions live in open tickets -->

## Out of scope

- Cross-slot batched decode (`B > 1` decode across active slots).
- Cross-request prefix KV/GDN caching.
- Non-hybrid **Execution Tiers** (`cpu` and `gpu`).
- Internal `fn_prefill_batch_hybrid` sync-pipeline rewrite (`31 * B` GPU sync elimination).
