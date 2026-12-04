Type: grilling
Status: resolved
Assignee: agent
Blocked by: 01, 02

# Decide Stage 1 CPU kernel and threading architecture

## Question

Based on the `machine-code-llm-battle` findings ([Study machine-code-llm-battle ELF64 and AVX2 patterns](./01-research-machine-code-llm-battle-reference.md)) and i7-13650HX topology ([Profile i7-13650HX Raptor Lake topology and ISA under WSL2](./02-research-raptor-lake-hybrid-topology-and-isa.md)), which matvec kernel (AVX-VNNI `vpdpbusd` versus AVX2 Q15 `vpmaddwd`), core pinning policy (P-cores only versus P+E), prefetch strategy, and raw `clone`/`futex` synchronization design should Stage 1 lock in?

## Answer

Locked Stage 1 CPU kernel and threading architecture for the Lenovo LOQ (`i7-13650HX` under WSL2, DDR5-4800):

- **Matvec kernel (AVX2 Q15 `vpmaddwd`, 4-row microkernel)**:
  - Quantize activations per 32-element block to Q15 (`int16`) with an `f32` block scale.
  - Sign-extend `Q8_0` `int8` weights to `int16` (`vpmovsxbw`), accumulate `i16 × i16 -> i32` via `vpmaddwd`, convert to `f32`, and multiply by the combined weight+activation block scale (`vcvtph2ps` + `vfmadd231ps`).
  - Tile 4 output rows per pass (`4×1` in decode; reuse loaded weight rows across prompt tokens in prefill) to hide FMA/conversion latency within 16 YMM registers while saturating DDR5-4800 bandwidth (~60 GB/s).
  - Avoids `u8` bias-correction overhead of `vpdpbusd` (no `avx_vnni_int8` on Raptor Lake) and prevents `int8` activation logit drift for Greedy-Decode Parity.
- **Thread count and WSL2 vCPU pinning**:
  - Default to **8 threads** (main thread as worker 0 + 7 persistent `clone` workers), configurable via `-t N` (1–20) for 6–10 thread benchmark sweeps.
  - Pin workers via `sched_setaffinity` to even vCPUs first (`0, 2, 4, ..., 18`) to avoid virtual SMT sibling collisions; fill odd vCPUs (`1, 3, ...`) only when `N > 10`.
  - Partition matvec output rows statically in contiguous 4-row-aligned slices across workers (zero dynamic work-stealing overhead).
- **Memory mapping and prefetching**:
  - Map the GGUF weight file with `mmap(MAP_PRIVATE)` + `madvise(MADV_HUGEPAGE)`; allocate KV cache and per-thread 64 B-aligned scratch arenas with `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `MADV_HUGEPAGE`.
  - Stream `Q8_0` weight blocks with `prefetchnta` 2–4 blocks ahead so 604 MiB of weights do not evict activations (L1d) or FP16 KV cache from the 24 MiB L3.
- **Raw syscall synchronization (`clone` + adaptive spin-then-`futex`)**:
  - Spawn persistent workers once at startup via raw Linux `clone` (`CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM`).
  - Coordinate per-layer barriers through a 64 B cache-line-aligned atomic task descriptor (`generation`, `done_count`, `op_id`, args).
  - Use an **adaptive spin-then-`futex` barrier**: spin with `pause` for a bounded window (~3000 iterations), then sleep via `futex(FUTEX_WAIT_PRIVATE)` / `futex(FUTEX_WAKE_PRIVATE)` to keep dispatch latency low without Hyper-V vCPU preemption convoy stalls.
