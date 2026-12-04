# Raw Machine Code Local LLM Engine — Technical Specification

Status: **Locked** (synthesized from [docs/wayfinder/map.md](./wayfinder/map.md), tickets 01–09)
Vocabulary: [GLOSSARY.md](../GLOSSARY.md)

## 1. Objective and Target Hardware

Build a compiler-free local Qwen3 inference engine (**Raw Machine Code Engine**) that beats `llama.cpp` on the target Lenovo LOQ (`83UX`, WSL2 Ubuntu):

- **CPU**: Intel Core i7-13650HX (6P+8E physical; exposed under WSL2 Hyper-V as 20 homogeneous vCPUs `cpu0`–`cpu19` in 10 virtual SMT pairs, 48 KiB L1d / 1280 KiB L2 per pair, 24 MiB shared L3).
- **CPU ISA**: `avx2`, `fma`, `avx_vnni`, `f16c`, `gfni` (no AVX-512, no `avx_vnni_int8`).
- **RAM**: DDR5-4800 (~60 GB/s practical streaming bandwidth).
- **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`, Blackwell, 20 SMs, 8151 MiB GDDR7 VRAM, CUDA 13.4 driver via `/usr/lib/wsl/lib/libcuda.so.1`).
- **Power & thermal envelope**: Windows Balanced power plan + Lenovo Performance thermal mode (`45–53 W` GPU TGP). Never lock GDDR7 clocks (`nvidia-smi -lmc` degrades SM clocks). Never allow silent PCIe sysmem fallback.

## 2. Standing Constraints

1. **Zero-Toolchain Rule**: No compiler, assembler, or linker (`gcc`, `clang`, `nasm`, `gas`, `ld`, `nvcc`, `ptxas`) participates in building the **Host Binary** or **GPU Kernels**.
2. **Authoring format**: Build the **Host Binary** with a zero-dependency Python stdlib (`struct`/`bytearray`) byte-emitter that encodes raw x86-64/VEX instructions, resolves branch labels and RIP-relative offsets automatically, and exports both the executable ELF64 binary and a reproducible `engine.hex` dump.
3. **Phased Execution Tier rollout**:
   - **Stage 1 (CPU + DDR5)**: Pure CPU inference on `Qwen3-0.6B` (`Q8_0`, `models/Qwen3-0.6B-Q8_0.gguf`, 604.15 MiB). Beat the local `llama.cpp` pure-CPU baseline (`37.02 tok/s` `tg128`).
   - **Stage 2A (RTX 5050 VRAM-resident)**: GPU bring-up on `Qwen3-0.6B` (`Q8_0`, beat `241.15 tok/s` baseline), then target `Qwen3-8B` (`Q4_K_M`, ~5.0 GB) fully resident in 8 GB GDDR7 VRAM.
   - **Stage 2B (Hybrid Split MoE — deferred post-Stage 2A)**: Extend to MoE (`Qwen3-30B-A3B` / `Qwen3.6-35B-A3B`) keeping shared attention and hot experts in VRAM while routing cold experts to Stage 1's DDR5 AVX2 CPU engine.
4. **Out of scope (v1)**: HTTP server / web UI, multimodal (`mmproj`), LoRA adapters, multi-request batching, and non-Qwen3 architectures.

## 3. ELF64 Host Binary Layout

- **W^X two-segment `PT_LOAD` layout**:
  - **Segment 1 (`PF_R | PF_X`, base `0x400000`)**: ELF headers, x86-64/AVX2 machine code, read-only lookup tables, and embedded UTF-8 PTX strings (Stage 2).
  - **Segment 2 (`PF_R | PF_W`, next 4 KiB page)**: GOT (Stage 2), 64 B-aligned atomic thread-pool/barrier state, and small config/`argv` slots.
  - Allocate all large runtime buffers (GGUF mapping, KV cache, per-thread scratch arenas) via runtime Linux `mmap` + `MADV_HUGEPAGE`, not static BSS.
- **Stage 1 mode (static ELF64)**: `ET_EXEC`, pure Linux syscalls (`openat`, `fstat`, `mmap`, `madvise`, `clone`, `sched_setaffinity`, `futex`, `write`, `clock_gettime`, `exit_group`), zero `ld.so` dependency.
- **Stage 2 mode (dynamic ELF64)**: Same emitter with a mode flag adding `PT_INTERP` (`/lib64/ld-linux-x86-64.so.2`), `PT_DYNAMIC`, `.dynsym`/`.dynstr`/`.hash`/`.rela.dyn`, and ~12 `R_X86_64_GLOB_DAT` GOT slots for `DT_NEEDED: libcuda.so.1` (zero `libc.so.6`, zero `DT_VERNEED` because `libcuda.so.1` symbols are unversioned). Maintain 16-byte `RSP` alignment before every indirect GOT `call`.

## 4. GGUF v3 Parser, BPE Tokenizer, and KV Cache

- **Zero-copy Qwen3 GGUF v3 parser**:
  - `mmap(MAP_PRIVATE)` + `madvise(MADV_HUGEPAGE)` the GGUF file directly; perform zero heap `malloc` and zero weight copies.
  - Extract only the ~14 required `qwen3.*` and `tokenizer.ggml.*` keys (`block_count`, `embedding_length`, `feed_forward_length`, `head_count`, `head_count_kv`, `key_length`, `value_length`, `rope.freq_base`, `rms_epsilon`, `tokens`, `merges`, `eos_token_id`) and skip all others.
  - Populate a fixed layer pointer table supporting `F32`, `Q8_0`, `Q4_K`, and `Q6_K`, per-head QK-Norm (`blk.L.attn_q_norm.weight`, `blk.L.attn_k_norm.weight`), and tied `token_embd.weight` when `output.weight` is absent.
- **Tokenizer (`gpt2`/`qwen2` BPE, 151,936 tokens, 151,387 merges)**:
  - **Decode**: In-binary direct `mmap` offset lookup over `tokenizer.ggml.tokens` + GPT-2 byte-to-UTF8 unmapping.
  - **Encode**: In-binary open-addressing hash table over `tokens` and `merges` with Qwen3 chat framing (`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
  - **Bring-up bypass**: Support `--tokens <id,id,...>` to validate kernels for Greedy-Decode Parity before full pre-tokenization lands.
- **KV cache**:
  - Precision: **FP16** (`112 KiB/token` on `Qwen3-0.6B`; `144 KiB/token` on `Qwen3-8B`) to avoid KV quantization drift.
  - Layout: `[layer][k_or_v][kv_head][pos][head_dim]`, aligning each `head_dim=128` vector to 256 B (4 cache lines).
  - Context window: Default `-c 4096` (`448 MiB` on `0.6B`, `576 MiB` on `8B`), configurable via `-c N` up to `8192` in Stage 2A VRAM and `16384` in Stage 1 DDR5, clamped by the startup VRAM guard.

## 5. Stage 1: CPU + DDR5 Architecture

- **Matvec kernel (AVX2 Q15 `vpmaddwd`, 4-row microkernel)**:
  - Quantize activations per 32-element block to Q15 (`int16`) with an `f32` block scale.
  - Sign-extend `Q8_0` `int8` weights to `int16` (`vpmovsxbw`), accumulate `i16 × i16 -> i32` via `vpmaddwd`, convert to `f32`, and apply combined block scales via `vcvtph2ps` + `vfmadd231ps`.
  - Tile 4 output rows per pass (`4×1` in decode; reuse loaded weight rows across prompt tokens in prefill) inside 16 YMM registers to saturate DDR5-4800 bandwidth (~60 GB/s) without `int8` logit drift.
- **Prefetching**: Stream `Q8_0` weight blocks with `prefetchnta` 2–4 blocks ahead so 604 MiB of weights do not evict activations (L1d) or FP16 KV cache from the 24 MiB L3.
- **Threading and pinning**:
  - Default to **8 threads** (main thread as worker 0 + 7 persistent `clone` workers), configurable via `-t N` (1–20).
  - Pin workers via `sched_setaffinity` to even vCPUs first (`0, 2, 4, ..., 18`) to avoid virtual SMT sibling collisions; fill odd vCPUs only when `N > 10`.
  - Partition output rows statically in contiguous 4-row-aligned slices.
- **Synchronization**: Spawn persistent workers once via raw `clone` (`CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM`). Coordinate per-layer barriers via a 64 B cache-line-aligned atomic task descriptor with an **adaptive spin-then-`futex` barrier** (~3000 `pause` iterations before `futex(FUTEX_WAIT_PRIVATE)` / `FUTEX_WAKE_PRIVATE`).

## 6. Stage 2A: RTX 5050 GPU Architecture

- **Kernel format**: Embed hand-authored UTF-8 **PTX ISA 9.0** (`.target sm_120`, verified live in the driver's 8.7–9.4 range) in the Host Binary RX segment and JIT-load via `cuModuleLoadData`.
- **Kernel suite**: Dequant-matvec kernels for `Q8_0` (`Qwen3-0.6B` bring-up), `Q4_K`, and `Q6_K` (`Qwen3-8B` `Q4_K_M`), plus fused RMSNorm, QK-Norm + RoPE, SwiGLU, and warp-cooperative FP16 attention.
- **VRAM budget guard (zero sysmem fallback)**: Query free VRAM at startup via `cuMemGetInfo_v2` and enforce a hard ceiling of `free_vram - 512 MiB` (`<= 7639 MiB` on this 8151 MiB GPU). Fail fast in GPU-only mode if model weights + KV cache + scratch exceed the ceiling.

## 7. CLI Contract and Benchmark Protocol

Validated by [bench/prototype_harness.py](../bench/prototype_harness.py):

- **CLI flags**: `<engine> -m <model.gguf> -p <prompt> -n <max_tokens> -t <threads> [-c <ctx>] [--tokens <ids>] --greedy [--tier cpu|gpu|hybrid]`
- **`stdout`**: Raw generated UTF-8 text only (no logs or banners).
- **`stderr`**: One machine-parseable line on exit:
  `METRICS prompt_tokens=<N> gen_tokens=<N> pp_ms=<F> tg_ms=<F> vram_used_mib=<N> peak_rss_mib=<N>`
- **Verification gates**:
  1. **Zero-Toolchain scan**: Fail if the Host Binary contains `GCC: (`, `clang version`, or `rustc version`.
  2. **Greedy-Decode Parity**: Exact string match on the two golden prompts recorded in [ticket 04](./wayfinder/issues/04-task-provision-llama-cpp-baseline-and-qwen3-gguf.md).
  3. **LOQ hardware invariants (200 ms `nvidia-smi` polling)**: Assert `peak_vram <= 7639 MiB`, assert `peak_vram <= 512 MiB` on CPU-only runs, and warn if `peak_power < 35 W` on GPU/Hybrid runs.
  4. **Performance baselines (`Qwen3-0.6B-Q8_0.gguf`, `tg128`)**: Beat `37.02 tok/s` pure CPU (`llama-bench -dev none -ngl 0 -t 10`) in Stage 1 and `241.15 tok/s` RTX 5050 in Stage 2A.
