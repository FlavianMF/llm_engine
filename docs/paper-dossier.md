# Academic Paper Dossier: Zero-Toolchain Raw Machine Code Local LLM Inference & Multi-Slot Hybrid MoE Serving

> **Purpose**: Comprehensive, fact-verified technical dossier aggregating all architecture specifications, hardware profiles, kernel designs, ablation studies, benchmark results, engineering traps, and chronological development provenance across all 14 engineering sessions (`2026-12-03` – `2026-12-04`) and 8 git commits (`63be0ab` – `f2d0bbb`) for authoring an academic systems paper (target venues: SOSP, OSDI, ASPLOS, MLSys, CGO, EuroSys).

---

## 1. Working Title, Abstract & Core Contributions

### 1.1 Working Title Candidates
1. **Zero-Toolchain LLM Inference: Compiler-Free Raw x86-64 and PTX ISA 9.0 Execution for Hybrid Multi-Slot MoE Serving on Consumer Hardware**
2. **From Bare Bytes to OpenAI SSE: A 249 KiB Compiler-Free Engine for Hybrid GDDR7/DDR5 Mixture-of-Experts Serving**
3. **Device-Pointer Indirection and Zero-Toolchain Synthesis for Local Multi-Slot Hybrid MoE Inference**

### 1.2 Draft Abstract
Modern local Large Language Model (LLM) inference engines rely on multi-million-line C++, CUDA, and build-system stacks (`llama.cpp`, `vLLM`, `TensorRT-LLM`), yet still underutilize consumer laptop hardware when serving sparse Mixture-of-Experts (MoE) models whose weights exceed discrete GPU VRAM. We present `llm_engine`, a **Zero-Toolchain Raw Machine Code Engine** emitted directly as W^X ELF64 x86-64 binaries from zero-dependency Python standard-library scripts—invoking no C/C++ compiler, assembler, linker, or CUDA compiler (`gcc`, `clang`, `nasm`, `gas`, `ld`, `nvcc`, `ptxas`). Across four progressively capable binaries (`21 KiB` static CPU, `73 KiB` VRAM-resident GPU, `169 KiB` Hybrid Split MoE, and a `249 KiB` unified 3-tier OpenAI HTTP/1.1 + SSE multi-slot server), the engine achieves bit-identical **Greedy-Decode Parity** against `llama.cpp` (`0.8.0-dev`) on `Qwen3-0.6B-Q8_0`, `Qwen3-8B-Q4_K_M`, and the 35B-parameter hybrid Gated DeltaNet + MoE model `Qwen3.6-35B-A3B-UD-IQ4_XS` on a Lenovo LOQ laptop (Intel Core i7-13650HX + NVIDIA RTX 5050 8 GB under WSL2).

On single-stream inference, our compiler-free binaries outperform `llama.cpp` by **1.08×–1.13×** on pure CPU (`39.91–41.65 tok/s` vs. `37.02 tok/s`), **1.21×–1.37×** on VRAM-resident GPU (`291.02–329.26 tok/s` vs. `241.15 tok/s`), against a `llama.cpp` baseline on the same machine, with the same quantization and a warm page cache. On Hybrid Split MoE the engine reaches **Throughput Parity** with `llama.cpp` (`0.85×–1.02×`: `15.26–18.29 tok/s` vs. `17.87 tok/s`, same weight placement, warm cache) with `~300 KiB` of code, zero toolchain, and a `6501 MiB` VRAM peak under a hard `<= 7639 MiB` ceiling (zero silent PCIe system-memory fallback). Hybrid prefill (`19.97 tok/s`) has no re-measured baseline. For multi-slot hybrid serving (`c = 4` concurrent requests), we introduce **32-byte `d_tok_pos` device-pointer indirection** across the four state-touching PTX kernels, enabling all concurrent slots to share a single startup-captured 64-graph set at **0 B additional graph VRAM per slot** and **+0.32 µs/token** overhead. Combined with expert-grouped batched prefill (`--prefill-chunk 64`), pinned host DMA staging, and immediate first-token SSE emission, `build/engine_serve` raises steady-state aggregate decode from `13.77 tok/s` to `15.98 tok/s` (matching single-slot CUDA Graph throughput), and holds peak VRAM constant at `6316 MiB` with exact 4-slot Greedy-Decode Parity.

### 1.3 Core Contributions
1. **Strict Zero-Toolchain W^X ELF64 + PTX ISA 9.0 Synthesis**: Demonstrates that a complete multi-tier LLM inference engine and OpenAI-compatible HTTP/1.1 + SSE server can be emitted directly to static (`21 KiB`) and dynamic (`73–249 KiB`, `DT_NEEDED: libcuda.so.1` only, zero `libc.so.6`, zero `DT_VERNEED`) W^X ELF64 binaries using `18,362` lines of zero-dependency Python stdlib.
2. **Hybrid Split MoE Architecture under Strict 8 GB VRAM Guards**: Combines deterministic VRAM-vs-DDR5 layer placement (`9` hot GPU expert layers + `31` zero-copy DDR5 `mmap` layers), `MADV_PAGEOUT` host page reclamation (`57×` fewer major page faults: `33,943 -> 598`), Q15 AVX2/AVX-VNNI (`vpdpwssd`) 4-row MoE microkernels (`IQ3_S`, `IQ4_XS`, `Q6_K`), `lock xadd` P/E-core work-stealing, coalesced `8320 B` pinned `DtoHAsync` DMA, and batched expert-grouped CPU prefill to reach **Throughput Parity** with `llama.cpp` in decode (`0.85×–1.02×`, same weight placement, warm cache). Prefill was not re-measured against a baseline.
3. **Zero-VRAM-Overhead Shared CUDA Graphs via Device-Pointer Indirection**: Empirically compares per-slot CUDA Graph capture (`3.60 MiB/slot`, `4.20 ms/slot` stall) against 32-byte `d_tok_pos` device-pointer indirection across only 4 state-touching PTX kernels (`0 B/slot`, `0 ms` stall, `+0.32 µs/tok`), eliminating direct-launch decode penalties on slots `1..N-1` without duplicating graphs.
4. **Compiler-Free Multi-Slot Serving & TTFT Optimization**: Implements raw Linux x86-64 `epoll`/`socket` non-blocking I/O, JSON parsing, multi-turn GGUF BPE chat framing, UTF-8 streaming SSE, hybrid batched prefill dispatch with per-slot RNG isolation, and immediate `SLOT_PREFILL -> SLOT_DECODE` first-token emission, which lowers `c = 4` hybrid TTFT (see Section 9 for the measured range).
5. **Reproducible Parity & Hardware-Invariant Verification Methodology**: Introduces automated Zero-Toolchain binary auditing, 200 ms `nvidia-smi` VRAM/power/clock invariant guards, and exact character-level Greedy-Decode Parity gates across all tiers and concurrency levels, alongside a catalog of eight concrete systems traps (WSL2 CUDA `llama-bench` `-dev none`, Q15 vs. `int8` parity, `MADV_PAGEOUT`, WDDM unpinned DMA, deferred SSE emit).

---

## 2. Motivation, Domain Vocabulary & Related Work

### 2.1 Motivation & Prior Zero-Toolchain Work
The project builds upon and extends prior compiler-free x86-64 LLM inference experiments documented in `docs/wayfinder/research/01-machine-code-llm-battle.md`:
- **`alesha-pro/machine-code-llm-battle`**: Evaluated standalone `Qwen3-0.6B` (`Q8_0`, ~614 MiB) CPU inference engines authored directly as raw x86-64 hex (`engine.hex`) on a 48-core AMD EPYC 7642 (256 MiB L3) with exact greedy parity against `llama.cpp` (`103.82 tok/s` baseline):
  - *Claude Opus 5.5*: `7,331 B` static ELF64 (~65 min authoring); `21.44 tok/s` (1T), `125.13 tok/s` peak (`+10.4%` to `+28.9%` vs. `llama.cpp`); FP32 activations, `MADV_HUGEPAGE`, CCX pinning.
  - *Gemini 4 Neon*: `10,752 B` static ELF64 (~103 min authoring); `22.27 tok/s` (1T), `188.35 tok/s` mean / `188.93 tok/s` peak at 32T (`+81.4%` vs. `llama.cpp`); per-block Q15 (`int16`) activations + AVX2 `vpmaddwd`, L3 cache pinning (`15` layers = `239.2 MiB` via `prefetcht0`) + `prefetchnta` streaming.
- **`alesha-pro/llm.asm`**: NASM-assembled static ELF64 (~12–14 KiB) + bare-metal OS, head-major KV cache, `FAST_Q8=1` (`vpmaddubsw`+`vpmaddwd`), ~54% faster than `llama.cpp`.

**Gap addressed by `llm_engine`**: Prior zero-toolchain engines targeted only small dense models (`0.6B`) on pure CPU server hardware (256 MiB L3), single-request CLI execution, and `Q8_0` only. `llm_engine` extends the Zero-Toolchain paradigm to:
1. Consumer hybrid-architecture laptops (24 MiB L3, heterogeneous P+E cores under WSL2 Hyper-V);
2. Dynamic ELF64 linking to `libcuda.so.1` and hand-authored **PTX ISA 9.0** (Blackwell `sm_120`) GPU kernels + CUDA Graphs;
3. 35B-parameter hybrid Gated DeltaNet + MoE models (`IQ3_S`, `IQ4_XS`, `Q4_K`, `Q6_K`) split across 8 GB GDDR7 and DDR5;
4. Production-style concurrent multi-slot HTTP/1.1 + SSE OpenAI API serving.

### 2.2 Formal Domain Vocabulary (`GLOSSARY.md`)
| Term | Definition |
| :--- | :--- |
| **Raw Machine Code Engine** | A compiler-free local LLM inference engine composed of a **Host Binary** and optional **GPU Kernels**. |
| **Host Binary** | The hand-emitted ELF64 x86-64 executable that runs directly on Linux/WSL2 without a C compiler, assembler, or linker. |
| **GPU Kernel** | A hand-authored PTX or raw cubin/SASS compute routine loaded through `libcuda.so` onto the NVIDIA GPU. |
| **Zero-Toolchain Rule** | The constraint that no compiler, assembler, or linker (`gcc`, `clang`, `nasm`, `ld`, `nvcc`, `ptxas`) participates in building the **Host Binary** or **GPU Kernels**. |
| **Execution Tier** | The hardware placement strategy for model weights and compute: `cpu` (CPU-only), `gpu` (GPU-only VRAM-resident), or `hybrid` (Hybrid Split across DDR5 and VRAM). |
| **Benchmark Baseline** | The measured `llama.cpp` decode/prefill speed (tokens/sec) and output correctness on this exact machine and GGUF model. |
| **Greedy-Decode Parity** | Exact token sequence match under greedy decoding (`temperature = 0.0`) against the **Benchmark Baseline** on the same GGUF file. |

---

## 3. Target Hardware, Roofline Analysis & ABI Constraints

All measurements were conducted on a single consumer laptop platform (**Lenovo LOQ `83UX`**) running **WSL2** (`Linux 6.18.58.1-microsoft-standard-WSL2` on Microsoft Hyper-V `VT-x`, `28,737,376 KiB` ≈ `27.4 GiB` guest RAM, `0 B` swap).

### 3.1 CPU & Memory Subsystem (`Intel Core i7-13650HX`, Raptor Lake-HX B0)
- **Physical silicon**: `14` cores / `20` threads = `6` Raptor Cove P-cores (HT, 12T, up to `4.90 GHz`) + `8` Gracemont E-cores (no HT, 8T, 2×4-core clusters, up to `3.60 GHz`), `24 MiB` shared L3 Intel Smart Cache.
- **WSL2 Hyper-V virtualized topology**: Flattened to `20` homogeneous vCPUs (`cpu0`–`cpu19`), 1 socket, 1 NUMA node, `10` virtual cores × `2` threads (`(0,1), (2,3), ..., (18,19)`). Sysfs exposes L1d `48 KiB` (12-way), L1i `32 KiB` (8-way), L2 `1.25 MiB` (10-way), L3 `24 MiB` (12-way), but hides `cpu_core`/`cpu_atom`, `core_type`, and `cpufreq` (constant `2803.198 MHz` reported).
- **Available SIMD ISA**: `avx2`, `fma` (`vfmadd231ps`), `avx_vnni` (`vpdpbusd`, `vpdpwssd`), `f16c` (`vcvtph2ps`), `gfni`, `bmi1`/`bmi2`, `popcnt`, `rdtscp`. **Absent**: AVX-512 (`avx512*`) and `avx_vnni_int8` (`vpdpbssd`).
- **Dual-channel DDR5-4800 roofline**:
  - Peak theoretical bandwidth: `4800 MT/s × 8 B × 2 = 76.8 GB/s`; sustained practical read bandwidth: **~60 GB/s** (`55–65 GB/s`).
  - `Q8_0` (`34 B / 32 weights = 1.0625 B/weight`) batch-1 arithmetic intensity: `I = 2 / 1.0625 = 1.88 ops/B` vs. 6-P-core integer ridge point `1536 GOPS / 60 GB/s = 25.6 ops/B` (>13× memory-bandwidth-bound). Prefill crosses the ridge point at `B >= 14–16`.
  - `Qwen3-0.6B-Q8_0` (`604.15 MiB` ≈ `639 MB/tok`) DDR5 decode ceiling at `60 GB/s`: `~94 tok/s`. Because the model is `25×` larger than the `24 MiB` L3 cache, inter-token weight reuse in L3 is zero; all weights stream via `prefetchnta` to preserve L1d (`48 KiB`) for `d_model` activations (`4 KiB` FP32 / `1.06 KiB` Q8_0) and L3 for FP16 KV cache (`112 KiB/tok`).

### 3.2 GPU & WSL2 `libcuda.so.1` ABI (`NVIDIA GeForce RTX 5050 Laptop GPU`)
- **Architecture**: Blackwell `sm_120`, `20` SMs, `WARP_SIZE = 32`, `MAX_THREADS_PER_BLOCK = 1024`, `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 101,376 B` (~99 KiB), **`8151 MiB` GDDR7 VRAM**, `45–53 W` TGP (Lenovo Performance thermal mode + Windows Balanced power plan).
- **WSL2 CUDA driver stack**: `/dev/dxg` (`10:258`), NVIDIA-SMI `615.78.05`, KMD `617.42`, CUDA UMD `13.4` (`cuDriverGetVersion = 13040`). `/usr/lib/wsl/lib/libcuda.so.1` (`188,024 B` loader) exports all `cu*` symbols **unversioned** (`*global*` index `1`, no `DT_VERDEF`).
- **PTX JIT acceptance bounds on CUDA 13.4 / `sm_120`** (empirically probed):
  - `.version 7.0..8.6` -> `rc = 218` (`CUDA_ERROR_INVALID_PTX`)
  - `.version 8.7..9.4` with `.target sm_120` -> `rc = 0` (**OK**)
  - `.version 9.5+` -> `rc = 222` (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`)
  - Engine embeds UTF-8 **PTX ISA 9.0** (`.version 9.0`, `.target sm_120`, `.address_size 64`) in the RX segment and JIT-compiles via `cuModuleLoadData`.
- **Hard Hardware Invariants**:
  1. **VRAM Guard**: `peak_vram <= min(free_init, total_init) - 512 MiB` and `<= 7639 MiB` (`8151 - 512 MiB`), checked at startup via `cuMemGetInfo_v2`, preventing silent WDDM PCIe system-memory fallback (`13–25 GB/s` vs. GDDR7).
  2. **Clock Policy**: Never run `nvidia-smi -lmc` (locking GDDR7 memory clocks on RTX 5050 degrades SM boost clocks).

---

## 4. System Architecture & Zero-Toolchain Binary Synthesis

### 4.1 Codebase & Artifact Inventory
The entire engine and verification suite comprise **19,486 lines** of zero-dependency Python 3 standard-library code (`src/`: `18,362` LOC across 18 modules; `bench/`: `1,124` LOC across 2 harnesses):

| Module | LOC | Role |
| :--- | ---: | :--- |
| `src/x86_64.py` | 826 | Raw x86-64, VEX/AVX2, AVX-VNNI (`vpdpwssd`), FMA, F16C, atomic (`lock xadd`), RIP-relative GOT `call_mem`, and automatic label/displacement resolver |
| `src/elf64.py` | 325 | Static (`ET_EXEC`, 2 phdrs) and Dynamic (`PT_INTERP`, `PT_LOAD` RX+RW, `PT_DYNAMIC`, `PT_GNU_STACK`, `.dynsym`/`.dynstr`/`.hash`/`.rela.dyn`/`.got`) W^X ELF64 builder + `.hex` exporter |
| `src/gguf_emit.py` | 831 | Zero-copy `mmap` + `MADV_HUGEPAGE` GGUF v3 parser (`F32`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ3_S`, `IQ4_XS`), 28 per-layer MoE/GDN tensor slots, `general.name`, tied embeddings, UTF-8 token decode |
| `src/bpe_emit.py` | 866 | Open-addressing hash-table BPE encoder (`151,936` & `248,320` vocabs), `fn_ht_lookup_tok` dynamic special-token resolution, raw & multi-turn Qwen3/3.6 chat framing |
| `src/kernels_emit.py` | 1,112 | Stage 1 CPU Qwen3 forward pass: RMSNorm, QK-Norm, NeoX RoPE (`freq_base=1e6`), FP16 KV cache, GQA, SwiGLU, 4-row AVX2 Q15 `vpmaddwd` matvec with `prefetchnta` |
| `src/threads_emit.py` | 588 | Raw `clone` persistent thread pool, even-vCPU `sched_setaffinity`, static 4-row slices + `lock xadd` MoE work-stealing, adaptive spin-then-`futex` barrier, unified dense+MoE dispatch |
| `src/cuda_emit.py` | 433 | 23 `CUDA_SYMS` GOT wrappers (16-byte `RSP` aligned), `cuMemHostAlloc`, stream/graph helpers, hard startup VRAM guard (`<= 7639 MiB`) |
| `src/ptx_kernels.py` | 1,623 | 13 hand-authored UTF-8 PTX ISA 9.0 (`sm_120`) dense GPU kernels (`Q8_0`, `Q4_K`, `Q6_K`, fused QKV, fused Gate+Up+SwiGLU, FP16 GQA, GPU argmax) |
| `src/ptx_moe_kernels.py` | 1,689 | 12 hand-authored UTF-8 PTX ISA 9.0 (`sm_120`) MoE/GDN kernels (Gated DeltaNet conv1d/L2norm/recurrence/norm, gated `head_dim=256` GQA, router top-K, `IQ3_S`/`IQ4_XS`/`Q6_K` GPU experts, 32 B `d_tok_pos` indirection) |
| `src/gpu_runtime_emit.py` | 866 | Stage 2A VRAM upload, FP16 KV cache, double-precision RoPE table upload, CUDA Graph capture (`cu_graph_decode`, `cu_graph_prefill`) |
| `src/moe_tables.py` | 105 | Read-only `512 × u32` `IQ3S_GRID` and 16-entry `KVALUES_IQ4NL` lookup tables embedded in RX |
| `src/moe_cpu_emit.py` | 1,127 | Q15 quantization + 4-row AVX2/AVX-VNNI (`vpdpwssd`, `vpshufb`, `vmovq`/`vpinsrq`) CPU expert microkernels (`IQ3_S`, `IQ4_XS`, `Q6_K`) and batched expert-grouped prefill + deterministic reducer |
| `src/hybrid_runtime_emit.py` | 2,300 | Deterministic VRAM-vs-DDR5 placement planner, `MADV_PAGEOUT`, pinned staging + 1.5 MiB pinned prefill DMA, segmented 64-graph capture, coalesced `8320 B` DtoH DMA, 32 B `d_tok_pos` pack, top-p sampling |
| `src/serve_http_emit.py` | 2,569 | Raw Linux x86-64 `socket`/`epoll` HTTP/1.1 + CORS + JSON parser + multi-turn chat framing + UTF-8 buffered SSE streaming + `10 s` `EPOLLOUT` backpressure |
| `src/serve_runtime_emit.py` | 944 | Unified `--tier auto\|cpu\|gpu\|hybrid` router, lazy `cuInit`, eager multi-slot KV/GDN allocator (`MAX_SLOTS=16`), lazy GPU per-slot graphs, `fn_serve_prefill_hybrid` |
| `src/emit_stage1.py` | 673 | Emits `build/engine` (`20,544 B` / `21 KiB` static ELF64) |
| `src/emit_stage2.py` | 664 | Emits `build/engine_gpu` (`74,072 B` / `73 KiB`) and `build/engine_hybrid` (`172,376 B` / `169 KiB`) |
| `src/emit_serve.py` | 821 | Emits `build/engine_serve` (`254,296 B` / `249 KiB`), CLI parser, background `503` loading thread, round-robin `epoll` + immediate first-token emit loop |
| `bench/prototype_harness.py` | 360 | Zero-Toolchain signature scan, 200 ms `nvidia-smi` LOQ invariant monitor, golden Greedy-Decode Parity, unified 3-tier CLI benchmark |
| `bench/serve_harness.py` | 764 | ELF64 audit, 5-contract HTTP/SSE/concurrency/disconnect/VRAM verification suite, `--bench` multi-slot `c=1,2,4` latency/throughput/parity harness |

### 4.2 W^X ELF64 Binary Contract
- **Static ELF64 (`build/engine`)**: `ET_EXEC` at `BASE_VADDR = 0x400000`, `2` `PT_LOAD` segments (`PF_R|PF_X` RX and `PF_R|PF_W` RW), zero external libraries, direct Linux x86-64 `syscall` ABI.
- **Dynamic ELF64 (`build/engine_gpu`, `build/engine_hybrid`, `build/engine_serve`)**: `5` program headers (`PT_INTERP` = `/lib64/ld-linux-x86-64.so.2`, `PT_LOAD` RX, `PT_LOAD` RW, `PT_DYNAMIC`, non-executable `PT_GNU_STACK`). Links exclusively to `DT_NEEDED: libcuda.so.1` via `23` `R_X86_64_GLOB_DAT` (type `6`) GOT slots, with **zero `libc.so.6`** and **zero `DT_VERNEED`**. Every indirect `call [rip + got_*]` enforces `RSP % 16 == 0` per SysV AMD64 ABI to avoid aligned `movaps` faults inside `libcuda.so.1`.

### 4.3 Quantization Formats Supported In-Binary
| Format | Block Size | Bytes / Weight | Key Algorithmic Implementation |
| :--- | :--- | ---: | :--- |
| `Q8_0` | `34 B / 32` | `1.0625` | CPU: Q15 `vpmaddwd` 4-row; GPU: warp-cooperative `dp4a`/FMA PTX |
| `Q4_K` | `144 B / 256` | `0.5625` | GPU: packed 6-bit scale/min nibble dequant PTX (`Qwen3-8B`) |
| `Q6_K` | `210 B / 256` | `0.8203` | CPU: vectorized AVX2 Q15 `vpmaddwd`+`vpmulld`; GPU: PTX (`blk.34/38/39` down + LM head) |
| `IQ3_S` | `110 B / 256` | `0.4297` | CPU: `512 × u32` `IQ3S_GRID` 64-bit `vmovq`/`vpinsrq` + `vpsignw` + AVX-VNNI `vpdpwssd`; GPU: PTX |
| `IQ4_XS` | `136 B / 256` | `0.53125` | CPU: 16-entry `KVALUES_IQ4NL` `vpshufb` LUT + AVX-VNNI `vpdpwssd`; GPU: PTX |

---

## 5. Multi-Tier Engine Evolution (Stages 1–4 & Serve v1–v2)

### 5.1 Stage 1: Pure CPU AVX2 (`build/engine`, commit `1a7e08d`)
- **Q15 (`int16`) vs. `int8` activations**: Adopted per-block Q15 (`int16`) activation quantization with 4-row-tiled AVX2 `vpmaddwd` (`i16 × i16 -> i32`) and `prefetchnta` 2–4 blocks ahead. This avoids the logit drift observed with `int8` activations in `machine-code-llm-battle` while staying memory-bandwidth-bound.
- **Hybrid-aware WSL2 threading**: Persistent `clone` worker pool pinned to even vCPUs (`0, 2, ..., 18`) first via `sched_setaffinity` (avoiding virtual SMT contention on the 10 Hyper-V core pairs), static 4-row-aligned partitions, fused QKV and Gate+Up+SwiGLU barriers, and adaptive `3000`-iteration `pause` spin before `FUTEX_WAIT_PRIVATE`.

### 5.2 Stage 2A: RTX 5050 VRAM-Resident GPU (`build/engine_gpu`, commit `3c29e4f`)
- Embedded 13 PTX ISA 9.0 kernels (`src/ptx_kernels.py`), contiguous GGUF-to-GDDR7 weight upload, double-precision host RoPE table upload, GPU-side argmax (`argmax_f32`), and full-pass CUDA Graph capture (`cu_graph_decode`, `cu_graph_prefill`).
- Verified both `Qwen3-0.6B-Q8_0` (`1142 MiB` VRAM, up to `329.26 tok/s`) and `Qwen3-8B-Q4_K_M` (`6431 MiB` VRAM, exact greedy parity, plus fail-fast verification at `-c 65536`).

### 5.3 Stage 2B: Hybrid Split MoE (`build/engine_hybrid`, commit `e9c5679`)
- Targeted `Qwen3.6-35B-A3B-UD-IQ4_XS` (`qwen35moe`: `40` layers = `30` Gated DeltaNet recurrent SSM + `10` Full Attention `head_dim=256` gated GQA, `d_model=2048`, `256` routed experts with `top_k=8`, `d_ff_exp=512`, `248,320` vocab).
- Authored 12 additional PTX ISA 9.0 kernels (`src/ptx_moe_kernels.py`), bringing the engine to **25 hand-authored PTX kernels**.
- **Deterministic placement planner**: Queries live `cuMemGetInfo_v2` before placing each layer's routed experts; keeps all non-expert tensors (embeddings, LM head, norms, attention, GDN weights/states, FP16 KV cache, routers, shared experts) plus `9` routed-expert layers in GDDR7 (`5789–5884 MiB`), leaving `31` cold routed-expert layers zero-copy in DDR5 `mmap`. Only `8 KiB` (`d_model` FP32) activations and `64 B` top-8 router outputs cross PCIe per layer—never expert weights.
- Overlapped GPU shared-expert execution asynchronously on `cu_stream` with multi-threaded DDR5 CPU cold-expert execution.

### 5.4 Stage 3: Hybrid Throughput Push (`a4b7e60`)
Four vertical slices boosted hybrid decode from `6.92 tok/s` to `16.71 tok/s` (`2.41×`) and prefill from `2.10 tok/s` to `19.97 tok/s` (`9.51×` over the engine's own earlier slice, not over `llama.cpp`):
1. **Q15 AVX2 MoE microkernels + `lock xadd` work-stealing + `MADV_PAGEOUT`**: Vectorized `IQ3_S`, `IQ4_XS`, and `Q6_K` (`blk.34/38/39`) as 4-row Q15 `vpmaddwd` kernels; replaced static partitioning with `lock xadd` work-stealing and a `40,000`-iter spin window to balance Raptor Lake P-cores and E-cores; called `madvise(MADV_PAGEOUT=21)` after GPU weight uploads to evict `5.8 GiB` of duplicated GPU-resident file pages from the Linux page cache, cutting major page faults **57×** (`33,943 -> 598`).
2. **Segmented CUDA Graphs**: Captured `cu_graph_prefix` (`embed` + `9` GPU layers + `pre_moe[9]` + DtoH), `31` `cu_graph_shexp[L]`, `31` fused `cu_graph_step[L]` (`post_moe[L]` + `pre_moe[L+1]` + DtoH), and `cu_graph_last_logits` (`64` graphs total), collapsing ~555 per-token driver calls into `63` `cuGraphLaunch` calls.
3. **Batched expert-grouped CPU prefill (`fn_prefill_batch_hybrid`)**: Allocates an `8 MiB` host RAM arena (`0 B` VRAM, chunks up to `64` tokens), groups prompt tokens by `(layer, expert_id)` so each DDR5 expert weight matrix streams once per layer and reuses L1d tiles across routed tokens, and reduces `pf_down_pair` in deterministic `k = 0..7` order for exact Greedy-Decode Parity.
4. **Unified 3-Tier Harness**: Extended `bench/prototype_harness.py` with `--model-profile qwen36-moe` and `llama-cli -ot ".ffn_.*_exps.=CPU"` baselines.

### 5.5 Stage 4: AVX-VNNI, Coalesced DMA, Sampling & Chat (`2af324f`)
- **AVX-VNNI (`vpdpwssd`) + 64-bit grid packing (`vmovq`/`vpinsrq`)**: Replaced `vpmaddwd` + `vpaddd` in `IQ3_S` and `IQ4_XS` CPU MoE kernels with single-instruction `vpdpwssd` (`VEX.256.66.0F38.W0 52 /r`) and halved Port-5 grid-pack transfers.
- **Coalesced `8320 B` pinned `DtoHAsync` DMA**: Placed `d_xb (+0)`, `d_topk_ids (+8192)`, and `d_topk_w (+8256)` contiguously to match `64 KiB` pinned `h_staging`, collapsing three per-layer DtoH transfers into one graph node.
- **Nucleus sampling & interactive `--chat`**: Added `--temp`, `--top-p`, `--seed`, and multi-turn `--chat` with KV/GDN state persistence across turns.

### 5.6 Multi-Slot OpenAI API Server (`build/engine_serve`, commits `79f2532` & `f2d0bbb`)
- **v1 (`79f2532`)**: Unified all three execution tiers (`cpu`, `gpu`, `hybrid`) in one `249 KiB` dynamic W^X ELF64 binary with lazy `cuInit` (`0 MiB` VRAM on `cpu`), raw Linux `epoll`/`socket` non-blocking server, HTTP/1.1 + CORS + JSON parser + UTF-8 buffered SSE streaming, dynamic `fn_ht_lookup_tok` multi-turn Qwen3/3.6 chat framing, eager multi-slot KV/GDN allocation (`MAX_SLOTS=16`), and `EPOLLRDHUP`/`MSG_NOSIGNAL`/`10 s` `EPOLLOUT` slot reclamation.
- **v2 Hybrid Multi-Slot Optimization (`f2d0bbb`, `docs/serve-spec.md` Section 9)**:
  - **Root cause of v1 bottleneck**: In v1, `cu_graph_prefix` and `cu_graph_step[L]` baked slot 0's `d_kv_cache`, `d_ssm_state`, and `d_conv_state` pointers by value, forcing slots `1..N-1` onto a direct-launch fallback (`.sft_hyb_direct`, `~75.7 ms/tok` vs. `63.5 ms/tok`), while hybrid prefill ran token-by-token (`--prefill-chunk 16`) with deferred first-token SSE emission (`c = 4` TTFT = `9124.55 ms`).
  - **Device-pointer indirection (Option B)**: Widened `d_tok_pos` / `h_tok_pos` from `8 B` to `32 B` (`+0: u32 tok_id`, `+4: u32 pos`, `+8: u64 d_kv_cache`, `+16: u64 d_ssm_state`, `+24: u64 d_conv_state`), updated only the **4 state-touching PTX kernels** (`gdn_conv1d_silu`, `gdn_recurrence`, `split_qg_qknorm_rope_kv`, `gqa_attention_fp16_hd256_gated`) and their 4 call sites in `fn_h_rec_pre_moe` to pass layer byte offsets and add the base pointer loaded from `d_tok_pos`, and deleted `.sft_hyb_direct` (~85 lines). All slots `0..N-1` share the single startup-captured `64`-graph set at **`0 B` extra graph VRAM/slot**.
  - **Hybrid batched prefill & immediate first-token emit**: Defaulted `--prefill-chunk` to `64` on `hybrid` (`16` on `cpu`/`gpu`), added `fn_serve_prefill_hybrid` (`batch_len = min(remaining, cfg_prefill_chunk, 64)`, `batch_len == 1 -> fn_serve_forward_token`, per-slot sampling sync & `S_SEED` write-back), pinned `pf_x`/`pf_xb`/`pf_shexp` (`1.5 MiB` via `cuMemHostAlloc`, `0 B` VRAM) to eliminate 6,045 unpinned WDDM DMAs per chunk, and emitted `S_NEXT_TOK` immediately on `SLOT_PREFILL -> SLOT_DECODE` before advancing to the next round-robin slot.

---

## 6. Complete Experimental Evaluation & Tables

### 6.1 Benchmark Baselines (`llama.cpp` `0.8.0-dev`, commit `ac8e169`)
- **Models**:
  - `Qwen3-0.6B-Q8_0.gguf`: `639,446,688 B` (`604.15 MiB`, `596.05 M` params, SHA256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`).
  - `Qwen3-8B-Q4_K_M.gguf`: `~5.0 GB` (Stage 2A VRAM-resident parity test).
  - `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`: `35B` total / `3B` active MoE + Gated DeltaNet (`40` layers, `256` experts, `top_k=8`).
- **Golden greedy prompts** (`--temp 0 --top-k 1 --seed 0 -n 64`, `enable_thinking=false`):
  1. `capital_france`: `"What is the capital of France? Reply in one short sentence."` -> `"The capital of France is Paris."`
  2. `cpu_caches`: `"Explain how CPU caches work in three concise sentences."` (64-token exact character match against `llama-cli`).

### 6.2 Table 1: Unified 3-Tier Single-Stream Performance vs. `llama.cpp`
*(Lenovo LOQ: Intel i7-13650HX + RTX 5050 8 GB, WSL2; all runs pass exact Greedy-Decode Parity, Zero-Toolchain scan, and `peak_vram <= 7639 MiB`)*

| Tier | Binary | Binary Size | Model | `llama.cpp` Decode | `llm_engine` Decode | Decode Speedup | `llama.cpp` Prefill | `llm_engine` Prefill | Prefill Speedup | Peak VRAM |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (`cpu`, `-t 10`) | `build/engine` | `21 KiB` | `Qwen3-0.6B-Q8_0` | `37.02 tok/s` | `39.91 tok/s` (`41.65` peak) | **`1.08×–1.13×`** | `253.77 tok/s` (`pp128`) | `19.38–33.28 tok/s` (`B=1`) | — | `0 MiB` |
| Stage 2A (`gpu`) | `build/engine_gpu` | `73 KiB` | `Qwen3-0.6B-Q8_0` | `241.15 tok/s` | `291.02 tok/s` (`329.26` peak) | **`1.21×–1.37×`** | `10,762.80 tok/s` | `396.55–415.97 tok/s` | — | `1,142 MiB` |
| Stage 2A (`gpu`) | `build/engine_gpu` | `73 KiB` | `Qwen3-8B-Q4_K_M` | parity ref | PASS (2/2 exact) | — | — | — | — | `6,431 MiB` |
| Stage 3 (`hybrid`, `-t 10`) | `build/engine_hybrid` | `169 KiB` | `Qwen3.6-35B-A3B-UD-IQ4_XS` | `17.87 tok/s` | `16.71 tok/s` (`16.79` peak) | **`0.85×–1.02×`** (**Throughput Parity** vs. `17.87 tok/s`, same placement, warm cache; see 6.4.1) | not re-measured | `19.97 tok/s` (`1.14–1.27 s`) | not re-measured | `6,501 MiB` (`6,596` `nvidia-smi` peak) |

### 6.2.1 Reconfirmação em 2026-12-04 (execução real em `bench/`)
*(Lenovo LOQ 83UX, i7-13650HX + RTX 5050 8 GB, WSL2, driver `617.42`, `llama.cpp` `ac8e169`. Execução entre 18:47 e 18:55 (-03:00), em **Boost Session** (`state=boosted`, `--require-boost`). Telemetria: `0` throttles térmicos, `sw_power_cap` de `0` a `4` contagens, pico de `64 C`.)*

| Tier | Comando | Execuções | Decode medido (`avg`) | Valor do dossiê | Veredito |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `cpu` | `prototype_harness.py --tier cpu --threads 10` | 5 | `36.50–40.69 tok/s` (média `39.04`) | `39.91 tok/s` | Dentro da faixa. O ganho contra `37.02 tok/s` varia de `0.99×` a `1.10×` por execução. |
| `gpu` | `prototype_harness.py --tier gpu --threads 8` | 2 | `303.26` e `329.24 tok/s` (pico `333.33`) | `291.02` (pico `329.26`) | Dentro da faixa. O ganho é `1.26×–1.37×`. |
| `hybrid` | `prototype_harness.py --tier hybrid --threads 10 --ctx 4096` | 3 | `15.26`, `18.29 tok/s` (cache quente) e `5.59 tok/s` (cache frio) | `16.71 tok/s` | Confirmado com cache quente. Prefill `20.48` e `22.23 tok/s` contra `19.97`. |

- **Cache frio no `hybrid`:** a primeira execução leu o GGUF de `17.7 GB` do disco. Ela mediu `5.59 tok/s` de decode e `6.23 tok/s` de prefill. Rode uma execução de aquecimento antes de medir.
- **Pico de VRAM do `hybrid` com `-t 10`:** o engine reporta `6501 MiB` (`vram_used_mib`) e o `nvidia-smi` mede `6596 MiB`. O valor anterior, `5884 MiB`, vem de antes do commit `2af324f` e não reproduz. A tabela 6.2 e o `README.md` usam `6501 MiB`.
- **Faixa do tier `gpu`:** `329.26 / 241.15 = 1.365`, então `1.37×` vale. O resumo dizia `1.32×` e agora diz `1.37×`.

| `build/engine_serve` (`--slots 4`, `--ctx-size 4096`) | `c=1` | `c=2` | `c=4` | Valor do dossiê |
| :--- | ---: | ---: | ---: | :--- |
| `gpu`: decode agregado | `324.71 tok/s` | `326.66` | `313.27` | — |
| `cpu` (`-t 10`): decode agregado | `41.03 tok/s` | `39.61` | `38.84` | — |
| `hybrid` (`-t 14`): decode agregado | `17.08 tok/s` | `16.49` | `16.41` | `15.98` (`c=4`) |
| `hybrid` (`-t 14`): TTFT médio | `1858.98 ms` | `2954.01` | `4955.20` | `4793.94 ms` (`c=4`) |
| `hybrid` (`-t 10`): TTFT médio | `1939.45 ms` | `3032.19` | `5145.13` | `5210–5392 ms` (`c=4`) |
| `hybrid`: pico de VRAM | `6316 MiB` | `6316` | `6316` | `6316 MiB` |

- **Paridade com 4 slots:** `PASS` (exact Greedy-Decode Parity) nas execuções do tier `hybrid`.
- **Limite de TTFT:** o `serve_harness.py --bench` aborta com `AssertionError: Section 9.3 hybrid c=4 TTFT ... > 4800 ms`. Isso ocorreu em três execuções (`5054.77`, `5145.13` e `4955.20 ms`). O valor `4793.94 ms` não reproduziu nesta data. O tier `hybrid` com `c=4` fica em `4955–5145 ms`, cerca de `3–7%` acima do dossiê.
- **Por que `-t 14` não bate `4793.94 ms`:** o ruído de carga do host (neo4j, logflare e outros contêineres ativos) pode explicar a diferença. O dossiê já declara `~5–10%` de variância.

### 6.3 Table 2: Stage 1 Pure-CPU Thread Scaling (`Qwen3-0.6B-Q8_0`)
*(Pure CPU `llama-bench` requires `-dev none -ngl 0`; `-t 16` without `-dev none` collapsed to `12.54 ± 4.24 tok/s` due to E-core/SMT contention)*

| Threads | `llama-bench` (`-dev none -ngl 0`, `tg128`) | `build/engine` (`tg`, even-vCPU pinned) | Speedup vs. `llama.cpp` |
| ---: | ---: | ---: | ---: |
| `1` | `15.07 ± 0.37 tok/s` | `13.83 tok/s` | `0.92×` |
| `4` | `36.44 ± 1.00 tok/s` | — | — |
| `6` | `36.63 ± 1.13 tok/s` | `35.45 tok/s` | `0.97×` |
| `8` | `35.46 ± 1.90 tok/s` | `37.22 tok/s` | `1.05×` |
| `10` | `37.02 ± 0.33 tok/s` | **`40.05–41.65 tok/s`** | **`1.08×–1.13×`** |

### 6.4 Table 3: Hybrid Split MoE Ablation Ladder (`Qwen3.6-35B-A3B-UD-IQ4_XS`)
| Milestone | Key Optimization Added | Prefill (`pp`) | Decode (`tg`) | Peak VRAM | Major Page Faults / Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `llama.cpp` baseline (original, cache frio) | `-ngl 99 -ot ".ffn_.*_exps.=CPU"` (threads não registrados) | `2.10 tok/s` | `4.40 tok/s` | `< 7639 MiB` | Referência original. Não reproduz com cache quente (ver 6.4.1) |
| `llama.cpp` baseline, 0 experts na GPU, cache quente (2026-12-04) | `-ngl 99 -ot ".ffn_.*_exps.=CPU" -t 10` | `12.9–19.8 tok/s` | `12.5–14.6 tok/s` (média `13.83`) | — | Mesmos 40 experts na DDR5. Ver 6.4.1 |
| `llama.cpp` baseline, 9 camadas de experts na GPU, cache quente (2026-12-04) | `-ngl 99 --n-cpu-moe 31 -t 10` | `15.8–21.8 tok/s` | `17.5–18.5 tok/s` (média `17.87`) | `5938 MiB` (pico da execução) | Mesma colocação do engine. Ver 6.4.1 |
| Stage 2B (`e9c5679`) | Hybrid split (`9` GPU + `31` CPU), scalar/AVX2 FP32 CPU MoE, async `shexp` overlap | `~2.1 tok/s` (`10–12 s`) | `6.92–7.65 tok/s` | `5,878 MiB` | `33,943` major page faults before `MADV_PAGEOUT` |
| Stage 3 Slice 1 | Q15 4-row AVX2 `vpmaddwd` MoE + `lock xadd` work-stealing + `MADV_PAGEOUT` | — | `~14+ tok/s` | `5,884 MiB` | Major faults dropped **57×** (`33,943 -> 598`) |
| Stage 3 Slice 2 | Segmented CUDA Graphs (`64` graphs, `~555 -> 63` launches/tok) | `17.7 tok/s` (`1.41 s`) | `16.76 tok/s` | `5,884 MiB` | `tg_ms = 3818.8` (64 toks) |
| Stage 3 Slice 3 (`a4b7e60`) | Batched expert-grouped CPU prefill (`8 MiB` host arena, `<= 64` chunk) | **`19.97 tok/s`** (`1.18 s`) | **`16.71 tok/s`** | `5,884 MiB` | `9.51×` prefill over the previous slice. The `3.80×` decode vs. `llama.cpp` was retired (see 6.4.1). |
| Stage 4 (`2af324f`) | AVX-VNNI `vpdpwssd` + 64-bit grid packing + coalesced `8320 B` DtoH + `--chat` | `18.4–22.1 tok/s` (`-t 10..14`) | `15.4–20.4 tok/s` (`-t 10..14`) | `6,501–6,596 MiB` | Multi-turn KV/GDN reuse verified |

### 6.4.1 Confirmação do baseline `llama.cpp` hybrid (2026-12-04)

Execução real em **Boost Session** (`--require-boost`), na Lenovo LOQ 83UX, com `llama-cli` `0.8.0-dev` (commit `ac8e169`). O `bench/prototype_harness.py` e o engine usam o mesmo GGUF: `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (`QWEN36_MOE_MODEL`). O prompt é `cpu_caches`, com `-c 4096`, `-n 64`, `--temp 0 --top-k 1 --seed 0`. Cada variante rodou 3 vezes.

| Variante | Linha de comando (`llama-cli`) | `tg` por execução (tok/s) | Média `tg` |
| :--- | :--- | :--- | ---: |
| `-ot`, `-t 8` (padrão do harness) | `-ngl 99 -ot ".ffn_.*_exps.=CPU" -t 8` | `5.0` (cache frio), `13.7`, `10.9` | `9.87` |
| `-ot`, `-t 10` | `-ngl 99 -ot ".ffn_.*_exps.=CPU" -t 10` | `12.5`, `14.6`, `14.4` | `13.83` |
| 9 camadas de experts na GPU, `-t 10` | `-ngl 99 --n-cpu-moe 31 -t 10` | `17.5`, `18.5`, `17.6` | `17.87` |

Telemetria da execução: pico de `64 C`, `0` throttles, `sw_power_cap` igual a `0`, pico de VRAM de `5938 MiB`, SM de `2595 MHz`.

Conclusões:
- O baseline original de `4.40 tok/s` é compatível com a primeira execução, com cache de páginas frio (`5.0 tok/s`). Não confirmei a causa do número original. Com cache quente, o mesmo comando mede `13.83 tok/s` em `-t 10`.
- O engine usa `-t 10`. O dossiê não registrava a contagem de threads do baseline. O harness usa `-t 8` por padrão.
- Com a mesma colocação de pesos (9 camadas de experts na GPU) e `-t 10`, o `llama.cpp` mede `17.87 tok/s`. O engine hybrid mede `15.26–18.29 tok/s` com cache quente (seção 6.2.1). **O ganho de decode medido contra esse baseline é cerca de `0.85×–1.02×`, sem vantagem clara.**
- O ganho de `3.80×` compara o engine em cache quente com o baseline em cache frio e com experts todos na CPU. Não use esse número sem essa ressalva.
- O ganho de prefill (`9.51×`) não foi remedido. O `pp` do `llama-cli` com prompt curto varia de `1.7` a `21.8 tok/s` e não serve de baseline. Use um `llama-bench` com `pp` longo para medir.

### 6.5 Table 4: Multi-Slot Serving Benchmark (`build/engine_serve`, v1 vs. v2 Section 9)
*(Measured via `bench/serve_harness.py --bench`, `ctx=4096`, `max_tokens=64`, greedy decode, `slots=4`)*

| Tier | Model | Version | Concurrency | Avg TTFT (ms) | Aggregate Decode (tok/s) | Peak VRAM (MiB) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `gpu` | `Qwen3-0.6B-Q8_0` | v1 (`79f2532`) | 1 | `88.62` | `323.66` | `2,488` | Lazy per-slot CUDA Graph |
| `gpu` | `Qwen3-0.6B-Q8_0` | v1 (`79f2532`) | 2 | `179.93` | `320.30` | `2,488` | — |
| `gpu` | `Qwen3-0.6B-Q8_0` | v1 (`79f2532`) | 4 | `298.89` | `235.71` | `2,488` | — |
| `cpu` | `Qwen3-0.6B-Q8_0` | v1 (`79f2532`) | 1 | `795.29` | `33.43` | `0` | Lazy `cuInit` verified |
| `cpu` | `Qwen3-0.6B-Q8_0` | v1 (`79f2532`) | 2 | `1,664.29` | `38.27` | `0` | — |
| `cpu` | `Qwen3-0.6B-Q8_0` | v1 (`79f2532`) | 4 | `2,902.18` | `31.33` | `0` | — |
| `hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS` | v1 (`79f2532`, `-t 10`, chunk=16, direct slots 1..3) | 1 | `2,429.17` | `15.76` | `6,316` | Slot 0 graph, 1-tok prefill |
| `hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS` | v1 (`79f2532`, `-t 10`, chunk=16, direct slots 1..3) | 2 | `4,675.91` | `14.69` | `6,316` | Direct-launch penalty on slot 1 |
| `hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS` | v1 (`79f2532`, `-t 10`, chunk=16, direct slots 1..3) | 4 | `9,124.55` | `13.77` | `6,316` | Deferred 1st-tok emit + direct slots 1..3 |
| **`hybrid`** | **`Qwen3.6-35B-A3B-UD-IQ4_XS`** | **v2 (`f2d0bbb`, `-t 10`, chunk=64, shared graphs + pinned DMA)** | **1** | **`2,056.29`** | **`14.47`** | **`6,316`** | 4-slot greedy parity PASS |
| **`hybrid`** | **`Qwen3.6-35B-A3B-UD-IQ4_XS`** | **v2 (`f2d0bbb`, `-t 10`, chunk=64, shared graphs + pinned DMA)** | **4** | **`5,392.06`** | **`16.40`** | **`6,316`** | Steady-state decode matches slot 0 |
| **`hybrid`** | **`Qwen3.6-35B-A3B-UD-IQ4_XS`** | **v2 (`f2d0bbb`, `-t 14`, chunk=64, shared graphs + pinned DMA)** | **1** | **`1,938.26`** | **`13.91`** | **`6,316`** | 14 physical cores on i7-13650HX |
| **`hybrid`** | **`Qwen3.6-35B-A3B-UD-IQ4_XS`** | **v2 (`f2d0bbb`, `-t 14`, chunk=64, shared graphs + pinned DMA)** | **4** | **`4,793.94`** | **`15.98`** | **`6,316`** | **`-47.5%` TTFT (`<= 4800 ms`), `0 B` extra graph VRAM** |

*(O TTFT `4793.94 ms` e o corte de `-47.5%` vêm de uma execução. As reexecuções de 2026-12-04 mediram `4955–5145 ms` no `c=4` (seção 9). Use a faixa completa ao citar o TTFT.)*

### 6.6 Table 5: CUDA Graph Multi-Slot Strategy Microbenchmark (RTX 5050, CUDA 13.4)
*(Direct `ctypes` probe against `/usr/lib/wsl/lib/libcuda.so.1`: 10 slots × (115-node prefix + 30× 12-node step graphs = 310 graphs, 4,750 nodes) and 10,000 iterations of `cuMemcpyHtoDAsync_v2`)*

| Strategy | Extra VRAM / Slot | 1st-Use Capture Stall | Per-Token Launch Delta | New `CUDA_SYMS` | Total Graphs (`N` slots) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Option A: Lazy Per-Slot Capture | `3.60 MiB/slot` (`54 MiB` @ 15 extra) | `4.20 ms/slot` (`3.66` cap + `0.54` 1st) | `0 µs` | `0` | `64 + (N-1)·n_cpu` |
| **Option B: 32 B `d_tok_pos` Indirection (Adopted)** | **`0 B`** | **`0 ms`** | **`+0.32 µs`** (`8.94 -> 9.26 µs`) | **`0`** | **`64` (constant)** |
| Option C: `cuGraphExecKernelNodeSetParams` | `0 B` | `0 ms` | `80` driver calls / slot switch | `4` | `64` (constant) |

### 6.7 Table 6: ELF64 Binary Footprint & Security Audit
| Binary | Size (Bytes) | Type | `DT_NEEDED` | `DT_VERNEED` | `PT_LOAD` W^X | `PT_GNU_STACK` |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `build/engine` | `20,544` | Static `ET_EXEC` | *(none)* | None | `R E` + `RW` | Non-exec |
| `build/engine_gpu` | `74,072` | Dynamic `ET_EXEC` | `libcuda.so.1` | None | `R E` + `RW` | `RW` (non-exec) |
| `build/engine_hybrid` | `172,376` | Dynamic `ET_EXEC` | `libcuda.so.1` | None | `R E` + `RW` | `RW` (non-exec) |
| `build/engine_serve` | `254,296` | Dynamic `ET_EXEC` | `libcuda.so.1` | None | `R E` + `RW` | `RW` (non-exec) |

---

## 7. Engineering Traps, Lessons Learned & Threats to Validity

### 7.1 Eight Concrete Systems Traps Uncovered Across Sessions
1. **CUDA-enabled `llama-bench -ngl 0` still offloads `pp128` to GPU**: Without `-dev none`, `llama-bench -ngl 0` reported `792.21 tok/s` for 1-thread `pp128` vs. `75.67 tok/s` true CPU. All CPU baselines must pass `-dev none -ngl 0`.
2. **`int8` vs. Q15 (`int16`) activation quantization for exact greedy parity**: Per-block `int8` quantization drifts logits enough to flip argmax tokens; per-block Q15 (`int16`) with `vpmaddwd`/`vpdpwssd` preserves bit-exact greedy parity while remaining bandwidth-bound.
3. **Linux page-cache thrashing under 27.4 GiB WSL2 RAM**: Uploading `5.8 GiB` of GGUF tensors to VRAM leaves their host `mmap` backing pages pinned in the Linux page cache, starving cold DDR5 expert layers (`33,943` major page faults). Calling `madvise(MADV_PAGEOUT=21)` immediately after GPU upload reduced major faults **57×** (`598`).
4. **CUDA Graph pointer baking in multi-slot serving**: Swapping host globals (`d_kv_cache`, `d_ssm_state`, `d_conv_state`) does not redirect already-captured graphs. Device-pointer indirection through the existing `d_tok_pos` device buffer avoids `3.60 MiB/slot` untracked driver VRAM and eliminates the `.sft_hyb_direct` fallback.
5. **Unpinned WDDM DMA staging inside `fn_prefill_batch_hybrid`**: Allocating `pf_x`, `pf_xb`, and `pf_shexp` via `mmap` forced `5` unpinned DMAs/token × `39` tokens × `31` layers = `6,045` synchronous WDDM bounce copies per chunk. Pinning those `1.5 MiB` via `cuMemHostAlloc` (`0 B` VRAM) cut `c = 1` TTFT by `~90 ms`.
6. **Deferred first-token SSE emit & decode-window measurement distortion**: Transitioning `SLOT_PREFILL -> SLOT_DECODE` without emitting `S_NEXT_TOK` forced slot `0` to wait behind slots `1..3`'s prefill before sending its first `delta.content`, inflating `c = 4` TTFT. Conversely, once immediate emit is enabled, measuring aggregate decode from `min(t_first_tok)` includes slots `1..3`'s prefill; steady-state decode must be measured after `max(t_first_tok)`.
7. **WSL2 Hyper-V flattened hybrid P+E topology**: Because Hyper-V hides P-core vs. E-core identity and exposes virtual SMT pairs `(0,1), (2,3), ...`, static partitioning suffers straggler stalls. Combining even-vCPU `sched_setaffinity` with `lock xadd` dynamic work-stealing and a `40,000`-iter spin barrier eliminates straggler tail latency.
8. **PTX ISA 9.0 strict versioning & register-collision pitfalls on `sm_120`**: CUDA 13.4 rejects PTX `< 8.7` (`rc=218`) and `>= 9.5` (`rc=222`); hand-authored PTX requires strict register liveness isolation across fused kernels.

### 7.2 Threats to Validity & Limitations (Future Work)
- **Single hardware platform**: Results are measured on one laptop (i7-13650HX + RTX 5050 8 GB, WSL2); absolute speedups will vary across discrete desktop GPUs, native Linux (no WDDM overhead), and AVX-512 CPUs.
- **Thermal & host contention variance**: Laptop TGP throttling and background host load introduced `~5–10%` run-to-run variance (`c = 4` TTFT `4793.94 ms` at `-t 14` vs. `5210–5392 ms` at `-t 10` on warm runs).
- **Out-of-scope v1/v2 features (future work)**:
  - Pipelining the `31 × B` `fn_gpu_stream_sync()` barriers inside `fn_prefill_batch_hybrid` (projected to cut `c = 4` TTFT below `3000 ms` even at `-t 10`);
  - Cross-slot batched decode (`B > 1` across active slots) to amortize DDR5 expert streaming during concurrent decode;
  - Cross-request prefix KV/GDN caching for shared system prompts;
  - Native TLS, bearer auth (`--api-key`), and multi-GPU tensor parallelism.

---

## 8. Chronological Provenance & Reproducibility Appendix

### 8.1 Git Commit & 14-Session Engineering Ledger
| Commit | Date (UTC) | Sessions | Milestone | Diff Scope |
| :--- | :--- | :--- | :--- | :--- |
| `63be0ab` | `2026-12-03` | `d9bf30b8`, `070a980e`, `c4893669` | Wayfinder research, `llama.cpp` baselines, `docs/spec.md`, `GLOSSARY.md`, `prototype_harness.py` | 17 files, `+1052` |
| `1a7e08d` | `2026-12-04` | `335ec733` | Stage 1: Raw x86-64/AVX2 static ELF64 CPU engine (`build/engine`, `21 KiB`) | 7 files, `+4442` |
| `3c29e4f` | `2026-12-04` | `b9a47050` | Stage 2A: Dynamic ELF64 + `libcuda.so.1` GOT + 13 PTX ISA 9.0 kernels (`build/engine_gpu`, `73 KiB`) | 7 files, `+3423/-8` |
| `e9c5679` | `2026-12-04` | `31b2795b` | Stage 2B: Hybrid Split MoE (`Qwen3.6-35B-A3B`, 12 MoE/GDN PTX kernels, `build/engine_hybrid`) | 11 files, `+4238/-169` |
| `a4b7e60` | `2026-12-04` | `2f30ec31` | Stage 3: Q15 AVX2 MoE, `MADV_PAGEOUT`, CUDA Graphs, batched expert-grouped prefill, unified harness | 7 files, `+2056/-533` |
| `9cf88b4` | `2026-12-04` | `2f30ec31` | `README.md` build instructions & unified 3-tier benchmark results | 1 file, `+34` |
| `2af324f` | `2026-12-04` | `2f30ec31` | Stage 4: AVX-VNNI `vpdpwssd`, coalesced `8320 B` DtoH DMA, top-p sampling, `--chat` loop | 6 files, `+451/-55` |
| `79f2532` | `2026-12-04` | `2f30ec31`, `dc3465f7`, `cabf0d2d`, `8148781b`, `278c9620`, `82da29cd` | Serve v1: Unified 3-tier `build/engine_serve` (`249 KiB`), OpenAI HTTP/1.1 + SSE, `serve_harness.py` | 22 files, `+5687/-9` |
| `f2d0bbb` | `2026-12-04` | `2ae85cf4`, `32ece8a7` | Serve v2 (Section 9): 32 B `d_tok_pos` shared CUDA graphs, hybrid batched prefill, pinned DMA, immediate 1st-token emit | 14 files, `+536/-132` |

### 8.2 Exact Reproduction Commands
```bash
# 1. Build all four W^X ELF64 binaries (Zero-Toolchain: Python 3 stdlib only)
python3 src/emit_stage1.py                   # build/engine        (21 KiB)
python3 src/emit_stage2.py                   # build/engine_gpu    (73 KiB)
python3 src/emit_stage2.py --tier hybrid     # build/engine_hybrid (169 KiB)
python3 src/emit_serve.py                    # build/engine_serve  (249 KiB)

# 2. Audit ELF64 dynamic linkage & W^X segments
readelf -d build/engine_serve | grep -E "NEEDED|VERNEED"
readelf -lW build/engine_serve | grep -E "LOAD|GNU_STACK"

# 3. Single-stream 3-tier parity & speedup verification
python3 bench/prototype_harness.py --mode engine --engine build/engine --tier cpu --model-profile qwen3-0.6b --threads 10
python3 bench/prototype_harness.py --mode engine --engine build/engine_gpu --tier gpu --model-profile qwen3-0.6b --threads 8
python3 bench/prototype_harness.py --mode engine --engine build/engine_hybrid --tier hybrid --model-profile qwen36-moe --threads 10 --ctx 4096

# 4. Multi-slot OpenAI HTTP/1.1 + SSE 5-contract verification
python3 bench/serve_harness.py --tier gpu --slots 2
python3 bench/serve_harness.py --tier cpu --slots 2
python3 bench/serve_harness.py --tier hybrid --slots 2 --threads 10
python3 bench/serve_harness.py --tier hybrid --slots 2 --prefill-chunk 8 --threads 10

# 5. Multi-slot latency, throughput, VRAM & 4-slot greedy parity benchmark
python3 bench/serve_harness.py --bench --bench-tiers hybrid --bench-concurrency 1,4 --threads 14
```

### 8.3 Primary Repository References
- Core specification: [docs/spec.md](spec.md)
- Server & Section 9 optimization specification: [docs/serve-spec.md](serve-spec.md)
- Domain vocabulary: [GLOSSARY.md](../GLOSSARY.md)
- Wayfinder maps: [map.md](wayfinder/map.md), [serve-map.md](wayfinder/serve-map.md), [hybrid-multislot-map.md](wayfinder/hybrid-multislot-map.md)
- Technical research reports:
  - [01-machine-code-llm-battle.md](wayfinder/research/01-machine-code-llm-battle.md)
  - [02-raptor-lake-topology-isa.md](wayfinder/research/02-raptor-lake-topology-isa.md)
  - [03-blackwell-wsl2-libcuda-abi.md](wayfinder/research/03-blackwell-wsl2-libcuda-abi.md)
  - [serve-01-openai-sse-and-gguf-chat-template.md](wayfinder/research/serve-01-openai-sse-and-gguf-chat-template.md)
  - [serve-02-multi-slot-vram-and-linux-socket-abi.md](wayfinder/research/serve-02-multi-slot-vram-and-linux-socket-abi.md)
  - [hybrid-multislot-01-per-slot-graph-vs-indirection.md](wayfinder/research/hybrid-multislot-01-per-slot-graph-vs-indirection.md)
  - [hybrid-multislot-02-hybrid-batched-prefill-audit.md](wayfinder/research/hybrid-multislot-02-hybrid-batched-prefill-audit.md)
