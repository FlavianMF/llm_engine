# Intel Core i7-13650HX Raptor Lake Topology and ISA Under WSL2

## Summary

On this Lenovo LOQ running WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2` on Microsoft Hyper-V), the hypervisor hides the physical 6P+8E hybrid layout of the Intel Core i7-13650HX.
Linux sees 20 homogeneous virtual CPUs arranged as 10 virtual cores with 2 SMT threads each (`cpu0`–`cpu19`).
Every vCPU exposes `avx2`, `fma`, `avx_vnni`, `f16c`, and `gfni`, with no AVX-512 and no `avx_vnni_int8`.

For batch-1 `Q8_0` matvec decode, DDR5-4800 practical bandwidth (~60 GB/s) limits throughput to ~56.5 GMAC/s.
A single P-core running `vpdpbusd` or `vpmaddubsw`+`vpmaddwd` exceeds 120 GMAC/s.
Both paths saturate memory bandwidth easily, so **Host Binary** kernels should use `avx_vnni` (`vpdpbusd`) for simpler hand-emitted machine code, lower register pressure, and faster prefill.

---

## 1. Physical Silicon vs. WSL2 Virtual Topology

### Physical Processor (Intel ARK)

The local CPU reports `13th Gen Intel(R) Core(TM) i7-13650HX`, CPU family `6`, model `183` (`0xB7`), stepping `1` (Raptor Lake-HX B0 silicon):

- **Total physical cores**: 14 cores, 20 hardware threads.
- **Performance cores (P-cores)**: 6 Raptor Cove cores with Hyper-Threading (12 threads), up to 4.90 GHz Turbo.
- **Efficient cores (E-cores)**: 8 Gracemont cores without Hyper-Threading (8 threads), in 2 clusters of 4 cores, up to 3.60 GHz Turbo.
- **Shared L3 cache**: 24 MiB Intel Smart Cache shared across all cores.

### Observed WSL2 Topology (Primary Local Measurement)

Direct inspection of `lscpu`, `/proc/cpuinfo`, and `/sys/devices/system/cpu/` on this machine shows that Hyper-V flattens the hybrid topology completely:

- **Hypervisor**: `Microsoft`, full virtualization (`VT-x`).
- **Exposed vCPUs**: `0-19` (20 online, 1 socket, 1 NUMA node `node0`).
- **Exposed core/thread layout**: `Core(s) per socket: 10`, `Thread(s) per core: 2`.
- **Virtual sibling pairs**: `core_id 0` maps to `0-1`, `core_id 1` maps to `2-3`, continuing linearly through `core_id 9` (`18-19`).
- **Missing hybrid metadata**: `/sys/devices/cpu_core` and `/sys/devices/cpu_atom` do not exist.
- **Missing per-CPU core type and frequency**: `/sys/devices/system/cpu/cpuN/topology/core_type` does not exist, and `/sys/devices/system/cpu/cpufreq/` is empty.
- **Reported clock**: `/proc/cpuinfo` reports a constant `2803.198 MHz` (`BogoMIPS: 5606.39`, `constant_tsc`, `nonstop_tsc`) on all 20 vCPUs.
- **Guest memory**: `28,737,376 kB` (~27.4 GiB) total RAM, 0 B swap.

**Key finding**: Linux inside WSL2 has **no P-core vs. E-core logical CPU IDs**.
Every vCPU from `cpu0` to `cpu19` looks identical to the guest kernel.
The Windows host Hyper-V scheduler controls physical core placement behind the hypervisor boundary.

---

## 2. Cache Hierarchy and Sharing (Observed in Sysfs)

Every vCPU `cpu0`–`cpu19` reports identical virtual cache entries under `/sys/devices/system/cpu/cpuN/cache/index*`:

| Index | Level & Type | Size (Per Instance) | Geometry | Shared Across | Total Instances / Sum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `index0` | L1 Data | 48 KiB | 12-way, 64 sets, 64 B line | 2 virtual siblings (e.g., `0-1`) | 10 / 480 KiB |
| `index1` | L1 Instruction | 32 KiB | 8-way, 64 sets, 64 B line | 2 virtual siblings (e.g., `0-1`) | 10 / 320 KiB |
| `index2` | L2 Unified | 1280 KiB (1.25 MiB) | 10-way, 2048 sets, 64 B line | 2 virtual siblings (e.g., `0-1`) | 10 / 12.5 MiB |
| `index3` | L3 Unified | 24576 KiB (24 MiB) | 12-way, 32768 sets, 64 B line | All vCPUs (`0-19`) | 1 / 24 MiB |

Hyper-V synthesizes a uniform 1.25 MiB L2 per virtual core pair (`10 × 1.25 MiB = 12.5 MiB`) rather than exposing the asymmetric physical P-core L2 and 4-core E-cluster L2.
The 24 MiB L3 size and 64-byte cache line size match the physical Intel Smart Cache.

---

## 3. SIMD and ISA Feature Flags

From `/proc/cpuinfo` and `lscpu`, all 20 vCPUs expose identical ISA flags.

### Present Flags Relevant to `Q8_0` and `Q4_K_M` Inference

- **`avx2`**: 256-bit integer SIMD (`vpmaddubsw`, `vpmaddwd`, `vpabsb`, `vpsignb`, `vpshufb`, `vpaddd`).
- **`fma`**: 256-bit FP32 fused multiply-add (`vfmadd231ps`, 8 FP32 FMAs per instruction).
- **`avx_vnni`**: VEX-encoded 256-bit `vpdpbusd ymm, ymm, ymm` (unsigned byte × signed byte → 32-bit int accumulate). Both Raptor Cove P-cores and Gracemont E-cores support AVX-VNNI natively, so Hyper-V exposes it safely to all vCPUs.
- **`f16c`**: Hardware FP16-to-FP32 conversion (`vcvtph2ps`) for `Q8_0` (`d`) and `Q4_K_M` (`d`, `dmin`) block scales.
- **`gfni`**: Galois Field instructions (`vgf2p8affineqb`), available for bit-level unpacking if needed.
- **Scalar & memory helpers**: `bmi1`, `bmi2`, `popcnt`, `movbe`, `clflushopt`, `clwb`, `erms`, `fsrm`, `rdtscp`, `rdpid`.

### Absent Flags

- **No AVX-512**: `avx512f`, `avx512bw`, `avx512vl`, `avx512_vnni`, and `avx512_bf16` are all absent. Intel disabled AVX-512 on Raptor Lake consumer silicon because Gracemont E-cores lack 512-bit execution units.
- **No `avx_vnni_int8`**: Signed×signed byte dot product (`vpdpbssd`) is absent. `Q8_0 × Q8_0` kernels must handle the signed×signed to unsigned×signed conversion explicitly.

---

## 4. `vpdpbusd` (AVX-VNNI) vs. `vpmaddubsw`+`vpmaddwd` (AVX2) Against DDR5-4800

### Q8_0 Block Arithmetic

A `Q8_0` block stores 32 `int8` weights plus one 2-byte `fp16` scale `d`, totaling **34 bytes per 32 weights** (`1.0625 B/weight`).
Both weights and quantized activations are signed `int8` in `[-127, 127]`.
Because both `vpdpbusd` and `vpmaddubsw` multiply unsigned bytes by signed bytes (`u8 × i8`), `llama.cpp` (`ggml/src/ggml-cpu/arch/x86/quants.c`) transforms signed pairs with `vpabsb` and `vpsignb` (or pre-shifts activations by `+128` with a precomputed row-sum correction).

### Per-Core Microarchitectural Throughput (Golden Cove / Raptor Cove P-Core)

Data from Intel Optimization Reference Manual and `uops.info` for 256-bit `YMM` instructions:

| Instruction | Uops | Latency (cycles) | Reciprocal Throughput (cycles) | Work per Instruction |
| :--- | :--- | :--- | :--- | :--- |
| `vpdpbusd ymm, ymm, ymm` (AVX-VNNI) | 1 | 4 | 1.00 | 32 `u8×i8` MACs → 8 `int32` acc |
| `vpmaddubsw ymm, ymm, ymm` (AVX2) | 1 | 5 | 0.50 | 32 `u8×i8` MACs → 16 `int16` sat |
| `vpmaddwd ymm, ymm, ymm` (AVX2) | 1 | 5 | 0.50 | 16 `int16` pairwise sum → 8 `int32` |
| `vfmadd231ps ymm, ymm, ymm` (FMA) | 1 | 4 | 0.50 | 8 FP32 FMAs (16 FLOPs) |

- **AVX-VNNI inner loop**: 1 `vpdpbusd` per cycle yields **32 MACs/cycle** (64 INT8 ops/cycle) per P-core. At 4.0 GHz sustained clock, 1 P-core delivers **128 GMAC/s**, and 6 P-cores deliver **~768 GMAC/s** (1.54 TOPS).
- **AVX2 inner loop**: `vpmaddubsw` and `vpmaddwd` share the two vector multiply ports (0.50 rec. throughput each). Paired together, they also peak at **1 pair/cycle = 32 MACs/cycle**, but require twice the multiply-add uops, a constant-ones `ymm` register, a 10-cycle chained latency, and carry 16-bit saturation risk if any input reaches `-128`.

### Roofline Against Dual-Channel DDR5-4800

- **Theoretical DDR5-4800 peak**: `4800 MT/s × 8 B × 2 channels = 76.8 GB/s`.
- **Practical sustained read bandwidth**: **~60 GB/s** (typical mobile Raptor Lake-HX range: 55–65 GB/s).
- **Batch-1 `Q8_0` matvec bandwidth ceiling**: `60 GB/s / 1.0625 B/MAC = 56.5 GMAC/s` (~113 GOPS).
- **Batch-1 arithmetic intensity**: `2 ops / 1.0625 B = 1.88 ops/B` (vs. 6-P-core ridge point of `1536 GOPS / 60 GB/s = 25.6 ops/B`).

**Roofline verdict**: Batch-1 decode is **>13× memory-bandwidth-bound** on 6 P-cores.
Even a single P-core (`128 GMAC/s`) outruns the entire DDR5 bus (`56.5 GMAC/s`).
Therefore, AVX-VNNI `vpdpbusd` will **not** yield a large batch-1 decode speedup over well-written AVX2 once DDR5 is saturated.

**Why the Host Binary should still target `vpdpbusd`**:

1. **Smaller hand-emitted machine code**: Under the **Zero-Toolchain Rule**, `vpdpbusd` (`VEX.256.66.0F38.W0 50 /r`) replaces `vpmaddubsw` + `vpmaddwd` + `vpaddd` + a constant-ones register load.
2. **More free YMM registers**: Freeing the constant-ones and intermediate `int16` registers allows 4-row or 8-row output blocking per inner loop, amortizing activation loads and `vcvtph2ps` scale conversions.
3. **Zero `int16` saturation hazard**: `vpdpbusd` accumulates directly in 32-bit integers.
4. **Faster prefill (GEMM)**: Once prompt batch size reaches `B >= 14–16`, arithmetic intensity crosses the 25.6 ops/B ridge point and lower uop count directly improves prefill speed.

---

## 5. Threading, Affinity, and `Qwen3-0.6B` Cache Residency

### Thread Count and `sched_setaffinity` Under WSL2

- **Guest `sched_setaffinity` cannot target P-cores**: Because Hyper-V masks hybrid topology and schedules vCPUs on the Windows host, pinning a Linux thread to `cpu0` does not guarantee physical P-core execution.
- **Useful guest-side affinity**: Pinning worker `k` to even vCPU ID `2*k` (`0, 2, 4, ...`) avoids pairing two compute threads on the same virtual SMT core inside the guest scheduler.
- **Recommended thread count**: Default to **6–8 threads** for CPU-only decode and sweep `N ∈ {4, 6, 8, 10, 12, 14}` against the **Benchmark Baseline**. Using all 20 threads oversubscribes the 14 physical cores, causes SMT contention on the 6 P-cores, and inflates synchronization barrier cost without adding DDR5 bandwidth.
- **Host-side P-core control (optional)**: Deterministic P-core isolation requires host Windows configuration (setting `processors=6` or `processors=12` in `%UserProfile%\.wslconfig`, or setting processor affinity on `vmmemWSL` via PowerShell).

### `Qwen3-0.6B` Residency in 24 MiB L3 vs. DDR5-4800

`Qwen3-0.6B` has ~596M total parameters (~440M non-embedding, ~156M tied embedding/`lm_head`), 28 layers, and `d_model = 1024`:

- **Q8_0 GGUF size**: ~**639 MB** (~470 MB across 28 layers ≈ 16.8 MB/layer, plus ~166 MB `lm_head`).
- **Q4_K_M GGUF size**: ~**397–484 MB** (~10–12 MB/layer).
- **L3 residency verdict**: The full model is **16×–27× larger than the 24 MiB L3 cache**. Every decode step evicts earlier layers before the next token starts, so **zero inter-token weight reuse occurs in L3**.
- **Theoretical DDR5-4800 decode ceilings (at 60 GB/s)**:
  - `Q8_0` (~636 MB read/token): **~94 tok/s** ceiling (~65–80 tok/s realistic).
  - `Q4_K_M` (~400–484 MB read/token): **~124–150 tok/s** ceiling (~85–115 tok/s realistic).
- **What stays cache-resident**:
  - **Activations**: A single `d_model = 1024` vector is 4 KiB in FP32 (1.06 KiB in Q8_0) and stays in **48 KiB L1d**.
  - **KV cache**: For `Qwen3-0.6B` (28 layers, 8 KV heads, `head_dim = 128`), FP16 KV cache uses ~112 KiB/token, fitting ~200 tokens inside the 24 MiB L3 (~400 tokens with Q8_0 KV).
  - **Single-layer weights during prefill**: One layer (~10–17 MB) fits in 24 MiB L3, enabling strong L3 reuse across prompt tokens during batched prefill.

---

## Sources

1. Local machine inspection on `Linux 6.18.58.1-microsoft-standard-WSL2`: `lscpu`, `/proc/cpuinfo`, `/proc/meminfo`, `/sys/devices/system/cpu/cpu*/topology/*`, `/sys/devices/system/cpu/cpu*/cache/index*/*`.
2. Intel ARK — *Intel Core i7-13650HX Processor Specifications* (14 cores: 6P+8E, 20 threads, 4.90 GHz P-core / 3.60 GHz E-core Turbo, 24 MB Intel Smart Cache).
3. Intel 64 and IA-32 Architectures Optimization Reference Manual & `uops.info` — Golden Cove / Raptor Cove latency and throughput tables for `VPDPBUSD`, `VPMADDUBSW`, `VPMADDWD`, and `VFMADD231PS`.
4. `ggml-org/llama.cpp` — `ggml/src/ggml-cpu/arch/x86/quants.c` (`ggml_vec_dot_q8_0_q8_0` AVX2 and AVX-VNNI implementations).
5. Qwen3-0.6B official model architecture and GGUF quantization metadata (Hugging Face: 596M params, 28 layers, `d_model = 1024`, ~639 MB `Q8_0`, ~397–484 MB `Q4_K_M`).
