# Raw Machine Code Local LLM Engine

Zero-toolchain raw x86-64 + PTX ISA 9.0 LLM inference engine emitted directly as W^X ELF64 binaries from zero-dependency Python stdlib scripts.

## Rules & Invariants

- **Zero-Toolchain**: Never invokes `gcc`, `clang`, `nasm`, `gas`, `ld`, `nvcc`, or `ptxas`.
- **W^X ELF64**: `build/engine` is a static ELF64 binary (zero shared libs). `build/engine_gpu` and `build/engine_hybrid` are dynamic ELF64 binaries linked only to `DT_NEEDED: libcuda.so.1` (zero `libc.so.6`, zero `DT_VERNEED`).
- **Hard VRAM Guard**: Enforces `peak_vram <= 7639 MiB` (`<= free_vram - 512 MiB` via `cuMemGetInfo_v2`, zero silent PCIe sysmem fallback) on an 8151 MiB RTX 5050 Laptop GPU.
- **Exact Greedy-Decode Parity**: Bit-identical greedy output against `llama-cli` on golden prompts across all tiers.

## Build

```bash
python3 src/emit_stage1.py                   # build/engine        (Stage 1: pure CPU AVX2)
python3 src/emit_stage2.py                   # build/engine_gpu    (Stage 2A: VRAM-resident GPU)
python3 src/emit_stage2.py --tier hybrid     # build/engine_hybrid (Stage 3: Hybrid Split MoE)
```

## Unified 3-Tier Benchmark Results (Lenovo LOQ — i7-13650HX + RTX 5050 8 GB)

| Tier | Binary | Model | Parity | Peak VRAM | Prefill (`pp`) | Decode (`tg`) | Speedup vs. `llama.cpp` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 1 (`cpu`) | `build/engine` | `Qwen3-0.6B-Q8_0` | PASS (2/2) | `0 MiB` | `19.38–33.28 tok/s` | `39.91 tok/s` avg | `1.08x` |
| Stage 2A (`gpu`) | `build/engine_gpu` | `Qwen3-0.6B-Q8_0` | PASS (2/2) | `1142 MiB` | `396.55–415.97 tok/s` | `291.02 tok/s` avg | `1.21x` |
| Stage 3 (`hybrid`) | `build/engine_hybrid` | `Qwen3.6-35B-A3B-UD-IQ4_XS` | PASS (2/2) | `5884 MiB` | `19.97 tok/s` (`1.14–1.27 s`) | `16.71 tok/s` avg (`16.79` peak) | `3.80x` decode, `9.51x` prefill |

## Verify

```bash
python3 bench/prototype_harness.py --mode engine --engine build/engine --tier cpu --model-profile qwen3-0.6b --threads 10
python3 bench/prototype_harness.py --mode engine --engine build/engine_gpu --tier gpu --model-profile qwen3-0.6b --threads 8
python3 bench/prototype_harness.py --mode engine --engine build/engine_hybrid --tier hybrid --model-profile qwen36-moe --threads 10 --ctx 4096
```

## Sampling & Interactive Chat (`build/engine_hybrid`)

- `--greedy` or `--temp 0`: Exact GPU argmax.
- `--temp <f32> --top-p <f32> --seed <u64>`: Temperature + top-p nucleus sampling.
- `--chat`: Interactive multi-turn chat loop with KV cache and GDN state reuse (`/exit` or `/quit` to exit).

