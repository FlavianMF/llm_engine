Type: research
Status: resolved

# Study machine-code-llm-battle ELF64 and AVX2 patterns

## Question

What concrete ELF64 layout techniques, Q8_0 dot-product kernels (including Q15 int16 AVX2 and prefetching), Linux syscall threading primitives (`clone`/`futex`), and benchmark harness rules does `alesha-pro/machine-code-llm-battle` (and `llm.asm`) use to beat `llama.cpp` on `Qwen3-0.6B`?

## Answer

See the full research report in [01-machine-code-llm-battle.md](../research/01-machine-code-llm-battle.md).

Key findings:

- **ELF64 & raw hex:** models emit static ELF64 images (`Elf64_Ehdr` + `PT_LOAD` program headers + raw x86-64/VEX bytes) into `engine.hex` with zero toolchain (7,331 B for Claude Opus 5.5, 10,752 B for Gemini 4 Neon, ~12–14 KB for `llm.asm`). A Python harness converts hex to an executable binary and enforces token-exact greedy verification.
- **Q8_0 & Q15 AVX2 kernels:** `llm.asm` uses `vpmaddubsw`/`vpmaddwd` with FP16 block scales (`vcvtph2ps`). In `machine-code-llm-battle`, Claude kept `f32` activations, while Gemini built a per-block Q15 (`int16`) AVX2 `vpmaddwd` kernel to fix an `int8` logit miss without losing integer throughput.
- **Cache & memory:** both use 2 MiB transparent hugepages (`MADV_HUGEPAGE`). Gemini pinned 15 weight layers (239.2 MiB) into the EPYC 7642's 256 MiB L3 cache via `prefetcht0` and streamed remaining layers with `prefetchnta`.
- **Raw syscall threading:** engines use direct Linux syscalls (`mmap`, `madvise`, `clone`, `sched_setaffinity`, and atomic spin-barriers / `futex`) with CCX-aware core pinning that avoids offline CPUs.
- **Benchmarks (`Qwen3-0.6B` `Q8_0`, AMD EPYC 7642):** `llama.cpp` reached 103.82 tok/s. Claude hit 21.44–125.13 tok/s (+10.4% to +28.9%). Gemini hit 22.27–188.35 tok/s mean and 188.93 tok/s peak at 32 threads (+81.4%).
