Labels: wayfinder:map

# Raw Machine Code Local LLM Engine

## Destination

Produce a locked technical specification (`docs/spec.md`), domain glossary (`GLOSSARY.md`), and benchmark protocol ready to build a compiler-free local Qwen3 inference engine that beats `llama.cpp` on the user's Lenovo LOQ (`83UX` on WSL2: Intel i7-13650HX, DDR5-4800, NVIDIA RTX 5050 8 GB GDDR7).

## Notes

- **Domain**: Low-level systems programming, raw x86-64 ELF64 machine code, Raptor Lake AVX2/AVX-VNNI vectorization, WSL2 CUDA Driver API (`libcuda.so`), Blackwell PTX/SASS kernels, and GGUF LLM inference.
- **Tracker**: Local Markdown tracker stored under `docs/wayfinder/` (`map.md` and `issues/NN-<slug>.md`).
- **Skills to consult**: `grilling`, `domain-modeling`, `research`, `prototype`.
- **Standing constraints**:
  - **Zero-Toolchain Rule**: Never use `gcc`, `clang`, `nasm`, `gas`, `ld`, or `nvcc` to build the engine. Emit raw ELF64 x86-64 bytes and hand-authored GPU kernels directly.
  - **Two-stage progression**: Prove Stage 1 on `Qwen3-0.6B` (`Q8_0`) pure CPU+DDR5 first, then extend to Stage 2 on RTX 5050 GPU and Hybrid CPU+GPU Split.
  - **Hardware power and memory rules** (from Obsidian vault):
    - Use Windows Balanced power plan + Lenovo Performance thermal mode (`45–53 W` GPU TGP). Never lock GDDR7 clocks (`nvidia-smi -lmc` degrades SM clocks).
    - Prevent NVIDIA sysmem fallback (CPU DDR5 decode at ~60 GB/s beats GPU PCIe sysmem at ~13–25 GB/s by 2–4×).
    - Keep `GLOSSARY.md` updated inline as terms crystallize.
- **Reference project**: `https://github.com/alesha-pro/machine-code-llm-battle`

## Decisions so far

<!-- the index: one line per closed ticket, enough to judge relevance, then zoom the link for the detail the ticket holds -->

- [Study machine-code-llm-battle ELF64 and AVX2 patterns](./issues/01-research-machine-code-llm-battle-reference.md): Static ELF64 + raw syscalls (`mmap`/`MADV_HUGEPAGE`, `clone`, `sched_setaffinity`, spin-barriers/`futex`), Q15 `int16` AVX2 `vpmaddwd` kernels, and hybrid `prefetcht0`/`prefetchnta` L3 pinning reached 188.93 tok/s (+81.4% over `llama.cpp`) on `Qwen3-0.6B` `Q8_0`.
- [Profile i7-13650HX Raptor Lake topology and ISA under WSL2](./issues/02-research-raptor-lake-hybrid-topology-and-isa.md): WSL2 flattens the i7-13650HX into 10 virtual SMT pairs (`cpu0`–`cpu19`) with no guest P/E visibility, 24 MiB shared L3, and `avx2`+`fma`+`avx_vnni`+`f16c` (no AVX-512); batch-1 `Qwen3-0.6B` decode is >13× DDR5-4800 bandwidth-bound (~60 GB/s), favoring `vpdpbusd` and 6–8 threads on even vCPUs.
- [Verify libcuda.so ABI and Blackwell PTX/SASS loading on WSL2](./issues/03-research-blackwell-rtx5050-wsl2-libcuda-abi.md): Dynamic ELF64 (`PT_INTERP` + `PT_DYNAMIC` `DT_NEEDED: libcuda.so.1` or `dlopen`) invokes CUDA Driver API symbols and loads UTF-8 PTX ISA 8.7–9.4 (`.target sm_120`, verified live on RTX 5050 CUDA 13.4) instead of undocumented Blackwell SASS.
- [Provision local llama.cpp baseline and Qwen3-0.6B Q8_0 GGUF](./issues/04-task-provision-llama-cpp-baseline-and-qwen3-gguf.md): Verified local `llama.cpp` (`b1-ac8e169`), downloaded `models/Qwen3-0.6B-Q8_0.gguf` (604.15 MiB), and recorded pure-CPU (`-dev none -ngl 0`) peak `37.02 tok/s` (`tg128` at 10t), RTX 5050 `241.15 tok/s`, and two greedy-decode reference outputs.
- [Decide Stage 1 CPU kernel and threading architecture](./issues/05-grilling-stage1-cpu-kernel-and-threading-architecture.md): Locked Stage 1 to an AVX2 Q15 `vpmaddwd` 4-row matvec kernel, 8 default workers (`-t N` override) pinned to even vCPUs, `MADV_HUGEPAGE` + `prefetchnta` weight streaming, and persistent `clone` workers with an adaptive spin-then-`futex` barrier.
- [Decide ELF64 binary layout and zero-toolchain authoring format](./issues/06-grilling-elf64-layout-and-zero-toolchain-format.md): Locked authoring to a zero-dependency Python stdlib byte-emitter (also exporting `engine.hex`), W^X two-segment (`RX` + `RW`) ELF64 layout, static ELF64 for Stage 1, and dynamic `PT_INTERP`/`PT_DYNAMIC` (`DT_NEEDED: libcuda.so.1` + `R_X86_64_GLOB_DAT` GOT slots, `libc`-free) for Stage 2.
- [Decide Stage 2 target model and RTX 5050 kernel strategy](./issues/07-grilling-stage2-model-and-gpu-kernel-strategy.md): Locked Stage 2 to hand-authored UTF-8 PTX ISA 9.0 (`.target sm_120`) via `cuModuleLoadData`, phased rollout (Stage 2A VRAM-resident `Qwen3-8B` `Q4_K_M` after `Qwen3-0.6B` `Q8_0` GPU bring-up; Stage 2B Hybrid Split MoE), `Q8_0`/`Q4_K`/`Q6_K` kernels, and a hard `cuMemGetInfo_v2` VRAM guard with 512 MiB headroom.
- [Prototype greedy-decode parity and LOQ benchmark harness](./issues/08-prototype-benchmark-and-parity-harness.md): Validated zero-dependency Python harness ([prototype_harness.py](../../bench/prototype_harness.py)) and locked Host Binary CLI (`-m -p -n -t --greedy`), raw `stdout` text, `stderr` `METRICS` schema, Zero-Toolchain binary scan, golden greedy parity, and 200 ms `nvidia-smi` LOQ invariants (`peak_vram <= 7639 MiB`).
- [Decide GGUF parser, BPE tokenizer, and KV cache layout](./issues/09-grilling-gguf-tokenizer-and-kv-cache-layout.md): Locked a zero-copy Qwen3 GGUF v3 `mmap` parser (`F32`/`Q8_0`/`Q4_K`/`Q6_K`, QK-Norm, tied embeddings), in-binary UTF-8 decode + hash-table BPE encode (with `--tokens` bring-up bypass), FP16 KV cache in `[layer][k_or_v][kv_head][pos][head_dim]` layout, and default `-c 4096` (up to `8192` in VRAM, clamped by the VRAM guard).

## Not yet specified

- Hybrid CPU+GPU asynchronous overlap and PCIe transfer scheduling for Stage 2B MoE Hybrid Split (after Stage 2A VRAM-resident kernels are specified).

## Out of scope

- OpenAI-compatible HTTP server or web UI (`llama-server` replacement).
- Multimodal / vision (`mmproj`), LoRA adapters, and multi-request batching.
- Non-Qwen3 model architectures in v1.
- Compilers, assemblers, or linkers in the engine build pipeline.
