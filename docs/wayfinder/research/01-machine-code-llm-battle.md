# Reference Study: `alesha-pro/machine-code-llm-battle` and `alesha-pro/llm.asm`

## Overview

`alesha-pro/machine-code-llm-battle` benchmarks standalone `Qwen3-0.6B` (`Q8_0`) CPU inference engines written directly in raw x86-64 machine code (`engine.hex`).
The contestants (Claude Opus 5.5 and Gemini 4 Neon) wrote every byte manually without compilers, assemblers, or linkers.
Its companion repository, `alesha-pro/llm.asm`, implements `Qwen3-0.6B` (`Q8_0`) inference, a bare-metal OS, and a Mini-GPT trainer in pure x86-64 NASM assembly.

Primary sources:

- `https://github.com/alesha-pro/machine-code-llm-battle`
- `https://github.com/alesha-pro/llm.asm`
- Linux x86-64 System V ABI and ELF64 specification (`Elf64_Ehdr`, `Elf64_Phdr`, `PT_LOAD`)
- Linux kernel x86-64 syscall ABI (`mmap`, `madvise`, `clone`, `futex`, `sched_setaffinity`)
- Intel 64 and IA-32 Architectures Software Developer Manual (AVX2 `vpmaddwd`, `vpmaddubsw`, F16C `vcvtph2ps`, `prefetcht0`, `prefetchnta`)

## 1. ELF64 Layout and Raw Hex Execution

Both engines ship as self-contained static Linux ELF64 binaries encoded as hex text in `engine.hex`.
The rules forbid `gcc`, `nasm`, `gas`, and `ld`.
Each model emits raw bytes for the entire executable image:

- `Elf64_Ehdr` (64 bytes): magic `\x7fELF`, 64-bit little-endian class, `ET_EXEC` type, `EM_X86_64` machine, and the entry virtual address `e_entry`.
- `Elf64_Phdr` entries (56 bytes each): one or more `PT_LOAD` program headers mapping the file image (code, constants, and BSS scratch space) into virtual memory with `PF_R | PF_X` or `PF_R | PF_W | PF_X` flags.
- Machine code payload: raw x86-64 opcodes, VEX prefixes, ModR/M bytes, SIB bytes, and manually resolved relative jump offsets.

A Python harness converts `engine.hex` into a binary file, marks it executable, and runs it directly on Linux.
Reported static binary sizes from the battle:

- Claude Opus 5.5: 7,331 bytes.
- Gemini 4 Neon: 10,752 bytes.
- `alesha-pro/llm.asm` (NASM static Linux ELF64 reference): ~12–14 KB.

Note on source visibility: exact byte-level `PT_LOAD` offsets and section splits inside each `engine.hex` require inspecting the files in a local clone of `alesha-pro/machine-code-llm-battle`.

## 2. Q8_0 Matvec, Q15 AVX2 Kernels, Prefetching, and Memory Layout

Both repositories target `Qwen3-0.6B` quantized in `Q8_0` (~614 MiB weight footprint).
In `Q8_0`, weights sit in 32-element blocks with a shared FP16 block scale (`vcvtph2ps` unpacks FP16 scales to FP32).
`alesha-pro/llm.asm` also defines a custom `.asmbin` v2 layout with contiguous head-major KV cache and `FAST_Q8=1` INT8xINT8 AVX2+F16C kernels using `vpmaddubsw` and `vpmaddwd`.

The two `machine-code-llm-battle` engines took distinct kernel and memory paths:

- **Claude Opus 5.5 (FP32 activations):** kept activations in `f32`, used transparent hugepages (`madvise` with `MADV_HUGEPAGE`), and pinned worker threads to CCX domains.
- **Gemini 4 Neon (per-block Q15 `int16` AVX2 kernel):** an initial `int8` activation pass missed one token by a narrow logit margin. Gemini switched activations to per-block Q15 (`int16`) fixed-point and computed dot products with AVX2 `vpmaddwd` (packed 16-bit signed multiply-accumulate into 32-bit lanes). This preserved token-exact greedy parity while staying integer-bound in the inner loop.
- **L3 cache pinning via hybrid prefetching:** Gemini pinned 15 transformer weight layers (239.2 MiB) inside the AMD EPYC 7642's 256 MiB victim L3 cache. It issued `prefetcht0` for the resident layers to keep them hot in all cache levels and `prefetchnta` (non-temporal streaming hint) for the remaining layers so they did not evict the pinned L3 set.
- **Hugepages:** both Linux binaries and `llm.asm` rely on 2 MiB huge pages (via `MADV_HUGEPAGE` on Linux or direct 2 MiB page tables in `llm.asm`'s bare-metal OS) to cut TLB misses during weight streaming.

## 3. Raw Linux Syscall Multi-Threading Primitives

With zero `libc` and zero `pthreads`, the binaries invoke Linux x86-64 syscalls directly via the `syscall` instruction (System V AMD64 syscall registers: `rax` number, `rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9`).

Key primitives across `llm.asm` and `machine-code-llm-battle`:

- **Memory mapping (`mmap` / `madvise`):** map the model file and anonymous scratch/KV-cache arenas, then request transparent hugepages with `MADV_HUGEPAGE`.
- **Thread creation (`clone`):** spawn worker threads that share the address space (`CLONE_VM | CLONE_THREAD | CLONE_SIGHAND | CLONE_FS | CLONE_FILES`), each with its own stack allocated via `mmap`.
- **Topology-aware affinity (`sched_setaffinity`):** pin threads to physical cores within AMD EPYC CCX domains. Gemini 4 Neon additionally mapped around offline CPU cores in the CCX topology.
- **Synchronization (`futex` and atomic spin-barriers):** coordinate per-GEMV work slices across workers. Low-latency decode loops use atomic spin-barriers (`lock xadd` / `pause` loops) to avoid kernel wakeup latency between adjacent projections, falling back to `futex` wait/wake only when idle.

Note on source visibility: exact `clone` flag bitmasks and spin-vs-`futex` thresholds inside `engine.hex` require disassembling the binaries from the repository.

## 4. Benchmark Methodology and Reported Performance

The Python harness in `alesha-pro/machine-code-llm-battle` tests raw `engine.hex` binaries on Linux against `llama.cpp` on `Qwen3-0.6B` (`Q8_0`).

Verified benchmark setup and rules:

- **Target hardware:** AMD EPYC 7642 server (48 cores, 256 MiB L3 cache).
- **Correctness gate:** the harness verifies token-exact greedy output against a reference run before accepting speed numbers.
- **Toolchain rule:** no compiler, assembler, or linker may touch the engine source. Models author `engine.hex` in isolated sandboxes.
- **Authoring time:** Claude Opus 5.5 finished in ~65 minutes. Gemini 4 Neon finished in ~103 minutes.

Reported decode throughput (`Qwen3-0.6B`, `Q8_0`, AMD EPYC 7642):

| Engine | Binary Size | 1-Thread Decode | Peak / Multi-Thread Decode | vs `llama.cpp` |
| --- | --- | --- | --- | --- |
| `llama.cpp` baseline | — | — | 103.82 tok/s | baseline |
| Claude Opus 5.5 (`engine.hex`) | 7,331 B | 21.44 tok/s | 125.13 tok/s | +10.4% to +28.9% |
| Gemini 4 Neon (`engine.hex`) | 10,752 B | 22.27 tok/s | 188.35 tok/s mean (188.93 tok/s peak at 32t) | +81.4% |

In `alesha-pro/llm.asm`, the hand-written NASM `FAST_Q8=1` and bare-metal OS builds also surpass `llama.cpp` (reported ~54% faster decode at targeted thread counts, scaling past 100–120+ tok/s on AMD EPYC).

## Actionable Takeaways for `llm_engine`

1. Keep the ELF64 binary minimal (1–2 `PT_LOAD` segments, direct `syscall` I/O and `mmap`) to avoid libc overhead.
2. Prefer per-block Q15 (`int16`) activations with AVX2 `vpmaddwd` if `int8` (`vpmaddubsw`) causes greedy logit drift on `Qwen3-0.6B` `Q8_0`.
3. Request `MADV_HUGEPAGE` on mapped weight regions to eliminate 4 KiB TLB thrashing.
4. Combine `prefetcht0` for an L3-resident weight subset with `prefetchnta` for streaming layers sized to the host CPU's L3 capacity.
5. Spawn persistent workers with raw `clone`, pin them to online physical cores per CCX via `sched_setaffinity`, and synchronize GEMV slices with atomic spin-barriers.
