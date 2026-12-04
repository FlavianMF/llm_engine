Type: grilling
Status: resolved
Assignee: agent
Blocked by: 01, 03

# Decide ELF64 binary layout and zero-toolchain authoring format

## Question

Given the `machine-code-llm-battle` ELF64 patterns ([Study machine-code-llm-battle ELF64 and AVX2 patterns](./01-research-machine-code-llm-battle-reference.md)) and WSL2 `libcuda.so` ABI requirements ([Verify libcuda.so ABI and Blackwell PTX/SASS loading on WSL2](./03-research-blackwell-rtx5050-wsl2-libcuda-abi.md)), should we author pure raw hex (`engine.hex`) or a zero-dependency Python byte-emitter, and how should the ELF64 headers support static Stage 1 execution alongside dynamic `libcuda.so` loading in Stage 2?

## Answer

Locked ELF64 binary layout and zero-toolchain authoring format:

- **Authoring format (zero-dependency Python byte-emitter)**:
  - Author the **Host Binary** via a pure Python stdlib (`struct`/`bytearray`) byte-emitter that encodes x86-64 and VEX/AVX2 instructions directly, resolves forward/backward branch labels and RIP-relative offsets automatically, and emits both the executable ELF64 binary and a reproducible `engine.hex` dump.
  - Zero compilers, assemblers, linkers, or third-party packages participate in the build (strict **Zero-Toolchain Rule** compliance).
- **Two-mode ELF64 emission (static Stage 1, dynamic Stage 2)**:
  - **Stage 1 (CPU-only)**: Emit a minimal static ELF64 (`ET_EXEC`, `e_entry` in RX segment, zero `ld.so` dependency, pure Linux syscalls).
  - **Stage 2 (GPU / Hybrid)**: Enable a dynamic ELF64 mode flag in the same emitter that adds `PT_INTERP` (`/lib64/ld-linux-x86-64.so.2`), `PT_DYNAMIC`, `.dynsym`/`.dynstr`/`.hash`/`.rela.dyn`, and GOT slots.
- **Stage 2 `libcuda.so.1` binding (`DT_NEEDED` + `R_X86_64_GLOB_DAT`)**:
  - Bind CUDA Driver API functions directly via `DT_NEEDED: libcuda.so.1` and ~12 `R_X86_64_GLOB_DAT` GOT slots resolved by `ld-linux-x86-64.so.2` at startup.
  - Requires no `libc.so.6` and no `DT_VERNEED` symbol-versioning tables because all target `libcuda.so.1` symbols are unversioned.
  - Maintain 16-byte `RSP` alignment before every indirect GOT `call` to `libcuda.so.1` (System V AMD64 ABI).
- **W^X two-segment `PT_LOAD` layout**:
  - Segment 1 (`PF_R | PF_X`, base `0x400000`): ELF headers, machine code, read-only lookup tables, and embedded UTF-8 PTX strings (Stage 2).
  - Segment 2 (`PF_R | PF_W`, next 4 KiB page): GOT (Stage 2), 64 B-aligned atomic thread-pool/barrier state, and small config/argv slots.
  - Large runtime buffers (GGUF weights, KV cache, per-thread scratch arenas) come from runtime `mmap` + `MADV_HUGEPAGE`, not static BSS.
