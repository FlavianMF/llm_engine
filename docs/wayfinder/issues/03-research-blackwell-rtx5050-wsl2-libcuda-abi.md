Type: research
Status: resolved

# Verify libcuda.so ABI and Blackwell PTX/SASS loading on WSL2

## Question

How can a zero-compiler ELF64 x86-64 binary on WSL2 load `libcuda.so` (dynamic ELF `DT_NEEDED` versus `dlopen` via `ld-linux-x86-64.so.2`) and invoke CUDA Driver API functions (`cuInit`, `cuCtxCreate`, `cuModuleLoadData`, `cuLaunchKernel`) on the RTX 5050 (CUDA 13.4, Blackwell), and what PTX ISA version or cubin/SASS format does the installed driver accept?

## Answer

- **WSL2 `libcuda.so` & symbols**: `/usr/lib/wsl/lib/libcuda.so.1` (`SONAME: libcuda.so.1`, already in `ldconfig` cache) is NVIDIA's 188 KB WSL2 loader stub dispatching via `/dev/dxg` to the 27 MB CUDA 13.4 (`13040`) user-mode driver. It exports all needed Driver API functions as **unversioned** symbols (`cuInit`, `cuDeviceGet`, `cuCtxCreate_v2`/`_v3`/`_v4`, `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuModuleLoadData`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuCtxSynchronize`).
- **Zero-compiler ELF64 loading**: A static ELF64 cannot call `libcuda.so.1`. Emit `PT_INTERP` (`/lib64/ld-linux-x86-64.so.2`) + `PT_DYNAMIC` with either direct `DT_NEEDED: libcuda.so.1` + `R_X86_64_GLOB_DAT` GOT slots (no `DT_VERNEED` needed, smallest code) or `DT_NEEDED: libc.so.6` + `dlopen`/`dlsym` (2 relocations, enables CPU fallback). Keep `RSP` 16-byte aligned before every `call`.
- **Blackwell RTX 5050 PTX vs. SASS**: The GPU is `NVIDIA GeForce RTX 5050 Laptop GPU` (`sm_120`, 20 SMs, 8151 MiB VRAM). The driver's embedded JIT accepts PTX ISA **8.7 through 9.4** for `.target sm_120` (plus `sm_120a`/`sm_120f`; `8.6` and lower fail with `rc=218`, `9.5+` fail with `rc=222`), verified end-to-end with a live kernel launch. Emit UTF-8 PTX text to `cuModuleLoadData`; raw Blackwell cubin/SASS is undocumented and infeasible without `ptxas`.

Full findings: [03-blackwell-wsl2-libcuda-abi.md](../research/03-blackwell-wsl2-libcuda-abi.md).
