# Blackwell RTX 5050 WSL2 `libcuda.so` ABI and PTX/SASS Loading

This report documents primary-source findings for invoking CUDA on the local WSL2 NVIDIA GeForce RTX 5050 Laptop GPU from a zero-compiler ELF64 x86-64 binary. All local measurements ran directly against the installed WSL2 driver on 2026-12-03.

## 1. Local WSL2 `libcuda.so` Path, SONAME, and Architecture

The local WSL2 environment exposes the CUDA Driver API through NVIDIA's WSL2 loader stub and the `/dev/dxg` paravirtualized device:

- **Device node**: `/dev/dxg` (`crw-rw-rw-`, major 10, minor 258).
- **Driver stack (`nvidia-smi`)**: NVIDIA-SMI `615.78.05`, KMD `617.42`, CUDA UMD `13.4` (`cuDriverGetVersion` returns `13040`).
- **GPU**: `NVIDIA GeForce RTX 5050 Laptop GPU`, 8151 MiB VRAM, Compute Capability `12.0` (`sm_120`).
- **Hardware limits (from `cuDeviceGetAttribute`)**:
  - `MULTIPROCESSOR_COUNT`: `20`
  - `WARP_SIZE`: `32`
  - `MAX_THREADS_PER_BLOCK`: `1024`
  - `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`: `101376` bytes (~99 KiB)
- **Installed shared library**:
  - `/usr/lib/wsl/lib/libcuda.so`, `/usr/lib/wsl/lib/libcuda.so.1`, and `/usr/lib/wsl/lib/libcuda.so.1.1` are hard links (188,024 bytes, link count 4) to `/usr/lib/wsl/drivers/nvltsi.inf_amd64_5d84567099725329/libcuda_loader.so`.
  - At runtime, the loader stub dispatches through `/dev/dxg` to the 27 MB user-mode driver at `/usr/lib/wsl/drivers/nvltsi.inf_amd64_5d84567099725329/libcuda.so.1.1`.
- **ELF metadata (`readelf -d` / `readelf -V` / `ldconfig -p`)**:
  - `DT_SONAME`: `libcuda.so.1`
  - `DT_NEEDED`: `libc.so.6`, `libdl.so.2`, `libpthread.so.0`
  - `ldconfig` cache resolves `libcuda.so.1` directly to `/usr/lib/wsl/lib/libcuda.so.1`. No `LD_LIBRARY_PATH` or `DT_RUNPATH` is required, though `DT_RUNPATH=/usr/lib/wsl/lib` is a safe fallback.
  - Exported `cu*` symbols are **unversioned** (`*global*` index `1` in `.gnu.version`; no `DT_VERDEF` table).
- **Dynamic linker and glibc**:
  - Interpreter: `/lib64/ld-linux-x86-64.so.2` -> `../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2`.
  - `libc.so.6`: GNU C Library `2.39-0ubuntu8.12` (Ubuntu). Since glibc 2.34, `dlopen`, `dlsym`, `dlclose`, and `dlerror` live directly in `libc.so.6` (`@@GLIBC_2.34`, compat `@GLIBC_2.2.5`).

## 2. Exported CUDA Driver API Symbols and x86-64 SysV ABI

Every required Driver API symbol is exported directly by `/usr/lib/wsl/lib/libcuda.so.1` (`readelf -Ws`), and all calls follow the System V AMD64 calling convention (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`, then stack right-to-left; return `CUresult` in `eax`; `0` = `CUDA_SUCCESS`).

| Symbol | C Signature (CUDA Driver API) | Notes |
| --- | --- | --- |
| `cuInit` | `CUresult cuInit(unsigned int Flags)` | Pass `0`. Verified `rc=0`. |
| `cuDriverGetVersion` | `CUresult cuDriverGetVersion(int *driverVersion)` | Returns `13040` on CUDA 13.4. |
| `cuDeviceGet` | `CUresult cuDeviceGet(CUdevice *device, int ordinal)` | `CUdevice` is `int32_t`. Ordinal `0` = RTX 5050. |
| `cuCtxCreate_v2` | `CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev)` | Simplest 3-arg ABI. Verified `rc=0`. |
| `cuCtxCreate_v3` | `CUresult cuCtxCreate_v3(CUcontext *pctx, CUexecAffinityParam *params, int numParams, unsigned int flags, CUdevice dev)` | Pass `NULL, 0` for default context. Verified `rc=0`. |
| `cuCtxCreate_v4` | `CUresult cuCtxCreate_v4(CUcontext *pctx, CUctxCreateParams *ctxCreateParams, unsigned int flags, CUdevice dev)` | Current CUDA 12.5+/13.x canonical entry (`NULL` params allowed). Verified `rc=0`. |
| `cuCtxDestroy_v2` | `CUresult cuCtxDestroy_v2(CUcontext ctx)` | Destroys context. Verified `rc=0`. |
| `cuCtxSynchronize` | `CUresult cuCtxSynchronize(void)` | Blocks until context work completes. Also `cuCtxSynchronize_v2`. |
| `cuMemAlloc_v2` | `CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize)` | `CUdeviceptr` is `uint64_t`. Use `_v2` (64-bit). |
| `cuMemFree_v2` | `CUresult cuMemFree_v2(CUdeviceptr dptr)` | Frees device buffer. |
| `cuMemcpyHtoD_v2` | `CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)` | Synchronous host-to-device copy. |
| `cuMemcpyDtoH_v2` | `CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount)` | Synchronous device-to-host copy. |
| `cuModuleLoadData` | `CUresult cuModuleLoadData(CUmodule *module, const void *image)` | Accepts null-terminated PTX string or cubin bytes. |
| `cuModuleLoadDataEx` | `CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, CUjit_option *options, void **optionValues)` | Same as above, plus JIT error log capture (`option 5` = buffer, `6` = size). |
| `cuModuleUnload` | `CUresult cuModuleUnload(CUmodule hmod)` | Unloads module. |
| `cuModuleGetFunction` | `CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)` | Resolves `.visible .entry` kernel by name. |
| `cuLaunchKernel` | `CUresult cuLaunchKernel(CUfunction f, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint sharedMemBytes, CUstream hStream, void **kernelParams, void **extra)` | 11 args: first 6 in registers (`rdi..r9`), next 5 on stack (`blockZ`, `sharedMemBytes`, `hStream`, `kernelParams`, `extra`). |

**Recommendation**: Use `cuCtxCreate_v2` (3 arguments, simplest assembly) or `cuCtxCreate_v4` with `ctxCreateParams = NULL` (4 arguments, newest non-deprecated ABI). Always use the `_v2` variants for `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemcpyHtoD_v2`, and `cuMemcpyDtoH_v2` for 64-bit `CUdeviceptr` and `size_t` support.

## 3. Invoking `libcuda.so.1` from a Zero-Compiler ELF64 Binary

A purely static ELF64 binary (without `PT_INTERP`) **cannot** invoke `libcuda.so.1`. The WSL2 CUDA loader depends on `libc.so.6`, `libdl.so.2`, `libpthread.so.0`, thread-local storage (TLS), and dynamic relocations initialized by `/lib64/ld-linux-x86-64.so.2`.

A hand-crafted ELF64 binary without `gcc` or `ld` MUST include `PT_INTERP` (`/lib64/ld-linux-x86-64.so.2`), `PT_DYNAMIC`, and `PT_LOAD` segments (plus `PT_GNU_STACK` with `PF_R|PF_W`). Before jumping to `e_entry`, `ld-linux-x86-64.so.2` loads every `DT_NEEDED` shared library, initializes TLS, runs library constructors (`DT_INIT` / `DT_INIT_ARRAY`), and applies relocations. Two dynamic linking strategies work:

### Option A: Direct `DT_NEEDED: libcuda.so.1` + `R_X86_64_GLOB_DAT` (Recommended for GPU-only binary)

- Put `libcuda.so.1` in `DT_NEEDED` (and optionally `libc.so.6` if host libc functions are needed; otherwise use raw Linux syscalls for I/O and `exit_group`).
- Emit minimal `DT_STRTAB`, `DT_SYMTAB` (one `STB_GLOBAL`, `STT_FUNC`, `SHN_UNDEF` `Elf64_Sym` per `cu*` function), `DT_HASH` (trivial 1-bucket table), and `DT_RELA` with `R_X86_64_GLOB_DAT` (type `6`) entries targeting a writable GOT page.
- Because `libcuda.so.1` exports unversioned symbols, **no `DT_VERNEED` or `DT_VERSYM` tables are required**.
- Machine code calls each CUDA function directly via `call [rip + got_slot]`.
- **Pros**: Zero runtime loader boilerplate in `_start`; smallest machine-code footprint; immediate symbol resolution at load time.
- **Cons**: Binary fails to launch on machines without `libcuda.so.1`.

### Option B: `DT_NEEDED: libc.so.6` + `dlopen` / `dlsym` (Recommended if CPU fallback is needed)

- Put only `libc.so.6` in `DT_NEEDED` and emit just two `R_X86_64_GLOB_DAT` relocations: `dlopen` and `dlsym` (unversioned lookup resolves default `@@GLIBC_2.34` in glibc 2.39).
- At startup, call `dlopen("libcuda.so.1", RTLD_NOW)` (`flags = 2`), then loop `dlsym(handle, name)` over a table of `cu*` strings into a function-pointer table.
- **Pros**: Only 2 ELF relocations; enables graceful CPU fallback if no NVIDIA driver is present; supports `cuGetProcAddress_v2`.
- **Cons**: Adds a small `dlopen`/`dlsym` loop in `_start`.

### Critical ABI Requirement for Both Options

- **Stack alignment**: The System V AMD64 ABI requires `RSP % 16 == 0` immediately before every `call` instruction. Linux enters `_start` with `RSP % 16 == 0`. Preserve 16-byte alignment before calling any `libcuda.so.1` or `libc.so.6` function, or SSE `movaps` instructions inside the driver will raise `SIGSEGV`.
- **Clean exit**: Exit via `syscall` `SYS_exit_group` (231) after `cuCtxDestroy_v2`, or call `libc` `exit`.

## 4. Blackwell `sm_120` PTX ISA Support vs. Raw Cubin/SASS

Empirical probing of the installed CUDA 13.4 driver (`cuModuleLoadDataEx`) on the RTX 5050 Laptop GPU (`sm_120`) confirmed the exact PTX JIT compiler bounds:

| `.version` | `.target` | Result | Driver JIT Output |
| --- | --- | --- | --- |
| `7.0`, `8.0`, `8.5`, `8.6` | `sm_120` | `rc=218` (`CUDA_ERROR_INVALID_PTX`) | `PTX .version X.Y does not support .target sm_120` |
| **`8.7` .. `9.4`** | **`sm_120`** | **`rc=0` (OK)** | **Accepted and JIT-compiled** |
| `9.5`, `9.6`, `10.0` | `sm_120` | `rc=222` (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`) | `Unsupported .version X.Y; current version is '9.4'` |
| `8.8` | `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_100`, `sm_120`, `sm_120a` | `rc=0` (OK) | Accepted (older targets JIT-compiled to `sm_120`) |
| `9.0` | `sm_120f` | `rc=0` (OK) | Family-specific Blackwell target accepted |
| `9.0` | `sm_121`, `sm_121a` | `rc=218` | Rejected (`SM version higher than default SM version`) |

An end-to-end test using PTX `.version 8.7` / `.target sm_120` (`cuModuleLoadData` -> `cuModuleGetFunction` -> `cuMemAlloc_v2` -> `cuLaunchKernel` -> `cuCtxSynchronize` -> `cuMemcpyDtoH_v2`) executed on the RTX 5050 and returned the expected value `42`.

### Why PTX Text (Not Raw Cubin/SASS) Is the Right Target Without `nvcc`/`ptxas`

- **PTX is an official, documented text ISA**: `libcuda.so.1` embeds NVIDIA's JIT `ptxas` compiler. Passing plain UTF-8 PTX text directly to `cuModuleLoadData` requires zero external toolchain (`nvcc` or `ptxas`), compiles to native Blackwell `sm_120` SASS inside the driver, and is forward-compatible across future GPUs.
- **Recommended PTX header**: `.version 8.7` (or `8.8` / `9.0` if newer Blackwell instructions are needed) with `.target sm_120` (or `sm_120a` for architecture-specific tensor/MMA features) and `.address_size 64`.
- **Raw cubin/SASS is not feasible without `ptxas`**: NVIDIA does not publish the binary instruction encoding, scheduling control words, register-allocation metadata, or ELF `.nv.info` / `.nv.constant0` cubin ABI for Blackwell (`sm_120`) SASS. Hand-assembling raw Blackwell cubin without `ptxas` would require reverse-engineering undocumented 128-bit instruction encodings and control bits with high risk of illegal-instruction traps.

## Sources

- Local WSL2 inspection: `nvidia-smi`, `ldconfig -p`, `readelf -h/-d/-Ws/-V /usr/lib/wsl/lib/libcuda.so.1`, `/lib/x86_64-linux-gnu/libc.so.6`, and live `ctypes` execution against `libcuda.so.1` on the local RTX 5050 Laptop GPU (2026-12-03).
- NVIDIA CUDA Driver API Reference (`docs.nvidia.com/cuda/cuda-driver-api/`): `cuInit`, `cuDeviceGet`, `cuCtxCreate` (`_v2`/`_v3`/`_v4`, `CUctxCreateParams`), `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuModuleLoadData`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuCtxSynchronize`.
- NVIDIA Parallel Thread Execution (PTX) ISA Reference (`docs.nvidia.com/cuda/parallel-thread-execution/`): PTX ISA 8.7 introduction of `sm_120` / `sm_120a` consumer Blackwell targets, PTX 8.8 / 9.0 family targets (`sm_120f`).
- System V Application Binary Interface, AMD64 Architecture Processor Supplement (ELF64 `PT_INTERP`, `PT_DYNAMIC`, `R_X86_64_GLOB_DAT`, 16-byte stack alignment).
