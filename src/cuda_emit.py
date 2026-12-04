"""CUDA Driver API helpers and VRAM guard for Stage 2A (RTX 5050, libcuda.so.1 GOT)."""

from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    mem, rip,
)

# Unversioned CUDA Driver API symbols imported from libcuda.so.1 via R_X86_64_GLOB_DAT
CUDA_SYMS = [
    "cuInit",
    "cuDeviceGet",
    "cuCtxCreate_v2",
    "cuCtxDestroy_v2",
    "cuCtxSynchronize",
    "cuMemGetInfo_v2",
    "cuMemAlloc_v2",
    "cuMemFree_v2",
    "cuMemHostAlloc",
    "cuMemcpyHtoD_v2",
    "cuMemcpyDtoH_v2",
    "cuMemcpyHtoDAsync_v2",
    "cuMemcpyDtoHAsync_v2",
    "cuMemsetD8_v2",
    "cuModuleLoadData",
    "cuModuleGetFunction",
    "cuLaunchKernel",
    "cuStreamCreate",
    "cuStreamSynchronize",
    "cuStreamBeginCapture_v2",
    "cuStreamEndCapture",
    "cuGraphInstantiateWithFlags",
    "cuGraphLaunch",
]

VRAM_HEADROOM_BYTES = 512 * 1024 * 1024  # 512 MiB reserved for Windows/DWM
VRAM_HARD_CAP_BYTES = 7639 * 1024 * 1024  # <= 7639 MiB hard cap on 8151 MiB RTX 5050


def alloc_cuda_state(st):
    """Allocate RW state fields for CUDA context, stream, graphs, module, and VRAM guard."""
    st.alloc("cu_dev", 8)
    st.alloc("cu_ctx", 8)
    st.alloc("cu_mod", 8)
    st.alloc("cu_stream", 8)
    st.alloc("cu_graph_decode", 8)
    st.alloc("cu_graph_prefill", 8)
    st.alloc("vram_free_init", 8)
    st.alloc("vram_total_init", 8)
    st.alloc("vram_ceiling", 8)
    st.alloc("vram_alloc_bytes", 8)
    st.alloc("st_vram_used_mib", 8)


def emit_cuda_helpers(a: Assembler, ro):
    """Emit 16-byte-aligned CUDA Driver API wrappers and hard VRAM guard."""
    ro.add_cstr("str_cuda_err", "CUDA_ERR=")
    ro.add_cstr("str_vram_oom", "ERROR: VRAM guard exceeded (zero sysmem fallback)\n")

    # --- fn_cuda_die(rdi=err_code) ---
    a.label("fn_cuda_die")
    a.sub_r64_imm(RSP, 72)  # align + 64B buffer
    a.mov_r64_r64(R12, RDI)
    a.mov_r64_r64(RDI, RSP)
    a.lea(RSI, rip("str_cuda_err"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_r64(RSI, R12)
    a.call("fn_append_u64")
    a.mov_mem8_imm8(mem(RAX), ord("\n"))
    a.inc_r64(RAX)
    a.mov_r64_r64(RDX, RAX)
    a.sub_r64_r64(RDX, RSP)
    a.mov_r32_imm32(RDI, 2)
    a.mov_r64_r64(RSI, RSP)
    a.call("sys_write")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # --- fn_vram_oom() ---
    a.label("fn_vram_oom")
    a.sub_r64_imm(RSP, 8)
    a.mov_r32_imm32(RDI, 2)
    a.lea(RSI, rip("str_vram_oom"))
    a.mov_r32_imm32(RDX, len("ERROR: VRAM guard exceeded (zero sysmem fallback)\n"))
    a.call("sys_write")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # --- fn_cuda_update_vram_mib() ---
    # Queries cuMemGetInfo_v2 and updates st_vram_used_mib = (total - free) >> 20.
    a.label("fn_cuda_update_vram_mib")
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=free, [rsp+8]=total, RSP%16==0
    a.lea(RDI, mem(RSP, 0))
    a.lea(RSI, mem(RSP, 8))
    a.call_mem(rip("got_cuMemGetInfo_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".uvm_done")
    a.mov_r64_mem(RAX, mem(RSP, 8))  # total
    a.sub_r64_mem(RAX, mem(RSP, 0)) if hasattr(a, "sub_r64_mem") else None
    a.mov_r64_mem(RCX, mem(RSP, 0))  # free
    a.sub_r64_r64(RAX, RCX)          # used = total - free
    a.shr_r64_imm(RAX, 20)           # MiB
    a.mov_mem_r64(rip("st_vram_used_mib"), RAX)
    a.label(".uvm_done")
    a.add_r64_imm(RSP, 24)
    a.ret()

    # --- fn_cuda_init() ---
    # Calls cuInit(0), cuDeviceGet(&cu_dev, 0), cuCtxCreate_v2(&cu_ctx, 0, cu_dev),
    # cuMemGetInfo_v2(&vram_free_init, &vram_total_init), and sets hard VRAM ceiling.
    a.label("fn_cuda_init")
    a.sub_r64_imm(RSP, 8)  # RSP%16==0

    # cuInit(0)
    a.xor_r32_r32(RDI, RDI)
    a.call_mem(rip("got_cuInit"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ci_fail")

    # cuDeviceGet(&cu_dev, 0)
    a.lea(RDI, rip("cu_dev"))
    a.xor_r32_r32(RSI, RSI)
    a.call_mem(rip("got_cuDeviceGet"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ci_fail")

    # cuCtxCreate_v2(&cu_ctx, 0, cu_dev)
    a.lea(RDI, rip("cu_ctx"))
    a.xor_r32_r32(RSI, RSI)
    a.mov_r32_mem(RDX, rip("cu_dev"))
    a.call_mem(rip("got_cuCtxCreate_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ci_fail")

    # cuMemGetInfo_v2(&vram_free_init, &vram_total_init)
    a.lea(RDI, rip("vram_free_init"))
    a.lea(RSI, rip("vram_total_init"))
    a.call_mem(rip("got_cuMemGetInfo_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ci_fail")

    # Hard VRAM guard ceiling = min(free_init, total_init) - 512 MiB
    a.mov_r64_mem(RAX, rip("vram_free_init"))
    a.mov_r64_mem(RCX, rip("vram_total_init"))
    a.cmp_r64_r64(RAX, RCX)
    a.jbe(".ci_free_le")
    a.mov_r64_r64(RAX, RCX)
    a.label(".ci_free_le")
    a.mov_r64_imm64(RDX, VRAM_HEADROOM_BYTES)
    a.cmp_r64_r64(RAX, RDX)
    a.jbe("fn_vram_oom")
    a.sub_r64_r64(RAX, RDX)
    a.mov_r64_imm64(RDX, VRAM_HARD_CAP_BYTES)
    a.cmp_r64_r64(RAX, RDX)
    a.jbe(".ci_cap_ok")
    a.mov_r64_r64(RAX, RDX)
    a.label(".ci_cap_ok")
    a.mov_mem_r64(rip("vram_ceiling"), RAX)

    # Record initial vram_used_mib = (total - free) >> 20
    a.mov_r64_mem(RAX, rip("vram_total_init"))
    a.mov_r64_mem(RCX, rip("vram_free_init"))
    a.sub_r64_r64(RAX, RCX)
    a.shr_r64_imm(RAX, 20)
    a.mov_mem_r64(rip("st_vram_used_mib"), RAX)

    a.add_r64_imm(RSP, 8)
    a.ret()

    a.label(".ci_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_alloc(rdi=bytes) -> rax (CUdeviceptr) ---
    # Enforces hard VRAM ceiling before calling cuMemAlloc_v2.
    a.label("fn_gpu_alloc")
    a.push(RBX)             # RSP%16==0
    a.sub_r64_imm(RSP, 16)  # [rsp+0] = dptr, RSP%16==0
    a.mov_r64_r64(RBX, RDI) # bytes

    # Check vram_alloc_bytes + bytes <= vram_ceiling
    a.mov_r64_mem(RAX, rip("vram_alloc_bytes"))
    a.add_r64_r64(RAX, RBX)
    a.cmp_r64_mem(RAX, rip("vram_ceiling"))
    a.ja("fn_vram_oom")

    # cuMemAlloc_v2(&dptr, bytes)
    a.lea(RDI, mem(RSP, 0))
    a.mov_r64_r64(RSI, RBX)
    a.call_mem(rip("got_cuMemAlloc_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ga_fail")

    a.mov_r64_mem(RAX, rip("vram_alloc_bytes"))
    a.add_r64_r64(RAX, RBX)
    a.mov_mem_r64(rip("vram_alloc_bytes"), RAX)

    a.mov_r64_mem(RAX, mem(RSP, 0))
    a.add_r64_imm(RSP, 16)
    a.pop(RBX)
    a.ret()

    a.label(".ga_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_host_alloc(rdi=bytes) -> rax (pinned host ptr) ---
    a.label("fn_gpu_host_alloc")
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=pp, RSP%16==0
    a.mov_r64_r64(RSI, RDI) # bytesize
    a.lea(RDI, mem(RSP, 0)) # &pp
    a.xor_r32_r32(RDX, RDX) # flags = 0 (portable/pinned)
    a.call_mem(rip("got_cuMemHostAlloc"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gha_alloc_fail")
    a.mov_r64_mem(RAX, mem(RSP, 0))
    a.add_r64_imm(RSP, 24)
    a.ret()
    a.label(".gha_alloc_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_htod(rdi=dst_dptr, rsi=src_host, rdx=bytes) ---
    a.label("fn_gpu_htod")
    a.sub_r64_imm(RSP, 8)
    a.call_mem(rip("got_cuMemcpyHtoD_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gh_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gh_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_dtoh(rdi=dst_host, rsi=src_dptr, rdx=bytes) ---
    a.label("fn_gpu_dtoh")
    a.sub_r64_imm(RSP, 8)
    a.call_mem(rip("got_cuMemcpyDtoH_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gd_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gd_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_memset(rdi=dst_dptr, rsi=val_u8, rdx=bytes) ---
    a.label("fn_gpu_memset")
    a.sub_r64_imm(RSP, 8)
    a.call_mem(rip("got_cuMemsetD8_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gm_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gm_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_sync() ---
    a.label("fn_gpu_sync")
    a.sub_r64_imm(RSP, 8)
    a.call_mem(rip("got_cuCtxSynchronize"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gs_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gs_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_load_module(rdi=ptx_cstr) -> rax (CUmodule) ---
    a.label("fn_gpu_load_module")
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_r64(RSI, RDI)
    a.lea(RDI, rip("cu_mod"))
    a.call_mem(rip("got_cuModuleLoadData"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".glm_fail")
    a.mov_r64_mem(RAX, rip("cu_mod"))
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".glm_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_get_func(rdi=cu_mod, rsi=name_cstr) -> rax (CUfunction) ---
    a.label("fn_gpu_get_func")
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=hfunc, RSP%16==0
    a.mov_r64_r64(RDX, RSI) # name
    a.mov_r64_r64(RSI, RDI) # hmod
    a.lea(RDI, mem(RSP, 0)) # &hfunc
    a.call_mem(rip("got_cuModuleGetFunction"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ggf_fail")
    a.mov_r64_mem(RAX, mem(RSP, 0))
    a.add_r64_imm(RSP, 24)
    a.ret()
    a.label(".ggf_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_launch(rdi=func, rsi=gx, rdx=gy, rcx=bx, r8=smem, r9=params) ---
    # Launches kernel on cu_stream (0 if not created) with gz=1, by=1, bz=1, extra=0.
    a.label("fn_gpu_launch")
    a.sub_r64_imm(RSP, 56)  # RSP%16==0; stack args at [rsp+0..32]
    # Stack args:
    # [rsp+0]  = blockZ = 1
    # [rsp+8]  = sharedMemBytes = r8
    # [rsp+16] = hStream = cu_stream
    # [rsp+24] = kernelParams = r9
    # [rsp+32] = extra = 0
    a.mov_mem64_imm32(mem(RSP, 0), 1)
    a.mov_mem_r64(mem(RSP, 8), R8)
    a.mov_r64_mem(RAX, rip("cu_stream"))
    a.mov_mem_r64(mem(RSP, 16), RAX)
    a.mov_mem_r64(mem(RSP, 24), R9)
    a.mov_mem64_imm32(mem(RSP, 32), 0)
    # Reg args: rdi=func, rsi=gx, rdx=gy, rcx=1(gz), r8=bx(old rcx), r9=1(by)
    a.mov_r64_r64(R8, RCX)
    a.mov_r32_imm32(RCX, 1)
    a.mov_r32_imm32(R9, 1)
    a.call_mem(rip("got_cuLaunchKernel"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gl_fail")
    a.add_r64_imm(RSP, 56)
    a.ret()
    a.label(".gl_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_stream_create() -> rax (CUstream) ---
    a.label("fn_gpu_stream_create")
    a.sub_r64_imm(RSP, 8)
    a.lea(RDI, rip("cu_stream"))
    a.mov_r32_imm32(RSI, 1)  # CU_STREAM_NON_BLOCKING
    a.call_mem(rip("got_cuStreamCreate"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gsc_fail")
    a.mov_r64_mem(RAX, rip("cu_stream"))
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gsc_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_stream_sync() ---
    a.label("fn_gpu_stream_sync")
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_mem(RDI, rip("cu_stream"))
    a.call_mem(rip("got_cuStreamSynchronize"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gss_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gss_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_htod_async(rdi=dst_dptr, rsi=src_host, rdx=bytes) ---
    a.label("fn_gpu_htod_async")
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_mem(RCX, rip("cu_stream"))
    a.call_mem(rip("got_cuMemcpyHtoDAsync_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gha_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gha_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_dtoh_async(rdi=dst_host, rsi=src_dptr, rdx=bytes) ---
    a.label("fn_gpu_dtoh_async")
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_mem(RCX, rip("cu_stream"))
    a.call_mem(rip("got_cuMemcpyDtoHAsync_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gda_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gda_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_capture_begin() ---
    a.label("fn_gpu_capture_begin")
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_mem(RDI, rip("cu_stream"))
    a.xor_r32_r32(RSI, RSI)  # CU_STREAM_CAPTURE_MODE_GLOBAL
    a.call_mem(rip("got_cuStreamBeginCapture_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gcb_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".gcb_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_capture_end_instantiate() -> rax (CUgraphExec) ---
    a.label("fn_gpu_capture_end_instantiate")
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=hGraph, [rsp+8]=hGraphExec, RSP%16==0
    a.mov_r64_mem(RDI, rip("cu_stream"))
    a.lea(RSI, mem(RSP, 0))
    a.call_mem(rip("got_cuStreamEndCapture"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gce_fail")
    a.lea(RDI, mem(RSP, 8))
    a.mov_r64_mem(RSI, mem(RSP, 0))
    a.xor_r32_r32(RDX, RDX)  # flags = 0
    a.call_mem(rip("got_cuGraphInstantiateWithFlags"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".gce_fail")
    a.mov_r64_mem(RAX, mem(RSP, 8))
    a.add_r64_imm(RSP, 24)
    a.ret()
    a.label(".gce_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")

    # --- fn_gpu_graph_launch(rdi=hGraphExec) ---
    a.label("fn_gpu_graph_launch")
    a.sub_r64_imm(RSP, 8)
    a.mov_r64_mem(RSI, rip("cu_stream"))
    a.call_mem(rip("got_cuGraphLaunch"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ggl_fail")
    a.add_r64_imm(RSP, 8)
    a.ret()
    a.label(".ggl_fail")
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_cuda_die")
