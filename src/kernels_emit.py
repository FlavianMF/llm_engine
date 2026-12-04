"""Slice 3: Qwen3-0.6B AVX2/FMA/F16C kernels and forward pass."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2, XMM3, XMM4, XMM5, XMM6, XMM7,
    XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15,
    YMM0, YMM1, YMM2, YMM3, YMM4, YMM5, YMM6, YMM7,
    YMM8, YMM9, YMM10, YMM11, YMM12, YMM13, YMM14, YMM15,
    mem, rip,
)
from gguf_emit import (
    SLOT_ATTN_NORM, SLOT_ATTN_Q, SLOT_ATTN_K, SLOT_ATTN_V,
    SLOT_ATTN_Q_NORM, SLOT_ATTN_K_NORM, SLOT_ATTN_OUTPUT,
    SLOT_FFN_NORM, SLOT_FFN_GATE, SLOT_FFN_UP, SLOT_FFN_DOWN,
    LAYER_SLOTS,
)


def alloc_runtime_state(st):
    """Allocate RW state pointers for KV cache, RoPE tables, and activation buffers."""
    st.alloc("kv_cache_base", 8)
    st.alloc("kv_pos_stride", 8)
    st.alloc("kv_head_stride", 8)
    st.alloc("kv_kv_stride", 8)
    st.alloc("kv_layer_stride", 8)

    st.alloc("rope_cos_ptr", 8)
    st.alloc("rope_sin_ptr", 8)

    # Activation buffers (all allocated from one mmap arena)
    st.alloc("act_x", 8)
    st.alloc("act_xb", 8)
    st.alloc("act_q", 8)
    st.alloc("act_k", 8)
    st.alloc("act_v", 8)
    st.alloc("act_attn_out", 8)
    st.alloc("act_xb2", 8)
    st.alloc("act_gate", 8)
    st.alloc("act_up", 8)
    st.alloc("act_q15", 8)
    st.alloc("act_q15_scales", 8)
    st.alloc("act_scores", 8)
    st.alloc("act_logits", 8)


def _emit_hsum_ymm(a: Assembler, y_reg, tmp_x):
    """Inline horizontal sum of 8 f32 lanes in y_reg -> scalar f32 in low lane of y_reg."""
    a.vextractf128(tmp_x, y_reg, 1)
    a.vaddps_x(y_reg, y_reg, tmp_x)
    a.vmovhlps(tmp_x, tmp_x, y_reg)
    a.vaddps_x(y_reg, y_reg, tmp_x)
    a.vmovshdup_x(tmp_x, y_reg)
    a.vaddss(y_reg, y_reg, tmp_x)


def emit_math_and_kernels(a: Assembler, ro, multithread_hook=False):
    """Emit math helpers, runtime init, all Qwen3 AVX2 kernels, and forward pass."""

    # Float constants in rodata
    ro.add_bytes("f32_one", struct.pack("<f", 1.0), align=16)
    ro.add_bytes("f32_neg_one", struct.pack("<f", -1.0), align=16)
    ro.add_bytes("f32_abs_mask_8", struct.pack("<8I", *([0x7FFFFFFF] * 8)), align=32)
    ro.add_bytes("f32_32767", struct.pack("<f", 32767.0), align=16)
    ro.add_bytes("f32_neg_inf", struct.pack("<I", 0xFF800000), align=16)
    # expf constants
    ro.add_bytes("f32_exp_hi", struct.pack("<f", 88.0), align=16)
    ro.add_bytes("f32_exp_lo", struct.pack("<f", -88.0), align=16)
    ro.add_bytes("f32_inv_ln2", struct.pack("<f", 1.4426950408889634), align=16)
    ro.add_bytes("f32_ln2", struct.pack("<f", 0.6931471805599453), align=16)
    ro.add_bytes("f32_exp_c2", struct.pack("<f", 0.5), align=16)
    ro.add_bytes("f32_exp_c3", struct.pack("<f", 0.16666667), align=16)
    ro.add_bytes("f32_exp_c4", struct.pack("<f", 0.041666668), align=16)
    ro.add_bytes("f32_exp_c5", struct.pack("<f", 0.008333334), align=16)
    ro.add_bytes("f32_exp_c6", struct.pack("<f", 0.0013888889), align=16)
    ro.add_bytes("f64_neg2", struct.pack("<d", -2.0), align=16)

    # =========================================================================
    # fn_expf(xmm0=x) -> xmm0 = expf(x)
    # Clobbers: rax, xmm0..xmm4
    # =========================================================================
    a.label("fn_expf")
    # Clamp x to [-88, 88]
    a.vmovss_x_m(XMM1, rip("f32_exp_hi"))
    a.vminss(XMM0, XMM0, XMM1)
    a.vmovss_x_m(XMM1, rip("f32_exp_lo"))
    a.vmaxss(XMM0, XMM0, XMM1)

    # n = round(x * inv_ln2)
    a.vmulss_m(XMM1, XMM0, rip("f32_inv_ln2"))
    a.vcvtss2si_r32(RAX, XMM1)          # eax = n (round to nearest)
    a.vcvtsi2ss_r32(XMM2, XMM2, RAX)    # xmm2 = float(n)

    # r = x - n * ln2
    a.vmulss_m(XMM2, XMM2, rip("f32_ln2"))
    a.vsubss(XMM0, XMM0, XMM2)          # xmm0 = r

    # Horner polynomial: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    a.vmovss_x_m(XMM1, rip("f32_exp_c6"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("f32_exp_c5"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("f32_exp_c4"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("f32_exp_c3"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("f32_exp_c2"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("f32_one"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("f32_one"))

    # Scale by 2^n: float bits = (n + 127) << 23
    a.add_r32_imm(RAX, 127)
    a.shl_r32_imm(RAX, 23)
    a.vmovd_x_r32(XMM2, RAX)
    a.vmulss(XMM0, XMM1, XMM2)
    a.ret()

    # =========================================================================
    # fn_init_runtime(): allocate KV cache, RoPE tables, activations; precompute RoPE
    # =========================================================================
    a.label("fn_init_runtime")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 64)

    # 1. KV cache strides: [layer][k_or_v][kv_head][pos][head_dim] in FP16 (2 bytes)
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.shl_r64_imm(RAX, 1)  # head_dim * 2
    a.mov_mem_r64(rip("kv_pos_stride"), RAX)

    a.mov_r64_mem(RCX, rip("cfg_ctx"))
    a.imul_r64_r64(RAX, RCX)  # ctx * pos_stride
    a.mov_mem_r64(rip("kv_head_stride"), RAX)

    a.mov_r64_mem(RCX, rip("m_n_kv_heads"))
    a.imul_r64_r64(RAX, RCX)  # n_kv_heads * head_stride
    a.mov_mem_r64(rip("kv_kv_stride"), RAX)

    a.shl_r64_imm(RAX, 1)     # 2 * kv_stride
    a.mov_mem_r64(rip("kv_layer_stride"), RAX)

    a.mov_r64_mem(RCX, rip("m_n_layers"))
    a.imul_r64_r64(RAX, RCX)  # total KV cache bytes
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("kv_cache_base"), RAX)

    # 2. RoPE cos & sin tables: each ctx * (head_dim/2) * 4 bytes
    a.mov_r64_mem(R12, rip("m_head_dim"))
    a.shr_r64_imm(R12, 1)  # half_dim = 64
    a.mov_r64_mem(R13, rip("cfg_ctx"))
    a.mov_r64_r64(RDI, R13)
    a.imul_r64_r64(RDI, R12)
    a.shl_r64_imm(RDI, 2)  # bytes per table
    a.push(RDI)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("rope_cos_ptr"), RAX)
    a.pop(RDI)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("rope_sin_ptr"), RAX)

    # Precompute inv_freq[0..half_dim-1] on stack? half_dim <= 128 -> allocate 1024B via mmap or stack.
    # Compute ln(rope_base) in f64 using x87: fldln2; fld m32 [m_rope_base]; fyl2x; fstp m64 [rsp+0]
    a.fldln2()
    a.fld_m32(rip("m_rope_base"))
    a.fyl2x()
    a.fstp_m64(mem(RSP, 0))  # [rsp+0] = f64 ln(rope_base)

    # Allocate temporary f64 inv_freq[half_dim] = 8 * half_dim bytes on stack? Just use 1024 bytes in scratch!
    # Allocate activation arena: 4 MiB (plenty for all activations + scores + logits up to 256k vocab)
    a.mov_r32_imm32(RDI, 4 * 1024 * 1024)
    a.call("fn_mmap_anon")
    # Partition arena (64B aligned offsets)
    a.mov_mem_r64(rip("act_x"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_xb"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_q"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_k"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_v"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_attn_out"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_xb2"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_gate"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_up"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_q15"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_q15_scales"), RAX)
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(rip("act_logits"), RAX)

    # Allocate per-thread attention scores buffer: 20 * cfg_ctx * 4 bytes
    a.mov_r64_mem(RDI, rip("cfg_ctx"))
    a.imul_r64_r64_imm(RDI, RDI, 20 * 4)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("act_scores"), RAX)

    # Precompute inv_freq[i] = expf((-2.0 * i / head_dim) * ln_base) into act_x (temporary f64 array!)
    a.mov_r64_mem(RBX, rip("act_x"))
    a.xor_r32_r32(R14, R14)  # i = 0
    a.label(".rope_inv_loop")
    a.cmp_r64_r64(R14, R12)
    a.jae(".rope_inv_done")
    # f64: (-2.0 * i / head_dim) * ln_base -> convert to f32 -> fn_expf -> convert to f64
    a.vcvtsi2sd_r64(XMM0, XMM0, R14)
    a.vmovsd_x_m(XMM1, rip("f64_neg2"))
    a.vmulsd(XMM0, XMM0, XMM1)
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.vcvtsi2sd_r64(XMM1, XMM1, RAX)
    a.vdivsd(XMM0, XMM0, XMM1)
    a.vmovsd_x_m(XMM1, mem(RSP, 0))  # ln(rope_base)
    a.vmulsd(XMM0, XMM0, XMM1)
    a.vcvtsd2ss(XMM0, XMM0, XMM0)
    a.call("fn_expf")
    a.vcvtss2sd(XMM0, XMM0, XMM0)
    a.vmovsd_m_x(mem(RBX, 0, R14, 8), XMM0)
    a.inc_r64(R14)
    a.jmp(".rope_inv_loop")

    # Fill rope_cos[pos * half_dim + i] and rope_sin[pos * half_dim + i]
    a.label(".rope_inv_done")
    a.mov_r64_mem(R8, rip("rope_cos_ptr"))
    a.mov_r64_mem(R9, rip("rope_sin_ptr"))
    a.xor_r32_r32(R15, R15)  # pos = 0
    a.label(".rope_pos_loop")
    a.cmp_r64_r64(R15, R13)  # pos < ctx
    a.jae(".rope_done")
    a.vcvtsi2sd_r64(XMM5, XMM5, R15)  # f64(pos)
    a.xor_r32_r32(R14, R14)  # i = 0
    a.label(".rope_i_loop")
    a.cmp_r64_r64(R14, R12)
    a.jae(".rope_pos_next")
    a.vmovsd_x_m(XMM0, mem(RBX, 0, R14, 8))
    a.vmulsd(XMM0, XMM0, XMM5)          # angle = pos * inv_freq[i]
    a.vmovsd_m_x(mem(RSP, 8), XMM0)
    a.fld_m64(mem(RSP, 8))
    a.fsincos()
    # ST(0) = cos, ST(1) = sin
    a.fstp_m32(mem(R8))
    a.fstp_m32(mem(R9))
    a.add_r64_imm(R8, 4)
    a.add_r64_imm(R9, 4)
    a.inc_r64(R14)
    a.jmp(".rope_i_loop")
    a.label(".rope_pos_next")
    a.inc_r64(R15)
    a.jmp(".rope_pos_loop")

    a.label(".rope_done")
    a.add_r64_imm(RSP, 64)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_embed_q8_0(rdi=w_embd, rsi=tok_id, rdx=dst_f32, rcx=d_model)
    # =========================================================================
    a.label("fn_embed_q8_0")
    a.shr_r64_imm(RCX, 5)             # n_blocks = d_model / 32
    a.imul_r64_r64_imm(RAX, RCX, 34)  # row_bytes = n_blocks * 34
    a.imul_r64_r64(RAX, RSI)          # tok_id * row_bytes
    a.add_r64_r64(RDI, RAX)           # src = row ptr

    a.label(".emb_loop")
    a.movzx_r64_mem16(RAX, mem(RDI, 0))
    a.vmovd_x_r32(XMM0, RAX)
    a.vcvtph2ps_x_x(XMM0, XMM0)
    a.vbroadcastss_y_x(YMM0, XMM0)

    for j in range(4):
        a.vpmovsxbd_y_m(YMM1, mem(RDI, 2 + j * 8))
        a.vcvtdq2ps_y(YMM1, YMM1)
        a.vmulps_y(YMM1, YMM1, YMM0)
        a.vmovups_m_y(mem(RDX, j * 32), YMM1)

    a.add_r64_imm(RDI, 34)
    a.add_r64_imm(RDX, 128)
    a.dec_r64(RCX)
    a.jnz(".emb_loop")
    a.ret()

    # =========================================================================
    # fn_rmsnorm(rdi=dst, rsi=src, rdx=weight_f32, rcx=dim, xmm0=eps)
    # =========================================================================
    a.label("fn_rmsnorm")
    a.vxorps_y(YMM1, YMM1, YMM1)
    a.xor_r32_r32(RAX, RAX)  # byte offset = 0
    a.mov_r64_r64(R8, RCX)
    a.shl_r64_imm(R8, 2)     # dim * 4 bytes

    a.label(".rms_sum")
    a.vmovups_y_m(YMM2, mem(RSI, 0, RAX, 1))
    a.vfmadd231ps_y(YMM1, YMM2, YMM2)
    a.add_r64_imm(RAX, 32)
    a.cmp_r64_r64(RAX, R8)
    a.jb(".rms_sum")

    _emit_hsum_ymm(a, YMM1, XMM2)
    a.vcvtsi2ss_r64(XMM2, XMM2, RCX)  # float(dim)
    a.vdivss(XMM1, XMM1, XMM2)        # mean_sq
    a.vaddss(XMM1, XMM1, XMM0)        # + eps
    a.vsqrtss(XMM1, XMM1, XMM1)       # sqrt
    a.vmovss_x_m(XMM2, rip("f32_one"))
    a.vdivss(XMM1, XMM2, XMM1)        # inv_rms = 1.0 / sqrt(...)
    a.vbroadcastss_y_x(YMM1, XMM1)

    a.xor_r32_r32(RAX, RAX)
    a.label(".rms_scale")
    a.vmovups_y_m(YMM2, mem(RSI, 0, RAX, 1))
    a.vmulps_y(YMM2, YMM2, YMM1)
    a.vmulps_y_m(YMM2, YMM2, mem(RDX, 0, RAX, 1))
    a.vmovups_m_y(mem(RDI, 0, RAX, 1), YMM2)
    a.add_r64_imm(RAX, 32)
    a.cmp_r64_r64(RAX, R8)
    a.jb(".rms_scale")
    a.ret()

    # =========================================================================
    # fn_quantize_q15(rdi=src_f32, rsi=dst_i16, rdx=dst_scales_f32, rcx=dim)
    # Quantizes 32-element blocks to Q15 int16 + f32 scale.
    # =========================================================================
    a.label("fn_quantize_q15")
    a.shr_r64_imm(RCX, 5)  # n_blocks = dim / 32
    a.vmovups_y_m(YMM7, rip("f32_abs_mask_8"))
    a.vmovss_x_m(XMM8, rip("f32_32767"))
    a.vxorps_x(XMM9, XMM9, XMM9)

    a.label(".q15_blk")
    a.vmovups_y_m(YMM0, mem(RDI, 0))
    a.vmovups_y_m(YMM1, mem(RDI, 32))
    a.vmovups_y_m(YMM2, mem(RDI, 64))
    a.vmovups_y_m(YMM3, mem(RDI, 96))

    # amax across 32 floats
    a.vandps_y(YMM4, YMM0, YMM7)
    a.vandps_y(YMM5, YMM1, YMM7)
    a.vmaxps_y(YMM4, YMM4, YMM5)
    a.vandps_y(YMM5, YMM2, YMM7)
    a.vmaxps_y(YMM4, YMM4, YMM5)
    a.vandps_y(YMM5, YMM3, YMM7)
    a.vmaxps_y(YMM4, YMM4, YMM5)

    # Horizontal max of YMM4 -> XMM4
    a.vextractf128(XMM5, YMM4, 1)
    a.vmaxps_x(XMM4, XMM4, XMM5)
    a.vmovhlps(XMM5, XMM5, XMM4)
    a.vmaxps_x(XMM4, XMM4, XMM5)
    a.vmovshdup_x(XMM5, XMM4)
    a.vmaxss(XMM4, XMM4, XMM5)  # xmm4 = amax

    # If amax == 0 -> scale=0, inv_scale=0
    a.vucomiss(XMM4, XMM9)
    a.je(".q15_zero")
    a.vdivss(XMM5, XMM4, XMM8)  # scale = amax / 32767
    a.vdivss(XMM6, XMM8, XMM4)  # inv_scale = 32767 / amax
    a.jmp(".q15_store_sc")
    a.label(".q15_zero")
    a.vxorps_x(XMM5, XMM5, XMM5)
    a.vxorps_x(XMM6, XMM6, XMM6)

    a.label(".q15_store_sc")
    a.vmovss_m_x(mem(RDX), XMM5)
    a.vbroadcastss_y_x(YMM6, XMM6)

    # Quantize low 16: ymm0, ymm1 -> 16x i16 in sequential order
    a.vmulps_y(YMM0, YMM0, YMM6)
    a.vmulps_y(YMM1, YMM1, YMM6)
    a.vcvtps2dq_y(YMM0, YMM0)
    a.vcvtps2dq_y(YMM1, YMM1)
    a.vpackssdw_y(YMM0, YMM0, YMM1)
    a.vpermq_y(YMM0, YMM0, 0xD8)
    a.vmovdqu_m_y(mem(RSI, 0), YMM0)

    # Quantize high 16: ymm2, ymm3 -> 16x i16 in sequential order
    a.vmulps_y(YMM2, YMM2, YMM6)
    a.vmulps_y(YMM3, YMM3, YMM6)
    a.vcvtps2dq_y(YMM2, YMM2)
    a.vcvtps2dq_y(YMM3, YMM3)
    a.vpackssdw_y(YMM2, YMM2, YMM3)
    a.vpermq_y(YMM2, YMM2, 0xD8)
    a.vmovdqu_m_y(mem(RSI, 32), YMM2)

    a.add_r64_imm(RDI, 128)
    a.add_r64_imm(RSI, 64)
    a.add_r64_imm(RDX, 4)
    a.dec_r64(RCX)
    a.jnz(".q15_blk")
    a.ret()

    # =========================================================================
    # fn_matvec_q8_0_q15(rdi=W, rsi=act_q15, rdx=act_scales, rcx=dst_f32,
    #                    r8=in_dim, r9=row_start, rax=row_end)
    # 4-row AVX2 Q15 vpmaddwd microkernel with prefetchnta.
    # =========================================================================
    a.label("fn_matvec_q8_0_q15")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    # r8 = n_blocks = in_dim >> 5
    a.shr_r64_imm(R8, 5)
    # rbp = row_bytes = n_blocks * 34
    a.imul_r64_r64_imm(RBP, R8, 34)
    # r14 = row_end (from rax)
    a.mov_r64_r64(R14, RAX)
    # r15 = row_start (from r9)
    a.mov_r64_r64(R15, R9)

    # Advance W to row_start: rdi += row_start * row_bytes
    a.mov_r64_r64(RAX, R15)
    a.imul_r64_r64(RAX, RBP)
    a.add_r64_r64(RDI, RAX)

    # Save base act_q15 and act_scales on stack (24 bytes)
    a.sub_r64_imm(RSP, 24)
    a.mov_mem_r64(mem(RSP, 0), RSI)   # act_q15
    a.mov_mem_r64(mem(RSP, 8), RDX)   # act_scales
    a.mov_mem_r64(mem(RSP, 16), RCX)  # dst_f32

    # --- 4-row main loop ---
    a.label(".mv_row4_loop")
    a.lea(RAX, mem(R15, 4))
    a.cmp_r64_r64(RAX, R14)
    a.ja(".mv_row1_check")

    # Setup 4 row weight pointers: r10, r11, r12, r13
    a.mov_r64_r64(R10, RDI)
    a.lea(R11, mem(R10, 0, RBP, 1))
    a.lea(R12, mem(R11, 0, RBP, 1))
    a.lea(R13, mem(R12, 0, RBP, 1))
    # Advance RDI by 4 * row_bytes for next iteration
    a.lea(RDI, mem(R13, 0, RBP, 1))

    # Zero 4 YMM accumulators
    a.vxorps_y(YMM0, YMM0, YMM0)
    a.vxorps_y(YMM1, YMM1, YMM1)
    a.vxorps_y(YMM2, YMM2, YMM2)
    a.vxorps_y(YMM3, YMM3, YMM3)

    a.mov_r64_mem(RSI, mem(RSP, 0))   # act_q15
    a.mov_r64_mem(RDX, mem(RSP, 8))   # act_scales
    a.mov_r64_r64(RCX, R8)            # block counter = n_blocks (always even: 32, 64, 96)
    a.shr_r64_imm(RCX, 1)             # 2 blocks per iteration

    a.label(".mv_blk4_loop")
    # Stream weights with prefetchnta once per 68 bytes (~1 cache line), 8 blocks (272 B) ahead
    a.prefetchnta(mem(R10, 272))
    a.prefetchnta(mem(R11, 272))
    a.prefetchnta(mem(R12, 272))
    a.prefetchnta(mem(R13, 272))

    for blk_idx in range(2):
        w_off = blk_idx * 34
        a_off = blk_idx * 64
        s_off = blk_idx * 4

        # Load Q15 activations (shared across 4 rows)
        a.vmovdqu_y_m(YMM4, mem(RSI, a_off))
        a.vmovdqu_y_m(YMM5, mem(RSI, a_off + 32))
        a.vmovss_x_m(XMM6, mem(RDX, s_off))

        # Process 4 rows with direct memory vcvtph2ps + scalar vmulss before vbroadcastss
        for rk, acc in [(R10, YMM0), (R11, YMM1), (R12, YMM2), (R13, YMM3)]:
            a.vpmovsxbw_y_m(YMM7, mem(rk, w_off + 2))
            a.vpmaddwd_y(YMM7, YMM7, YMM4)
            a.vpmovsxbw_y_m(YMM8, mem(rk, w_off + 18))
            a.vpmaddwd_y(YMM8, YMM8, YMM5)
            a.vpaddd_y(YMM7, YMM7, YMM8)
            a.vcvtdq2ps_y(YMM7, YMM7)
            a.vcvtph2ps_x_m(XMM9, mem(rk, w_off))
            a.vmulss(XMM9, XMM9, XMM6)
            a.vbroadcastss_y_x(YMM9, XMM9)
            a.vfmadd231ps_y(acc, YMM7, YMM9)

    a.add_r64_imm(R10, 68)
    a.add_r64_imm(R11, 68)
    a.add_r64_imm(R12, 68)
    a.add_r64_imm(R13, 68)
    a.add_r64_imm(RSI, 128)
    a.add_r64_imm(RDX, 8)
    a.dec_r64(RCX)
    a.jnz(".mv_blk4_loop")

    # Horizontal sum all 4 accumulators and store to dst_f32[r15 .. r15+3]
    a.mov_r64_mem(RAX, mem(RSP, 16))
    for k, acc in enumerate([YMM0, YMM1, YMM2, YMM3]):
        _emit_hsum_ymm(a, acc, XMM7)
        a.vmovss_m_x(mem(RAX, k * 4, R15, 4), acc)

    a.add_r64_imm(R15, 4)
    a.jmp(".mv_row4_loop")

    # --- 1-row tail loop (if row_end - row_start not divisible by 4) ---
    a.label(".mv_row1_check")
    a.cmp_r64_r64(R15, R14)
    a.jae(".mv_done")

    a.mov_r64_r64(R10, RDI)
    a.add_r64_r64(RDI, RBP)
    a.vxorps_y(YMM0, YMM0, YMM0)
    a.mov_r64_mem(RSI, mem(RSP, 0))
    a.mov_r64_mem(RDX, mem(RSP, 8))
    a.mov_r64_r64(RCX, R8)

    a.label(".mv_blk1_loop")
    a.vmovdqu_y_m(YMM4, mem(RSI, 0))
    a.vmovdqu_y_m(YMM5, mem(RSI, 32))
    a.vbroadcastss_y_m(YMM6, mem(RDX, 0))
    a.vpmovsxbw_y_m(YMM7, mem(R10, 2))
    a.vpmaddwd_y(YMM7, YMM7, YMM4)
    a.vpmovsxbw_y_m(YMM8, mem(R10, 18))
    a.vpmaddwd_y(YMM8, YMM8, YMM5)
    a.vpaddd_y(YMM7, YMM7, YMM8)
    a.vcvtdq2ps_y(YMM7, YMM7)
    a.movzx_r64_mem16(RBX, mem(R10, 0))
    a.vmovd_x_r32(XMM9, RBX)
    a.vcvtph2ps_x_x(XMM9, XMM9)
    a.vbroadcastss_y_x(YMM9, XMM9)
    a.vmulps_y(YMM9, YMM9, YMM6)
    a.vfmadd231ps_y(YMM0, YMM7, YMM9)
    a.add_r64_imm(R10, 34)
    a.add_r64_imm(RSI, 64)
    a.add_r64_imm(RDX, 4)
    a.dec_r64(RCX)
    a.jnz(".mv_blk1_loop")

    a.mov_r64_mem(RAX, mem(RSP, 16))
    _emit_hsum_ymm(a, YMM0, XMM7)
    a.vmovss_m_x(mem(RAX, 0, R15, 4), YMM0)
    a.inc_r64(R15)
    a.jmp(".mv_row1_check")

    a.label(".mv_done")
    a.add_r64_imm(RSP, 24)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # Single-thread dispatch wrapper (replaced by thread-pool dispatch in Slice 4)
    if not multithread_hook:
        # fn_dispatch_matvec(rdi=W, rsi=act_q15, rdx=act_scales, rcx=dst_f32, r8=in_dim, r9=out_dim)
        a.label("fn_dispatch_matvec")
        a.mov_r64_r64(RAX, R9)
        a.xor_r32_r32(R9, R9)
        a.jmp("fn_matvec_q8_0_q15")

    # =========================================================================
    # fn_rope_apply(rdi=vec_f32, rsi=n_heads, rdx=head_dim, rcx=pos)
    # NeoX split-half RoPE: pairs (i, i + head_dim/2).
    # =========================================================================
    a.label("fn_rope_apply")
    a.mov_r64_r64(R8, RDX)
    a.shr_r64_imm(R8, 1)              # half_dim
    a.mov_r64_r64(R9, R8)
    a.shl_r64_imm(R9, 2)              # half_bytes = half_dim * 4
    # cos_row = rope_cos_ptr + pos * half_bytes
    a.mov_r64_r64(RAX, RCX)
    a.imul_r64_r64(RAX, R9)
    a.mov_r64_mem(R10, rip("rope_cos_ptr"))
    a.add_r64_r64(R10, RAX)
    a.mov_r64_mem(R11, rip("rope_sin_ptr"))
    a.add_r64_r64(R11, RAX)

    a.label(".rope_h_loop")
    a.xor_r32_r32(RAX, RAX)  # byte offset in half
    a.label(".rope_v_loop")
    a.vmovups_y_m(YMM0, mem(RDI, 0, RAX, 1))        # x0
    a.lea(RCX, mem(RDI, 0, R9, 1))
    a.vmovups_y_m(YMM1, mem(RCX, 0, RAX, 1))        # x1
    a.vmovups_y_m(YMM2, mem(R10, 0, RAX, 1))        # cos
    a.vmovups_y_m(YMM3, mem(R11, 0, RAX, 1))        # sin

    # out0 = x0*cos - x1*sin
    a.vmulps_y(YMM4, YMM0, YMM2)
    a.vfnmadd231ps_y(YMM4, YMM1, YMM3)
    # out1 = x1*cos + x0*sin
    a.vmulps_y(YMM5, YMM1, YMM2)
    a.vfmadd231ps_y(YMM5, YMM0, YMM3)

    a.vmovups_m_y(mem(RDI, 0, RAX, 1), YMM4)
    a.vmovups_m_y(mem(RCX, 0, RAX, 1), YMM5)
    a.add_r64_imm(RAX, 32)
    a.cmp_r64_r64(RAX, R9)
    a.jb(".rope_v_loop")

    # Advance vec_f32 by head_dim * 4 (= 2 * half_bytes)
    a.lea(RDI, mem(RDI, 0, R9, 2))
    a.dec_r64(RSI)
    a.jnz(".rope_h_loop")
    a.ret()

    # =========================================================================
    # fn_swiglu(rdi=gate, rsi=up, rdx=dim)
    # gate[i] = (gate[i] / (1 + expf(-gate[i]))) * up[i]
    # =========================================================================
    a.label("fn_swiglu")
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.mov_r64_r64(R12, RDI)
    a.mov_r64_r64(R13, RSI)
    a.mov_r64_r64(R14, RDX)
    a.xor_r32_r32(R15, R15)

    a.label(".swiglu_loop")
    a.cmp_r64_r64(R15, R14)
    a.jae(".swiglu_done")
    a.vmovss_x_m(XMM5, mem(R12, 0, R15, 4))  # g
    a.vmulss_m(XMM0, XMM5, rip("f32_neg_one"))  # -g
    a.call("fn_expf")                            # exp(-g) in xmm0
    a.vaddss_m(XMM0, XMM0, rip("f32_one"))       # 1 + exp(-g)
    a.vdivss(XMM5, XMM5, XMM0)                   # silu(g)
    a.vmulss_m(XMM5, XMM5, mem(R13, 0, R15, 4))  # * up[i]
    a.vmovss_m_x(mem(R12, 0, R15, 4), XMM5)
    a.inc_r64(R15)
    a.jmp(".swiglu_loop")

    a.label(".swiglu_done")
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.ret()

    # =========================================================================
    # fn_vec_add(rdi=dst, rsi=src, rdx=dim)
    # =========================================================================
    a.label("fn_vec_add")
    a.shl_r64_imm(RDX, 2)
    a.xor_r32_r32(RAX, RAX)
    a.label(".va_loop")
    a.vmovups_y_m(YMM0, mem(RDI, 0, RAX, 1))
    a.vaddps_y_m(YMM0, YMM0, mem(RSI, 0, RAX, 1))
    a.vmovups_m_y(mem(RDI, 0, RAX, 1), YMM0)
    a.add_r64_imm(RAX, 32)
    a.cmp_r64_r64(RAX, RDX)
    a.jb(".va_loop")
    a.ret()

    # =========================================================================
    # fn_kv_store_layer(rdi=layer, rsi=pos)
    # Stores K and V for current pos into FP16 KV cache.
    # =========================================================================
    a.label("fn_kv_store_layer")
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    a.mov_r64_mem(RAX, rip("kv_layer_stride"))
    a.imul_r64_r64(RAX, RDI)
    a.add_r64_mem(RAX, rip("kv_cache_base"))
    a.mov_r64_r64(R14, RAX)           # layer_k_base
    a.mov_r64_r64(R15, RAX)
    a.add_r64_mem(R15, rip("kv_kv_stride"))  # layer_v_base

    a.mov_r64_mem(R8, rip("kv_pos_stride"))
    a.imul_r64_r64(R8, RSI)
    a.add_r64_r64(R14, R8)
    a.add_r64_r64(R15, R8)

    a.mov_r64_mem(R9, rip("kv_head_stride"))
    a.mov_r64_mem(R10, rip("m_n_kv_heads"))
    a.mov_r64_mem(R11, rip("m_head_dim"))
    a.mov_r64_mem(R12, rip("act_k"))
    a.mov_r64_mem(R13, rip("act_v"))

    a.label(".kv_store_h")
    a.xor_r32_r32(RAX, RAX)
    a.label(".kv_store_d")
    a.vmovups_y_m(YMM0, mem(R12, 0, RAX, 4))
    a.vcvtps2ph_m_y(mem(R14, 0, RAX, 2), YMM0, 0)
    a.vmovups_y_m(YMM1, mem(R13, 0, RAX, 4))
    a.vcvtps2ph_m_y(mem(R15, 0, RAX, 2), YMM1, 0)
    a.add_r64_imm(RAX, 8)
    a.cmp_r64_r64(RAX, R11)
    a.jb(".kv_store_d")

    a.lea(R12, mem(R12, 0, R11, 4))
    a.lea(R13, mem(R13, 0, R11, 4))
    a.add_r64_r64(R14, R9)
    a.add_r64_r64(R15, R9)
    a.dec_r64(R10)
    a.jnz(".kv_store_h")

    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.ret()

    # =========================================================================
    # fn_attention_heads(rdi=layer, rsi=pos, rdx=qh_start, rcx=qh_end, r8=scores_buf)
    # Computes GQA attention for query heads [qh_start, qh_end) into act_attn_out.
    # =========================================================================
    a.label("fn_attention_heads")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 72)

    a.mov_mem_r64(mem(RSP, 0), RDI)   # layer
    a.mov_mem_r64(mem(RSP, 8), RSI)   # pos
    a.mov_mem_r64(mem(RSP, 48), RCX)  # qh_end
    a.mov_mem_r64(mem(RSP, 56), R8)   # scores_buf
    a.mov_r64_r64(R12, RDX)           # qh = qh_start

    # layer_k_base, layer_v_base
    a.mov_r64_mem(RAX, rip("kv_layer_stride"))
    a.imul_r64_r64(RAX, RDI)
    a.add_r64_mem(RAX, rip("kv_cache_base"))
    a.mov_mem_r64(mem(RSP, 16), RAX)
    a.mov_r64_r64(RCX, RAX)
    a.add_r64_mem(RCX, rip("kv_kv_stride"))
    a.mov_mem_r64(mem(RSP, 24), RCX)

    # attn_scale = 1.0 / sqrt(head_dim)
    a.mov_r64_mem(R11, rip("m_head_dim"))
    a.vcvtsi2ss_r64(XMM0, XMM0, R11)
    a.vsqrtss(XMM0, XMM0, XMM0)
    a.vmovss_x_m(XMM1, rip("f32_one"))
    a.vdivss(XMM0, XMM1, XMM0)
    a.vmovss_m_x(mem(RSP, 32), XMM0)

    # gqa_ratio = n_heads / n_kv_heads
    a.mov_r64_mem(RAX, rip("m_n_heads"))
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RCX, rip("m_n_kv_heads"))
    a.div_r64(RCX)
    a.mov_mem_r64(mem(RSP, 40), RAX)

    # Loop over query heads qh = qh_start .. qh_end - 1
    a.label(".attn_qh_loop")
    a.cmp_r64_mem(R12, mem(RSP, 48))
    a.jae(".attn_done")

    a.mov_r64_r64(RAX, R12)
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RCX, mem(RSP, 40))
    a.div_r64(RCX)
    a.mov_r64_mem(RCX, rip("kv_head_stride"))
    a.imul_r64_r64(RAX, RCX)

    a.mov_r64_mem(R13, mem(RSP, 16))
    a.add_r64_r64(R13, RAX)
    a.mov_r64_mem(R14, mem(RSP, 24))
    a.add_r64_r64(R14, RAX)

    a.mov_r64_mem(R11, rip("m_head_dim"))
    a.mov_r64_r64(RBX, R12)
    a.imul_r64_r64(RBX, R11)
    a.shl_r64_imm(RBX, 2)
    a.mov_r64_r64(RBP, RBX)
    a.add_r64_mem(RBX, rip("act_q"))
    a.add_r64_mem(RBP, rip("act_attn_out"))

    a.mov_r64_mem(R8, mem(RSP, 56))  # per-thread scores_buf
    a.mov_r64_mem(R9, mem(RSP, 8))
    a.inc_r64(R9)
    a.mov_r64_mem(R10, rip("kv_pos_stride"))
    a.vmovss_x_m(XMM10, rip("f32_neg_inf"))
    a.vmovss_x_m(XMM11, mem(RSP, 32))

    a.xor_r32_r32(R15, R15)
    a.mov_r64_r64(RDI, R13)
    a.label(".attn_score_t")
    a.cmp_r64_r64(R15, R9)
    a.jae(".attn_softmax")

    a.vxorps_y(YMM0, YMM0, YMM0)
    a.xor_r32_r32(RAX, RAX)
    a.label(".attn_dot_d")
    a.vmovups_y_m(YMM1, mem(RBX, 0, RAX, 4))
    a.vcvtph2ps_y_m(YMM2, mem(RDI, 0, RAX, 2))
    a.vfmadd231ps_y(YMM0, YMM1, YMM2)
    a.add_r64_imm(RAX, 8)
    a.cmp_r64_r64(RAX, R11)
    a.jb(".attn_dot_d")

    _emit_hsum_ymm(a, YMM0, XMM1)
    a.vmulss(XMM0, XMM0, XMM11)
    a.vmovss_m_x(mem(R8, 0, R15, 4), XMM0)
    a.vmaxss(XMM10, XMM10, XMM0)

    a.add_r64_r64(RDI, R10)
    a.inc_r64(R15)
    a.jmp(".attn_score_t")

    a.label(".attn_softmax")
    a.vxorps_x(XMM12, XMM12, XMM12)
    a.xor_r32_r32(R15, R15)
    a.label(".attn_exp_t")
    a.cmp_r64_r64(R15, R9)
    a.jae(".attn_norm_t")
    a.vmovss_x_m(XMM0, mem(R8, 0, R15, 4))
    a.vsubss(XMM0, XMM0, XMM10)
    a.call("fn_expf")
    a.vmovss_m_x(mem(R8, 0, R15, 4), XMM0)
    a.vaddss(XMM12, XMM12, XMM0)
    a.inc_r64(R15)
    a.jmp(".attn_exp_t")

    a.label(".attn_norm_t")
    a.vmovss_x_m(XMM1, rip("f32_one"))
    a.vdivss(XMM12, XMM1, XMM12)
    a.xor_r32_r32(R15, R15)
    a.label(".attn_div_t")
    a.cmp_r64_r64(R15, R9)
    a.jae(".attn_v_accum")
    a.vmovss_x_m(XMM0, mem(R8, 0, R15, 4))
    a.vmulss(XMM0, XMM0, XMM12)
    a.vmovss_m_x(mem(R8, 0, R15, 4), XMM0)
    a.inc_r64(R15)
    a.jmp(".attn_div_t")

    a.label(".attn_v_accum")
    a.vxorps_y(YMM0, YMM0, YMM0)
    a.xor_r32_r32(RAX, RAX)
    a.label(".attn_z_out")
    a.vmovups_m_y(mem(RBP, 0, RAX, 4), YMM0)
    a.add_r64_imm(RAX, 8)
    a.cmp_r64_r64(RAX, R11)
    a.jb(".attn_z_out")

    a.xor_r32_r32(R15, R15)
    a.mov_r64_r64(RDI, R14)
    a.label(".attn_v_t")
    a.cmp_r64_r64(R15, R9)
    a.jae(".attn_qh_next")
    a.vbroadcastss_y_m(YMM3, mem(R8, 0, R15, 4))
    a.xor_r32_r32(RAX, RAX)
    a.label(".attn_v_d")
    a.vmovups_y_m(YMM0, mem(RBP, 0, RAX, 4))
    a.vcvtph2ps_y_m(YMM1, mem(RDI, 0, RAX, 2))
    a.vfmadd231ps_y(YMM0, YMM1, YMM3)
    a.vmovups_m_y(mem(RBP, 0, RAX, 4), YMM0)
    a.add_r64_imm(RAX, 8)
    a.cmp_r64_r64(RAX, R11)
    a.jb(".attn_v_d")
    a.add_r64_r64(RDI, R10)
    a.inc_r64(R15)
    a.jmp(".attn_v_t")

    a.label(".attn_qh_next")
    a.inc_r64(R12)
    a.jmp(".attn_qh_loop")

    a.label(".attn_done")
    a.add_r64_imm(RSP, 72)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_forward_token(rdi=tok_id, rsi=pos, rdx=compute_logits) -> rax (next_tok)
    # =========================================================================
    a.label("fn_forward_token")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 24)

    a.mov_mem_r64(mem(RSP, 0), RSI)   # pos
    a.mov_mem_r64(mem(RSP, 8), RDX)   # compute_logits

    # 1. Embed token -> act_x
    a.mov_r64_r64(RSI, RDI)           # tok_id
    a.mov_r64_mem(RDI, rip("w_token_embd"))
    a.mov_r64_mem(RDX, rip("act_x"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_embed_q8_0")

    # 2. Transformer layers L = 0 .. n_layers - 1
    a.xor_r32_r32(R12, R12)  # L = 0
    a.label(".fwd_layer_loop")
    a.cmp_r64_mem(R12, rip("m_n_layers"))
    a.jae(".fwd_layers_done")

    # R13 = &w_layers[L * LAYER_SLOTS]
    a.imul_r64_r64_imm(RAX, R12, LAYER_SLOTS * 8)
    a.lea(R13, rip("w_layers"))
    a.add_r64_r64(R13, RAX)

    # 2a. Attention RMSNorm: act_xb = rmsnorm(act_x, attn_norm)
    a.mov_r64_mem(RDI, rip("act_xb"))
    a.mov_r64_mem(RSI, rip("act_x"))
    a.mov_r64_mem(RDX, mem(R13, SLOT_ATTN_NORM * 8))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.vmovss_x_m(XMM0, rip("m_rms_eps"))
    a.call("fn_rmsnorm")

    # Quantize act_xb -> Q15 (shared across Q, K, V!)
    a.mov_r64_mem(RDI, rip("act_xb"))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_quantize_q15")

    # 2b-2d. Fused Q, K, V projections (1 barrier instead of 3!)
    a.mov_r64_r64(RDI, R13)
    a.call("fn_dispatch_qkv")

    # 2e. QK-Norm (per-head RMSNorm on Q and K before RoPE!)
    a.mov_r64_mem(R14, rip("act_q"))
    a.mov_r64_mem(R15, rip("m_n_heads"))
    a.label(".qnorm_loop")
    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R14)
    a.mov_r64_mem(RDX, mem(R13, SLOT_ATTN_Q_NORM * 8))
    a.mov_r64_mem(RCX, rip("m_head_dim"))
    a.vmovss_x_m(XMM0, rip("m_rms_eps"))
    a.call("fn_rmsnorm")
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.lea(R14, mem(R14, 0, RAX, 4))
    a.dec_r64(R15)
    a.jnz(".qnorm_loop")

    a.mov_r64_mem(R14, rip("act_k"))
    a.mov_r64_mem(R15, rip("m_n_kv_heads"))
    a.label(".knorm_loop")
    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R14)
    a.mov_r64_mem(RDX, mem(R13, SLOT_ATTN_K_NORM * 8))
    a.mov_r64_mem(RCX, rip("m_head_dim"))
    a.vmovss_x_m(XMM0, rip("m_rms_eps"))
    a.call("fn_rmsnorm")
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.lea(R14, mem(R14, 0, RAX, 4))
    a.dec_r64(R15)
    a.jnz(".knorm_loop")

    # 2f. RoPE on Q and K
    a.mov_r64_mem(RDI, rip("act_q"))
    a.mov_r64_mem(RSI, rip("m_n_heads"))
    a.mov_r64_mem(RDX, rip("m_head_dim"))
    a.mov_r64_mem(RCX, mem(RSP, 0))  # pos
    a.call("fn_rope_apply")

    a.mov_r64_mem(RDI, rip("act_k"))
    a.mov_r64_mem(RSI, rip("m_n_kv_heads"))
    a.mov_r64_mem(RDX, rip("m_head_dim"))
    a.mov_r64_mem(RCX, mem(RSP, 0))  # pos
    a.call("fn_rope_apply")

    # 2g. KV cache store + parallel GQA attention -> act_attn_out
    a.mov_r64_r64(RDI, R12)
    a.mov_r64_mem(RSI, mem(RSP, 0))
    a.call("fn_kv_store_layer")

    a.mov_r64_r64(RDI, R12)
    a.mov_r64_mem(RSI, mem(RSP, 0))
    a.call("fn_dispatch_attention")

    # 2h. Output projection: act_xb2 = W_o * act_attn_out (in_dim = q_dim, out_dim = d_model)
    a.mov_r64_mem(RCX, rip("m_n_heads"))
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.imul_r64_r64(RCX, RAX)          # q_dim
    a.mov_r64_mem(RDI, rip("act_attn_out"))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.call("fn_quantize_q15")

    a.mov_r64_mem(R8, rip("m_n_heads"))
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.imul_r64_r64(R8, RAX)           # q_dim
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_OUTPUT * 8))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("act_xb2"))
    a.mov_r64_mem(R9, rip("m_d_model"))
    a.call("fn_dispatch_matvec")

    # Residual add: act_x += act_xb2
    a.mov_r64_mem(RDI, rip("act_x"))
    a.mov_r64_mem(RSI, rip("act_xb2"))
    a.mov_r64_mem(RDX, rip("m_d_model"))
    a.call("fn_vec_add")

    # 2i. FFN RMSNorm: act_xb = rmsnorm(act_x, ffn_norm)
    a.mov_r64_mem(RDI, rip("act_xb"))
    a.mov_r64_mem(RSI, rip("act_x"))
    a.mov_r64_mem(RDX, mem(R13, SLOT_FFN_NORM * 8))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.vmovss_x_m(XMM0, rip("m_rms_eps"))
    a.call("fn_rmsnorm")

    # Quantize act_xb -> Q15 (shared across gate and up!)
    a.mov_r64_mem(RDI, rip("act_xb"))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_quantize_q15")

    # Fused Gate + Up + L1-hot SwiGLU (1 barrier instead of 2 + parallel SwiGLU!)
    a.mov_r64_r64(RDI, R13)
    a.call("fn_dispatch_gate_up_swiglu")

    # Down = W_down * act_gate -> act_xb2
    a.mov_r64_mem(RDI, rip("act_gate"))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("m_d_ff"))
    a.call("fn_quantize_q15")

    a.mov_r64_mem(RDI, mem(R13, SLOT_FFN_DOWN * 8))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("act_xb2"))
    a.mov_r64_mem(R8, rip("m_d_ff"))
    a.mov_r64_mem(R9, rip("m_d_model"))
    a.call("fn_dispatch_matvec")

    # Residual add: act_x += act_xb2
    a.mov_r64_mem(RDI, rip("act_x"))
    a.mov_r64_mem(RSI, rip("act_xb2"))
    a.mov_r64_mem(RDX, rip("m_d_model"))
    a.call("fn_vec_add")

    a.inc_r64(R12)
    a.jmp(".fwd_layer_loop")

    # 3. Output norm + LM head + argmax (only if compute_logits != 0)
    a.label(".fwd_layers_done")
    a.mov_r64_mem(RAX, mem(RSP, 8))
    a.test_r64_r64(RAX, RAX)
    a.jz(".fwd_ret_zero")

    a.mov_r64_mem(RDI, rip("act_xb"))
    a.mov_r64_mem(RSI, rip("act_x"))
    a.mov_r64_mem(RDX, rip("w_output_norm"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.vmovss_x_m(XMM0, rip("m_rms_eps"))
    a.call("fn_rmsnorm")

    a.mov_r64_mem(RDI, rip("act_xb"))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_quantize_q15")

    a.mov_r64_mem(RDI, rip("w_output"))
    a.mov_r64_mem(RSI, rip("act_q15"))
    a.mov_r64_mem(RDX, rip("act_q15_scales"))
    a.mov_r64_mem(RCX, rip("act_logits"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.mov_r64_mem(R9, rip("tok_count"))
    a.call("fn_dispatch_matvec")

    # Greedy argmax over act_logits[0..tok_count-1]
    a.mov_r64_mem(RDI, rip("act_logits"))
    a.mov_r64_mem(RCX, rip("tok_count"))
    a.xor_r32_r32(RAX, RAX)           # best_idx = 0
    a.vmovss_x_m(XMM0, mem(RDI, 0))   # best_val = logits[0]
    a.mov_r32_imm32(RDX, 1)           # i = 1
    a.label(".argmax_loop")
    a.cmp_r64_r64(RDX, RCX)
    a.jae(".fwd_ret")
    a.vmovss_x_m(XMM1, mem(RDI, 0, RDX, 4))
    a.vucomiss(XMM1, XMM0)
    a.jbe(".argmax_next")
    a.vmovss_x_x_x(XMM0, XMM0, XMM1)
    a.mov_r64_r64(RAX, RDX)
    a.label(".argmax_next")
    a.inc_r64(RDX)
    a.jmp(".argmax_loop")

    a.label(".fwd_ret_zero")
    a.xor_r32_r32(RAX, RAX)

    a.label(".fwd_ret")
    a.add_r64_imm(RSP, 24)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()
