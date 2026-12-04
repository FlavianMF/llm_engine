"""Stage 2B CPU AVX2/FMA/F16C MoE expert kernels (IQ3_S, IQ4_XS, Q6_K) for DDR5 cold experts."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2, XMM3, XMM4, XMM5, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15,
    YMM0, YMM1, YMM2, YMM12, YMM13, YMM14, YMM15,
    mem, rip,
)
from moe_tables import sign8_xor_lut_bytes
from kernels_emit import _emit_hsum_ymm


def alloc_moe_cpu_state(st):
    """Allocate RW state fields for multi-threaded CPU MoE expert dispatch."""
    st.alloc("mc_w_gate", 8)
    st.alloc("mc_w_up", 8)
    st.alloc("mc_w_down", 8)
    st.alloc("mc_down_ttype", 8)
    st.alloc("mc_gate_row_bytes", 8)
    st.alloc("mc_down_row_bytes", 8)
    st.alloc("mc_gate_exp_bytes", 8)
    st.alloc("mc_down_exp_bytes", 8)


def emit_moe_cpu_kernels(a: Assembler, ro):
    """Emit AVX2/FMA/F16C dot products for IQ3_S, IQ4_XS, Q6_K and thread-pool slice workers."""
    # Rodata LUTs (ro_iq3s_grid and ro_kvalues_iq4nl are already registered by hybrid_runtime_emit)
    ro.add_bytes("ro_sign8_xor", sign8_xor_lut_bytes(), align=32)
    ro.add_bytes("ro_mask_0f_16", bytes([0x0F] * 16), align=16)

    # Scalar expf constants for SiLU (also used if kernels_emit is not linked)
    ro.add_bytes("mc_f32_one", struct.pack("<f", 1.0), align=16)
    ro.add_bytes("mc_f32_neg_zero", struct.pack("<I", 0x80000000), align=16)
    ro.add_bytes("mc_f32_exp_hi", struct.pack("<f", 88.0), align=16)
    ro.add_bytes("mc_f32_exp_lo", struct.pack("<f", -88.0), align=16)
    ro.add_bytes("mc_f32_inv_ln2", struct.pack("<f", 1.4426950408889634), align=16)
    ro.add_bytes("mc_f32_ln2", struct.pack("<f", 0.6931471805599453), align=16)
    ro.add_bytes("mc_f32_exp_c2", struct.pack("<f", 0.5), align=16)
    ro.add_bytes("mc_f32_exp_c3", struct.pack("<f", 0.16666667), align=16)
    ro.add_bytes("mc_f32_exp_c4", struct.pack("<f", 0.041666668), align=16)
    ro.add_bytes("mc_f32_exp_c5", struct.pack("<f", 0.008333334), align=16)
    ro.add_bytes("mc_f32_exp_c6", struct.pack("<f", 0.0013888889), align=16)

    # =========================================================================
    # fn_mc_expf(xmm0=x) -> xmm0 = expf(x)
    # =========================================================================
    a.label("fn_mc_expf")
    a.vmovss_x_m(XMM1, rip("mc_f32_exp_hi"))
    a.vminss(XMM0, XMM0, XMM1)
    a.vmovss_x_m(XMM1, rip("mc_f32_exp_lo"))
    a.vmaxss(XMM0, XMM0, XMM1)
    a.vmulss_m(XMM1, XMM0, rip("mc_f32_inv_ln2"))
    a.vcvtss2si_r32(RAX, XMM1)
    a.vcvtsi2ss_r32(XMM2, XMM2, RAX)
    a.vmulss_m(XMM2, XMM2, rip("mc_f32_ln2"))
    a.vsubss(XMM0, XMM0, XMM2)
    a.vmovss_x_m(XMM1, rip("mc_f32_exp_c6"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("mc_f32_exp_c5"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("mc_f32_exp_c4"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("mc_f32_exp_c3"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("mc_f32_exp_c2"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("mc_f32_one"))
    a.vmulss(XMM1, XMM1, XMM0)
    a.vaddss_m(XMM1, XMM1, rip("mc_f32_one"))
    a.add_r32_imm(RAX, 127)
    a.shl_r32_imm(RAX, 23)
    a.vmovd_x_r32(XMM2, RAX)
    a.vmulss(XMM0, XMM1, XMM2)
    a.ret()

    # =========================================================================
    # fn_dot_iq3_s_f32(rdi=row_ptr, rsi=x_f32, rdx=n_blocks) -> xmm0 (f32)
    # AVX2/FMA/F16C dot product for IQ3_S (110B per 256 elements).
    # =========================================================================
    a.label("fn_dot_iq3_s_f32")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.vxorps_y(YMM15, YMM15, YMM15)  # total acc
    a.lea(R12, rip("ro_iq3s_grid"))
    a.lea(R13, rip("ro_sign8_xor"))

    a.label(".diq3_blk")
    a.test_r64_r64(RDX, RDX)
    a.jz(".diq3_done")
    a.prefetchnta(mem(RDI, 220))

    # fd = cvtph2ps(u16[rdi]) -> xmm14
    a.vcvtph2ps_x_m(XMM14, mem(RDI, 0))

    # Unroll 8 sub-blocks of 32 elements (s = 0..7)
    for s in range(8):
        # db = fd * float(1 + 2 * nibble(scales[s>>1])) -> ymm13
        a.movzx_r64_mem8(RAX, mem(RDI, 106 + (s >> 1)))
        if s & 1:
            a.shr_r32_imm(RAX, 4)
        else:
            a.and_r32_imm(RAX, 15)
        a.lea(RAX, mem(RAX, 1, RAX, 1))  # 1 + 2 * nib
        a.vcvtsi2ss_r32(XMM13, XMM13, RAX)
        a.vmulss(XMM13, XMM13, XMM14)
        a.vbroadcastss_y_x(YMM13, XMM13)

        # qh_byte = u8[rdi + 66 + s] -> r11
        a.movzx_r64_mem8(R11, mem(RDI, 66 + s))
        a.vxorps_y(YMM12, YMM12, YMM12)

        for l in range(4):
            # idx1 = qs[s*8 + 2*l] | ((qh << (8 - 2*l)) & 256)
            a.movzx_r64_mem8(R8, mem(RDI, 2 + s * 8 + 2 * l))
            a.mov_r32_r32(R9, R11)
            a.shl_r32_imm(R9, 8 - 2 * l)
            a.and_r32_imm(R9, 256)
            a.or_r64_r64(R8, R9)
            a.mov_r32_mem(R10, mem(R12, 0, R8, 4))  # g0

            # idx2 = qs[s*8 + 2*l + 1] | ((qh << (7 - 2*l)) & 256)
            a.movzx_r64_mem8(R8, mem(RDI, 2 + s * 8 + 2 * l + 1))
            a.mov_r32_r32(R9, R11)
            a.shl_r32_imm(R9, 7 - 2 * l)
            a.and_r32_imm(R9, 256)
            a.or_r64_r64(R8, R9)
            a.mov_r32_mem(RBX, mem(R12, 0, R8, 4))  # g1

            # Pack g0, g1 into low 8 bytes of xmm0 -> 8 f32s in ymm0
            a.vmovd_x_r32(XMM0, R10)
            a.vpinsrd_x_r32(XMM0, XMM0, RBX, 1)
            a.vpmovzxbd_y_x(YMM0, XMM0)
            a.vcvtdq2ps_y(YMM0, YMM0)

            # Apply 8 sign bits via ro_sign8_xor[signs[s*4+l] * 32]
            a.movzx_r64_mem8(R8, mem(RDI, 74 + s * 4 + l))
            a.shl_r64_imm(R8, 5)
            a.vxorps_y_m(YMM0, YMM0, mem(R13, 0, R8, 1))

            # FMA with x_f32[s*32 + l*8]
            a.vfmadd231ps_y_m(YMM12, YMM0, mem(RSI, (s * 32 + l * 8) * 4))

        a.vfmadd231ps_y(YMM15, YMM12, YMM13)

    a.add_r64_imm(RDI, 110)
    a.add_r64_imm(RSI, 1024)
    a.dec_r64(RDX)
    a.jmp(".diq3_blk")

    a.label(".diq3_done")
    _emit_hsum_ymm(a, YMM15, XMM1)
    a.vmovss_x_x_x(XMM0, XMM15, XMM15)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_dot_iq4_xs_f32(rdi=row_ptr, rsi=x_f32, rdx=n_blocks) -> xmm0 (f32)
    # AVX2/FMA/F16C dot product for IQ4_XS (136B per 256 elements) via vpshufb!
    # =========================================================================
    a.label("fn_dot_iq4_xs_f32")
    a.vxorps_y(YMM15, YMM15, YMM15)
    a.vmovdqu_x_m(XMM11, rip("ro_kvalues_iq4nl"))
    a.vmovdqu_x_m(XMM10, rip("ro_mask_0f_16"))

    a.label(".diq4_blk")
    a.test_r64_r64(RDX, RDX)
    a.jz(".diq4_done")
    a.prefetchnta(mem(RDI, 272))

    a.vcvtph2ps_x_m(XMM14, mem(RDI, 0))   # fd
    a.movzx_r64_mem16(R10, mem(RDI, 2))   # scales_h (u16)

    for ib in range(8):
        # ls = ((scales_l[ib>>1] >> 4*(ib&1)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)
        a.movzx_r64_mem8(RAX, mem(RDI, 4 + (ib >> 1)))
        if ib & 1:
            a.shr_r32_imm(RAX, 4)
        else:
            a.and_r32_imm(RAX, 15)
        a.mov_r32_r32(RCX, R10)
        if ib > 0:
            a.shr_r32_imm(RCX, 2 * ib)
        a.and_r32_imm(RCX, 3)
        a.shl_r32_imm(RCX, 4)
        a.or_r64_r64(RAX, RCX)
        a.sub_r32_imm(RAX, 32)
        a.vcvtsi2ss_r32(XMM13, XMM13, RAX)
        a.vmulss(XMM13, XMM13, XMM14)
        a.vbroadcastss_y_x(YMM13, XMM13)

        # Load 16 bytes qs[ib*16..ib*16+15]
        a.vmovdqu_x_m(XMM0, mem(RDI, 8 + ib * 16))

        # Low nibbles -> 16 signed int8s via vpshufb
        a.vpand_x(XMM1, XMM0, XMM10)
        a.vpshufb_x(XMM1, XMM11, XMM1)
        a.vpmovsxbd_y_x(YMM2, XMM1)
        a.vcvtdq2ps_y(YMM2, YMM2)
        a.vmulps_y_m(YMM12, YMM2, mem(RSI, ib * 128 + 0))
        a.vpsrldq_x(XMM1, XMM1, 8)
        a.vpmovsxbd_y_x(YMM2, XMM1)
        a.vcvtdq2ps_y(YMM2, YMM2)
        a.vfmadd231ps_y_m(YMM12, YMM2, mem(RSI, ib * 128 + 32))

        # High nibbles -> 16 signed int8s via vpshufb
        a.vpsrlw_x(XMM0, XMM0, 4)
        a.vpand_x(XMM0, XMM0, XMM10)
        a.vpshufb_x(XMM0, XMM11, XMM0)
        a.vpmovsxbd_y_x(YMM2, XMM0)
        a.vcvtdq2ps_y(YMM2, YMM2)
        a.vfmadd231ps_y_m(YMM12, YMM2, mem(RSI, ib * 128 + 64))
        a.vpsrldq_x(XMM0, XMM0, 8)
        a.vpmovsxbd_y_x(YMM2, XMM0)
        a.vcvtdq2ps_y(YMM2, YMM2)
        a.vfmadd231ps_y_m(YMM12, YMM2, mem(RSI, ib * 128 + 96))

        a.vfmadd231ps_y(YMM15, YMM12, YMM13)

    a.add_r64_imm(RDI, 136)
    a.add_r64_imm(RSI, 1024)
    a.dec_r64(RDX)
    a.jmp(".diq4_blk")

    a.label(".diq4_done")
    _emit_hsum_ymm(a, YMM15, XMM1)
    a.vmovss_x_x_x(XMM0, XMM15, XMM15)
    a.ret()

    # =========================================================================
    # fn_dot_q6_k_f32(rdi=row_ptr, rsi=x_f32, rdx=n_blocks) -> xmm0 (f32)
    # Exact FMA dot product for Q6_K (210B per 256 elements, used on blk.34/38/39).
    # =========================================================================
    a.label("fn_dot_q6_k_f32")
    a.push(RBX)
    a.push(R12)
    a.vxorps_x(XMM15, XMM15, XMM15)  # total acc

    a.label(".dq6_blk")
    a.test_r64_r64(RDX, RDX)
    a.jz(".dq6_done")
    a.prefetchnta(mem(RDI, 420))
    a.vcvtph2ps_x_m(XMM14, mem(RDI, 208))  # fd

    # Two halves h = 0, 1
    a.xor_r32_r32(R12, R12)  # h = 0
    a.label(".dq6_half")
    a.cmp_r64_imm(R12, 2)
    a.jae(".dq6_nextblk")

    # r8 = ql = rdi + h*64, r9 = qh = rdi + 128 + h*32, r10 = sc = rdi + 192 + h*8, r11 = xh = rsi + h*512
    a.mov_r64_r64(R8, R12);  a.shl_r64_imm(R8, 6);  a.add_r64_r64(R8, RDI)
    a.mov_r64_r64(R9, R12);  a.shl_r64_imm(R9, 5);  a.lea(R9, mem(RDI, 128, R9, 1))
    a.mov_r64_r64(R10, R12); a.shl_r64_imm(R10, 3); a.lea(R10, mem(RDI, 192, R10, 1))
    a.mov_r64_r64(R11, R12); a.shl_r64_imm(R11, 9); a.add_r64_r64(R11, RSI)

    a.vxorps_x(XMM12, XMM12, XMM12)  # half sum
    a.xor_r32_r32(RCX, RCX)          # l = 0..31
    a.label(".dq6_l")
    a.cmp_r64_imm(RCX, 32)
    a.jae(".dq6_half_end")

    # is = l >> 4 -> rbx
    a.mov_r64_r64(RBX, RCX)
    a.shr_r64_imm(RBX, 4)

    # qh_b = u8[r9 + l] -> rax (keep in xmm5? no, use stack/reg! RAX=ql0, wait we have RAX!)
    # Let's do q1..q4 sequentially reusing RAX:
    # q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32
    a.movzx_r64_mem8(RAX, mem(R8, 0, RCX, 1))
    a.and_r32_imm(RAX, 15)
    a.push(RDX)
    a.movzx_r64_mem8(RDX, mem(R9, 0, RCX, 1))  # qh_b
    # q1
    a.push(R12)
    a.mov_r32_r32(R12, RDX); a.and_r32_imm(R12, 3); a.shl_r32_imm(R12, 4); a.or_r64_r64(RAX, R12)
    a.sub_r32_imm(RAX, 32)
    a.vcvtsi2ss_r32(XMM0, XMM0, RAX)
    a.movsx_r64_mem8(RAX, mem(R10, 0, RBX, 1))
    a.vcvtsi2ss_r32(XMM1, XMM1, RAX)
    a.vmulss(XMM0, XMM0, XMM1)
    a.vfmadd231ss_m(XMM12, XMM0, mem(R11, 0, RCX, 4))

    # q2 = ((ql[l+32] & 0xF) | (((qh_b >> 2) & 3) << 4)) - 32
    a.movzx_r64_mem8(RAX, mem(R8, 32, RCX, 1))
    a.and_r32_imm(RAX, 15)
    a.mov_r32_r32(R12, RDX); a.shr_r32_imm(R12, 2); a.and_r32_imm(R12, 3); a.shl_r32_imm(R12, 4); a.or_r64_r64(RAX, R12)
    a.sub_r32_imm(RAX, 32)
    a.vcvtsi2ss_r32(XMM0, XMM0, RAX)
    a.movsx_r64_mem8(RAX, mem(R10, 2, RBX, 1))
    a.vcvtsi2ss_r32(XMM1, XMM1, RAX)
    a.vmulss(XMM0, XMM0, XMM1)
    a.vfmadd231ss_m(XMM12, XMM0, mem(R11, 128, RCX, 4))

    # q3 = ((ql[l] >> 4) | (((qh_b >> 4) & 3) << 4)) - 32
    a.movzx_r64_mem8(RAX, mem(R8, 0, RCX, 1))
    a.shr_r32_imm(RAX, 4)
    a.mov_r32_r32(R12, RDX); a.shr_r32_imm(R12, 4); a.and_r32_imm(R12, 3); a.shl_r32_imm(R12, 4); a.or_r64_r64(RAX, R12)
    a.sub_r32_imm(RAX, 32)
    a.vcvtsi2ss_r32(XMM0, XMM0, RAX)
    a.movsx_r64_mem8(RAX, mem(R10, 4, RBX, 1))
    a.vcvtsi2ss_r32(XMM1, XMM1, RAX)
    a.vmulss(XMM0, XMM0, XMM1)
    a.vfmadd231ss_m(XMM12, XMM0, mem(R11, 256, RCX, 4))

    # q4 = ((ql[l+32] >> 4) | ((qh_b >> 6) << 4)) - 32
    a.movzx_r64_mem8(RAX, mem(R8, 32, RCX, 1))
    a.shr_r32_imm(RAX, 4)
    a.mov_r32_r32(R12, RDX); a.shr_r32_imm(R12, 6); a.shl_r32_imm(R12, 4); a.or_r64_r64(RAX, R12)
    a.sub_r32_imm(RAX, 32)
    a.vcvtsi2ss_r32(XMM0, XMM0, RAX)
    a.movsx_r64_mem8(RAX, mem(R10, 6, RBX, 1))
    a.vcvtsi2ss_r32(XMM1, XMM1, RAX)
    a.vmulss(XMM0, XMM0, XMM1)
    a.vfmadd231ss_m(XMM12, XMM0, mem(R11, 384, RCX, 4))

    a.pop(R12)
    a.pop(RDX)
    a.inc_r64(RCX)
    a.jmp(".dq6_l")

    a.label(".dq6_half_end")
    a.vfmadd231ss(XMM15, XMM12, XMM14)
    a.inc_r64(R12)
    a.jmp(".dq6_half")

    a.label(".dq6_nextblk")
    a.add_r64_imm(RDI, 210)
    a.add_r64_imm(RSI, 1024)
    a.dec_r64(RDX)
    a.jmp(".dq6_blk")

    a.label(".dq6_done")
    a.vmovss_x_x_x(XMM0, XMM15, XMM15)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_moe_cpu_gate_up_slice(rdi=idx_start, rsi=idx_end)
    # idx in [0 .. topk * d_ff_exp): k = idx / d_ff_exp, r = idx % d_ff_exp.
    # Computes h_exp_hidden[idx] = silu(dot_iq3_s(W_gate[e_k, r], h_xb)) * dot_iq3_s(W_up[e_k, r], h_xb)
    # =========================================================================
    a.label("fn_moe_cpu_gate_up_slice")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=gate_val, [rsp+4]=up_val, RSP%16==0

    a.mov_r64_r64(R12, RDI)  # idx = idx_start
    a.mov_r64_r64(R13, RSI)  # idx_end
    a.mov_r64_mem(R14, rip("m_d_model"))
    a.shr_r64_imm(R14, 8)    # n_blocks = d_model / 256

    a.label(".mcgu_loop")
    a.cmp_r64_r64(R12, R13)
    a.jae(".mcgu_done")

    # k = idx / d_ff_exp, r = idx % d_ff_exp
    a.mov_r64_r64(RAX, R12)
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.div_r64(RCX)  # RAX = k, RDX = r

    # eid = u32[h_topk_ids + k*4]
    a.mov_r64_mem(R8, rip("h_topk_ids"))
    a.mov_r32_mem(RBX, mem(R8, 0, RAX, 4))  # eid

    # offset = eid * mc_gate_exp_bytes + r * mc_gate_row_bytes -> R15
    a.mov_r64_mem(R15, rip("mc_gate_exp_bytes"))
    a.imul_r64_r64(R15, RBX)
    a.mov_r64_mem(RBP, rip("mc_gate_row_bytes"))
    a.imul_r64_r64(RBP, RDX)
    a.add_r64_r64(R15, RBP)

    # Gate dot
    a.mov_r64_mem(RDI, rip("mc_w_gate"))
    a.add_r64_r64(RDI, R15)
    a.mov_r64_mem(RSI, rip("h_xb"))
    a.mov_r64_r64(RDX, R14)
    a.call("fn_dot_iq3_s_f32")
    a.vmovss_m_x(mem(RSP, 0), XMM0)

    # Up dot
    a.mov_r64_mem(RDI, rip("mc_w_up"))
    a.add_r64_r64(RDI, R15)
    a.mov_r64_mem(RSI, rip("h_xb"))
    a.mov_r64_r64(RDX, R14)
    a.call("fn_dot_iq3_s_f32")
    a.vmovss_m_x(mem(RSP, 4), XMM0)

    # SwiGLU: silu(g) * u = (g / (1 + exp(-g))) * u
    a.vmovss_x_m(XMM0, mem(RSP, 0))
    a.vmovss_x_m(XMM1, rip("mc_f32_neg_zero"))
    a.vxorps_x(XMM0, XMM0, XMM1)  # -g
    a.call("fn_mc_expf")          # exp(-g)
    a.vaddss_m(XMM0, XMM0, rip("mc_f32_one"))
    a.vmovss_x_m(XMM1, mem(RSP, 0))
    a.vdivss(XMM1, XMM1, XMM0)
    a.vmulss_m(XMM1, XMM1, mem(RSP, 4))

    a.mov_r64_mem(R8, rip("h_exp_hidden"))
    a.vmovss_m_x(mem(R8, 0, R12, 4), XMM1)

    a.inc_r64(R12)
    a.jmp(".mcgu_loop")

    a.label(".mcgu_done")
    a.add_r64_imm(RSP, 24)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_moe_cpu_down_slice(rdi=row_start, rsi=row_end)
    # Loop-swapped sequential streaming:
    #   Zero h_moe_out[row_start..row_end) once (L1d-hot), then outer loop over
    #   k = 0..topk-1 and inner loop streaming contiguously through W_down[e_k, r]!
    # Supports IQ4_XS (ttype=23) and Q6_K (ttype=14).
    # =========================================================================
    a.label("fn_moe_cpu_down_slice")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 40)  # [rsp+0]=w_f32, [rsp+8]=x_ptr, [rsp+16]=row_start, [rsp+24]=row_end, RSP%16==0

    a.mov_mem_r64(mem(RSP, 16), RDI)  # row_start
    a.mov_mem_r64(mem(RSP, 24), RSI)  # row_end
    a.mov_r64_mem(R14, rip("m_d_ff_exp"))
    a.shr_r64_imm(R14, 8)             # n_blocks = d_ff_exp / 256

    # Zero h_moe_out[row_start .. row_end)
    a.mov_r64_mem(R8, rip("h_moe_out"))
    a.mov_r64_r64(RCX, RDI)
    a.label(".mcdn_zero")
    a.cmp_r64_r64(RCX, RSI)
    a.jae(".mcdn_zero_done")
    a.mov_mem32_imm32(mem(R8, 0, RCX, 4), 0)
    a.inc_r64(RCX)
    a.jmp(".mcdn_zero")
    a.label(".mcdn_zero_done")

    # Outer loop: k = 0 .. m_n_experts_used - 1 (RBP)
    a.xor_r32_r32(RBP, RBP)
    a.label(".mcdn_k")
    a.cmp_r64_mem(RBP, rip("m_n_experts_used"))
    a.jae(".mcdn_done")

    # Save w = h_topk_w[k] at [rsp+0]
    a.mov_r64_mem(R8, rip("h_topk_w"))
    a.mov_r32_mem(RAX, mem(R8, 0, RBP, 4))
    a.mov_mem_r32(mem(RSP, 0), RAX)

    # Save x_ptr = h_exp_hidden + k * d_ff_exp * 4 at [rsp+8]
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RAX, RBP)
    a.shl_r64_imm(RAX, 2)
    a.add_r64_mem(RAX, rip("h_exp_hidden"))
    a.mov_mem_r64(mem(RSP, 8), RAX)

    # R15 = W_down[eid, row_start]
    a.mov_r64_mem(R8, rip("h_topk_ids"))
    a.mov_r32_mem(RBX, mem(R8, 0, RBP, 4))  # eid
    a.mov_r64_mem(R15, rip("mc_down_exp_bytes"))
    a.imul_r64_r64(R15, RBX)
    a.mov_r64_mem(RAX, rip("mc_down_row_bytes"))
    a.mov_r64_mem(RCX, mem(RSP, 16))
    a.imul_r64_r64(RAX, RCX)
    a.add_r64_r64(R15, RAX)
    a.add_r64_mem(R15, rip("mc_w_down"))

    # Inner loop: r = row_start .. row_end - 1 (R12..R13), contiguous sequential stream!
    a.mov_r64_mem(R12, mem(RSP, 16))
    a.mov_r64_mem(R13, mem(RSP, 24))
    a.mov_r64_mem(RBX, rip("mc_down_row_bytes"))

    a.label(".mcdn_row")
    a.cmp_r64_r64(R12, R13)
    a.jae(".mcdn_k_next")

    a.mov_r64_r64(RDI, R15)
    a.mov_r64_mem(RSI, mem(RSP, 8))
    a.mov_r64_r64(RDX, R14)
    a.cmp_mem64_imm(rip("mc_down_ttype"), 14)
    a.je(".mcdn_q6k")
    a.call("fn_dot_iq4_xs_f32")
    a.jmp(".mcdn_accum")
    a.label(".mcdn_q6k")
    a.call("fn_dot_q6_k_f32")

    a.label(".mcdn_accum")
    a.mov_r64_mem(R8, rip("h_moe_out"))
    a.vmovss_x_m(XMM1, mem(RSP, 0))
    a.vmovss_x_m(XMM2, mem(R8, 0, R12, 4))
    a.vfmadd231ss(XMM2, XMM0, XMM1)
    a.vmovss_m_x(mem(R8, 0, R12, 4), XMM2)

    a.add_r64_r64(R15, RBX)
    a.inc_r64(R12)
    a.jmp(".mcdn_row")

    a.label(".mcdn_k_next")
    a.inc_r64(RBP)
    a.jmp(".mcdn_k")

    a.label(".mcdn_done")
    a.add_r64_imm(RSP, 40)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()
