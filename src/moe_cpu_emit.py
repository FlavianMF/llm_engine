"""Stage 3 CPU AVX2/FMA/F16C Q15 4-row-tiled MoE expert kernels (IQ3_S, IQ4_XS, Q6_K)."""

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
from moe_tables import sign8_i16_lut_bytes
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
    # Q15 quantized activation pointers (carved from pinned h_staging)
    st.alloc("mc_xb_q15", 8)
    st.alloc("mc_xb_scales", 8)
    st.alloc("mc_hidden_q15", 8)
    st.alloc("mc_hidden_scales", 8)
    # Slice 3: Batched expert-grouped prefill arena pointers (host RAM, zero VRAM)
    st.alloc("pf_x", 8)
    st.alloc("pf_xb", 8)
    st.alloc("pf_shexp", 8)
    st.alloc("pf_moe_out", 8)
    st.alloc("pf_ids", 8)
    st.alloc("pf_w", 8)
    st.alloc("pf_xb_q15", 8)
    st.alloc("pf_xb_scales", 8)
    st.alloc("pf_hidden", 8)
    st.alloc("pf_hid_q15", 8)
    st.alloc("pf_hid_scales", 8)
    st.alloc("pf_down_pair", 8)
    st.alloc("pf_exp_cnt", 8)
    st.alloc("pf_exp_off", 8)
    st.alloc("pf_active_exps", 8)
    st.alloc("pf_pairs", 8)
    st.alloc("pf_n_active", 8)


def emit_moe_cpu_kernels(a: Assembler, ro):
    """Emit Q15 quantizer, 4-row AVX2 vpmaddwd kernels for IQ3_S/IQ4_XS/Q6_K, and slice workers."""
    # Rodata LUTs (ro_iq3s_grid and ro_kvalues_iq4nl are registered by hybrid_runtime_emit)
    ro.add_bytes("ro_sign8_i16", sign8_i16_lut_bytes(), align=32)
    ro.add_bytes("ro_mask_0f_32", bytes([0x0F] * 32), align=32)
    ro.add_bytes("ro_mask_03_32", bytes([0x03] * 32), align=32)
    ro.add_bytes("ro_q6k_32", struct.pack("<16h", *([32] * 16)), align=32)

    # Q15 quantizer & SiLU constants
    ro.add_bytes("mc_f32_abs_mask_8", struct.pack("<8I", *([0x7FFFFFFF] * 8)), align=32)
    ro.add_bytes("mc_f32_32767", struct.pack("<f", 32767.0), align=16)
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
    # fn_mc_quantize_q15(rdi=src_f32, rsi=dst_i16, rdx=dst_scales_f32, rcx=dim)
    # Quantizes 32-element blocks to Q15 int16 + f32 scale.
    # =========================================================================
    a.label("fn_mc_quantize_q15")
    a.shr_r64_imm(RCX, 5)  # n_blocks = dim / 32
    a.vmovups_y_m(YMM7, rip("mc_f32_abs_mask_8"))
    a.vmovss_x_m(XMM8, rip("mc_f32_32767"))
    a.vxorps_x(XMM9, XMM9, XMM9)

    a.label(".mcq15_blk")
    a.vmovups_y_m(YMM0, mem(RDI, 0))
    a.vmovups_y_m(YMM1, mem(RDI, 32))
    a.vmovups_y_m(YMM2, mem(RDI, 64))
    a.vmovups_y_m(YMM3, mem(RDI, 96))

    a.vandps_y(YMM4, YMM0, YMM7)
    a.vandps_y(YMM5, YMM1, YMM7)
    a.vmaxps_y(YMM4, YMM4, YMM5)
    a.vandps_y(YMM5, YMM2, YMM7)
    a.vmaxps_y(YMM4, YMM4, YMM5)
    a.vandps_y(YMM5, YMM3, YMM7)
    a.vmaxps_y(YMM4, YMM4, YMM5)

    a.vextractf128(XMM5, YMM4, 1)
    a.vmaxps_x(XMM4, XMM4, XMM5)
    a.vmovhlps(XMM5, XMM5, XMM4)
    a.vmaxps_x(XMM4, XMM4, XMM5)
    a.vmovshdup_x(XMM5, XMM4)
    a.vmaxss(XMM4, XMM4, XMM5)

    a.vucomiss(XMM4, XMM9)
    a.je(".mcq15_zero")
    a.vdivss(XMM5, XMM4, XMM8)
    a.vdivss(XMM6, XMM8, XMM4)
    a.jmp(".mcq15_store_sc")
    a.label(".mcq15_zero")
    a.vxorps_x(XMM5, XMM5, XMM5)
    a.vxorps_x(XMM6, XMM6, XMM6)

    a.label(".mcq15_store_sc")
    a.vmovss_m_x(mem(RDX), XMM5)
    a.vbroadcastss_y_x(YMM6, XMM6)

    a.vmulps_y(YMM0, YMM0, YMM6)
    a.vmulps_y(YMM1, YMM1, YMM6)
    a.vcvtps2dq_y(YMM0, YMM0)
    a.vcvtps2dq_y(YMM1, YMM1)
    a.vpackssdw_y(YMM0, YMM0, YMM1)
    a.vpermq_y(YMM0, YMM0, 0xD8)
    a.vmovdqu_m_y(mem(RSI, 0), YMM0)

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
    a.jnz(".mcq15_blk")
    a.ret()

    # =========================================================================
    # fn_dot4_iq3_s_q15(rdi=row0, rsi=row_bytes, rdx=x_q15, rcx=x_scales, r8=n_blocks)
    #   -> xmm0..xmm3 (4 f32 dot products)
    # 4-row-tiled AVX2 vpsignw + vpmaddwd microkernel for IQ3_S (110B / 256 elems).
    # =========================================================================
    a.label("fn_dot4_iq3_s_q15")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    a.mov_r64_r64(R10, RDI)
    a.lea(R11, mem(R10, 0, RSI, 1))
    a.lea(R12, mem(R11, 0, RSI, 1))
    a.lea(R13, mem(R12, 0, RSI, 1))
    a.mov_r64_r64(RSI, RDX)       # x_q15
    a.mov_r64_r64(RDI, RCX)       # x_scales
    a.mov_r64_r64(RBP, R8)        # n_blocks
    a.lea(R14, rip("ro_iq3s_grid"))
    a.lea(R15, rip("ro_sign8_i16"))

    a.vxorps_y(YMM0, YMM0, YMM0)
    a.vxorps_y(YMM1, YMM1, YMM1)
    a.vxorps_y(YMM2, YMM2, YMM2)
    a.vxorps_y(YMM3, YMM3, YMM3)

    a.label(".d4iq3_blk")
    a.test_r64_r64(RBP, RBP)
    a.jz(".d4iq3_done")

    a.prefetchnta(mem(R10, 220))
    a.prefetchnta(mem(R11, 220))
    a.prefetchnta(mem(R12, 220))
    a.prefetchnta(mem(R13, 220))

    # Load 4 rows' f16 block scales once per 256-element block
    a.vcvtph2ps_x_m(XMM7, mem(R10, 0))
    a.vcvtph2ps_x_m(XMM8, mem(R11, 0))
    a.vcvtph2ps_x_m(XMM9, mem(R12, 0))
    a.vcvtph2ps_x_m(XMM10, mem(R13, 0))

    for s in range(8):
        # Load Q15 activations & scale ONCE for all 4 rows
        a.vmovdqu_y_m(YMM4, mem(RSI, s * 64 + 0))
        a.vmovdqu_y_m(YMM5, mem(RSI, s * 64 + 32))
        a.vmovss_x_m(XMM6, mem(RDI, s * 4))

        for rk, acc, fdk in (
            (R10, YMM0, XMM7),
            (R11, YMM1, XMM8),
            (R12, YMM2, XMM9),
            (R13, YMM3, XMM10),
        ):
            a.movzx_r64_mem8(R8, mem(rk, 66 + s))
            a.shl_r32_imm(R8, 8)  # bit 8 = qh[0]

            for half in range(2):
                # Pack 4 grid u32s as two u64s -> vmovq + vpinsrq (cuts Port-5 transfers 2x)
                for pair_idx in range(2):
                    j0 = pair_idx * 2
                    j1 = j0 + 1
                    a.movzx_r64_mem8(RAX, mem(rk, 2 + s * 8 + half * 4 + j0))
                    a.mov_r32_r32(RCX, R8)
                    a.and_r32_imm(RCX, 256)
                    a.or_r64_r64(RAX, RCX)
                    a.mov_r32_mem(RDX, mem(R14, 0, RAX, 4))  # g_{j0}
                    a.shr_r32_imm(R8, 1)

                    a.movzx_r64_mem8(RAX, mem(rk, 2 + s * 8 + half * 4 + j1))
                    a.mov_r32_r32(RCX, R8)
                    a.and_r32_imm(RCX, 256)
                    a.or_r64_r64(RAX, RCX)
                    a.mov_r32_mem(RBX, mem(R14, 0, RAX, 4))  # g_{j1}
                    if not (half == 1 and pair_idx == 1):
                        a.shr_r32_imm(R8, 1)

                    a.shl_r64_imm(RBX, 32)
                    a.or_r64_r64(RDX, RBX)
                    if pair_idx == 0:
                        a.vmovq_x_r64(XMM11, RDX)
                    else:
                        a.vpinsrq_x_r64(XMM11, XMM11, RDX, 1)

                a.vpmovzxbw_y_x(YMM11, XMM11)
                a.movzx_r64_mem8(RAX, mem(rk, 74 + s * 4 + half * 2))
                a.shl_r64_imm(RAX, 4)
                a.vmovdqu_x_m(XMM12, mem(R15, 0, RAX, 1))
                a.movzx_r64_mem8(RDX, mem(rk, 74 + s * 4 + half * 2 + 1))
                a.shl_r64_imm(RDX, 4)
                a.vinserti128_y_m(YMM12, YMM12, mem(R15, 0, RDX, 1), 1)
                a.vpsignw_y(YMM11, YMM11, YMM12)
                if half == 0:
                    a.vpmaddwd_y(YMM13, YMM11, YMM4)
                else:
                    a.vpdpwssd_y(YMM13, YMM11, YMM5)

            # Scale: (1 + 2 * nib) * fdk * x_scales[s]
            a.movzx_r64_mem8(RAX, mem(rk, 106 + (s >> 1)))
            if s & 1:
                a.shr_r32_imm(RAX, 4)
            else:
                a.and_r32_imm(RAX, 15)
            a.lea(RAX, mem(RAX, 1, RAX, 1))
            a.vcvtsi2ss_r32(XMM12, XMM12, RAX)
            a.vmulss(XMM12, XMM12, fdk)
            a.vmulss(XMM12, XMM12, XMM6)
            a.vbroadcastss_y_x(YMM12, XMM12)
            a.vcvtdq2ps_y(YMM13, YMM13)
            a.vfmadd231ps_y(acc, YMM13, YMM12)

    a.add_r64_imm(R10, 110)
    a.add_r64_imm(R11, 110)
    a.add_r64_imm(R12, 110)
    a.add_r64_imm(R13, 110)
    a.add_r64_imm(RSI, 512)
    a.add_r64_imm(RDI, 32)
    a.dec_r64(RBP)
    a.jmp(".d4iq3_blk")

    a.label(".d4iq3_done")
    for acc in (YMM0, YMM1, YMM2, YMM3):
        _emit_hsum_ymm(a, acc, XMM11)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_dot4_iq4_xs_q15(rdi=row0, rsi=row_bytes, rdx=x_q15, rcx=x_scales, r8=n_blocks)
    #   -> xmm0..xmm3 (4 f32 dot products)
    # 4-row-tiled AVX2 vpshufb(YMM) + vpmaddwd microkernel for IQ4_XS (136B / 256 elems).
    # =========================================================================
    a.label("fn_dot4_iq4_xs_q15")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    a.mov_r64_r64(R10, RDI)
    a.lea(R11, mem(R10, 0, RSI, 1))
    a.lea(R12, mem(R11, 0, RSI, 1))
    a.lea(R13, mem(R12, 0, RSI, 1))
    a.mov_r64_r64(RSI, RDX)       # x_q15
    a.mov_r64_r64(RDI, RCX)       # x_scales
    a.mov_r64_r64(RBP, R8)        # n_blocks

    a.vbroadcasti128_y_m(YMM14, rip("ro_kvalues_iq4nl"))
    a.vmovdqu_y_m(YMM15, rip("ro_mask_0f_32"))

    a.vxorps_y(YMM0, YMM0, YMM0)
    a.vxorps_y(YMM1, YMM1, YMM1)
    a.vxorps_y(YMM2, YMM2, YMM2)
    a.vxorps_y(YMM3, YMM3, YMM3)

    a.label(".d4iq4_blk")
    a.test_r64_r64(RBP, RBP)
    a.jz(".d4iq4_done")

    a.prefetchnta(mem(R10, 272))
    a.prefetchnta(mem(R11, 272))
    a.prefetchnta(mem(R12, 272))
    a.prefetchnta(mem(R13, 272))

    # Load 4 rows' f16 block scales and u16 scales_h once per block
    a.vcvtph2ps_x_m(XMM7, mem(R10, 0))
    a.vcvtph2ps_x_m(XMM8, mem(R11, 0))
    a.vcvtph2ps_x_m(XMM9, mem(R12, 0))
    a.vcvtph2ps_x_m(XMM10, mem(R13, 0))

    a.movzx_r64_mem16(R8, mem(R10, 2))
    a.movzx_r64_mem16(R9, mem(R11, 2))
    a.movzx_r64_mem16(R14, mem(R12, 2))
    a.movzx_r64_mem16(R15, mem(R13, 2))

    for ib in range(8):
        a.vmovdqu_y_m(YMM4, mem(RSI, ib * 64 + 0))
        a.vmovdqu_y_m(YMM5, mem(RSI, ib * 64 + 32))
        a.vmovss_x_m(XMM6, mem(RDI, ib * 4))

        for rk, acc, fdk, sh_reg in (
            (R10, YMM0, XMM7, R8),
            (R11, YMM1, XMM8, R9),
            (R12, YMM2, XMM9, R14),
            (R13, YMM3, XMM10, R15),
        ):
            # ls = ((scales_l[ib>>1] >> 4*(ib&1)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4) - 32
            a.movzx_r64_mem8(RAX, mem(rk, 4 + (ib >> 1)))
            if ib & 1:
                a.shr_r32_imm(RAX, 4)
            else:
                a.and_r32_imm(RAX, 15)
            a.mov_r32_r32(RCX, sh_reg)
            if ib > 0:
                a.shr_r32_imm(RCX, 2 * ib)
            a.and_r32_imm(RCX, 3)
            a.shl_r32_imm(RCX, 4)
            a.or_r64_r64(RAX, RCX)
            a.sub_r32_imm(RAX, 32)
            a.vcvtsi2ss_r32(XMM12, XMM12, RAX)
            a.vmulss(XMM12, XMM12, fdk)
            a.vmulss(XMM12, XMM12, XMM6)
            a.vbroadcastss_y_x(YMM12, XMM12)

            # Decode 32 weights at once via 256-bit vpshufb
            a.vmovdqu_x_m(XMM11, mem(rk, 8 + ib * 16))
            a.vpsrlw_x(XMM13, XMM11, 4)
            a.vinserti128_y_x(YMM11, YMM11, XMM13, 1)
            a.vpand_y(YMM11, YMM11, YMM15)
            a.vpshufb_y(YMM11, YMM14, YMM11)

            # Low 16 * YMM4 + High 16 * YMM5 via AVX-VNNI vpdpwssd
            a.vpmovsxbw_y_x(YMM13, XMM11)
            a.vpmaddwd_y(YMM13, YMM13, YMM4)
            a.vextracti128(XMM11, YMM11, 1)
            a.vpmovsxbw_y_x(YMM11, XMM11)
            a.vpdpwssd_y(YMM13, YMM11, YMM5)
            a.vcvtdq2ps_y(YMM13, YMM13)
            a.vfmadd231ps_y(acc, YMM13, YMM12)

    a.add_r64_imm(R10, 136)
    a.add_r64_imm(R11, 136)
    a.add_r64_imm(R12, 136)
    a.add_r64_imm(R13, 136)
    a.add_r64_imm(RSI, 512)
    a.add_r64_imm(RDI, 32)
    a.dec_r64(RBP)
    a.jmp(".d4iq4_blk")

    a.label(".d4iq4_done")
    for acc in (YMM0, YMM1, YMM2, YMM3):
        _emit_hsum_ymm(a, acc, XMM11)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_dot4_q6_k_q15(rdi=row0, rsi=row_bytes, rdx=x_q15, rcx=x_scales, r8=n_blocks)
    #   -> xmm0..xmm3 (4 f32 dot products)
    # 4-row-tiled AVX2 vpmaddwd + vpmulld microkernel for Q6_K (210B / 256 elems).
    # =========================================================================
    a.label("fn_dot4_q6_k_q15")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)

    a.mov_r64_r64(R10, RDI)
    a.lea(R11, mem(R10, 0, RSI, 1))
    a.lea(R12, mem(R11, 0, RSI, 1))
    a.lea(R13, mem(R12, 0, RSI, 1))
    a.mov_r64_r64(RSI, RDX)       # x_q15
    a.mov_r64_r64(RDI, RCX)       # x_scales
    a.mov_r64_r64(RBP, R8)        # n_blocks

    a.vmovdqu_y_m(YMM14, rip("ro_mask_03_32"))
    a.vmovdqu_y_m(YMM15, rip("ro_mask_0f_32"))

    a.vxorps_y(YMM0, YMM0, YMM0)
    a.vxorps_y(YMM1, YMM1, YMM1)
    a.vxorps_y(YMM2, YMM2, YMM2)
    a.vxorps_y(YMM3, YMM3, YMM3)

    a.label(".d4q6k_blk")
    a.test_r64_r64(RBP, RBP)
    a.jz(".d4q6k_done")

    a.prefetchnta(mem(R10, 420))
    a.prefetchnta(mem(R11, 420))
    a.prefetchnta(mem(R12, 420))
    a.prefetchnta(mem(R13, 420))

    a.vcvtph2ps_x_m(XMM7, mem(R10, 208))
    a.vcvtph2ps_x_m(XMM8, mem(R11, 208))
    a.vcvtph2ps_x_m(XMM9, mem(R12, 208))
    a.vcvtph2ps_x_m(XMM10, mem(R13, 208))

    for h in range(2):
        for q in range(4):
            blk32 = h * 4 + q
            ql_off = h * 64 + (32 if (q & 1) else 0)
            qh_off = 128 + h * 32
            sc0_off = 192 + h * 8 + q * 2
            sc1_off = sc0_off + 1
            qh_shr = q * 2

            a.vmovdqu_y_m(YMM4, mem(RSI, blk32 * 64 + 0))
            a.vmovdqu_y_m(YMM5, mem(RSI, blk32 * 64 + 32))
            a.vmovss_x_m(XMM6, mem(RDI, blk32 * 4))

            for rk, acc, fdk in (
                (R10, YMM0, XMM7),
                (R11, YMM1, XMM8),
                (R12, YMM2, XMM9),
                (R13, YMM3, XMM10),
            ):
                a.vmovdqu_y_m(YMM11, mem(rk, ql_off))
                if q >= 2:
                    a.vpsrlw_y(YMM11, YMM11, 4)
                a.vpand_y(YMM11, YMM11, YMM15)

                a.vmovdqu_y_m(YMM12, mem(rk, qh_off))
                if qh_shr > 0:
                    a.vpsrlw_y(YMM12, YMM12, qh_shr)
                a.vpand_y(YMM12, YMM12, YMM14)
                a.vpsllw_y(YMM12, YMM12, 4)
                a.vpor_y(YMM11, YMM11, YMM12)  # 32 unsigned bytes in [0..63]

                # Low 16 elements (sc0)
                a.vpmovzxbw_y_x(YMM12, XMM11)
                a.vpsubw_y_m(YMM12, YMM12, rip("ro_q6k_32"))
                a.vpmaddwd_y(YMM12, YMM12, YMM4)
                a.movsx_r64_mem8(RAX, mem(rk, sc0_off))
                a.vmovd_x_r32(XMM13, RAX)
                a.vpbroadcastd_y_x(YMM13, XMM13)
                a.vpmulld_y(YMM12, YMM12, YMM13)

                # High 16 elements (sc1)
                a.vextracti128(XMM11, YMM11, 1)
                a.vpmovzxbw_y_x(YMM11, XMM11)
                a.vpsubw_y_m(YMM11, YMM11, rip("ro_q6k_32"))
                a.vpmaddwd_y(YMM11, YMM11, YMM5)
                a.movsx_r64_mem8(RAX, mem(rk, sc1_off))
                a.vmovd_x_r32(XMM13, RAX)
                a.vpbroadcastd_y_x(YMM13, XMM13)
                a.vpmulld_y(YMM11, YMM11, YMM13)

                a.vpaddd_y(YMM11, YMM11, YMM12)
                a.vcvtdq2ps_y(YMM11, YMM11)
                a.vmulss(XMM13, fdk, XMM6)
                a.vbroadcastss_y_x(YMM13, XMM13)
                a.vfmadd231ps_y(acc, YMM11, YMM13)

    a.add_r64_imm(R10, 210)
    a.add_r64_imm(R11, 210)
    a.add_r64_imm(R12, 210)
    a.add_r64_imm(R13, 210)
    a.add_r64_imm(RSI, 512)
    a.add_r64_imm(RDI, 32)
    a.dec_r64(RBP)
    a.jmp(".d4q6k_blk")

    a.label(".d4q6k_done")
    for acc in (YMM0, YMM1, YMM2, YMM3):
        _emit_hsum_ymm(a, acc, XMM11)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_moe_cpu_gate_up_slice(rdi=idx_start, rsi=idx_end)
    # 4-row-tiled Q15 IQ3_S Gate + Up + SwiGLU!
    # Since idx_start, idx_end, and d_ff_exp are multiples of 4, every 4-row
    # tile [idx, idx+4) belongs to the same expert k.
    # =========================================================================
    a.label("fn_moe_cpu_gate_up_slice")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    # Stack frame (56 bytes, RSP%16==0):
    # [rsp+0..15]  = gate_vals[0..3]
    # [rsp+16..31] = up_vals[0..3]
    # [rsp+32]     = k (expert slot 0..topk-1)
    # [rsp+40]     = r (row within expert 0..d_ff_exp-1)
    a.sub_r64_imm(RSP, 56)

    a.mov_r64_r64(R12, RDI)  # idx = idx_start
    a.mov_r64_r64(R13, RSI)  # idx_end
    a.mov_r64_mem(R14, rip("m_d_model"))
    a.shr_r64_imm(R14, 8)    # n_blocks = d_model / 256

    # Compute initial k = idx_start / d_ff_exp, r = idx_start % d_ff_exp ONCE
    a.mov_r64_r64(RAX, R12)
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.div_r64(RCX)
    a.mov_mem_r64(mem(RSP, 32), RAX)  # k
    a.mov_mem_r64(mem(RSP, 40), RDX)  # r

    a.label(".mcgu_loop4")
    a.cmp_r64_r64(R12, R13)
    a.jae(".mcgu_done")

    # eid = u32[h_topk_ids + k*4]
    a.mov_r64_mem(RAX, mem(RSP, 32))
    a.mov_r64_mem(R8, rip("h_topk_ids"))
    a.mov_r32_mem(RBX, mem(R8, 0, RAX, 4))  # eid

    # offset = eid * mc_gate_exp_bytes + r * mc_gate_row_bytes -> R15
    a.mov_r64_mem(R15, rip("mc_gate_exp_bytes"))
    a.imul_r64_r64(R15, RBX)
    a.mov_r64_mem(RBP, rip("mc_gate_row_bytes"))
    a.mov_r64_mem(RDX, mem(RSP, 40))  # r
    a.imul_r64_r64(RBP, RDX)
    a.add_r64_r64(R15, RBP)

    # Gate 4-row dot
    a.mov_r64_mem(RDI, rip("mc_w_gate"))
    a.add_r64_r64(RDI, R15)
    a.mov_r64_mem(RSI, rip("mc_gate_row_bytes"))
    a.mov_r64_mem(RDX, rip("mc_xb_q15"))
    a.mov_r64_mem(RCX, rip("mc_xb_scales"))
    a.mov_r64_r64(R8, R14)
    a.call("fn_dot4_iq3_s_q15")
    a.vmovss_m_x(mem(RSP, 0), XMM0)
    a.vmovss_m_x(mem(RSP, 4), XMM1)
    a.vmovss_m_x(mem(RSP, 8), XMM2)
    a.vmovss_m_x(mem(RSP, 12), XMM3)

    # Up 4-row dot
    a.mov_r64_mem(RDI, rip("mc_w_up"))
    a.add_r64_r64(RDI, R15)
    a.mov_r64_mem(RSI, rip("mc_gate_row_bytes"))
    a.mov_r64_mem(RDX, rip("mc_xb_q15"))
    a.mov_r64_mem(RCX, rip("mc_xb_scales"))
    a.mov_r64_r64(R8, R14)
    a.call("fn_dot4_iq3_s_q15")
    a.vmovss_m_x(mem(RSP, 16), XMM0)
    a.vmovss_m_x(mem(RSP, 20), XMM1)
    a.vmovss_m_x(mem(RSP, 24), XMM2)
    a.vmovss_m_x(mem(RSP, 28), XMM3)

    # SwiGLU for 4 elements -> h_exp_hidden[R12 .. R12+3]
    for lane in range(4):
        a.vmovss_x_m(XMM0, mem(RSP, lane * 4))
        a.vmovss_x_m(XMM1, rip("mc_f32_neg_zero"))
        a.vxorps_x(XMM0, XMM0, XMM1)
        a.call("fn_mc_expf")
        a.vaddss_m(XMM0, XMM0, rip("mc_f32_one"))
        a.vmovss_x_m(XMM1, mem(RSP, lane * 4))
        a.vdivss(XMM1, XMM1, XMM0)
        a.vmulss_m(XMM1, XMM1, mem(RSP, 16 + lane * 4))
        a.mov_r64_mem(R8, rip("h_exp_hidden"))
        a.vmovss_m_x(mem(R8, lane * 4, R12, 4), XMM1)

    a.add_r64_imm(R12, 4)
    a.mov_r64_mem(RDX, mem(RSP, 40))
    a.add_r64_imm(RDX, 4)
    a.cmp_r64_mem(RDX, rip("m_d_ff_exp"))
    a.jb(".mcgu_store_r")
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RAX, mem(RSP, 32))
    a.inc_r64(RAX)
    a.mov_mem_r64(mem(RSP, 32), RAX)
    a.label(".mcgu_store_r")
    a.mov_mem_r64(mem(RSP, 40), RDX)
    a.jmp(".mcgu_loop4")

    a.label(".mcgu_done")
    a.add_r64_imm(RSP, 56)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_moe_cpu_down_slice(rdi=row_start, rsi=row_end)
    # 4-row-tiled Q15 IQ4_XS (ttype=23) and Q6_K (ttype=14) Down-Accum!
    # =========================================================================
    a.label("fn_moe_cpu_down_slice")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    # Stack frame (56 bytes, RSP%16==0):
    # [rsp+0]  = w_f32 (u32)
    # [rsp+8]  = x_q15_ptr
    # [rsp+16] = row_start
    # [rsp+24] = row_end
    # [rsp+32] = x_scales_ptr
    # [rsp+40] = 4 * down_row_bytes
    a.sub_r64_imm(RSP, 56)

    a.mov_mem_r64(mem(RSP, 16), RDI)  # row_start
    a.mov_mem_r64(mem(RSP, 24), RSI)  # row_end
    a.mov_r64_mem(R14, rip("m_d_ff_exp"))
    a.shr_r64_imm(R14, 8)             # n_blocks = d_ff_exp / 256

    a.mov_r64_mem(RAX, rip("mc_down_row_bytes"))
    a.shl_r64_imm(RAX, 2)
    a.mov_mem_r64(mem(RSP, 40), RAX)  # 4 * down_row_bytes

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

    # Save x_q15_ptr = mc_hidden_q15 + k * d_ff_exp * 2 at [rsp+8]
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RAX, RBP)
    a.shl_r64_imm(RAX, 1)
    a.add_r64_mem(RAX, rip("mc_hidden_q15"))
    a.mov_mem_r64(mem(RSP, 8), RAX)

    # Save x_scales_ptr = mc_hidden_scales + k * (d_ff_exp / 32) * 4 at [rsp+32]
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.shr_r64_imm(RAX, 3)  # (d_ff_exp / 32) * 4
    a.imul_r64_r64(RAX, RBP)
    a.add_r64_mem(RAX, rip("mc_hidden_scales"))
    a.mov_mem_r64(mem(RSP, 32), RAX)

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

    # Inner loop: r = row_start .. row_end in steps of 4
    a.mov_r64_mem(R12, mem(RSP, 16))
    a.mov_r64_mem(R13, mem(RSP, 24))
    a.mov_r64_mem(RBX, rip("mc_down_row_bytes"))

    a.label(".mcdn_row4")
    a.cmp_r64_r64(R12, R13)
    a.jae(".mcdn_k_next")

    a.mov_r64_r64(RDI, R15)
    a.mov_r64_r64(RSI, RBX)
    a.mov_r64_mem(RDX, mem(RSP, 8))
    a.mov_r64_mem(RCX, mem(RSP, 32))
    a.mov_r64_r64(R8, R14)
    a.cmp_mem64_imm(rip("mc_down_ttype"), 14)
    a.je(".mcdn_q6k4")
    a.call("fn_dot4_iq4_xs_q15")
    a.jmp(".mcdn_accum4")
    a.label(".mcdn_q6k4")
    a.call("fn_dot4_q6_k_q15")

    a.label(".mcdn_accum4")
    a.mov_r64_mem(R8, rip("h_moe_out"))
    a.vmovss_x_m(XMM4, mem(RSP, 0))  # w
    for lane, xr in enumerate((XMM0, XMM1, XMM2, XMM3)):
        a.vmovss_x_m(XMM5, mem(R8, lane * 4, R12, 4))
        a.vfmadd231ss(XMM5, xr, XMM4)
        a.vmovss_m_x(mem(R8, lane * 4, R12, 4), XMM5)

    a.add_r64_mem(R15, mem(RSP, 40))  # += 4 * down_row_bytes
    a.add_r64_imm(R12, 4)
    a.jmp(".mcdn_row4")

    a.label(".mcdn_k_next")
    a.inc_r64(RBP)
    a.jmp(".mcdn_k")

    a.label(".mcdn_done")
    a.add_r64_imm(RSP, 56)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_moe_cpu_prefill_expert(rdi=e_idx)
    # Streams expert eid = pf_active_exps[e_idx] ONCE from DDR5 and reuses each
    # 4-row weight tile in L1d across all prompt tokens routed to eid!
    # =========================================================================
    a.label("fn_moe_cpu_prefill_expert")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    # Stack frame (72 bytes, RSP%16==0):
    # [rsp+0..15]  = tmp 4x f32 (up_vals / down_vals)
    # [rsp+16]     = eid
    # [rsp+24]     = p_start
    # [rsp+32]     = p_end
    # [rsp+40]     = w_gate_row / w_down_row
    # [rsp+48]     = w_up_row
    # [rsp+56]     = d_ff_exp_bytes_or_nblk
    a.sub_r64_imm(RSP, 72)

    a.mov_r64_mem(R8, rip("pf_active_exps"))
    a.mov_r32_mem(RAX, mem(R8, 0, RDI, 4))  # eid
    a.mov_mem_r64(mem(RSP, 16), RAX)
    a.mov_r64_mem(R8, rip("pf_exp_off"))
    a.mov_r32_mem(RCX, mem(R8, 0, RAX, 4))  # p_start
    a.mov_mem_r64(mem(RSP, 24), RCX)
    a.mov_r64_mem(R8, rip("pf_exp_cnt"))
    a.mov_r32_mem(RDX, mem(R8, 0, RAX, 4))  # cnt
    a.add_r64_r64(RDX, RCX)                 # p_end = p_start + cnt
    a.mov_mem_r64(mem(RSP, 32), RDX)

    # Compute w_gate_base = mc_w_gate + eid * mc_gate_exp_bytes
    a.mov_r64_mem(RBX, rip("mc_gate_exp_bytes"))
    a.imul_r64_r64(RBX, RAX)
    a.mov_r64_mem(R8, rip("mc_w_gate"))
    a.add_r64_r64(R8, RBX)
    a.mov_mem_r64(mem(RSP, 40), R8)
    a.mov_r64_mem(R8, rip("mc_w_up"))
    a.add_r64_r64(R8, RBX)
    a.mov_mem_r64(mem(RSP, 48), R8)

    # --- Phase 1: Gate + Up + SwiGLU (outer r = 0..d_ff_exp step 4, inner m = p_start..p_end) ---
    a.xor_r32_r32(R12, R12)  # r = 0
    a.mov_r64_mem(R14, rip("m_d_model"))
    a.shr_r64_imm(R14, 8)    # n_blocks = d_model / 256

    a.label(".pf_gu_r")
    a.cmp_r64_mem(R12, rip("m_d_ff_exp"))
    a.jae(".pf_q15_phase")

    # Pass 1a: Gate dot4 for all m in [p_start, p_end) while W_gate[eid, r..r+3] is L1d-hot
    a.mov_r64_mem(R13, mem(RSP, 24))  # m = p_start
    a.label(".pf_g_m")
    a.cmp_r64_mem(R13, mem(RSP, 32))
    a.jae(".pf_u_start")

    a.mov_r64_mem(R8, rip("pf_pairs"))
    a.mov_r32_mem(RAX, mem(R8, 0, R13, 4))  # pair = (t << 8) | k
    a.mov_r64_r64(RBX, RAX)
    a.shr_r64_imm(RBX, 8)                   # t
    a.and_r32_imm(RAX, 0xFF)                # k
    a.mov_r64_mem(R15, rip("m_n_experts_used"))
    a.imul_r64_r64(R15, RBX)
    a.add_r64_r64(R15, RAX)                 # slot = t * topk + k

    # x_q15 = pf_xb_q15 + t * d_model * 2; x_scales = pf_xb_scales + t * (d_model/32) * 4
    a.mov_r64_mem(RDX, rip("m_d_model"))
    a.imul_r64_r64(RDX, RBX)
    a.shl_r64_imm(RDX, 1)
    a.add_r64_mem(RDX, rip("pf_xb_q15"))

    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.shr_r64_imm(RCX, 3)
    a.imul_r64_r64(RCX, RBX)
    a.add_r64_mem(RCX, rip("pf_xb_scales"))

    a.mov_r64_mem(RDI, mem(RSP, 40))        # w_gate_row
    a.mov_r64_mem(RSI, rip("mc_gate_row_bytes"))
    a.mov_r64_r64(R8, R14)
    a.call("fn_dot4_iq3_s_q15")

    # Store gate[0..3] into pf_hidden[slot * d_ff_exp + r .. r+3]
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RAX, R15)
    a.add_r64_r64(RAX, R12)
    a.mov_r64_mem(R8, rip("pf_hidden"))
    a.vmovss_m_x(mem(R8, 0, RAX, 4), XMM0)
    a.vmovss_m_x(mem(R8, 4, RAX, 4), XMM1)
    a.vmovss_m_x(mem(R8, 8, RAX, 4), XMM2)
    a.vmovss_m_x(mem(R8, 12, RAX, 4), XMM3)

    a.inc_r64(R13)
    a.jmp(".pf_g_m")

    # Pass 1b: Up dot4 + SwiGLU for all m in [p_start, p_end) while W_up[eid, r..r+3] is L1d-hot
    a.label(".pf_u_start")
    a.mov_r64_mem(R13, mem(RSP, 24))
    a.label(".pf_u_m")
    a.cmp_r64_mem(R13, mem(RSP, 32))
    a.jae(".pf_gu_next_r")

    a.mov_r64_mem(R8, rip("pf_pairs"))
    a.mov_r32_mem(RAX, mem(R8, 0, R13, 4))
    a.mov_r64_r64(RBX, RAX)
    a.shr_r64_imm(RBX, 8)                   # t
    a.and_r32_imm(RAX, 0xFF)                # k
    a.mov_r64_mem(R15, rip("m_n_experts_used"))
    a.imul_r64_r64(R15, RBX)
    a.add_r64_r64(R15, RAX)                 # slot

    a.mov_r64_mem(RDX, rip("m_d_model"))
    a.imul_r64_r64(RDX, RBX)
    a.shl_r64_imm(RDX, 1)
    a.add_r64_mem(RDX, rip("pf_xb_q15"))

    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.shr_r64_imm(RCX, 3)
    a.imul_r64_r64(RCX, RBX)
    a.add_r64_mem(RCX, rip("pf_xb_scales"))

    a.mov_r64_mem(RDI, mem(RSP, 48))        # w_up_row
    a.mov_r64_mem(RSI, rip("mc_gate_row_bytes"))
    a.mov_r64_r64(R8, R14)
    a.call("fn_dot4_iq3_s_q15")
    a.vmovss_m_x(mem(RSP, 0), XMM0)
    a.vmovss_m_x(mem(RSP, 4), XMM1)
    a.vmovss_m_x(mem(RSP, 8), XMM2)
    a.vmovss_m_x(mem(RSP, 12), XMM3)

    # RBP = &pf_hidden[slot * d_ff_exp + r]
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RAX, R15)
    a.add_r64_r64(RAX, R12)
    a.shl_r64_imm(RAX, 2)
    a.mov_r64_mem(RBP, rip("pf_hidden"))
    a.add_r64_r64(RBP, RAX)

    for lane in range(4):
        a.vmovss_x_m(XMM0, mem(RBP, lane * 4))
        a.vmovss_x_m(XMM1, rip("mc_f32_neg_zero"))
        a.vxorps_x(XMM0, XMM0, XMM1)
        a.call("fn_mc_expf")
        a.vaddss_m(XMM0, XMM0, rip("mc_f32_one"))
        a.vmovss_x_m(XMM1, mem(RBP, lane * 4))
        a.vdivss(XMM1, XMM1, XMM0)
        a.vmulss_m(XMM1, XMM1, mem(RSP, lane * 4))
        a.vmovss_m_x(mem(RBP, lane * 4), XMM1)

    a.inc_r64(R13)
    a.jmp(".pf_u_m")

    a.label(".pf_gu_next_r")
    a.mov_r64_mem(RAX, rip("mc_gate_row_bytes"))
    a.shl_r64_imm(RAX, 2)
    a.add_r64_mem(RAX, mem(RSP, 40))
    a.mov_mem_r64(mem(RSP, 40), RAX)
    a.mov_r64_mem(RAX, rip("mc_gate_row_bytes"))
    a.shl_r64_imm(RAX, 2)
    a.add_r64_mem(RAX, mem(RSP, 48))
    a.mov_mem_r64(mem(RSP, 48), RAX)
    a.add_r64_imm(R12, 4)
    a.jmp(".pf_gu_r")

    # --- Phase 2: Quantize pf_hidden[slot] -> Q15 for all m in [p_start, p_end) ---
    a.label(".pf_q15_phase")
    a.mov_r64_mem(R13, mem(RSP, 24))
    a.label(".pf_q15_m")
    a.cmp_r64_mem(R13, mem(RSP, 32))
    a.jae(".pf_dn_phase")

    a.mov_r64_mem(R8, rip("pf_pairs"))
    a.mov_r32_mem(RAX, mem(R8, 0, R13, 4))
    a.mov_r64_r64(RBX, RAX)
    a.shr_r64_imm(RBX, 8)
    a.and_r32_imm(RAX, 0xFF)
    a.mov_r64_mem(R15, rip("m_n_experts_used"))
    a.imul_r64_r64(R15, RBX)
    a.add_r64_r64(R15, RAX)  # slot

    a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.mov_r64_r64(RDI, RCX)
    a.imul_r64_r64(RDI, R15)
    a.shl_r64_imm(RDI, 2)
    a.add_r64_mem(RDI, rip("pf_hidden"))

    a.mov_r64_r64(RSI, RCX)
    a.imul_r64_r64(RSI, R15)
    a.shl_r64_imm(RSI, 1)
    a.add_r64_mem(RSI, rip("pf_hid_q15"))

    a.mov_r64_r64(RDX, RCX)
    a.shr_r64_imm(RDX, 3)
    a.imul_r64_r64(RDX, R15)
    a.add_r64_mem(RDX, rip("pf_hid_scales"))

    a.call("fn_mc_quantize_q15")
    a.inc_r64(R13)
    a.jmp(".pf_q15_m")

    # --- Phase 3: Down-Proj (outer r = 0..d_model step 4, inner m = p_start..p_end) ---
    a.label(".pf_dn_phase")
    a.mov_r64_mem(RAX, mem(RSP, 16))        # eid
    a.mov_r64_mem(R8, rip("mc_down_exp_bytes"))
    a.imul_r64_r64(R8, RAX)
    a.add_r64_mem(R8, rip("mc_w_down"))
    a.mov_mem_r64(mem(RSP, 40), R8)         # w_down_row

    a.mov_r64_mem(R14, rip("m_d_ff_exp"))
    a.shr_r64_imm(R14, 8)                   # n_blocks = d_ff_exp / 256
    a.xor_r32_r32(R12, R12)                 # r = 0

    a.label(".pf_dn_r")
    a.cmp_r64_mem(R12, rip("m_d_model"))
    a.jae(".pf_exp_done")

    a.mov_r64_mem(R13, mem(RSP, 24))        # m = p_start
    a.label(".pf_dn_m")
    a.cmp_r64_mem(R13, mem(RSP, 32))
    a.jae(".pf_dn_next_r")

    a.mov_r64_mem(R8, rip("pf_pairs"))
    a.mov_r32_mem(RAX, mem(R8, 0, R13, 4))
    a.mov_r64_r64(RBX, RAX)
    a.shr_r64_imm(RBX, 8)                   # t
    a.and_r32_imm(RAX, 0xFF)                # k
    a.mov_r64_mem(R15, rip("m_n_experts_used"))
    a.imul_r64_r64(R15, RBX)
    a.add_r64_r64(R15, RAX)                 # slot

    # Save w = pf_w[t * 64 + k * 4] at [rsp+0]
    a.mov_r64_r64(R9, RBX)
    a.shl_r64_imm(R9, 6)                    # t * 64
    a.add_r64_mem(R9, rip("pf_w"))
    a.mov_r32_mem(R9, mem(R9, 0, RAX, 4))
    a.mov_mem_r32(mem(RSP, 0), R9)

    a.mov_r64_mem(RDX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RDX, R15)
    a.shl_r64_imm(RDX, 1)
    a.add_r64_mem(RDX, rip("pf_hid_q15"))

    a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.shr_r64_imm(RCX, 3)
    a.imul_r64_r64(RCX, R15)
    a.add_r64_mem(RCX, rip("pf_hid_scales"))

    a.mov_r64_mem(RDI, mem(RSP, 40))        # w_down_row
    a.mov_r64_mem(RSI, rip("mc_down_row_bytes"))
    a.mov_r64_r64(R8, R14)
    a.cmp_mem64_imm(rip("mc_down_ttype"), 14)
    a.je(".pf_dn_q6k")
    a.call("fn_dot4_iq4_xs_q15")
    a.jmp(".pf_dn_store")
    a.label(".pf_dn_q6k")
    a.call("fn_dot4_q6_k_q15")

    a.label(".pf_dn_store")
    a.vmovss_x_m(XMM4, mem(RSP, 0))         # w
    a.mov_r64_mem(RAX, rip("m_d_model"))
    a.imul_r64_r64(RAX, R15)
    a.add_r64_r64(RAX, R12)
    a.mov_r64_mem(R8, rip("pf_down_pair"))
    for lane, xr in enumerate((XMM0, XMM1, XMM2, XMM3)):
        a.vmulss(xr, xr, XMM4)
        a.vmovss_m_x(mem(R8, lane * 4, RAX, 4), xr)

    a.inc_r64(R13)
    a.jmp(".pf_dn_m")

    a.label(".pf_dn_next_r")
    a.mov_r64_mem(RAX, rip("mc_down_row_bytes"))
    a.shl_r64_imm(RAX, 2)
    a.add_r64_mem(RAX, mem(RSP, 40))
    a.mov_mem_r64(mem(RSP, 40), RAX)
    a.add_r64_imm(R12, 4)
    a.jmp(".pf_dn_r")

    a.label(".pf_exp_done")
    a.add_r64_imm(RSP, 72)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_moe_cpu_prefill_reduce(rdi=batch_len)
    # Deterministically sums pf_down_pair[(t*topk+k)*d_model] in exact k=0..topk-1
    # order into pf_moe_out[t*d_model] using AVX2 vaddps.
    # =========================================================================
    a.label("fn_moe_cpu_prefill_reduce")
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.mov_r64_r64(R12, RDI)                 # batch_len
    a.mov_r64_mem(R13, rip("m_d_model"))
    a.shl_r64_imm(R13, 2)                   # row_bytes = d_model * 4
    a.xor_r32_r32(R14, R14)                 # t = 0

    a.label(".pfred_t")
    a.cmp_r64_r64(R14, R12)
    a.jae(".pfred_done")

    # dst = pf_moe_out + t * row_bytes
    a.mov_r64_r64(RDI, R14)
    a.imul_r64_r64(RDI, R13)
    a.add_r64_mem(RDI, rip("pf_moe_out"))

    # src0 = pf_down_pair + (t * topk) * row_bytes
    a.mov_r64_mem(RSI, rip("m_n_experts_used"))
    a.imul_r64_r64(RSI, R14)
    a.imul_r64_r64(RSI, R13)
    a.add_r64_mem(RSI, rip("pf_down_pair"))

    # Copy k=0
    a.xor_r32_r32(RAX, RAX)
    a.label(".pfred_cpy")
    a.cmp_r64_r64(RAX, R13)
    a.jae(".pfred_add_k")
    a.vmovups_y_m(YMM0, mem(RSI, 0, RAX, 1))
    a.vmovups_m_y(mem(RDI, 0, RAX, 1), YMM0)
    a.add_r64_imm(RAX, 32)
    a.jmp(".pfred_cpy")

    # Add k = 1 .. topk - 1
    a.label(".pfred_add_k")
    a.mov_r32_imm32(RCX, 1)
    a.label(".pfred_k")
    a.cmp_r64_mem(RCX, rip("m_n_experts_used"))
    a.jae(".pfred_next_t")
    a.add_r64_r64(RSI, R13)
    a.xor_r32_r32(RAX, RAX)
    a.label(".pfred_v")
    a.cmp_r64_r64(RAX, R13)
    a.jae(".pfred_next_k")
    a.vmovups_y_m(YMM0, mem(RDI, 0, RAX, 1))
    a.vaddps_y_m(YMM0, YMM0, mem(RSI, 0, RAX, 1))
    a.vmovups_m_y(mem(RDI, 0, RAX, 1), YMM0)
    a.add_r64_imm(RAX, 32)
    a.jmp(".pfred_v")
    a.label(".pfred_next_k")
    a.inc_r64(RCX)
    a.jmp(".pfred_k")

    a.label(".pfred_next_t")
    a.inc_r64(R14)
    a.jmp(".pfred_t")

    a.label(".pfred_done")
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.ret()
