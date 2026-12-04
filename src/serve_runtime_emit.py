"""Unified 3-tier (cpu / gpu / hybrid) multi-slot runtime & lazy per-slot CUDA Graph manager for engine_serve."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2, XMM3, XMM4, XMM5,
    YMM0, YMM1,
    mem, rip,
)
from cuda_emit import VRAM_HEADROOM_BYTES, VRAM_HARD_CAP_BYTES
from gguf_emit import (
    LAYER_SLOTS, MAX_LAYERS,
    SLOT_FFN_GATE_EXPS, SLOT_FFN_UP_EXPS, SLOT_FFN_DOWN_EXPS,
)
from serve_http_emit import MAX_SLOTS, SLOT_STRIDE, S_TEMP, S_TOP_P, S_SEED

TIER_AUTO = 0
TIER_CPU = 1
TIER_GPU = 2
TIER_HYBRID = 3


def alloc_serve_runtime_state(st):
    """Allocate RW state for unified tier routing and multi-slot KV/GDN/Graph pools."""
    st.alloc("cfg_host", 8)
    st.alloc("cfg_port", 8)
    st.alloc("cfg_tier", 8)
    st.alloc("cfg_slots", 8)
    st.alloc("cfg_prefill_chunk", 8)
    st.alloc("active_tier", 8)

    st.alloc("slot_kv_bytes", 8)
    st.alloc("slot_ssm_bytes", 8)
    st.alloc("slot_conv_bytes", 8)
    st.alloc("slot_total_bytes", 8)

    st.alloc("slot_kv_ptrs", MAX_SLOTS * 8, align=64)
    st.alloc("slot_ssm_ptrs", MAX_SLOTS * 8, align=64)
    st.alloc("slot_conv_ptrs", MAX_SLOTS * 8, align=64)
    st.alloc("slot_graph_decode", MAX_SLOTS * 8, align=64)
    st.alloc("slot_graph_prefill", MAX_SLOTS * 8, align=64)
    st.alloc("slot_graph_failed", MAX_SLOTS * 8, align=64)


def emit_serve_runtime(a: Assembler, ro):
    """Emit tier auto-routing, eager multi-slot KV/GDN allocator, lazy CUDA Graph capture, and unified forward pass."""

    ro.add_cstr("str_srv_ready1", "READY tier=")
    ro.add_cstr("str_srv_t_cpu", "cpu")
    ro.add_cstr("str_srv_t_gpu", "gpu")
    ro.add_cstr("str_srv_t_hyb", "hybrid")
    ro.add_cstr("str_srv_ready2", " slots=")
    ro.add_cstr("str_srv_ready3", " ctx=")
    ro.add_cstr("str_srv_ready4", " vram_mib=")
    ro.add_cstr("str_srv_ready5", " port=")
    ro.add_cstr("str_srv_err_slots", "ERROR: requested --slots exceeds VRAM budget or MAX_SLOTS=16\n")
    ro.add_cstr("str_srv_err_cpu_moe", "ERROR: --tier cpu does not support MoE models\n")

    # =========================================================================
    # fn_cuda_init_soft() -> rax (0 on ok, -1 on fail)
    # Non-fatal CUDA init so --tier auto can fall back cleanly to cpu.
    # =========================================================================
    a.label("fn_cuda_init_soft")
    a.sub_r64_imm(RSP, 8)
    a.xor_r32_r32(RDI, RDI)
    a.call_mem(rip("got_cuInit"))
    a.test_r32_r32(RAX, RAX); a.jnz(".cis_fail")

    a.lea(RDI, rip("cu_dev"))
    a.xor_r32_r32(RSI, RSI)
    a.call_mem(rip("got_cuDeviceGet"))
    a.test_r32_r32(RAX, RAX); a.jnz(".cis_fail")

    a.lea(RDI, rip("cu_ctx"))
    a.xor_r32_r32(RSI, RSI)
    a.mov_r32_mem(RDX, rip("cu_dev"))
    a.call_mem(rip("got_cuCtxCreate_v2"))
    a.test_r32_r32(RAX, RAX); a.jnz(".cis_fail")

    a.lea(RDI, rip("vram_free_init"))
    a.lea(RSI, rip("vram_total_init"))
    a.call_mem(rip("got_cuMemGetInfo_v2"))
    a.test_r32_r32(RAX, RAX); a.jnz(".cis_fail")

    # vram_ceiling = min(min(free_init, total_init) - 512 MiB, 7639 MiB)
    a.mov_r64_mem(RAX, rip("vram_free_init"))
    a.mov_r64_mem(RCX, rip("vram_total_init"))
    a.cmp_r64_r64(RAX, RCX); a.jbe(".cis_le")
    a.mov_r64_r64(RAX, RCX)
    a.label(".cis_le")
    a.mov_r64_imm64(RDX, VRAM_HEADROOM_BYTES)
    a.cmp_r64_r64(RAX, RDX); a.jbe(".cis_fail_ctx")
    a.sub_r64_r64(RAX, RDX)
    a.mov_r64_imm64(RDX, VRAM_HARD_CAP_BYTES)
    a.cmp_r64_r64(RAX, RDX); a.jbe(".cis_cap")
    a.mov_r64_r64(RAX, RDX)
    a.label(".cis_cap")
    a.mov_mem_r64(rip("vram_ceiling"), RAX)
    a.xor_r32_r32(RAX, RAX)
    a.add_r64_imm(RSP, 8)
    a.ret()

    a.label(".cis_fail_ctx")
    a.mov_r64_mem(RDI, rip("cu_ctx"))
    a.call_mem(rip("got_cuCtxDestroy_v2"))
    a.mov_mem64_imm32(rip("cu_ctx"), 0)
    a.label(".cis_fail")
    a.mov_r64_imm32(RAX, -1)
    a.add_r64_imm(RSP, 8)
    a.ret()

    # =========================================================================
    # fn_gpu_try_capture_slot(rdi=compute_logits) -> rax (CUgraphExec or 0 on error)
    # Non-fatal CUDA Graph capture for current d_kv_cache.
    # =========================================================================
    a.label("fn_gpu_try_capture_slot")
    a.push(RBX)
    a.sub_r64_imm(RSP, 16)  # [rsp+0]=hGraph, [rsp+8]=hGraphExec, RSP%16==0
    a.mov_r64_r64(RBX, RDI)

    a.mov_r64_mem(RDI, rip("cu_stream"))
    a.xor_r32_r32(RSI, RSI)
    a.call_mem(rip("got_cuStreamBeginCapture_v2"))
    a.test_r32_r32(RAX, RAX); a.jnz(".gtc_fail")

    a.mov_r64_r64(RDI, RBX)
    a.call("fn_record_forward_pass")

    a.mov_r64_mem(RDI, rip("cu_stream"))
    a.lea(RSI, mem(RSP, 0))
    a.call_mem(rip("got_cuStreamEndCapture"))
    a.test_r32_r32(RAX, RAX); a.jnz(".gtc_fail")

    a.lea(RDI, mem(RSP, 8))
    a.mov_r64_mem(RSI, mem(RSP, 0))
    a.xor_r32_r32(RDX, RDX)
    a.call_mem(rip("got_cuGraphInstantiateWithFlags"))
    a.test_r32_r32(RAX, RAX); a.jnz(".gtc_fail")

    a.mov_r64_mem(RAX, mem(RSP, 8))
    a.add_r64_imm(RSP, 16)
    a.pop(RBX)
    a.ret()

    a.label(".gtc_fail")
    a.xor_r32_r32(RAX, RAX)
    a.add_r64_imm(RSP, 16)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_serve_sample_logits(rdi=logits_f32_ptr, rsi=slot_ptr) -> rax (tok_id)
    # Temperature + top-p nucleus sampling (top-64) with per-slot xorshift64 seed.
    # =========================================================================
    a.label("fn_serve_sample_logits")
    a.push(RBX); a.push(RBP); a.push(R12); a.push(R13); a.push(R14); a.push(R15)
    # Stack: [rsp+0..511]=top64 {f32 prob, u32 id}, [rsp+512]=max, [rsp+516]=inv_temp, [rsp+520]=sum_p, [rsp+528]=slot_ptr
    a.sub_r64_imm(RSP, 536)

    a.mov_r64_r64(R12, RDI)                 # logits
    a.mov_mem_r64(mem(RSP, 528), RSI)       # slot_ptr
    a.mov_r64_mem(R13, rip("tok_count"))    # N

    # 1. Find max logit -> XMM4
    a.vmovss_x_m(XMM4, mem(R12, 0))
    a.vbroadcastss_y_x(YMM0, XMM4)
    a.xor_r32_r32(RCX, RCX)
    a.label(".ssl_mv")
    a.lea(RAX, mem(RCX, 8)); a.cmp_r64_r64(RAX, R13); a.ja(".ssl_ms")
    a.vmovups_y_m(YMM1, mem(R12, 0, RCX, 4))
    a.vmaxps_y(YMM0, YMM0, YMM1)
    a.add_r64_imm(RCX, 8); a.jmp(".ssl_mv")
    a.label(".ssl_ms")
    a.vextractf128(XMM1, YMM0, 1); a.vmaxps_x(XMM0, XMM0, XMM1)
    a.vmovhlps(XMM1, XMM1, XMM0); a.vmaxps_x(XMM0, XMM0, XMM1)
    a.vmovshdup_x(XMM1, XMM0); a.vmaxss(XMM4, XMM0, XMM1)
    a.label(".ssl_mt")
    a.cmp_r64_r64(RCX, R13); a.jae(".ssl_md")
    a.vmovss_x_m(XMM1, mem(R12, 0, RCX, 4)); a.vmaxss(XMM4, XMM4, XMM1)
    a.inc_r64(RCX); a.jmp(".ssl_mt")

    a.label(".ssl_md")
    a.vmovss_m_x(mem(RSP, 512), XMM4)
    a.mov_r64_mem(RBP, mem(RSP, 528))
    a.vmovss_x_m(XMM0, rip("f32_one"))
    a.vmovss_x_m(XMM1, mem(RBP, S_TEMP))
    a.vdivss(XMM0, XMM0, XMM1)
    a.vmovss_m_x(mem(RSP, 516), XMM0)

    # Zero top-64
    a.xor_r32_r32(RCX, RCX)
    a.label(".ssl_z")
    a.cmp_r64_imm(RCX, 64); a.jae(".ssl_zd")
    a.mov_mem64_imm32(mem(RSP, 0, RCX, 8), 0)
    a.inc_r64(RCX); a.jmp(".ssl_z")

    # 2. Scan logits
    a.label(".ssl_zd")
    a.vxorps_x(XMM5, XMM5, XMM5)
    a.vmovss_m_x(mem(RSP, 520), XMM5)
    a.xor_r32_r32(RBX, RBX)
    a.label(".ssl_sc")
    a.cmp_r64_r64(RBX, R13); a.jae(".ssl_sd")
    a.vmovss_x_m(XMM0, mem(R12, 0, RBX, 4))
    a.vmovss_x_m(XMM1, mem(RSP, 512))
    a.vsubss(XMM0, XMM0, XMM1)
    a.vmulss_m(XMM0, XMM0, mem(RSP, 516))
    a.call("fn_expf")
    a.vmovss_x_m(XMM1, mem(RSP, 520))
    a.vaddss(XMM1, XMM1, XMM0)
    a.vmovss_m_x(mem(RSP, 520), XMM1)

    a.vmovss_x_m(XMM1, mem(RSP, 63 * 8))
    a.vucomiss(XMM0, XMM1); a.jbe(".ssl_sn")
    a.vmovd_r32_x(R14, XMM0)
    a.mov_r32_imm32(RCX, 62)
    a.label(".ssl_ins")
    a.cmp_r64_imm(RCX, 0); a.jl(".ssl_put")
    a.vmovss_x_m(XMM1, mem(RSP, 0, RCX, 8))
    a.vucomiss(XMM0, XMM1); a.jbe(".ssl_put")
    a.mov_r64_mem(RAX, mem(RSP, 0, RCX, 8))
    a.mov_mem_r64(mem(RSP, 8, RCX, 8), RAX)
    a.dec_r64(RCX); a.jmp(".ssl_ins")
    a.label(".ssl_put")
    a.inc_r64(RCX)
    a.mov_mem_r32(mem(RSP, 0, RCX, 8), R14)
    a.mov_mem_r32(mem(RSP, 4, RCX, 8), RBX)
    a.label(".ssl_sn")
    a.inc_r64(RBX); a.jmp(".ssl_sc")

    # 3. Top-p nucleus cutoff
    a.label(".ssl_sd")
    a.mov_r64_mem(RBP, mem(RSP, 528))
    a.vmovss_x_m(XMM2, mem(RSP, 520))
    a.vmulss_m(XMM2, XMM2, mem(RBP, S_TOP_P))
    a.vxorps_x(XMM3, XMM3, XMM3)
    a.xor_r32_r32(R15, R15)
    a.label(".ssl_nuc")
    a.cmp_r64_imm(R15, 64); a.jae(".ssl_nd")
    a.vmovss_x_m(XMM0, mem(RSP, 0, R15, 8))
    a.vaddss(XMM3, XMM3, XMM0)
    a.inc_r64(R15)
    a.vucomiss(XMM3, XMM2); a.jae(".ssl_nd")
    a.jmp(".ssl_nuc")

    # 4. xorshift64 RNG on slot.seed
    a.label(".ssl_nd")
    a.mov_r64_mem(RAX, mem(RBP, S_SEED))
    a.test_r64_r64(RAX, RAX); a.jnz(".ssl_rnz")
    a.mov_r64_imm64(RAX, 88172645463325252)
    a.label(".ssl_rnz")
    a.mov_r64_r64(RCX, RAX); a.shl_r64_imm(RCX, 13); a.xor_r64_r64(RAX, RCX)
    a.mov_r64_r64(RCX, RAX); a.shr_r64_imm(RCX, 7);  a.xor_r64_r64(RAX, RCX)
    a.mov_r64_r64(RCX, RAX); a.shl_r64_imm(RCX, 17); a.xor_r64_r64(RAX, RCX)
    a.mov_mem_r64(mem(RBP, S_SEED), RAX)

    a.shr_r64_imm(RAX, 32)
    a.vcvtsi2ss_r64(XMM0, XMM0, RAX)
    a.vmulss_m(XMM0, XMM0, rip("ro_f32_inv2p32"))
    a.vmulss(XMM0, XMM0, XMM3)

    a.vxorps_x(XMM1, XMM1, XMM1)
    a.xor_r32_r32(RCX, RCX)
    a.label(".ssl_pk")
    a.vmovss_x_m(XMM2, mem(RSP, 0, RCX, 8))
    a.vaddss(XMM1, XMM1, XMM2)
    a.vucomiss(XMM1, XMM0); a.jae(".ssl_ok")
    a.inc_r64(RCX)
    a.cmp_r64_r64(RCX, R15); a.jb(".ssl_pk")
    a.dec_r64(RCX)
    a.label(".ssl_ok")
    a.mov_r32_mem(RAX, mem(RSP, 4, RCX, 8))
    a.add_r64_imm(RSP, 536)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBP); a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_serve_init_gpu_multi_slot()
    # Assumes fn_cuda_init_soft() already succeeded and active_tier == TIER_GPU.
    # Uploads dense weights, RoPE, shared scratch, then eagerly allocates N slot KV caches.
    # =========================================================================
    a.label("fn_serve_init_gpu_multi_slot")
    a.push(RBX); a.push(RBP); a.push(R12); a.push(R13); a.push(R14); a.push(R15)
    a.sub_r64_imm(RSP, 72)  # RSP%16==0

    # 1. Load PTX_QWEN3_Q8_0 module & resolve 13 kernel handles
    a.lea(RDI, rip("ptx_qwen3_mod"))
    a.call("fn_gpu_load_module")
    a.mov_r64_r64(R12, RAX)
    for kn_lbl, kf_sym in [
        ("kn_embed_q8_0", "kf_embed_q8_0"),
        ("kn_embed_q4_k", "kf_embed_q4_k"),
        ("kn_rmsnorm", "kf_rmsnorm"),
        ("kn_add_rmsnorm", "kf_add_rmsnorm"),
        ("kn_matvec_q8_0", "kf_matvec_q8_0"),
        ("kn_matvec_q4_k", "kf_matvec_q4_k"),
        ("kn_matvec_q6_k", "kf_matvec_q6_k"),
        ("kn_matvec_qkv_q8_0", "kf_matvec_qkv_q8_0"),
        ("kn_matvec_gus_q8_0", "kf_matvec_gus_q8_0"),
        ("kn_swiglu", "kf_swiglu"),
        ("kn_qk_norm_rope_kv", "kf_qk_norm_rope_kv"),
        ("kn_gqa_attn", "kf_gqa_attn"),
        ("kn_argmax", "kf_argmax"),
    ]:
        a.mov_r64_r64(RDI, R12)
        a.lea(RSI, rip(kn_lbl))
        a.call("fn_gpu_get_func")
        a.mov_mem_r64(rip(kf_sym), RAX)

    # 2. Populate k_ptrs[0..15]
    a.lea(R8, rip("k_args")); a.lea(R9, rip("k_ptrs"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sg_kp")
    a.lea(RAX, mem(R8, 0, RCX, 8)); a.mov_mem_r64(mem(R9, 0, RCX, 8), RAX)
    a.inc_r64(RCX); a.cmp_r64_imm(RCX, 16); a.jb(".sg_kp")

    # 3. Upload GGUF weights
    a.mov_r64_mem(R12, rip("gguf_base"))
    a.add_r64_mem(R12, rip("gguf_size"))
    a.mov_r64_mem(R13, rip("gguf_data_base"))
    a.sub_r64_r64(R12, R13)
    a.mov_r64_r64(RDI, R12); a.call("fn_gpu_alloc")
    a.mov_r64_r64(R14, RAX); a.mov_mem_r64(rip("d_weights_base"), R14)
    a.mov_r64_r64(RDI, R14); a.mov_r64_r64(RSI, R13); a.mov_r64_r64(RDX, R12)
    a.call("fn_gpu_htod")

    # Patch tensor pointers -> GPU CUdeviceptrs
    a.mov_r64_r64(R15, R14); a.sub_r64_r64(R15, R13)
    for sym in ["w_token_embd", "w_output_norm", "w_output"]:
        sk = a.new_label("sgf")
        a.mov_r64_mem(RAX, rip(sym)); a.test_r64_r64(RAX, RAX); a.jz(sk)
        a.add_r64_r64(RAX, R15); a.mov_mem_r64(rip(sym), RAX)
        a.label(sk)
    a.lea(RCX, rip("w_layers")); a.mov_r32_imm32(RDX, MAX_LAYERS * LAYER_SLOTS)
    a.label(".sg_fl")
    a.mov_r64_mem(RAX, mem(RCX)); a.test_r64_r64(RAX, RAX); a.jz(".sg_fln")
    a.add_r64_r64(RAX, R15); a.mov_mem_r64(mem(RCX), RAX)
    a.label(".sg_fln")
    a.add_r64_imm(RCX, 8); a.dec_r64(RDX); a.jnz(".sg_fl")

    # 4. Derived dims & KV strides
    a.mov_r64_mem(RAX, rip("m_n_heads")); a.mov_r64_mem(RCX, rip("m_head_dim"))
    a.imul_r64_r64(RAX, RCX); a.mov_mem_r64(rip("m_q_dim"), RAX)
    a.mov_r64_mem(RAX, rip("m_n_kv_heads")); a.imul_r64_r64(RAX, RCX); a.mov_mem_r64(rip("m_kv_dim"), RAX)
    a.mov_r64_mem(RAX, rip("m_n_heads")); a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RBX, rip("m_n_kv_heads")); a.div_r64(RBX); a.mov_mem_r64(rip("m_gqa_ratio"), RAX)
    a.vcvtsi2ss_r64(XMM0, XMM0, RCX); a.vsqrtss(XMM0, XMM0, XMM0)
    a.vmovss_x_m(XMM1, rip("g_f32_one")); a.vdivss(XMM0, XMM1, XMM0)
    a.vmovd_r32_x(RAX, XMM0); a.mov_mem_r64(rip("m_attn_scale"), RAX)

    a.mov_r64_mem(RAX, rip("m_head_dim")); a.shl_r64_imm(RAX, 1); a.mov_mem_r64(rip("kv_pos_stride"), RAX)
    a.mov_r64_mem(RCX, rip("cfg_ctx")); a.imul_r64_r64(RAX, RCX); a.mov_mem_r64(rip("kv_head_stride"), RAX)
    a.mov_r64_mem(RCX, rip("m_n_kv_heads")); a.imul_r64_r64(RAX, RCX); a.mov_mem_r64(rip("kv_kv_stride"), RAX)
    a.shl_r64_imm(RAX, 1); a.mov_mem_r64(rip("kv_layer_stride"), RAX)
    a.mov_r64_mem(RCX, rip("m_n_layers")); a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("slot_kv_bytes"), RAX)
    a.mov_mem_r64(rip("slot_total_bytes"), RAX)

    # 5. Precompute & upload RoPE cos/sin
    a.mov_r64_mem(R12, rip("m_head_dim")); a.shr_r64_imm(R12, 1)
    a.mov_r64_mem(R13, rip("cfg_ctx"))
    a.mov_r64_r64(R14, R13); a.imul_r64_r64(R14, R12); a.shl_r64_imm(R14, 2)
    a.mov_r64_r64(RDI, R14); a.shl_r64_imm(RDI, 1); a.call("fn_mmap_anon")
    a.mov_r64_r64(RBP, RAX); a.lea(RBX, mem(RBP, 0, R14, 1))
    a.vmovss_x_m(XMM0, rip("m_rope_base")); a.vcvtss2sd(XMM0, XMM0, XMM0)
    a.vmovsd_m_x(mem(RSP, 8), XMM0)
    a.xor_r32_r32(R15, R15)
    a.label(".sgr_i")
    a.cmp_r64_r64(R15, R12); a.jae(".sgr_up")
    a.vcvtsi2sd_r64(XMM0, XMM0, R15); a.vmovsd_x_m(XMM1, rip("g_f64_neg2")); a.vmulsd(XMM0, XMM0, XMM1)
    a.mov_r64_mem(RAX, rip("m_head_dim")); a.vcvtsi2sd_r64(XMM1, XMM1, RAX); a.vdivsd(XMM0, XMM0, XMM1)
    a.vmovsd_m_x(mem(RSP, 16), XMM0)
    a.fld_m64(mem(RSP, 16)); a.fld_m64(mem(RSP, 8)); a.fyl2x()
    a.emit(0xD9, 0xC0); a.emit(0xD9, 0xFC); a.emit(0xDC, 0xE9); a.emit(0xD9, 0xC9)
    a.emit(0xD9, 0xF0); a.emit(0xD9, 0xE8); a.emit(0xDE, 0xC1); a.emit(0xD9, 0xFD); a.emit(0xDD, 0xD9)
    a.fstp_m64(mem(RSP, 24))
    a.vmovsd_x_m(XMM2, mem(RSP, 24))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sgr_p")
    a.cmp_r64_r64(RCX, R13); a.jae(".sgr_in")
    a.vcvtsi2sd_r64(XMM0, XMM0, RCX); a.vmulsd(XMM0, XMM0, XMM2); a.vmovsd_m_x(mem(RSP, 32), XMM0)
    a.fld_m64(mem(RSP, 32)); a.fsincos(); a.fstp_m32(mem(RSP, 40)); a.fstp_m32(mem(RSP, 44))
    a.mov_r64_r64(RAX, RCX); a.imul_r64_r64(RAX, R12); a.add_r64_r64(RAX, R15)
    a.mov_r32_mem(RDX, mem(RSP, 40)); a.mov_mem_r32(mem(RBP, 0, RAX, 4), RDX)
    a.mov_r32_mem(RDX, mem(RSP, 44)); a.mov_mem_r32(mem(RBX, 0, RAX, 4), RDX)
    a.inc_r64(RCX); a.jmp(".sgr_p")
    a.label(".sgr_in")
    a.inc_r64(R15); a.jmp(".sgr_i")

    a.label(".sgr_up")
    a.mov_r64_r64(RDI, R14); a.call("fn_gpu_alloc"); a.mov_mem_r64(rip("d_rope_cos"), RAX)
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, RBP); a.mov_r64_r64(RDX, R14); a.call("fn_gpu_htod")
    a.mov_r64_r64(RDI, R14); a.call("fn_gpu_alloc"); a.mov_mem_r64(rip("d_rope_sin"), RAX)
    a.mov_r64_r64(RDI, RAX); a.mov_r64_r64(RSI, RBX); a.mov_r64_r64(RDX, R14); a.call("fn_gpu_htod")

    # 6. Shared activation scratch buffers
    a.xor_r32_r32(R12, R12)
    buf_specs = [
        ("d_x", "m_d_model"), ("d_xb", "m_d_model"), ("d_xb2", "m_d_model"),
        ("d_q", "m_q_dim"), ("d_attn_out", "m_q_dim"),
        ("d_k", "m_kv_dim"), ("d_v", "m_kv_dim"),
        ("d_gate", "m_d_ff"), ("d_up", "m_d_ff"),
        ("d_logits", "tok_count"),
    ]
    for _, dim_sym in buf_specs:
        a.mov_r64_mem(RAX, rip(dim_sym)); a.shl_r64_imm(RAX, 2)
        a.add_r64_imm(RAX, 255); a.and_r64_imm(RAX, -256); a.add_r64_r64(R12, RAX)
    a.add_r64_imm(R12, 512)
    a.mov_r64_r64(RDI, R12); a.call("fn_gpu_alloc"); a.mov_r64_r64(R13, RAX)
    for dst_sym, dim_sym in buf_specs:
        a.mov_mem_r64(rip(dst_sym), R13)
        a.mov_r64_mem(RAX, rip(dim_sym)); a.shl_r64_imm(RAX, 2)
        a.add_r64_imm(RAX, 255); a.and_r64_imm(RAX, -256); a.add_r64_r64(R13, RAX)
    a.mov_mem_r64(rip("d_next_tok"), R13); a.add_r64_imm(R13, 256)
    a.mov_mem_r64(rip("d_tok_pos"), R13)

    # 7. Create stream
    a.call("fn_gpu_stream_create")

    # 8. Query live cuMemGetInfo_v2 to size N slots cleanly within live_free - 512 MiB & 7639 MiB
    a.lea(RDI, mem(RSP, 0)); a.lea(RSI, mem(RSP, 8))
    a.call_mem(rip("got_cuMemGetInfo_v2"))
    a.mov_r64_mem(RAX, mem(RSP, 0))  # live_free
    a.mov_r64_imm64(RCX, VRAM_HEADROOM_BYTES)
    a.cmp_r64_r64(RAX, RCX); a.jbe("fn_vram_oom")
    a.sub_r64_r64(RAX, RCX)  # avail_live = live_free - 512 MiB

    a.mov_r64_mem(RDX, rip("vram_ceiling"))
    a.mov_r64_mem(RCX, rip("vram_alloc_bytes"))
    a.sub_r64_r64(RDX, RCX)  # avail_cap = vram_ceiling - vram_alloc
    a.cmp_r64_r64(RAX, RDX); a.jbe(".sg_av_ok")
    a.mov_r64_r64(RAX, RDX)
    a.label(".sg_av_ok")

    # max_fit = floor(avail / slot_kv_bytes), clamped to MAX_SLOTS
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RCX, rip("slot_kv_bytes"))
    a.div_r64(RCX)  # RAX = max_fit
    a.cmp_r64_imm(RAX, MAX_SLOTS); a.jbe(".sg_mf_ok")
    a.mov_r32_imm32(RAX, MAX_SLOTS)
    a.label(".sg_mf_ok")

    a.mov_r64_mem(RBX, rip("cfg_slots"))
    a.test_r64_r64(RBX, RBX); a.jnz(".sg_exp_slots")
    # auto
    a.test_r64_r64(RAX, RAX); a.jz("fn_vram_oom")
    a.mov_r64_r64(RBX, RAX)
    a.jmp(".sg_alloc_slots")

    a.label(".sg_exp_slots")
    a.cmp_r64_imm(RBX, MAX_SLOTS); a.ja(".sg_slots_fail")
    a.cmp_r64_r64(RBX, RAX); a.ja("fn_vram_oom")

    a.label(".sg_alloc_slots")
    a.mov_mem_r64(rip("srv_active_slots"), RBX)
    a.xor_r32_r32(R12, R12)
    a.lea(R13, rip("slot_kv_ptrs"))
    a.label(".sg_al_l")
    a.cmp_r64_r64(R12, RBX); a.jae(".sg_al_done")
    a.mov_r64_mem(RDI, rip("slot_kv_bytes"))
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(mem(R13, 0, R12, 8), RAX)
    a.inc_r64(R12); a.jmp(".sg_al_l")

    a.label(".sg_al_done")
    a.mov_r64_mem(RAX, rip("slot_kv_ptrs"))
    a.mov_mem_r64(rip("d_kv_cache"), RAX)
    a.call("fn_cuda_update_vram_mib")
    a.add_r64_imm(RSP, 72)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBP); a.pop(RBX)
    a.ret()

    a.label(".sg_slots_fail")
    a.mov_r32_imm32(RDI, 2)
    a.lea(RSI, rip("str_srv_err_slots"))
    a.mov_r32_imm32(RDX, len("ERROR: requested --slots exceeds VRAM budget or MAX_SLOTS=16\n"))
    a.call("sys_write")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # =========================================================================
    # fn_serve_init_tier_and_slots()
    # Routes --tier auto|cpu|gpu|hybrid and initializes runtime + N slots.
    # =========================================================================
    a.label("fn_serve_init_tier_and_slots")
    a.push(RBX); a.push(R12); a.push(R13); a.push(R14)
    a.sub_r64_imm(RSP, 24)  # RSP%16==0

    a.mov_r64_mem(RAX, rip("cfg_tier"))
    a.cmp_r64_imm(RAX, TIER_CPU); a.je(".sit_cpu_req")
    a.cmp_r64_imm(RAX, TIER_HYBRID); a.je(".sit_hybrid")
    a.cmp_r64_imm(RAX, TIER_GPU); a.je(".sit_gpu_req")

    # TIER_AUTO: if m_n_experts > 0 -> hybrid
    a.cmp_mem64_imm(rip("m_n_experts"), 0)
    a.jne(".sit_hybrid")

    # Dense auto: probe CUDA + check weights + 1 slot <= vram_ceiling
    a.call("fn_cuda_init_soft")
    a.test_r64_r64(RAX, RAX); a.js(".sit_cpu_go")

    # Compute weights + 1 slot KV + 16 MiB
    a.mov_r64_mem(R12, rip("gguf_base")); a.add_r64_mem(R12, rip("gguf_size"))
    a.mov_r64_mem(RCX, rip("gguf_data_base")); a.sub_r64_r64(R12, RCX)
    a.mov_r64_mem(RAX, rip("m_head_dim")); a.shl_r64_imm(RAX, 1)
    a.imul_r64_mem(RAX, rip("cfg_ctx")) if hasattr(a, "imul_r64_mem") else None
    a.mov_r64_mem(RCX, rip("cfg_ctx")); a.imul_r64_r64(RAX, RCX)
    a.mov_r64_mem(RCX, rip("m_n_kv_heads")); a.imul_r64_r64(RAX, RCX)
    a.shl_r64_imm(RAX, 1)
    a.mov_r64_mem(RCX, rip("m_n_layers")); a.imul_r64_r64(RAX, RCX)
    a.add_r64_r64(R12, RAX)
    a.add_r64_imm(R12, 16 * 1024 * 1024)
    a.cmp_r64_mem(R12, rip("vram_ceiling"))
    a.jbe(".sit_gpu_go")

    # Does not fit on GPU -> destroy CUDA ctx and fall back to CPU
    a.mov_r64_mem(RDI, rip("cu_ctx")); a.call_mem(rip("got_cuCtxDestroy_v2"))
    a.mov_mem64_imm32(rip("cu_ctx"), 0)
    a.jmp(".sit_cpu_go")

    # Explicit --tier gpu
    a.label(".sit_gpu_req")
    a.call("fn_cuda_init")  # fatal on CUDA error
    a.mov_r64_mem(R12, rip("gguf_base")); a.add_r64_mem(R12, rip("gguf_size"))
    a.mov_r64_mem(RCX, rip("gguf_data_base")); a.sub_r64_r64(R12, RCX)
    a.mov_r64_mem(RAX, rip("m_head_dim")); a.shl_r64_imm(RAX, 1)
    a.mov_r64_mem(RCX, rip("cfg_ctx")); a.imul_r64_r64(RAX, RCX)
    a.mov_r64_mem(RCX, rip("m_n_kv_heads")); a.imul_r64_r64(RAX, RCX)
    a.shl_r64_imm(RAX, 1)
    a.mov_r64_mem(RCX, rip("m_n_layers")); a.imul_r64_r64(RAX, RCX)
    a.add_r64_r64(R12, RAX)
    a.add_r64_imm(R12, 16 * 1024 * 1024)
    a.cmp_r64_mem(R12, rip("vram_ceiling"))
    a.ja("fn_vram_oom")

    a.label(".sit_gpu_go")
    a.mov_mem64_imm32(rip("active_tier"), TIER_GPU)
    a.call("fn_serve_init_gpu_multi_slot")
    a.jmp(".sit_print_ready")

    # Explicit --tier cpu
    a.label(".sit_cpu_req")
    a.cmp_mem64_imm(rip("m_n_experts"), 0)
    a.je(".sit_cpu_go")
    a.mov_r32_imm32(RDI, 2); a.lea(RSI, rip("str_srv_err_cpu_moe"))
    a.mov_r32_imm32(RDX, len("ERROR: --tier cpu does not support MoE models\n"))
    a.call("sys_write")
    a.mov_r32_imm32(RDI, 1); a.call("sys_exit_group")

    a.label(".sit_cpu_go")
    a.mov_mem64_imm32(rip("active_tier"), TIER_CPU)
    a.mov_mem64_imm32(rip("st_vram_used_mib"), 0)
    a.call("fn_init_runtime")
    a.call("fn_pool_init")
    # Compute kv_bytes_per_slot = kv_layer_stride * m_n_layers
    a.mov_r64_mem(RAX, rip("kv_layer_stride"))
    a.mov_r64_mem(RCX, rip("m_n_layers"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("slot_kv_bytes"), RAX)
    a.mov_mem_r64(rip("slot_total_bytes"), RAX)

    a.mov_r64_mem(RBX, rip("cfg_slots"))
    a.test_r64_r64(RBX, RBX); a.jnz(".sit_cpu_ns")
    a.mov_r32_imm32(RBX, 4)  # default 4 slots on CPU
    a.label(".sit_cpu_ns")
    a.cmp_r64_imm(RBX, MAX_SLOTS); a.jbe(".sit_cpu_n_ok")
    a.mov_r32_imm32(RBX, MAX_SLOTS)
    a.label(".sit_cpu_n_ok")
    a.mov_mem_r64(rip("srv_active_slots"), RBX)
    a.mov_r64_mem(RAX, rip("kv_cache_base"))
    a.mov_mem_r64(rip("slot_kv_ptrs"), RAX)
    a.mov_r32_imm32(R12, 1)
    a.lea(R13, rip("slot_kv_ptrs"))
    a.label(".sit_cpu_al")
    a.cmp_r64_r64(R12, RBX); a.jae(".sit_print_ready")
    a.mov_r64_mem(RDI, rip("slot_kv_bytes")); a.call("fn_mmap_anon")
    a.mov_mem_r64(mem(R13, 0, R12, 8), RAX)
    a.inc_r64(R12); a.jmp(".sit_cpu_al")

    # Hybrid Split MoE tier
    a.label(".sit_hybrid")
    a.mov_mem64_imm32(rip("active_tier"), TIER_HYBRID)
    # Pre-estimate per-slot bytes if explicit --slots > 1 so planner reserves VRAM before placing GPU experts
    a.mov_r64_mem(RBX, rip("cfg_slots"))
    a.cmp_r64_imm(RBX, MAX_SLOTS); a.ja(".sit_hyb_sfail")
    a.cmp_r64_imm(RBX, 1); a.jbe(".sit_hyb_nores")
    # Reserve conservative 150 MiB * (cfg_slots - 1) before planner places routed experts
    a.lea(RAX, mem(RBX, -1))
    a.mov_r64_imm64(RCX, 150 * 1024 * 1024)
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("hybrid_vram_reserve"), RAX)
    a.label(".sit_hyb_nores")

    a.call("fn_hybrid_init_runtime")
    a.call("fn_pool_init")

    # Compute exact per-slot bytes: kv + ssm + conv
    a.mov_r64_mem(RAX, rip("kv_layer_stride"))
    a.mov_r64_mem(RCX, rip("n_full_attn_layers"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("slot_kv_bytes"), RAX)
    a.mov_r64_r64(R14, RAX)

    a.mov_r64_mem(RAX, rip("ssm_state_stride"))
    a.mov_r64_mem(RCX, rip("n_recr_layers"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("slot_ssm_bytes"), RAX)
    a.add_r64_r64(R14, RAX)

    a.mov_r64_mem(RAX, rip("conv_state_stride"))
    a.mov_r64_mem(RCX, rip("n_recr_layers"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("slot_conv_bytes"), RAX)
    a.add_r64_r64(R14, RAX)
    a.mov_mem_r64(rip("slot_total_bytes"), R14)

    # Slot 0 already allocated by fn_hybrid_init_runtime
    a.mov_r64_mem(RAX, rip("d_kv_cache")); a.mov_mem_r64(rip("slot_kv_ptrs"), RAX)
    a.mov_r64_mem(RAX, rip("d_ssm_state")); a.mov_mem_r64(rip("slot_ssm_ptrs"), RAX)
    a.mov_r64_mem(RAX, rip("d_conv_state")); a.mov_mem_r64(rip("slot_conv_ptrs"), RAX)

    # Check how many extra slots fit in live_free - 512 MiB & vram_ceiling
    a.lea(RDI, mem(RSP, 0)); a.lea(RSI, mem(RSP, 8))
    a.call_mem(rip("got_cuMemGetInfo_v2"))
    a.mov_r64_mem(RAX, mem(RSP, 0))
    a.mov_r64_imm64(RCX, VRAM_HEADROOM_BYTES)
    a.cmp_r64_r64(RAX, RCX); a.jbe(".sit_hyb_extra0")
    a.sub_r64_r64(RAX, RCX)
    a.mov_r64_mem(RDX, rip("vram_ceiling"))
    a.mov_r64_mem(RCX, rip("vram_alloc_bytes"))
    a.sub_r64_r64(RDX, RCX)
    a.cmp_r64_r64(RAX, RDX); a.jbe(".sit_hyb_av")
    a.mov_r64_r64(RAX, RDX)
    a.label(".sit_hyb_av")
    a.xor_r32_r32(RDX, RDX)
    a.div_r64(R14)  # RAX = extra_fit
    a.jmp(".sit_hyb_tot")
    a.label(".sit_hyb_extra0")
    a.xor_r32_r32(RAX, RAX)

    a.label(".sit_hyb_tot")
    a.inc_r64(RAX)  # total_fit = 1 + extra_fit
    a.cmp_r64_imm(RAX, MAX_SLOTS); a.jbe(".sit_hyb_mf")
    a.mov_r32_imm32(RAX, MAX_SLOTS)
    a.label(".sit_hyb_mf")

    a.mov_r64_mem(RBX, rip("cfg_slots"))
    a.test_r64_r64(RBX, RBX); a.jnz(".sit_hyb_exp")
    a.mov_r64_r64(RBX, RAX)
    a.jmp(".sit_hyb_al")
    a.label(".sit_hyb_exp")
    a.cmp_r64_r64(RBX, RAX); a.ja("fn_vram_oom")

    a.label(".sit_hyb_al")
    a.mov_mem_r64(rip("srv_active_slots"), RBX)
    a.mov_r32_imm32(R12, 1)
    a.label(".sit_hyb_al_l")
    a.cmp_r64_r64(R12, RBX); a.jae(".sit_hyb_done")
    a.mov_r64_mem(RDI, rip("slot_kv_bytes")); a.call("fn_gpu_alloc")
    a.lea(R13, rip("slot_kv_ptrs")); a.mov_mem_r64(mem(R13, 0, R12, 8), RAX)
    a.mov_r64_mem(RDI, rip("slot_ssm_bytes")); a.test_r64_r64(RDI, RDI); a.jz(".sit_hyb_ns")
    a.call("fn_gpu_alloc")
    a.lea(R13, rip("slot_ssm_ptrs")); a.mov_mem_r64(mem(R13, 0, R12, 8), RAX)
    a.mov_r64_r64(RDI, RAX); a.xor_r32_r32(RSI, RSI); a.mov_r64_mem(RDX, rip("slot_ssm_bytes"))
    a.call("fn_gpu_memset")
    a.mov_r64_mem(RDI, rip("slot_conv_bytes")); a.call("fn_gpu_alloc")
    a.lea(R13, rip("slot_conv_ptrs")); a.mov_mem_r64(mem(R13, 0, R12, 8), RAX)
    a.mov_r64_r64(RDI, RAX); a.xor_r32_r32(RSI, RSI); a.mov_r64_mem(RDX, rip("slot_conv_bytes"))
    a.call("fn_gpu_memset")
    a.label(".sit_hyb_ns")
    a.inc_r64(R12); a.jmp(".sit_hyb_al_l")

    a.label(".sit_hyb_done")
    a.mov_r64_mem(RAX, rip("vram_alloc_bytes")); a.shr_r64_imm(RAX, 20)
    a.mov_mem_r64(rip("st_vram_used_mib"), RAX)

    # Print startup banner to stderr
    a.label(".sit_print_ready")
    a.mov_r64_mem(R12, rip("srv_resp_buf"))
    a.mov_r64_r64(RDI, R12); a.lea(RSI, rip("str_srv_ready1")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_srv_t_cpu"))
    a.cmp_mem64_imm(rip("active_tier"), TIER_GPU); a.jne(".spr_t2")
    a.lea(RSI, rip("str_srv_t_gpu"))
    a.label(".spr_t2")
    a.cmp_mem64_imm(rip("active_tier"), TIER_HYBRID); a.jne(".spr_t3")
    a.lea(RSI, rip("str_srv_t_hyb"))
    a.label(".spr_t3")
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("str_srv_ready2")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("srv_active_slots")); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("str_srv_ready3")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("cfg_ctx")); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("str_srv_ready4")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("st_vram_used_mib")); a.call("fn_append_u64")
    a.mov_r64_r64(RDI, RAX); a.lea(RSI, rip("str_srv_ready5")); a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX); a.mov_r64_mem(RSI, rip("cfg_port")); a.call("fn_append_u64")
    a.mov_mem8_imm8(mem(RAX), ord("\n")); a.inc_r64(RAX)
    a.mov_r64_r64(RDX, RAX); a.sub_r64_r64(RDX, R12)
    a.mov_r32_imm32(RDI, 2); a.mov_r64_r64(RSI, R12); a.call("sys_write")

    a.add_r64_imm(RSP, 24)
    a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()

    a.label(".sit_hyb_sfail")
    a.mov_r32_imm32(RDI, 2); a.lea(RSI, rip("str_srv_err_slots"))
    a.mov_r32_imm32(RDX, len("ERROR: requested --slots exceeds VRAM budget or MAX_SLOTS=16\n"))
    a.call("sys_write")
    a.mov_r32_imm32(RDI, 1); a.call("sys_exit_group")

    # =========================================================================
    # fn_serve_reset_slot(rdi=slot_idx)
    # Zeroes GDN d_ssm_state and d_conv_state for slot_idx when on hybrid tier.
    # =========================================================================
    a.label("fn_serve_reset_slot")
    a.cmp_mem64_imm(rip("active_tier"), TIER_HYBRID)
    a.jne(".srs_ret")
    a.push(RBX)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_mem(RDX, rip("slot_ssm_bytes"))
    a.test_r64_r64(RDX, RDX); a.jz(".srs_done")
    a.lea(R8, rip("slot_ssm_ptrs"))
    a.mov_r64_mem(RDI, mem(R8, 0, RBX, 8))
    a.xor_r32_r32(RSI, RSI)
    a.call("fn_gpu_memset")
    a.lea(R8, rip("slot_conv_ptrs"))
    a.mov_r64_mem(RDI, mem(R8, 0, RBX, 8))
    a.xor_r32_r32(RSI, RSI)
    a.mov_r64_mem(RDX, rip("slot_conv_bytes"))
    a.call("fn_gpu_memset")
    a.label(".srs_done")
    a.pop(RBX)
    a.label(".srs_ret")
    a.ret()

    # =========================================================================
    # fn_serve_forward_token(rdi=slot_idx, rsi=tok_id, rdx=pos, rcx=compute_logits) -> rax (next_tok)
    # Unified B=1 forward pass across CPU, GPU (lazy per-slot CUDA Graph + fallback), and Hybrid.
    # =========================================================================
    a.label("fn_serve_forward_token")
    a.push(RBX); a.push(RBP); a.push(R12); a.push(R13); a.push(R14); a.push(R15)
    a.sub_r64_imm(RSP, 24)  # RSP%16==0

    a.mov_r64_r64(R12, RDI)  # slot_idx
    a.mov_r64_r64(R13, RSI)  # tok_id
    a.mov_r64_r64(R14, RDX)  # pos
    a.mov_r64_r64(R15, RCX)  # compute_logits
    # RBP = &srv_slots[slot_idx * SLOT_STRIDE]
    a.imul_r64_r64_imm(RBP, R12, SLOT_STRIDE)
    a.lea(RAX, rip("srv_slots")); a.add_r64_r64(RBP, RAX)

    a.mov_r64_mem(RAX, rip("active_tier"))
    a.cmp_r64_imm(RAX, TIER_GPU); a.je(".sft_gpu")
    a.cmp_r64_imm(RAX, TIER_HYBRID); a.je(".sft_hybrid")

    # --- TIER_CPU ---
    a.lea(R8, rip("slot_kv_ptrs"))
    a.mov_r64_mem(RAX, mem(R8, 0, R12, 8))
    a.mov_mem_r64(rip("kv_cache_base"), RAX)
    a.mov_r64_r64(RDI, R13); a.mov_r64_r64(RSI, R14); a.mov_r64_r64(RDX, R15)
    a.call("fn_forward_token")
    a.test_r64_r64(R15, R15); a.jz(".sft_ret")
    a.cmp_mem32_imm(mem(RBP, S_TEMP), 0); a.je(".sft_ret")
    a.mov_r64_mem(RDI, rip("act_logits"))
    a.mov_r64_r64(RSI, RBP)
    a.call("fn_serve_sample_logits")
    a.jmp(".sft_ret")

    # --- TIER_GPU (lazy per-slot CUDA Graph capture + direct launch fallback) ---
    a.label(".sft_gpu")
    a.lea(R8, rip("slot_kv_ptrs"))
    a.mov_r64_mem(RAX, mem(R8, 0, R12, 8))
    a.mov_mem_r64(rip("d_kv_cache"), RAX)

    # Pack [tok_id, pos] -> d_tok_pos
    a.lea(R8, rip("host_tok_pos"))
    a.mov_mem_r32(mem(R8, 0), R13)
    a.mov_mem_r32(mem(R8, 4), R14)
    a.mov_r64_mem(RDI, rip("d_tok_pos")); a.mov_r64_r64(RSI, R8); a.mov_r32_imm32(RDX, 8)
    a.call("fn_gpu_htod_async")

    a.test_r64_r64(R15, R15); a.jz(".sft_gpu_pf")

    # Decode step (compute_logits == 1)
    a.lea(R8, rip("slot_graph_decode"))
    a.mov_r64_mem(RDI, mem(R8, 0, R12, 8))
    a.test_r64_r64(RDI, RDI); a.jnz(".sft_gpu_gl")

    # Lazy capture if not previously failed
    a.lea(R9, rip("slot_graph_failed"))
    a.cmp_mem64_imm(mem(R9, 0, R12, 8), 0); a.jne(".sft_gpu_direct_dec")
    a.mov_r32_imm32(RDI, 1); a.call("fn_gpu_try_capture_slot")
    a.test_r64_r64(RAX, RAX); a.jz(".sft_gpu_cap_fail_dec")
    a.lea(R8, rip("slot_graph_decode"))
    a.mov_mem_r64(mem(R8, 0, R12, 8), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.label(".sft_gpu_gl")
    a.call("fn_gpu_graph_launch")
    a.jmp(".sft_gpu_pick")

    a.label(".sft_gpu_cap_fail_dec")
    a.lea(R9, rip("slot_graph_failed"))
    a.mov_mem64_imm32(mem(R9, 0, R12, 8), 1)
    a.label(".sft_gpu_direct_dec")
    a.mov_r32_imm32(RDI, 1); a.call("fn_record_forward_pass")

    a.label(".sft_gpu_pick")
    a.cmp_mem32_imm(mem(RBP, S_TEMP), 0); a.jne(".sft_gpu_samp")
    a.lea(RDI, rip("host_next_tok")); a.mov_r64_mem(RSI, rip("d_next_tok")); a.mov_r32_imm32(RDX, 4)
    a.call("fn_gpu_dtoh_async")
    a.call("fn_gpu_stream_sync")
    a.mov_r32_mem(RAX, rip("host_next_tok"))
    a.jmp(".sft_ret")

    a.label(".sft_gpu_samp")
    a.call("fn_gpu_stream_sync")
    a.mov_r64_mem(RDI, rip("h_logits"))
    a.test_r64_r64(RDI, RDI); a.jnz(".sft_gs_hb")
    a.mov_r64_mem(RDI, rip("tok_count")); a.shl_r64_imm(RDI, 2); a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("h_logits"), RAX); a.mov_r64_r64(RDI, RAX)
    a.label(".sft_gs_hb")
    a.mov_r64_mem(RSI, rip("d_logits")); a.mov_r64_mem(RDX, rip("tok_count")); a.shl_r64_imm(RDX, 2)
    a.call("fn_gpu_dtoh")
    a.mov_r64_mem(RDI, rip("h_logits")); a.mov_r64_r64(RSI, RBP)
    a.call("fn_serve_sample_logits")
    a.jmp(".sft_ret")

    # Prefill step (compute_logits == 0)
    a.label(".sft_gpu_pf")
    a.lea(R8, rip("slot_graph_prefill"))
    a.mov_r64_mem(RDI, mem(R8, 0, R12, 8))
    a.test_r64_r64(RDI, RDI); a.jnz(".sft_gpu_pf_gl")
    a.lea(R9, rip("slot_graph_failed"))
    a.cmp_mem64_imm(mem(R9, 0, R12, 8), 0); a.jne(".sft_gpu_direct_pf")
    a.xor_r32_r32(RDI, RDI); a.call("fn_gpu_try_capture_slot")
    a.test_r64_r64(RAX, RAX); a.jz(".sft_gpu_cap_fail_pf")
    a.lea(R8, rip("slot_graph_prefill"))
    a.mov_mem_r64(mem(R8, 0, R12, 8), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.label(".sft_gpu_pf_gl")
    a.call("fn_gpu_graph_launch")
    a.xor_r32_r32(RAX, RAX)
    a.jmp(".sft_ret")
    a.label(".sft_gpu_cap_fail_pf")
    a.lea(R9, rip("slot_graph_failed"))
    a.mov_mem64_imm32(mem(R9, 0, R12, 8), 1)
    a.label(".sft_gpu_direct_pf")
    a.xor_r32_r32(RDI, RDI); a.call("fn_record_forward_pass")
    a.xor_r32_r32(RAX, RAX)
    a.jmp(".sft_ret")

    # --- TIER_HYBRID ---
    a.label(".sft_hybrid")
    # Sync slot sampling params into cfg_*
    a.mov_mem64_imm32(rip("cfg_greedy"), 0)
    a.mov_r64_mem(RAX, mem(RBP, S_TEMP)); a.mov_mem_r64(rip("cfg_temp"), RAX)
    a.mov_r64_mem(RAX, mem(RBP, S_TOP_P)); a.mov_mem_r64(rip("cfg_top_p"), RAX)
    a.mov_r64_mem(RAX, mem(RBP, S_SEED)); a.mov_mem_r64(rip("cfg_seed"), RAX)

    # Swap KV/SSM/Conv pointers for slot_idx
    a.lea(R8, rip("slot_kv_ptrs")); a.mov_r64_mem(RAX, mem(R8, 0, R12, 8)); a.mov_mem_r64(rip("d_kv_cache"), RAX)
    a.lea(R8, rip("slot_ssm_ptrs")); a.mov_r64_mem(RAX, mem(R8, 0, R12, 8)); a.mov_mem_r64(rip("d_ssm_state"), RAX)
    a.lea(R8, rip("slot_conv_ptrs")); a.mov_r64_mem(RAX, mem(R8, 0, R12, 8)); a.mov_mem_r64(rip("d_conv_state"), RAX)

    a.test_r64_r64(R12, R12); a.jnz(".sft_hyb_direct")
    # Slot 0: fast captured CUDA Graph path!
    a.mov_r64_r64(RDI, R13); a.mov_r64_r64(RSI, R14); a.mov_r64_r64(RDX, R15)
    a.call("fn_forward_token_hybrid")
    a.jmp(".sft_hyb_sv")

    # Slots 1..N-1: direct kernel launch path (uses swapped d_kv_cache / d_ssm_state / d_conv_state)
    a.label(".sft_hyb_direct")
    a.mov_r64_mem(R8, rip("h_tok_pos"))
    a.mov_mem_r32(mem(R8, 0), R13); a.mov_mem_r32(mem(R8, 4), R14)
    a.mov_r64_mem(RDI, rip("d_tok_pos")); a.mov_r64_r64(RSI, R8); a.mov_r32_imm32(RDX, 8)
    a.call("fn_gpu_htod_async")

    # Direct token embedding launch (do NOT launch cu_graph_prefix, which bakes slot 0 KV/SSM/Conv)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_token_embd")); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_x"));          a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_tok_pos"));    a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));    a.mov_mem_r64(mem(R10, 24), RAX)
    a.lea(RSI, mem(RAX, 255))
    a.shr_r64_imm(RSI, 8)
    a.mov_r64_mem(RDI, rip("kf_embed_q8_0"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    a.xor_r32_r32(RBX, RBX)  # L = 0
    a.label(".sft_hd_l")
    a.cmp_r64_mem(RBX, rip("m_n_layers")); a.jae(".sft_hd_tail")
    a.lea(R8, rip("layer_exp_on_gpu"))
    a.cmp_mem8_imm(mem(R8, 0, RBX, 1), 0); a.je(".sft_hd_cpu")
    a.mov_r64_r64(RDI, RBX); a.xor_r32_r32(RSI, RSI)  # emit_dtoh = 0
    a.call("fn_h_rec_pre_moe")
    a.mov_r64_r64(RDI, RBX); a.call("fn_h_rec_gpu_moe_and_combine")
    a.jmp(".sft_hd_next")
    a.label(".sft_hd_cpu")
    a.mov_r64_r64(RDI, RBX); a.mov_r32_imm32(RSI, 1)  # emit_dtoh = 1 (copies h_xb, h_topk_ids, h_topk_w)
    a.call("fn_h_rec_pre_moe")
    a.call("fn_gpu_stream_sync")
    # Launch GPU shared expert in parallel with CPU routed experts
    a.lea(R8, rip("cu_graph_shexp"))
    a.mov_r64_mem(RDI, mem(R8, 0, RBX, 8)); a.call("fn_gpu_graph_launch")
    # Populate CPU MoE descriptors for layer RBX
    a.imul_r64_r64_imm(RAX, RBX, LAYER_SLOTS)
    a.lea(R9, rip("wt_layers")); a.add_r64_r64(R9, RAX)
    a.shl_r64_imm(RAX, 3)
    a.lea(R8, rip("w_layers")); a.add_r64_r64(R8, RAX)
    a.mov_r64_mem(RAX, mem(R8, SLOT_FFN_GATE_EXPS * 8)); a.mov_mem_r64(rip("mc_w_gate"), RAX)
    a.mov_r64_mem(RAX, mem(R8, SLOT_FFN_UP_EXPS * 8));   a.mov_mem_r64(rip("mc_w_up"), RAX)
    a.mov_r64_mem(RAX, mem(R8, SLOT_FFN_DOWN_EXPS * 8)); a.mov_mem_r64(rip("mc_w_down"), RAX)
    a.movzx_r64_mem8(RAX, mem(R9, SLOT_FFN_DOWN_EXPS));  a.mov_mem_r64(rip("mc_down_ttype"), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model")); a.shr_r64_imm(RAX, 8)
    a.imul_r64_r64_imm(RAX, RAX, 110); a.mov_mem_r64(rip("mc_gate_row_bytes"), RAX)
    a.mov_r64_mem(RCX, rip("m_d_ff_exp")); a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("mc_gate_exp_bytes"), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff_exp")); a.shr_r64_imm(RAX, 8)
    a.cmp_mem64_imm(rip("mc_down_ttype"), 14); a.je(".sft_hd_q6")
    a.imul_r64_r64_imm(RAX, RAX, 136); a.jmp(".sft_hd_dsz")
    a.label(".sft_hd_q6")
    a.imul_r64_r64_imm(RAX, RAX, 210)
    a.label(".sft_hd_dsz")
    a.mov_mem_r64(rip("mc_down_row_bytes"), RAX)
    a.mov_r64_mem(RCX, rip("m_d_model")); a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("mc_down_exp_bytes"), RAX)
    a.mov_r64_mem(RDI, rip("h_xb")); a.mov_r64_mem(RSI, rip("mc_xb_q15"))
    a.mov_r64_mem(RDX, rip("mc_xb_scales")); a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_mc_quantize_q15")
    a.mov_r64_mem(RDI, rip("m_n_experts_used")); a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RDI, RCX); a.call("fn_dispatch_moe_gate_up")
    a.mov_r64_mem(RDI, rip("h_exp_hidden")); a.mov_r64_mem(RSI, rip("mc_hidden_q15"))
    a.mov_r64_mem(RDX, rip("mc_hidden_scales"))
    a.mov_r64_mem(RCX, rip("m_n_experts_used")); a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RCX, RAX); a.call("fn_mc_quantize_q15")
    a.mov_r64_mem(RDI, rip("m_d_model")); a.call("fn_dispatch_moe_down")
    a.mov_r64_r64(RDI, RBX); a.call("fn_h_rec_post_moe")
    a.label(".sft_hd_next")
    a.inc_r64(RBX); a.jmp(".sft_hd_l")

    a.label(".sft_hd_tail")
    a.test_r64_r64(R15, R15); a.jz(".sft_hd_zero")
    a.call("fn_h_rec_tail_logits")
    a.call("fn_gpu_stream_sync")
    a.call("fn_hybrid_pick_token")
    a.jmp(".sft_hyb_sv")
    a.label(".sft_hd_zero")
    a.call("fn_gpu_stream_sync")
    a.xor_r32_r32(RAX, RAX)

    a.label(".sft_hyb_sv")
    a.mov_r64_mem(RCX, rip("cfg_seed")); a.mov_mem_r64(mem(RBP, S_SEED), RCX)

    a.label(".sft_ret")
    a.add_r64_imm(RSP, 24)
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBP); a.pop(RBX)
    a.ret()
