"""Stage 2B Hybrid Split MoE runtime: VRAM-vs-DDR5 placement planner and execution loop."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2,
    mem, rip,
)
from gguf_emit import (
    SLOT_ATTN_NORM, SLOT_ATTN_Q, SLOT_ATTN_K, SLOT_ATTN_V,
    SLOT_ATTN_Q_NORM, SLOT_ATTN_K_NORM, SLOT_ATTN_OUTPUT,
    SLOT_FFN_NORM, SLOT_FFN_GATE, SLOT_FFN_UP, SLOT_FFN_DOWN,
    SLOT_ATTN_QKV, SLOT_ATTN_GATE, SLOT_SSM_CONV1D, SLOT_SSM_ALPHA,
    SLOT_SSM_BETA, SLOT_SSM_DT_BIAS, SLOT_SSM_A, SLOT_SSM_NORM, SLOT_SSM_OUT,
    SLOT_FFN_GATE_INP, SLOT_FFN_GATE_INP_SHEXP,
    SLOT_FFN_GATE_SHEXP, SLOT_FFN_UP_SHEXP, SLOT_FFN_DOWN_SHEXP,
    SLOT_FFN_GATE_EXPS, SLOT_FFN_UP_EXPS, SLOT_FFN_DOWN_EXPS,
    LAYER_SLOTS, MAX_LAYERS,
)
from moe_tables import iq3s_grid_bytes, kvalues_iq4nl_bytes

# Non-expert per-layer slots uploaded to VRAM (0..24); routed experts are 25..27
NON_EXPERT_SLOTS = SLOT_FFN_GATE_EXPS  # 25
# Live free-VRAM headroom required after placing each expert layer (512 MiB DWM headroom)
VRAM_LIVE_FREE_FLOOR_BYTES = 512 * 1024 * 1024


def alloc_hybrid_state(st):
    """Allocate RW state fields for Stage 2B Hybrid Split MoE runtime."""
    # GPU device pointers for global tensors (host mmap pointers remain intact in w_*)
    st.alloc("d_token_embd", 8)
    st.alloc("d_output_norm", 8)
    st.alloc("d_output", 8)
    st.alloc("d_layers", MAX_LAYERS * LAYER_SLOTS * 8, align=64)

    # Layer classification & placement maps
    st.alloc("layer_is_recr", MAX_LAYERS, align=64)     # u8: 1 = GDN, 0 = Full Attn
    st.alloc("layer_sub_idx", MAX_LAYERS, align=64)     # u8: index in KV or SSM pool
    st.alloc("layer_exp_on_gpu", MAX_LAYERS, align=64)  # u8: 1 = VRAM, 0 = DDR5 CPU
    st.alloc("n_full_attn_layers", 8)
    st.alloc("n_recr_layers", 8)
    st.alloc("n_gpu_exp_layers", 8)
    st.alloc("n_cpu_exp_layers", 8)

    # Recurrent GDN & Conv1D state buffers in VRAM
    st.alloc("d_ssm_state", 8)
    st.alloc("d_conv_state", 8)
    st.alloc("ssm_state_stride", 8)
    st.alloc("conv_state_stride", 8)
    st.alloc("m_conv_channels", 8)
    st.alloc("m_gdn_scale", 8)  # f32: 1 / sqrt(ssm_state_size)

    # Lookup tables in VRAM (for GPU-resident IQ3_S / IQ4_XS routed experts)
    st.alloc("d_iq3s_grid", 8)
    st.alloc("d_iq4nl_lut", 8)

    # Extra GPU activation buffers for Gated Q, GDN, Router, Shared Expert, and MoE
    st.alloc("d_q_split", 8)
    st.alloc("d_q_gate", 8)
    st.alloc("d_qkv_mixed", 8)
    st.alloc("d_z", 8)
    st.alloc("d_gdn_q", 8)
    st.alloc("d_gdn_k", 8)
    st.alloc("d_gdn_v", 8)
    st.alloc("d_gdn_g", 8)
    st.alloc("d_gdn_beta", 8)
    st.alloc("d_gdn_out", 8)
    st.alloc("d_moe_out", 8)
    st.alloc("d_shexp_out", 8)
    st.alloc("d_shexp_gate", 8)
    st.alloc("d_shexp_up", 8)
    st.alloc("d_exp_hidden", 8)
    st.alloc("d_router_logits", 8)
    st.alloc("d_topk_ids", 8)
    st.alloc("d_topk_w", 8)

    # Pinned host staging buffer (32 KiB via cuMemHostAlloc) for zero-overhead GPU<->CPU handoff
    st.alloc("h_staging", 8)
    st.alloc("h_xb", 8)
    st.alloc("h_topk_ids", 8)
    st.alloc("h_topk_w", 8)
    st.alloc("h_moe_out", 8)
    st.alloc("h_exp_hidden", 8)

    # Extra PTX kernel function handles for Stage 2B
    st.alloc("kf_split_qg_rope_kv", 8)
    st.alloc("kf_gqa_attn_hd256_gated", 8)
    st.alloc("kf_gdn_conv1d_silu", 8)
    st.alloc("kf_gdn_qk_l2norm", 8)
    st.alloc("kf_gdn_gate_beta", 8)
    st.alloc("kf_gdn_recurrence", 8)
    st.alloc("kf_gdn_norm_gated", 8)
    st.alloc("kf_moe_router_topk", 8)
    st.alloc("kf_shexp_gate_add", 8)
    st.alloc("kf_moe_exp_gus_iq3_s", 8)
    st.alloc("kf_moe_exp_down_iq4_xs", 8)
    st.alloc("kf_moe_exp_down_q6_k", 8)


def emit_hybrid_planner_and_init(a: Assembler, ro, ptx_module_text: str, kernel_names: list):
    """Emit Slice 1: Hybrid VRAM-vs-DDR5 placement planner, state alloc, and PTX loader."""
    ro.add_cstr("ptx_hybrid_mod", ptx_module_text)
    for kn_lbl, kn_str, _kf_sym in kernel_names:
        ro.add_cstr(kn_lbl, kn_str)

    ro.add_bytes("ro_iq3s_grid", iq3s_grid_bytes(), align=64)
    ro.add_bytes("ro_kvalues_iq4nl", kvalues_iq4nl_bytes(), align=16)
    ro.add_bytes("h_f32_one", struct.pack("<f", 1.0), align=16)
    ro.add_bytes("h_f64_neg2", struct.pack("<d", -2.0), align=16)

    # Plan summary strings (printed to stderr only when cfg_max_tokens == 0)
    ro.add_cstr("str_hp_1", "HYBRID_PLAN layers=")
    ro.add_cstr("str_hp_2", " full_attn=")
    ro.add_cstr("str_hp_3", " recr=")
    ro.add_cstr("str_hp_4", " experts=")
    ro.add_cstr("str_hp_5", " topk=")
    ro.add_cstr("str_hp_6", " gpu_exp_layers=")
    ro.add_cstr("str_hp_7", " cpu_exp_layers=")
    ro.add_cstr("str_hp_8", " vram_alloc_mib=")
    ro.add_cstr("str_hp_9", " vram_ceil_mib=")

    # =========================================================================
    # fn_print_hybrid_plan() -> writes placement summary to stderr
    # =========================================================================
    a.label("fn_print_hybrid_plan")
    a.push(RBX)
    a.sub_r64_imm(RSP, 256)
    a.mov_r64_r64(RBX, RSP)
    a.mov_r64_r64(RDI, RBX)

    def _app(str_lbl, val_sym, shr20=False):
        a.lea(RSI, rip(str_lbl))
        a.call("fn_append_cstr")
        a.mov_r64_r64(RDI, RAX)
        a.mov_r64_mem(RSI, rip(val_sym))
        if shr20:
            a.shr_r64_imm(RSI, 20)
        a.call("fn_append_u64")
        a.mov_r64_r64(RDI, RAX)

    _app("str_hp_1", "m_n_layers")
    _app("str_hp_2", "n_full_attn_layers")
    _app("str_hp_3", "n_recr_layers")
    _app("str_hp_4", "m_n_experts")
    _app("str_hp_5", "m_n_experts_used")
    _app("str_hp_6", "n_gpu_exp_layers")
    _app("str_hp_7", "n_cpu_exp_layers")
    _app("str_hp_8", "vram_alloc_bytes", shr20=True)
    _app("str_hp_9", "vram_ceiling", shr20=True)

    a.mov_mem8_imm8(mem(RAX), ord("\n"))
    a.inc_r64(RAX)
    a.mov_r64_r64(RDX, RAX)
    a.sub_r64_r64(RDX, RBX)
    a.mov_r32_imm32(RDI, 2)
    a.mov_r64_r64(RSI, RBX)
    a.call("sys_write")
    a.add_r64_imm(RSP, 256)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_hybrid_init_runtime()
    # 1. CUDA init + hard VRAM ceiling (<= min(free - 512 MiB, 7639 MiB))
    # 2. Load PTX ISA 9.0 module and resolve all kernels
    # 3. Upload global + all non-expert per-layer weights into VRAM
    # 4. Allocate KV cache (full-attn layers only), GDN recurrent + conv1d states,
    #    RoPE tables (for m_rope_dim), LUTs, GPU scratch, and pinned host staging
    # 5. Deterministic placement planner: place first N layers' routed experts
    #    in VRAM while staying strictly under (vram_ceiling - 192 MiB margin);
    #    keep remaining layers' routed experts zero-copy in DDR5 mmap!
    # =========================================================================
    a.label("fn_hybrid_init_runtime")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 72)  # RSP%16==0

    # 1. Init CUDA + VRAM guard
    a.call("fn_cuda_init")

    # 2. Load PTX ISA 9.0 module & resolve kernels
    a.lea(RDI, rip("ptx_hybrid_mod"))
    a.call("fn_gpu_load_module")
    a.mov_r64_r64(R12, RAX)
    for kn_lbl, _kn_str, kf_sym in kernel_names:
        a.mov_r64_r64(RDI, R12)
        a.lea(RSI, rip(kn_lbl))
        a.call("fn_gpu_get_func")
        a.mov_mem_r64(rip(kf_sym), RAX)

    # Pre-populate k_ptrs[0..19] = &k_args[0..19]
    a.lea(R8, rip("k_args"))
    a.lea(R9, rip("k_ptrs"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".hinit_kptrs")
    a.lea(RAX, mem(R8, 0, RCX, 8))
    a.mov_mem_r64(mem(R9, 0, RCX, 8), RAX)
    a.inc_r64(RCX)
    a.cmp_r64_imm(RCX, 20)
    a.jb(".hinit_kptrs")

    # 3. Classify layers (full attention vs recurrent GDN)
    # Full attention iff (L + 1) % m_full_attn_interval == 0
    a.xor_r32_r32(R12, R12)  # L = 0
    a.xor_r32_r32(R13, R13)  # n_full_attn = 0
    a.xor_r32_r32(R14, R14)  # n_recr = 0
    a.mov_r64_mem(R15, rip("m_full_attn_interval"))
    a.label(".hcls_loop")
    a.cmp_r64_mem(R12, rip("m_n_layers"))
    a.jae(".hcls_done")
    a.lea(RAX, mem(R12, 1))
    a.xor_r32_r32(RDX, RDX)
    a.div_r64(R15)           # RDX = (L + 1) % interval
    a.test_r64_r64(RDX, RDX)
    a.jz(".hcls_full")
    # Recurrent GDN layer
    a.lea(RCX, rip("layer_is_recr"))
    a.mov_mem8_imm8(mem(RCX, 0, R12, 1), 1)
    a.lea(RCX, rip("layer_sub_idx"))
    a.mov_mem_r8(mem(RCX, 0, R12, 1), R14)
    a.inc_r64(R14)
    a.jmp(".hcls_next")
    a.label(".hcls_full")
    a.lea(RCX, rip("layer_is_recr"))
    a.mov_mem8_imm8(mem(RCX, 0, R12, 1), 0)
    a.lea(RCX, rip("layer_sub_idx"))
    a.mov_mem_r8(mem(RCX, 0, R12, 1), R13)
    a.inc_r64(R13)
    a.label(".hcls_next")
    a.inc_r64(R12)
    a.jmp(".hcls_loop")
    a.label(".hcls_done")
    a.mov_mem_r64(rip("n_full_attn_layers"), R13)
    a.mov_mem_r64(rip("n_recr_layers"), R14)

    # 4. Compute total size of global + all non-expert per-layer tensors (256B aligned)
    a.xor_r32_r32(R12, R12)  # total_non_exp_bytes
    for ssym in ["ws_token_embd", "ws_output_norm", "ws_output"]:
        a.mov_r64_mem(RAX, rip(ssym))
        a.add_r64_imm(RAX, 255)
        a.and_r64_imm(RAX, -256)
        a.add_r64_r64(R12, RAX)

    # Sum ws_layers[L * LAYER_SLOTS + s] for L in 0..n_layers-1, s in 0..NON_EXPERT_SLOTS-1
    a.xor_r32_r32(R13, R13)  # L = 0
    a.label(".hsum_l")
    a.cmp_r64_mem(R13, rip("m_n_layers"))
    a.jae(".hsum_done")
    a.imul_r64_r64_imm(R14, R13, LAYER_SLOTS)
    a.xor_r32_r32(RCX, RCX)  # s = 0
    a.label(".hsum_s")
    a.cmp_r64_imm(RCX, NON_EXPERT_SLOTS)
    a.jae(".hsum_l_next")
    a.lea(RDX, mem(R14, 0, RCX, 1))
    a.lea(R8, rip("ws_layers"))
    a.mov_r64_mem(RAX, mem(R8, 0, RDX, 8))
    a.test_r64_r64(RAX, RAX)
    a.jz(".hsum_s_next")
    a.add_r64_imm(RAX, 255)
    a.and_r64_imm(RAX, -256)
    a.add_r64_r64(R12, RAX)
    a.label(".hsum_s_next")
    a.inc_r64(RCX)
    a.jmp(".hsum_s")
    a.label(".hsum_l_next")
    a.inc_r64(R13)
    a.jmp(".hsum_l")

    a.label(".hsum_done")
    # Allocate one contiguous VRAM pool for all non-expert weights
    a.mov_r64_r64(RDI, R12)
    a.call("fn_gpu_alloc")
    a.mov_r64_r64(R15, RAX)  # cursor in VRAM

    # Upload globals
    for wsym, ssym, dsym in [
        ("w_token_embd", "ws_token_embd", "d_token_embd"),
        ("w_output_norm", "ws_output_norm", "d_output_norm"),
        ("w_output", "ws_output", "d_output"),
    ]:
        sk = a.new_label("hup_g")
        a.mov_r64_mem(RDX, rip(ssym))
        a.test_r64_r64(RDX, RDX)
        a.jz(sk)
        a.mov_mem_r64(rip(dsym), R15)
        a.mov_r64_r64(RDI, R15)
        a.mov_r64_mem(RSI, rip(wsym))
        a.call("fn_gpu_htod")
        a.mov_r64_mem(RAX, rip(ssym))
        a.add_r64_imm(RAX, 255)
        a.and_r64_imm(RAX, -256)
        a.add_r64_r64(R15, RAX)
        a.label(sk)

    # Upload all non-expert per-layer tensors (slots 0..24)
    a.xor_r32_r32(R13, R13)  # L = 0
    a.label(".hup_l")
    a.cmp_r64_mem(R13, rip("m_n_layers"))
    a.jae(".hup_done")
    a.imul_r64_r64_imm(R14, R13, LAYER_SLOTS)
    a.xor_r32_r32(RBX, RBX)  # s = 0
    a.label(".hup_s")
    a.cmp_r64_imm(RBX, NON_EXPERT_SLOTS)
    a.jae(".hup_l_next")
    a.lea(RBP, mem(R14, 0, RBX, 1))
    a.lea(R8, rip("ws_layers"))
    a.mov_r64_mem(RDX, mem(R8, 0, RBP, 8))
    a.test_r64_r64(RDX, RDX)
    a.jz(".hup_s_next")
    a.lea(R8, rip("d_layers"))
    a.mov_mem_r64(mem(R8, 0, RBP, 8), R15)
    a.mov_r64_r64(RDI, R15)
    a.lea(R8, rip("w_layers"))
    a.mov_r64_mem(RSI, mem(R8, 0, RBP, 8))
    a.call("fn_gpu_htod")
    a.lea(R8, rip("ws_layers"))
    a.mov_r64_mem(RAX, mem(R8, 0, RBP, 8))
    a.add_r64_imm(RAX, 255)
    a.and_r64_imm(RAX, -256)
    a.add_r64_r64(R15, RAX)
    a.label(".hup_s_next")
    a.inc_r64(RBX)
    a.jmp(".hup_s")
    a.label(".hup_l_next")
    a.inc_r64(R13)
    a.jmp(".hup_l")
    a.label(".hup_done")

    # 5. Derived dims: q_dim, kv_dim, gqa_ratio, attn_scale, gdn_scale, conv_channels
    a.mov_r64_mem(RAX, rip("m_n_heads"))
    a.mov_r64_mem(RCX, rip("m_head_dim"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("m_q_dim"), RAX)

    a.mov_r64_mem(RAX, rip("m_n_kv_heads"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("m_kv_dim"), RAX)

    a.mov_r64_mem(RAX, rip("m_n_heads"))
    a.xor_r32_r32(RDX, RDX)
    a.mov_r64_mem(RBX, rip("m_n_kv_heads"))
    a.div_r64(RBX)
    a.mov_mem_r64(rip("m_gqa_ratio"), RAX)

    # attn_scale = 1.0f / sqrt(head_dim)
    a.vcvtsi2ss_r64(XMM0, XMM0, RCX)
    a.vsqrtss(XMM0, XMM0, XMM0)
    a.vmovss_x_m(XMM1, rip("h_f32_one"))
    a.vdivss(XMM0, XMM1, XMM0)
    a.vmovd_r32_x(RAX, XMM0)
    a.mov_mem_r64(rip("m_attn_scale"), RAX)

    # gdn_scale = 1.0f / sqrt(ssm_state_size) (if ssm_state_size > 0)
    a.mov_r64_mem(RCX, rip("m_ssm_state_size"))
    a.test_r64_r64(RCX, RCX)
    a.jz(".hinit_no_gdn_sc")
    a.vcvtsi2ss_r64(XMM0, XMM0, RCX)
    a.vsqrtss(XMM0, XMM0, XMM0)
    a.vmovss_x_m(XMM1, rip("h_f32_one"))
    a.vdivss(XMM0, XMM1, XMM0)
    a.vmovd_r32_x(RAX, XMM0)
    a.mov_mem_r64(rip("m_gdn_scale"), RAX)
    a.label(".hinit_no_gdn_sc")

    # 6. Allocate FP16 KV cache ONLY for full-attention layers
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.shl_r64_imm(RAX, 1)  # head_dim * 2
    a.mov_mem_r64(rip("kv_pos_stride"), RAX)
    a.mov_r64_mem(RCX, rip("cfg_ctx"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("kv_head_stride"), RAX)
    a.mov_r64_mem(RCX, rip("m_n_kv_heads"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("kv_kv_stride"), RAX)
    a.shl_r64_imm(RAX, 1)
    a.mov_mem_r64(rip("kv_layer_stride"), RAX)
    a.mov_r64_mem(RCX, rip("n_full_attn_layers"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_kv_cache"), RAX)

    # 7. Allocate GDN recurrent state + conv1d state in VRAM (zero-initialized!)
    a.mov_r64_mem(RCX, rip("n_recr_layers"))
    a.test_r64_r64(RCX, RCX)
    a.jz(".hinit_no_ssm")

    # ssm_state_stride = m_ssm_dt_rank * m_ssm_state_size * m_ssm_state_size * 4
    a.mov_r64_mem(RAX, rip("m_ssm_dt_rank"))
    a.mov_r64_mem(RDX, rip("m_ssm_state_size"))
    a.imul_r64_r64(RAX, RDX)
    a.imul_r64_r64(RAX, RDX)
    a.shl_r64_imm(RAX, 2)
    a.mov_mem_r64(rip("ssm_state_stride"), RAX)
    a.imul_r64_r64(RAX, RCX)
    a.mov_r64_r64(R12, RAX)
    a.mov_r64_r64(RDI, R12)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_ssm_state"), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.xor_r32_r32(RSI, RSI)
    a.mov_r64_r64(RDX, R12)
    a.call("fn_gpu_memset")

    # conv_channels = m_ssm_inner_size + 2 * m_ssm_group_count * m_ssm_state_size
    a.mov_r64_mem(RAX, rip("m_ssm_group_count"))
    a.mov_r64_mem(RDX, rip("m_ssm_state_size"))
    a.imul_r64_r64(RAX, RDX)
    a.shl_r64_imm(RAX, 1)
    a.add_r64_mem(RAX, rip("m_ssm_inner_size"))
    a.mov_mem_r64(rip("m_conv_channels"), RAX)
    # conv_state_stride = (m_ssm_conv_kernel - 1) * conv_channels * 4
    a.mov_r64_mem(RDX, rip("m_ssm_conv_kernel"))
    a.dec_r64(RDX)
    a.imul_r64_r64(RAX, RDX)
    a.shl_r64_imm(RAX, 2)
    a.mov_mem_r64(rip("conv_state_stride"), RAX)
    a.mov_r64_mem(RCX, rip("n_recr_layers"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_r64_r64(R12, RAX)
    a.mov_r64_r64(RDI, R12)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_conv_state"), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.xor_r32_r32(RSI, RSI)
    a.mov_r64_r64(RDX, R12)
    a.call("fn_gpu_memset")
    a.label(".hinit_no_ssm")

    # 8. Precompute double-precision partial RoPE cos/sin table for m_rope_dim!
    a.mov_r64_mem(R12, rip("m_rope_dim"))
    a.shr_r64_imm(R12, 1)  # half_rot = m_rope_dim / 2 (32 for Qwen3.6)
    a.mov_r64_mem(R13, rip("cfg_ctx"))
    a.mov_r64_r64(R14, R13)
    a.imul_r64_r64(R14, R12)
    a.shl_r64_imm(R14, 2)  # bytes per table

    a.mov_r64_r64(RDI, R14)
    a.shl_r64_imm(RDI, 1)
    a.call("fn_mmap_anon")
    a.mov_r64_r64(RBP, RAX)          # host_cos
    a.lea(RBX, mem(RBP, 0, R14, 1))  # host_sin

    a.vmovss_x_m(XMM0, rip("m_rope_base"))
    a.vcvtss2sd(XMM0, XMM0, XMM0)
    a.vmovsd_m_x(mem(RSP, 8), XMM0)

    a.xor_r32_r32(R15, R15)  # i = 0 .. half_rot - 1
    a.label(".hrope_i")
    a.cmp_r64_r64(R15, R12)
    a.jae(".hrope_up")
    a.vcvtsi2sd_r64(XMM0, XMM0, R15)
    a.vmovsd_x_m(XMM1, rip("h_f64_neg2"))
    a.vmulsd(XMM0, XMM0, XMM1)
    a.mov_r64_mem(RAX, rip("m_rope_dim"))
    a.vcvtsi2sd_r64(XMM1, XMM1, RAX)
    a.vdivsd(XMM0, XMM0, XMM1)
    a.vmovsd_m_x(mem(RSP, 16), XMM0)

    a.fld_m64(mem(RSP, 16))
    a.fld_m64(mem(RSP, 8))
    a.fyl2x()
    a.emit(0xD9, 0xC0)
    a.emit(0xD9, 0xFC)
    a.emit(0xDC, 0xE9)
    a.emit(0xD9, 0xC9)
    a.emit(0xD9, 0xF0)
    a.emit(0xD9, 0xE8)
    a.emit(0xDE, 0xC1)
    a.emit(0xD9, 0xFD)
    a.emit(0xDD, 0xD9)
    a.fstp_m64(mem(RSP, 24))

    a.vmovsd_x_m(XMM2, mem(RSP, 24))
    a.xor_r32_r32(RCX, RCX)
    a.label(".hrope_pos")
    a.cmp_r64_r64(RCX, R13)
    a.jae(".hrope_i_next")
    a.vcvtsi2sd_r64(XMM0, XMM0, RCX)
    a.vmulsd(XMM0, XMM0, XMM2)
    a.vmovsd_m_x(mem(RSP, 32), XMM0)
    a.fld_m64(mem(RSP, 32))
    a.fsincos()
    a.fstp_m32(mem(RSP, 40))
    a.fstp_m32(mem(RSP, 44))
    a.mov_r64_r64(RAX, RCX)
    a.imul_r64_r64(RAX, R12)
    a.add_r64_r64(RAX, R15)
    a.mov_r32_mem(RDX, mem(RSP, 40))
    a.mov_mem_r32(mem(RBP, 0, RAX, 4), RDX)
    a.mov_r32_mem(RDX, mem(RSP, 44))
    a.mov_mem_r32(mem(RBX, 0, RAX, 4), RDX)
    a.inc_r64(RCX)
    a.jmp(".hrope_pos")
    a.label(".hrope_i_next")
    a.inc_r64(R15)
    a.jmp(".hrope_i")

    a.label(".hrope_up")
    a.mov_r64_r64(RDI, R14)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_rope_cos"), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_r64(RSI, RBP)
    a.mov_r64_r64(RDX, R14)
    a.call("fn_gpu_htod")

    a.mov_r64_r64(RDI, R14)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_rope_sin"), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_r64(RSI, RBX)
    a.mov_r64_r64(RDX, R14)
    a.call("fn_gpu_htod")

    # 9. Upload IQ3_S grid (2048 B) and IQ4_NL LUT (16 B) to VRAM
    a.mov_r32_imm32(RDI, 2048)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_iq3s_grid"), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("ro_iq3s_grid"))
    a.mov_r32_imm32(RDX, 2048)
    a.call("fn_gpu_htod")

    a.mov_r32_imm32(RDI, 256)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_iq4nl_lut"), RAX)
    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("ro_kvalues_iq4nl"))
    a.mov_r32_imm32(RDX, 16)
    a.call("fn_gpu_htod")

    # 10. Allocate GPU activation scratch arena (generous 4 MiB fixed + tok_count*4 for logits)
    a.mov_r64_mem(R12, rip("tok_count"))
    a.shl_r64_imm(R12, 2)
    a.add_r64_imm(R12, 4 * 1024 * 1024)
    a.mov_r64_r64(RDI, R12)
    a.call("fn_gpu_alloc")
    a.mov_r64_r64(R13, RAX)

    # Carve out 256B-aligned activation buffers
    fixed_bufs = [
        ("d_x", 16384),
        ("d_xb", 16384),
        ("d_xb2", 16384),
        ("d_moe_out", 16384),
        ("d_shexp_out", 16384),
        ("d_q", 65536),
        ("d_q_split", 32768),
        ("d_q_gate", 32768),
        ("d_k", 16384),
        ("d_v", 16384),
        ("d_attn_out", 32768),
        ("d_qkv_mixed", 65536),
        ("d_z", 32768),
        ("d_gdn_q", 16384),
        ("d_gdn_k", 16384),
        ("d_gdn_v", 32768),
        ("d_gdn_g", 4096),
        ("d_gdn_beta", 4096),
        ("d_gdn_out", 32768),
        ("d_shexp_gate", 16384),
        ("d_shexp_up", 16384),
        ("d_exp_hidden", 65536),
        ("d_router_logits", 4096),
        ("d_topk_ids", 256),
        ("d_topk_w", 256),
        ("d_next_tok", 256),
        ("d_tok_pos", 256),
    ]
    for sym, sz in fixed_bufs:
        a.mov_mem_r64(rip(sym), R13)
        a.add_r64_imm(R13, sz)
    a.mov_mem_r64(rip("d_logits"), R13)

    # 11. Allocate 64 KiB pinned host staging buffer via cuMemHostAlloc
    a.mov_r32_imm32(RDI, 65536)
    a.call("fn_gpu_host_alloc")
    a.mov_mem_r64(rip("h_staging"), RAX)
    a.mov_mem_r64(rip("h_xb"), RAX)
    a.lea(RCX, mem(RAX, 8192))
    a.mov_mem_r64(rip("h_topk_ids"), RCX)
    a.lea(RCX, mem(RAX, 8256))
    a.mov_mem_r64(rip("h_topk_w"), RCX)
    a.lea(RCX, mem(RAX, 8320))
    a.mov_mem_r64(rip("h_moe_out"), RCX)
    a.lea(RCX, mem(RAX, 16512))
    a.mov_mem_r64(rip("h_exp_hidden"), RCX)

    # 12. Deterministic VRAM-vs-DDR5 Routed Expert Placement Planner
    # Before placing each layer's routed experts in VRAM, query live cuMemGetInfo_v2
    # and require: (a) live_free >= layer_exp_bytes + VRAM_LIVE_FREE_FLOOR_BYTES
    # AND (b) vram_alloc_bytes + layer_exp_bytes <= vram_ceiling.
    # This prevents WDDM/WSL2 driver overhead from ever pushing peak_vram > 7639 MiB!
    a.xor_r32_r32(R12, R12)  # L = 0
    a.xor_r32_r32(R13, R13)  # n_gpu_exp_layers = 0
    a.xor_r32_r32(R14, R14)  # n_cpu_exp_layers = 0

    a.label(".hplan_loop")
    a.cmp_r64_mem(R12, rip("m_n_layers"))
    a.jae(".hplan_done")

    # Compute aligned bytes of (gate_exps + up_exps + down_exps) for layer L
    a.imul_r64_r64_imm(RBP, R12, LAYER_SLOTS)
    a.lea(R8, rip("ws_layers"))
    a.xor_r32_r32(RBX, RBX)  # layer_exp_bytes
    for eslot in (SLOT_FFN_GATE_EXPS, SLOT_FFN_UP_EXPS, SLOT_FFN_DOWN_EXPS):
        a.mov_r64_mem(RAX, mem(R8, eslot * 8, RBP, 8))
        a.add_r64_imm(RAX, 255)
        a.and_r64_imm(RAX, -256)
        a.add_r64_r64(RBX, RAX)

    a.test_r64_r64(RBX, RBX)
    a.jz(".hplan_next")  # non-MoE layer

    # Check (a): live cuMemGetInfo_v2(&[rsp+48], &[rsp+56]) -> free >= RBX + VRAM_LIVE_FREE_FLOOR_BYTES
    a.lea(RDI, mem(RSP, 48))
    a.lea(RSI, mem(RSP, 56))
    a.call_mem(rip("got_cuMemGetInfo_v2"))
    a.test_r32_r32(RAX, RAX)
    a.jnz(".hplan_cpu")
    a.mov_r64_mem(RAX, mem(RSP, 48))  # live_free
    a.mov_r64_imm64(RCX, VRAM_LIVE_FREE_FLOOR_BYTES)
    a.add_r64_r64(RCX, RBX)
    a.cmp_r64_r64(RAX, RCX)
    a.jb(".hplan_cpu")

    # Check (b): vram_alloc_bytes + RBX <= vram_ceiling
    a.mov_r64_mem(RAX, rip("vram_alloc_bytes"))
    a.add_r64_r64(RAX, RBX)
    a.cmp_r64_mem(RAX, rip("vram_ceiling"))
    a.ja(".hplan_cpu")

    # Fits in VRAM! Allocate & upload gate_exps, up_exps, down_exps
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_gpu_alloc")
    a.mov_r64_r64(RBX, RAX)  # VRAM cursor for this layer's experts

    for eslot in (SLOT_FFN_GATE_EXPS, SLOT_FFN_UP_EXPS, SLOT_FFN_DOWN_EXPS):
        a.lea(R8, rip("d_layers"))
        a.mov_mem_r64(mem(R8, eslot * 8, RBP, 8), RBX)
        a.mov_r64_r64(RDI, RBX)
        a.lea(R8, rip("w_layers"))
        a.mov_r64_mem(RSI, mem(R8, eslot * 8, RBP, 8))
        a.lea(R8, rip("ws_layers"))
        a.mov_r64_mem(RDX, mem(R8, eslot * 8, RBP, 8))
        a.call("fn_gpu_htod")
        a.lea(R8, rip("ws_layers"))
        a.mov_r64_mem(RAX, mem(R8, eslot * 8, RBP, 8))
        a.add_r64_imm(RAX, 255)
        a.and_r64_imm(RAX, -256)
        a.add_r64_r64(RBX, RAX)

    a.lea(R8, rip("layer_exp_on_gpu"))
    a.mov_mem8_imm8(mem(R8, 0, R12, 1), 1)
    a.inc_r64(R13)
    a.jmp(".hplan_next")

    a.label(".hplan_cpu")
    a.lea(R8, rip("layer_exp_on_gpu"))
    a.mov_mem8_imm8(mem(R8, 0, R12, 1), 0)
    a.inc_r64(R14)

    a.label(".hplan_next")
    a.inc_r64(R12)
    a.jmp(".hplan_loop")

    a.label(".hplan_done")
    a.mov_mem_r64(rip("n_gpu_exp_layers"), R13)
    a.mov_mem_r64(rip("n_cpu_exp_layers"), R14)

    # 13. Create non-blocking CUDA stream & update live VRAM metric
    a.call("fn_gpu_stream_create")
    a.call("fn_cuda_update_vram_mib")

    a.add_r64_imm(RSP, 72)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()


def emit_hybrid_forward_pass(a: Assembler):
    """Emit Slice 3: Zero-copy Hybrid Split MoE forward pass (GPU GDN/Attn/Hot-Exps + DDR5 AVX2 Cold-Exps)."""

    # --- Helper: fn_h_matvec_q8_0(rdi=W, rsi=x, rdx=y, rcx=in_dim, r8=out_dim) ---
    a.label("fn_h_matvec_q8_0")
    a.sub_r64_imm(RSP, 8)
    a.lea(R10, rip("k_args"))
    a.mov_mem_r64(mem(R10, 0), RDI)
    a.mov_mem_r64(mem(R10, 8), RSI)
    a.mov_mem_r64(mem(R10, 16), RDX)
    a.mov_mem_r64(mem(R10, 24), RCX)
    a.mov_mem_r64(mem(R10, 32), R8)
    a.lea(RSI, mem(R8, 7))
    a.shr_r64_imm(RSI, 3)  # 8 rows/CTA
    a.mov_r64_mem(RDI, rip("kf_matvec_q8_0"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.add_r64_imm(RSP, 8)
    a.ret()

    # --- Helper: fn_h_rmsnorm(rdi=out, rsi=x, rdx=w, rcx=n) ---
    a.label("fn_h_rmsnorm")
    a.sub_r64_imm(RSP, 8)
    a.lea(R10, rip("k_args"))
    a.mov_mem_r64(mem(R10, 0), RDI)
    a.mov_mem_r64(mem(R10, 8), RSI)
    a.mov_mem_r64(mem(R10, 16), RDX)
    a.mov_mem_r64(mem(R10, 24), RCX)
    a.mov_r64_mem(RAX, rip("m_rms_eps"))
    a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RDI, rip("kf_rmsnorm"))
    a.mov_r32_imm32(RSI, 1)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.add_r64_imm(RSP, 8)
    a.ret()

    # --- Helper: fn_h_add_rmsnorm(rdi=out, rsi=x, rdx=res, rcx=w, r8=n) ---
    a.label("fn_h_add_rmsnorm")
    a.sub_r64_imm(RSP, 8)
    a.lea(R10, rip("k_args"))
    a.mov_mem_r64(mem(R10, 0), RDI)
    a.mov_mem_r64(mem(R10, 8), RSI)
    a.mov_mem_r64(mem(R10, 16), RDX)
    a.mov_mem_r64(mem(R10, 24), RCX)
    a.mov_mem_r64(mem(R10, 32), R8)
    a.mov_r64_mem(RAX, rip("m_rms_eps"))
    a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RDI, rip("kf_add_rmsnorm"))
    a.mov_r32_imm32(RSI, 1)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.add_r64_imm(RSP, 8)
    a.ret()

    # --- Helper: fn_h_shexp_launch(rdi=d_layer_ptr) ---
    # Launches GPU Shared Expert (Gate+Up+SwiGLU Q8_0 + Down Q8_0 -> d_shexp_out) asynchronously!
    a.label("fn_h_shexp_launch")
    a.push(R12)  # RSP%16==0
    a.mov_r64_r64(R12, RDI)

    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R12, SLOT_FFN_GATE_SHEXP * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, mem(R12, SLOT_FFN_UP_SHEXP * 8));   a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));                       a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_shexp_gate"));               a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));                  a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff_shexp"));               a.mov_mem_r64(mem(R10, 40), RAX)
    a.lea(RSI, mem(RAX, 3))
    a.shr_r64_imm(RSI, 2)  # 4 rows/CTA
    a.mov_r64_mem(RDI, rip("kf_matvec_gus_q8_0"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    a.mov_r64_mem(RDI, mem(R12, SLOT_FFN_DOWN_SHEXP * 8))
    a.mov_r64_mem(RSI, rip("d_shexp_gate"))
    a.mov_r64_mem(RDX, rip("d_shexp_out"))
    a.mov_r64_mem(RCX, rip("m_d_ff_shexp"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.call("fn_h_matvec_q8_0")

    a.pop(R12)
    a.ret()

    # =========================================================================
    # fn_forward_token_hybrid(rdi=tok_id, rsi=pos, rdx=compute_logits) -> rax (next_tok)
    # =========================================================================
    a.label("fn_forward_token_hybrid")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 24)  # [rsp+8]=compute_logits, RSP%16==0
    a.mov_mem_r64(mem(RSP, 8), RDX)

    # 1. Pack [tok_id, pos] -> d_tok_pos async
    a.lea(R8, rip("host_tok_pos"))
    a.mov_mem_r32(mem(R8, 0), RDI)
    a.mov_mem_r32(mem(R8, 4), RSI)
    a.mov_r64_mem(RDI, rip("d_tok_pos"))
    a.mov_r64_r64(RSI, R8)
    a.mov_r32_imm32(RDX, 8)
    a.call("fn_gpu_htod_async")

    # 2. Embed token -> d_x (Q8_0)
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

    # 3. Layer loop L = 0 .. m_n_layers - 1
    a.xor_r32_r32(R12, R12)  # L = 0
    a.label(".hfwd_layer")
    a.cmp_r64_mem(R12, rip("m_n_layers"))
    a.jae(".hfwd_layers_done")

    # R13 = &d_layers[L * LAYER_SLOTS], R14 = &w_layers[L * LAYER_SLOTS], RBP = &wt_layers[L * LAYER_SLOTS]
    a.imul_r64_r64_imm(RAX, R12, LAYER_SLOTS)
    a.lea(RBP, rip("wt_layers"))
    a.add_r64_r64(RBP, RAX)
    a.shl_r64_imm(RAX, 3)
    a.lea(R13, rip("d_layers"))
    a.add_r64_r64(R13, RAX)
    a.lea(R14, rip("w_layers"))
    a.add_r64_r64(R14, RAX)

    # 3a. Pre-attention RMSNorm: d_xb = rmsnorm(d_x, attn_norm)
    a.mov_r64_mem(RDI, rip("d_xb"))
    a.mov_r64_mem(RSI, rip("d_x"))
    a.mov_r64_mem(RDX, mem(R13, SLOT_ATTN_NORM * 8))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_h_rmsnorm")

    # 3b. Check layer_is_recr[L]
    a.lea(R8, rip("layer_is_recr"))
    a.movzx_r64_mem8(RAX, mem(R8, 0, R12, 1))
    a.test_r32_r32(RAX, RAX)
    a.jz(".hfwd_full_attn")

    # --- Gated DeltaNet (SSM) layer ---
    a.lea(R8, rip("layer_sub_idx"))
    a.movzx_r64_mem8(R15, mem(R8, 0, R12, 1))  # recr_idx

    # QKV_mixed = attn_qkv @ d_xb (2048 -> 8192)
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_QKV * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_qkv_mixed"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_conv_channels"))
    a.call("fn_h_matvec_q8_0")

    # z = attn_gate @ d_xb (2048 -> 4096)
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_GATE * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_z"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_ssm_inner_size"))
    a.call("fn_h_matvec_q8_0")

    # gdn_conv1d_silu
    a.mov_r64_mem(RBX, rip("conv_state_stride"))
    a.imul_r64_r64(RBX, R15)
    a.add_r64_mem(RBX, rip("d_conv_state"))

    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_qkv_mixed"));             a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_mem_r64(mem(R10, 8), RBX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_SSM_CONV1D * 8));  a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_q"));                 a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_k"));                 a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_v"));                 a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("m_conv_channels"));         a.mov_mem_r64(mem(R10, 48), RAX)
    a.lea(RSI, mem(RAX, 255))
    a.shr_r64_imm(RSI, 8)
    a.mov_r64_mem(RDI, rip("kf_gdn_conv1d_silu"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # gdn_qk_l2norm (Grid=32, Block=128)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_gdn_q"));   a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_k"));   a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("m_rms_eps")); a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RDI, rip("kf_gdn_qk_l2norm"))
    a.mov_r32_imm32(RSI, 32)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # gdn_gate_beta (Grid=32, Block=256)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_SSM_ALPHA * 8));   a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_SSM_BETA * 8));    a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_SSM_DT_BIAS * 8)); a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_SSM_A * 8));       a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));                    a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_g"));                 a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_beta"));              a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));               a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RDI, rip("kf_gdn_gate_beta"))
    a.mov_r64_mem(RSI, rip("m_ssm_dt_rank"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # gdn_recurrence (Grid=32, Block=128)
    a.mov_r64_mem(RBX, rip("ssm_state_stride"))
    a.imul_r64_r64(RBX, R15)
    a.add_r64_mem(RBX, rip("d_ssm_state"))

    a.lea(R10, rip("k_args"))
    a.mov_mem_r64(mem(R10, 0), RBX)
    a.mov_r64_mem(RAX, rip("d_gdn_q"));     a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_k"));     a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_v"));     a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_g"));     a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_beta"));  a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("d_gdn_out"));   a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("m_gdn_scale")); a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RDI, rip("kf_gdn_recurrence"))
    a.mov_r64_mem(RSI, rip("m_ssm_dt_rank"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # gdn_norm_gated (Grid=32, Block=128)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_gdn_out"));              a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_SSM_NORM * 8));   a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_z"));                    a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("m_rms_eps"));              a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RDI, rip("kf_gdn_norm_gated"))
    a.mov_r64_mem(RSI, rip("m_ssm_dt_rank"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # ssm_out @ d_gdn_out -> d_xb2 (4096 -> 2048)
    a.mov_r64_mem(RDI, mem(R13, SLOT_SSM_OUT * 8))
    a.mov_r64_mem(RSI, rip("d_gdn_out"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(RCX, rip("m_ssm_inner_size"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.call("fn_h_matvec_q8_0")
    a.jmp(".hfwd_post_attn")

    # --- Full Attention layer (Gated Q + Partial RoPE + GQA hd=256) ---
    a.label(".hfwd_full_attn")
    a.lea(R8, rip("layer_sub_idx"))
    a.movzx_r64_mem8(R15, mem(R8, 0, R12, 1))  # full_attn_idx

    # Q (gated: 2 * m_q_dim = 8192), K (512), V (512)
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_Q * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_q"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_q_dim"))
    a.shl_r64_imm(R8, 1)
    a.call("fn_h_matvec_q8_0")

    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_K * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_k"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_kv_dim"))
    a.call("fn_h_matvec_q8_0")

    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_V * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_v"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_kv_dim"))
    a.call("fn_h_matvec_q8_0")

    # layer_kc = d_kv_cache + full_attn_idx * kv_layer_stride; layer_vc = layer_kc + kv_kv_stride
    a.mov_r64_mem(RBX, rip("kv_layer_stride"))
    a.imul_r64_r64(RBX, R15)
    a.add_r64_mem(RBX, rip("d_kv_cache"))
    a.mov_r64_r64(R15, RBX)
    a.add_r64_mem(R15, rip("kv_kv_stride"))

    # split_qg_qknorm_rope_kv (18 args, Grid=n_heads+n_kv_heads, Block=256)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_q"));                      a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_k"));                      a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_v"));                      a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_q_split"));                a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_q_gate"));                 a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_Q_NORM * 8));  a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_K_NORM * 8));  a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_mem_r64(mem(R10, 56), RBX)
    a.mov_mem_r64(mem(R10, 64), R15)
    a.mov_r64_mem(RAX, rip("d_rope_cos"));               a.mov_mem_r64(mem(R10, 72), RAX)
    a.mov_r64_mem(RAX, rip("d_rope_sin"));               a.mov_mem_r64(mem(R10, 80), RAX)
    a.mov_r64_mem(RAX, rip("m_n_heads"));                a.mov_mem_r64(mem(R10, 88), RAX)
    a.mov_r64_mem(RAX, rip("m_head_dim"));               a.mov_mem_r64(mem(R10, 96), RAX)
    a.mov_r64_mem(RAX, rip("m_rope_dim"));               a.mov_mem_r64(mem(R10, 104), RAX)
    a.mov_r64_mem(RAX, rip("d_tok_pos"));                a.mov_mem_r64(mem(R10, 112), RAX)
    a.mov_r64_mem(RAX, rip("kv_pos_stride"));            a.mov_mem_r64(mem(R10, 120), RAX)
    a.mov_r64_mem(RAX, rip("kv_head_stride"));           a.mov_mem_r64(mem(R10, 128), RAX)
    a.mov_r64_mem(RAX, rip("m_rms_eps"));                a.mov_mem_r64(mem(R10, 136), RAX)

    a.mov_r64_mem(RSI, rip("m_n_heads"))
    a.add_r64_mem(RSI, rip("m_n_kv_heads"))
    a.mov_r64_mem(RDI, rip("kf_split_qg_rope_kv"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # gqa_attention_fp16_hd256_gated (Grid=n_heads, Block=256)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_q_split"));      a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_q_gate"));       a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_mem_r64(mem(R10, 16), RBX)
    a.mov_mem_r64(mem(R10, 24), R15)
    a.mov_r64_mem(RAX, rip("d_attn_out"));     a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("m_gqa_ratio"));    a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("d_tok_pos"));      a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("kv_pos_stride"));  a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RAX, rip("kv_head_stride")); a.mov_mem_r64(mem(R10, 64), RAX)
    a.mov_r64_mem(RAX, rip("m_attn_scale"));   a.mov_mem_r64(mem(R10, 72), RAX)
    a.mov_r64_mem(RDI, rip("kf_gqa_attn_hd256_gated"))
    a.mov_r64_mem(RSI, rip("m_n_heads"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # attn_output @ d_attn_out -> d_xb2 (4096 -> 2048)
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_OUTPUT * 8))
    a.mov_r64_mem(RSI, rip("d_attn_out"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(RCX, rip("m_q_dim"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.call("fn_h_matvec_q8_0")

    # 3c. Post-attention residual add + RMSNorm: d_x += d_xb2; d_xb = rmsnorm(d_x, post_attention_norm)
    a.label(".hfwd_post_attn")
    a.mov_r64_mem(RDI, rip("d_xb"))
    a.mov_r64_mem(RSI, rip("d_x"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(RCX, mem(R13, SLOT_FFN_NORM * 8))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.call("fn_h_add_rmsnorm")

    # 3d. MoE Router + Top-K selection (GPU: Grid=1, Block=256)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_GATE_INP * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));                     a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_ids"));               a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_w"));                 a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));                a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("m_n_experts"));              a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("m_n_experts_used"));         a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RDI, rip("kf_moe_router_topk"))
    a.mov_r32_imm32(RSI, 1)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # 3e. Branch: VRAM-resident routed experts vs DDR5 AVX2 CPU routed experts!
    a.lea(R8, rip("layer_exp_on_gpu"))
    a.movzx_r64_mem8(RAX, mem(R8, 0, R12, 1))
    a.test_r32_r32(RAX, RAX)
    a.jz(".hfwd_moe_cpu")

    # --- GPU-resident routed experts ---
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_GATE_EXPS * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_UP_EXPS * 8));   a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));                      a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_exp_hidden"));              a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_ids"));                a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_iq3s_grid"));               a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));                 a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"));                a.mov_mem_r64(mem(R10, 56), RAX)
    a.lea(RSI, mem(RAX, 3))
    a.shr_r64_imm(RSI, 2)  # d_ff_exp / 4
    a.mov_r64_mem(RDX, rip("m_n_experts_used"))
    a.mov_r64_mem(RDI, rip("kf_moe_exp_gus_iq3_s"))
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # GPU Down-Accum (IQ4_XS or Q6_K)
    a.cmp_mem8_imm(mem(RBP, SLOT_FFN_DOWN_EXPS), 14)
    a.je(".hfwd_gpu_dn_q6k")

    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_DOWN_EXPS * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_exp_hidden"));              a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_moe_out"));                 a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_ids"));                a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_w"));                  a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_iq4nl_lut"));               a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"));                a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));                 a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RAX, rip("m_n_experts_used"));          a.mov_mem_r64(mem(R10, 64), RAX)
    a.mov_r64_mem(RSI, rip("m_d_model"))
    a.add_r64_imm(RSI, 3)
    a.shr_r64_imm(RSI, 2)
    a.mov_r64_mem(RDI, rip("kf_moe_exp_down_iq4_xs"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.jmp(".hfwd_gpu_shexp")

    a.label(".hfwd_gpu_dn_q6k")
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_DOWN_EXPS * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_exp_hidden"));              a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_moe_out"));                 a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_ids"));                a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_topk_w"));                  a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"));                a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));                 a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("m_n_experts_used"));          a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RSI, rip("m_d_model"))
    a.add_r64_imm(RSI, 3)
    a.shr_r64_imm(RSI, 2)
    a.mov_r64_mem(RDI, rip("kf_moe_exp_down_q6_k"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    a.label(".hfwd_gpu_shexp")
    a.mov_r64_r64(RDI, R13)
    a.call("fn_h_shexp_launch")
    a.jmp(".hfwd_shexp_combine")

    # --- DDR5 AVX2 CPU cold experts (with GPU Shared Expert OVERLAP!) ---
    a.label(".hfwd_moe_cpu")
    # 1. Async DtoH pinned: d_xb (d_model*4 = 8 KiB) + d_topk_ids (32B) + d_topk_w (32B)
    a.mov_r64_mem(RDI, rip("h_xb"))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("m_d_model"))
    a.shl_r64_imm(RDX, 2)
    a.call("fn_gpu_dtoh_async")

    a.mov_r64_mem(RDI, rip("h_topk_ids"))
    a.mov_r64_mem(RSI, rip("d_topk_ids"))
    a.mov_r64_mem(RDX, rip("m_n_experts_used"))
    a.shl_r64_imm(RDX, 2)
    a.call("fn_gpu_dtoh_async")

    a.mov_r64_mem(RDI, rip("h_topk_w"))
    a.mov_r64_mem(RSI, rip("d_topk_w"))
    a.mov_r64_mem(RDX, rip("m_n_experts_used"))
    a.shl_r64_imm(RDX, 2)
    a.call("fn_gpu_dtoh_async")

    a.call("fn_gpu_stream_sync")

    # 2. OVERLAP: launch GPU Shared Expert asynchronously while CPU threads run cold experts!
    a.mov_r64_r64(RDI, R13)
    a.call("fn_h_shexp_launch")

    # 3. Populate CPU MoE descriptors from zero-copy host mmap pointers in R14 (w_layers[L])
    a.mov_r64_mem(RAX, mem(R14, SLOT_FFN_GATE_EXPS * 8)); a.mov_mem_r64(rip("mc_w_gate"), RAX)
    a.mov_r64_mem(RAX, mem(R14, SLOT_FFN_UP_EXPS * 8));   a.mov_mem_r64(rip("mc_w_up"), RAX)
    a.mov_r64_mem(RAX, mem(R14, SLOT_FFN_DOWN_EXPS * 8)); a.mov_mem_r64(rip("mc_w_down"), RAX)
    a.movzx_r64_mem8(RAX, mem(RBP, SLOT_FFN_DOWN_EXPS));  a.mov_mem_r64(rip("mc_down_ttype"), RAX)

    # gate_row_bytes = (d_model / 256) * 110; gate_exp_bytes = gate_row_bytes * d_ff_exp
    a.mov_r64_mem(RAX, rip("m_d_model"))
    a.shr_r64_imm(RAX, 8)
    a.imul_r64_r64_imm(RAX, RAX, 110)
    a.mov_mem_r64(rip("mc_gate_row_bytes"), RAX)
    a.imul_r64_r64(RAX, RAX) if False else None
    a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("mc_gate_exp_bytes"), RAX)

    # down_row_bytes = (d_ff_exp / 256) * (210 if Q6_K else 136); down_exp_bytes = down_row_bytes * d_model
    a.mov_r64_mem(RAX, rip("m_d_ff_exp"))
    a.shr_r64_imm(RAX, 8)
    a.cmp_mem64_imm(rip("mc_down_ttype"), 14)
    a.je(".hfwd_cpu_q6_sz")
    a.imul_r64_r64_imm(RAX, RAX, 136)
    a.jmp(".hfwd_cpu_dn_sz")
    a.label(".hfwd_cpu_q6_sz")
    a.imul_r64_r64_imm(RAX, RAX, 210)
    a.label(".hfwd_cpu_dn_sz")
    a.mov_mem_r64(rip("mc_down_row_bytes"), RAX)
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("mc_down_exp_bytes"), RAX)

    # 4. Run multi-threaded AVX2 Gate+Up+SwiGLU (topk * d_ff_exp rows) and Down-Accum (d_model rows)
    a.mov_r64_mem(RDI, rip("m_n_experts_used"))
    a.mov_r64_mem(RCX, rip("m_d_ff_exp"))
    a.imul_r64_r64(RDI, RCX)
    a.call("fn_dispatch_moe_gate_up")

    a.mov_r64_mem(RDI, rip("m_d_model"))
    a.call("fn_dispatch_moe_down")

    # 5. Async HtoD pinned: h_moe_out (8 KiB) -> d_moe_out
    a.mov_r64_mem(RDI, rip("d_moe_out"))
    a.mov_r64_mem(RSI, rip("h_moe_out"))
    a.mov_r64_mem(RDX, rip("m_d_model"))
    a.shl_r64_imm(RDX, 2)
    a.call("fn_gpu_htod_async")

    # 3f. Combine: d_x += d_moe_out + sigmoid(dot(gate_inp_shexp, d_xb)) * d_shexp_out
    a.label(".hfwd_shexp_combine")
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_x"));                             a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_moe_out"));                       a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_shexp_out"));                     a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_GATE_INP_SHEXP * 8));  a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));                            a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));                       a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RDI, rip("kf_shexp_gate_add"))
    a.mov_r32_imm32(RSI, 1)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    a.inc_r64(R12)
    a.jmp(".hfwd_layer")

    # 4. Final norm + LM head + GPU argmax (if compute_logits != 0)
    a.label(".hfwd_layers_done")
    a.mov_r64_mem(RAX, mem(RSP, 8))
    a.test_r64_r64(RAX, RAX)
    a.jz(".hfwd_ret_zero")

    a.mov_r64_mem(RDI, rip("d_xb"))
    a.mov_r64_mem(RSI, rip("d_x"))
    a.mov_r64_mem(RDX, rip("d_output_norm"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_h_rmsnorm")

    # LM head (Q6_K: 4 rows/CTA)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_output"));   a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));       a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_logits"));   a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));  a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("tok_count"));  a.mov_mem_r64(mem(R10, 32), RAX)
    a.lea(RSI, mem(RAX, 3))
    a.shr_r64_imm(RSI, 2)
    a.mov_r64_mem(RDI, rip("kf_matvec_q6_k"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # GPU argmax -> d_next_tok
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_logits"));   a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_next_tok")); a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("tok_count"));  a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RDI, rip("kf_argmax"))
    a.mov_r32_imm32(RSI, 1)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # DtoH 4B + stream sync
    a.lea(RDI, rip("host_next_tok"))
    a.mov_r64_mem(RSI, rip("d_next_tok"))
    a.mov_r32_imm32(RDX, 4)
    a.call("fn_gpu_dtoh_async")
    a.call("fn_gpu_stream_sync")
    a.mov_r32_mem(RAX, rip("host_next_tok"))
    a.jmp(".hfwd_ret")

    a.label(".hfwd_ret_zero")
    a.xor_r32_r32(RAX, RAX)

    a.label(".hfwd_ret")
    a.add_r64_imm(RSP, 24)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()
