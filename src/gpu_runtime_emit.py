"""GPU runtime initialization, VRAM upload, RoPE table, and Qwen3 forward pass for Stage 2A."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2, XMM3, XMM4,
    mem, rip,
)
from gguf_emit import (
    SLOT_ATTN_NORM, SLOT_ATTN_Q, SLOT_ATTN_K, SLOT_ATTN_V,
    SLOT_ATTN_Q_NORM, SLOT_ATTN_K_NORM, SLOT_ATTN_OUTPUT,
    SLOT_FFN_NORM, SLOT_FFN_GATE, SLOT_FFN_UP, SLOT_FFN_DOWN,
    LAYER_SLOTS, MAX_LAYERS,
)
from ptx_kernels import PTX_QWEN3_Q8_0


def alloc_gpu_runtime_state(st):
    """Allocate RW state fields for GPU kernels, device pointers, and launch args."""
    # Kernel function handles
    st.alloc("kf_embed_q8_0", 8)
    st.alloc("kf_embed_q4_k", 8)
    st.alloc("kf_rmsnorm", 8)
    st.alloc("kf_add_rmsnorm", 8)
    st.alloc("kf_matvec_q8_0", 8)
    st.alloc("kf_matvec_q4_k", 8)
    st.alloc("kf_matvec_q6_k", 8)
    st.alloc("kf_matvec_qkv_q8_0", 8)
    st.alloc("kf_matvec_gus_q8_0", 8)
    st.alloc("kf_swiglu", 8)
    st.alloc("kf_qk_norm_rope_kv", 8)
    st.alloc("kf_gqa_attn", 8)
    st.alloc("kf_argmax", 8)

    # Device pointers
    st.alloc("d_weights_base", 8)
    st.alloc("d_kv_cache", 8)
    st.alloc("d_rope_cos", 8)
    st.alloc("d_rope_sin", 8)
    st.alloc("d_x", 8)
    st.alloc("d_xb", 8)
    st.alloc("d_q", 8)
    st.alloc("d_k", 8)
    st.alloc("d_v", 8)
    st.alloc("d_attn_out", 8)
    st.alloc("d_xb2", 8)
    st.alloc("d_gate", 8)
    st.alloc("d_up", 8)
    st.alloc("d_logits", 8)
    st.alloc("d_next_tok", 8)
    st.alloc("d_tok_pos", 8)

    # Derived dimensions and strides
    st.alloc("m_q_dim", 8)
    st.alloc("m_kv_dim", 8)
    st.alloc("m_gqa_ratio", 8)
    st.alloc("m_attn_scale", 8)  # f32 in low 4 bytes
    st.alloc("kv_pos_stride", 8)
    st.alloc("kv_head_stride", 8)
    st.alloc("kv_kv_stride", 8)
    st.alloc("kv_layer_stride", 8)

    # Kernel launch argument buffer (20 x u64 values + 20 x u64 pointers to them)
    st.alloc("k_args", 20 * 8, align=64)
    st.alloc("k_ptrs", 20 * 8, align=64)
    st.alloc("host_next_tok", 8)
    st.alloc("host_tok_pos", 8)


def emit_gpu_runtime(a: Assembler, ro):
    """Emit GPU runtime init, RoPE precompute, weight/KV upload, and GPU forward pass."""
    ro.add_cstr("ptx_qwen3_mod", PTX_QWEN3_Q8_0)
    ro.add_cstr("kn_embed_q8_0", "embed_q8_0")
    ro.add_cstr("kn_embed_q4_k", "embed_q4_k")
    ro.add_cstr("kn_rmsnorm", "rmsnorm_f32")
    ro.add_cstr("kn_add_rmsnorm", "add_rmsnorm_f32")
    ro.add_cstr("kn_matvec_q8_0", "matvec_q8_0")
    ro.add_cstr("kn_matvec_q4_k", "matvec_q4_k")
    ro.add_cstr("kn_matvec_q6_k", "matvec_q6_k")
    ro.add_cstr("kn_matvec_qkv_q8_0", "matvec_qkv_q8_0")
    ro.add_cstr("kn_matvec_gus_q8_0", "matvec_gate_up_swiglu_q8_0")
    ro.add_cstr("kn_swiglu", "swiglu_f32")
    ro.add_cstr("kn_qk_norm_rope_kv", "qk_norm_rope_kv_store")
    ro.add_cstr("kn_gqa_attn", "gqa_attention_fp16")
    ro.add_cstr("kn_argmax", "argmax_f32")

    ro.add_bytes("g_f32_one", struct.pack("<f", 1.0), align=16)
    ro.add_bytes("g_f64_neg2", struct.pack("<d", -2.0), align=16)

    # =========================================================================
    # fn_gpu_init_runtime()
    # =========================================================================
    a.label("fn_gpu_init_runtime")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 72)  # RSP%16==0

    # 1. Init CUDA context + VRAM guard
    a.call("fn_cuda_init")

    # 2. Load PTX ISA 9.0 (sm_120) module and resolve all kernel functions
    a.lea(RDI, rip("ptx_qwen3_mod"))
    a.call("fn_gpu_load_module")
    a.mov_r64_r64(R12, RAX)  # cu_mod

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

    # 3. Pre-populate k_ptrs[i] = &k_args[i] for i = 0..15
    a.lea(R8, rip("k_args"))
    a.lea(R9, rip("k_ptrs"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".ginit_kptrs")
    a.lea(RAX, mem(R8, 0, RCX, 8))
    a.mov_mem_r64(mem(R9, 0, RCX, 8), RAX)
    a.inc_r64(RCX)
    a.cmp_r64_imm(RCX, 16)
    a.jb(".ginit_kptrs")

    # 4. Upload entire GGUF tensor data section to GDDR7 in one contiguous allocation
    # data_bytes = (gguf_base + gguf_size) - gguf_data_base
    a.mov_r64_mem(R12, rip("gguf_base"))
    a.add_r64_mem(R12, rip("gguf_size"))
    a.mov_r64_mem(R13, rip("gguf_data_base"))
    a.sub_r64_r64(R12, R13)  # R12 = data_bytes

    a.mov_r64_r64(RDI, R12)
    a.call("fn_gpu_alloc")
    a.mov_r64_r64(R14, RAX)  # R14 = d_weights_base
    a.mov_mem_r64(rip("d_weights_base"), R14)

    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R13)
    a.mov_r64_r64(RDX, R12)
    a.call("fn_gpu_htod")

    # Convert host tensor pointers -> GPU CUdeviceptrs: ptr = ptr - gguf_data_base + d_weights_base
    # delta = d_weights_base - gguf_data_base in R15
    a.mov_r64_r64(R15, R14)
    a.sub_r64_r64(R15, R13)

    for sym in ["w_token_embd", "w_output_norm", "w_output"]:
        sk = a.new_label("gfix")
        a.mov_r64_mem(RAX, rip(sym))
        a.test_r64_r64(RAX, RAX)
        a.jz(sk)
        a.add_r64_r64(RAX, R15)
        a.mov_mem_r64(rip(sym), RAX)
        a.label(sk)

    a.lea(RCX, rip("w_layers"))
    a.mov_r32_imm32(RDX, MAX_LAYERS * LAYER_SLOTS)
    a.label(".gfix_layers")
    a.mov_r64_mem(RAX, mem(RCX))
    a.test_r64_r64(RAX, RAX)
    a.jz(".gfix_l_skip")
    a.add_r64_r64(RAX, R15)
    a.mov_mem_r64(mem(RCX), RAX)
    a.label(".gfix_l_skip")
    a.add_r64_imm(RCX, 8)
    a.dec_r64(RDX)
    a.jnz(".gfix_layers")

    # 5. Compute derived dims (q_dim, kv_dim, gqa_ratio, attn_scale)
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
    a.vmovss_x_m(XMM1, rip("g_f32_one"))
    a.vdivss(XMM0, XMM1, XMM0)
    a.vmovd_r32_x(RAX, XMM0)
    a.mov_mem_r64(rip("m_attn_scale"), RAX)

    # 6. Allocate FP16 KV cache in VRAM: [layer][k_or_v][kv_head][pos][head_dim]
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.shl_r64_imm(RAX, 1)  # head_dim * 2 (FP16)
    a.mov_mem_r64(rip("kv_pos_stride"), RAX)
    a.mov_r64_mem(RCX, rip("cfg_ctx"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("kv_head_stride"), RAX)
    a.mov_r64_mem(RCX, rip("m_n_kv_heads"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("kv_kv_stride"), RAX)
    a.shl_r64_imm(RAX, 1)
    a.mov_mem_r64(rip("kv_layer_stride"), RAX)
    a.mov_r64_mem(RCX, rip("m_n_layers"))
    a.imul_r64_r64(RAX, RCX)  # total KV bytes
    a.mov_r64_r64(RDI, RAX)
    a.call("fn_gpu_alloc")
    a.mov_mem_r64(rip("d_kv_cache"), RAX)

    # 7. Precompute exact double-precision RoPE cos/sin table on CPU and upload to VRAM
    # size per table = cfg_ctx * (head_dim / 2) * 4 bytes
    a.mov_r64_mem(R12, rip("m_head_dim"))
    a.shr_r64_imm(R12, 1)  # half = head_dim / 2 (64)
    a.mov_r64_mem(R13, rip("cfg_ctx"))
    a.mov_r64_r64(R14, R13)
    a.imul_r64_r64(R14, R12)
    a.shl_r64_imm(R14, 2)  # bytes per table

    # Temporary host buffer (2 * R14 bytes)
    a.mov_r64_r64(RDI, R14)
    a.shl_r64_imm(RDI, 1)
    a.call("fn_mmap_anon")
    a.mov_r64_r64(RBP, RAX)             # host_cos
    a.lea(RBX, mem(RBP, 0, R14, 1))     # host_sin

    # ln(rope_base) via x87 fldln2; fld rope_base; fyl2x -> [rsp+0] (f64)
    a.vmovss_x_m(XMM0, rip("m_rope_base"))
    a.vcvtss2sd(XMM0, XMM0, XMM0)
    a.vmovsd_m_x(mem(RSP, 8), XMM0)
    a.fldln2()
    a.fld_m64(mem(RSP, 8))
    a.fyl2x()
    a.fstp_m64(mem(RSP, 0))  # [rsp+0] = ln(rope_base) (f64)

    # Compute inv_freq[i] for i = 0..half-1 using x87 + exp via f2xm1?
    # Simpler: use exact double Taylor or x87: 2^(x * log2(e)) -> actually we can compute
    # base^(-2*i/head_dim) = exp((-2*i/head_dim) * ln(base)) via x87!
    # Wait: x87 has fyl2x, so let's compute inv_freq[i] = 2^(-2*i/head_dim * log2(base))!
    # Even simpler: Stage 1 already has fn_expf or x87! Let's check how Stage 1 computed RoPE:
    # Actually we can compute exp(y) in f64 on x87 using (fscale + f2xm1), OR compute inv_freq
    # with exact f64: since head_dim=128, i=0..63, let's emit a tiny 20-line f64 exp helper or
    # x87 2^x! Wait: x87 2^x is literally 8 instructions:
    #   fld st(0); frndint; fsub st(1), st(0); fxch; f2xm1; fld1; faddp; fscale; fstp st(1)
    # Wait: let's check if x86_64.py has frndint/f2xm1/fscale — we can just emit their raw 2-byte
    # x87 opcodes directly with a.emit(...)!
    # Let's verify x87 opcodes:
    #   fld st(0):       D9 C0
    #   frndint:         D9 FC
    #   fsub st(1),st(0): DC E9
    #   fxch st(1):      D9 C9
    #   f2xm1:           D9 F0
    #   fld1:            D9 E8
    #   faddp st(1),st(0): DE C1
    #   fscale:          D9 FD
    #   fstp st(1):      DD D9
    #   fyl2x:           D9 F1  (computes st(1) * log2(st(0)), pops)
    # So to compute base^(-2*i/head_dim) = 2^((-2*i/head_dim) * log2(base)):
    #   1. fld_m64(exponent = -2.0 * i / head_dim)
    #   2. fld_m64(rope_base)
    #   3. fyl2x  -> st(0) = (-2*i/head_dim) * log2(rope_base)
    #   4. 2^st(0) via the 9 x87 instructions above!
    #   5. fstp_m64(inv_freq) -> exact 64-bit IEEE double!
    # Then for each pos = 0..ctx-1:
    #   angle = pos * inv_freq -> fld angle; fsincos; fstp cos; fstp sin -> exact f32!

    # First allocate 512 bytes on stack? We have R12=half=64, so 64*8=512 bytes!
    # Let's compute per i = 0..half-1, and inner loop pos = 0..ctx-1! No extra array needed!
    # Outer loop: R15 = i (0 .. half-1)
    a.xor_r32_r32(R15, R15)
    a.label(".grope_i")
    a.cmp_r64_r64(R15, R12)
    a.jae(".grope_upload")

    # exp_arg = (-2.0 * double(i)) / double(head_dim) -> [rsp+16]
    a.vcvtsi2sd_r64(XMM0, XMM0, R15)
    a.vmovsd_x_m(XMM1, rip("g_f64_neg2"))
    a.vmulsd(XMM0, XMM0, XMM1)
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.vcvtsi2sd_r64(XMM1, XMM1, RAX)
    a.vdivsd(XMM0, XMM0, XMM1)
    a.vmovsd_m_x(mem(RSP, 16), XMM0)

    # x87: inv_freq = 2^(exp_arg * log2(rope_base))
    a.fld_m64(mem(RSP, 16))   # st(0) = exp_arg
    a.fld_m64(mem(RSP, 8))    # st(0) = rope_base, st(1) = exp_arg
    a.fyl2x()                 # st(0) = exp_arg * log2(rope_base)
    a.emit(0xD9, 0xC0)        # fld st(0)
    a.emit(0xD9, 0xFC)        # frndint             (st0=int, st1=x)
    a.emit(0xDC, 0xE9)        # fsub st(1), st(0)   (st0=int, st1=frac in [-1,1])
    a.emit(0xD9, 0xC9)        # fxch st(1)          (st0=frac, st1=int)
    a.emit(0xD9, 0xF0)        # f2xm1               (st0=2^frac - 1, st1=int)
    a.emit(0xD9, 0xE8)        # fld1                (st0=1, st1=2^frac-1, st2=int)
    a.emit(0xDE, 0xC1)        # faddp st(1), st(0)  (st0=2^frac, st1=int)
    a.emit(0xD9, 0xFD)        # fscale              (st0=2^x, st1=int)
    a.emit(0xDD, 0xD9)        # fstp st(1)          (st0=2^x)
    a.fstp_m64(mem(RSP, 24))  # [rsp+24] = inv_freq (f64)

    # Inner loop: pos = RCX (0 .. cfg_ctx - 1)
    a.vmovsd_x_m(XMM2, mem(RSP, 24))  # inv_freq
    a.xor_r32_r32(RCX, RCX)
    a.label(".grope_pos")
    a.cmp_r64_r64(RCX, R13)
    a.jae(".grope_i_next")
    a.vcvtsi2sd_r64(XMM0, XMM0, RCX)
    a.vmulsd(XMM0, XMM0, XMM2)        # angle = pos * inv_freq
    a.vmovsd_m_x(mem(RSP, 32), XMM0)
    a.fld_m64(mem(RSP, 32))
    a.fsincos()
    a.fstp_m32(mem(RSP, 40))          # cos (f32)
    a.fstp_m32(mem(RSP, 44))          # sin (f32)
    # idx = pos * half + i
    a.mov_r64_r64(RAX, RCX)
    a.imul_r64_r64(RAX, R12)
    a.add_r64_r64(RAX, R15)
    a.mov_r32_mem(RDX, mem(RSP, 40))
    a.mov_mem_r32(mem(RBP, 0, RAX, 4), RDX)
    a.mov_r32_mem(RDX, mem(RSP, 44))
    a.mov_mem_r32(mem(RBX, 0, RAX, 4), RDX)
    a.inc_r64(RCX)
    a.jmp(".grope_pos")

    a.label(".grope_i_next")
    a.inc_r64(R15)
    a.jmp(".grope_i")

    a.label(".grope_upload")
    # Allocate d_rope_cos and d_rope_sin (R14 bytes each) and upload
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

    # 8. Allocate GPU activation scratch buffers (one contiguous allocation)
    # Layout (each 256-byte aligned):
    #   d_x (d_model*4), d_xb (d_model*4), d_xb2 (d_model*4),
    #   d_q (q_dim*4), d_attn_out (q_dim*4),
    #   d_k (kv_dim*4), d_v (kv_dim*4),
    #   d_gate (d_ff*4), d_up (d_ff*4),
    #   d_logits (tok_count*4), d_next_tok (256B)
    # Compute total size in R12, assign offsets in second pass using helper macro
    def alloc_act_bufs():
        # Allocate each via simple running offset in R12 after 1 fn_gpu_alloc of generous exact sum
        a.xor_r32_r32(R12, R12)
        buf_specs = [
            ("d_x", "m_d_model"),
            ("d_xb", "m_d_model"),
            ("d_xb2", "m_d_model"),
            ("d_q", "m_q_dim"),
            ("d_attn_out", "m_q_dim"),
            ("d_k", "m_kv_dim"),
            ("d_v", "m_kv_dim"),
            ("d_gate", "m_d_ff"),
            ("d_up", "m_d_ff"),
            ("d_logits", "tok_count"),
        ]
        for _, dim_sym in buf_specs:
            a.mov_r64_mem(RAX, rip(dim_sym))
            a.shl_r64_imm(RAX, 2)
            a.add_r64_imm(RAX, 255)
            a.and_r64_imm(RAX, -256)
            a.add_r64_r64(R12, RAX)
        a.add_r64_imm(R12, 512)  # d_next_tok (256B) + d_tok_pos (256B)

        a.mov_r64_r64(RDI, R12)
        a.call("fn_gpu_alloc")
        a.mov_r64_r64(R13, RAX)  # cursor
        for dst_sym, dim_sym in buf_specs:
            a.mov_mem_r64(rip(dst_sym), R13)
            a.mov_r64_mem(RAX, rip(dim_sym))
            a.shl_r64_imm(RAX, 2)
            a.add_r64_imm(RAX, 255)
            a.and_r64_imm(RAX, -256)
            a.add_r64_r64(R13, RAX)
        a.mov_mem_r64(rip("d_next_tok"), R13)
        a.add_r64_imm(R13, 256)
        a.mov_mem_r64(rip("d_tok_pos"), R13)

    alloc_act_bufs()

    # 9. Create non-blocking CUDA stream & capture prefill + decode CUDA Graphs!
    a.call("fn_gpu_stream_create")

    a.call("fn_gpu_capture_begin")
    a.xor_r32_r32(RDI, RDI)  # compute_logits = 0 (prefill graph)
    a.call("fn_record_forward_pass")
    a.call("fn_gpu_capture_end_instantiate")
    a.mov_mem_r64(rip("cu_graph_prefill"), RAX)

    a.call("fn_gpu_capture_begin")
    a.mov_r32_imm32(RDI, 1)  # compute_logits = 1 (decode graph)
    a.call("fn_record_forward_pass")
    a.call("fn_gpu_capture_end_instantiate")
    a.mov_mem_r64(rip("cu_graph_decode"), RAX)

    # 10. Update live vram_used_mib after all VRAM allocations + graph instantiation
    a.call("fn_cuda_update_vram_mib")

    a.add_r64_imm(RSP, 72)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # Helper: emit_launch_matvec_q8_0 (inline helper for fn_forward_token_gpu)
    # =========================================================================
    # --- fn_launch_matvec_typed(rdi=W, rsi=x, rdx=y, rcx=in_dim, r8=out_dim, r9=ttype) ---
    # Dispatches Q8_0 (8), Q4_K (12), or Q6_K (14).
    a.label("fn_launch_matvec_typed")
    a.sub_r64_imm(RSP, 8)  # RSP%16==0
    a.lea(R10, rip("k_args"))
    a.mov_mem_r64(mem(R10, 0), RDI)
    a.mov_mem_r64(mem(R10, 8), RSI)
    a.mov_mem_r64(mem(R10, 16), RDX)
    a.mov_mem_r64(mem(R10, 24), RCX)
    a.mov_mem_r64(mem(R10, 32), R8)

    a.cmp_r32_imm(R9, 8)
    a.jne(".lmt_chk_q4k")
    # Q8_0: 8 rows/CTA -> gridX = (out_dim + 7) >> 3
    a.lea(RSI, mem(R8, 7))
    a.shr_r64_imm(RSI, 3)
    a.mov_r64_mem(RDI, rip("kf_matvec_q8_0"))
    a.jmp(".lmt_go")

    a.label(".lmt_chk_q4k")
    a.lea(RSI, mem(R8, 3))
    a.shr_r64_imm(RSI, 2)  # 4 rows/CTA for Q4_K / Q6_K
    a.cmp_r32_imm(R9, 12)
    a.jne(".lmt_q6k")
    a.mov_r64_mem(RDI, rip("kf_matvec_q4_k"))
    a.jmp(".lmt_go")

    a.label(".lmt_q6k")
    a.mov_r64_mem(RDI, rip("kf_matvec_q6_k"))

    a.label(".lmt_go")
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.add_r64_imm(RSP, 8)
    a.ret()

    # --- fn_launch_rmsnorm(rdi=out, rsi=x, rdx=w, rcx=n) ---
    a.label("fn_launch_rmsnorm")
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

    # --- fn_launch_add_rmsnorm(rdi=out, rsi=x, rdx=res, rcx=w, r8=n) ---
    a.label("fn_launch_add_rmsnorm")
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

    # =========================================================================
    # fn_record_forward_pass(rdi=compute_logits)
    # Enqueues all kernels for one token onto cu_stream (used for CUDA Graph capture).
    # =========================================================================
    a.label("fn_record_forward_pass")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 24)  # RSP%16==0

    a.mov_mem_r64(mem(RSP, 8), RDI)  # compute_logits

    # 1. Embed token -> d_x (reads tok_id from d_tok_pos[0]; supports Q8_0 and Q4_K)
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("w_token_embd"))
    a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_x"))
    a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_tok_pos"))
    a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"))
    a.mov_mem_r64(mem(R10, 24), RAX)
    a.lea(RSI, mem(RAX, 255))
    a.shr_r64_imm(RSI, 8)
    a.mov_r64_mem(RDI, rip("kf_embed_q8_0"))
    a.cmp_mem64_imm(rip("wt_token_embd"), 8)
    a.je(".gfwd_emb_go")
    a.mov_r64_mem(RDI, rip("kf_embed_q4_k"))
    a.label(".gfwd_emb_go")
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # 1b. Layer 0 initial RMSNorm: d_xb = rmsnorm(d_x, w_layers[0].attn_norm)
    a.lea(R13, rip("w_layers"))
    a.mov_r64_mem(RDI, rip("d_xb"))
    a.mov_r64_mem(RSI, rip("d_x"))
    a.mov_r64_mem(RDX, mem(R13, SLOT_ATTN_NORM * 8))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.call("fn_launch_rmsnorm")

    # 2. Transformer layers L = 0 .. n_layers - 1
    # Invariant: on entry to layer L, d_xb already holds attn_norm(d_x)!
    a.xor_r32_r32(R12, R12)  # L = 0
    a.label(".gfwd_layer")
    a.cmp_r64_mem(R12, rip("m_n_layers"))
    a.jae(".gfwd_layers_done")

    # R13 = &w_layers[L * LAYER_SLOTS], RBP = &wt_layers[L * LAYER_SLOTS]
    a.imul_r64_r64_imm(RAX, R12, LAYER_SLOTS)
    a.lea(RBP, rip("wt_layers"))
    a.add_r64_r64(RBP, RAX)
    a.shl_r64_imm(RAX, 3)
    a.lea(R13, rip("w_layers"))
    a.add_r64_r64(R13, RAX)

    # Layer K/V cache pointers: R14 = layer_kc, R15 = layer_vc
    a.mov_r64_mem(R14, rip("kv_layer_stride"))
    a.imul_r64_r64(R14, R12)
    a.add_r64_mem(R14, rip("d_kv_cache"))
    a.mov_r64_r64(R15, R14)
    a.add_r64_mem(R15, rip("kv_kv_stride"))

    # 2a. Q, K, V projections: fused QKV if all 3 are Q8_0, else type-dispatched (Q4_K/Q6_K)
    a.cmp_mem8_imm(mem(RBP, SLOT_ATTN_Q), 8)
    a.jne(".gfwd_qkv_sep")
    a.cmp_mem8_imm(mem(RBP, SLOT_ATTN_K), 8)
    a.jne(".gfwd_qkv_sep")
    a.cmp_mem8_imm(mem(RBP, SLOT_ATTN_V), 8)
    a.jne(".gfwd_qkv_sep")

    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_Q * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_K * 8)); a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_V * 8)); a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));               a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("d_q"));                a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_k"));                a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("d_v"));                a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));          a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RAX, rip("m_q_dim"));            a.mov_mem_r64(mem(R10, 64), RAX)
    a.mov_r64_mem(RAX, rip("m_kv_dim"));           a.mov_mem_r64(mem(R10, 72), RAX)

    a.mov_r64_mem(RSI, rip("m_q_dim"))
    a.add_r64_mem(RSI, rip("m_kv_dim"))
    a.add_r64_mem(RSI, rip("m_kv_dim"))
    a.add_r64_imm(RSI, 7)
    a.shr_r64_imm(RSI, 3)
    a.mov_r64_mem(RDI, rip("kf_matvec_qkv_q8_0"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.jmp(".gfwd_qkv_done")

    a.label(".gfwd_qkv_sep")
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_Q * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_q"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_q_dim"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_ATTN_Q))
    a.call("fn_launch_matvec_typed")

    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_K * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_k"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_kv_dim"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_ATTN_K))
    a.call("fn_launch_matvec_typed")

    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_V * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_v"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_kv_dim"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_ATTN_V))
    a.call("fn_launch_matvec_typed")
    a.label(".gfwd_qkv_done")

    # 2b. Fused QK-Norm + NeoX RoPE + FP16 KV cache store
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_q"));              a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_k"));              a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_v"));              a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_Q_NORM * 8)); a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_ATTN_K_NORM * 8)); a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_mem_r64(mem(R10, 40), R14)
    a.mov_mem_r64(mem(R10, 48), R15)
    a.mov_r64_mem(RAX, rip("d_rope_cos"));       a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RAX, rip("d_rope_sin"));       a.mov_mem_r64(mem(R10, 64), RAX)
    a.mov_r64_mem(RAX, rip("m_n_heads"));        a.mov_mem_r64(mem(R10, 72), RAX)
    a.mov_r64_mem(RAX, rip("d_tok_pos"));        a.mov_mem_r64(mem(R10, 80), RAX)
    a.mov_r64_mem(RAX, rip("kv_pos_stride"));    a.mov_mem_r64(mem(R10, 88), RAX)
    a.mov_r64_mem(RAX, rip("kv_head_stride"));   a.mov_mem_r64(mem(R10, 96), RAX)
    a.mov_r64_mem(RAX, rip("m_rms_eps"));        a.mov_mem_r64(mem(R10, 104), RAX)

    a.mov_r64_mem(RSI, rip("m_n_heads"))
    a.add_r64_mem(RSI, rip("m_n_kv_heads"))
    a.mov_r64_mem(RDI, rip("kf_qk_norm_rope_kv"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # 2c. Warp-cooperative FP16 GQA attention
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_q"));              a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_mem_r64(mem(R10, 8), R14)
    a.mov_mem_r64(mem(R10, 16), R15)
    a.mov_r64_mem(RAX, rip("d_attn_out"));       a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("m_gqa_ratio"));      a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("d_tok_pos"));        a.mov_mem_r64(mem(R10, 40), RAX)
    a.mov_r64_mem(RAX, rip("kv_pos_stride"));    a.mov_mem_r64(mem(R10, 48), RAX)
    a.mov_r64_mem(RAX, rip("kv_head_stride"));   a.mov_mem_r64(mem(R10, 56), RAX)
    a.mov_r64_mem(RAX, rip("m_attn_scale"));     a.mov_mem_r64(mem(R10, 64), RAX)

    a.mov_r64_mem(RDI, rip("kf_gqa_attn"))
    a.mov_r64_mem(RSI, rip("m_n_heads"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    # 2d. Output projection + Fused residual add & FFN RMSNorm!
    a.mov_r64_mem(RDI, mem(R13, SLOT_ATTN_OUTPUT * 8))
    a.mov_r64_mem(RSI, rip("d_attn_out"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(RCX, rip("m_q_dim"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_ATTN_OUTPUT))
    a.call("fn_launch_matvec_typed")

    a.mov_r64_mem(RDI, rip("d_xb"))
    a.mov_r64_mem(RSI, rip("d_x"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(RCX, mem(R13, SLOT_FFN_NORM * 8))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.call("fn_launch_add_rmsnorm")

    # 2e. Gate + Up + SwiGLU: fused if both Q8_0, else type-dispatched + swiglu_f32
    a.cmp_mem8_imm(mem(RBP, SLOT_FFN_GATE), 8)
    a.jne(".gfwd_ffn_sep")
    a.cmp_mem8_imm(mem(RBP, SLOT_FFN_UP), 8)
    a.jne(".gfwd_ffn_sep")

    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_GATE * 8)); a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, mem(R13, SLOT_FFN_UP * 8));   a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("d_xb"));                 a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RAX, rip("d_gate"));               a.mov_mem_r64(mem(R10, 24), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"));            a.mov_mem_r64(mem(R10, 32), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff"));               a.mov_mem_r64(mem(R10, 40), RAX)
    a.lea(RSI, mem(RAX, 3))
    a.shr_r64_imm(RSI, 2)
    a.mov_r64_mem(RDI, rip("kf_matvec_gus_q8_0"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 128)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.jmp(".gfwd_ffn_done")

    a.label(".gfwd_ffn_sep")
    a.mov_r64_mem(RDI, mem(R13, SLOT_FFN_GATE * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_gate"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_d_ff"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_FFN_GATE))
    a.call("fn_launch_matvec_typed")

    a.mov_r64_mem(RDI, mem(R13, SLOT_FFN_UP * 8))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_up"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("m_d_ff"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_FFN_UP))
    a.call("fn_launch_matvec_typed")

    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_gate"));               a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_up"));                 a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff"));               a.mov_mem_r64(mem(R10, 16), RAX)
    a.lea(RSI, mem(RAX, 255))
    a.shr_r64_imm(RSI, 8)
    a.mov_r64_mem(RDI, rip("kf_swiglu"))
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")
    a.label(".gfwd_ffn_done")

    # 2f. Down projection + Fused residual add & next norm (next layer attn_norm or w_output_norm)
    a.mov_r64_mem(RDI, mem(R13, SLOT_FFN_DOWN * 8))
    a.mov_r64_mem(RSI, rip("d_gate"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(RCX, rip("m_d_ff"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.movzx_r64_mem8(R9, mem(RBP, SLOT_FFN_DOWN))
    a.call("fn_launch_matvec_typed")

    # Pick norm weight: if L + 1 < n_layers -> w_layers[(L+1)*LAYER_SLOTS + SLOT_ATTN_NORM], else w_output_norm
    a.lea(RAX, mem(R12, 1))
    a.cmp_r64_mem(RAX, rip("m_n_layers"))
    a.jae(".gfwd_last_norm")
    a.mov_r64_mem(RCX, mem(R13, (LAYER_SLOTS + SLOT_ATTN_NORM) * 8))
    a.jmp(".gfwd_do_norm")
    a.label(".gfwd_last_norm")
    a.mov_r64_mem(RCX, rip("w_output_norm"))
    a.label(".gfwd_do_norm")

    a.mov_r64_mem(RDI, rip("d_xb"))
    a.mov_r64_mem(RSI, rip("d_x"))
    a.mov_r64_mem(RDX, rip("d_xb2"))
    a.mov_r64_mem(R8, rip("m_d_model"))
    a.call("fn_launch_add_rmsnorm")

    a.inc_r64(R12)
    a.jmp(".gfwd_layer")

    # 3. LM head + GPU argmax (d_xb already holds output_norm(d_x)!)
    a.label(".gfwd_layers_done")
    a.mov_r64_mem(RAX, mem(RSP, 8))
    a.test_r64_r64(RAX, RAX)
    a.jz(".gfwd_ret_zero")

    a.mov_r64_mem(RDI, rip("w_output"))
    a.mov_r64_mem(RSI, rip("d_xb"))
    a.mov_r64_mem(RDX, rip("d_logits"))
    a.mov_r64_mem(RCX, rip("m_d_model"))
    a.mov_r64_mem(R8, rip("tok_count"))
    a.mov_r64_mem(R9, rip("wt_output"))
    a.call("fn_launch_matvec_typed")

    # GPU argmax -> d_next_tok
    a.lea(R10, rip("k_args"))
    a.mov_r64_mem(RAX, rip("d_logits"));         a.mov_mem_r64(mem(R10, 0), RAX)
    a.mov_r64_mem(RAX, rip("d_next_tok"));       a.mov_mem_r64(mem(R10, 8), RAX)
    a.mov_r64_mem(RAX, rip("tok_count"));        a.mov_mem_r64(mem(R10, 16), RAX)
    a.mov_r64_mem(RDI, rip("kf_argmax"))
    a.mov_r32_imm32(RSI, 1)
    a.mov_r32_imm32(RDX, 1)
    a.mov_r32_imm32(RCX, 256)
    a.xor_r32_r32(R8, R8)
    a.lea(R9, rip("k_ptrs"))
    a.call("fn_gpu_launch")

    a.label(".gfwd_ret_zero")
    a.add_r64_imm(RSP, 24)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_forward_token_gpu(rdi=tok_id, rsi=pos, rdx=compute_logits) -> rax (next_tok)
    # Replays captured CUDA Graph (1 launch instead of 227!)
    # =========================================================================
    a.label("fn_forward_token_gpu")
    a.push(RBX)  # RSP%16==0
    a.mov_r64_r64(RBX, RDX)  # save compute_logits

    # Pack [tok_id (u32), pos (u32)] into host_tok_pos and HtoD async
    a.lea(R8, rip("host_tok_pos"))
    a.mov_mem_r32(mem(R8, 0), RDI)
    a.mov_mem_r32(mem(R8, 4), RSI)

    a.mov_r64_mem(RDI, rip("d_tok_pos"))
    a.mov_r64_r64(RSI, R8)
    a.mov_r32_imm32(RDX, 8)
    a.call("fn_gpu_htod_async")

    a.test_r64_r64(RBX, RBX)
    a.jz(".fgpu_prefill")

    # Decode graph: 1 launch + 4B DtoH + stream sync
    a.mov_r64_mem(RDI, rip("cu_graph_decode"))
    a.call("fn_gpu_graph_launch")
    a.lea(RDI, rip("host_next_tok"))
    a.mov_r64_mem(RSI, rip("d_next_tok"))
    a.mov_r32_imm32(RDX, 4)
    a.call("fn_gpu_dtoh_async")
    a.call("fn_gpu_stream_sync")
    a.mov_r32_mem(RAX, rip("host_next_tok"))
    a.pop(RBX)
    a.ret()

    a.label(".fgpu_prefill")
    a.mov_r64_mem(RDI, rip("cu_graph_prefill"))
    a.call("fn_gpu_graph_launch")
    a.xor_r32_r32(RAX, RAX)
    a.pop(RBX)
    a.ret()
