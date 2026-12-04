"""Slice 2: Zero-copy GGUF v3 parser, tensor table, and GPT-2 byte-to-UTF8 decode table."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    mem, rip,
)

# Linux syscall constants
SYS_CLOSE = 3
SYS_FSTAT = 5
SYS_MMAP = 9
SYS_MADVISE = 28
SYS_OPENAT = 257

AT_FDCWD = -100
O_RDONLY = 0
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 2
MAP_ANONYMOUS = 0x20
MADV_HUGEPAGE = 14

# Per-layer tensor slot indices (28 tensors covering Qwen3 dense + Qwen3.5/3.6 hybrid MoE)
SLOT_ATTN_NORM = 0
SLOT_ATTN_Q = 1
SLOT_ATTN_K = 2
SLOT_ATTN_V = 3
SLOT_ATTN_Q_NORM = 4
SLOT_ATTN_K_NORM = 5
SLOT_ATTN_OUTPUT = 6
SLOT_FFN_NORM = 7
SLOT_FFN_GATE = 8
SLOT_FFN_UP = 9
SLOT_FFN_DOWN = 10
SLOT_ATTN_QKV = 11
SLOT_ATTN_GATE = 12
SLOT_SSM_CONV1D = 13
SLOT_SSM_ALPHA = 14
SLOT_SSM_BETA = 15
SLOT_SSM_DT_BIAS = 16
SLOT_SSM_A = 17
SLOT_SSM_NORM = 18
SLOT_SSM_OUT = 19
SLOT_FFN_GATE_INP = 20
SLOT_FFN_GATE_INP_SHEXP = 21
SLOT_FFN_GATE_SHEXP = 22
SLOT_FFN_UP_SHEXP = 23
SLOT_FFN_DOWN_SHEXP = 24
SLOT_FFN_GATE_EXPS = 25
SLOT_FFN_UP_EXPS = 26
SLOT_FFN_DOWN_EXPS = 27
LAYER_SLOTS = 28
MAX_LAYERS = 64

LAYER_SUFFIXES = [
    ("attn_norm.weight", SLOT_ATTN_NORM),
    ("attn_q.weight", SLOT_ATTN_Q),
    ("attn_k.weight", SLOT_ATTN_K),
    ("attn_v.weight", SLOT_ATTN_V),
    ("attn_q_norm.weight", SLOT_ATTN_Q_NORM),
    ("attn_k_norm.weight", SLOT_ATTN_K_NORM),
    ("attn_output.weight", SLOT_ATTN_OUTPUT),
    ("ffn_norm.weight", SLOT_FFN_NORM),
    ("post_attention_norm.weight", SLOT_FFN_NORM),
    ("ffn_gate.weight", SLOT_FFN_GATE),
    ("ffn_up.weight", SLOT_FFN_UP),
    ("ffn_down.weight", SLOT_FFN_DOWN),
    ("attn_qkv.weight", SLOT_ATTN_QKV),
    ("attn_gate.weight", SLOT_ATTN_GATE),
    ("ssm_conv1d.weight", SLOT_SSM_CONV1D),
    ("ssm_alpha.weight", SLOT_SSM_ALPHA),
    ("ssm_beta.weight", SLOT_SSM_BETA),
    ("ssm_dt.bias", SLOT_SSM_DT_BIAS),
    ("ssm_a", SLOT_SSM_A),
    ("ssm_norm.weight", SLOT_SSM_NORM),
    ("ssm_out.weight", SLOT_SSM_OUT),
    ("ffn_gate_inp.weight", SLOT_FFN_GATE_INP),
    ("ffn_gate_inp_shexp.weight", SLOT_FFN_GATE_INP_SHEXP),
    ("ffn_gate_shexp.weight", SLOT_FFN_GATE_SHEXP),
    ("ffn_up_shexp.weight", SLOT_FFN_UP_SHEXP),
    ("ffn_down_shexp.weight", SLOT_FFN_DOWN_SHEXP),
    ("ffn_gate_exps.weight", SLOT_FFN_GATE_EXPS),
    ("ffn_up_exps.weight", SLOT_FFN_UP_EXPS),
    ("ffn_down_exps.weight", SLOT_FFN_DOWN_EXPS),
]

# GGML quantization block sizes (elements/block) and byte sizes (bytes/block) indexed by GGML type 0..31
GGML_BLCK_SIZES = [
    1, 1, 32, 32, 1, 1, 32, 32,       # 0:F32, 1:F16, 2:Q4_0, 3:Q4_1, 6:Q5_0, 7:Q5_1
    32, 32, 256, 256, 256, 256, 256, 256,  # 8:Q8_0, 9:Q8_1, 10:Q2_K..15:Q8_K
    256, 256, 256, 256, 32, 256, 256, 256, # 16..23: IQ2..IQ4_XS (21:IQ3_S, 23:IQ4_XS)
    1, 1, 1, 1, 1, 256, 1, 1,         # 24..31 (30:BF16)
]
GGML_TYPE_SIZES = [
    4, 2, 18, 20, 1, 1, 22, 24,       # 0..7
    34, 36, 84, 110, 144, 176, 210, 292,   # 8..15
    66, 74, 98, 50, 18, 110, 82, 136,      # 16..23 (21:IQ3_S=110B, 23:IQ4_XS=136B)
    1, 2, 4, 8, 8, 56, 2, 1,          # 24..31
]


def build_gpt2_tables():
    """Return (cp_to_byte[324], byte_to_utf8[256*4]) for GPT-2 / Qwen2 BPE."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    # Reverse: unicode codepoint (0..323) -> original byte
    cp_to_byte = bytearray([0] * 324)
    for b, c in zip(bs, cs):
        cp_to_byte[c] = b

    # Forward: original byte (0..255) -> (len, utf8_b0, utf8_b1, 0)
    byte_to_utf8 = bytearray(256 * 4)
    for b, c in zip(bs, cs):
        enc = chr(c).encode("utf-8")
        assert len(enc) <= 2
        byte_to_utf8[b * 4 + 0] = len(enc)
        byte_to_utf8[b * 4 + 1] = enc[0]
        if len(enc) > 1:
            byte_to_utf8[b * 4 + 2] = enc[1]

    return bytes(cp_to_byte), bytes(byte_to_utf8)


def alloc_gguf_state(st):
    """Allocate RW state fields for GGUF metadata, tensor pointers, and tokenizer tables."""
    st.alloc("gguf_base", 8)
    st.alloc("gguf_size", 8)
    st.alloc("gguf_data_base", 8)
    st.alloc("gguf_n_tensors", 8)
    st.alloc("gguf_n_kv", 8)

    # Model hyperparameters
    st.alloc("m_n_layers", 8)
    st.alloc("m_d_model", 8)
    st.alloc("m_d_ff", 8)
    st.alloc("m_n_heads", 8)
    st.alloc("m_n_kv_heads", 8)
    st.alloc("m_head_dim", 8)
    st.alloc("m_rope_base", 8)   # f32 in low 4 bytes
    st.alloc("m_rms_eps", 8)     # f32 in low 4 bytes
    st.alloc("m_eos_id", 8)

    # MoE & hybrid-attention hyperparameters (qwen35moe / qwen3moe)
    st.alloc("m_n_experts", 8)
    st.alloc("m_n_experts_used", 8)
    st.alloc("m_d_ff_exp", 8)
    st.alloc("m_d_ff_shexp", 8)
    st.alloc("m_rope_dim", 8)
    st.alloc("m_full_attn_interval", 8)
    st.alloc("m_ssm_conv_kernel", 8)
    st.alloc("m_ssm_state_size", 8)
    st.alloc("m_ssm_group_count", 8)
    st.alloc("m_ssm_dt_rank", 8)
    st.alloc("m_ssm_inner_size", 8)

    # Tokenizer mmap pointers
    st.alloc("tok_count", 8)
    st.alloc("tok_table_ptr", 8)  # array of {u64 ptr, u64 len}
    st.alloc("merge_count", 8)
    st.alloc("merge_raw_ptr", 8)  # pointer to first merge in mmap
    st.alloc("m_model_name_ptr", 8)
    st.alloc("m_model_name_len", 8)

    # Global tensor pointers & byte sizes
    st.alloc("w_token_embd", 8)
    st.alloc("w_output_norm", 8)
    st.alloc("w_output", 8)
    st.alloc("ws_token_embd", 8)
    st.alloc("ws_output_norm", 8)
    st.alloc("ws_output", 8)

    # Per-layer tensor pointers & byte sizes: [MAX_LAYERS][LAYER_SLOTS] of u64
    st.alloc("w_layers", MAX_LAYERS * LAYER_SLOTS * 8, align=64)
    st.alloc("ws_layers", MAX_LAYERS * LAYER_SLOTS * 8, align=64)

    # Tensor quantization types (GGML type u32 stored as u8: 0=F32, 8=Q8_0, 12=Q4_K, 14=Q6_K, 21=IQ3_S, 23=IQ4_XS)
    st.alloc("wt_token_embd", 8)
    st.alloc("wt_output", 8)
    st.alloc("wt_layers", MAX_LAYERS * LAYER_SLOTS, align=64)


def emit_gguf_and_decode(a: Assembler, ro):
    """Emit mmap helper, GGUF v3 parser, token decoder, and --tokens CSV parser."""

    # Embed GPT-2 byte<->unicode lookup tables in RX rodata
    cp_to_byte, byte_to_utf8 = build_gpt2_tables()
    ro.add_bytes("ro_gpt2_cp_to_byte", cp_to_byte, align=16)
    ro.add_bytes("ro_gpt2_byte_to_utf8", byte_to_utf8, align=16)

    # GGUF scalar type byte sizes (index 0..12)
    gguf_sizes = bytes([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8, 0, 0, 0])
    ro.add_bytes("ro_gguf_type_sizes", gguf_sizes, align=16)

    # GGML quant block sizes & byte sizes (u16[32] each)
    ro.add_bytes("ro_ggml_blck_size", struct.pack("<32H", *GGML_BLCK_SIZES), align=16)
    ro.add_bytes("ro_ggml_type_size", struct.pack("<32H", *GGML_TYPE_SIZES), align=16)

    # --- fn_mmap_anon(rdi=size) -> rax (ptr) ---
    a.label("fn_mmap_anon")
    a.push(R12)
    a.mov_r64_r64(R12, RDI)       # save size
    a.mov_r64_r64(RSI, RDI)       # len
    a.xor_r32_r32(RDI, RDI)       # addr = NULL
    a.mov_r32_imm32(RDX, PROT_READ | PROT_WRITE)
    a.mov_r32_imm32(R10, MAP_PRIVATE | MAP_ANONYMOUS)
    a.mov_r64_imm32(R8, -1)       # fd = -1
    a.xor_r32_r32(R9, R9)         # offset = 0
    a.mov_r32_imm32(RAX, SYS_MMAP)
    a.syscall()
    a.push(RAX)
    # madvise(ptr, size, MADV_HUGEPAGE)
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_r64(RSI, R12)
    a.mov_r32_imm32(RDX, MADV_HUGEPAGE)
    a.mov_r32_imm32(RAX, SYS_MADVISE)
    a.syscall()
    a.pop(RAX)
    a.pop(R12)
    a.ret()

    # --- fn_memeq(rdi=ptr_a, rsi=len_a, rdx=cstr_b, rcx=len_b) -> rax (1 if eq) ---
    a.label("fn_memeq")
    a.cmp_r64_r64(RSI, RCX)
    a.jne(".meq_no")
    a.xor_r32_r32(R8, R8)
    a.label(".meq_loop")
    a.cmp_r64_r64(R8, RSI)
    a.jae(".meq_yes")
    a.movzx_r64_mem8(RAX, mem(RDI, 0, R8, 1))
    a.movzx_r64_mem8(R9, mem(RDX, 0, R8, 1))
    a.cmp_r32_r32(RAX, R9)
    a.jne(".meq_no")
    a.inc_r64(R8)
    a.jmp(".meq_loop")
    a.label(".meq_yes")
    a.mov_r32_imm32(RAX, 1)
    a.ret()
    a.label(".meq_no")
    a.xor_r32_r32(RAX, RAX)
    a.ret()

    # --- fn_gguf_skip_val(rdi=ptr, rsi=type) -> rax (new ptr) ---
    a.label("fn_gguf_skip_val")
    a.cmp_r32_imm(RSI, 8)
    a.je(".gsv_str")
    a.cmp_r32_imm(RSI, 9)
    a.je(".gsv_arr")
    # Scalar: ptr + ro_gguf_type_sizes[type]
    a.lea(RCX, rip("ro_gguf_type_sizes"))
    a.movzx_r64_mem8(RAX, mem(RCX, 0, RSI, 1))
    a.add_r64_r64(RAX, RDI)
    a.ret()

    a.label(".gsv_str")
    a.mov_r64_mem(RAX, mem(RDI))
    a.lea(RAX, mem(RDI, 8, RAX, 1))
    a.ret()

    a.label(".gsv_arr")
    # elem_type = u32 [rdi], count = u64 [rdi+4], data starts at rdi+12
    a.mov_r32_mem(RCX, mem(RDI, 0))   # elem_type
    a.mov_r64_mem(RDX, mem(RDI, 4))   # count
    a.lea(RAX, mem(RDI, 12))          # cursor
    a.cmp_r32_imm(RCX, 8)
    a.je(".gsv_arr_str")
    a.lea(R8, rip("ro_gguf_type_sizes"))
    a.movzx_r64_mem8(R9, mem(R8, 0, RCX, 1))
    a.imul_r64_r64(RDX, R9)
    a.add_r64_r64(RAX, RDX)
    a.ret()

    a.label(".gsv_arr_str")
    a.test_r64_r64(RDX, RDX)
    a.jz(".gsv_arr_done")
    a.mov_r64_mem(R8, mem(RAX))
    a.lea(RAX, mem(RAX, 8, R8, 1))
    a.dec_r64(RDX)
    a.jmp(".gsv_arr_str")
    a.label(".gsv_arr_done")
    a.ret()

    # Register KV key strings in rodata (both qwen3.* and qwen35moe.*)
    kv_u32_keys = [
        ("k_n_layers", "qwen3.block_count", "m_n_layers"),
        ("k_d_model", "qwen3.embedding_length", "m_d_model"),
        ("k_d_ff", "qwen3.feed_forward_length", "m_d_ff"),
        ("k_n_heads", "qwen3.attention.head_count", "m_n_heads"),
        ("k_n_kv_heads", "qwen3.attention.head_count_kv", "m_n_kv_heads"),
        ("k_head_dim", "qwen3.attention.key_length", "m_head_dim"),
        ("k_eos_id", "tokenizer.ggml.eos_token_id", "m_eos_id"),
        # qwen35moe keys
        ("k35_n_layers", "qwen35moe.block_count", "m_n_layers"),
        ("k35_d_model", "qwen35moe.embedding_length", "m_d_model"),
        ("k35_n_heads", "qwen35moe.attention.head_count", "m_n_heads"),
        ("k35_n_kv_heads", "qwen35moe.attention.head_count_kv", "m_n_kv_heads"),
        ("k35_head_dim", "qwen35moe.attention.key_length", "m_head_dim"),
        ("k35_n_exp", "qwen35moe.expert_count", "m_n_experts"),
        ("k35_n_exp_used", "qwen35moe.expert_used_count", "m_n_experts_used"),
        ("k35_d_ff_exp", "qwen35moe.expert_feed_forward_length", "m_d_ff_exp"),
        ("k35_d_ff_shexp", "qwen35moe.expert_shared_feed_forward_length", "m_d_ff_shexp"),
        ("k35_rope_dim", "qwen35moe.rope.dimension_count", "m_rope_dim"),
        ("k35_full_attn", "qwen35moe.full_attention_interval", "m_full_attn_interval"),
        ("k35_ssm_conv", "qwen35moe.ssm.conv_kernel", "m_ssm_conv_kernel"),
        ("k35_ssm_state", "qwen35moe.ssm.state_size", "m_ssm_state_size"),
        ("k35_ssm_grp", "qwen35moe.ssm.group_count", "m_ssm_group_count"),
        ("k35_ssm_dt", "qwen35moe.ssm.time_step_rank", "m_ssm_dt_rank"),
        ("k35_ssm_inner", "qwen35moe.ssm.inner_size", "m_ssm_inner_size"),
    ]
    kv_f32_keys = [
        ("k_rope_base", "qwen3.rope.freq_base", "m_rope_base"),
        ("k_rms_eps", "qwen3.attention.layer_norm_rms_epsilon", "m_rms_eps"),
        ("k35_rope_base", "qwen35moe.rope.freq_base", "m_rope_base"),
        ("k35_rms_eps", "qwen35moe.attention.layer_norm_rms_epsilon", "m_rms_eps"),
    ]
    for lbl, s, _ in kv_u32_keys + kv_f32_keys:
        ro.add_cstr(lbl, s)
    ro.add_cstr("k_tokens", "tokenizer.ggml.tokens")
    ro.add_cstr("k_merges", "tokenizer.ggml.merges")
    ro.add_cstr("k_gen_name", "general.name")

    # Global tensor names
    ro.add_cstr("tn_embd", "token_embd.weight")
    ro.add_cstr("tn_out_norm", "output_norm.weight")
    ro.add_cstr("tn_output", "output.weight")
    for idx_i, (sfx, _slot) in enumerate(LAYER_SUFFIXES):
        ro.add_cstr(f"tsfx_{idx_i}", sfx)

    # --- fn_load_gguf(rdi=path_cstr) -> rax (0 on ok, -1 on err) ---
    a.label("fn_load_gguf")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 192)  # 144B struct stat + scratch ([rsp+144]=off, [rsp+152]=L, [rsp+160]=ttype, [rsp+168]=nbytes)

    # openat(AT_FDCWD, path, O_RDONLY, 0)
    a.mov_r64_r64(RSI, RDI)
    a.mov_r64_imm32(RDI, AT_FDCWD)
    a.xor_r32_r32(RDX, RDX)
    a.xor_r32_r32(R10, R10)
    a.mov_r32_imm32(RAX, SYS_OPENAT)
    a.syscall()
    a.test_r64_r64(RAX, RAX)
    a.js(".gguf_err")
    a.mov_r64_r64(R12, RAX)  # fd

    # fstat(fd, rsp)
    a.mov_r64_r64(RDI, R12)
    a.mov_r64_r64(RSI, RSP)
    a.mov_r32_imm32(RAX, SYS_FSTAT)
    a.syscall()
    a.mov_r64_mem(R13, mem(RSP, 48))  # st_size
    a.mov_mem_r64(rip("gguf_size"), R13)

    # mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0)
    a.xor_r32_r32(RDI, RDI)
    a.mov_r64_r64(RSI, R13)
    a.mov_r32_imm32(RDX, PROT_READ)
    a.mov_r32_imm32(R10, MAP_PRIVATE)
    a.mov_r64_r64(R8, R12)
    a.xor_r32_r32(R9, R9)
    a.mov_r32_imm32(RAX, SYS_MMAP)
    a.syscall()
    a.test_r64_r64(RAX, RAX)
    a.js(".gguf_err")
    a.mov_r64_r64(R14, RAX)  # gguf_base
    a.mov_mem_r64(rip("gguf_base"), R14)

    # madvise(gguf_base, size, MADV_HUGEPAGE)
    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R13)
    a.mov_r32_imm32(RDX, MADV_HUGEPAGE)
    a.mov_r32_imm32(RAX, SYS_MADVISE)
    a.syscall()

    # close(fd)
    a.mov_r64_r64(RDI, R12)
    a.mov_r32_imm32(RAX, SYS_CLOSE)
    a.syscall()

    # Verify magic "GGUF" (0x46554747) and version == 3
    a.cmp_mem32_imm(mem(R14, 0), 0x46554747)
    a.jne(".gguf_err")
    a.cmp_mem32_imm(mem(R14, 4), 3)
    a.jne(".gguf_err")

    a.mov_r64_mem(RAX, mem(R14, 8))   # n_tensors
    a.mov_mem_r64(rip("gguf_n_tensors"), RAX)
    a.mov_r64_mem(R15, mem(R14, 16))  # n_kv (loop counter)
    a.mov_mem_r64(rip("gguf_n_kv"), R15)

    # Cursor RBX = gguf_base + 24
    a.lea(RBX, mem(R14, 24))

    # --- Loop over KV pairs ---
    a.label(".kv_loop")
    a.test_r64_r64(R15, R15)
    a.jz(".kv_done")

    # Read key string: len = [rbx], ptr = rbx+8, val_type = u32 [rbx+8+len], val_ptr = rbx+12+len
    a.mov_r64_mem(R12, mem(RBX))      # key_len
    a.lea(R13, mem(RBX, 8))           # key_ptr
    a.lea(RBX, mem(R13, 0, R12, 1))   # points to val_type
    a.mov_r32_mem(RAX, mem(RBX))      # val_type
    a.mov_mem_r64(mem(RSP, 144), RAX) # save val_type
    a.add_r64_imm(RBX, 4)             # RBX = val_ptr

    # Match u32 keys
    for lbl, s, sym in kv_u32_keys:
        nxt = a.new_label("kv_n")
        a.mov_r64_r64(RDI, R13)
        a.mov_r64_r64(RSI, R12)
        a.lea(RDX, rip(lbl))
        a.mov_r32_imm32(RCX, len(s))
        a.call("fn_memeq")
        a.test_r32_r32(RAX, RAX)
        a.jz(nxt)
        a.mov_r32_mem(RAX, mem(RBX))
        a.mov_mem_r64(rip(sym), RAX)
        a.jmp(".kv_skip")
        a.label(nxt)

    # Match f32 keys
    for lbl, s, sym in kv_f32_keys:
        nxt = a.new_label("kv_f")
        a.mov_r64_r64(RDI, R13)
        a.mov_r64_r64(RSI, R12)
        a.lea(RDX, rip(lbl))
        a.mov_r32_imm32(RCX, len(s))
        a.call("fn_memeq")
        a.test_r32_r32(RAX, RAX)
        a.jz(nxt)
        a.mov_r32_mem(RAX, mem(RBX))
        a.mov_mem_r64(rip(sym), RAX)
        a.jmp(".kv_skip")
        a.label(nxt)

    # Match tokenizer.ggml.tokens
    a.mov_r64_r64(RDI, R13)
    a.mov_r64_r64(RSI, R12)
    a.lea(RDX, rip("k_tokens"))
    a.mov_r32_imm32(RCX, len("tokenizer.ggml.tokens"))
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX)
    a.jz(".kv_chk_merges")

    # Build tok_table: array of {u64 ptr, u64 len} for count tokens
    # RBX points to [u32 elem_type, u64 count, strings...]
    a.mov_r64_mem(R12, mem(RBX, 4))  # tok_count
    a.mov_mem_r64(rip("tok_count"), R12)
    a.mov_r64_r64(RDI, R12)
    a.shl_r64_imm(RDI, 4)            # tok_count * 16
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("tok_table_ptr"), RAX)
    a.mov_r64_r64(R8, RAX)           # dst table cursor
    a.lea(RBX, mem(RBX, 12))         # first string in mmap
    a.xor_r32_r32(R9, R9)            # i = 0
    a.label(".tok_tbl_loop")
    a.cmp_r64_r64(R9, R12)
    a.jae(".kv_next_already_adv")
    a.mov_r64_mem(RCX, mem(RBX))     # str_len
    a.lea(RDX, mem(RBX, 8))          # str_ptr
    a.mov_mem_r64(mem(R8, 0), RDX)
    a.mov_mem_r64(mem(R8, 8), RCX)
    a.add_r64_imm(R8, 16)
    a.lea(RBX, mem(RDX, 0, RCX, 1))
    a.inc_r64(R9)
    a.jmp(".tok_tbl_loop")

    # Match tokenizer.ggml.merges
    a.label(".kv_chk_merges")
    a.mov_r64_r64(RDI, R13)
    a.mov_r64_r64(RSI, R12)
    a.lea(RDX, rip("k_merges"))
    a.mov_r32_imm32(RCX, len("tokenizer.ggml.merges"))
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX)
    a.jz(".kv_chk_gen_name")
    a.mov_r64_mem(RAX, mem(RBX, 4))  # merge_count
    a.mov_mem_r64(rip("merge_count"), RAX)
    a.lea(RAX, mem(RBX, 12))
    a.mov_mem_r64(rip("merge_raw_ptr"), RAX)
    a.jmp(".kv_skip")

    # Match general.name (GGUF string: u64 len + bytes)
    a.label(".kv_chk_gen_name")
    a.mov_r64_r64(RDI, R13)
    a.mov_r64_r64(RSI, R12)
    a.lea(RDX, rip("k_gen_name"))
    a.mov_r32_imm32(RCX, len("general.name"))
    a.call("fn_memeq")
    a.test_r32_r32(RAX, RAX)
    a.jz(".kv_skip")
    a.mov_r64_mem(RAX, mem(RBX, 0))
    a.mov_mem_r64(rip("m_model_name_len"), RAX)
    a.lea(RAX, mem(RBX, 8))
    a.mov_mem_r64(rip("m_model_name_ptr"), RAX)

    # Default: skip value using fn_gguf_skip_val
    a.label(".kv_skip")
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_mem(RSI, mem(RSP, 144))
    a.call("fn_gguf_skip_val")
    a.mov_r64_r64(RBX, RAX)

    a.label(".kv_next_already_adv")
    a.dec_r64(R15)
    a.jmp(".kv_loop")

    # --- Loop over Tensor Infos ---
    a.label(".kv_done")
    # Default m_rope_dim = m_head_dim if unset; m_full_attn_interval = 1 if unset
    a.mov_r64_mem(RAX, rip("m_rope_dim"))
    a.test_r64_r64(RAX, RAX)
    a.jnz(".kv_has_rdim")
    a.mov_r64_mem(RAX, rip("m_head_dim"))
    a.mov_mem_r64(rip("m_rope_dim"), RAX)
    a.label(".kv_has_rdim")
    a.mov_r64_mem(RAX, rip("m_full_attn_interval"))
    a.test_r64_r64(RAX, RAX)
    a.jnz(".kv_has_fai")
    a.mov_r32_imm32(RAX, 1)
    a.mov_mem_r64(rip("m_full_attn_interval"), RAX)
    a.label(".kv_has_fai")

    a.mov_r64_mem(R15, rip("gguf_n_tensors"))

    a.label(".t_loop")
    a.test_r64_r64(R15, R15)
    a.jz(".t_done")

    # name_len = [rbx], name_ptr = rbx+8
    a.mov_r64_mem(R12, mem(RBX))      # name_len
    a.lea(R13, mem(RBX, 8))           # name_ptr
    a.lea(RBX, mem(R13, 0, R12, 1))   # points to n_dims (u32)
    a.mov_r32_mem(RCX, mem(RBX))      # n_dims
    a.add_r64_imm(RBX, 4)

    # Multiply all dims -> RAX = ne_total, advancing RBX past n_dims * u64
    a.mov_r32_imm32(RAX, 1)
    a.label(".t_dim_mul")
    a.test_r32_r32(RCX, RCX)
    a.jz(".t_dim_done")
    a.mov_r64_mem(RDX, mem(RBX))
    a.imul_r64_r64(RAX, RDX)
    a.add_r64_imm(RBX, 8)
    a.dec_r64(RCX)
    a.jmp(".t_dim_mul")
    a.label(".t_dim_done")

    # Now [rbx] = ttype (u32), [rbx+4] = rel_offset (u64)
    a.mov_r32_mem(R8, mem(RBX, 0))    # ttype
    a.mov_mem_r64(mem(RSP, 160), R8)  # save ttype
    # Compute nbytes = (ne_total / blck_size[ttype]) * type_size[ttype]
    a.cmp_r32_imm(R8, 32)
    a.jae(".t_sz_zero")
    a.lea(R9, rip("ro_ggml_blck_size"))
    a.movzx_r64_mem16(R10, mem(R9, 0, R8, 2))
    a.xor_r32_r32(RDX, RDX)
    a.div_r64(R10)                    # rax = ne_total / blck_size
    a.lea(R9, rip("ro_ggml_type_size"))
    a.movzx_r64_mem16(R10, mem(R9, 0, R8, 2))
    a.imul_r64_r64(RAX, R10)          # rax = nbytes
    a.jmp(".t_sz_store")
    a.label(".t_sz_zero")
    a.xor_r32_r32(RAX, RAX)
    a.label(".t_sz_store")
    a.mov_mem_r64(mem(RSP, 168), RAX) # save nbytes

    a.mov_r64_mem(R10, mem(RBX, 4))   # rel_offset (store +1 so offset 0 is non-zero!)
    a.inc_r64(R10)
    a.add_r64_imm(RBX, 12)            # advance to next tensor info

    # Save R10 across fn_memeq calls in [rsp+144]
    a.mov_mem_r64(mem(RSP, 144), R10)

    # Check if name starts with "blk." (0x2e6b6c62) and len > 5
    a.cmp_r64_imm(R12, 6)
    a.jb(".t_chk_globals")
    a.cmp_mem32_imm(mem(R13, 0), 0x2E6B6C62)
    a.jne(".t_chk_globals")

    # Parse layer index L from R13+4 until '.'
    a.lea(RDI, mem(R13, 4))
    a.xor_r32_r32(R8, R8)  # L = 0
    a.label(".t_parse_L")
    a.movzx_r64_mem8(RAX, mem(RDI))
    a.cmp_r32_imm(RAX, ord("."))
    a.je(".t_L_done")
    a.sub_r64_imm(RAX, ord("0"))
    a.imul_r64_r64_imm(R8, R8, 10)
    a.add_r64_r64(R8, RAX)
    a.inc_r64(RDI)
    a.jmp(".t_parse_L")

    a.label(".t_L_done")
    a.inc_r64(RDI)             # RDI = suffix_ptr
    a.mov_r64_r64(R9, R13)
    a.add_r64_r64(R9, R12)
    a.sub_r64_r64(R9, RDI)     # R9 = suffix_len
    a.mov_mem_r64(mem(RSP, 152), R8)  # save L

    # Save suffix_ptr/len in R13/R12
    a.mov_r64_r64(R13, RDI)
    a.mov_r64_r64(R12, R9)

    for idx_i, (sfx, slot) in enumerate(LAYER_SUFFIXES):
        nxt = a.new_label("tsfx_n")
        a.mov_r64_r64(RDI, R13)
        a.mov_r64_r64(RSI, R12)
        a.lea(RDX, rip(f"tsfx_{idx_i}"))
        a.mov_r32_imm32(RCX, len(sfx))
        a.call("fn_memeq")
        a.test_r32_r32(RAX, RAX)
        a.jz(nxt)
        # w_layers[L * LAYER_SLOTS + slot] = rel_offset + 1
        a.mov_r64_mem(RAX, mem(RSP, 152))  # L
        a.imul_r64_r64_imm(RAX, RAX, LAYER_SLOTS)
        a.add_r64_imm(RAX, slot)
        a.lea(RCX, rip("w_layers"))
        a.mov_r64_mem(R10, mem(RSP, 144))
        a.mov_mem_r64(mem(RCX, 0, RAX, 8), R10)
        a.lea(RCX, rip("ws_layers"))
        a.mov_r64_mem(R10, mem(RSP, 168))
        a.mov_mem_r64(mem(RCX, 0, RAX, 8), R10)
        a.lea(RCX, rip("wt_layers"))
        a.mov_r64_mem(R10, mem(RSP, 160))
        a.mov_mem_r8(mem(RCX, 0, RAX, 1), R10)
        a.jmp(".t_next")
        a.label(nxt)
    a.jmp(".t_next")

    # Global tensors
    a.label(".t_chk_globals")
    for lbl, s, sym, ssym, tsym in [
        ("tn_embd", "token_embd.weight", "w_token_embd", "ws_token_embd", "wt_token_embd"),
        ("tn_out_norm", "output_norm.weight", "w_output_norm", "ws_output_norm", None),
        ("tn_output", "output.weight", "w_output", "ws_output", "wt_output"),
    ]:
        nxt = a.new_label("tglob_n")
        a.mov_r64_r64(RDI, R13)
        a.mov_r64_r64(RSI, R12)
        a.lea(RDX, rip(lbl))
        a.mov_r32_imm32(RCX, len(s))
        a.call("fn_memeq")
        a.test_r32_r32(RAX, RAX)
        a.jz(nxt)
        a.mov_r64_mem(R10, mem(RSP, 144))
        a.mov_mem_r64(rip(sym), R10)
        a.mov_r64_mem(R10, mem(RSP, 168))
        a.mov_mem_r64(rip(ssym), R10)
        if tsym is not None:
            a.mov_r64_mem(R10, mem(RSP, 160))
            a.mov_mem_r64(rip(tsym), R10)
        a.jmp(".t_next")
        a.label(nxt)

    a.label(".t_next")
    a.dec_r64(R15)
    a.jmp(".t_loop")

    # --- Compute data_base = gguf_base + align_up(RBX - gguf_base, 32) ---
    a.label(".t_done")
    a.mov_r64_mem(R14, rip("gguf_base"))
    a.sub_r64_r64(RBX, R14)
    a.add_r64_imm(RBX, 31)
    a.and_r64_imm(RBX, -32)
    a.add_r64_r64(RBX, R14)  # RBX = data_base
    a.mov_mem_r64(rip("gguf_data_base"), RBX)

    # Convert stored (rel_offset + 1) entries to absolute pointers: ptr = data_base + (val - 1)
    def fixup_ptr(sym):
        skip = a.new_label("fp_sk")
        a.mov_r64_mem(RAX, rip(sym))
        a.test_r64_r64(RAX, RAX)
        a.jz(skip)
        a.dec_r64(RAX)
        a.add_r64_r64(RAX, RBX)
        a.mov_mem_r64(rip(sym), RAX)
        a.label(skip)

    fixup_ptr("w_token_embd")
    fixup_ptr("w_output_norm")
    fixup_ptr("w_output")

    # Tied embeddings fallback: if w_output == 0, w_output = w_token_embd (and wt_output = wt_token_embd)
    a.mov_r64_mem(RAX, rip("w_output"))
    a.test_r64_r64(RAX, RAX)
    a.jnz(".t_has_out")
    a.mov_r64_mem(RAX, rip("w_token_embd"))
    a.mov_mem_r64(rip("w_output"), RAX)
    a.mov_r64_mem(RAX, rip("wt_token_embd"))
    a.mov_mem_r64(rip("wt_output"), RAX)
    a.label(".t_has_out")

    # Fixup w_layers[0 .. MAX_LAYERS*LAYER_SLOTS-1]
    a.lea(RCX, rip("w_layers"))
    a.mov_r32_imm32(RDX, MAX_LAYERS * LAYER_SLOTS)
    a.label(".t_fix_layers")
    a.mov_r64_mem(RAX, mem(RCX))
    a.test_r64_r64(RAX, RAX)
    a.jz(".t_fix_l_skip")
    a.dec_r64(RAX)
    a.add_r64_r64(RAX, RBX)
    a.mov_mem_r64(mem(RCX), RAX)
    a.label(".t_fix_l_skip")
    a.add_r64_imm(RCX, 8)
    a.dec_r64(RDX)
    a.jnz(".t_fix_layers")

    a.xor_r32_r32(RAX, RAX)  # return 0
    a.add_r64_imm(RSP, 192)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    a.label(".gguf_err")
    a.mov_r64_imm32(RAX, -1)
    a.add_r64_imm(RSP, 192)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # --- fn_decode_token(rdi=tok_id, rsi=out_buf) -> rax (bytes written) ---
    # Looks up tok_table_ptr[tok_id] and unmaps GPT-2 UTF-8 bytes into out_buf.
    a.label("fn_decode_token")
    a.mov_r64_mem(R8, rip("tok_table_ptr"))
    a.shl_r64_imm(RDI, 4)
    a.mov_r64_mem(R9, mem(R8, 0, RDI, 1))    # src_ptr
    a.mov_r64_mem(R10, mem(R8, 8, RDI, 1))   # src_len
    a.lea(R11, rip("ro_gpt2_cp_to_byte"))
    a.xor_r32_r32(RAX, RAX)                  # out_len = 0
    a.xor_r32_r32(RCX, RCX)                  # i = 0

    a.label(".dec_loop")
    a.cmp_r64_r64(RCX, R10)
    a.jae(".dec_done")
    a.movzx_r64_mem8(RDX, mem(R9, 0, RCX, 1))  # b0
    a.test_r32_r32(RDX, RDX)
    a.cmp_r32_imm(RDX, 0x80)
    a.jae(".dec_utf8")
    # ASCII 0x00..0x7F: direct copy
    a.mov_mem_r8(mem(RSI, 0, RAX, 1), RDX)
    a.inc_r64(RAX)
    a.inc_r64(RCX)
    a.jmp(".dec_loop")

    a.label(".dec_utf8")
    # Check 2-byte UTF-8: (b0 & 0xE0) == 0xC0
    a.mov_r64_r64(R8, RDX)
    a.and_r32_imm(R8, 0xE0)
    a.cmp_r32_imm(R8, 0xC0)
    a.jne(".dec_raw_copy")
    # cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
    a.mov_r64_r64(R8, RDX)
    a.and_r32_imm(R8, 0x1F)
    a.shl_r32_imm(R8, 6)
    a.movzx_r64_mem8(RDI, mem(R9, 1, RCX, 1))  # b1
    a.and_r32_imm(RDI, 0x3F)
    a.or_r64_r64(R8, RDI)
    a.cmp_r32_imm(R8, 324)
    a.jae(".dec_raw_copy")
    # Unmap via ro_gpt2_cp_to_byte[cp]
    a.movzx_r64_mem8(R8, mem(R11, 0, R8, 1))
    a.mov_mem_r8(mem(RSI, 0, RAX, 1), R8)
    a.inc_r64(RAX)
    a.add_r64_imm(RCX, 2)
    a.jmp(".dec_loop")

    a.label(".dec_raw_copy")
    a.mov_mem_r8(mem(RSI, 0, RAX, 1), RDX)
    a.inc_r64(RAX)
    a.inc_r64(RCX)
    a.jmp(".dec_loop")

    a.label(".dec_done")
    a.ret()

    # --- fn_parse_tokens_csv(rdi=csv_cstr, rsi=out_u32_arr) -> rax (count) ---
    a.label("fn_parse_tokens_csv")
    a.xor_r32_r32(R8, R8)  # count = 0
    a.label(".ptc_loop")
    a.movzx_r64_mem8(RAX, mem(RDI))
    a.test_r32_r32(RAX, RAX)
    a.jz(".ptc_done")
    a.cmp_r32_imm(RAX, ord(","))
    a.jne(".ptc_num")
    a.inc_r64(RDI)
    a.jmp(".ptc_loop")

    a.label(".ptc_num")
    a.xor_r32_r32(RCX, RCX)  # val = 0
    a.label(".ptc_dig")
    a.movzx_r64_mem8(RDX, mem(RDI))
    a.sub_r64_imm(RDX, ord("0"))
    a.cmp_r64_imm(RDX, 9)
    a.ja(".ptc_store")
    a.imul_r64_r64_imm(RCX, RCX, 10)
    a.add_r64_r64(RCX, RDX)
    a.inc_r64(RDI)
    a.jmp(".ptc_dig")

    a.label(".ptc_store")
    a.mov_mem_r32(mem(RSI, 0, R8, 4), RCX)
    a.inc_r64(R8)
    a.jmp(".ptc_loop")

    a.label(".ptc_done")
    a.mov_r64_r64(RAX, R8)
    a.ret()
