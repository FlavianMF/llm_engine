"""Slice 3b: In-binary open-addressing hash-table BPE encoder with Qwen3 chat framing."""

import struct
from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    mem, rip,
)

HT_BITS = 19
HT_SIZE = 1 << HT_BITS        # 524,288 slots (16 bytes each = 8 MiB)
HT_MASK = HT_SIZE - 1
HT_BYTES = HT_SIZE * 16

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211

# Qwen3 chat framing tokens (enable_thinking=false)
QWEN3_PREFIX = [151644, 872, 198]
QWEN3_SUFFIX = [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]

# Qwen3.5 / Qwen3.6 chat framing tokens (248,320 vocab, enable_thinking=false)
QWEN35_PREFIX = [248045, 846, 198]
QWEN35_SUFFIX = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]


def alloc_bpe_state(st):
    """Allocate RW state pointers for BPE token & merge hash tables and special tokens."""
    st.alloc("tok_ht_ptr", 8)
    st.alloc("merge_ht_ptr", 8)
    st.alloc("tok_im_start", 8)
    st.alloc("tok_im_end", 8)
    st.alloc("tok_endoftext", 8)
    st.alloc("tok_think_open", 8)
    st.alloc("tok_think_close", 8)
    st.alloc("tok_nl", 8)
    st.alloc("tok_nl2", 8)


def emit_bpe_encoder(a: Assembler, ro):
    """Emit FNV-1a hashers, hash-table builders, Qwen2 pre-tokenizer, and BPE encoder."""

    ro.add_bytes("ro_qwen3_prefix", struct.pack(f"<{len(QWEN3_PREFIX)}I", *QWEN3_PREFIX), align=16)
    ro.add_bytes("ro_qwen3_suffix", struct.pack(f"<{len(QWEN3_SUFFIX)}I", *QWEN3_SUFFIX), align=16)
    ro.add_bytes("ro_qwen35_prefix", struct.pack(f"<{len(QWEN35_PREFIX)}I", *QWEN35_PREFIX), align=16)
    ro.add_bytes("ro_qwen35_suffix", struct.pack(f"<{len(QWEN35_SUFFIX)}I", *QWEN35_SUFFIX), align=16)

    # Special token strings for dynamic lookup in fn_bpe_init
    ro.add_cstr("ro_sp_im_start", "<|im_start|>")
    ro.add_cstr("ro_sp_im_end", "<|im_end|>")
    ro.add_cstr("ro_sp_eot", "<|endoftext|>")
    ro.add_cstr("ro_sp_think_o", "<think>")
    ro.add_cstr("ro_sp_think_c", "</think>")
    ro.add_bytes("ro_sp_nl", "Ċ".encode("utf-8"), align=1)
    ro.add_bytes("ro_sp_nl2", "ĊĊ".encode("utf-8"), align=1)

    # =========================================================================
    # fn_fnv1a(rdi=ptr, rsi=len) -> rax (64-bit hash)
    # =========================================================================
    a.label("fn_fnv1a")
    a.mov_r64_imm64(RAX, FNV_OFFSET)
    a.mov_r64_imm64(R8, FNV_PRIME)
    a.xor_r32_r32(RCX, RCX)
    a.label(".fnv_loop")
    a.cmp_r64_r64(RCX, RSI)
    a.jae(".fnv_done")
    a.movzx_r64_mem8(RDX, mem(RDI, 0, RCX, 1))
    a.xor_r64_r64(RAX, RDX)
    a.imul_r64_r64(RAX, R8)
    a.inc_r64(RCX)
    a.jmp(".fnv_loop")
    a.label(".fnv_done")
    a.ret()

    # =========================================================================
    # fn_fnv1a_pair(rdi=p1, rsi=l1, rdx=p2, rcx=l2) -> rax (hash of p1 + " " + p2)
    # =========================================================================
    a.label("fn_fnv1a_pair")
    a.mov_r64_imm64(RAX, FNV_OFFSET)
    a.mov_r64_imm64(R8, FNV_PRIME)
    a.xor_r32_r32(R9, R9)
    a.label(".fnvp_l1")
    a.cmp_r64_r64(R9, RSI)
    a.jae(".fnvp_sp")
    a.movzx_r64_mem8(R10, mem(RDI, 0, R9, 1))
    a.xor_r64_r64(RAX, R10)
    a.imul_r64_r64(RAX, R8)
    a.inc_r64(R9)
    a.jmp(".fnvp_l1")

    a.label(".fnvp_sp")
    a.xor_r64_imm(RAX, 0x20)
    a.imul_r64_r64(RAX, R8)

    a.xor_r32_r32(R9, R9)
    a.label(".fnvp_l2")
    a.cmp_r64_r64(R9, RCX)
    a.jae(".fnvp_done")
    a.movzx_r64_mem8(R10, mem(RDX, 0, R9, 1))
    a.xor_r64_r64(RAX, R10)
    a.imul_r64_r64(RAX, R8)
    a.inc_r64(R9)
    a.jmp(".fnvp_l2")
    a.label(".fnvp_done")
    a.ret()

    # =========================================================================
    # fn_bpe_init(): build tok_ht_ptr and merge_ht_ptr from GGUF mmap
    # =========================================================================
    a.label("fn_bpe_init")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    # 1. Allocate tok_ht (8 MiB)
    a.mov_r32_imm32(RDI, HT_BYTES)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("tok_ht_ptr"), RAX)
    a.mov_r64_r64(R12, RAX)  # ht_base

    # Insert all tokens: tok_table_ptr[i] = {ptr, len}
    a.mov_r64_mem(R13, rip("tok_table_ptr"))
    a.mov_r64_mem(R14, rip("tok_count"))
    a.xor_r32_r32(R15, R15)  # tok_id = 0

    a.label(".bi_tok_loop")
    a.cmp_r64_r64(R15, R14)
    a.jae(".bi_merges")
    a.mov_r64_mem(RDI, mem(R13, 0))   # str_ptr
    a.mov_r64_mem(RSI, mem(R13, 8))   # str_len
    a.test_r64_r64(RSI, RSI)
    a.jz(".bi_tok_next")
    a.call("fn_fnv1a")
    a.and_r64_imm(RAX, HT_MASK)       # slot = hash & HT_MASK

    a.label(".bi_tok_probe")
    a.mov_r64_r64(RCX, RAX)
    a.shl_r64_imm(RCX, 4)
    a.cmp_mem64_imm(mem(R12, 0, RCX, 1), 0)
    a.je(".bi_tok_ins")
    a.inc_r64(RAX)
    a.and_r64_imm(RAX, HT_MASK)
    a.jmp(".bi_tok_probe")

    a.label(".bi_tok_ins")
    a.mov_r64_mem(RDI, mem(R13, 0))
    a.mov_r64_mem(RSI, mem(R13, 8))
    a.mov_mem_r64(mem(R12, 0, RCX, 1), RDI)
    a.mov_mem_r32(mem(R12, 8, RCX, 1), RSI)
    a.mov_mem_r32(mem(R12, 12, RCX, 1), R15)

    a.label(".bi_tok_next")
    a.add_r64_imm(R13, 16)
    a.inc_r64(R15)
    a.jmp(".bi_tok_loop")

    # 2. Allocate merge_ht (8 MiB)
    a.label(".bi_merges")
    a.mov_r32_imm32(RDI, HT_BYTES)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("merge_ht_ptr"), RAX)
    a.mov_r64_r64(R12, RAX)  # ht_base

    a.mov_r64_mem(R13, rip("merge_raw_ptr"))
    a.mov_r64_mem(R14, rip("merge_count"))
    a.xor_r32_r32(R15, R15)  # rank = 0

    a.label(".bi_m_loop")
    a.cmp_r64_r64(R15, R14)
    a.jae(".bi_done")
    a.mov_r64_mem(RSI, mem(R13, 0))   # str_len
    a.lea(RDI, mem(R13, 8))           # str_ptr
    a.mov_r64_r64(RBX, RDI)
    a.call("fn_fnv1a")
    a.and_r64_imm(RAX, HT_MASK)

    a.label(".bi_m_probe")
    a.mov_r64_r64(RCX, RAX)
    a.shl_r64_imm(RCX, 4)
    a.cmp_mem64_imm(mem(R12, 0, RCX, 1), 0)
    a.je(".bi_m_ins")
    a.inc_r64(RAX)
    a.and_r64_imm(RAX, HT_MASK)
    a.jmp(".bi_m_probe")

    a.label(".bi_m_ins")
    a.mov_r64_mem(RSI, mem(R13, 0))
    a.mov_mem_r64(mem(R12, 0, RCX, 1), RBX)
    a.mov_mem_r32(mem(R12, 8, RCX, 1), RSI)
    a.mov_mem_r32(mem(R12, 12, RCX, 1), R15)

    # Advance R13 = str_ptr + str_len
    a.lea(R13, mem(RBX, 0, RSI, 1))
    a.inc_r64(R15)
    a.jmp(".bi_m_loop")

    a.label(".bi_done")
    # Resolve special tokens dynamically via fn_ht_lookup_tok
    sp_specs = [
        ("ro_sp_im_start", len("<|im_start|>"), "tok_im_start"),
        ("ro_sp_im_end", len("<|im_end|>"), "tok_im_end"),
        ("ro_sp_eot", len("<|endoftext|>"), "tok_endoftext"),
        ("ro_sp_think_o", len("<think>"), "tok_think_open"),
        ("ro_sp_think_c", len("</think>"), "tok_think_close"),
        ("ro_sp_nl", len("Ċ".encode("utf-8")), "tok_nl"),
        ("ro_sp_nl2", len("ĊĊ".encode("utf-8")), "tok_nl2"),
    ]
    for sp_lbl, sp_len, sp_sym in sp_specs:
        a.lea(RDI, rip(sp_lbl))
        a.mov_r32_imm32(RSI, sp_len)
        a.call("fn_ht_lookup_tok")
        a.mov_mem_r64(rip(sp_sym), RAX)

    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_ht_lookup_tok(rdi=ptr, rsi=len) -> rax (tok_id, or -1 if not found)
    # =========================================================================
    a.label("fn_ht_lookup_tok")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.mov_r64_r64(R12, RDI)
    a.mov_r64_r64(R13, RSI)
    a.call("fn_fnv1a")
    a.and_r64_imm(RAX, HT_MASK)
    a.mov_r64_mem(RBX, rip("tok_ht_ptr"))

    a.label(".lt_probe")
    a.mov_r64_r64(RCX, RAX)
    a.shl_r64_imm(RCX, 4)
    a.mov_r64_mem(RDX, mem(RBX, 0, RCX, 1))  # entry.ptr
    a.test_r64_r64(RDX, RDX)
    a.jz(".lt_notfound")
    a.mov_r32_mem(R8, mem(RBX, 8, RCX, 1))   # entry.len
    a.cmp_r64_r64(R8, R13)
    a.jne(".lt_next")
    # Compare bytes
    a.xor_r32_r32(R9, R9)
    a.label(".lt_cmp")
    a.cmp_r64_r64(R9, R13)
    a.jae(".lt_found")
    a.movzx_r64_mem8(R10, mem(R12, 0, R9, 1))
    a.movzx_r64_mem8(R11, mem(RDX, 0, R9, 1))
    a.cmp_r32_r32(R10, R11)
    a.jne(".lt_next")
    a.inc_r64(R9)
    a.jmp(".lt_cmp")

    a.label(".lt_found")
    a.mov_r32_mem(RAX, mem(RBX, 12, RCX, 1))
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    a.label(".lt_next")
    a.inc_r64(RAX)
    a.and_r64_imm(RAX, HT_MASK)
    a.jmp(".lt_probe")

    a.label(".lt_notfound")
    a.mov_r64_imm32(RAX, -1)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_ht_lookup_merge(rdi=p1, rsi=l1, rdx=p2, rcx=l2) -> rax (rank, or 0xFFFFFFFF)
    # =========================================================================
    a.label("fn_ht_lookup_merge")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.mov_r64_r64(R12, RDI)  # p1
    a.mov_r64_r64(R13, RSI)  # l1
    a.mov_r64_r64(R14, RDX)  # p2
    a.mov_r64_r64(R15, RCX)  # l2
    a.call("fn_fnv1a_pair")
    a.and_r64_imm(RAX, HT_MASK)
    a.mov_r64_mem(RBX, rip("merge_ht_ptr"))

    # total_len = l1 + 1 + l2 in RDI
    a.lea(RDI, mem(R13, 1, R15, 1))

    a.label(".lm_probe")
    a.mov_r64_r64(RCX, RAX)
    a.shl_r64_imm(RCX, 4)
    a.mov_r64_mem(RDX, mem(RBX, 0, RCX, 1))  # entry.ptr
    a.test_r64_r64(RDX, RDX)
    a.jz(".lm_notfound")
    a.mov_r32_mem(R8, mem(RBX, 8, RCX, 1))   # entry.len
    a.cmp_r64_r64(R8, RDI)
    a.jne(".lm_next")
    # Check separator space at RDX[l1] == 0x20
    a.cmp_mem8_imm(mem(RDX, 0, R13, 1), 0x20)
    a.jne(".lm_next")
    # Compare p1[0..l1-1]
    a.xor_r32_r32(R9, R9)
    a.label(".lm_cmp1")
    a.cmp_r64_r64(R9, R13)
    a.jae(".lm_cmp2_init")
    a.movzx_r64_mem8(R10, mem(R12, 0, R9, 1))
    a.movzx_r64_mem8(R11, mem(RDX, 0, R9, 1))
    a.cmp_r32_r32(R10, R11)
    a.jne(".lm_next")
    a.inc_r64(R9)
    a.jmp(".lm_cmp1")

    # Compare p2[0..l2-1] against RDX[l1+1..]
    a.label(".lm_cmp2_init")
    a.lea(RSI, mem(RDX, 1, R13, 1))
    a.xor_r32_r32(R9, R9)
    a.label(".lm_cmp2")
    a.cmp_r64_r64(R9, R15)
    a.jae(".lm_found")
    a.movzx_r64_mem8(R10, mem(R14, 0, R9, 1))
    a.movzx_r64_mem8(R11, mem(RSI, 0, R9, 1))
    a.cmp_r32_r32(R10, R11)
    a.jne(".lm_next")
    a.inc_r64(R9)
    a.jmp(".lm_cmp2")

    a.label(".lm_found")
    a.mov_r32_mem(RAX, mem(RBX, 12, RCX, 1))
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    a.label(".lm_next")
    a.inc_r64(RAX)
    a.and_r64_imm(RAX, HT_MASK)
    a.jmp(".lm_probe")

    a.label(".lm_notfound")
    a.mov_r32_imm32(RAX, 0xFFFFFFFF)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_bpe_encode_chunk(rdi=chunk_ptr, rsi=chunk_len, rdx=out_u32_ptr) -> rax (n_tokens)
    # Converts raw bytes to GPT-2 UTF-8, runs BPE merges, emits token IDs.
    # Stack frame:
    #   [rsp + 0 .. 1023]    : gpt2_buf (1024 B)
    #   [rsp + 1024 .. 2047] : sym_off[256] (u32)
    #   [rsp + 2048 .. 3071] : sym_len[256] (u32)
    #   [rsp + 3072]         : out_u32_ptr
    #   [rsp + 3080]         : n_syms
    #   [rsp + 3088]         : best_rank
    #   [rsp + 3096]         : best_idx
    # =========================================================================
    a.label("fn_bpe_encode_chunk")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 3120)

    a.mov_mem_r64(mem(RSP, 3072), RDX)  # save out_u32_ptr
    a.lea(R8, rip("ro_gpt2_byte_to_utf8"))
    a.xor_r32_r32(R9, R9)    # byte i = 0
    a.xor_r32_r32(R10, R10)  # gpt2_buf cursor = 0

    # 1. Convert each byte to GPT-2 UTF-8 and initialize symbol table
    a.label(".bc_conv")
    a.cmp_r64_r64(R9, RSI)
    a.jae(".bc_bpe_start")
    a.movzx_r64_mem8(RAX, mem(RDI, 0, R9, 1))
    a.shl_r64_imm(RAX, 2)
    a.movzx_r64_mem8(RCX, mem(R8, 0, RAX, 1))  # enc_len (1 or 2)
    a.mov_mem_r32(mem(RSP, 1024, R9, 4), R10)  # sym_off[i] = cursor
    a.mov_mem_r32(mem(RSP, 2048, R9, 4), RCX)  # sym_len[i] = enc_len
    a.movzx_r64_mem8(RDX, mem(R8, 1, RAX, 1))
    a.mov_mem_r8(mem(RSP, 0, R10, 1), RDX)
    a.inc_r64(R10)
    a.cmp_r32_imm(RCX, 2)
    a.jne(".bc_conv_next")
    a.movzx_r64_mem8(RDX, mem(R8, 2, RAX, 1))
    a.mov_mem_r8(mem(RSP, 0, R10, 1), RDX)
    a.inc_r64(R10)
    a.label(".bc_conv_next")
    a.inc_r64(R9)
    a.jmp(".bc_conv")

    # 2. BPE merge loop
    a.label(".bc_bpe_start")
    a.mov_mem_r64(mem(RSP, 3080), R9)  # n_syms = chunk_len

    a.label(".bc_merge_iter")
    a.mov_r64_mem(R12, mem(RSP, 3080))  # n_syms
    a.cmp_r64_imm(R12, 2)
    a.jb(".bc_emit_toks")

    a.mov_r32_imm32(RAX, 0xFFFFFFFF)
    a.mov_mem_r64(mem(RSP, 3088), RAX)  # best_rank = 0xFFFFFFFF
    a.mov_mem64_imm32(mem(RSP, 3096), -1)  # best_idx = -1

    a.dec_r64(R12)                      # limit = n_syms - 1
    a.xor_r32_r32(R13, R13)             # i = 0
    a.label(".bc_find_best")
    a.cmp_r64_r64(R13, R12)
    a.jae(".bc_do_merge")

    # Lookup pair (sym[i], sym[i+1])
    a.mov_r32_mem(RAX, mem(RSP, 1024, R13, 4))
    a.lea(RDI, mem(RSP, 0, RAX, 1))            # p1
    a.mov_r32_mem(RSI, mem(RSP, 2048, R13, 4)) # l1
    a.mov_r32_mem(RAX, mem(RSP, 1028, R13, 4))
    a.lea(RDX, mem(RSP, 0, RAX, 1))            # p2
    a.mov_r32_mem(RCX, mem(RSP, 2052, R13, 4)) # l2
    a.call("fn_ht_lookup_merge")

    a.cmp_r64_mem(RAX, mem(RSP, 3088))
    a.jae(".bc_find_next")
    a.mov_mem_r64(mem(RSP, 3088), RAX)
    a.mov_mem_r64(mem(RSP, 3096), R13)

    a.label(".bc_find_next")
    a.inc_r64(R13)
    a.jmp(".bc_find_best")

    a.label(".bc_do_merge")
    a.mov_r64_mem(R13, mem(RSP, 3096))  # best_idx
    a.test_r64_r64(R13, R13)
    a.js(".bc_emit_toks")

    # Merge best_idx and best_idx + 1: sym_len[best_idx] += sym_len[best_idx + 1]
    a.mov_r32_mem(RAX, mem(RSP, 2048, R13, 4))
    a.mov_r32_mem(RCX, mem(RSP, 2052, R13, 4))
    a.add_r32_r32(RAX, RCX)
    a.mov_mem_r32(mem(RSP, 2048, R13, 4), RAX)

    # Shift sym_off and sym_len left from best_idx+1 .. n_syms-2
    a.mov_r64_mem(R12, mem(RSP, 3080))
    a.dec_r64(R12)
    a.mov_mem_r64(mem(RSP, 3080), R12)  # n_syms -= 1
    a.inc_r64(R13)                      # j = best_idx + 1
    a.label(".bc_shift")
    a.cmp_r64_r64(R13, R12)
    a.jae(".bc_merge_iter")
    a.mov_r32_mem(RAX, mem(RSP, 1028, R13, 4))
    a.mov_mem_r32(mem(RSP, 1024, R13, 4), RAX)
    a.mov_r32_mem(RAX, mem(RSP, 2052, R13, 4))
    a.mov_mem_r32(mem(RSP, 2048, R13, 4), RAX)
    a.inc_r64(R13)
    a.jmp(".bc_shift")

    # 3. Look up each final symbol in tok_ht and write to out_u32_ptr
    a.label(".bc_emit_toks")
    a.mov_r64_mem(R12, mem(RSP, 3080))  # n_syms
    a.mov_r64_mem(R14, mem(RSP, 3072))  # out_u32_ptr
    a.xor_r32_r32(R13, R13)             # i = 0
    a.label(".bc_emit_loop")
    a.cmp_r64_r64(R13, R12)
    a.jae(".bc_done")
    a.mov_r32_mem(RAX, mem(RSP, 1024, R13, 4))
    a.lea(RDI, mem(RSP, 0, RAX, 1))
    a.mov_r32_mem(RSI, mem(RSP, 2048, R13, 4))
    a.call("fn_ht_lookup_tok")
    a.mov_mem_r32(mem(R14, 0, R13, 4), RAX)
    a.inc_r64(R13)
    a.jmp(".bc_emit_loop")

    a.label(".bc_done")
    a.mov_r64_r64(RAX, R12)  # return n_tokens
    a.add_r64_imm(RSP, 3120)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # Helper: fn_is_letter(rdi=byte) -> rax (1 if A-Z, a-z, or >= 0x80)
    # =========================================================================
    a.label("fn_is_letter")
    a.cmp_r32_imm(RDI, 0x80)
    a.jae(".il_yes")
    a.mov_r64_r64(RAX, RDI)
    a.or_r64_imm(RAX, 0x20)  # lowercase
    a.sub_r64_imm(RAX, ord("a"))
    a.cmp_r64_imm(RAX, 25)
    a.jbe(".il_yes")
    a.xor_r32_r32(RAX, RAX)
    a.ret()
    a.label(".il_yes")
    a.mov_r32_imm32(RAX, 1)
    a.ret()

    # =========================================================================
    # Helper: fn_is_digit(rdi=byte) -> rax (1 if '0'..'9')
    # =========================================================================
    a.label("fn_is_digit")
    a.mov_r64_r64(RAX, RDI)
    a.sub_r64_imm(RAX, ord("0"))
    a.cmp_r64_imm(RAX, 9)
    a.jbe(".id_yes")
    a.xor_r32_r32(RAX, RAX)
    a.ret()
    a.label(".id_yes")
    a.mov_r32_imm32(RAX, 1)
    a.ret()

    # =========================================================================
    # fn_encode_prompt(rdi=prompt_cstr, rsi=out_u32_buf) -> rax (total_tokens)
    # Wraps prompt in Qwen3 chat template (enable_thinking=false) and runs Qwen2 BPE.
    # =========================================================================
    a.label("fn_encode_prompt")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    a.mov_r64_r64(R12, RDI)  # p = prompt_cstr
    a.mov_r64_r64(R13, RSI)  # out_buf
    a.xor_r32_r32(R14, R14)  # total_tokens = 0

    # 1. Emit Qwen3 / Qwen3.5 chat prefix (select by tok_count > 200000)
    a.lea(R8, rip("ro_qwen3_prefix"))
    a.cmp_mem64_imm(rip("tok_count"), 200000)
    a.jbe(".ep_pfx_q3")
    a.lea(R8, rip("ro_qwen35_prefix"))
    a.label(".ep_pfx_q3")
    for i in range(len(QWEN3_PREFIX)):
        a.mov_r32_mem(RAX, mem(R8, i * 4))
        a.mov_mem_r32(mem(R13, 0, R14, 4), RAX)
        a.inc_r64(R14)

    # 2. Pre-tokenize loop over R12 (null-terminated)
    a.label(".ep_loop")
    a.movzx_r64_mem8(RBX, mem(R12, 0))
    a.test_r32_r32(RBX, RBX)
    a.jz(".ep_suffix")

    a.mov_r64_r64(R15, R12)  # chunk_start = p

    # Case A: digit (single digit per chunk in Qwen2!)
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_is_digit")
    a.test_r32_r32(RAX, RAX)
    a.jz(".ep_chk_letter")
    a.inc_r64(R12)
    a.jmp(".ep_emit_chunk")

    # Case B: letter -> consume all consecutive letters
    a.label(".ep_chk_letter")
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jz(".ep_chk_pfx_letter")
    a.label(".ep_eat_letters")
    a.inc_r64(R12)
    a.movzx_r64_mem8(RDI, mem(R12, 0))
    a.test_r32_r32(RDI, RDI)
    a.jz(".ep_emit_chunk")
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ep_eat_letters")
    a.jmp(".ep_emit_chunk")

    # Case C: non-newline prefix followed by letter (e.g. " word", "(RAM")
    a.label(".ep_chk_pfx_letter")
    a.cmp_r32_imm(RBX, ord("\n"))
    a.je(".ep_newline")
    a.cmp_r32_imm(RBX, ord("\r"))
    a.je(".ep_newline")
    a.movzx_r64_mem8(RDI, mem(R12, 1))
    a.test_r32_r32(RDI, RDI)
    a.jz(".ep_chk_punct")
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ep_eat_letters")  # advances past prefix + all following letters!

    # Case D: optional space + 1+ punctuation/symbols
    a.label(".ep_chk_punct")
    a.cmp_r32_imm(RBX, ord(" "))
    a.je(".ep_space")
    a.cmp_r32_imm(RBX, ord("\t"))
    a.je(".ep_space")
    # Punctuation: eat consecutive non-space, non-newline, non-letter, non-digit
    a.label(".ep_eat_punct")
    a.inc_r64(R12)
    a.movzx_r64_mem8(RDI, mem(R12, 0))
    a.test_r32_r32(RDI, RDI)
    a.jz(".ep_emit_chunk")
    a.cmp_r32_imm(RDI, ord(" "))
    a.je(".ep_emit_chunk")
    a.cmp_r32_imm(RDI, ord("\t"))
    a.je(".ep_emit_chunk")
    a.cmp_r32_imm(RDI, ord("\n"))
    a.je(".ep_emit_chunk")
    a.cmp_r32_imm(RDI, ord("\r"))
    a.je(".ep_emit_chunk")
    a.mov_r64_r64(RBP, RDI)
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ep_emit_chunk")
    a.mov_r64_r64(RDI, RBP)
    a.call("fn_is_digit")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ep_emit_chunk")
    a.jmp(".ep_eat_punct")

    # Case E: space (if followed by punct, attach space to punct; else emit space)
    a.label(".ep_space")
    a.cmp_r32_imm(RBX, ord(" "))
    a.jne(".ep_single_ws")
    a.movzx_r64_mem8(RDI, mem(R12, 1))
    a.test_r32_r32(RDI, RDI)
    a.jz(".ep_single_ws")
    a.cmp_r32_imm(RDI, ord(" "))
    a.je(".ep_single_ws")
    a.cmp_r32_imm(RDI, ord("\n"))
    a.je(".ep_single_ws")
    a.cmp_r32_imm(RDI, ord("\r"))
    a.je(".ep_single_ws")
    a.mov_r64_r64(RBP, RDI)
    a.call("fn_is_digit")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".ep_single_ws")
    # Next byte is punctuation: advance past space and eat punct!
    a.inc_r64(R12)
    a.jmp(".ep_eat_punct")

    a.label(".ep_single_ws")
    a.inc_r64(R12)
    a.jmp(".ep_emit_chunk")

    # Case F: newlines (\r / \n)
    a.label(".ep_newline")
    a.inc_r64(R12)
    a.movzx_r64_mem8(RAX, mem(R12, 0))
    a.cmp_r32_imm(RAX, ord("\n"))
    a.je(".ep_newline")
    a.cmp_r32_imm(RAX, ord("\r"))
    a.je(".ep_newline")

    # Encode chunk [R15, R12) via BPE
    a.label(".ep_emit_chunk")
    a.mov_r64_r64(RDI, R15)
    a.mov_r64_r64(RSI, R12)
    a.sub_r64_r64(RSI, R15)  # chunk_len
    a.lea(RDX, mem(R13, 0, R14, 4))
    a.call("fn_bpe_encode_chunk")
    a.add_r64_r64(R14, RAX)
    a.jmp(".ep_loop")

    # 3. Emit Qwen3 / Qwen3.5 chat suffix
    a.label(".ep_suffix")
    a.lea(R8, rip("ro_qwen3_suffix"))
    a.cmp_mem64_imm(rip("tok_count"), 200000)
    a.jbe(".ep_sfx_q3")
    a.lea(R8, rip("ro_qwen35_suffix"))
    a.label(".ep_sfx_q3")
    for i in range(len(QWEN3_SUFFIX)):
        a.mov_r32_mem(RAX, mem(R8, i * 4))
        a.mov_mem_r32(mem(R13, 0, R14, 4), RAX)
        a.inc_r64(R14)

    a.mov_r64_r64(RAX, R14)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()

    # =========================================================================
    # fn_bpe_encode_raw(rdi=ptr, rsi=len, rdx=out_u32_buf, rcx=max_tokens) -> rax (n_tokens)
    # Encodes [ptr, ptr+len) with Qwen2 pre-tokenizer + BPE, NO chat framing.
    # Clamps chunks to <= 200 bytes to stay within fn_bpe_encode_chunk's 256-sym stack.
    # Stops cleanly if total_tokens >= max_tokens (returns max_tokens + 1 on overflow).
    # =========================================================================
    a.label("fn_bpe_encode_raw")
    a.push(RBX)
    a.push(RBP)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)
    a.sub_r64_imm(RSP, 24)  # [rsp+0]=end_ptr, [rsp+8]=max_tokens, RSP%16==0

    a.mov_r64_r64(R12, RDI)          # p = ptr
    a.lea(RAX, mem(RDI, 0, RSI, 1))  # end = ptr + len
    a.mov_mem_r64(mem(RSP, 0), RAX)
    a.mov_mem_r64(mem(RSP, 8), RCX)  # max_tokens
    a.mov_r64_r64(R13, RDX)          # out_buf
    a.xor_r32_r32(R14, R14)          # total_tokens = 0

    a.label(".er_loop")
    a.cmp_r64_mem(R12, mem(RSP, 0))
    a.jae(".er_done")
    a.cmp_r64_mem(R14, mem(RSP, 8))
    a.jae(".er_overflow")

    a.movzx_r64_mem8(RBX, mem(R12, 0))
    a.mov_r64_r64(R15, R12)  # chunk_start = p

    # Case A: digit (single digit per chunk)
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_is_digit")
    a.test_r32_r32(RAX, RAX)
    a.jz(".er_chk_letter")
    a.inc_r64(R12)
    a.jmp(".er_emit_chunk")

    # Case B: letter -> consecutive letters (max 200 bytes)
    a.label(".er_chk_letter")
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jz(".er_chk_pfx_letter")
    a.label(".er_eat_letters")
    a.inc_r64(R12)
    a.cmp_r64_mem(R12, mem(RSP, 0))
    a.jae(".er_emit_chunk")
    a.mov_r64_r64(RAX, R12)
    a.sub_r64_r64(RAX, R15)
    a.cmp_r64_imm(RAX, 200)
    a.jae(".er_emit_chunk")
    a.movzx_r64_mem8(RDI, mem(R12, 0))
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".er_eat_letters")
    a.jmp(".er_emit_chunk")

    # Case C: non-newline prefix followed by letter
    a.label(".er_chk_pfx_letter")
    a.cmp_r32_imm(RBX, ord("\n"))
    a.je(".er_newline")
    a.cmp_r32_imm(RBX, ord("\r"))
    a.je(".er_newline")
    a.lea(RAX, mem(R12, 1))
    a.cmp_r64_mem(RAX, mem(RSP, 0))
    a.jae(".er_chk_punct")
    a.movzx_r64_mem8(RDI, mem(R12, 1))
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".er_eat_letters")

    # Case D: punctuation / symbols
    a.label(".er_chk_punct")
    a.cmp_r32_imm(RBX, ord(" "))
    a.je(".er_space")
    a.cmp_r32_imm(RBX, ord("\t"))
    a.je(".er_space")
    a.label(".er_eat_punct")
    a.inc_r64(R12)
    a.cmp_r64_mem(R12, mem(RSP, 0))
    a.jae(".er_emit_chunk")
    a.mov_r64_r64(RAX, R12)
    a.sub_r64_r64(RAX, R15)
    a.cmp_r64_imm(RAX, 200)
    a.jae(".er_emit_chunk")
    a.movzx_r64_mem8(RDI, mem(R12, 0))
    a.cmp_r32_imm(RDI, ord(" "))
    a.je(".er_emit_chunk")
    a.cmp_r32_imm(RDI, ord("\t"))
    a.je(".er_emit_chunk")
    a.cmp_r32_imm(RDI, ord("\n"))
    a.je(".er_emit_chunk")
    a.cmp_r32_imm(RDI, ord("\r"))
    a.je(".er_emit_chunk")
    a.mov_r64_r64(RBP, RDI)
    a.call("fn_is_letter")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".er_emit_chunk")
    a.mov_r64_r64(RDI, RBP)
    a.call("fn_is_digit")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".er_emit_chunk")
    a.jmp(".er_eat_punct")

    # Case E: space
    a.label(".er_space")
    a.cmp_r32_imm(RBX, ord(" "))
    a.jne(".er_single_ws")
    a.lea(RAX, mem(R12, 1))
    a.cmp_r64_mem(RAX, mem(RSP, 0))
    a.jae(".er_single_ws")
    a.movzx_r64_mem8(RDI, mem(R12, 1))
    a.cmp_r32_imm(RDI, ord(" "))
    a.je(".er_single_ws")
    a.cmp_r32_imm(RDI, ord("\n"))
    a.je(".er_single_ws")
    a.cmp_r32_imm(RDI, ord("\r"))
    a.je(".er_single_ws")
    a.call("fn_is_digit")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".er_single_ws")
    a.inc_r64(R12)
    a.jmp(".er_eat_punct")

    a.label(".er_single_ws")
    a.inc_r64(R12)
    a.jmp(".er_emit_chunk")

    # Case F: newlines
    a.label(".er_newline")
    a.inc_r64(R12)
    a.cmp_r64_mem(R12, mem(RSP, 0))
    a.jae(".er_emit_chunk")
    a.mov_r64_r64(RAX, R12)
    a.sub_r64_r64(RAX, R15)
    a.cmp_r64_imm(RAX, 200)
    a.jae(".er_emit_chunk")
    a.movzx_r64_mem8(RAX, mem(R12, 0))
    a.cmp_r32_imm(RAX, ord("\n"))
    a.je(".er_newline")
    a.cmp_r32_imm(RAX, ord("\r"))
    a.je(".er_newline")

    a.label(".er_emit_chunk")
    # Ensure room for up to (R12 - R15) tokens in out_buf
    a.mov_r64_r64(RSI, R12)
    a.sub_r64_r64(RSI, R15)
    a.lea(RAX, mem(R14, 0, RSI, 1))
    a.cmp_r64_mem(RAX, mem(RSP, 8))
    a.ja(".er_overflow")
    a.mov_r64_r64(RDI, R15)
    a.lea(RDX, mem(R13, 0, R14, 4))
    a.call("fn_bpe_encode_chunk")
    a.add_r64_r64(R14, RAX)
    a.jmp(".er_loop")

    a.label(".er_overflow")
    a.mov_r64_mem(RAX, mem(RSP, 8))
    a.inc_r64(RAX)
    a.jmp(".er_ret")

    a.label(".er_done")
    a.mov_r64_r64(RAX, R14)
    a.label(".er_ret")
    a.add_r64_imm(RSP, 24)
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBP)
    a.pop(RBX)
    a.ret()
