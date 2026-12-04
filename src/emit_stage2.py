#!/usr/bin/env python3
"""Zero-dependency Python stdlib byte-emitter for Stage 2A Raw Machine Code LLM Engine (RTX 5050 GPU).

Emits a W^X dynamic ELF64 binary (build/engine_gpu) and reproducible hex dump (build/engine_gpu.hex)
linked directly against libcuda.so.1 via R_X86_64_GLOB_DAT (zero libc.so.6, zero DT_VERNEED).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    mem, rip,
)
from elf64 import (
    BASE_VADDR, PAGE_SIZE, DynamicLayout, align_up, write_elf_and_hex,
)
from emit_stage1 import StateLayout, RoData, emit_syscalls_and_utils, emit_cli_parser
from gguf_emit import alloc_gguf_state, emit_gguf_and_decode
from bpe_emit import alloc_bpe_state, emit_bpe_encoder
from cuda_emit import CUDA_SYMS, alloc_cuda_state, emit_cuda_helpers
from gpu_runtime_emit import alloc_gpu_runtime_state, emit_gpu_runtime
from hybrid_runtime_emit import (
    alloc_hybrid_state, emit_hybrid_planner_and_init, emit_hybrid_forward_pass,
)
from moe_cpu_emit import alloc_moe_cpu_state, emit_moe_cpu_kernels
from threads_emit import alloc_thread_state, emit_thread_pool
from ptx_kernels import PTX_QWEN3_Q8_0
from ptx_moe_kernels import PTX_QWEN35_MOE


def emit_gpu_metrics(a: Assembler, ro: RoData):
    """Emit fn_print_metrics_gpu() printing dynamic vram_used_mib."""
    ro.add_cstr("str_gm_pt", "METRICS prompt_tokens=")
    ro.add_cstr("str_gm_gt", " gen_tokens=")
    ro.add_cstr("str_gm_pp", " pp_ms=")
    ro.add_cstr("str_gm_tg", " tg_ms=")
    ro.add_cstr("str_gm_vr", " vram_used_mib=")
    ro.add_cstr("str_gm_rss", " peak_rss_mib=")

    a.label("fn_print_metrics_gpu")
    a.push(RBX)
    a.push(R12)
    a.sub_r64_imm(RSP, 264)
    a.mov_r64_r64(RBX, RSP)
    a.mov_r64_r64(RDI, RBX)

    a.lea(RSI, rip("str_gm_pt"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_prompt_tokens"))
    a.call("fn_append_u64")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_gm_gt"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_gen_tokens"))
    a.call("fn_append_u64")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_gm_pp"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_pp_ns"))
    a.call("fn_append_ms")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_gm_tg"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_tg_ns"))
    a.call("fn_append_ms")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_gm_vr"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_vram_used_mib"))
    a.call("fn_append_u64")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_gm_rss"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(R12, RAX)
    a.call("fn_peak_rss_mib")
    a.mov_r64_r64(RDI, R12)
    a.mov_r64_r64(RSI, RAX)
    a.call("fn_append_u64")

    a.mov_mem8_imm8(mem(RAX), ord("\n"))
    a.inc_r64(RAX)

    a.mov_r64_r64(RDX, RAX)
    a.sub_r64_r64(RDX, RBX)
    a.mov_r32_imm32(RDI, 2)
    a.mov_r64_r64(RSI, RBX)
    a.call("sys_write")

    a.add_r64_imm(RSP, 264)
    a.pop(R12)
    a.pop(RBX)
    a.ret()


def build_stage2(out_bin="build/engine_gpu", out_hex="build/engine_gpu.hex"):
    """Build Stage 2A VRAM-resident GPU engine (W^X dynamic ELF64 + PTX ISA 9.0)."""
    dyn = DynamicLayout(["libcuda.so.1"], CUDA_SYMS, base_vaddr=BASE_VADDR)
    a = Assembler(base_vaddr=dyn.rx_code_vaddr)
    ro = RoData()
    st = StateLayout()
    st.offset = dyn.bss_start_off  # Reserve .dynamic + GOT at start of RW segment

    # CLI & metrics state
    st.alloc("cfg_model_path", 8)
    st.alloc("cfg_prompt", 8)
    st.alloc("cfg_tokens_str", 8)
    st.alloc("cfg_max_tokens", 8)
    st.alloc("cfg_threads", 8)
    st.alloc("cfg_ctx", 8)
    st.alloc("cfg_greedy", 8)
    st.alloc("cfg_temp", 8)
    st.alloc("cfg_top_p", 8)
    st.alloc("cfg_seed", 8)
    st.alloc("cfg_chat", 8)
    st.alloc("chat_line_buf", 8)
    st.alloc("chat_pos", 8)

    st.alloc("st_prompt_tokens", 8)
    st.alloc("st_gen_tokens", 8)
    st.alloc("st_pp_ns", 8)
    st.alloc("st_tg_ns", 8)

    alloc_gguf_state(st)
    alloc_bpe_state(st)
    alloc_cuda_state(st)
    alloc_gpu_runtime_state(st)
    st.alloc("prompt_tok_buf", 8)
    st.alloc("prompt_tok_cnt", 8)

    # Entry point: _start (RSP % 16 == 0)
    a.label("_start")
    a.mov_r64_mem(RDI, mem(RSP, 0))  # argc
    a.lea(RSI, mem(RSP, 8))          # argv
    a.and_r64_imm(RSP, -16)          # keep 16-byte alignment
    a.call("fn_parse_cli")

    # Load GGUF metadata + mmap weights
    a.mov_r64_mem(RDI, rip("cfg_model_path"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".fail_exit")
    a.call("fn_load_gguf")
    a.test_r64_r64(RAX, RAX)
    a.js(".fail_exit")

    # Init CUDA, enforce VRAM guard, load PTX ISA 9.0 module, upload weights + KV cache + RoPE
    a.call("fn_gpu_init_runtime")

    # Allocate prompt token buffer (64 KiB = up to 16384 u32 tokens)
    a.mov_r32_imm32(RDI, 65536)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("prompt_tok_buf"), RAX)

    # Parse --tokens if provided; otherwise initialize BPE and encode -p
    a.mov_r64_mem(RDI, rip("cfg_tokens_str"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".use_bpe_prompt")
    a.mov_r64_mem(RSI, rip("prompt_tok_buf"))
    a.call("fn_parse_tokens_csv")
    a.jmp(".prompt_ready")

    a.label(".use_bpe_prompt")
    a.mov_r64_mem(RDI, rip("cfg_prompt"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".fail_exit")
    a.call("fn_bpe_init")
    a.mov_r64_mem(RDI, rip("cfg_prompt"))
    a.mov_r64_mem(RSI, rip("prompt_tok_buf"))
    a.call("fn_encode_prompt")

    a.label(".prompt_ready")
    a.mov_mem_r64(rip("prompt_tok_cnt"), RAX)
    a.mov_mem_r64(rip("st_prompt_tokens"), RAX)

    # --- Prefill loop: tokens 0 .. prompt_cnt - 1 ---
    a.call("fn_now_ns")
    a.mov_r64_r64(R15, RAX)  # t_pp_start

    a.mov_r64_mem(R12, rip("prompt_tok_cnt"))  # n_prompt
    a.xor_r32_r32(R13, R13)                    # pos = 0
    a.xor_r32_r32(R14, R14)                    # next_tok = 0

    a.label(".pp_loop")
    a.cmp_r64_r64(R13, R12)
    a.jae(".pp_done")
    a.mov_r64_mem(RAX, rip("prompt_tok_buf"))
    a.mov_r32_mem(RDI, mem(RAX, 0, R13, 4))    # tok_id
    a.mov_r64_r64(RSI, R13)                    # pos
    a.lea(RCX, mem(R13, 1))
    a.xor_r32_r32(RDX, RDX)
    a.cmp_r64_r64(RCX, R12)
    a.jne(".pp_no_logits")
    a.mov_r32_imm32(RDX, 1)
    a.label(".pp_no_logits")
    a.call("fn_forward_token_gpu")
    a.mov_r64_r64(R14, RAX)
    a.inc_r64(R13)
    a.jmp(".pp_loop")

    a.label(".pp_done")
    a.call("fn_now_ns")
    a.sub_r64_r64(RAX, R15)
    a.mov_mem_r64(rip("st_pp_ns"), RAX)

    # --- Decode loop: generate up to cfg_max_tokens ---
    a.call("fn_now_ns")
    a.mov_r64_r64(R15, RAX)  # t_tg_start
    a.xor_r32_r32(RBX, RBX)  # gen_count = 0
    a.sub_r64_imm(RSP, 512)  # decode scratch buffer (16B aligned)

    a.label(".tg_loop")
    a.cmp_r64_mem(RBX, rip("cfg_max_tokens"))
    a.jae(".tg_done")
    a.cmp_r64_mem(R14, rip("m_eos_id"))
    a.je(".tg_done")

    # Decode R14 -> stdout
    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, RSP)
    a.call("fn_decode_token")
    a.mov_r64_r64(RDX, RAX)
    a.mov_r32_imm32(RDI, 1)
    a.mov_r64_r64(RSI, RSP)
    a.call("sys_write")

    a.inc_r64(RBX)
    a.cmp_r64_mem(RBX, rip("cfg_max_tokens"))
    a.jae(".tg_done")

    # Forward generated token R14 at pos R13
    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R13)
    a.mov_r32_imm32(RDX, 1)
    a.call("fn_forward_token_gpu")
    a.mov_r64_r64(R14, RAX)
    a.inc_r64(R13)
    a.jmp(".tg_loop")

    a.label(".tg_done")
    a.add_r64_imm(RSP, 512)
    a.mov_mem_r64(rip("st_gen_tokens"), RBX)
    a.call("fn_now_ns")
    a.sub_r64_r64(RAX, R15)
    a.mov_mem_r64(rip("st_tg_ns"), RAX)

    a.call("fn_print_metrics_gpu")

    a.mov_r64_mem(RDI, rip("cu_ctx"))
    a.call_mem(rip("got_cuCtxDestroy_v2"))

    a.xor_r32_r32(RDI, RDI)
    a.call("sys_exit_group")

    a.label(".fail_exit")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # Helper functions
    emit_syscalls_and_utils(a, ro)
    emit_gpu_metrics(a, ro)
    emit_cli_parser(a, ro, extra_flags=True)
    emit_gguf_and_decode(a, ro)
    emit_bpe_encoder(a, ro)
    emit_cuda_helpers(a, ro)
    emit_gpu_runtime(a, ro)

    ro.emit_into(a)

    rx_filesz = dyn.rx_code_off + len(a.buf)
    rw_file_off = align_up(rx_filesz, PAGE_SIZE)
    rw_vaddr = BASE_VADDR + rw_file_off

    for sym, got_off in dyn.got_offsets.items():
        a.define_extern(f"got_{sym}", rw_vaddr + got_off)
    for name, off in st.symbols.items():
        a.define_extern(name, rw_vaddr + off)
    a.resolve()

    elf_bytes, _ = dyn.build_elf64(
        bytes(a.buf),
        entry_offset=a.labels["_start"],
        rw_memsz=st.size,
    )
    write_elf_and_hex(elf_bytes, out_bin, out_hex)
    print(f"Emitted {out_bin} ({len(elf_bytes)} bytes, RX={len(a.buf)} B, RW_memsz={st.size} B) and {out_hex}")


def build_stage2_hybrid(out_bin="build/engine_hybrid", out_hex="build/engine_hybrid.hex", profile=False):
    """Build Stage 2B Hybrid Split MoE engine (W^X dynamic ELF64 + PTX ISA 9.0 + AVX2 pool)."""
    dyn = DynamicLayout(["libcuda.so.1"], CUDA_SYMS, base_vaddr=BASE_VADDR)
    a = Assembler(base_vaddr=dyn.rx_code_vaddr)
    ro = RoData()
    st = StateLayout()
    st.offset = dyn.bss_start_off

    # CLI & metrics state
    st.alloc("cfg_model_path", 8)
    st.alloc("cfg_prompt", 8)
    st.alloc("cfg_tokens_str", 8)
    st.alloc("cfg_max_tokens", 8)
    st.alloc("cfg_threads", 8)
    st.alloc("cfg_ctx", 8)
    st.alloc("cfg_greedy", 8)
    st.alloc("cfg_temp", 8)
    st.alloc("cfg_top_p", 8)
    st.alloc("cfg_seed", 8)
    st.alloc("cfg_chat", 8)
    st.alloc("chat_line_buf", 8)
    st.alloc("chat_pos", 8)

    st.alloc("st_prompt_tokens", 8)
    st.alloc("st_gen_tokens", 8)
    st.alloc("st_pp_ns", 8)
    st.alloc("st_tg_ns", 8)

    alloc_gguf_state(st)
    alloc_bpe_state(st)
    alloc_cuda_state(st)
    alloc_gpu_runtime_state(st)
    alloc_hybrid_state(st)
    alloc_moe_cpu_state(st)
    alloc_thread_state(st)
    st.alloc("prompt_tok_buf", 8)
    st.alloc("prompt_tok_cnt", 8)

    # Entry point: _start (RSP % 16 == 0)
    a.label("_start")
    a.mov_r64_mem(RDI, mem(RSP, 0))
    a.lea(RSI, mem(RSP, 8))
    a.and_r64_imm(RSP, -16)
    a.call("fn_parse_cli")

    a.mov_r64_mem(RDI, rip("cfg_model_path"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".h_fail_exit")
    a.call("fn_load_gguf")
    a.test_r64_r64(RAX, RAX)
    a.js(".h_fail_exit")

    a.call("fn_hybrid_init_runtime")

    # If -n 0, print placement plan summary and exit cleanly
    a.cmp_mem64_imm(rip("cfg_max_tokens"), 0)
    a.jne(".h_run_inf")
    a.call("fn_print_hybrid_plan")
    a.call("fn_print_metrics_gpu")
    if profile:
        a.call("fn_print_hybrid_profile")
    a.mov_r64_mem(RDI, rip("cu_ctx"))
    a.call_mem(rip("got_cuCtxDestroy_v2"))
    a.xor_r32_r32(RDI, RDI)
    a.call("sys_exit_group")

    a.label(".h_run_inf")
    # Spawn Stage 1 persistent AVX2 CPU worker pool for DDR5 cold experts
    a.call("fn_pool_init")

    # Allocate prompt token buffer (64 KiB = up to 16384 u32 tokens) & chat line buffer (16 KiB)
    a.mov_r32_imm32(RDI, 65536)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("prompt_tok_buf"), RAX)
    a.mov_r32_imm32(RDI, 16384)
    a.call("fn_mmap_anon")
    a.mov_mem_r64(rip("chat_line_buf"), RAX)
    a.mov_mem64_imm32(rip("chat_pos"), 0)

    # Parse --tokens if provided; otherwise initialize BPE (and enter --chat loop if requested)
    a.mov_r64_mem(RDI, rip("cfg_tokens_str"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".h_use_bpe")
    a.mov_r64_mem(RSI, rip("prompt_tok_buf"))
    a.call("fn_parse_tokens_csv")
    a.jmp(".h_prompt_ready")

    a.label(".h_use_bpe")
    a.call("fn_bpe_init")

    a.label(".h_chat_turn")
    a.mov_r64_mem(RDI, rip("cfg_prompt"))
    a.test_r64_r64(RDI, RDI)
    a.jnz(".h_encode_turn")

    a.cmp_mem64_imm(rip("cfg_chat"), 0)
    a.je(".h_fail_exit")

    # Print "\n> " and read line from stdin (fd=0)
    ro.add_cstr("str_chat_prompt", "\n> ")
    ro.add_cstr("str_chat_exit", "/exit")
    ro.add_cstr("str_chat_quit", "/quit")
    a.mov_r32_imm32(RDI, 1)
    a.lea(RSI, rip("str_chat_prompt"))
    a.mov_r32_imm32(RDX, 3)
    a.call("sys_write")

    a.mov_r64_mem(R12, rip("chat_line_buf"))
    a.xor_r32_r32(R13, R13)  # len = 0
    a.label(".h_read_ch")
    a.cmp_r64_imm(R13, 16380)
    a.jae(".h_read_eol")
    a.xor_r32_r32(RDI, RDI)
    a.lea(RSI, mem(R12, 0, R13, 1))
    a.mov_r32_imm32(RDX, 1)
    a.call("sys_read")
    a.cmp_r64_imm(RAX, 0)
    a.jle(".h_read_eof")
    a.movzx_r64_mem8(RAX, mem(R12, 0, R13, 1))
    a.cmp_r32_imm(RAX, ord("\n"))
    a.je(".h_read_eol")
    a.cmp_r32_imm(RAX, ord("\r"))
    a.je(".h_read_ch")
    a.inc_r64(R13)
    a.jmp(".h_read_ch")

    a.label(".h_read_eof")
    a.test_r64_r64(R13, R13)
    a.jz(".h_chat_exit")

    a.label(".h_read_eol")
    a.mov_mem8_imm8(mem(R12, 0, R13, 1), 0)
    a.test_r64_r64(R13, R13)
    a.jz(".h_chat_turn")

    a.mov_r64_r64(RDI, R12)
    a.lea(RSI, rip("str_chat_exit"))
    a.call("fn_streq")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".h_chat_exit")
    a.mov_r64_r64(RDI, R12)
    a.lea(RSI, rip("str_chat_quit"))
    a.call("fn_streq")
    a.test_r32_r32(RAX, RAX)
    a.jnz(".h_chat_exit")
    a.mov_r64_r64(RDI, R12)

    a.label(".h_encode_turn")
    a.mov_mem64_imm32(rip("cfg_prompt"), 0)  # consume -p on turn 0 only
    a.mov_r64_mem(RSI, rip("prompt_tok_buf"))
    a.cmp_mem64_imm(rip("chat_pos"), 0)
    a.je(".h_enc_go")
    # Turn > 0: prepend '\n' token (198) after previous <|im_end|>
    a.mov_mem32_imm32(mem(RSI, 0), 198)
    a.add_r64_imm(RSI, 4)
    a.label(".h_enc_go")
    a.call("fn_encode_prompt")
    a.cmp_mem64_imm(rip("chat_pos"), 0)
    a.je(".h_prompt_ready")
    a.inc_r64(RAX)

    a.label(".h_prompt_ready")
    a.mov_mem_r64(rip("prompt_tok_cnt"), RAX)
    a.mov_mem_r64(rip("st_prompt_tokens"), RAX)

    # --- Prefill loop (Slice 3: batched expert-grouped prefill in chunks of <= 64) ---
    a.call("fn_now_ns")
    a.mov_r64_r64(R15, RAX)
    a.mov_r64_mem(R12, rip("prompt_tok_cnt"))
    a.mov_r64_mem(R13, rip("chat_pos"))
    a.lea(R12, mem(R12, 0, R13, 1))  # end_pos = chat_pos + prompt_tok_cnt
    a.xor_r32_r32(R14, R14)  # next_tok = 0

    a.cmp_mem64_imm(rip("prompt_tok_cnt"), 1)
    a.ja(".h_pp_batch_loop")

    # Single-token prompt fast path
    a.label(".h_pp_loop")
    a.cmp_r64_r64(R13, R12)
    a.jae(".h_pp_done")
    a.mov_r64_mem(RAX, rip("prompt_tok_buf"))
    a.mov_r32_mem(RDI, mem(RAX, 0))
    a.mov_r64_r64(RSI, R13)
    a.mov_r32_imm32(RDX, 1)
    a.call("fn_forward_token_hybrid")
    a.mov_r64_r64(R14, RAX)
    a.inc_r64(R13)
    a.jmp(".h_pp_done")

    # Multi-token batched expert-grouped prefill (chunks of up to 64 tokens)
    a.label(".h_pp_batch_loop")
    a.cmp_r64_r64(R13, R12)
    a.jae(".h_pp_done")
    a.mov_r64_r64(RDX, R12)
    a.sub_r64_r64(RDX, R13)  # rem = end_pos - pos
    a.cmp_r64_imm(RDX, 64)
    a.jbe(".h_pp_chunk_ok")
    a.mov_r32_imm32(RDX, 64)
    a.label(".h_pp_chunk_ok")
    a.lea(RAX, mem(R13, 0, RDX, 1))  # next_pos = pos + chunk
    a.xor_r32_r32(RCX, RCX)          # compute_logits = 0
    a.cmp_r64_r64(RAX, R12)
    a.jb(".h_pp_chunk_go")
    a.mov_r32_imm32(RCX, 1)          # last chunk -> compute_logits = 1
    a.label(".h_pp_chunk_go")
    a.push(RAX)                      # save next_pos
    a.sub_r64_imm(RSP, 8)            # keep RSP%16==0
    a.mov_r64_r64(RDI, R13)
    a.mov_r64_mem(RAX, rip("chat_pos"))
    a.sub_r64_r64(RDI, RAX)
    a.shl_r64_imm(RDI, 2)
    a.add_r64_mem(RDI, rip("prompt_tok_buf"))  # tok_buf + (pos - chat_pos) * 4
    a.mov_r64_r64(RSI, R13)          # start_pos
    a.call("fn_prefill_batch_hybrid")
    a.add_r64_imm(RSP, 8)
    a.pop(R13)                       # pos = next_pos
    a.mov_r64_r64(R14, RAX)
    a.jmp(".h_pp_batch_loop")

    a.label(".h_pp_done")
    a.call("fn_now_ns")
    a.sub_r64_r64(RAX, R15)
    a.mov_mem_r64(rip("st_pp_ns"), RAX)

    # --- Decode loop ---
    if profile:
        for psym in [
            "prof_gpu_prefix_ns", "prof_gpu_pre_moe_ns", "prof_cpu_gu_ns",
            "prof_cpu_dn_iq4_ns", "prof_cpu_dn_q6k_ns", "prof_gpu_tail_ns",
        ]:
            a.mov_mem64_imm32(rip(psym), 0)
    a.call("fn_now_ns")
    a.mov_r64_r64(R15, RAX)
    a.xor_r32_r32(RBX, RBX)  # gen_count = 0
    a.sub_r64_imm(RSP, 512)

    a.label(".h_tg_loop")
    a.cmp_r64_mem(RBX, rip("cfg_max_tokens"))
    a.jae(".h_tg_done")
    a.cmp_r64_mem(R14, rip("m_eos_id"))
    a.je(".h_tg_done")

    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, RSP)
    a.call("fn_decode_token")
    a.mov_r64_r64(RDX, RAX)
    a.mov_r32_imm32(RDI, 1)
    a.mov_r64_r64(RSI, RSP)
    a.call("sys_write")

    a.inc_r64(RBX)
    a.cmp_r64_mem(RBX, rip("cfg_max_tokens"))
    a.jae(".h_tg_done")

    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R13)
    a.mov_r32_imm32(RDX, 1)
    a.call("fn_forward_token_hybrid")
    a.mov_r64_r64(R14, RAX)
    a.inc_r64(R13)
    a.jmp(".h_tg_loop")

    a.label(".h_tg_done")
    a.add_r64_imm(RSP, 512)
    a.mov_mem_r64(rip("st_gen_tokens"), RBX)
    a.call("fn_now_ns")
    a.sub_r64_r64(RAX, R15)
    a.mov_mem_r64(rip("st_tg_ns"), RAX)

    # Record allocated VRAM MiB in st_vram_used_mib (accurate even under WDDM)
    a.mov_r64_mem(RAX, rip("vram_alloc_bytes"))
    a.shr_r64_imm(RAX, 20)
    a.mov_mem_r64(rip("st_vram_used_mib"), RAX)
    a.call("fn_print_metrics_gpu")
    if profile:
        a.call("fn_print_hybrid_profile")

    a.cmp_mem64_imm(rip("cfg_chat"), 0)
    a.je(".h_chat_exit")
    # If EOS was reached, feed EOS into KV/GDN state before next user turn
    a.cmp_r64_mem(R14, rip("m_eos_id"))
    a.jne(".h_chat_save_pos")
    a.mov_r64_r64(RDI, R14)
    a.mov_r64_r64(RSI, R13)
    a.xor_r32_r32(RDX, RDX)
    a.call("fn_forward_token_hybrid")
    a.inc_r64(R13)
    a.label(".h_chat_save_pos")
    a.mov_mem_r64(rip("chat_pos"), R13)
    a.jmp(".h_chat_turn")

    a.label(".h_chat_exit")
    a.mov_r64_mem(RDI, rip("cu_ctx"))
    a.call_mem(rip("got_cuCtxDestroy_v2"))
    a.xor_r32_r32(RDI, RDI)
    a.call("sys_exit_group")

    a.label(".h_fail_exit")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # Helper functions
    emit_syscalls_and_utils(a, ro)
    emit_gpu_metrics(a, ro)
    emit_cli_parser(a, ro, extra_flags=True)
    emit_gguf_and_decode(a, ro)
    emit_bpe_encoder(a, ro)
    emit_cuda_helpers(a, ro)
    emit_moe_cpu_kernels(a, ro)
    emit_thread_pool(a, moe_only=True)

    base_kernels = [
        ("hkn_embed_q8_0", "embed_q8_0", "kf_embed_q8_0"),
        ("hkn_rmsnorm", "rmsnorm_f32", "kf_rmsnorm"),
        ("hkn_add_rmsnorm", "add_rmsnorm_f32", "kf_add_rmsnorm"),
        ("hkn_matvec_q8_0", "matvec_q8_0", "kf_matvec_q8_0"),
        ("hkn_matvec_q6_k", "matvec_q6_k", "kf_matvec_q6_k"),
        ("hkn_matvec_gus_q8_0", "matvec_gate_up_swiglu_q8_0", "kf_matvec_gus_q8_0"),
        ("hkn_swiglu", "swiglu_f32", "kf_swiglu"),
        ("hkn_argmax", "argmax_f32", "kf_argmax"),
        # Stage 2B MoE + GDN + Gated-Q kernels
        ("hkn_split_qg", "split_qg_qknorm_rope_kv", "kf_split_qg_rope_kv"),
        ("hkn_gqa256", "gqa_attention_fp16_hd256_gated", "kf_gqa_attn_hd256_gated"),
        ("hkn_gdn_conv", "gdn_conv1d_silu", "kf_gdn_conv1d_silu"),
        ("hkn_gdn_l2", "gdn_qk_l2norm", "kf_gdn_qk_l2norm"),
        ("hkn_gdn_gb", "gdn_gate_beta", "kf_gdn_gate_beta"),
        ("hkn_gdn_rec", "gdn_recurrence", "kf_gdn_recurrence"),
        ("hkn_gdn_ng", "gdn_norm_gated", "kf_gdn_norm_gated"),
        ("hkn_router", "moe_router_topk", "kf_moe_router_topk"),
        ("hkn_shexp_add", "shexp_gate_add", "kf_shexp_gate_add"),
        ("hkn_iq3s_gus", "moe_exp_gus_iq3_s", "kf_moe_exp_gus_iq3_s"),
        ("hkn_iq4xs_dn", "moe_exp_down_iq4_xs", "kf_moe_exp_down_iq4_xs"),
        ("hkn_q6k_dn", "moe_exp_down_q6_k", "kf_moe_exp_down_q6_k"),
    ]
    emit_hybrid_planner_and_init(a, ro, PTX_QWEN3_Q8_0 + "\n" + PTX_QWEN35_MOE, base_kernels)
    emit_hybrid_forward_pass(a, profile=profile)

    ro.emit_into(a)

    rx_filesz = dyn.rx_code_off + len(a.buf)
    rw_file_off = align_up(rx_filesz, PAGE_SIZE)
    rw_vaddr = BASE_VADDR + rw_file_off

    for sym, got_off in dyn.got_offsets.items():
        a.define_extern(f"got_{sym}", rw_vaddr + got_off)
    for name, off in st.symbols.items():
        a.define_extern(name, rw_vaddr + off)
    a.resolve()

    elf_bytes, _ = dyn.build_elf64(
        bytes(a.buf),
        entry_offset=a.labels["_start"],
        rw_memsz=st.size,
    )
    write_elf_and_hex(elf_bytes, out_bin, out_hex)
    print(f"Emitted {out_bin} ({len(elf_bytes)} bytes, RX={len(a.buf)} B, RW_memsz={st.size} B) and {out_hex}")


if __name__ == "__main__":
    if "--tier" in sys.argv and "hybrid" in sys.argv:
        build_stage2_hybrid(profile="--profile" in sys.argv)
    else:
        build_stage2()
