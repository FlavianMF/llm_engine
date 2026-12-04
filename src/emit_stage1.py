#!/usr/bin/env python3
"""Zero-dependency Python stdlib byte-emitter for Stage 1 Raw Machine Code LLM Engine.

Emits a static W^X ELF64 binary (build/engine) and reproducible hex dump (build/engine.hex).
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1, XMM2, XMM3,
    mem, rip,
)
from elf64 import (
    BASE_VADDR, ELF_EHDR_SIZE, ELF_PHDR_SIZE, PAGE_SIZE,
    align_up, build_static_elf64, write_elf_and_hex,
)
from gguf_emit import (
    alloc_gguf_state, emit_gguf_and_decode,
    SLOT_ATTN_Q_NORM, SLOT_ATTN_K_NORM, SLOT_FFN_DOWN, LAYER_SLOTS,
)
from kernels_emit import alloc_runtime_state, emit_math_and_kernels
from bpe_emit import alloc_bpe_state, emit_bpe_encoder
from threads_emit import alloc_thread_state, emit_thread_pool

# Linux x86-64 syscall numbers
SYS_READ = 0
SYS_WRITE = 1
SYS_CLOSE = 3
SYS_FSTAT = 5
SYS_MMAP = 9
SYS_MUNMAP = 11
SYS_MADVISE = 28
SYS_CLONE = 56
SYS_GETRUSAGE = 98
SYS_FUTEX = 202
SYS_SCHED_SETAFFINITY = 203
SYS_CLOCK_GETTIME = 228
SYS_EXIT_GROUP = 231
SYS_OPENAT = 257

CLOCK_MONOTONIC = 1
RUSAGE_SELF = 0


class StateLayout:
    """Allocates named fields in the RW PT_LOAD segment (zero-initialized BSS)."""

    def __init__(self):
        self.offset = 0
        self.symbols = {}

    def alloc(self, name: str, size: int, align: int = 8) -> int:
        self.offset = align_up(self.offset, align)
        off = self.offset
        self.symbols[name] = off
        self.offset += size
        return off

    @property
    def size(self) -> int:
        return align_up(self.offset, PAGE_SIZE)


class RoData:
    """Collects read-only strings/constants to emit at the end of the RX segment."""

    def __init__(self):
        self.items = []  # (label, bytes, align)
        self._seen = set()

    def add_cstr(self, label: str, text: str):
        if label in self._seen:
            return label
        self._seen.add(label)
        self.items.append((label, text.encode("utf-8") + b"\x00", 1))
        return label

    def add_bytes(self, label: str, data: bytes, align: int = 16):
        if label in self._seen:
            return label
        self._seen.add(label)
        self.items.append((label, data, align))
        return label

    def emit_into(self, a: Assembler):
        a.align(16, pad_byte=0x00)
        for label, data, align in self.items:
            if align > 1:
                a.align(align, pad_byte=0x00)
            a.label(label)
            a.emit_bytes(data)


def emit_syscalls_and_utils(a: Assembler, ro: RoData):
    """Emit basic syscall wrappers, string/integer helpers, and METRICS printer."""

    # --- sys_read(rdi=fd, rsi=buf, rdx=len) -> rax ---
    a.label("sys_read")
    a.mov_r32_imm32(RAX, SYS_READ)
    a.syscall()
    a.ret()

    # --- sys_write(rdi=fd, rsi=buf, rdx=len) -> rax ---
    a.label("sys_write")
    a.mov_r32_imm32(RAX, SYS_WRITE)
    a.syscall()
    a.ret()

    # --- sys_exit_group(rdi=code) ---
    a.label("sys_exit_group")
    a.mov_r32_imm32(RAX, SYS_EXIT_GROUP)
    a.syscall()
    a.ud2()

    # --- fn_now_ns() -> rax (CLOCK_MONOTONIC nanoseconds) ---
    a.label("fn_now_ns")
    a.sub_r64_imm(RSP, 24)  # 16B timespec + 8B alignment
    a.mov_r32_imm32(RDI, CLOCK_MONOTONIC)
    a.mov_r64_r64(RSI, RSP)
    a.mov_r32_imm32(RAX, SYS_CLOCK_GETTIME)
    a.syscall()
    a.mov_r64_mem(RAX, mem(RSP, 0))          # tv_sec
    a.imul_r64_r64_imm(RAX, RAX, 1000000000)
    a.add_r64_mem(RAX, mem(RSP, 8))          # + tv_nsec
    a.add_r64_imm(RSP, 24)
    a.ret()

    # --- fn_peak_rss_mib() -> rax ---
    a.label("fn_peak_rss_mib")
    a.sub_r64_imm(RSP, 152)  # 144B struct rusage + 8B
    a.mov_r32_imm32(RDI, RUSAGE_SELF)
    a.mov_r64_r64(RSI, RSP)
    a.mov_r32_imm32(RAX, SYS_GETRUSAGE)
    a.syscall()
    a.mov_r64_mem(RAX, mem(RSP, 32))  # ru_maxrss (KiB)
    a.shr_r64_imm(RAX, 10)            # MiB
    a.add_r64_imm(RSP, 152)
    a.ret()

    # --- fn_strlen(rdi=s) -> rax ---
    a.label("fn_strlen")
    a.xor_r32_r32(RAX, RAX)
    a.label(".strlen_loop")
    a.cmp_mem8_imm(mem(RDI, 0, RAX, 1), 0)
    a.je(".strlen_done")
    a.inc_r64(RAX)
    a.jmp(".strlen_loop")
    a.label(".strlen_done")
    a.ret()

    # --- fn_streq(rdi=a, rsi=b) -> rax (1 if equal, 0 otherwise) ---
    a.label("fn_streq")
    a.xor_r32_r32(RCX, RCX)
    a.label(".streq_loop")
    a.movzx_r64_mem8(RAX, mem(RDI, 0, RCX, 1))
    a.movzx_r64_mem8(RDX, mem(RSI, 0, RCX, 1))
    a.cmp_r32_r32(RAX, RDX)
    a.jne(".streq_ne")
    a.test_r32_r32(RAX, RAX)
    a.jz(".streq_eq")
    a.inc_r64(RCX)
    a.jmp(".streq_loop")
    a.label(".streq_eq")
    a.mov_r32_imm32(RAX, 1)
    a.ret()
    a.label(".streq_ne")
    a.xor_r32_r32(RAX, RAX)
    a.ret()

    # --- fn_parse_u64(rdi=s) -> rax ---
    a.label("fn_parse_u64")
    a.xor_r32_r32(RAX, RAX)
    a.label(".pu64_loop")
    a.movzx_r64_mem8(RCX, mem(RDI))
    a.sub_r64_imm(RCX, ord("0"))
    a.cmp_r64_imm(RCX, 9)
    a.ja(".pu64_done")
    a.imul_r64_r64_imm(RAX, RAX, 10)
    a.add_r64_r64(RAX, RCX)
    a.inc_r64(RDI)
    a.jmp(".pu64_loop")
    a.label(".pu64_done")
    a.ret()

    # --- fn_parse_f32(rdi=s) -> eax (IEEE-754 f32 bits) ---
    ro.add_bytes("ro_f32_ten", struct.pack("<f", 10.0), align=4)
    a.label("fn_parse_f32")
    a.vxorps_x(XMM0, XMM0, XMM0)          # val = 0.0
    a.vmovss_x_m(XMM2, rip("ro_f32_ten"))
    a.label(".pf32_int")
    a.movzx_r64_mem8(RCX, mem(RDI))
    a.cmp_r32_imm(RCX, ord("."))
    a.je(".pf32_dot")
    a.sub_r32_imm(RCX, ord("0"))
    a.cmp_r32_imm(RCX, 9)
    a.ja(".pf32_done")
    a.vmulss(XMM0, XMM0, XMM2)
    a.vcvtsi2ss_r32(XMM1, XMM1, RCX)
    a.vaddss(XMM0, XMM0, XMM1)
    a.inc_r64(RDI)
    a.jmp(".pf32_int")
    a.label(".pf32_dot")
    a.inc_r64(RDI)
    a.vmovss_x_m(XMM3, rip("ro_f32_ten"))
    a.label(".pf32_frac")
    a.movzx_r64_mem8(RCX, mem(RDI))
    a.sub_r32_imm(RCX, ord("0"))
    a.cmp_r32_imm(RCX, 9)
    a.ja(".pf32_done")
    a.vcvtsi2ss_r32(XMM1, XMM1, RCX)
    a.vdivss(XMM1, XMM1, XMM3)
    a.vaddss(XMM0, XMM0, XMM1)
    a.vmulss(XMM3, XMM3, XMM2)
    a.inc_r64(RDI)
    a.jmp(".pf32_frac")
    a.label(".pf32_done")
    a.vmovd_r32_x(RAX, XMM0)
    a.ret()

    # --- fn_append_cstr(rdi=dst, rsi=cstr) -> rax (new dst) ---
    a.label("fn_append_cstr")
    a.mov_r64_r64(RAX, RDI)
    a.label(".ac_loop")
    a.movzx_r64_mem8(RCX, mem(RSI))
    a.test_r32_r32(RCX, RCX)
    a.jz(".ac_done")
    a.mov_mem_r8(mem(RAX), RCX)
    a.inc_r64(RAX)
    a.inc_r64(RSI)
    a.jmp(".ac_loop")
    a.label(".ac_done")
    a.ret()

    # --- fn_append_u64(rdi=dst, rsi=val) -> rax (new dst) ---
    a.label("fn_append_u64")
    a.push(RBX)
    a.sub_r64_imm(RSP, 32)  # temp digit buffer
    a.mov_r64_r64(RBX, RDI) # dst
    a.mov_r64_r64(RAX, RSI) # val
    a.xor_r32_r32(R8, R8)   # digit count
    a.mov_r32_imm32(R9, 10)
    a.test_r64_r64(RAX, RAX)
    a.jnz(".au64_div")
    a.mov_mem8_imm8(mem(RBX), ord("0"))
    a.inc_r64(RBX)
    a.jmp(".au64_done")
    a.label(".au64_div")
    a.test_r64_r64(RAX, RAX)
    a.jz(".au64_rev")
    a.xor_r32_r32(RDX, RDX)
    a.div_r64(R9)
    a.add_r64_imm(RDX, ord("0"))
    a.mov_mem_r8(mem(RSP, 0, R8, 1), RDX)
    a.inc_r64(R8)
    a.jmp(".au64_div")
    a.label(".au64_rev")
    a.dec_r64(R8)
    a.movzx_r64_mem8(RCX, mem(RSP, 0, R8, 1))
    a.mov_mem_r8(mem(RBX), RCX)
    a.inc_r64(RBX)
    a.test_r64_r64(R8, R8)
    a.jnz(".au64_rev")
    a.label(".au64_done")
    a.mov_r64_r64(RAX, RBX)
    a.add_r64_imm(RSP, 32)
    a.pop(RBX)
    a.ret()

    # --- fn_append_ms(rdi=dst, rsi=ns) -> rax (writes "<ms>.<tenth>") ---
    a.label("fn_append_ms")
    a.push(RBX)
    a.push(R12)
    a.mov_r64_r64(RBX, RDI)
    a.mov_r64_r64(RAX, RSI)
    a.xor_r32_r32(RDX, RDX)
    a.mov_r32_imm32(RCX, 100000)  # 0.1 ms in ns
    a.div_r64(RCX)                # rax = total_tenths
    a.xor_r32_r32(RDX, RDX)
    a.mov_r32_imm32(RCX, 10)
    a.div_r64(RCX)                # rax = whole_ms, rdx = frac_tenth
    a.mov_r64_r64(R12, RDX)
    a.mov_r64_r64(RDI, RBX)
    a.mov_r64_r64(RSI, RAX)
    a.call("fn_append_u64")
    a.mov_mem8_imm8(mem(RAX), ord("."))
    a.inc_r64(RAX)
    a.add_r64_imm(R12, ord("0"))
    a.mov_mem_r8(mem(RAX), R12)
    a.inc_r64(RAX)
    a.pop(R12)
    a.pop(RBX)
    a.ret()

    # --- fn_print_metrics() ---
    ro.add_cstr("str_m_pt", "METRICS prompt_tokens=")
    ro.add_cstr("str_m_gt", " gen_tokens=")
    ro.add_cstr("str_m_pp", " pp_ms=")
    ro.add_cstr("str_m_tg", " tg_ms=")
    ro.add_cstr("str_m_vram", " vram_used_mib=0 peak_rss_mib=")

    a.label("fn_print_metrics")
    a.push(RBX)
    a.push(R12)
    a.sub_r64_imm(RSP, 264)  # 256B line buffer + alignment
    a.mov_r64_r64(RBX, RSP)  # start of buffer
    a.mov_r64_r64(RDI, RBX)

    a.lea(RSI, rip("str_m_pt"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_prompt_tokens"))
    a.call("fn_append_u64")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_m_gt"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_gen_tokens"))
    a.call("fn_append_u64")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_m_pp"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_pp_ns"))
    a.call("fn_append_ms")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_m_tg"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(RDI, RAX)
    a.mov_r64_mem(RSI, rip("st_tg_ns"))
    a.call("fn_append_ms")

    a.mov_r64_r64(RDI, RAX)
    a.lea(RSI, rip("str_m_vram"))
    a.call("fn_append_cstr")
    a.mov_r64_r64(R12, RAX)
    a.call("fn_peak_rss_mib")
    a.mov_r64_r64(RDI, R12)
    a.mov_r64_r64(RSI, RAX)
    a.call("fn_append_u64")

    a.mov_mem8_imm8(mem(RAX), ord("\n"))
    a.inc_r64(RAX)

    a.mov_r64_r64(RDX, RAX)
    a.sub_r64_r64(RDX, RBX)  # len
    a.mov_r32_imm32(RDI, 2)  # stderr
    a.mov_r64_r64(RSI, RBX)
    a.call("sys_write")

    a.add_r64_imm(RSP, 264)
    a.pop(R12)
    a.pop(RBX)
    a.ret()


def emit_cli_parser(a: Assembler, ro: RoData, extra_flags: bool = False):
    """Parse -m, -p, -n, -t, -c, --tokens, --greedy, --tier (and optional --temp/--top-p/--seed/--chat)."""
    ro.add_cstr("flag_m", "-m")
    ro.add_cstr("flag_p", "-p")
    ro.add_cstr("flag_n", "-n")
    ro.add_cstr("flag_t", "-t")
    ro.add_cstr("flag_c", "-c")
    ro.add_cstr("flag_tokens", "--tokens")
    ro.add_cstr("flag_greedy", "--greedy")
    ro.add_cstr("flag_tier", "--tier")
    if extra_flags:
        ro.add_cstr("flag_temp", "--temp")
        ro.add_cstr("flag_top_p", "--top-p")
        ro.add_cstr("flag_seed", "--seed")
        ro.add_cstr("flag_chat", "--chat")

    # fn_parse_cli(rdi=argc, rsi=argv)
    a.label("fn_parse_cli")
    a.push(RBX)
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.push(R15)

    a.mov_r64_r64(R12, RDI)  # argc
    a.mov_r64_r64(R13, RSI)  # argv

    # Set defaults
    a.mov_mem64_imm32(rip("cfg_max_tokens"), 64)
    a.mov_mem64_imm32(rip("cfg_threads"), 8)
    a.mov_mem64_imm32(rip("cfg_ctx"), 4096)
    a.mov_mem64_imm32(rip("cfg_greedy"), 0)
    if extra_flags:
        a.mov_mem64_imm32(rip("cfg_temp"), 0)           # 0.0f (greedy by default)
        a.mov_mem64_imm32(rip("cfg_top_p"), 0x3F800000) # 1.0f
        a.mov_mem64_imm32(rip("cfg_seed"), 42)
        a.mov_mem64_imm32(rip("cfg_chat"), 0)

    a.mov_r32_imm32(R14, 1)  # i = 1
    a.label(".cli_loop")
    a.cmp_r64_r64(R14, R12)
    a.jge(".cli_done")
    a.mov_r64_mem(R15, mem(R13, 0, R14, 8))  # arg = argv[i]

    def check_val_flag(flag_lbl, target_sym, is_u64=False):
        nxt = a.new_label("cli_next")
        a.mov_r64_r64(RDI, R15)
        a.lea(RSI, rip(flag_lbl))
        a.call("fn_streq")
        a.test_r32_r32(RAX, RAX)
        a.jz(nxt)
        a.inc_r64(R14)
        a.cmp_r64_r64(R14, R12)
        a.jge(".cli_done")
        a.mov_r64_mem(RAX, mem(R13, 0, R14, 8))
        if is_u64:
            a.mov_r64_r64(RDI, RAX)
            a.call("fn_parse_u64")
        if target_sym is not None:
            a.mov_mem_r64(rip(target_sym), RAX)
        a.jmp(".cli_adv")
        a.label(nxt)

    check_val_flag("flag_m", "cfg_model_path", False)
    check_val_flag("flag_p", "cfg_prompt", False)
    check_val_flag("flag_n", "cfg_max_tokens", True)
    check_val_flag("flag_t", "cfg_threads", True)
    check_val_flag("flag_c", "cfg_ctx", True)
    check_val_flag("flag_tokens", "cfg_tokens_str", False)
    check_val_flag("flag_tier", None, False)
    if extra_flags:
        for flbl, tsym, pfn in [
            ("flag_temp", "cfg_temp", "fn_parse_f32"),
            ("flag_top_p", "cfg_top_p", "fn_parse_f32"),
            ("flag_seed", "cfg_seed", "fn_parse_u64"),
        ]:
            nxt = a.new_label("cli_next")
            a.mov_r64_r64(RDI, R15)
            a.lea(RSI, rip(flbl))
            a.call("fn_streq")
            a.test_r32_r32(RAX, RAX)
            a.jz(nxt)
            a.inc_r64(R14)
            a.cmp_r64_r64(R14, R12)
            a.jge(".cli_done")
            a.mov_r64_mem(RDI, mem(R13, 0, R14, 8))
            a.call(pfn)
            a.mov_mem_r64(rip(tsym), RAX)
            a.jmp(".cli_adv")
            a.label(nxt)

        # --chat
        a.mov_r64_r64(RDI, R15)
        a.lea(RSI, rip("flag_chat"))
        a.call("fn_streq")
        a.test_r32_r32(RAX, RAX)
        a.jz(".cli_chk_greedy")
        a.mov_mem64_imm32(rip("cfg_chat"), 1)
        a.jmp(".cli_adv")
        a.label(".cli_chk_greedy")

    # --greedy
    a.mov_r64_r64(RDI, R15)
    a.lea(RSI, rip("flag_greedy"))
    a.call("fn_streq")
    a.test_r32_r32(RAX, RAX)
    a.jz(".cli_adv")
    a.mov_mem64_imm32(rip("cfg_greedy"), 1)

    a.label(".cli_adv")
    a.inc_r64(R14)
    a.jmp(".cli_loop")

    a.label(".cli_done")
    a.pop(R15)
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.pop(RBX)
    a.ret()


def build_stage1(out_bin="build/engine", out_hex="build/engine.hex"):
    rx_start_vaddr = BASE_VADDR + ELF_EHDR_SIZE + 2 * ELF_PHDR_SIZE
    a = Assembler(base_vaddr=rx_start_vaddr)
    ro = RoData()
    st = StateLayout()

    # Allocate RW state fields
    st.alloc("cfg_model_path", 8)
    st.alloc("cfg_prompt", 8)
    st.alloc("cfg_tokens_str", 8)
    st.alloc("cfg_max_tokens", 8)
    st.alloc("cfg_threads", 8)
    st.alloc("cfg_ctx", 8)
    st.alloc("cfg_greedy", 8)

    st.alloc("st_prompt_tokens", 8)
    st.alloc("st_gen_tokens", 8)
    st.alloc("st_pp_ns", 8)
    st.alloc("st_tg_ns", 8)

    alloc_gguf_state(st)
    alloc_runtime_state(st)
    alloc_bpe_state(st)
    alloc_thread_state(st)
    st.alloc("prompt_tok_buf", 8)
    st.alloc("prompt_tok_cnt", 8)

    # Entry point: _start
    a.label("_start")
    a.mov_r64_mem(RDI, mem(RSP, 0))  # argc
    a.lea(RSI, mem(RSP, 8))          # argv
    a.and_r64_imm(RSP, -16)          # align stack to 16 bytes
    a.call("fn_parse_cli")

    # Load GGUF
    a.mov_r64_mem(RDI, rip("cfg_model_path"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".fail_exit")
    a.call("fn_load_gguf")
    a.test_r64_r64(RAX, RAX)
    a.js(".fail_exit")

    # Init runtime buffers (KV cache, RoPE tables, activations) and persistent thread pool
    a.call("fn_init_runtime")
    a.call("fn_pool_init")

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
    # compute_logits = 1 iff pos == n_prompt - 1
    a.lea(RCX, mem(R13, 1))
    a.xor_r32_r32(RDX, RDX)
    a.cmp_r64_r64(RCX, R12)
    a.jne(".pp_no_logits")
    a.mov_r32_imm32(RDX, 1)
    a.label(".pp_no_logits")
    a.call("fn_forward_token")
    a.mov_r64_r64(R14, RAX)                    # save next_tok from last prompt token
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
    a.sub_r64_imm(RSP, 512)  # decode scratch buffer

    a.label(".tg_loop")
    a.cmp_r64_mem(RBX, rip("cfg_max_tokens"))
    a.jae(".tg_done")
    # Check EOS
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
    a.call("fn_forward_token")
    a.mov_r64_r64(R14, RAX)
    a.inc_r64(R13)
    a.jmp(".tg_loop")

    a.label(".tg_done")
    a.add_r64_imm(RSP, 512)
    a.mov_mem_r64(rip("st_gen_tokens"), RBX)
    a.call("fn_now_ns")
    a.sub_r64_r64(RAX, R15)
    a.mov_mem_r64(rip("st_tg_ns"), RAX)

    a.call("fn_print_metrics")
    a.xor_r32_r32(RDI, RDI)
    a.call("sys_exit_group")

    a.label(".fail_exit")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # Helper functions
    emit_syscalls_and_utils(a, ro)
    emit_cli_parser(a, ro)
    emit_gguf_and_decode(a, ro)
    emit_bpe_encoder(a, ro)
    emit_math_and_kernels(a, ro, multithread_hook=True)
    emit_thread_pool(a)

    # Read-only data
    ro.emit_into(a)

    # Compute exact RW vaddr and resolve all fixups
    rx_filesz = ELF_EHDR_SIZE + 2 * ELF_PHDR_SIZE + len(a.buf)
    rw_file_off = align_up(rx_filesz, PAGE_SIZE)
    rw_vaddr = BASE_VADDR + rw_file_off

    for name, off in st.symbols.items():
        a.define_extern(name, rw_vaddr + off)
    a.resolve()

    rw_payload = b"\x00" * 64  # small initialized prefix; rest is zero BSS via p_memsz
    elf_bytes, _, _ = build_static_elf64(
        bytes(a.buf),
        rw_payload,
        entry_offset=a.labels["_start"],
        rw_memsz=st.size,
    )
    write_elf_and_hex(elf_bytes, out_bin, out_hex)
    print(f"Emitted {out_bin} ({len(elf_bytes)} bytes, RX={len(a.buf)} B, RW_memsz={st.size} B) and {out_hex}")


if __name__ == "__main__":
    build_stage1()
