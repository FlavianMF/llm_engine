#!/usr/bin/env python3
"""Zero-dependency Python stdlib byte-emitter for build/engine_serve (Raw Machine Code OpenAI API Server).

Emits a single W^X dynamic ELF64 binary (build/engine_serve) linked only to libcuda.so.1
(zero libc.so.6, zero DT_VERNEED) supporting cpu, gpu, and hybrid MoE tiers with multi-slot
concurrent KV/GDN batching and HTTP/1.1 + SSE OpenAI endpoints.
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
from emit_stage1 import StateLayout, RoData, emit_syscalls_and_utils
from gguf_emit import alloc_gguf_state, emit_gguf_and_decode
from bpe_emit import alloc_bpe_state, emit_bpe_encoder
from kernels_emit import alloc_runtime_state, emit_math_and_kernels
from cuda_emit import CUDA_SYMS, alloc_cuda_state, emit_cuda_helpers
from gpu_runtime_emit import alloc_gpu_runtime_state, emit_gpu_runtime
from hybrid_runtime_emit import (
    alloc_hybrid_state, emit_hybrid_planner_and_init, emit_hybrid_forward_pass,
)
from moe_cpu_emit import alloc_moe_cpu_state, emit_moe_cpu_kernels
from threads_emit import alloc_thread_state, emit_thread_pool, SYS_CLONE, CLONE_FLAGS
from ptx_kernels import PTX_QWEN3_Q8_0
from ptx_moe_kernels import PTX_QWEN35_MOE
from serve_http_emit import (
    alloc_serve_http_state, emit_serve_http,
    SYS_CLOSE, SYS_RECVFROM, SYS_SETSOCKOPT, SYS_EPOLL_WAIT, SYS_EPOLL_CTL, SYS_ACCEPT4,
    SOCK_NONBLOCK, SOCK_CLOEXEC, IPPROTO_TCP, TCP_NODELAY,
    EPOLLIN, EPOLLOUT, EPOLLERR, EPOLLHUP, EPOLLRDHUP, EPOLL_CTL_ADD,
    EAGAIN, MAX_SLOTS, MAX_CONNS, CONN_RECV_CAP, CONN_STRIDE, SLOT_STRIDE,
    CONN_FREE, CONN_READING, CONN_ACTIVE_SLOT,
    C_STATE, C_FD, C_RECV_BUF, C_RECV_LEN, C_HDR_END, C_CONTENT_LEN, C_SLOT_IDX, C_METHOD, C_PATH_ID,
    METH_GET, METH_POST, METH_OPTIONS,
    PATH_HEALTH, PATH_MODELS, PATH_CHAT, PATH_COMP,
    SLOT_FREE, SLOT_PREFILL, SLOT_DECODE, SLOT_DRAINING, SLOT_DISCONNECTED,
    S_STATE, S_CONN_IDX, S_FD, S_IS_CHAT, S_IS_STREAM, S_MAX_TOKS,
    S_PROMPT_PTR, S_PROMPT_LEN, S_POS, S_GEN_CNT, S_NEXT_TOK, S_FINISH_REASON,
    S_ROLE_SENT, S_REQ_ID, S_UTF8_LEN, S_SEND_HEAD, S_SEND_TAIL, S_EAGAIN_NS, S_EPOLL_OUT,
    S_TEXT_LEN, S_TEXT_EMITTED, LISTEN_EP_DATA,
)
from serve_runtime_emit import (
    alloc_serve_runtime_state, emit_serve_runtime,
    TIER_AUTO, TIER_CPU, TIER_GPU, TIER_HYBRID,
)


def emit_serve_cli_parser(a: Assembler, ro: RoData):
    """Parse: build/engine_serve <model.gguf> [--host ...] [--port ...] [--tier ...]
    [--slots ...] [--ctx-size ...] [--prefill-chunk ...] [-t/--threads ...].
    """
    ro.add_cstr("sf_m", "-m")
    ro.add_cstr("sf_host", "--host")
    ro.add_cstr("sf_port", "--port")
    ro.add_cstr("sf_tier", "--tier")
    ro.add_cstr("sf_slots", "--slots")
    ro.add_cstr("sf_ctx", "--ctx-size")
    ro.add_cstr("sf_c", "-c")
    ro.add_cstr("sf_pf", "--prefill-chunk")
    ro.add_cstr("sf_t", "-t")
    ro.add_cstr("sf_threads", "--threads")
    ro.add_cstr("sv_auto", "auto")
    ro.add_cstr("sv_cpu", "cpu")
    ro.add_cstr("sv_gpu", "gpu")
    ro.add_cstr("sv_hybrid", "hybrid")
    ro.add_cstr("sv_127", "127.0.0.1")

    a.label("fn_parse_serve_cli")
    a.push(RBX); a.push(R12); a.push(R13); a.push(R14); a.push(R15)
    a.mov_r64_r64(R12, RDI)  # argc
    a.mov_r64_r64(R13, RSI)  # argv

    # Defaults per docs/serve-spec.md Section 2
    a.lea(RAX, rip("sv_127")); a.mov_mem_r64(rip("cfg_host"), RAX)
    a.mov_mem64_imm32(rip("cfg_port"), 8080)
    a.mov_mem64_imm32(rip("cfg_tier"), TIER_AUTO)
    a.mov_mem64_imm32(rip("cfg_slots"), 0)        # 0 = auto
    a.mov_mem64_imm32(rip("cfg_ctx"), 4096)
    a.mov_mem64_imm32(rip("cfg_prefill_chunk"), 0)  # 0 = tier default (64 hybrid, 16 cpu/gpu)
    a.mov_mem64_imm32(rip("cfg_threads"), 8)
    a.mov_mem64_imm32(rip("cfg_greedy"), 0)
    a.mov_mem64_imm32(rip("cfg_temp"), 0)
    a.mov_mem64_imm32(rip("cfg_top_p"), 0x3F800000)
    a.mov_mem64_imm32(rip("cfg_seed"), 42)

    a.mov_r32_imm32(R14, 1)
    a.label(".scli_loop")
    a.cmp_r64_r64(R14, R12); a.jge(".scli_done")
    a.mov_r64_mem(R15, mem(R13, 0, R14, 8))

    def chk_flag(flbl, target_sym, parse_u64=False):
        nx = a.new_label("scli_nx")
        a.mov_r64_r64(RDI, R15); a.lea(RSI, rip(flbl)); a.call("fn_streq")
        a.test_r32_r32(RAX, RAX); a.jz(nx)
        a.inc_r64(R14); a.cmp_r64_r64(R14, R12); a.jge(".scli_done")
        a.mov_r64_mem(RAX, mem(R13, 0, R14, 8))
        if parse_u64:
            a.mov_r64_r64(RDI, RAX); a.call("fn_parse_u64")
        a.mov_mem_r64(rip(target_sym), RAX)
        a.jmp(".scli_adv")
        a.label(nx)

    chk_flag("sf_m", "cfg_model_path", False)
    chk_flag("sf_host", "cfg_host", False)
    chk_flag("sf_port", "cfg_port", True)
    chk_flag("sf_ctx", "cfg_ctx", True)
    chk_flag("sf_c", "cfg_ctx", True)
    chk_flag("sf_pf", "cfg_prefill_chunk", True)
    chk_flag("sf_t", "cfg_threads", True)
    chk_flag("sf_threads", "cfg_threads", True)

    # --tier auto|cpu|gpu|hybrid
    a.mov_r64_r64(RDI, R15); a.lea(RSI, rip("sf_tier")); a.call("fn_streq")
    a.test_r32_r32(RAX, RAX); a.jz(".scli_chk_slots")
    a.inc_r64(R14); a.cmp_r64_r64(R14, R12); a.jge(".scli_done")
    a.mov_r64_mem(RBX, mem(R13, 0, R14, 8))
    a.mov_r64_r64(RDI, RBX); a.lea(RSI, rip("sv_cpu")); a.call("fn_streq")
    a.test_r32_r32(RAX, RAX); a.jz(".scli_t_gpu")
    a.mov_mem64_imm32(rip("cfg_tier"), TIER_CPU); a.jmp(".scli_adv")
    a.label(".scli_t_gpu")
    a.mov_r64_r64(RDI, RBX); a.lea(RSI, rip("sv_gpu")); a.call("fn_streq")
    a.test_r32_r32(RAX, RAX); a.jz(".scli_t_hyb")
    a.mov_mem64_imm32(rip("cfg_tier"), TIER_GPU); a.jmp(".scli_adv")
    a.label(".scli_t_hyb")
    a.mov_r64_r64(RDI, RBX); a.lea(RSI, rip("sv_hybrid")); a.call("fn_streq")
    a.test_r32_r32(RAX, RAX); a.jz(".scli_t_auto")
    a.mov_mem64_imm32(rip("cfg_tier"), TIER_HYBRID); a.jmp(".scli_adv")
    a.label(".scli_t_auto")
    a.mov_mem64_imm32(rip("cfg_tier"), TIER_AUTO); a.jmp(".scli_adv")

    # --slots auto|<N>
    a.label(".scli_chk_slots")
    a.mov_r64_r64(RDI, R15); a.lea(RSI, rip("sf_slots")); a.call("fn_streq")
    a.test_r32_r32(RAX, RAX); a.jz(".scli_pos")
    a.inc_r64(R14); a.cmp_r64_r64(R14, R12); a.jge(".scli_done")
    a.mov_r64_mem(RBX, mem(R13, 0, R14, 8))
    a.mov_r64_r64(RDI, RBX); a.lea(RSI, rip("sv_auto")); a.call("fn_streq")
    a.test_r32_r32(RAX, RAX); a.jz(".scli_s_num")
    a.mov_mem64_imm32(rip("cfg_slots"), 0); a.jmp(".scli_adv")
    a.label(".scli_s_num")
    a.mov_r64_r64(RDI, RBX); a.call("fn_parse_u64")
    a.mov_mem_r64(rip("cfg_slots"), RAX); a.jmp(".scli_adv")

    # Positional <model.gguf> (first arg not starting with '-')
    a.label(".scli_pos")
    a.cmp_mem8_imm(mem(R15, 0), ord("-")); a.je(".scli_adv")
    a.cmp_mem64_imm(rip("cfg_model_path"), 0); a.jne(".scli_adv")
    a.mov_mem_r64(rip("cfg_model_path"), R15)

    a.label(".scli_adv")
    a.inc_r64(R14); a.jmp(".scli_loop")

    a.label(".scli_done")
    a.pop(R15); a.pop(R14); a.pop(R13); a.pop(R12); a.pop(RBX)
    a.ret()


def emit_loading_responder_thread(a: Assembler, static_lens: dict):
    """Tiny background thread serving 503 during model load, exiting cleanly once srv_model_ready==1."""
    a.label("fn_spawn_loading_responder")
    a.push(RBX)
    a.mov_r32_imm32(RDI, 65536)
    a.call("fn_mmap_anon")
    a.lea(RSI, mem(RAX, 65536 - 16))  # child stack top (16B aligned)
    a.mov_r32_imm32(RDI, CLONE_FLAGS)
    a.xor_r32_r32(RDX, RDX)
    a.xor_r32_r32(R10, R10)
    a.xor_r32_r32(R8, R8)
    a.mov_r32_imm32(RAX, SYS_CLONE)
    a.syscall()
    a.test_r64_r64(RAX, RAX)
    a.jz(".lrt_child")
    a.pop(RBX)
    a.ret()

    # Child thread: poll listen_fd via epoll_wait(timeout=20ms) and reply 503 while loading
    a.label(".lrt_child")
    a.sub_r64_imm(RSP, 256)  # [rsp+0..191]=events, [rsp+192..255]=tmp_buf
    a.label(".lrt_loop")
    a.cmp_mem64_imm(rip("srv_model_ready"), 0)
    a.jne(".lrt_exit")
    a.mov_r64_mem(RDI, rip("srv_epfd"))
    a.mov_r64_r64(RSI, RSP)
    a.mov_r32_imm32(RDX, 8)
    a.mov_r32_imm32(R10, 20)  # 20ms
    a.mov_r32_imm32(RAX, SYS_EPOLL_WAIT)
    a.syscall()
    a.cmp_r64_imm(RAX, 0)
    a.jle(".lrt_loop")
    # Accept any pending connection and reply 503 loading
    a.label(".lrt_acc")
    a.mov_r64_mem(RDI, rip("srv_listen_fd"))
    a.xor_r32_r32(RSI, RSI); a.xor_r32_r32(RDX, RDX)
    a.mov_r32_imm32(R10, SOCK_NONBLOCK | SOCK_CLOEXEC)
    a.mov_r32_imm32(RAX, SYS_ACCEPT4)
    a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jl(".lrt_loop")
    a.mov_r64_r64(RBX, RAX)
    a.mov_r64_r64(RDI, RBX)
    a.lea(RSI, rip("resp_503_loading"))
    a.mov_r32_imm32(RDX, static_lens["resp_503_loading"])
    a.call("fn_send_raw_fd")
    a.mov_r64_r64(RDI, RBX)
    a.mov_r32_imm32(RAX, SYS_CLOSE)
    a.syscall()
    a.jmp(".lrt_acc")

    a.label(".lrt_exit")
    a.mov_mem64_imm32(rip("srv_loader_done"), 1)
    # Exit single thread via SYS_EXIT (60), NOT exit_group!
    a.xor_r32_r32(RDI, RDI)
    a.mov_r32_imm32(RAX, 60)
    a.syscall()
    a.ud2()


def emit_event_and_scheduler_loop(a: Assembler, static_lens: dict):
    """Emit the main epoll + round-robin multi-slot scheduling loop."""

    def send_static(lbl):
        a.mov_r64_r64(RDI, R14)
        a.lea(RSI, rip(lbl))
        a.mov_r32_imm32(RDX, static_lens[lbl])
        a.call("fn_send_static_and_close")

    # =========================================================================
    # fn_serve_main_loop()
    # =========================================================================
    a.label("fn_serve_main_loop")
    a.sub_r64_imm(RSP, 8)  # RSP%16==0

    a.label(".sml_top")
    # 1. Determine epoll timeout: 0 if any slot is active, else -1
    a.mov_r64_imm32(R10, -1)
    a.lea(R8, rip("srv_slots"))
    a.mov_r64_mem(R9, rip("srv_active_slots"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sml_chk_act")
    a.cmp_r64_r64(RCX, R9); a.jae(".sml_ep_wait")
    a.cmp_mem64_imm(mem(R8, S_STATE), SLOT_FREE)
    a.je(".sml_ca_nx")
    a.xor_r32_r32(R10, R10)  # active slot -> timeout = 0
    a.jmp(".sml_ep_wait")
    a.label(".sml_ca_nx")
    a.add_r64_imm(R8, SLOT_STRIDE)
    a.inc_r64(RCX); a.jmp(".sml_chk_act")

    # 2. epoll_wait(epfd, srv_events, 16, timeout)
    a.label(".sml_ep_wait")
    a.mov_r64_mem(RDI, rip("srv_epfd"))
    a.lea(RSI, rip("srv_events"))
    a.mov_r32_imm32(RDX, 16)
    a.mov_r32_imm32(RAX, SYS_EPOLL_WAIT)
    a.syscall()
    a.cmp_r64_imm(RAX, 0)
    a.jle(".sml_rr_start")

    a.mov_r64_r64(R12, RAX)  # nfds
    a.xor_r32_r32(R13, R13)  # ev_i = 0

    a.label(".sml_ev_loop")
    a.cmp_r64_r64(R13, R12); a.jae(".sml_rr_start")
    # RBX = &srv_events[R13 * 12]
    a.lea(RBX, rip("srv_events"))
    a.lea(RBX, mem(RBX, 0, R13, 8))
    a.lea(RBX, mem(RBX, 0, R13, 4))
    a.mov_r32_mem(R15, mem(RBX, 0))  # ev.events
    a.mov_r64_mem(RAX, mem(RBX, 4))  # ev.data

    a.cmp_r64_imm(RAX, LISTEN_EP_DATA)
    a.jne(".sml_ev_client")

    # Accept loop
    a.label(".sml_acc_next")
    a.mov_r64_mem(RDI, rip("srv_listen_fd"))
    a.xor_r32_r32(RSI, RSI); a.xor_r32_r32(RDX, RDX)
    a.mov_r32_imm32(R10, SOCK_NONBLOCK | SOCK_CLOEXEC)
    a.mov_r32_imm32(RAX, SYS_ACCEPT4)
    a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jl(".sml_ev_next")
    a.mov_r64_r64(RBX, RAX)  # cfd

    # TCP_NODELAY
    a.mov_r64_r64(RDI, RBX); a.mov_r32_imm32(RSI, IPPROTO_TCP)
    a.mov_r32_imm32(RDX, TCP_NODELAY); a.lea(R10, rip("srv_one")); a.mov_r32_imm32(R8, 4)
    a.mov_r32_imm32(RAX, SYS_SETSOCKOPT); a.syscall()

    # Find free conn in srv_conns[0..MAX_CONNS-1]
    a.lea(R14, rip("srv_conns"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sml_fc")
    a.cmp_r64_imm(RCX, MAX_CONNS); a.jae(".sml_acc_full")
    a.cmp_mem64_imm(mem(R14, C_STATE), CONN_FREE); a.je(".sml_fc_ok")
    a.add_r64_imm(R14, CONN_STRIDE); a.inc_r64(RCX); a.jmp(".sml_fc")

    a.label(".sml_acc_full")
    a.mov_r64_r64(RDI, RBX); a.lea(RSI, rip("resp_503_busy"))
    a.mov_r32_imm32(RDX, static_lens["resp_503_busy"]); a.call("fn_send_raw_fd")
    a.mov_r64_r64(RDI, RBX); a.mov_r32_imm32(RAX, SYS_CLOSE); a.syscall()
    a.jmp(".sml_acc_next")

    a.label(".sml_fc_ok")
    a.mov_mem64_imm32(mem(R14, C_STATE), CONN_READING)
    a.mov_mem_r64(mem(R14, C_FD), RBX)
    a.mov_mem64_imm32(mem(R14, C_RECV_LEN), 0)
    a.mov_mem64_imm32(mem(R14, C_HDR_END), 0)
    a.mov_mem64_imm32(mem(R14, C_CONTENT_LEN), 0)
    a.mov_mem64_imm32(mem(R14, C_SLOT_IDX), -1)

    # epoll_ctl(epfd, EPOLL_CTL_ADD, cfd, {EPOLLIN|EPOLLRDHUP, conn_idx})
    a.lea(R10, rip("srv_ev_tmp"))
    a.mov_mem32_imm32(mem(R10, 0), EPOLLIN | EPOLLRDHUP)
    a.mov_mem_r64(mem(R10, 4), RCX)
    a.mov_r64_mem(RDI, rip("srv_epfd"))
    a.mov_r32_imm32(RSI, EPOLL_CTL_ADD)
    a.mov_r64_r64(RDX, RBX)
    a.mov_r32_imm32(RAX, SYS_EPOLL_CTL)
    a.syscall()
    a.jmp(".sml_acc_next")

    # Client event: RAX = conn_idx, R15 = ev.events
    a.label(".sml_ev_client")
    a.cmp_r64_imm(RAX, MAX_CONNS); a.jae(".sml_ev_next")
    a.mov_r64_r64(RBP, RAX)  # conn_idx
    a.imul_r64_r64_imm(R14, RAX, CONN_STRIDE)
    a.lea(RAX, rip("srv_conns")); a.add_r64_r64(R14, RAX)  # R14 = conn_ptr

    a.cmp_mem64_imm(mem(R14, C_STATE), CONN_FREE); a.je(".sml_ev_next")

    # Check disconnect: EPOLLRDHUP | EPOLLHUP | EPOLLERR
    a.mov_r32_imm32(RAX, EPOLLRDHUP | EPOLLHUP | EPOLLERR)
    a.test_r32_r32(R15, RAX)
    a.jz(".sml_ev_no_hup")

    a.cmp_mem64_imm(mem(R14, C_STATE), CONN_ACTIVE_SLOT); a.jne(".sml_ev_close_now")
    a.mov_r64_mem(RAX, mem(R14, C_SLOT_IDX))
    a.imul_r64_r64_imm(RAX, RAX, SLOT_STRIDE)
    a.lea(RBX, rip("srv_slots")); a.add_r64_r64(RBX, RAX)
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DISCONNECTED)
    a.jmp(".sml_ev_next")

    a.label(".sml_ev_close_now")
    a.mov_r64_r64(RDI, R14); a.call("fn_close_conn")
    a.jmp(".sml_ev_next")

    a.label(".sml_ev_no_hup")
    # EPOLLOUT on active slot -> flush send_buf
    a.cmp_mem64_imm(mem(R14, C_STATE), CONN_ACTIVE_SLOT); a.jne(".sml_ev_read")
    a.mov_r32_imm32(RAX, EPOLLOUT)
    a.test_r32_r32(R15, RAX); a.jz(".sml_ev_next")
    a.mov_r64_mem(RAX, mem(R14, C_SLOT_IDX))
    a.imul_r64_r64_imm(RAX, RAX, SLOT_STRIDE)
    a.lea(RDI, rip("srv_slots")); a.add_r64_r64(RDI, RAX)
    a.call("fn_slot_flush_send")
    a.jmp(".sml_ev_next")

    # CONN_READING -> recvfrom loop
    a.label(".sml_ev_read")
    a.label(".sml_recv_l")
    a.mov_r64_mem(RDX, mem(R14, C_RECV_LEN))
    a.mov_r32_imm32(RAX, CONN_RECV_CAP)
    a.sub_r64_r64(RAX, RDX)
    a.jbe(".sml_err_413")
    a.mov_r64_mem(RSI, mem(R14, C_RECV_BUF)); a.add_r64_r64(RSI, RDX)
    a.mov_r64_r64(RDX, RAX)
    a.mov_r64_mem(RDI, mem(R14, C_FD))
    a.xor_r32_r32(R10, R10); a.xor_r32_r32(R8, R8); a.xor_r32_r32(R9, R9)
    a.mov_r32_imm32(RAX, SYS_RECVFROM); a.syscall()
    a.cmp_r64_imm(RAX, 0); a.jg(".sml_recv_got")
    a.cmp_r64_imm(RAX, -EAGAIN); a.je(".sml_parse_req")
    # EOF or fatal error
    a.mov_r64_r64(RDI, R14); a.call("fn_close_conn")
    a.jmp(".sml_ev_next")

    a.label(".sml_recv_got")
    a.add_r64_mem(RAX, mem(R14, C_RECV_LEN))
    a.mov_mem_r64(mem(R14, C_RECV_LEN), RAX)
    a.jmp(".sml_recv_l")

    a.label(".sml_err_413")
    send_static("resp_413_large")
    a.jmp(".sml_ev_next")

    # Try parse HTTP headers & check body completeness
    a.label(".sml_parse_req")
    a.mov_r64_r64(RDI, R14); a.call("fn_http_try_parse_headers")
    a.cmp_r64_imm(RAX, 413); a.je(".sml_err_413")
    a.test_r64_r64(RAX, RAX); a.jz(".sml_ev_next")

    # Dispatch complete HTTP request
    a.cmp_mem64_imm(mem(R14, C_METHOD), METH_OPTIONS); a.jne(".sml_d_get")
    send_static("http_204_options")
    a.jmp(".sml_ev_next")

    a.label(".sml_d_get")
    a.cmp_mem64_imm(mem(R14, C_METHOD), METH_GET); a.jne(".sml_d_post")
    a.cmp_mem64_imm(mem(R14, C_PATH_ID), PATH_HEALTH); a.jne(".sml_d_models")
    send_static("resp_200_health")
    a.jmp(".sml_ev_next")
    a.label(".sml_d_models")
    a.cmp_mem64_imm(mem(R14, C_PATH_ID), PATH_MODELS); a.jne(".sml_d_404")
    a.mov_r64_r64(RDI, R14); a.call("fn_send_models_resp")
    a.jmp(".sml_ev_next")

    a.label(".sml_d_post")
    a.cmp_mem64_imm(mem(R14, C_METHOD), METH_POST); a.jne(".sml_d_404")
    a.mov_r64_mem(RAX, mem(R14, C_PATH_ID))
    a.cmp_r64_imm(RAX, PATH_CHAT); a.je(".sml_d_inf")
    a.cmp_r64_imm(RAX, PATH_COMP); a.je(".sml_d_inf")

    a.label(".sml_d_404")
    send_static("resp_404_path")
    a.jmp(".sml_ev_next")

    # POST /v1/chat/completions or /v1/completions
    a.label(".sml_d_inf")
    # Find free inference slot 0 .. srv_active_slots - 1
    a.lea(RBX, rip("srv_slots"))
    a.mov_r64_mem(R8, rip("srv_active_slots"))
    a.xor_r32_r32(RCX, RCX)
    a.label(".sml_fs")
    a.cmp_r64_r64(RCX, R8); a.jae(".sml_d_503")
    a.cmp_mem64_imm(mem(RBX, S_STATE), SLOT_FREE); a.je(".sml_fs_ok")
    a.add_r64_imm(RBX, SLOT_STRIDE); a.inc_r64(RCX); a.jmp(".sml_fs")

    a.label(".sml_d_503")
    send_static("resp_503_busy")
    a.jmp(".sml_ev_next")

    # RBX = slot_ptr, RCX = slot_idx
    a.label(".sml_fs_ok")
    a.push(RCX)  # save slot_idx
    a.mov_r64_mem(RDI, mem(R14, C_RECV_BUF))
    a.add_r64_mem(RDI, mem(R14, C_HDR_END))
    a.mov_r64_mem(RSI, mem(R14, C_CONTENT_LEN))
    a.mov_r64_r64(RDX, RBX)
    a.xor_r32_r32(RCX, RCX)
    a.cmp_mem64_imm(mem(R14, C_PATH_ID), PATH_CHAT); a.jne(".sml_jp_go")
    a.mov_r32_imm32(RCX, 1)
    a.label(".sml_jp_go")
    a.call("fn_json_parse_request")
    a.pop(RCX)
    a.cmp_r64_imm(RAX, 400); a.je(".sml_d_400")
    a.cmp_r64_imm(RAX, 404); a.je(".sml_d_404m")

    # Encode prompt -> check context length
    a.push(RCX)
    a.mov_r64_r64(RDI, RBX)
    a.call("fn_encode_slot_prompt")
    a.pop(RCX)
    a.test_r64_r64(RAX, RAX); a.jnz(".sml_d_400ctx")

    # Acquire slot RCX (RBX)
    a.mov_mem_r64(mem(R14, C_STATE), RAX)  # RAX=0? No, set CONN_ACTIVE_SLOT
    a.mov_mem64_imm32(mem(R14, C_STATE), CONN_ACTIVE_SLOT)
    a.mov_mem_r64(mem(R14, C_SLOT_IDX), RCX)

    a.mov_mem_r64(mem(RBX, S_CONN_IDX), RBP)
    a.mov_r64_mem(RAX, mem(R14, C_FD)); a.mov_mem_r64(mem(RBX, S_FD), RAX)
    a.mov_mem64_imm32(mem(RBX, S_POS), 0)
    a.mov_mem64_imm32(mem(RBX, S_GEN_CNT), 0)
    a.mov_mem64_imm32(mem(RBX, S_NEXT_TOK), 0)
    a.mov_mem64_imm32(mem(RBX, S_FINISH_REASON), 0)
    a.mov_mem64_imm32(mem(RBX, S_ROLE_SENT), 0)
    a.mov_mem64_imm32(mem(RBX, S_UTF8_LEN), 0)
    a.mov_mem64_imm32(mem(RBX, S_SEND_HEAD), 0)
    a.mov_mem64_imm32(mem(RBX, S_SEND_TAIL), 0)
    a.mov_mem64_imm32(mem(RBX, S_EAGAIN_NS), 0)
    a.mov_mem64_imm32(mem(RBX, S_EPOLL_OUT), 0)
    a.mov_mem64_imm32(mem(RBX, S_TEXT_LEN), 0)
    a.mov_mem64_imm32(mem(RBX, S_TEXT_EMITTED), 0)
    a.mov_r64_mem(RAX, rip("srv_req_seq")); a.inc_r64(RAX); a.mov_mem_r64(rip("srv_req_seq"), RAX)
    a.mov_mem_r64(mem(RBX, S_REQ_ID), RAX)
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_PREFILL)

    # Zero GDN state if hybrid
    a.mov_r64_r64(RDI, RCX); a.call("fn_serve_reset_slot")

    # If streaming, send HTTP 200 SSE headers right away
    a.cmp_mem64_imm(mem(RBX, S_IS_STREAM), 0); a.je(".sml_ev_next")
    a.mov_r64_r64(RDI, RBX); a.lea(RSI, rip("http_200_sse_hdr"))
    a.mov_r32_imm32(RDX, len(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n"
    ))
    a.call("fn_slot_queue_bytes")
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")
    a.jmp(".sml_ev_next")

    a.label(".sml_d_400")
    send_static("resp_400_json"); a.jmp(".sml_ev_next")
    a.label(".sml_d_400ctx")
    send_static("resp_400_ctx"); a.jmp(".sml_ev_next")
    a.label(".sml_d_404m")
    send_static("resp_404_model"); a.jmp(".sml_ev_next")

    a.label(".sml_ev_next")
    a.inc_r64(R13); a.jmp(".sml_ev_loop")

    # =========================================================================
    # 3. Round-Robin Multi-Slot Step Cycle
    # =========================================================================
    a.label(".sml_rr_start")
    a.xor_r32_r32(R12, R12)  # s = 0
    a.label(".sml_rr_loop")
    a.cmp_r64_mem(R12, rip("srv_active_slots")); a.jae(".sml_top")
    a.imul_r64_r64_imm(RBX, R12, SLOT_STRIDE)
    a.lea(RAX, rip("srv_slots")); a.add_r64_r64(RBX, RAX)  # RBX = slot_ptr

    a.mov_r64_mem(RAX, mem(RBX, S_STATE))
    a.cmp_r64_imm(RAX, SLOT_FREE); a.je(".sml_rr_next")
    a.cmp_r64_imm(RAX, SLOT_DISCONNECTED); a.je(".sml_rr_reclaim")
    a.cmp_r64_imm(RAX, SLOT_DRAINING); a.je(".sml_rr_drain")
    a.cmp_r64_imm(RAX, SLOT_DECODE); a.je(".sml_rr_decode")

    # --- SLOT_PREFILL: step up to cfg_prefill_chunk tokens ---
    a.cmp_mem64_imm(rip("active_tier"), TIER_HYBRID); a.je(".sml_pf_hyb")

    a.xor_r32_r32(R13, R13)  # chunk_done = 0
    a.label(".sml_pf_l")
    a.cmp_r64_mem(R13, rip("cfg_prefill_chunk")); a.jae(".sml_rr_chk_disc")
    a.mov_r64_mem(R14, mem(RBX, S_POS))
    a.mov_r64_mem(R15, mem(RBX, S_PROMPT_LEN))
    a.cmp_r64_r64(R14, R15); a.jae(".sml_rr_chk_disc")
    a.mov_r64_mem(RAX, mem(RBX, S_PROMPT_PTR))
    a.mov_r32_mem(RSI, mem(RAX, 0, R14, 4))  # tok_id
    a.lea(RAX, mem(R14, 1))
    a.xor_r32_r32(RCX, RCX)
    a.cmp_r64_r64(RAX, R15); a.jne(".sml_pf_nl")
    a.mov_r32_imm32(RCX, 1)  # last prompt token -> compute_logits = 1
    a.label(".sml_pf_nl")
    a.mov_r64_r64(RDI, R12)  # slot_idx
    a.mov_r64_r64(RDX, R14)  # pos
    a.call("fn_serve_forward_token")
    a.inc_r64(R14)
    a.mov_mem_r64(mem(RBX, S_POS), R14)
    a.inc_r64(R13)
    a.cmp_r64_r64(R14, R15); a.jb(".sml_pf_l")
    a.jmp(".sml_pf_done")

    # Hybrid batched expert-grouped prefill: clamp batch_len = min(remaining, cfg_prefill_chunk, 64)
    a.label(".sml_pf_hyb")
    a.mov_r64_mem(R14, mem(RBX, S_POS))
    a.mov_r64_mem(R15, mem(RBX, S_PROMPT_LEN))
    a.cmp_r64_r64(R14, R15); a.jae(".sml_rr_chk_disc")
    a.mov_r64_r64(R13, R15)
    a.sub_r64_r64(R13, R14)  # remaining
    a.mov_r64_mem(RAX, rip("cfg_prefill_chunk"))
    a.cmp_r64_r64(R13, RAX); a.jbe(".sml_pfh_c1")
    a.mov_r64_r64(R13, RAX)
    a.label(".sml_pfh_c1")
    a.cmp_r64_imm(R13, 64); a.jbe(".sml_pfh_c2")
    a.mov_r32_imm32(R13, 64)
    a.label(".sml_pfh_c2")
    a.lea(RAX, mem(R14, 0, R13, 1))
    a.xor_r32_r32(R8, R8)
    a.cmp_r64_r64(RAX, R15); a.jb(".sml_pfh_go")
    a.mov_r32_imm32(R8, 1)  # final prompt chunk -> compute_logits = 1
    a.label(".sml_pfh_go")
    a.mov_r64_r64(RDI, R12)
    a.mov_r64_mem(RSI, mem(RBX, S_PROMPT_PTR))
    a.lea(RSI, mem(RSI, 0, R14, 4))
    a.mov_r64_r64(RDX, R14)
    a.mov_r64_r64(RCX, R13)
    a.call("fn_serve_prefill_hybrid")
    a.add_r64_r64(R14, R13)
    a.mov_mem_r64(mem(RBX, S_POS), R14)
    a.cmp_r64_r64(R14, R15); a.jb(".sml_rr_chk_disc")

    # Prefill finished -> transition to SLOT_DECODE & emit S_NEXT_TOK immediately
    a.label(".sml_pf_done")
    a.mov_mem_r64(mem(RBX, S_NEXT_TOK), RAX)
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_DECODE)
    a.cmp_mem64_imm(mem(RBX, S_IS_STREAM), 0); a.je(".sml_dec_emit_chk")
    a.cmp_mem64_imm(mem(RBX, S_IS_CHAT), 0); a.je(".sml_dec_emit_chk")
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_emit_sse_role")
    a.cmp_mem64_imm(mem(RBX, S_STATE), SLOT_DISCONNECTED); a.je(".sml_rr_reclaim")
    a.jmp(".sml_dec_emit_chk")

    # --- SLOT_DECODE: step 1 token ---
    a.label(".sml_rr_decode")
    # If send buffer is backed up, try flushing first
    a.mov_r64_mem(RAX, mem(RBX, S_SEND_TAIL))
    a.cmp_r64_mem(RAX, mem(RBX, S_SEND_HEAD)); a.jbe(".sml_dec_go")
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")
    a.cmp_mem64_imm(mem(RBX, S_STATE), SLOT_DISCONNECTED); a.je(".sml_rr_reclaim")

    a.label(".sml_dec_go")
    # Forward previously emitted S_NEXT_TOK at S_POS with compute_logits=1
    a.mov_r64_r64(RDI, R12)
    a.mov_r64_mem(RSI, mem(RBX, S_NEXT_TOK))
    a.mov_r64_mem(RDX, mem(RBX, S_POS))
    a.mov_r32_imm32(RCX, 1)
    a.call("fn_serve_forward_token")
    a.mov_mem_r64(mem(RBX, S_NEXT_TOK), RAX)
    a.mov_r64_mem(RAX, mem(RBX, S_POS)); a.inc_r64(RAX); a.mov_mem_r64(mem(RBX, S_POS), RAX)

    # Emit S_NEXT_TOK (shared by immediate prefill->decode transition and decode loop)
    a.label(".sml_dec_emit_chk")
    a.mov_r64_mem(R14, mem(RBX, S_GEN_CNT))
    a.cmp_r64_mem(R14, mem(RBX, S_MAX_TOKS)); a.jae(".sml_dec_fin_len")

    a.mov_r64_mem(R15, mem(RBX, S_NEXT_TOK))
    a.cmp_r64_mem(R15, rip("m_eos_id")); a.je(".sml_dec_fin_stop")
    a.cmp_r64_mem(R15, rip("tok_im_end")); a.je(".sml_dec_fin_stop")
    a.mov_r64_mem(RAX, rip("tok_endoftext"))
    a.test_r64_r64(RAX, RAX); a.js(".sml_dec_emit")
    a.cmp_r64_r64(R15, RAX); a.je(".sml_dec_fin_stop")

    a.label(".sml_dec_emit")
    a.mov_r64_r64(RDI, RBX); a.mov_r64_r64(RSI, R15)
    a.call("fn_slot_append_token")
    a.inc_r64(R14); a.mov_mem_r64(mem(RBX, S_GEN_CNT), R14)
    a.test_r64_r64(RAX, RAX); a.jnz(".sml_dec_fin_stop")
    a.cmp_mem64_imm(mem(RBX, S_STATE), SLOT_DISCONNECTED); a.je(".sml_rr_reclaim")

    a.cmp_r64_mem(R14, mem(RBX, S_MAX_TOKS)); a.jae(".sml_dec_fin_len")
    a.mov_r64_mem(RDX, mem(RBX, S_POS))
    a.cmp_r64_mem(RDX, rip("cfg_ctx")); a.jae(".sml_dec_fin_len")
    a.jmp(".sml_rr_chk_disc")

    a.label(".sml_dec_fin_stop")
    a.mov_mem64_imm32(mem(RBX, S_FINISH_REASON), 1)
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_finish")
    a.jmp(".sml_rr_drain_chk")

    a.label(".sml_dec_fin_len")
    a.mov_mem64_imm32(mem(RBX, S_FINISH_REASON), 2)
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_finish")
    a.jmp(".sml_rr_drain_chk")

    # --- SLOT_DRAINING ---
    a.label(".sml_rr_drain")
    a.mov_r64_r64(RDI, RBX); a.call("fn_slot_flush_send")
    a.label(".sml_rr_drain_chk")
    a.cmp_mem64_imm(mem(RBX, S_STATE), SLOT_DISCONNECTED); a.je(".sml_rr_reclaim")
    a.mov_r64_mem(RAX, mem(RBX, S_SEND_HEAD))
    a.cmp_r64_mem(RAX, mem(RBX, S_SEND_TAIL)); a.jb(".sml_rr_next")
    # Fully flushed -> reclaim!
    a.jmp(".sml_rr_reclaim")

    a.label(".sml_rr_chk_disc")
    a.cmp_mem64_imm(mem(RBX, S_STATE), SLOT_DISCONNECTED); a.jne(".sml_rr_next")

    # --- Reclaim slot at step boundary (preserves KV/GDN & captured CUDA Graph!) ---
    a.label(".sml_rr_reclaim")
    a.mov_r64_mem(RAX, mem(RBX, S_CONN_IDX))
    a.cmp_r64_imm(RAX, 0); a.jl(".sml_rec_f")
    a.imul_r64_r64_imm(RDI, RAX, CONN_STRIDE)
    a.lea(RAX, rip("srv_conns")); a.add_r64_r64(RDI, RAX)
    a.call("fn_close_conn")
    a.label(".sml_rec_f")
    a.mov_mem64_imm32(mem(RBX, S_STATE), SLOT_FREE)
    a.mov_mem64_imm32(mem(RBX, S_CONN_IDX), -1)
    a.mov_mem64_imm32(mem(RBX, S_FD), -1)

    a.label(".sml_rr_next")
    a.inc_r64(R12); a.jmp(".sml_rr_loop")


def build_serve(out_bin="build/engine_serve", out_hex="build/engine_serve.hex"):
    """Build unified W^X dynamic ELF64 server binary (build/engine_serve)."""
    dyn = DynamicLayout(["libcuda.so.1"], CUDA_SYMS, base_vaddr=BASE_VADDR)
    a = Assembler(base_vaddr=dyn.rx_code_vaddr)
    ro = RoData()
    st = StateLayout()
    st.offset = dyn.bss_start_off

    # Shared CLI & metrics state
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
    st.alloc("st_prompt_tokens", 8)
    st.alloc("st_gen_tokens", 8)
    st.alloc("st_pp_ns", 8)
    st.alloc("st_tg_ns", 8)

    alloc_gguf_state(st)
    alloc_runtime_state(st)
    alloc_bpe_state(st)
    alloc_cuda_state(st)
    alloc_gpu_runtime_state(st)
    alloc_hybrid_state(st)
    alloc_moe_cpu_state(st)
    alloc_thread_state(st)
    alloc_serve_http_state(st)
    alloc_serve_runtime_state(st)

    # Entry point: _start (RSP % 16 == 0)
    a.label("_start")
    a.mov_r64_mem(RDI, mem(RSP, 0))
    a.lea(RSI, mem(RSP, 8))
    a.and_r64_imm(RSP, -16)
    a.call("fn_parse_serve_cli")

    a.mov_r64_mem(RDI, rip("cfg_model_path"))
    a.test_r64_r64(RDI, RDI)
    a.jz(".srv_fail")

    a.call("fn_init_model_id")
    a.call("fn_serve_init_buffers")
    a.call("fn_serve_init_socket")
    a.test_r64_r64(RAX, RAX)
    a.js(".srv_fail")

    # Spawn tiny 503 loading responder thread while GGUF + weights load
    a.mov_mem64_imm32(rip("srv_model_ready"), 0)
    a.mov_mem64_imm32(rip("srv_loader_done"), 0)
    a.call("fn_spawn_loading_responder")

    # Load GGUF + build BPE tables + init execution tier & multi-slot buffers
    a.mov_r64_mem(RDI, rip("cfg_model_path"))
    a.call("fn_load_gguf")
    a.test_r64_r64(RAX, RAX)
    a.js(".srv_fail")

    a.call("fn_bpe_init")
    a.call("fn_serve_init_tier_and_slots")

    # Signal loading responder to stop and wait until it exits before entering main epoll loop
    a.mov_mem64_imm32(rip("srv_model_ready"), 1)
    a.label(".srv_wait_ldr")
    a.cmp_mem64_imm(rip("srv_loader_done"), 0)
    a.jne(".srv_go_loop")
    a.pause()
    a.jmp(".srv_wait_ldr")

    a.label(".srv_go_loop")
    a.call("fn_serve_main_loop")

    a.xor_r32_r32(RDI, RDI)
    a.call("sys_exit_group")

    a.label(".srv_fail")
    a.mov_r32_imm32(RDI, 1)
    a.call("sys_exit_group")

    # Emit all helper & runtime modules
    emit_syscalls_and_utils(a, ro)
    emit_serve_cli_parser(a, ro)
    emit_gguf_and_decode(a, ro)
    emit_bpe_encoder(a, ro)
    emit_math_and_kernels(a, ro, multithread_hook=True)
    emit_cuda_helpers(a, ro)
    emit_gpu_runtime(a, ro)
    emit_moe_cpu_kernels(a, ro)
    emit_thread_pool(a, unified=True)

    base_kernels = [
        ("hkn_embed_q8_0", "embed_q8_0", "kf_embed_q8_0"),
        ("hkn_rmsnorm", "rmsnorm_f32", "kf_rmsnorm"),
        ("hkn_add_rmsnorm", "add_rmsnorm_f32", "kf_add_rmsnorm"),
        ("hkn_matvec_q8_0", "matvec_q8_0", "kf_matvec_q8_0"),
        ("hkn_matvec_q6_k", "matvec_q6_k", "kf_matvec_q6_k"),
        ("hkn_matvec_gus_q8_0", "matvec_gate_up_swiglu_q8_0", "kf_matvec_gus_q8_0"),
        ("hkn_swiglu", "swiglu_f32", "kf_swiglu"),
        ("hkn_argmax", "argmax_f32", "kf_argmax"),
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
    emit_hybrid_forward_pass(a, profile=False)

    static_lens = emit_serve_http(a, ro)
    emit_serve_runtime(a, ro)
    emit_loading_responder_thread(a, static_lens)
    emit_event_and_scheduler_loop(a, static_lens)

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
    build_serve()
