"""Slice 4: Raw clone persistent worker pool, vCPU pinning, static 4-row-aligned partitioning,
fused QKV and Gate+Up+SwiGLU dispatch, and adaptive spin-then-futex barrier.
"""

from x86_64 import (
    Assembler,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    mem, rip,
)

SYS_CLONE = 56
SYS_FUTEX = 202
SYS_SCHED_SETAFFINITY = 203

CLONE_FLAGS = 0x00050F00  # VM | FS | FILES | SIGHAND | THREAD | SYSVSEM
FUTEX_WAIT_PRIVATE = 128
FUTEX_WAKE_PRIVATE = 129
SPIN_ITERS = 3000

OP_MATVEC = 0
OP_QKV = 1
OP_GATE_UP_SWIGLU = 2
OP_ATTN = 3
OP_MOE_GATE_UP = 4
OP_MOE_DOWN = 5
OP_MOE_PREFILL_BATCH = 6


def alloc_thread_state(st):
    """Allocate 64B-aligned cache-line-separated atomic task descriptor."""
    # Cache line 0 (64B): dispatch generation & primary args
    st.alloc("tp_gen", 4, align=64)
    st.alloc("tp_n_threads", 4, align=4)
    st.alloc("tp_op", 8, align=8)
    st.alloc("tp_W", 8, align=8)
    st.alloc("tp_act_q15", 8, align=8)
    st.alloc("tp_act_scales", 8, align=8)
    st.alloc("tp_dst_f32", 8, align=8)
    st.alloc("tp_in_dim", 8, align=8)
    st.alloc("tp_out_dim", 8, align=8)
    # Cache line 1 (64B): secondary fused args (for QKV and Gate+Up)
    st.alloc("tp_W2", 8, align=64)
    st.alloc("tp_W3", 8, align=8)
    st.alloc("tp_dst2", 8, align=8)
    st.alloc("tp_dst3", 8, align=8)
    st.alloc("tp_out_dim2", 8, align=8)
    # Cache line 2 (64B): completion counter & sleeper count (no false sharing with tp_gen)
    st.alloc("tp_done", 4, align=64)
    st.alloc("tp_sleeping", 4, align=4)
    # Cache line 3 (64B): dynamic work-stealing atomic row cursor (for hybrid P+E cores)
    st.alloc("tp_next_row", 4, align=64)


def emit_thread_pool(a: Assembler, moe_only: bool = False, unified: bool = False):
    """Emit vCPU pinning, raw clone worker pool, adaptive spin-then-futex barrier, and dispatchers."""

    # =========================================================================
    # fn_pin_worker(rdi=worker_id)
    # Pins current thread to even vCPUs first (0,2,...,18), then odd (1,3,...,19).
    # =========================================================================
    a.label("fn_pin_worker")
    a.sub_r64_imm(RSP, 24)
    a.mov_mem64_imm32(mem(RSP, 0), 0)
    a.mov_mem64_imm32(mem(RSP, 8), 0)

    a.cmp_r64_imm(RDI, 10)
    a.jae(".pin_odd")
    a.mov_r64_r64(RCX, RDI)
    a.shl_r64_imm(RCX, 1)
    a.jmp(".pin_set")
    a.label(".pin_odd")
    a.lea(RCX, mem(RDI, -10))
    a.shl_r64_imm(RCX, 1)
    a.inc_r64(RCX)

    a.label(".pin_set")
    a.mov_r32_imm32(RAX, 1)
    a.shl_r64_cl(RAX)
    a.mov_mem_r64(mem(RSP, 0), RAX)

    a.xor_r32_r32(RDI, RDI)
    a.mov_r32_imm32(RSI, 8)
    a.mov_r64_r64(RDX, RSP)
    a.mov_r32_imm32(RAX, SYS_SCHED_SETAFFINITY)
    a.syscall()

    a.add_r64_imm(RSP, 24)
    a.ret()

    # =========================================================================
    # fn_slice_bounds(rdi=tid, rsi=out_dim) -> r9=row_start, rax=row_end
    # Static contiguous 4-row-aligned partitioning across tp_n_threads.
    # =========================================================================
    a.label("fn_slice_bounds")
    a.mov_r64_r64(R10, RDI)                   # tid
    a.mov_r32_mem(R11, rip("tp_n_threads"))   # n_threads
    a.mov_r64_r64(RAX, RSI)                   # out_dim
    a.shr_r64_imm(RAX, 2)                     # n_blocks4 = out_dim >> 2
    a.xor_r32_r32(RDX, RDX)
    a.div_r64(R11)                            # rax = base, rdx = rem

    a.cmp_r64_r64(R10, RDX)
    a.jae(".sb_ge_rem")
    a.lea(R8, mem(RAX, 1))
    a.mov_r64_r64(R9, R10)
    a.imul_r64_r64(R9, R8)
    a.lea(RCX, mem(R9, 0, R8, 1))
    a.jmp(".sb_scale4")

    a.label(".sb_ge_rem")
    a.lea(R8, mem(RAX, 1))
    a.mov_r64_r64(R9, RDX)
    a.imul_r64_r64(R9, R8)
    a.mov_r64_r64(R8, R10)
    a.sub_r64_r64(R8, RDX)
    a.imul_r64_r64(R8, RAX)
    a.add_r64_r64(R9, R8)
    a.lea(RCX, mem(R9, 0, RAX, 1))

    a.label(".sb_scale4")
    a.shl_r64_imm(R9, 2)   # row_start
    a.shl_r64_imm(RCX, 2)  # row_end

    # Last thread takes any non-multiple-of-4 tail
    a.lea(RAX, mem(R10, 1))
    a.cmp_r64_r64(RAX, R11)
    a.jne(".sb_ret")
    a.mov_r64_r64(RCX, RSI)

    a.label(".sb_ret")
    a.mov_r64_r64(RAX, RCX)
    a.ret()

    # =========================================================================
    # fn_run_worker_op(rdi=tid)
    # Executes OP_MATVEC, OP_QKV, OP_GATE_UP_SWIGLU, OP_ATTN (Stage 1)
    # or OP_MOE_GATE_UP, OP_MOE_DOWN (Stage 2B moe_only=True).
    # =========================================================================
    a.label("fn_run_worker_op")
    a.push(R12)
    a.push(R13)
    a.push(R14)
    a.mov_r64_r64(R12, RDI)  # tid

    if unified:
        a.cmp_mem64_imm(rip("tp_op"), OP_MOE_GATE_UP)
        a.jae(".rwo_moe_entry")

    if moe_only or unified:
        if unified:
            a.jmp(".rwo_dense_entry")
            a.label(".rwo_moe_entry")
        # Dynamic lock-xadd work-stealing: balances hybrid P-cores vs E-cores & page-fault stalls
        a.cmp_mem64_imm(rip("tp_op"), OP_MOE_PREFILL_BATCH)
        a.je(".rwo_moe_pf_loop")
        a.mov_r32_imm32(R13, 32)  # chunk = 32 rows for Gate+Up
        a.cmp_mem64_imm(rip("tp_op"), OP_MOE_DOWN)
        a.jne(".rwo_moe_loop")
        a.mov_r32_imm32(R13, 64)  # chunk = 64 rows for Down
        a.label(".rwo_moe_loop")
        a.mov_r32_r32(RAX, R13)
        a.lock_xadd_mem32_r32(rip("tp_next_row"), RAX)  # RAX = chunk_start
        a.mov_r64_mem(R14, rip("tp_out_dim"))
        a.cmp_r64_r64(RAX, R14)
        a.jae(".rwo_done")
        a.lea(RSI, mem(RAX, 0, R13, 1))
        a.cmp_r64_r64(RSI, R14)
        a.jbe(".rwo_moe_go")
        a.mov_r64_r64(RSI, R14)
        a.label(".rwo_moe_go")
        a.mov_r64_r64(RDI, RAX)
        a.cmp_mem64_imm(rip("tp_op"), OP_MOE_DOWN)
        a.je(".rwo_moe_dn")
        a.call("fn_moe_cpu_gate_up_slice")
        a.jmp(".rwo_moe_loop")
        a.label(".rwo_moe_dn")
        a.call("fn_moe_cpu_down_slice")
        a.jmp(".rwo_moe_loop")

        a.label(".rwo_moe_pf_loop")
        a.mov_r32_imm32(RAX, 1)
        a.lock_xadd_mem32_r32(rip("tp_next_row"), RAX)  # RAX = active expert index
        a.cmp_r64_mem(RAX, rip("tp_out_dim"))
        a.jae(".rwo_done")
        a.mov_r64_r64(RDI, RAX)
        a.call("fn_moe_cpu_prefill_expert")
        a.jmp(".rwo_moe_pf_loop")
    if not moe_only:
        if unified:
            a.label(".rwo_dense_entry")
        a.mov_r64_mem(RAX, rip("tp_op"))
        a.cmp_r32_imm(RAX, OP_QKV)
        a.je(".rwo_qkv")
        a.cmp_r32_imm(RAX, OP_GATE_UP_SWIGLU)
        a.je(".rwo_gate_up")
        a.cmp_r32_imm(RAX, OP_ATTN)
        a.je(".rwo_attn")

        # --- OP_MATVEC ---
        a.mov_r64_r64(RDI, R12)
        a.mov_r64_mem(RSI, rip("tp_out_dim"))
        a.call("fn_slice_bounds")  # r9=start, rax=end
        a.cmp_r64_r64(R9, RAX)
        a.jae(".rwo_done")
        a.mov_r64_mem(RDI, rip("tp_W"))
        a.mov_r64_mem(RSI, rip("tp_act_q15"))
        a.mov_r64_mem(RDX, rip("tp_act_scales"))
        a.mov_r64_mem(RCX, rip("tp_dst_f32"))
        a.mov_r64_mem(R8, rip("tp_in_dim"))
        a.call("fn_matvec_q8_0_q15")
        a.jmp(".rwo_done")

        # --- OP_QKV (Q, K, V in one barrier) ---
        a.label(".rwo_qkv")
        # 1. Q slice
        a.mov_r64_r64(RDI, R12)
        a.mov_r64_mem(RSI, rip("tp_out_dim"))
        a.call("fn_slice_bounds")
        a.cmp_r64_r64(R9, RAX)
        a.jae(".rwo_kv")
        a.mov_r64_mem(RDI, rip("tp_W"))
        a.mov_r64_mem(RSI, rip("tp_act_q15"))
        a.mov_r64_mem(RDX, rip("tp_act_scales"))
        a.mov_r64_mem(RCX, rip("tp_dst_f32"))
        a.mov_r64_mem(R8, rip("tp_in_dim"))
        a.call("fn_matvec_q8_0_q15")

        # 2. K and V slices (same out_dim2 = kv_dim)
        a.label(".rwo_kv")
        a.mov_r64_r64(RDI, R12)
        a.mov_r64_mem(RSI, rip("tp_out_dim2"))
        a.call("fn_slice_bounds")
        a.cmp_r64_r64(R9, RAX)
        a.jae(".rwo_done")
        a.mov_r64_r64(R13, R9)   # save kv_start
        a.mov_r64_r64(R14, RAX)  # save kv_end

        # K
        a.mov_r64_mem(RDI, rip("tp_W2"))
        a.mov_r64_mem(RSI, rip("tp_act_q15"))
        a.mov_r64_mem(RDX, rip("tp_act_scales"))
        a.mov_r64_mem(RCX, rip("tp_dst2"))
        a.mov_r64_mem(R8, rip("tp_in_dim"))
        a.call("fn_matvec_q8_0_q15")

        # V
        a.mov_r64_r64(R9, R13)
        a.mov_r64_r64(RAX, R14)
        a.mov_r64_mem(RDI, rip("tp_W3"))
        a.mov_r64_mem(RSI, rip("tp_act_q15"))
        a.mov_r64_mem(RDX, rip("tp_act_scales"))
        a.mov_r64_mem(RCX, rip("tp_dst3"))
        a.mov_r64_mem(R8, rip("tp_in_dim"))
        a.call("fn_matvec_q8_0_q15")
        a.jmp(".rwo_done")

        # --- OP_GATE_UP_SWIGLU (Gate + Up + L1-hot SwiGLU in one barrier) ---
        a.label(".rwo_gate_up")
        a.mov_r64_r64(RDI, R12)
        a.mov_r64_mem(RSI, rip("tp_out_dim"))
        a.call("fn_slice_bounds")
        a.cmp_r64_r64(R9, RAX)
        a.jae(".rwo_done")
        a.mov_r64_r64(R13, R9)   # save start
        a.mov_r64_r64(R14, RAX)  # save end

        # Gate
        a.mov_r64_mem(RDI, rip("tp_W"))
        a.mov_r64_mem(RSI, rip("tp_act_q15"))
        a.mov_r64_mem(RDX, rip("tp_act_scales"))
        a.mov_r64_mem(RCX, rip("tp_dst_f32"))
        a.mov_r64_mem(R8, rip("tp_in_dim"))
        a.call("fn_matvec_q8_0_q15")

        # Up
        a.mov_r64_r64(R9, R13)
        a.mov_r64_r64(RAX, R14)
        a.mov_r64_mem(RDI, rip("tp_W2"))
        a.mov_r64_mem(RSI, rip("tp_act_q15"))
        a.mov_r64_mem(RDX, rip("tp_act_scales"))
        a.mov_r64_mem(RCX, rip("tp_dst2"))
        a.mov_r64_mem(R8, rip("tp_in_dim"))
        a.call("fn_matvec_q8_0_q15")

        # SwiGLU on [R13, R14) while both slices are hot in L1d
        a.mov_r64_mem(RDI, rip("tp_dst_f32"))
        a.lea(RDI, mem(RDI, 0, R13, 4))
        a.mov_r64_mem(RSI, rip("tp_dst2"))
        a.lea(RSI, mem(RSI, 0, R13, 4))
        a.mov_r64_r64(RDX, R14)
        a.sub_r64_r64(RDX, R13)
        a.call("fn_swiglu")
        a.jmp(".rwo_done")

        # --- OP_ATTN (parallel GQA attention across query heads) ---
        a.label(".rwo_attn")
        # Partition n_heads (tp_out_dim) across tp_n_threads
        a.mov_r64_mem(RAX, rip("tp_out_dim"))     # n_heads
        a.mov_r32_mem(R11, rip("tp_n_threads"))
        a.xor_r32_r32(RDX, RDX)
        a.div_r64(R11)                            # rax = base, rdx = rem
        a.cmp_r64_r64(R12, RDX)
        a.jae(".rwo_a_ge")
        a.lea(R8, mem(RAX, 1))
        a.mov_r64_r64(R9, R12)
        a.imul_r64_r64(R9, R8)
        a.lea(RCX, mem(R9, 0, R8, 1))
        a.jmp(".rwo_a_call")
        a.label(".rwo_a_ge")
        a.lea(R8, mem(RAX, 1))
        a.mov_r64_r64(R9, RDX)
        a.imul_r64_r64(R9, R8)
        a.mov_r64_r64(R8, R12)
        a.sub_r64_r64(R8, RDX)
        a.imul_r64_r64(R8, RAX)
        a.add_r64_r64(R9, R8)
        a.lea(RCX, mem(R9, 0, RAX, 1))
        a.label(".rwo_a_call")
        a.cmp_r64_r64(R9, RCX)
        a.jae(".rwo_done")
        # scores_buf = act_scores + tid * cfg_ctx * 4
        a.mov_r64_mem(R8, rip("cfg_ctx"))
        a.shl_r64_imm(R8, 2)
        a.imul_r64_r64(R8, R12)
        a.add_r64_mem(R8, rip("act_scores"))
        a.mov_r64_mem(RDI, rip("tp_W"))        # layer
        a.mov_r64_mem(RSI, rip("tp_in_dim"))   # pos
        a.mov_r64_r64(RDX, R9)                 # qh_start
        # RCX already has qh_end
        a.call("fn_attention_heads")

    a.label(".rwo_done")
    a.pop(R14)
    a.pop(R13)
    a.pop(R12)
    a.ret()

    # =========================================================================
    # fn_worker_entry: child thread entry point (tid at [rsp+8])
    # =========================================================================
    a.label("fn_worker_entry")
    a.mov_r64_mem(R12, mem(RSP, 8))  # tid
    a.mov_r64_r64(RDI, R12)
    a.call("fn_pin_worker")
    a.xor_r32_r32(R13, R13)          # last_gen = 0

    a.label(".w_loop")
    a.lea(R14, mem(R13, 1))          # next_gen = last_gen + 1

    # Adaptive spin: stay awake across GPU pre-MoE gap when moe_only=True
    a.mov_r32_imm32(RCX, 40000 if moe_only else SPIN_ITERS)
    a.label(".w_spin")
    a.mov_r32_mem(RAX, rip("tp_gen"))
    a.cmp_r32_r32(RAX, R14)
    a.je(".w_exec")
    a.pause()
    a.dec_r64(RCX)
    a.jnz(".w_spin")

    # Spin expired -> sleep via futex(FUTEX_WAIT_PRIVATE)
    a.lock_inc_mem32(rip("tp_sleeping"))
    a.mov_r32_mem(RAX, rip("tp_gen"))
    a.cmp_r32_r32(RAX, R14)
    a.je(".w_unreg_exec")

    a.lea(RDI, rip("tp_gen"))
    a.mov_r32_imm32(RSI, FUTEX_WAIT_PRIVATE)
    a.mov_r32_r32(RDX, R13)
    a.xor_r32_r32(R10, R10)
    a.xor_r32_r32(R8, R8)
    a.xor_r32_r32(R9, R9)
    a.mov_r32_imm32(RAX, SYS_FUTEX)
    a.syscall()

    a.mov_r64_imm32(RAX, -1)
    a.lock_xadd_mem32_r32(rip("tp_sleeping"), RAX)
    a.jmp(".w_check_after_wake")

    a.label(".w_unreg_exec")
    a.mov_r64_imm32(RAX, -1)
    a.lock_xadd_mem32_r32(rip("tp_sleeping"), RAX)
    a.jmp(".w_exec")

    a.label(".w_check_after_wake")
    a.mov_r32_mem(RAX, rip("tp_gen"))
    a.cmp_r32_r32(RAX, R14)
    a.jne(".w_loop")

    a.label(".w_exec")
    a.mov_r64_r64(R13, R14)
    a.mov_r64_r64(RDI, R12)
    a.call("fn_run_worker_op")
    a.lock_inc_mem32(rip("tp_done"))
    a.jmp(".w_loop")

    # =========================================================================
    # fn_pool_init(): clamp cfg_threads to [1, 20], pin main thread, spawn N-1 workers
    # =========================================================================
    a.label("fn_pool_init")
    a.push(R12)
    a.push(R13)

    a.mov_r64_mem(RAX, rip("cfg_threads"))
    a.cmp_r64_imm(RAX, 1)
    a.jae(".pi_chk_max")
    a.mov_r32_imm32(RAX, 1)
    a.label(".pi_chk_max")
    a.cmp_r64_imm(RAX, 20)
    a.jbe(".pi_store_n")
    a.mov_r32_imm32(RAX, 20)
    a.label(".pi_store_n")
    a.mov_mem_r32(rip("tp_n_threads"), RAX)
    a.mov_r64_r64(R12, RAX)

    a.xor_r32_r32(RDI, RDI)
    a.call("fn_pin_worker")

    a.mov_r32_imm32(R13, 1)
    a.label(".pi_spawn_loop")
    a.cmp_r64_r64(R13, R12)
    a.jae(".pi_done")

    a.mov_r32_imm32(RDI, 65536)
    a.call("fn_mmap_anon")
    a.add_r64_imm(RAX, 65536)
    a.mov_mem_r64(mem(RAX, -8), R13)
    a.sub_r64_imm(RAX, 16)

    a.mov_r32_imm32(RDI, CLONE_FLAGS)
    a.mov_r64_r64(RSI, RAX)
    a.xor_r32_r32(RDX, RDX)
    a.xor_r32_r32(R10, R10)
    a.xor_r32_r32(R8, R8)
    a.mov_r32_imm32(RAX, SYS_CLONE)
    a.syscall()

    a.test_r64_r64(RAX, RAX)
    a.jz("fn_worker_entry")

    a.inc_r64(R13)
    a.jmp(".pi_spawn_loop")

    a.label(".pi_done")
    a.pop(R13)
    a.pop(R12)
    a.ret()

    # =========================================================================
    # fn_pool_barrier_run(): publishes tp_gen, wakes sleepers, runs tid=0, waits for tp_done
    # =========================================================================
    a.label("fn_pool_barrier_run")
    a.mov_mem32_imm32(rip("tp_next_row"), 0)
    a.mov_r32_mem(RAX, rip("tp_n_threads"))
    a.cmp_r32_imm(RAX, 1)
    a.ja(".pbr_par")
    a.xor_r32_r32(RDI, RDI)
    a.jmp("fn_run_worker_op")

    a.label(".pbr_par")
    a.mov_mem32_imm32(rip("tp_done"), 0)
    a.lock_inc_mem32(rip("tp_gen"))

    a.cmp_mem32_imm(rip("tp_sleeping"), 0)
    a.je(".pbr_main")
    a.lea(RDI, rip("tp_gen"))
    a.mov_r32_imm32(RSI, FUTEX_WAKE_PRIVATE)
    a.mov_r32_imm32(RDX, 0x7FFFFFFF)
    a.xor_r32_r32(R10, R10)
    a.xor_r32_r32(R8, R8)
    a.xor_r32_r32(R9, R9)
    a.mov_r32_imm32(RAX, SYS_FUTEX)
    a.syscall()

    a.label(".pbr_main")
    a.xor_r32_r32(RDI, RDI)
    a.call("fn_run_worker_op")

    a.mov_r32_mem(RCX, rip("tp_n_threads"))
    a.dec_r64(RCX)
    a.label(".pbr_wait")
    a.mov_r32_mem(RAX, rip("tp_done"))
    a.cmp_r32_r32(RAX, RCX)
    a.jae(".pbr_done")
    a.pause()
    a.jmp(".pbr_wait")

    a.label(".pbr_done")
    a.ret()

    if moe_only or unified:
        a.label("fn_dispatch_moe_gate_up")
        a.mov_mem64_imm32(rip("tp_op"), OP_MOE_GATE_UP)
        a.mov_mem_r64(rip("tp_out_dim"), RDI)
        a.jmp("fn_pool_barrier_run")

        a.label("fn_dispatch_moe_down")
        a.mov_mem64_imm32(rip("tp_op"), OP_MOE_DOWN)
        a.mov_mem_r64(rip("tp_out_dim"), RDI)
        a.jmp("fn_pool_barrier_run")

        a.label("fn_dispatch_moe_prefill_batch")
        a.mov_mem64_imm32(rip("tp_op"), OP_MOE_PREFILL_BATCH)
        a.mov_mem_r64(rip("tp_out_dim"), RDI)
        a.jmp("fn_pool_barrier_run")
        if moe_only:
            return

    # =========================================================================
    # fn_dispatch_matvec(rdi=W, rsi=act_q15, rdx=act_scales, rcx=dst_f32, r8=in_dim, r9=out_dim)
    # =========================================================================
    a.label("fn_dispatch_matvec")
    a.mov_mem64_imm32(rip("tp_op"), OP_MATVEC)
    a.mov_mem_r64(rip("tp_W"), RDI)
    a.mov_mem_r64(rip("tp_act_q15"), RSI)
    a.mov_mem_r64(rip("tp_act_scales"), RDX)
    a.mov_mem_r64(rip("tp_dst_f32"), RCX)
    a.mov_mem_r64(rip("tp_in_dim"), R8)
    a.mov_mem_r64(rip("tp_out_dim"), R9)
    a.jmp("fn_pool_barrier_run")

    # =========================================================================
    # fn_dispatch_qkv(rdi=layer_ptrs_ptr)
    # Dispatches Q, K, V projections in one barrier.
    # =========================================================================
    a.label("fn_dispatch_qkv")
    a.mov_mem64_imm32(rip("tp_op"), OP_QKV)
    a.mov_r64_mem(RAX, mem(RDI, 1 * 8))   # SLOT_ATTN_Q
    a.mov_mem_r64(rip("tp_W"), RAX)
    a.mov_r64_mem(RAX, mem(RDI, 2 * 8))   # SLOT_ATTN_K
    a.mov_mem_r64(rip("tp_W2"), RAX)
    a.mov_r64_mem(RAX, mem(RDI, 3 * 8))   # SLOT_ATTN_V
    a.mov_mem_r64(rip("tp_W3"), RAX)
    a.mov_r64_mem(RAX, rip("act_q15"))
    a.mov_mem_r64(rip("tp_act_q15"), RAX)
    a.mov_r64_mem(RAX, rip("act_q15_scales"))
    a.mov_mem_r64(rip("tp_act_scales"), RAX)
    a.mov_r64_mem(RAX, rip("act_q"))
    a.mov_mem_r64(rip("tp_dst_f32"), RAX)
    a.mov_r64_mem(RAX, rip("act_k"))
    a.mov_mem_r64(rip("tp_dst2"), RAX)
    a.mov_r64_mem(RAX, rip("act_v"))
    a.mov_mem_r64(rip("tp_dst3"), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"))
    a.mov_mem_r64(rip("tp_in_dim"), RAX)
    a.mov_r64_mem(RAX, rip("m_n_heads"))
    a.mov_r64_mem(RCX, rip("m_head_dim"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("tp_out_dim"), RAX)
    a.mov_r64_mem(RAX, rip("m_n_kv_heads"))
    a.imul_r64_r64(RAX, RCX)
    a.mov_mem_r64(rip("tp_out_dim2"), RAX)
    a.jmp("fn_pool_barrier_run")

    # =========================================================================
    # fn_dispatch_gate_up_swiglu(rdi=layer_ptrs_ptr)
    # Dispatches Gate + Up + L1-hot SwiGLU in one barrier.
    # =========================================================================
    a.label("fn_dispatch_gate_up_swiglu")
    a.mov_mem64_imm32(rip("tp_op"), OP_GATE_UP_SWIGLU)
    a.mov_r64_mem(RAX, mem(RDI, 8 * 8))   # SLOT_FFN_GATE
    a.mov_mem_r64(rip("tp_W"), RAX)
    a.mov_r64_mem(RAX, mem(RDI, 9 * 8))   # SLOT_FFN_UP
    a.mov_mem_r64(rip("tp_W2"), RAX)
    a.mov_r64_mem(RAX, rip("act_q15"))
    a.mov_mem_r64(rip("tp_act_q15"), RAX)
    a.mov_r64_mem(RAX, rip("act_q15_scales"))
    a.mov_mem_r64(rip("tp_act_scales"), RAX)
    a.mov_r64_mem(RAX, rip("act_gate"))
    a.mov_mem_r64(rip("tp_dst_f32"), RAX)
    a.mov_r64_mem(RAX, rip("act_up"))
    a.mov_mem_r64(rip("tp_dst2"), RAX)
    a.mov_r64_mem(RAX, rip("m_d_model"))
    a.mov_mem_r64(rip("tp_in_dim"), RAX)
    a.mov_r64_mem(RAX, rip("m_d_ff"))
    a.mov_mem_r64(rip("tp_out_dim"), RAX)
    a.jmp("fn_pool_barrier_run")

    # =========================================================================
    # fn_dispatch_attention(rdi=layer, rsi=pos)
    # =========================================================================
    a.label("fn_dispatch_attention")
    a.mov_mem64_imm32(rip("tp_op"), OP_ATTN)
    a.mov_mem_r64(rip("tp_W"), RDI)        # layer
    a.mov_mem_r64(rip("tp_in_dim"), RSI)   # pos
    a.mov_r64_mem(RAX, rip("m_n_heads"))
    a.mov_mem_r64(rip("tp_out_dim"), RAX)
    a.jmp("fn_pool_barrier_run")
