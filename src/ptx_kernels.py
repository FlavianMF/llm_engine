"""Hand-authored UTF-8 PTX ISA 9.0 (.target sm_120) GPU kernels for Stage 2A."""

PTX_HEADER = """\
.version 9.0
.target sm_120
.address_size 64
"""

# Full Stage 2A Qwen3 Q8_0 PTX ISA 9.0 (sm_120) fused & bandwidth-tuned kernel module
PTX_QWEN3_Q8_0 = PTX_HEADER + """
// ============================================================================
// 1. embed_q8_0(w_embd, out_x, tok_pos_ptr, d_model)
// Reads tok_id = u32 [tok_pos_ptr + 0] (CUDA-Graph-friendly!)
// Grid: (d_model + 255) / 256, Block: 256
// ============================================================================
.visible .entry embed_q8_0(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_tp,
    .param .u32 p_d
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %idx, %tok, %d, %blk, %lane, %nblk, %row_bytes;
    .reg .s32 %qs;
    .reg .b16 %hscale;
    .reg .f32 %fscale, %fq, %fout;
    .reg .u64 %w, %out, %tp, %row_off, %blk_off, %bptr, %qptr, %optr, %ioff;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %tp, [p_tp];
    ld.param.u32 %d, [p_d];
    ld.global.u32 %tok, [%tp];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p0, %idx, %d;
    @%p0 bra EMB_DONE;

    shr.u32 %nblk, %d, 5;
    mul.lo.u32 %row_bytes, %nblk, 34;
    mul.wide.u32 %row_off, %tok, %row_bytes;

    shr.u32 %blk, %idx, 5;
    and.b32 %lane, %idx, 31;
    mul.wide.u32 %blk_off, %blk, 34;

    add.u64 %bptr, %w, %row_off;
    add.u64 %bptr, %bptr, %blk_off;
    ld.global.nc.b16 %hscale, [%bptr];
    cvt.f32.f16 %fscale, %hscale;

    cvt.u64.u32 %ioff, %lane;
    add.u64 %qptr, %bptr, 2;
    add.u64 %qptr, %qptr, %ioff;
    ld.global.nc.s8 %qs, [%qptr];
    cvt.rn.f32.s32 %fq, %qs;
    mul.rn.f32 %fout, %fscale, %fq;

    mul.wide.u32 %ioff, %idx, 4;
    add.u64 %optr, %out, %ioff;
    st.global.f32 [%optr], %fout;

EMB_DONE:
    ret;
}

// ============================================================================
// 2. rmsnorm_f32(out, x, weight, n, eps_bits)
// Grid: 1, Block: 256 (8 warps)
// ============================================================================
.visible .entry rmsnorm_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .u32 p_eps
)
{
    .shared .align 16 .f32 sm_rms[8];
    .reg .pred %p0;
    .reg .u32 %r_tid, %n, %i, %warp, %lane, %eps_u;
    .reg .f32 %ss, %v, %sh, %eps, %fn, %rms, %inv_rms, %wv, %ov;
    .reg .u64 %out, %x, %w, %off, %ptr, %sbase, %sptr;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %w, [p_w];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %eps_u, [p_eps];
    mov.b32 %eps, %eps_u;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %r_tid;
RMS_L1:
    setp.ge.u32 %p0, %i, %n;
    @%p0 bra RMS_L1_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %x, %off;
    ld.global.f32 %v, [%ptr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256;
    bra RMS_L1;
RMS_L1_END:

    shfl.sync.bfly.b32 %sh, %ss, 16, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 8, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 4, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 2, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 1, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;

    mov.u64 %sbase, sm_rms;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra RMS_SKIP_ST;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    st.shared.f32 [%sptr], %ss;
RMS_SKIP_ST:
    bar.sync 0;

    setp.eq.u32 %p0, %r_tid, 0;
    @!%p0 bra RMS_WAIT;
    ld.shared.f32 %ss, [%sbase];
    ld.shared.f32 %v, [%sbase + 4];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 8];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 12];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 16];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 20];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 24];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 28];
    add.f32 %ss, %ss, %v;

    cvt.rn.f32.u32 %fn, %n;
    div.rn.f32 %ss, %ss, %fn;
    add.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %rms, %ss;
    div.rn.f32 %inv_rms, 0f3f800000, %rms;
    st.shared.f32 [%sbase], %inv_rms;
RMS_WAIT:
    bar.sync 0;

    ld.shared.f32 %inv_rms, [%sbase];
    mov.u32 %i, %r_tid;
RMS_L2:
    setp.ge.u32 %p0, %i, %n;
    @%p0 bra RMS_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %x, %off;
    ld.global.f32 %v, [%ptr];
    add.u64 %ptr, %w, %off;
    ld.global.nc.f32 %wv, [%ptr];
    mul.rn.f32 %ov, %v, %inv_rms;
    mul.rn.f32 %ov, %ov, %wv;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %ov;
    add.u32 %i, %i, 256;
    bra RMS_L2;
RMS_DONE:
    ret;
}

// ============================================================================
// 2b. add_rmsnorm_f32(out, x, residual, weight, n, eps_bits)
// Fused: x[i] += residual[i]; out[i] = rmsnorm(x, weight)[i]
// Grid: 1, Block: 256 (8 warps)
// ============================================================================
.visible .entry add_rmsnorm_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_res,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .u32 p_eps
)
{
    .shared .align 16 .f32 sm_arms[8];
    .reg .pred %p0;
    .reg .u32 %r_tid, %n, %i, %warp, %lane, %eps_u;
    .reg .f32 %ss, %v, %rv, %sh, %eps, %fn, %rms, %inv_rms, %wv, %ov;
    .reg .u64 %out, %x, %res, %w, %off, %ptr, %sbase, %sptr;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %res, [p_res];
    ld.param.u64 %w, [p_w];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %eps_u, [p_eps];
    mov.b32 %eps, %eps_u;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %r_tid;
ARMS_L1:
    setp.ge.u32 %p0, %i, %n;
    @%p0 bra ARMS_L1_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %x, %off;
    ld.global.f32 %v, [%ptr];
    add.u64 %sptr, %res, %off;
    ld.global.f32 %rv, [%sptr];
    add.f32 %v, %v, %rv;
    st.global.f32 [%ptr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256;
    bra ARMS_L1;
ARMS_L1_END:

    shfl.sync.bfly.b32 %sh, %ss, 16, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 8, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 4, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 2, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 1, 31, 0xffffffff;
    add.f32 %ss, %ss, %sh;

    mov.u64 %sbase, sm_arms;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra ARMS_SKIP_ST;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    st.shared.f32 [%sptr], %ss;
ARMS_SKIP_ST:
    bar.sync 0;

    setp.eq.u32 %p0, %r_tid, 0;
    @!%p0 bra ARMS_WAIT;
    ld.shared.f32 %ss, [%sbase];
    ld.shared.f32 %v, [%sbase + 4];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 8];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 12];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 16];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 20];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 24];
    add.f32 %ss, %ss, %v;
    ld.shared.f32 %v, [%sbase + 28];
    add.f32 %ss, %ss, %v;

    cvt.rn.f32.u32 %fn, %n;
    div.rn.f32 %ss, %ss, %fn;
    add.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %rms, %ss;
    div.rn.f32 %inv_rms, 0f3f800000, %rms;
    st.shared.f32 [%sbase], %inv_rms;
ARMS_WAIT:
    bar.sync 0;

    ld.shared.f32 %inv_rms, [%sbase];
    mov.u32 %i, %r_tid;
ARMS_L2:
    setp.ge.u32 %p0, %i, %n;
    @%p0 bra ARMS_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %x, %off;
    ld.global.f32 %v, [%ptr];
    add.u64 %ptr, %w, %off;
    ld.global.nc.f32 %wv, [%ptr];
    mul.rn.f32 %ov, %v, %inv_rms;
    mul.rn.f32 %ov, %ov, %wv;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %ov;
    add.u32 %i, %i, 256;
    bra ARMS_L2;
ARMS_DONE:
    ret;
}

// ============================================================================
// 3. matvec_q8_0(W, x, y, in_dim, out_dim)
// 2-row tiled per warp, 4 warps (128 threads) = 8 output rows per CTA.
// Each warp processes 2 Q8_0 blocks (64 elems) per iter using v2.f32 + u16.
// Grid: (out_dim + 7) / 8, Block: 128
// ============================================================================
.visible .entry matvec_q8_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_in,
    .param .u32 p_out
)
{
    .reg .pred %p0, %p_r1;
    .reg .u32 %r_tid, %r_ctaid, %warp, %lane, %hw, %sl, %row0, %row1, %in_d, %out_d, %nblk, %row_bytes, %b;
    .reg .u32 %pair, %x_el;
    .reg .s32 %q0, %q1;
    .reg .b16 %hd;
    .reg .f32 %fd, %fq0, %fq1, %fx0, %fx1, %t, %acc0, %acc1, %sh;
    .reg .u64 %w, %x, %y, %row_off, %rb64, %bptr0, %bptr1, %qptr0, %qptr1, %xptr, %yptr, %off;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %y, [p_y];
    ld.param.u32 %in_d, [p_in];
    ld.param.u32 %out_d, [p_out];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %hw, %lane, 4;
    and.b32 %sl, %lane, 15;

    shl.b32 %row0, %warp, 1;
    mad.lo.u32 %row0, %r_ctaid, 8, %row0;
    setp.ge.u32 %p0, %row0, %out_d;
    @%p0 bra MV_DONE;

    add.u32 %row1, %row0, 1;
    setp.lt.u32 %p_r1, %row1, %out_d;

    shr.u32 %nblk, %in_d, 5;
    mul.lo.u32 %row_bytes, %nblk, 34;
    cvt.u64.u32 %rb64, %row_bytes;
    mul.wide.u32 %row_off, %row0, %row_bytes;

    add.u64 %bptr0, %w, %row_off;
    mul.wide.u32 %off, %hw, 34;
    add.u64 %bptr0, %bptr0, %off;
    add.u64 %bptr1, %bptr0, %rb64;

    shl.b32 %x_el, %sl, 1;
    cvt.u64.u32 %off, %x_el;
    add.u64 %qptr0, %bptr0, 2;
    add.u64 %qptr0, %qptr0, %off;
    add.u64 %qptr1, %bptr1, 2;
    add.u64 %qptr1, %qptr1, %off;

    mad.lo.u32 %x_el, %hw, 32, %x_el;
    mul.wide.u32 %off, %x_el, 4;
    add.u64 %xptr, %x, %off;

    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.u32 %b, 0;
MV_LOOP:
    setp.ge.u32 %p0, %b, %nblk;
    @%p0 bra MV_REDUCE;

    ld.global.nc.v2.f32 {%fx0, %fx1}, [%xptr];

    ld.global.nc.b16 %hd, [%bptr0];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %pair, [%qptr0];
    bfe.s32 %q0, %pair, 0, 8;
    bfe.s32 %q1, %pair, 8, 8;
    cvt.rn.f32.s32 %fq0, %q0;
    cvt.rn.f32.s32 %fq1, %q1;
    mul.rn.f32 %t, %fq0, %fx0;
    fma.rn.f32 %t, %fq1, %fx1, %t;
    fma.rn.f32 %acc0, %fd, %t, %acc0;

    @!%p_r1 bra MV_NEXT;
    ld.global.nc.b16 %hd, [%bptr1];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %pair, [%qptr1];
    bfe.s32 %q0, %pair, 0, 8;
    bfe.s32 %q1, %pair, 8, 8;
    cvt.rn.f32.s32 %fq0, %q0;
    cvt.rn.f32.s32 %fq1, %q1;
    mul.rn.f32 %t, %fq0, %fx0;
    fma.rn.f32 %t, %fq1, %fx1, %t;
    fma.rn.f32 %acc1, %fd, %t, %acc1;

MV_NEXT:
    add.u64 %bptr0, %bptr0, 68;
    add.u64 %qptr0, %qptr0, 68;
    add.u64 %bptr1, %bptr1, 68;
    add.u64 %qptr1, %qptr1, 68;
    add.u64 %xptr, %xptr, 256;
    add.u32 %b, %b, 2;
    bra MV_LOOP;

MV_REDUCE:
    shfl.sync.bfly.b32 %sh, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 8, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 4, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 2, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 1, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;

    shfl.sync.bfly.b32 %sh, %acc1, 16, 31, 0xffffffff; add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 8, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 4, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 2, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 1, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra MV_DONE;
    mul.wide.u32 %off, %row0, 4;
    add.u64 %yptr, %y, %off;
    st.global.f32 [%yptr], %acc0;
    @%p_r1 st.global.f32 [%yptr + 4], %acc1;

MV_DONE:
    ret;
}

// ============================================================================
// 3b. matvec_qkv_q8_0(Wq, Wk, Wv, x, q, k, v, in_dim, q_dim, kv_dim)
// Fused Q, K, V projections in ONE launch! 2-row tiled per warp, 2 blocks/iter.
// Grid: (q_dim + 2*kv_dim + 7) / 8, Block: 128
// ============================================================================
.visible .entry matvec_qkv_q8_0(
    .param .u64 p_wq,
    .param .u64 p_wk,
    .param .u64 p_wv,
    .param .u64 p_x,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_in,
    .param .u32 p_qd,
    .param .u32 p_kvd
)
{
    .reg .pred %p0, %p1;
    .reg .u32 %r_tid, %r_ctaid, %warp, %lane, %hw, %sl, %g_row, %l_row, %in_d, %qd, %kvd, %q_plus_k, %tot;
    .reg .u32 %nblk, %row_bytes, %b, %pair, %x_el;
    .reg .s32 %q0, %q1;
    .reg .b16 %hd;
    .reg .f32 %fd, %fq0, %fq1, %fx0, %fx1, %t, %acc0, %acc1, %sh;
    .reg .u64 %w, %y, %x, %row_off, %rb64, %bptr0, %bptr1, %qptr0, %qptr1, %xptr, %yptr, %off;

    ld.param.u32 %in_d, [p_in];
    ld.param.u32 %qd, [p_qd];
    ld.param.u32 %kvd, [p_kvd];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %hw, %lane, 4;
    and.b32 %sl, %lane, 15;

    shl.b32 %g_row, %warp, 1;
    mad.lo.u32 %g_row, %r_ctaid, 8, %g_row;
    add.u32 %q_plus_k, %qd, %kvd;
    add.u32 %tot, %q_plus_k, %kvd;
    setp.ge.u32 %p0, %g_row, %tot;
    @%p0 bra QKV_DONE;

    setp.lt.u32 %p0, %g_row, %qd;
    @%p0 bra QKV_USE_Q;
    setp.lt.u32 %p1, %g_row, %q_plus_k;
    @%p1 bra QKV_USE_K;

    ld.param.u64 %w, [p_wv];
    ld.param.u64 %y, [p_v];
    sub.u32 %l_row, %g_row, %q_plus_k;
    bra QKV_RUN;

QKV_USE_Q:
    ld.param.u64 %w, [p_wq];
    ld.param.u64 %y, [p_q];
    mov.u32 %l_row, %g_row;
    bra QKV_RUN;

QKV_USE_K:
    ld.param.u64 %w, [p_wk];
    ld.param.u64 %y, [p_k];
    sub.u32 %l_row, %g_row, %qd;

QKV_RUN:
    ld.param.u64 %x, [p_x];
    shr.u32 %nblk, %in_d, 5;
    mul.lo.u32 %row_bytes, %nblk, 34;
    cvt.u64.u32 %rb64, %row_bytes;
    mul.wide.u32 %row_off, %l_row, %row_bytes;

    add.u64 %bptr0, %w, %row_off;
    mul.wide.u32 %off, %hw, 34;
    add.u64 %bptr0, %bptr0, %off;
    add.u64 %bptr1, %bptr0, %rb64;

    shl.b32 %x_el, %sl, 1;
    cvt.u64.u32 %off, %x_el;
    add.u64 %qptr0, %bptr0, 2;
    add.u64 %qptr0, %qptr0, %off;
    add.u64 %qptr1, %bptr1, 2;
    add.u64 %qptr1, %qptr1, %off;

    mad.lo.u32 %x_el, %hw, 32, %x_el;
    mul.wide.u32 %off, %x_el, 4;
    add.u64 %xptr, %x, %off;

    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.u32 %b, 0;
QKV_LOOP:
    setp.ge.u32 %p0, %b, %nblk;
    @%p0 bra QKV_REDUCE;

    ld.global.nc.v2.f32 {%fx0, %fx1}, [%xptr];

    ld.global.nc.b16 %hd, [%bptr0];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %pair, [%qptr0];
    bfe.s32 %q0, %pair, 0, 8;
    bfe.s32 %q1, %pair, 8, 8;
    cvt.rn.f32.s32 %fq0, %q0;
    cvt.rn.f32.s32 %fq1, %q1;
    mul.rn.f32 %t, %fq0, %fx0;
    fma.rn.f32 %t, %fq1, %fx1, %t;
    fma.rn.f32 %acc0, %fd, %t, %acc0;

    ld.global.nc.b16 %hd, [%bptr1];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %pair, [%qptr1];
    bfe.s32 %q0, %pair, 0, 8;
    bfe.s32 %q1, %pair, 8, 8;
    cvt.rn.f32.s32 %fq0, %q0;
    cvt.rn.f32.s32 %fq1, %q1;
    mul.rn.f32 %t, %fq0, %fx0;
    fma.rn.f32 %t, %fq1, %fx1, %t;
    fma.rn.f32 %acc1, %fd, %t, %acc1;

    add.u64 %bptr0, %bptr0, 68;
    add.u64 %qptr0, %qptr0, 68;
    add.u64 %bptr1, %bptr1, 68;
    add.u64 %qptr1, %qptr1, 68;
    add.u64 %xptr, %xptr, 256;
    add.u32 %b, %b, 2;
    bra QKV_LOOP;

QKV_REDUCE:
    shfl.sync.bfly.b32 %sh, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 8, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 4, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 2, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;
    shfl.sync.bfly.b32 %sh, %acc0, 1, 31, 0xffffffff;  add.f32 %acc0, %acc0, %sh;

    shfl.sync.bfly.b32 %sh, %acc1, 16, 31, 0xffffffff; add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 8, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 4, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 2, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;
    shfl.sync.bfly.b32 %sh, %acc1, 1, 31, 0xffffffff;  add.f32 %acc1, %acc1, %sh;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra QKV_DONE;
    mul.wide.u32 %off, %l_row, 4;
    add.u64 %yptr, %y, %off;
    st.global.f32 [%yptr], %acc0;
    st.global.f32 [%yptr + 4], %acc1;

QKV_DONE:
    ret;
}

// ============================================================================
// 3c. matvec_gate_up_swiglu_q8_0(W_gate, W_up, x, out_gate, in_dim, d_ff)
// Fused Gate + Up + SwiGLU in ONE launch! 2 Q8_0 blocks/iter (v2.f32).
// Grid: (d_ff + 3) / 4, Block: 128
// ============================================================================
.visible .entry matvec_gate_up_swiglu_q8_0(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_in,
    .param .u32 p_dff
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %warp, %lane, %hw, %sl, %row, %in_d, %dff, %nblk, %row_bytes, %b, %pair, %x_el;
    .reg .s32 %q0, %q1;
    .reg .b16 %hd;
    .reg .f32 %fd, %fq0, %fq1, %fx0, %fx1, %t, %acc_g, %acc_u, %sh, %ng, %e, %denom, %silu;
    .reg .u64 %wg, %wu, %x, %out, %row_off, %bg, %bu, %qg, %qu, %xptr, %optr, %off;

    ld.param.u64 %wg, [p_wg];
    ld.param.u64 %wu, [p_wu];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %out, [p_out];
    ld.param.u32 %in_d, [p_in];
    ld.param.u32 %dff, [p_dff];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %hw, %lane, 4;
    and.b32 %sl, %lane, 15;

    mad.lo.u32 %row, %r_ctaid, 4, %warp;
    setp.ge.u32 %p0, %row, %dff;
    @%p0 bra GUS_DONE;

    shr.u32 %nblk, %in_d, 5;
    mul.lo.u32 %row_bytes, %nblk, 34;
    mul.wide.u32 %row_off, %row, %row_bytes;

    mul.wide.u32 %off, %hw, 34;
    add.u64 %bg, %wg, %row_off;
    add.u64 %bg, %bg, %off;
    add.u64 %bu, %wu, %row_off;
    add.u64 %bu, %bu, %off;

    shl.b32 %x_el, %sl, 1;
    cvt.u64.u32 %off, %x_el;
    add.u64 %qg, %bg, 2;
    add.u64 %qg, %qg, %off;
    add.u64 %qu, %bu, 2;
    add.u64 %qu, %qu, %off;

    mad.lo.u32 %x_el, %hw, 32, %x_el;
    mul.wide.u32 %off, %x_el, 4;
    add.u64 %xptr, %x, %off;

    mov.f32 %acc_g, 0f00000000;
    mov.f32 %acc_u, 0f00000000;
    mov.u32 %b, 0;
GUS_LOOP:
    setp.ge.u32 %p0, %b, %nblk;
    @%p0 bra GUS_REDUCE;

    ld.global.nc.v2.f32 {%fx0, %fx1}, [%xptr];

    ld.global.nc.b16 %hd, [%bg];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %pair, [%qg];
    bfe.s32 %q0, %pair, 0, 8;
    bfe.s32 %q1, %pair, 8, 8;
    cvt.rn.f32.s32 %fq0, %q0;
    cvt.rn.f32.s32 %fq1, %q1;
    mul.rn.f32 %t, %fq0, %fx0;
    fma.rn.f32 %t, %fq1, %fx1, %t;
    fma.rn.f32 %acc_g, %fd, %t, %acc_g;

    ld.global.nc.b16 %hd, [%bu];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %pair, [%qu];
    bfe.s32 %q0, %pair, 0, 8;
    bfe.s32 %q1, %pair, 8, 8;
    cvt.rn.f32.s32 %fq0, %q0;
    cvt.rn.f32.s32 %fq1, %q1;
    mul.rn.f32 %t, %fq0, %fx0;
    fma.rn.f32 %t, %fq1, %fx1, %t;
    fma.rn.f32 %acc_u, %fd, %t, %acc_u;

    add.u64 %bg, %bg, 68;
    add.u64 %qg, %qg, 68;
    add.u64 %bu, %bu, 68;
    add.u64 %qu, %qu, 68;
    add.u64 %xptr, %xptr, 256;
    add.u32 %b, %b, 2;
    bra GUS_LOOP;

GUS_REDUCE:
    shfl.sync.bfly.b32 %sh, %acc_g, 16, 31, 0xffffffff; add.f32 %acc_g, %acc_g, %sh;
    shfl.sync.bfly.b32 %sh, %acc_g, 8, 31, 0xffffffff;  add.f32 %acc_g, %acc_g, %sh;
    shfl.sync.bfly.b32 %sh, %acc_g, 4, 31, 0xffffffff;  add.f32 %acc_g, %acc_g, %sh;
    shfl.sync.bfly.b32 %sh, %acc_g, 2, 31, 0xffffffff;  add.f32 %acc_g, %acc_g, %sh;
    shfl.sync.bfly.b32 %sh, %acc_g, 1, 31, 0xffffffff;  add.f32 %acc_g, %acc_g, %sh;

    shfl.sync.bfly.b32 %sh, %acc_u, 16, 31, 0xffffffff; add.f32 %acc_u, %acc_u, %sh;
    shfl.sync.bfly.b32 %sh, %acc_u, 8, 31, 0xffffffff;  add.f32 %acc_u, %acc_u, %sh;
    shfl.sync.bfly.b32 %sh, %acc_u, 4, 31, 0xffffffff;  add.f32 %acc_u, %acc_u, %sh;
    shfl.sync.bfly.b32 %sh, %acc_u, 2, 31, 0xffffffff;  add.f32 %acc_u, %acc_u, %sh;
    shfl.sync.bfly.b32 %sh, %acc_u, 1, 31, 0xffffffff;  add.f32 %acc_u, %acc_u, %sh;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra GUS_DONE;

    neg.f32 %ng, %acc_g;
    mul.rn.f32 %ng, %ng, 0f3fb8aa3b;
    ex2.approx.f32 %e, %ng;
    add.f32 %denom, %e, 0f3f800000;
    div.rn.f32 %silu, %acc_g, %denom;
    mul.rn.f32 %silu, %silu, %acc_u;

    mul.wide.u32 %off, %row, 4;
    add.u64 %optr, %out, %off;
    st.global.f32 [%optr], %silu;

GUS_DONE:
    ret;
}

// ============================================================================
// 4. qk_norm_rope_kv_store(q, k, v, q_norm_w, k_norm_w, k_cache, v_cache,
//                          rope_cos, rope_sin, n_heads, tok_pos_ptr,
//                          kv_pos_stride, kv_head_stride, eps_bits)
// Reads pos = u32 [tok_pos_ptr + 4] (CUDA-Graph-friendly!)
// Grid: n_heads + n_kv_heads, Block: 128 (head_dim=128)
// ============================================================================
.visible .entry qk_norm_rope_kv_store(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_rcos,
    .param .u64 p_rsin,
    .param .u32 p_nh,
    .param .u64 p_tp,
    .param .u64 p_kps,
    .param .u64 p_khs,
    .param .u32 p_eps
)
{
    .shared .align 16 .f32 sm_vec[128];
    .shared .align 16 .f32 sm_ws[4];
    .reg .pred %p_is_q, %p0;
    .reg .u32 %r_tid, %r_ctaid, %warp, %lane, %nh, %pos, %hidx, %eps_u, %ro_idx;
    .reg .b16 %h0, %h1;
    .reg .f32 %val, %sq, %sh, %s0, %s1, %s2, %s3, %eps, %rms, %inv_rms, %nw;
    .reg .f32 %x0, %x1, %c, %s, %r0, %r1, %neg_s, %vv;
    .reg .u64 %q, %k, %v, %qn, %kn, %kc, %vc, %rcos, %rsin, %tp, %kps, %khs;
    .reg .u64 %vec_base, %nw_base, %off, %ptr, %sbase, %sptr, %wbase, %kdst, %vdst, %tmp;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %v, [p_v];
    ld.param.u64 %qn, [p_qn];
    ld.param.u64 %kn, [p_kn];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %rcos, [p_rcos];
    ld.param.u64 %rsin, [p_rsin];
    ld.param.u32 %nh, [p_nh];
    ld.param.u64 %tp, [p_tp];
    ld.global.u32 %pos, [%tp + 4];
    ld.param.u64 %kps, [p_kps];
    ld.param.u64 %khs, [p_khs];
    ld.param.u32 %eps_u, [p_eps];
    mov.b32 %eps, %eps_u;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    setp.lt.u32 %p_is_q, %r_ctaid, %nh;
    @%p_is_q bra QKR_SETUP_Q;

    sub.u32 %hidx, %r_ctaid, %nh;
    mul.wide.u32 %off, %hidx, 512;
    add.u64 %vec_base, %k, %off;
    mov.u64 %nw_base, %kn;
    bra QKR_NORM;

QKR_SETUP_Q:
    mov.u32 %hidx, %r_ctaid;
    mul.wide.u32 %off, %hidx, 512;
    add.u64 %vec_base, %q, %off;
    mov.u64 %nw_base, %qn;

QKR_NORM:
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %vec_base, %off;
    ld.global.f32 %val, [%ptr];
    mul.rn.f32 %sq, %val, %val;

    shfl.sync.bfly.b32 %sh, %sq, 16, 31, 0xffffffff;
    add.f32 %sq, %sq, %sh;
    shfl.sync.bfly.b32 %sh, %sq, 8, 31, 0xffffffff;
    add.f32 %sq, %sq, %sh;
    shfl.sync.bfly.b32 %sh, %sq, 4, 31, 0xffffffff;
    add.f32 %sq, %sq, %sh;
    shfl.sync.bfly.b32 %sh, %sq, 2, 31, 0xffffffff;
    add.f32 %sq, %sq, %sh;
    shfl.sync.bfly.b32 %sh, %sq, 1, 31, 0xffffffff;
    add.f32 %sq, %sq, %sh;

    mov.u64 %wbase, sm_ws;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra QKR_SKIP_W;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %wbase, %off;
    st.shared.f32 [%sptr], %sq;
QKR_SKIP_W:
    bar.sync 0;

    ld.shared.f32 %s0, [%wbase];
    ld.shared.f32 %s1, [%wbase + 4];
    ld.shared.f32 %s2, [%wbase + 8];
    ld.shared.f32 %s3, [%wbase + 12];
    add.f32 %s0, %s0, %s1;
    add.f32 %s2, %s2, %s3;
    add.f32 %s0, %s0, %s2;
    mul.rn.f32 %s0, %s0, 0f3c000000;
    add.f32 %s0, %s0, %eps;
    sqrt.rn.f32 %rms, %s0;
    div.rn.f32 %inv_rms, 0f3f800000, %rms;

    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %nw_base, %off;
    ld.global.nc.f32 %nw, [%ptr];
    mul.rn.f32 %val, %val, %inv_rms;
    mul.rn.f32 %val, %val, %nw;

    mov.u64 %sbase, sm_vec;
    add.u64 %sptr, %sbase, %off;
    st.shared.f32 [%sptr], %val;
    bar.sync 0;

    setp.ge.u32 %p0, %r_tid, 64;
    @%p0 bra QKR_AFTER_ROPE;

    ld.shared.f32 %x0, [%sptr];
    ld.shared.f32 %x1, [%sptr + 256];

    mad.lo.u32 %ro_idx, %pos, 64, %r_tid;
    mul.wide.u32 %off, %ro_idx, 4;
    add.u64 %ptr, %rcos, %off;
    ld.global.nc.f32 %c, [%ptr];
    add.u64 %ptr, %rsin, %off;
    ld.global.nc.f32 %s, [%ptr];

    neg.f32 %neg_s, %s;
    mul.rn.f32 %r0, %x0, %c;
    fma.rn.f32 %r0, %x1, %neg_s, %r0;
    mul.rn.f32 %r1, %x0, %s;
    fma.rn.f32 %r1, %x1, %c, %r1;

    @%p_is_q bra QKR_STORE_Q;

    cvt.u64.u32 %tmp, %hidx;
    mul.lo.u64 %kdst, %tmp, %khs;
    cvt.u64.u32 %tmp, %pos;
    mad.lo.u64 %kdst, %tmp, %kps, %kdst;
    add.u64 %kdst, %kc, %kdst;
    mul.wide.u32 %off, %r_tid, 2;
    add.u64 %kdst, %kdst, %off;
    cvt.rn.f16.f32 %h0, %r0;
    cvt.rn.f16.f32 %h1, %r1;
    st.global.b16 [%kdst], %h0;
    st.global.b16 [%kdst + 128], %h1;
    bra QKR_AFTER_ROPE;

QKR_STORE_Q:
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %vec_base, %off;
    st.global.f32 [%ptr], %r0;
    st.global.f32 [%ptr + 256], %r1;

QKR_AFTER_ROPE:
    @%p_is_q bra QKR_DONE;

    mul.wide.u32 %off, %hidx, 512;
    add.u64 %ptr, %v, %off;
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %ptr, %off;
    ld.global.f32 %vv, [%ptr];
    cvt.rn.f16.f32 %h0, %vv;

    cvt.u64.u32 %tmp, %hidx;
    mul.lo.u64 %vdst, %tmp, %khs;
    cvt.u64.u32 %tmp, %pos;
    mad.lo.u64 %vdst, %tmp, %kps, %vdst;
    add.u64 %vdst, %vc, %vdst;
    mul.wide.u32 %off, %r_tid, 2;
    add.u64 %vdst, %vdst, %off;
    st.global.b16 [%vdst], %h0;

QKR_DONE:
    ret;
}

// ============================================================================
// 5. gqa_attention_fp16(q, k_cache, v_cache, attn_out, gqa_ratio, tok_pos_ptr,
//                       kv_pos_stride, kv_head_stride, scale_bits)
// Reads pos = u32 [tok_pos_ptr + 4] (CUDA-Graph-friendly!)
// Grid: n_heads, Block: 128 (4 warps)
// ============================================================================
.visible .entry gqa_attention_fp16(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_gqa,
    .param .u64 p_tp,
    .param .u64 p_kps,
    .param .u64 p_khs,
    .param .u32 p_scale
)
{
    .shared .align 16 .f32 sm_o[512];
    .shared .align 16 .f32 sm_m[4];
    .shared .align 16 .f32 sm_l[4];
    .reg .pred %p0, %p1;
    .reg .u32 %r_tid, %qh, %warp, %lane, %gqa, %kh, %pos, %t, %scale_u, %widx;
    .reg .b16 %hk0, %hk1, %hk2, %hk3, %hv0, %hv1, %hv2, %hv3;
    .reg .f32 %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %o0, %o1, %o2, %o3, %dot, %sh, %score, %scale;
    .reg .f32 %m, %m_new, %l_sum, %diff, %alpha, %p_val;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %m_all;
    .reg .f32 %w0, %w1, %w2, %w3, %l_all, %acc, %ov;
    .reg .u64 %q, %kc, %vc, %out, %tp, %kps, %khs, %qptr, %kbase, %vbase, %kptr, %vptr, %off, %tmp;
    .reg .u64 %so_base, %sm_base, %sl_base, %sptr, %optr;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %out, [p_out];
    ld.param.u32 %gqa, [p_gqa];
    ld.param.u64 %tp, [p_tp];
    ld.global.u32 %pos, [%tp + 4];
    ld.param.u64 %kps, [p_kps];
    ld.param.u64 %khs, [p_khs];
    ld.param.u32 %scale_u, [p_scale];
    mov.b32 %scale, %scale_u;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %qh, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    div.u32 %kh, %qh, %gqa;

    mul.wide.u32 %off, %qh, 512;
    add.u64 %qptr, %q, %off;
    mul.wide.u32 %off, %lane, 4;
    add.u64 %qptr, %qptr, %off;
    ld.global.nc.f32 %q0, [%qptr];
    ld.global.nc.f32 %q1, [%qptr + 128];
    ld.global.nc.f32 %q2, [%qptr + 256];
    ld.global.nc.f32 %q3, [%qptr + 384];

    cvt.u64.u32 %tmp, %kh;
    mul.lo.u64 %off, %tmp, %khs;
    mul.wide.u32 %tmp, %lane, 2;
    add.u64 %off, %off, %tmp;
    add.u64 %kbase, %kc, %off;
    add.u64 %vbase, %vc, %off;

    mov.f32 %m, 0fff800000;
    mov.f32 %l_sum, 0f00000000;
    mov.f32 %o0, 0f00000000;
    mov.f32 %o1, 0f00000000;
    mov.f32 %o2, 0f00000000;
    mov.f32 %o3, 0f00000000;

    mov.u32 %t, %warp;
ATTN_LOOP:
    setp.gt.u32 %p0, %t, %pos;
    @%p0 bra ATTN_MERGE;

    cvt.u64.u32 %tmp, %t;
    mul.lo.u64 %off, %tmp, %kps;
    add.u64 %kptr, %kbase, %off;
    add.u64 %vptr, %vbase, %off;

    ld.global.nc.b16 %hk0, [%kptr];
    ld.global.nc.b16 %hk1, [%kptr + 64];
    ld.global.nc.b16 %hk2, [%kptr + 128];
    ld.global.nc.b16 %hk3, [%kptr + 192];
    cvt.f32.f16 %k0, %hk0;
    cvt.f32.f16 %k1, %hk1;
    cvt.f32.f16 %k2, %hk2;
    cvt.f32.f16 %k3, %hk3;

    mul.rn.f32 %dot, %q0, %k0;
    fma.rn.f32 %dot, %q1, %k1, %dot;
    fma.rn.f32 %dot, %q2, %k2, %dot;
    fma.rn.f32 %dot, %q3, %k3, %dot;

    shfl.sync.bfly.b32 %sh, %dot, 16, 31, 0xffffffff; add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 8, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 4, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 2, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 1, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;

    mul.rn.f32 %score, %dot, %scale;
    max.f32 %m_new, %m, %score;

    sub.f32 %diff, %m, %m_new;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;

    sub.f32 %diff, %score, %m_new;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %p_val, %diff;

    fma.rn.f32 %l_sum, %l_sum, %alpha, %p_val;

    ld.global.nc.b16 %hv0, [%vptr];
    ld.global.nc.b16 %hv1, [%vptr + 64];
    ld.global.nc.b16 %hv2, [%vptr + 128];
    ld.global.nc.b16 %hv3, [%vptr + 192];
    cvt.f32.f16 %v0, %hv0;
    cvt.f32.f16 %v1, %hv1;
    cvt.f32.f16 %v2, %hv2;
    cvt.f32.f16 %v3, %hv3;

    mul.rn.f32 %o0, %o0, %alpha; fma.rn.f32 %o0, %p_val, %v0, %o0;
    mul.rn.f32 %o1, %o1, %alpha; fma.rn.f32 %o1, %p_val, %v1, %o1;
    mul.rn.f32 %o2, %o2, %alpha; fma.rn.f32 %o2, %p_val, %v2, %o2;
    mul.rn.f32 %o3, %o3, %alpha; fma.rn.f32 %o3, %p_val, %v3, %o3;

    mov.f32 %m, %m_new;
    add.u32 %t, %t, 4;
    bra ATTN_LOOP;

ATTN_MERGE:
    mov.u64 %so_base, sm_o;
    mov.u64 %sm_base, sm_m;
    mov.u64 %sl_base, sm_l;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra ATTN_ST_O;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sm_base, %off;
    st.shared.f32 [%sptr], %m;
    add.u64 %sptr, %sl_base, %off;
    st.shared.f32 [%sptr], %l_sum;
ATTN_ST_O:
    mad.lo.u32 %widx, %warp, 128, %lane;
    mul.wide.u32 %off, %widx, 4;
    add.u64 %sptr, %so_base, %off;
    st.shared.f32 [%sptr], %o0;
    st.shared.f32 [%sptr + 128], %o1;
    st.shared.f32 [%sptr + 256], %o2;
    st.shared.f32 [%sptr + 384], %o3;
    bar.sync 0;

    ld.shared.f32 %m0, [%sm_base];
    ld.shared.f32 %m1, [%sm_base + 4];
    ld.shared.f32 %m2, [%sm_base + 8];
    ld.shared.f32 %m3, [%sm_base + 12];
    ld.shared.f32 %l0, [%sl_base];
    ld.shared.f32 %l1, [%sl_base + 4];
    ld.shared.f32 %l2, [%sl_base + 8];
    ld.shared.f32 %l3, [%sl_base + 12];

    max.f32 %m_all, %m0, %m1;
    max.f32 %m_all, %m_all, %m2;
    max.f32 %m_all, %m_all, %m3;

    sub.f32 %diff, %m0, %m_all; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %w0, %diff;
    setp.gt.f32 %p1, %l0, 0f00000000; selp.f32 %w0, %w0, 0f00000000, %p1;

    sub.f32 %diff, %m1, %m_all; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %w1, %diff;
    setp.gt.f32 %p1, %l1, 0f00000000; selp.f32 %w1, %w1, 0f00000000, %p1;

    sub.f32 %diff, %m2, %m_all; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %w2, %diff;
    setp.gt.f32 %p1, %l2, 0f00000000; selp.f32 %w2, %w2, 0f00000000, %p1;

    sub.f32 %diff, %m3, %m_all; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %w3, %diff;
    setp.gt.f32 %p1, %l3, 0f00000000; selp.f32 %w3, %w3, 0f00000000, %p1;

    mul.rn.f32 %l_all, %l0, %w0;
    fma.rn.f32 %l_all, %l1, %w1, %l_all;
    fma.rn.f32 %l_all, %l2, %w2, %l_all;
    fma.rn.f32 %l_all, %l3, %w3, %l_all;

    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %sptr, %so_base, %off;
    ld.shared.f32 %ov, [%sptr];
    mul.rn.f32 %acc, %ov, %w0;
    ld.shared.f32 %ov, [%sptr + 512];
    fma.rn.f32 %acc, %ov, %w1, %acc;
    ld.shared.f32 %ov, [%sptr + 1024];
    fma.rn.f32 %acc, %ov, %w2, %acc;
    ld.shared.f32 %ov, [%sptr + 1536];
    fma.rn.f32 %acc, %ov, %w3, %acc;

    div.rn.f32 %acc, %acc, %l_all;

    mul.wide.u32 %off, %qh, 512;
    add.u64 %optr, %out, %off;
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %optr, %optr, %off;
    st.global.f32 [%optr], %acc;
    ret;
}

// ============================================================================
// 6. argmax_f32(logits, out_idx, n)
// Grid: 1, Block: 256 (8 warps)
// ============================================================================
.visible .entry argmax_f32(
    .param .u64 p_logits,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .shared .align 16 .f32 sm_bv[8];
    .shared .align 16 .u32 sm_bi[8];
    .reg .pred %p0, %p_gt;
    .reg .u32 %r_tid, %warp, %lane, %n, %i, %bi, %oi, %k;
    .reg .f32 %bv, %v, %ov;
    .reg .u64 %logits, %out, %off, %ptr, %sv_base, %si_base, %sptr;

    ld.param.u64 %logits, [p_logits];
    ld.param.u64 %out, [p_out];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    mov.f32 %bv, 0fff800000;
    mov.u32 %bi, 0;
    mov.u32 %i, %r_tid;
AM_LOOP:
    setp.ge.u32 %p0, %i, %n;
    @%p0 bra AM_WARP;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %logits, %off;
    ld.global.f32 %v, [%ptr];
    setp.gt.f32 %p_gt, %v, %bv;
    selp.f32 %bv, %v, %bv, %p_gt;
    selp.u32 %bi, %i, %bi, %p_gt;
    add.u32 %i, %i, 256;
    bra AM_LOOP;

AM_WARP:
    shfl.sync.bfly.b32 %ov, %bv, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %oi, %bi, 16, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %ov, %bv;
    selp.f32 %bv, %ov, %bv, %p_gt;
    selp.u32 %bi, %oi, %bi, %p_gt;

    shfl.sync.bfly.b32 %ov, %bv, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %oi, %bi, 8, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %ov, %bv;
    selp.f32 %bv, %ov, %bv, %p_gt;
    selp.u32 %bi, %oi, %bi, %p_gt;

    shfl.sync.bfly.b32 %ov, %bv, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %oi, %bi, 4, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %ov, %bv;
    selp.f32 %bv, %ov, %bv, %p_gt;
    selp.u32 %bi, %oi, %bi, %p_gt;

    shfl.sync.bfly.b32 %ov, %bv, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %oi, %bi, 2, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %ov, %bv;
    selp.f32 %bv, %ov, %bv, %p_gt;
    selp.u32 %bi, %oi, %bi, %p_gt;

    shfl.sync.bfly.b32 %ov, %bv, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %oi, %bi, 1, 31, 0xffffffff;
    setp.gt.f32 %p_gt, %ov, %bv;
    selp.f32 %bv, %ov, %bv, %p_gt;
    selp.u32 %bi, %oi, %bi, %p_gt;

    mov.u64 %sv_base, sm_bv;
    mov.u64 %si_base, sm_bi;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra AM_WAIT;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sv_base, %off;
    st.shared.f32 [%sptr], %bv;
    add.u64 %sptr, %si_base, %off;
    st.shared.u32 [%sptr], %bi;
AM_WAIT:
    bar.sync 0;

    setp.eq.u32 %p0, %r_tid, 0;
    @!%p0 bra AM_DONE;
    ld.shared.f32 %bv, [%sv_base];
    ld.shared.u32 %bi, [%si_base];
    mov.u32 %k, 1;
AM_FIN:
    setp.ge.u32 %p0, %k, 8;
    @%p0 bra AM_STORE;
    mul.wide.u32 %off, %k, 4;
    add.u64 %sptr, %sv_base, %off;
    ld.shared.f32 %ov, [%sptr];
    add.u64 %sptr, %si_base, %off;
    ld.shared.u32 %oi, [%sptr];
    setp.gt.f32 %p_gt, %ov, %bv;
    selp.f32 %bv, %ov, %bv, %p_gt;
    selp.u32 %bi, %oi, %bi, %p_gt;
    add.u32 %k, %k, 1;
    bra AM_FIN;

AM_STORE:
    st.global.u32 [%out], %bi;
AM_DONE:
    ret;
}

// ============================================================================
// 7. swiglu_f32(gate, up, n) -> gate[i] = silu(gate[i]) * up[i]
// Grid: (n + 255) / 256, Block: 256
// ============================================================================
.visible .entry swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %idx, %n;
    .reg .f32 %g, %u, %ng, %e, %d, %s;
    .reg .u64 %gate, %up, %off, %pg, %pu;

    ld.param.u64 %gate, [p_gate];
    ld.param.u64 %up, [p_up];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %idx, %r_ctaid, 256, %r_tid;
    setp.ge.u32 %p0, %idx, %n;
    @%p0 bra SWI_DONE;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %pg, %gate, %off;
    add.u64 %pu, %up, %off;
    ld.global.f32 %g, [%pg];
    ld.global.f32 %u, [%pu];

    neg.f32 %ng, %g;
    mul.rn.f32 %ng, %ng, 0f3fb8aa3b;
    ex2.approx.f32 %e, %ng;
    add.f32 %d, %e, 0f3f800000;
    div.rn.f32 %s, %g, %d;
    mul.rn.f32 %s, %s, %u;
    st.global.f32 [%pg], %s;

SWI_DONE:
    ret;
}

// ============================================================================
// 8. embed_q4_k(w_embd, out_x, tok_pos_ptr, d_model)
// Grid: d_model / 256, Block: 256 (1 thread per elem in Q4_K super-block)
// ============================================================================
.visible .entry embed_q4_k(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_tp,
    .param .u32 p_d
)
{
    .reg .pred %p0, %p_hi;
    .reg .u32 %r_tid, %sb, %tok, %d, %nsb, %row_bytes, %j, %lane, %chunk, %is_hi;
    .reg .u32 %qb, %q, %sc, %m, %b0, %b1, %b2, %tmp, %idx;
    .reg .b16 %hd, %hdmin;
    .reg .f32 %fd, %fdmin, %fsc, %fm, %fq, %val, %neg_m;
    .reg .u64 %w, %out, %tp, %row_off, %sb_off, %bptr, %ptr, %off;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %tp, [p_tp];
    ld.param.u32 %d, [p_d];
    ld.global.u32 %tok, [%tp];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %sb, %ctaid.x;

    shr.u32 %nsb, %d, 8;
    mul.lo.u32 %row_bytes, %nsb, 144;
    mul.wide.u32 %row_off, %tok, %row_bytes;
    mul.wide.u32 %sb_off, %sb, 144;
    add.u64 %bptr, %w, %row_off;
    add.u64 %bptr, %bptr, %sb_off;

    ld.global.nc.b16 %hd, [%bptr];
    ld.global.nc.b16 %hdmin, [%bptr + 2];
    cvt.f32.f16 %fd, %hd;
    cvt.f32.f16 %fdmin, %hdmin;

    shr.u32 %j, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %chunk, %j, 1;
    and.b32 %is_hi, %j, 1;

    // Load quant nibble
    mad.lo.u32 %tmp, %chunk, 32, %lane;
    cvt.u64.u32 %off, %tmp;
    add.u64 %ptr, %bptr, 16;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %qb, [%ptr];
    setp.ne.u32 %p_hi, %is_hi, 0;
    @%p_hi bra EQ4_HI;
    and.b32 %q, %qb, 15;
    bra EQ4_SC;
EQ4_HI:
    shr.u32 %q, %qb, 4;

EQ4_SC:
    setp.ge.u32 %p0, %j, 4;
    @%p0 bra EQ4_JGE4;
    cvt.u64.u32 %off, %j;
    add.u64 %ptr, %bptr, 4;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %b0, [%ptr];
    ld.global.nc.u8 %b1, [%ptr + 4];
    and.b32 %sc, %b0, 63;
    and.b32 %m, %b1, 63;
    bra EQ4_CALC;

EQ4_JGE4:
    cvt.u64.u32 %off, %j;
    add.u64 %ptr, %bptr, %off;
    ld.global.nc.u8 %b0, [%ptr];       // scales[j - 4] (at bptr + 4 + j - 4)
    ld.global.nc.u8 %b1, [%ptr + 4];   // scales[j]
    ld.global.nc.u8 %b2, [%ptr + 8];   // scales[j + 4]
    and.b32 %sc, %b2, 15;
    shr.u32 %tmp, %b0, 6;
    shl.b32 %tmp, %tmp, 4;
    or.b32 %sc, %sc, %tmp;
    shr.u32 %m, %b2, 4;
    shr.u32 %tmp, %b1, 6;
    shl.b32 %tmp, %tmp, 4;
    or.b32 %m, %m, %tmp;

EQ4_CALC:
    cvt.rn.f32.u32 %fsc, %sc;
    cvt.rn.f32.u32 %fm, %m;
    cvt.rn.f32.u32 %fq, %q;
    mul.rn.f32 %val, %fd, %fsc;
    mul.rn.f32 %val, %val, %fq;
    neg.f32 %neg_m, %fdmin;
    fma.rn.f32 %val, %neg_m, %fm, %val;

    mad.lo.u32 %idx, %sb, 256, %r_tid;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %val;
    ret;
}

// ============================================================================
// 9. matvec_q4_k(W, x, y, in_dim, out_dim)
// 1 warp (32 lanes) per output row, 4 warps (128 threads) = 4 rows per CTA.
// Each warp processes 1 Q4_K super-block (256 elems, 144 bytes) per iter.
// Grid: (out_dim + 3) / 4, Block: 128
// ============================================================================
.visible .entry matvec_q4_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_in,
    .param .u32 p_out
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %warp, %lane, %row, %in_d, %out_d, %nsb, %row_bytes, %sb;
    .reg .u32 %s0, %s1, %s2, %qb, %ql, %qh, %sc_l, %m_l, %sc_h, %m_h, %t0, %t1, %p_l, %p_h;
    .reg .b16 %hd, %hdmin;
    .reg .f32 %fd, %fdmin, %neg_dmin, %sum_d, %sum_m, %xl, %xh, %f0, %f1, %acc, %sh;
    .reg .u64 %w, %x, %y, %row_off, %bptr, %qptr, %xptr, %yptr, %off;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %y, [p_y];
    ld.param.u32 %in_d, [p_in];
    ld.param.u32 %out_d, [p_out];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %row, %r_ctaid, 4, %warp;
    setp.ge.u32 %p0, %row, %out_d;
    @%p0 bra Q4_DONE;

    shr.u32 %nsb, %in_d, 8;
    mul.lo.u32 %row_bytes, %nsb, 144;
    mul.wide.u32 %row_off, %row, %row_bytes;
    add.u64 %bptr, %w, %row_off;

    cvt.u64.u32 %off, %lane;
    add.u64 %qptr, %bptr, 16;
    add.u64 %qptr, %qptr, %off;

    mul.wide.u32 %off, %lane, 4;
    add.u64 %xptr, %x, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %sb, 0;
Q4_LOOP:
    setp.ge.u32 %p0, %sb, %nsb;
    @%p0 bra Q4_REDUCE;

    ld.global.nc.b16 %hd, [%bptr];
    ld.global.nc.b16 %hdmin, [%bptr + 2];
    cvt.f32.f16 %fd, %hd;
    cvt.f32.f16 %fdmin, %hdmin;
    neg.f32 %neg_dmin, %fdmin;

    ld.global.nc.u32 %s0, [%bptr + 4];
    ld.global.nc.u32 %s1, [%bptr + 8];
    ld.global.nc.u32 %s2, [%bptr + 12];

    mov.f32 %sum_d, 0f00000000;
    mov.f32 %sum_m, 0f00000000;

    // Chunk 0 (j=0, 1)
    bfe.u32 %sc_l, %s0, 0, 6;   bfe.u32 %m_l, %s1, 0, 6;
    bfe.u32 %sc_h, %s0, 8, 6;   bfe.u32 %m_h, %s1, 8, 6;
    ld.global.nc.u8 %qb, [%qptr];
    and.b32 %ql, %qb, 15;       shr.u32 %qh, %qb, 4;
    mul.lo.u32 %p_l, %sc_l, %ql; mul.lo.u32 %p_h, %sc_h, %qh;
    ld.global.nc.f32 %xl, [%xptr];
    ld.global.nc.f32 %xh, [%xptr + 128];
    cvt.rn.f32.u32 %f0, %p_l;   fma.rn.f32 %sum_d, %f0, %xl, %sum_d;
    cvt.rn.f32.u32 %f1, %p_h;   fma.rn.f32 %sum_d, %f1, %xh, %sum_d;
    cvt.rn.f32.u32 %f0, %m_l;   fma.rn.f32 %sum_m, %f0, %xl, %sum_m;
    cvt.rn.f32.u32 %f1, %m_h;   fma.rn.f32 %sum_m, %f1, %xh, %sum_m;

    // Chunk 1 (j=2, 3)
    bfe.u32 %sc_l, %s0, 16, 6;  bfe.u32 %m_l, %s1, 16, 6;
    bfe.u32 %sc_h, %s0, 24, 6;  bfe.u32 %m_h, %s1, 24, 6;
    ld.global.nc.u8 %qb, [%qptr + 32];
    and.b32 %ql, %qb, 15;       shr.u32 %qh, %qb, 4;
    mul.lo.u32 %p_l, %sc_l, %ql; mul.lo.u32 %p_h, %sc_h, %qh;
    ld.global.nc.f32 %xl, [%xptr + 256];
    ld.global.nc.f32 %xh, [%xptr + 384];
    cvt.rn.f32.u32 %f0, %p_l;   fma.rn.f32 %sum_d, %f0, %xl, %sum_d;
    cvt.rn.f32.u32 %f1, %p_h;   fma.rn.f32 %sum_d, %f1, %xh, %sum_d;
    cvt.rn.f32.u32 %f0, %m_l;   fma.rn.f32 %sum_m, %f0, %xl, %sum_m;
    cvt.rn.f32.u32 %f1, %m_h;   fma.rn.f32 %sum_m, %f1, %xh, %sum_m;

    // Chunk 2 (j=4, 5)
    bfe.u32 %t0, %s2, 0, 4;     bfe.u32 %t1, %s0, 6, 2;  shl.b32 %t1, %t1, 4; or.b32 %sc_l, %t0, %t1;
    bfe.u32 %t0, %s2, 4, 4;     bfe.u32 %t1, %s1, 6, 2;  shl.b32 %t1, %t1, 4; or.b32 %m_l, %t0, %t1;
    bfe.u32 %t0, %s2, 8, 4;     bfe.u32 %t1, %s0, 14, 2; shl.b32 %t1, %t1, 4; or.b32 %sc_h, %t0, %t1;
    bfe.u32 %t0, %s2, 12, 4;    bfe.u32 %t1, %s1, 14, 2; shl.b32 %t1, %t1, 4; or.b32 %m_h, %t0, %t1;
    ld.global.nc.u8 %qb, [%qptr + 64];
    and.b32 %ql, %qb, 15;       shr.u32 %qh, %qb, 4;
    mul.lo.u32 %p_l, %sc_l, %ql; mul.lo.u32 %p_h, %sc_h, %qh;
    ld.global.nc.f32 %xl, [%xptr + 512];
    ld.global.nc.f32 %xh, [%xptr + 640];
    cvt.rn.f32.u32 %f0, %p_l;   fma.rn.f32 %sum_d, %f0, %xl, %sum_d;
    cvt.rn.f32.u32 %f1, %p_h;   fma.rn.f32 %sum_d, %f1, %xh, %sum_d;
    cvt.rn.f32.u32 %f0, %m_l;   fma.rn.f32 %sum_m, %f0, %xl, %sum_m;
    cvt.rn.f32.u32 %f1, %m_h;   fma.rn.f32 %sum_m, %f1, %xh, %sum_m;

    // Chunk 3 (j=6, 7)
    bfe.u32 %t0, %s2, 16, 4;    bfe.u32 %t1, %s0, 22, 2; shl.b32 %t1, %t1, 4; or.b32 %sc_l, %t0, %t1;
    bfe.u32 %t0, %s2, 20, 4;    bfe.u32 %t1, %s1, 22, 2; shl.b32 %t1, %t1, 4; or.b32 %m_l, %t0, %t1;
    bfe.u32 %t0, %s2, 24, 4;    bfe.u32 %t1, %s0, 30, 2; shl.b32 %t1, %t1, 4; or.b32 %sc_h, %t0, %t1;
    bfe.u32 %t0, %s2, 28, 4;    bfe.u32 %t1, %s1, 30, 2; shl.b32 %t1, %t1, 4; or.b32 %m_h, %t0, %t1;
    ld.global.nc.u8 %qb, [%qptr + 96];
    and.b32 %ql, %qb, 15;       shr.u32 %qh, %qb, 4;
    mul.lo.u32 %p_l, %sc_l, %ql; mul.lo.u32 %p_h, %sc_h, %qh;
    ld.global.nc.f32 %xl, [%xptr + 768];
    ld.global.nc.f32 %xh, [%xptr + 896];
    cvt.rn.f32.u32 %f0, %p_l;   fma.rn.f32 %sum_d, %f0, %xl, %sum_d;
    cvt.rn.f32.u32 %f1, %p_h;   fma.rn.f32 %sum_d, %f1, %xh, %sum_d;
    cvt.rn.f32.u32 %f0, %m_l;   fma.rn.f32 %sum_m, %f0, %xl, %sum_m;
    cvt.rn.f32.u32 %f1, %m_h;   fma.rn.f32 %sum_m, %f1, %xh, %sum_m;

    fma.rn.f32 %acc, %fd, %sum_d, %acc;
    fma.rn.f32 %acc, %neg_dmin, %sum_m, %acc;

    add.u64 %bptr, %bptr, 144;
    add.u64 %qptr, %qptr, 144;
    add.u64 %xptr, %xptr, 1024;
    add.u32 %sb, %sb, 1;
    bra Q4_LOOP;

Q4_REDUCE:
    shfl.sync.bfly.b32 %sh, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 8, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 4, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 2, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 1, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra Q4_DONE;
    mul.wide.u32 %off, %row, 4;
    add.u64 %yptr, %y, %off;
    st.global.f32 [%yptr], %acc;

Q4_DONE:
    ret;
}

// ============================================================================
// 10. matvec_q6_k(W, x, y, in_dim, out_dim)
// 1 warp (32 lanes) per output row, 4 warps (128 threads) = 4 rows per CTA.
// Each warp processes 1 Q6_K super-block (256 elems, 210 bytes) per iter.
// Grid: (out_dim + 3) / 4, Block: 128
// ============================================================================
.visible .entry matvec_q6_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_in,
    .param .u32 p_out
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %warp, %lane, %is_b, %row, %in_d, %out_d, %nsb, %row_bytes, %sb;
    .reg .u32 %ql0, %ql1, %qh, %u0, %u1;
    .reg .s32 %q1, %q2, %q3, %q4, %sc0, %sc2, %sc4, %sc6, %prod;
    .reg .b16 %hd;
    .reg .f32 %fd, %sum_sb, %fx, %fp, %acc, %sh;
    .reg .u64 %w, %x, %y, %row_off, %bptr, %qlptr, %qhptr, %scptr, %xptr, %yptr, %off;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %y, [p_y];
    ld.param.u32 %in_d, [p_in];
    ld.param.u32 %out_d, [p_out];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %is_b, %lane, 4;  // 0 for lane 0..15, 1 for lane 16..31
    mad.lo.u32 %row, %r_ctaid, 4, %warp;
    setp.ge.u32 %p0, %row, %out_d;
    @%p0 bra Q6_DONE;

    shr.u32 %nsb, %in_d, 8;
    mul.lo.u32 %row_bytes, %nsb, 210;
    mul.wide.u32 %row_off, %row, %row_bytes;
    add.u64 %bptr, %w, %row_off;

    cvt.u64.u32 %off, %lane;
    add.u64 %qlptr, %bptr, %off;
    add.u64 %qhptr, %bptr, 128;
    add.u64 %qhptr, %qhptr, %off;

    cvt.u64.u32 %off, %is_b;
    add.u64 %scptr, %bptr, 192;
    add.u64 %scptr, %scptr, %off;

    mul.wide.u32 %off, %lane, 4;
    add.u64 %xptr, %x, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %sb, 0;
Q6_LOOP:
    setp.ge.u32 %p0, %sb, %nsb;
    @%p0 bra Q6_REDUCE;

    ld.global.nc.b16 %hd, [%bptr + 208];
    cvt.f32.f16 %fd, %hd;
    mov.f32 %sum_sb, 0f00000000;

    // Half 0 (elems 0..127)
    ld.global.nc.u8 %ql0, [%qlptr];
    ld.global.nc.u8 %ql1, [%qlptr + 32];
    ld.global.nc.u8 %qh, [%qhptr];
    ld.global.nc.s8 %sc0, [%scptr];
    ld.global.nc.s8 %sc2, [%scptr + 2];
    ld.global.nc.s8 %sc4, [%scptr + 4];
    ld.global.nc.s8 %sc6, [%scptr + 6];

    and.b32 %u0, %ql0, 15; bfe.u32 %u1, %qh, 0, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q1, %u0, 32;
    and.b32 %u0, %ql1, 15; bfe.u32 %u1, %qh, 2, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q2, %u0, 32;
    shr.u32 %u0, %ql0, 4;  bfe.u32 %u1, %qh, 4, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q3, %u0, 32;
    shr.u32 %u0, %ql1, 4;  bfe.u32 %u1, %qh, 6, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q4, %u0, 32;

    ld.global.nc.f32 %fx, [%xptr];       mul.lo.s32 %prod, %sc0, %q1; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;
    ld.global.nc.f32 %fx, [%xptr + 128]; mul.lo.s32 %prod, %sc2, %q2; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;
    ld.global.nc.f32 %fx, [%xptr + 256]; mul.lo.s32 %prod, %sc4, %q3; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;
    ld.global.nc.f32 %fx, [%xptr + 384]; mul.lo.s32 %prod, %sc6, %q4; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;

    // Half 1 (elems 128..255)
    ld.global.nc.u8 %ql0, [%qlptr + 64];
    ld.global.nc.u8 %ql1, [%qlptr + 96];
    ld.global.nc.u8 %qh, [%qhptr + 32];
    ld.global.nc.s8 %sc0, [%scptr + 8];
    ld.global.nc.s8 %sc2, [%scptr + 10];
    ld.global.nc.s8 %sc4, [%scptr + 12];
    ld.global.nc.s8 %sc6, [%scptr + 14];

    and.b32 %u0, %ql0, 15; bfe.u32 %u1, %qh, 0, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q1, %u0, 32;
    and.b32 %u0, %ql1, 15; bfe.u32 %u1, %qh, 2, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q2, %u0, 32;
    shr.u32 %u0, %ql0, 4;  bfe.u32 %u1, %qh, 4, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q3, %u0, 32;
    shr.u32 %u0, %ql1, 4;  bfe.u32 %u1, %qh, 6, 2; shl.b32 %u1, %u1, 4; or.b32 %u0, %u0, %u1; sub.s32 %q4, %u0, 32;

    ld.global.nc.f32 %fx, [%xptr + 512]; mul.lo.s32 %prod, %sc0, %q1; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;
    ld.global.nc.f32 %fx, [%xptr + 640]; mul.lo.s32 %prod, %sc2, %q2; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;
    ld.global.nc.f32 %fx, [%xptr + 768]; mul.lo.s32 %prod, %sc4, %q3; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;
    ld.global.nc.f32 %fx, [%xptr + 896]; mul.lo.s32 %prod, %sc6, %q4; cvt.rn.f32.s32 %fp, %prod; fma.rn.f32 %sum_sb, %fp, %fx, %sum_sb;

    fma.rn.f32 %acc, %fd, %sum_sb, %acc;

    add.u64 %bptr, %bptr, 210;
    add.u64 %qlptr, %qlptr, 210;
    add.u64 %qhptr, %qhptr, 210;
    add.u64 %scptr, %scptr, 210;
    add.u64 %xptr, %xptr, 1024;
    add.u32 %sb, %sb, 1;
    bra Q6_LOOP;

Q6_REDUCE:
    shfl.sync.bfly.b32 %sh, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 8, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 4, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 2, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;
    shfl.sync.bfly.b32 %sh, %acc, 1, 31, 0xffffffff;  add.f32 %acc, %acc, %sh;

    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra Q6_DONE;
    mul.wide.u32 %off, %row, 4;
    add.u64 %yptr, %y, %off;
    st.global.f32 [%yptr], %acc;

Q6_DONE:
    ret;
}
"""
