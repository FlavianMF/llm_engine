"""Hand-authored UTF-8 PTX ISA 9.0 (.target sm_120) GPU kernels for Stage 2B Hybrid Split MoE (Qwen3.5/3.6)."""

PTX_QWEN35_MOE = """
// ============================================================================
// 1. split_qg_qknorm_rope_kv(
//      q_full, k_in, v_in, q_out, gate_out,
//      q_norm_w, k_norm_w, k_cache, v_cache,
//      rope_cos, rope_sin, n_heads, n_kv_heads,
//      head_dim, rope_dim, tok_pos_ptr,
//      kv_pos_stride, kv_head_stride, eps_bits)
// Grid: n_heads + n_kv_heads (16 + 2 = 18), Block: 256 (8 warps, 1 thread per head_dim elem)
// Splits interleaved Qcur_full[h][0..255]=Q, [256..511]=Gate, applies RMSNorm(256),
// partial NeoX RoPE on dims [0..rope_dim-1] (half_rot = rope_dim/2 = 32),
// and stores FP16 K and V into KV cache at pos = u32[tok_pos_ptr + 4].
// ============================================================================
.visible .entry split_qg_qknorm_rope_kv(
    .param .u64 p_qfull,
    .param .u64 p_kin,
    .param .u64 p_vin,
    .param .u64 p_qout,
    .param .u64 p_gout,
    .param .u64 p_qw,
    .param .u64 p_kw,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_nh,
    .param .u32 p_hdim,
    .param .u32 p_rdim,
    .param .u64 p_tp,
    .param .u64 p_pstr,
    .param .u64 p_hstr,
    .param .u32 p_eps
)
{
    .shared .align 16 .f32 sm_red[8];
    .shared .align 16 .f32 sm_vec[256];
    .reg .pred %p_k, %p_rot, %p_hi;
    .reg .u32 %r_tid, %h, %nh, %hdim, %rdim, %hrot, %pos, %eps_u, %warp, %lane, %kh, %ridx;
    .reg .f32 %v, %gv, %ss, %sh, %eps, %fhdim, %inv, %wv, %c, %s, %x0, %x1, %o0, %o1;
    .reg .b16 %hv;
    .reg .u64 %qfull, %kin, %vin, %qout, %gout, %qw, %kw, %kc, %vc, %cos, %sin, %tp;
    .reg .u64 %pstr, %hstr, %off, %ptr, %sbase, %sptr, %rbase, %kvb;

    ld.param.u64 %qfull, [p_qfull];
    ld.param.u64 %kin, [p_kin];
    ld.param.u64 %vin, [p_vin];
    ld.param.u64 %qout, [p_qout];
    ld.param.u64 %gout, [p_gout];
    ld.param.u64 %qw, [p_qw];
    ld.param.u64 %kw, [p_kw];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %cos, [p_cos];
    ld.param.u64 %sin, [p_sin];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %hdim, [p_hdim];
    ld.param.u32 %rdim, [p_rdim];
    ld.param.u64 %tp, [p_tp];
    ld.param.u64 %pstr, [p_pstr];
    ld.param.u64 %hstr, [p_hstr];
    ld.param.u32 %eps_u, [p_eps];
    mov.b32 %eps, %eps_u;
    ld.global.u32 %pos, [%tp + 4];
    ld.global.u64 %kvb, [%tp + 8];
    add.u64 %kc, %kc, %kvb;
    add.u64 %vc, %vc, %kvb;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %h, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %hrot, %rdim, 1;

    setp.ge.u32 %p_k, %h, %nh;
    @%p_k bra SQG_IS_K;

    // Q head h: Q is at qfull + (h * 2 * hdim + tid)*4, Gate is at + hdim*4
    mul.lo.u32 %ridx, %h, %hdim;
    shl.b32 %ridx, %ridx, 1;
    add.u32 %ridx, %ridx, %r_tid;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %ptr, %qfull, %off;
    ld.global.f32 %v, [%ptr];
    mul.wide.u32 %off, %hdim, 4;
    add.u64 %ptr, %ptr, %off;
    ld.global.f32 %gv, [%ptr];
    // Store gate_out[h * hdim + tid]
    mad.lo.u32 %ridx, %h, %hdim, %r_tid;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %ptr, %gout, %off;
    st.global.f32 [%ptr], %gv;
    // Load q_norm_w[tid]
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %qw, %off;
    ld.global.f32 %wv, [%ptr];
    bra SQG_NORM;

SQG_IS_K:
    sub.u32 %kh, %h, %nh;
    mad.lo.u32 %ridx, %kh, %hdim, %r_tid;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %ptr, %kin, %off;
    ld.global.f32 %v, [%ptr];
    // Also copy V to FP16 v_cache[kh][pos][tid]
    add.u64 %ptr, %vin, %off;
    ld.global.f32 %gv, [%ptr];
    cvt.rn.f16.f32 %hv, %gv;
    cvt.u64.u32 %off, %kh;
    mul.lo.u64 %off, %off, %hstr;
    add.u64 %ptr, %vc, %off;
    cvt.u64.u32 %off, %pos;
    mul.lo.u64 %off, %off, %pstr;
    add.u64 %ptr, %ptr, %off;
    mul.wide.u32 %off, %r_tid, 2;
    add.u64 %ptr, %ptr, %off;
    st.global.b16 [%ptr], %hv;
    // Load k_norm_w[tid]
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %kw, %off;
    ld.global.f32 %wv, [%ptr];

SQG_NORM:
    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %sh, %ss, 16, 31, 0xffffffff; add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 8, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 4, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 2, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 1, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    setp.eq.u32 %p_rot, %lane, 0;
    mov.u64 %sbase, sm_red;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    @%p_rot st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    // Warp 0 reduces 8 partial sums (all threads read sm_red[0..7])
    ld.shared.f32 %ss, [%sbase + 0];
    ld.shared.f32 %sh, [%sbase + 4];  add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 8];  add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 12]; add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 16]; add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 20]; add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 24]; add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 28]; add.f32 %ss, %ss, %sh;

    cvt.rn.f32.u32 %fhdim, %hdim;
    div.rn.f32 %ss, %ss, %fhdim;
    add.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    rcp.rn.f32 %inv, %ss;
    mul.rn.f32 %v, %v, %inv;
    mul.rn.f32 %v, %v, %wv;

    // Store normalized vector into sm_vec[tid] for partial NeoX RoPE
    mov.u64 %sbase, sm_vec;
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %sptr, %sbase, %off;
    st.shared.f32 [%sptr], %v;
    bar.sync 0;

    // Partial NeoX RoPE on tid < rdim (pair i with i + hrot)
    setp.lt.u32 %p_rot, %r_tid, %rdim;
    @!%p_rot bra SQG_STORE;

    setp.ge.u32 %p_hi, %r_tid, %hrot;
    @%p_hi sub.u32 %ridx, %r_tid, %hrot;
    @!%p_hi mov.u32 %ridx, %r_tid;

    mul.wide.u32 %off, %ridx, 4;
    add.u64 %sptr, %sbase, %off;
    ld.shared.f32 %x0, [%sptr];
    add.u32 %lane, %ridx, %hrot;
    mul.wide.u32 %off, %lane, 4;
    add.u64 %sptr, %sbase, %off;
    ld.shared.f32 %x1, [%sptr];

    mad.lo.u32 %lane, %pos, %hrot, %ridx;
    mul.wide.u32 %off, %lane, 4;
    add.u64 %rbase, %cos, %off;
    ld.global.f32 %c, [%rbase];
    add.u64 %rbase, %sin, %off;
    ld.global.f32 %s, [%rbase];

    // o0 = x0*c - x1*s; o1 = x0*s + x1*c
    mul.rn.f32 %o0, %x0, %c;
    neg.f32 %sh, %s;
    fma.rn.f32 %o0, %x1, %sh, %o0;
    mul.rn.f32 %o1, %x0, %s;
    fma.rn.f32 %o1, %x1, %c, %o1;
    selp.f32 %v, %o1, %o0, %p_hi;

SQG_STORE:
    @%p_k bra SQG_STORE_K;
    mad.lo.u32 %ridx, %h, %hdim, %r_tid;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %ptr, %qout, %off;
    st.global.f32 [%ptr], %v;
    ret;

SQG_STORE_K:
    cvt.rn.f16.f32 %hv, %v;
    cvt.u64.u32 %off, %kh;
    mul.lo.u64 %off, %off, %hstr;
    add.u64 %ptr, %kc, %off;
    cvt.u64.u32 %off, %pos;
    mul.lo.u64 %off, %off, %pstr;
    add.u64 %ptr, %ptr, %off;
    mul.wide.u32 %off, %r_tid, 2;
    add.u64 %ptr, %ptr, %off;
    st.global.b16 [%ptr], %hv;
    ret;
}

// ============================================================================
// 2. gqa_attention_fp16_hd256_gated(
//      q_in, gate_in, k_cache, v_cache, attn_out,
//      gqa_ratio, tok_pos_ptr, kv_pos_stride, kv_head_stride, scale_bits)
// Grid: n_heads (16), Block: 256 (8 warps, 1 thread per head_dim=256 element!)
// Online-softmax FlashDecoding-style single-block attention + * sigmoid(gate).
// ============================================================================
.visible .entry gqa_attention_fp16_hd256_gated(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_gqa,
    .param .u64 p_tp,
    .param .u64 p_pstr,
    .param .u64 p_hstr,
    .param .u32 p_scale
)
{
    .shared .align 16 .f32 sm_dot[8];
    .reg .pred %p0, %p1;
    .reg .u32 %r_tid, %qh, %kh, %gqa, %pos, %t, %warp, %lane, %sc_u;
    .reg .f32 %qv, %gv, %kv, %vv, %sc, %dot, %sh, %m_old, %m_new, %l_sum, %alpha, %wt, %acc, %neg, %sig;
    .reg .b16 %hk, %hv;
    .reg .u64 %q, %gate, %kc, %vc, %out, %tp, %pstr, %hstr, %off, %ptr, %kbase, %vbase, %sbase, %sptr, %kvb;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %gate, [p_gate];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %out, [p_out];
    ld.param.u32 %gqa, [p_gqa];
    ld.param.u64 %tp, [p_tp];
    ld.param.u64 %pstr, [p_pstr];
    ld.param.u64 %hstr, [p_hstr];
    ld.param.u32 %sc_u, [p_scale];
    mov.b32 %sc, %sc_u;
    ld.global.u32 %pos, [%tp + 4];
    ld.global.u64 %kvb, [%tp + 8];
    add.u64 %kc, %kc, %kvb;
    add.u64 %vc, %vc, %kvb;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %qh, %ctaid.x;
    div.u32 %kh, %qh, %gqa;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    // Load Q[qh * 256 + tid] and Gate[qh * 256 + tid]
    shl.b32 %t, %qh, 8;
    add.u32 %t, %t, %r_tid;
    mul.wide.u32 %off, %t, 4;
    add.u64 %ptr, %q, %off;
    ld.global.f32 %qv, [%ptr];
    add.u64 %ptr, %gate, %off;
    ld.global.f32 %gv, [%ptr];

    // Base K/V pointers for kv_head kh, element tid
    cvt.u64.u32 %off, %kh;
    mul.lo.u64 %off, %off, %hstr;
    mul.wide.u32 %ptr, %r_tid, 2;
    add.u64 %kbase, %kc, %off;
    add.u64 %kbase, %kbase, %ptr;
    add.u64 %vbase, %vc, %off;
    add.u64 %vbase, %vbase, %ptr;

    mov.u64 %sbase, sm_dot;
    mov.f32 %m_old, 0fFF800000;  // -inf
    mov.f32 %l_sum, 0f00000000;
    mov.f32 %acc, 0f00000000;

    mov.u32 %t, 0;
ATTN256_LOOP:
    setp.gt.u32 %p0, %t, %pos;
    @%p0 bra ATTN256_DONE;

    ld.global.nc.b16 %hk, [%kbase];
    cvt.f32.f16 %kv, %hk;
    mul.rn.f32 %dot, %qv, %kv;

    shfl.sync.bfly.b32 %sh, %dot, 16, 31, 0xffffffff; add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 8, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 4, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 2, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 1, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;

    setp.eq.u32 %p1, %lane, 0;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    @%p1 st.shared.f32 [%sptr], %dot;
    bar.sync 0;

    ld.shared.f32 %dot, [%sbase + 0];
    ld.shared.f32 %sh,  [%sbase + 4];  add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 8];  add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 12]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 16]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 20]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 24]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 28]; add.f32 %dot, %dot, %sh;
    mul.rn.f32 %dot, %dot, %sc;

    // Online softmax update
    max.f32 %m_new, %m_old, %dot;
    sub.f32 %alpha, %m_old, %m_new;
    mul.rn.f32 %alpha, %alpha, 0f3fb8aa3b;  // * log2(e)
    ex2.approx.f32 %alpha, %alpha;
    sub.f32 %wt, %dot, %m_new;
    mul.rn.f32 %wt, %wt, 0f3fb8aa3b;
    ex2.approx.f32 %wt, %wt;

    fma.rn.f32 %l_sum, %l_sum, %alpha, %wt;
    mul.rn.f32 %acc, %acc, %alpha;

    ld.global.nc.b16 %hv, [%vbase];
    cvt.f32.f16 %vv, %hv;
    fma.rn.f32 %acc, %wt, %vv, %acc;

    mov.f32 %m_old, %m_new;
    add.u64 %kbase, %kbase, %pstr;
    add.u64 %vbase, %vbase, %pstr;
    add.u32 %t, %t, 1;
    bar.sync 0;
    bra ATTN256_LOOP;

ATTN256_DONE:
    div.rn.f32 %acc, %acc, %l_sum;
    // Multiply by sigmoid(gv) = 1 / (1 + exp(-gv))
    neg.f32 %neg, %gv;
    mul.rn.f32 %neg, %neg, 0f3fb8aa3b;
    ex2.approx.f32 %sig, %neg;
    add.f32 %sig, %sig, 0f3f800000;
    rcp.rn.f32 %sig, %sig;
    mul.rn.f32 %acc, %acc, %sig;

    shl.b32 %t, %qh, 8;
    add.u32 %t, %t, %r_tid;
    mul.wide.u32 %off, %t, 4;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %acc;
    ret;
}

// ============================================================================
// 3. gdn_conv1d_silu(qkv_mixed, conv_state, conv_w, gdn_q, gdn_k, gdn_v, channels)
// Grid: channels / 256 (32), Block: 256
// conv_state layout: [3][channels] (3 previous tokens), conv_w: [channels][4] (ne0=4, ne1=8192!)
// Shifts state: s0=s1, s1=s2, s2=x_cur; y = silu(s0*w0 + s1*w1 + s2*w2 + x_cur*w3)
// Writes y to gdn_q[0..2047], gdn_k[0..2047], gdn_v[0..4095].
// ============================================================================
.visible .entry gdn_conv1d_silu(
    .param .u64 p_in,
    .param .u64 p_st,
    .param .u64 p_w,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_ch,
    .param .u64 p_tp
)
{
    .reg .pred %p0, %p1;
    .reg .u32 %ch, %nch, %idx;
    .reg .f32 %s0, %s1, %s2, %x, %w0, %w1, %w2, %w3, %y, %neg, %sig;
    .reg .u64 %in, %st, %w, %q, %k, %v, %off, %cstr, %ptr, %tp, %base;

    ld.param.u64 %in, [p_in];
    ld.param.u64 %st, [p_st];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %v, [p_v];
    ld.param.u32 %nch, [p_ch];
    ld.param.u64 %tp, [p_tp];
    ld.global.u64 %base, [%tp + 24];
    add.u64 %st, %st, %base;

    mov.u32 %ch, %ctaid.x;
    mov.u32 %idx, %tid.x;
    mad.lo.u32 %ch, %ch, 256, %idx;
    setp.ge.u32 %p0, %ch, %nch;
    @%p0 bra CONV_DONE;

    mul.wide.u32 %off, %ch, 4;
    mul.wide.u32 %cstr, %nch, 4;

    add.u64 %ptr, %in, %off;
    ld.global.f32 %x, [%ptr];

    // Load conv_state[0, ch], [1, ch], [2, ch]
    add.u64 %ptr, %st, %off;
    ld.global.f32 %s0, [%ptr];
    add.u64 %ptr, %ptr, %cstr;
    ld.global.f32 %s1, [%ptr];
    add.u64 %ptr, %ptr, %cstr;
    ld.global.f32 %s2, [%ptr];

    // Shift state in place: [0]=s1, [1]=s2, [2]=x
    add.u64 %ptr, %st, %off;
    st.global.f32 [%ptr], %s1;
    add.u64 %ptr, %ptr, %cstr;
    st.global.f32 [%ptr], %s2;
    add.u64 %ptr, %ptr, %cstr;
    st.global.f32 [%ptr], %x;

    // Load conv_w[ch * 4 + 0..3]
    mul.wide.u32 %off, %ch, 16;
    add.u64 %ptr, %w, %off;
    ld.global.nc.f32 %w0, [%ptr + 0];
    ld.global.nc.f32 %w1, [%ptr + 4];
    ld.global.nc.f32 %w2, [%ptr + 8];
    ld.global.nc.f32 %w3, [%ptr + 12];

    mul.rn.f32 %y, %s0, %w0;
    fma.rn.f32 %y, %s1, %w1, %y;
    fma.rn.f32 %y, %s2, %w2, %y;
    fma.rn.f32 %y, %x,  %w3, %y;

    // SiLU(y) = y / (1 + exp(-y))
    neg.f32 %neg, %y;
    mul.rn.f32 %neg, %neg, 0f3fb8aa3b;
    ex2.approx.f32 %sig, %neg;
    add.f32 %sig, %sig, 0f3f800000;
    div.rn.f32 %y, %y, %sig;

    // Route to q (0..2047), k (2048..4095), v (4096..8191)
    setp.lt.u32 %p0, %ch, 2048;
    @%p0 bra CONV_ST_Q;
    setp.lt.u32 %p1, %ch, 4096;
    @%p1 bra CONV_ST_K;
    sub.u32 %idx, %ch, 4096;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %v, %off;
    st.global.f32 [%ptr], %y;
    ret;
CONV_ST_Q:
    mul.wide.u32 %off, %ch, 4;
    add.u64 %ptr, %q, %off;
    st.global.f32 [%ptr], %y;
    ret;
CONV_ST_K:
    sub.u32 %idx, %ch, 2048;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %k, %off;
    st.global.f32 [%ptr], %y;
CONV_DONE:
    ret;
}

// ============================================================================
// 4. gdn_qk_l2norm(gdn_q, gdn_k, eps_bits)
// Grid: 32 (16 Q heads + 16 K heads), Block: 128 (4 warps, 1 thread per dim=128)
// L2 norm: x = x / sqrt(sum(x^2) + eps)  (exact match to build_gdn_l2_norm!)
// ============================================================================
.visible .entry gdn_qk_l2norm(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u32 p_eps
)
{
    .shared .align 16 .f32 sm_l2[4];
    .reg .pred %p_k, %p0;
    .reg .u32 %r_tid, %h, %warp, %lane, %idx, %eps_u;
    .reg .f32 %v, %ss, %sh, %eps, %inv;
    .reg .u64 %q, %k, %base, %off, %ptr, %sbase, %sptr;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u32 %eps_u, [p_eps];
    mov.b32 %eps, %eps_u;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %h, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    setp.ge.u32 %p_k, %h, 16;
    selp.u64 %base, %k, %q, %p_k;
    @%p_k sub.u32 %h, %h, 16;

    shl.b32 %idx, %h, 7;
    add.u32 %idx, %idx, %r_tid;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %base, %off;
    ld.global.f32 %v, [%ptr];

    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %sh, %ss, 16, 31, 0xffffffff; add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 8, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 4, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 2, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 1, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;

    setp.eq.u32 %p0, %lane, 0;
    mov.u64 %sbase, sm_l2;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    @%p0 st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    ld.shared.f32 %ss, [%sbase + 0];
    ld.shared.f32 %sh, [%sbase + 4];  add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 8];  add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 12]; add.f32 %ss, %ss, %sh;
    add.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    rcp.rn.f32 %inv, %ss;
    mul.rn.f32 %v, %v, %inv;
    st.global.f32 [%ptr], %v;
    ret;
}

// ============================================================================
// 5. gdn_gate_beta(w_alpha, w_beta, dt_bias, ssm_a, x_norm, out_g, out_beta, d_model)
// Grid: 32 (one per V-head), Block: 256 (8 warps)
// Computes alpha = dot(w_alpha[h], x), beta = sigmoid(dot(w_beta[h], x)),
// g_exp = exp(ssm_a[h] * softplus(alpha + dt_bias[h])).
// ============================================================================
.visible .entry gdn_gate_beta(
    .param .u64 p_wa,
    .param .u64 p_wb,
    .param .u64 p_dt,
    .param .u64 p_sa,
    .param .u64 p_x,
    .param .u64 p_og,
    .param .u64 p_ob,
    .param .u32 p_d
)
{
    .shared .align 16 .f32 sm_a[8];
    .shared .align 16 .f32 sm_b[8];
    .reg .pred %p0, %p1;
    .reg .u32 %r_tid, %h, %d, %i, %warp, %lane;
    .reg .f32 %aa, %ab, %xv, %wa_v, %wb_v, %sh, %dt_v, %sa_v, %sp, %g_v, %b_v;
    .reg .u64 %wa, %wb, %dt, %sa, %x, %og, %ob, %roff, %off, %ptr, %sbase, %sptr;

    ld.param.u64 %wa, [p_wa];
    ld.param.u64 %wb, [p_wb];
    ld.param.u64 %dt, [p_dt];
    ld.param.u64 %sa, [p_sa];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %og, [p_og];
    ld.param.u64 %ob, [p_ob];
    ld.param.u32 %d, [p_d];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %h, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    mul.wide.u32 %roff, %h, %d;
    shl.b64 %roff, %roff, 2;
    add.u64 %wa, %wa, %roff;
    add.u64 %wb, %wb, %roff;

    mov.f32 %aa, 0f00000000;
    mov.f32 %ab, 0f00000000;
    mov.u32 %i, %r_tid;
GDNGB_LOOP:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra GDNGB_RED;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %x, %off;  ld.global.f32 %xv, [%ptr];
    add.u64 %ptr, %wa, %off; ld.global.nc.f32 %wa_v, [%ptr];
    add.u64 %ptr, %wb, %off; ld.global.nc.f32 %wb_v, [%ptr];
    fma.rn.f32 %aa, %wa_v, %xv, %aa;
    fma.rn.f32 %ab, %wb_v, %xv, %ab;
    add.u32 %i, %i, 256;
    bra GDNGB_LOOP;

GDNGB_RED:
    shfl.sync.bfly.b32 %sh, %aa, 16, 31, 0xffffffff; add.f32 %aa, %aa, %sh;
    shfl.sync.bfly.b32 %sh, %aa, 8, 31, 0xffffffff;  add.f32 %aa, %aa, %sh;
    shfl.sync.bfly.b32 %sh, %aa, 4, 31, 0xffffffff;  add.f32 %aa, %aa, %sh;
    shfl.sync.bfly.b32 %sh, %aa, 2, 31, 0xffffffff;  add.f32 %aa, %aa, %sh;
    shfl.sync.bfly.b32 %sh, %aa, 1, 31, 0xffffffff;  add.f32 %aa, %aa, %sh;

    shfl.sync.bfly.b32 %sh, %ab, 16, 31, 0xffffffff; add.f32 %ab, %ab, %sh;
    shfl.sync.bfly.b32 %sh, %ab, 8, 31, 0xffffffff;  add.f32 %ab, %ab, %sh;
    shfl.sync.bfly.b32 %sh, %ab, 4, 31, 0xffffffff;  add.f32 %ab, %ab, %sh;
    shfl.sync.bfly.b32 %sh, %ab, 2, 31, 0xffffffff;  add.f32 %ab, %ab, %sh;
    shfl.sync.bfly.b32 %sh, %ab, 1, 31, 0xffffffff;  add.f32 %ab, %ab, %sh;

    setp.eq.u32 %p0, %lane, 0;
    mov.u64 %sbase, sm_a;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    @%p0 st.shared.f32 [%sptr], %aa;
    mov.u64 %sbase, sm_b;
    add.u64 %sptr, %sbase, %off;
    @%p0 st.shared.f32 [%sptr], %ab;
    bar.sync 0;

    setp.ne.u32 %p0, %r_tid, 0;
    @%p0 bra GDNGB_DONE;

    mov.u64 %sbase, sm_a;
    ld.shared.f32 %aa, [%sbase + 0];
    ld.shared.f32 %sh, [%sbase + 4];  add.f32 %aa, %aa, %sh;
    ld.shared.f32 %sh, [%sbase + 8];  add.f32 %aa, %aa, %sh;
    ld.shared.f32 %sh, [%sbase + 12]; add.f32 %aa, %aa, %sh;
    ld.shared.f32 %sh, [%sbase + 16]; add.f32 %aa, %aa, %sh;
    ld.shared.f32 %sh, [%sbase + 20]; add.f32 %aa, %aa, %sh;
    ld.shared.f32 %sh, [%sbase + 24]; add.f32 %aa, %aa, %sh;
    ld.shared.f32 %sh, [%sbase + 28]; add.f32 %aa, %aa, %sh;

    mov.u64 %sbase, sm_b;
    ld.shared.f32 %ab, [%sbase + 0];
    ld.shared.f32 %sh, [%sbase + 4];  add.f32 %ab, %ab, %sh;
    ld.shared.f32 %sh, [%sbase + 8];  add.f32 %ab, %ab, %sh;
    ld.shared.f32 %sh, [%sbase + 12]; add.f32 %ab, %ab, %sh;
    ld.shared.f32 %sh, [%sbase + 16]; add.f32 %ab, %ab, %sh;
    ld.shared.f32 %sh, [%sbase + 20]; add.f32 %ab, %ab, %sh;
    ld.shared.f32 %sh, [%sbase + 24]; add.f32 %ab, %ab, %sh;
    ld.shared.f32 %sh, [%sbase + 28]; add.f32 %ab, %ab, %sh;

    mul.wide.u32 %off, %h, 4;
    add.u64 %ptr, %dt, %off; ld.global.f32 %dt_v, [%ptr];
    add.u64 %ptr, %sa, %off; ld.global.f32 %sa_v, [%ptr];

    // softplus(aa + dt_v) = (x > 20) ? x : ln(1 + exp(x))
    add.f32 %aa, %aa, %dt_v;
    setp.gt.f32 %p1, %aa, 0f41a00000;  // 20.0f
    @%p1 mov.f32 %sp, %aa;
    @%p1 bra GDNGB_SP_OK;
    mul.rn.f32 %sh, %aa, 0f3fb8aa3b;   // * log2(e)
    ex2.approx.f32 %sh, %sh;
    add.f32 %sh, %sh, 0f3f800000;      // 1 + exp(x)
    lg2.approx.f32 %sh, %sh;
    mul.rn.f32 %sp, %sh, 0f3f317218;   // * ln(2)
GDNGB_SP_OK:
    mul.rn.f32 %g_v, %sp, %sa_v;
    mul.rn.f32 %g_v, %g_v, 0f3fb8aa3b;
    ex2.approx.f32 %g_v, %g_v;         // exp(ssm_a * softplus(alpha + dt_bias))

    // beta = sigmoid(ab)
    neg.f32 %b_v, %ab;
    mul.rn.f32 %b_v, %b_v, 0f3fb8aa3b;
    ex2.approx.f32 %b_v, %b_v;
    add.f32 %b_v, %b_v, 0f3f800000;
    rcp.rn.f32 %b_v, %b_v;

    add.u64 %ptr, %og, %off; st.global.f32 [%ptr], %g_v;
    add.u64 %ptr, %ob, %off; st.global.f32 [%ptr], %b_v;
GDNGB_DONE:
    ret;
}

// ============================================================================
// 6. gdn_recurrence(ssm_state, gdn_q, gdn_k, gdn_v, gdn_g, gdn_beta, gdn_out, scale_bits)
// Grid: 32 (hv = 0..31, hk = hv >> 1), Block: 128 (j = 0..127, coalesced column j of S[128,128]!)
// ============================================================================
.visible .entry gdn_recurrence(
    .param .u64 p_s,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_sc,
    .param .u64 p_tp
)
{
    .shared .align 16 .f32 sm_q[128];
    .shared .align 16 .f32 sm_k[128];
    .reg .pred %p0;
    .reg .u32 %j, %hv, %hk, %i, %sc_u, %idx;
    .reg .f32 %sc, %qv, %kv, %vv, %gv, %bv, %sv, %sk, %dv, %ov;
    .reg .u64 %s, %q, %k, %v, %g, %b, %out, %off, %ptr, %sptr, %sq_b, %sk_b, %tp, %base;

    ld.param.u64 %s, [p_s];
    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %v, [p_v];
    ld.param.u64 %g, [p_g];
    ld.param.u64 %b, [p_b];
    ld.param.u64 %out, [p_out];
    ld.param.u32 %sc_u, [p_sc];
    mov.b32 %sc, %sc_u;
    ld.param.u64 %tp, [p_tp];
    ld.global.u64 %base, [%tp + 16];
    add.u64 %s, %s, %base;

    mov.u32 %j, %tid.x;
    mov.u32 %hv, %ctaid.x;
    and.b32 %hk, %hv, 15;

    // Load q[hk*128 + j]*scale and k[hk*128 + j] into shared memory
    shl.b32 %idx, %hk, 7;
    add.u32 %idx, %idx, %j;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %q, %off; ld.global.f32 %qv, [%ptr];
    mul.rn.f32 %qv, %qv, %sc;
    add.u64 %ptr, %k, %off; ld.global.f32 %kv, [%ptr];

    mov.u64 %sq_b, sm_q;
    mov.u64 %sk_b, sm_k;
    mul.wide.u32 %off, %j, 4;
    add.u64 %ptr, %sq_b, %off; st.shared.f32 [%ptr], %qv;
    add.u64 %ptr, %sk_b, %off; st.shared.f32 [%ptr], %kv;
    bar.sync 0;

    // Load v[hv*128 + j], g[hv], beta[hv]
    shl.b32 %idx, %hv, 7;
    add.u32 %idx, %idx, %j;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %v, %off; ld.global.f32 %vv, [%ptr];
    mul.wide.u32 %off, %hv, 4;
    add.u64 %ptr, %g, %off; ld.global.f32 %gv, [%ptr];
    add.u64 %ptr, %b, %off; ld.global.f32 %bv, [%ptr];

    // Base pointer for S[hv][0][j]: s + (hv * 16384 + j) * 4
    shl.b32 %idx, %hv, 14;
    add.u32 %idx, %idx, %j;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %sptr, %s, %off;

    // Pass 1: sk = sum_{i=0..127} (S[i][j] * gv) * k[i]
    mov.f32 %sk, 0f00000000;
    mov.u64 %ptr, %sptr;
    mov.u32 %i, 0;
GDN_P1:
    setp.ge.u32 %p0, %i, 128;
    @%p0 bra GDN_P1_DONE;
    ld.global.f32 %sv, [%ptr];
    mul.rn.f32 %sv, %sv, %gv;
    mul.wide.u32 %off, %i, 4;
    add.u64 %q, %sk_b, %off;
    ld.shared.f32 %kv, [%q];
    fma.rn.f32 %sk, %sv, %kv, %sk;
    add.u64 %ptr, %ptr, 512;  // stride = 128 * 4
    add.u32 %i, %i, 1;
    bra GDN_P1;

GDN_P1_DONE:
    sub.f32 %dv, %vv, %sk;
    mul.rn.f32 %dv, %dv, %bv;

    // Pass 2: S[i][j] = S[i][j]*gv + k[i]*dv; o += S[i][j] * q_scaled[i]
    mov.f32 %ov, 0f00000000;
    mov.u64 %ptr, %sptr;
    mov.u32 %i, 0;
GDN_P2:
    setp.ge.u32 %p0, %i, 128;
    @%p0 bra GDN_P2_DONE;
    ld.global.f32 %sv, [%ptr];
    mul.rn.f32 %sv, %sv, %gv;
    mul.wide.u32 %off, %i, 4;
    add.u64 %q, %sk_b, %off; ld.shared.f32 %kv, [%q];
    fma.rn.f32 %sv, %kv, %dv, %sv;
    st.global.f32 [%ptr], %sv;
    add.u64 %q, %sq_b, %off; ld.shared.f32 %qv, [%q];
    fma.rn.f32 %ov, %sv, %qv, %ov;
    add.u64 %ptr, %ptr, 512;
    add.u32 %i, %i, 1;
    bra GDN_P2;

GDN_P2_DONE:
    shl.b32 %idx, %hv, 7;
    add.u32 %idx, %idx, %j;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %ov;
    ret;
}

// ============================================================================
// 7. gdn_norm_gated(gdn_out, ssm_norm_w, z_gate, eps_bits)
// Grid: 32 (hv = 0..31), Block: 128 (4 warps)
// In-place: out[hv, j] = rmsnorm(out[hv, j], ssm_norm_w[j], eps) * silu(z[hv, j])
// ============================================================================
.visible .entry gdn_norm_gated(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_z,
    .param .u32 p_eps
)
{
    .shared .align 16 .f32 sm_ng[4];
    .reg .pred %p0;
    .reg .u32 %r_tid, %h, %warp, %lane, %idx, %eps_u;
    .reg .f32 %v, %wv, %zv, %ss, %sh, %eps, %inv, %neg, %sig;
    .reg .u64 %out, %w, %z, %off, %ptr, %sbase, %sptr;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %z, [p_z];
    ld.param.u32 %eps_u, [p_eps];
    mov.b32 %eps, %eps_u;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %h, %ctaid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    shl.b32 %idx, %h, 7;
    add.u32 %idx, %idx, %r_tid;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %ptr, %out, %off; ld.global.f32 %v, [%ptr];
    add.u64 %sptr, %z, %off;  ld.global.f32 %zv, [%sptr];
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %sptr, %w, %off;  ld.global.f32 %wv, [%sptr];

    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %sh, %ss, 16, 31, 0xffffffff; add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 8, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 4, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 2, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;
    shfl.sync.bfly.b32 %sh, %ss, 1, 31, 0xffffffff;  add.f32 %ss, %ss, %sh;

    setp.eq.u32 %p0, %lane, 0;
    mov.u64 %sbase, sm_ng;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    @%p0 st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    ld.shared.f32 %ss, [%sbase + 0];
    ld.shared.f32 %sh, [%sbase + 4];  add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 8];  add.f32 %ss, %ss, %sh;
    ld.shared.f32 %sh, [%sbase + 12]; add.f32 %ss, %ss, %sh;
    mul.rn.f32 %ss, %ss, 0f3c000000;  // / 128.0f
    add.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    rcp.rn.f32 %inv, %ss;
    mul.rn.f32 %v, %v, %inv;
    mul.rn.f32 %v, %v, %wv;

    // * silu(zv)
    neg.f32 %neg, %zv;
    mul.rn.f32 %neg, %neg, 0f3fb8aa3b;
    ex2.approx.f32 %sig, %neg;
    add.f32 %sig, %sig, 0f3f800000;
    div.rn.f32 %zv, %zv, %sig;
    mul.rn.f32 %v, %v, %zv;
    st.global.f32 [%ptr], %v;
    ret;
}

// ============================================================================
// 8. moe_router_topk(w_gate_inp, x_norm, out_ids, out_w, d_model, n_exp, top_k)
// Grid: 1, Block: 256 (1 thread per expert e = 0..255!)
// Computes F32 matvec logits[e] = dot(w_gate_inp[e], x_norm), softmax over n_exp,
// top-K selection + renormalization (clamp sum >= 6.103515625e-5f).
// ============================================================================
.visible .entry moe_router_topk(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_ids,
    .param .u64 p_ow,
    .param .u32 p_d,
    .param .u32 p_nexp,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 sm_prob[256];
    .shared .align 16 .f32 sm_red[8];
    .reg .pred %p0, %p1;
    .reg .u32 %r_tid, %d, %nexp, %k, %i, %j, %warp, %lane, %best_i;
    .reg .f32 %acc, %xv, %wv, %mx, %sh, %pr, %sum, %best_v, %cur_v;
    .reg .u64 %w, %x, %ids, %ow, %rowp, %off, %ptr, %sp_b, %sr_b;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %ids, [p_ids];
    ld.param.u64 %ow, [p_ow];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %nexp, [p_nexp];
    ld.param.u32 %k, [p_k];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u64 %sp_b, sm_prob;
    mov.u64 %sr_b, sm_red;

    mov.f32 %acc, 0fFF800000;  // -inf for unused threads
    setp.ge.u32 %p0, %r_tid, %nexp;
    @%p0 bra MRT_RED_MAX;

    // Row tid: dot(w[tid * d ..], x[0..d-1])
    mul.wide.u32 %off, %r_tid, %d;
    shl.b64 %off, %off, 2;
    add.u64 %rowp, %w, %off;
    mov.f32 %acc, 0f00000000;
    mov.u32 %i, 0;
MRT_DOT:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra MRT_RED_MAX;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %rowp, %off; ld.global.nc.f32 %wv, [%ptr];
    add.u64 %ptr, %x, %off;    ld.global.f32 %xv, [%ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;
    add.u32 %i, %i, 1;
    bra MRT_DOT;

MRT_RED_MAX:
    // Max reduction across 256 threads
    mov.f32 %mx, %acc;
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %sh;
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;
    setp.eq.u32 %p0, %lane, 0;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %ptr, %sr_b, %off;
    @%p0 st.shared.f32 [%ptr], %mx;
    bar.sync 0;

    ld.shared.f32 %mx, [%sr_b + 0];
    ld.shared.f32 %sh, [%sr_b + 4];  max.f32 %mx, %mx, %sh;
    ld.shared.f32 %sh, [%sr_b + 8];  max.f32 %mx, %mx, %sh;
    ld.shared.f32 %sh, [%sr_b + 12]; max.f32 %mx, %mx, %sh;
    ld.shared.f32 %sh, [%sr_b + 16]; max.f32 %mx, %mx, %sh;
    ld.shared.f32 %sh, [%sr_b + 20]; max.f32 %mx, %mx, %sh;
    ld.shared.f32 %sh, [%sr_b + 24]; max.f32 %mx, %mx, %sh;
    ld.shared.f32 %sh, [%sr_b + 28]; max.f32 %mx, %mx, %sh;

    // prob = exp(acc - mx) (0 if tid >= nexp)
    setp.ge.u32 %p0, %r_tid, %nexp;
    @%p0 mov.f32 %pr, 0f00000000;
    @%p0 bra MRT_RED_SUM;
    sub.f32 %pr, %acc, %mx;
    mul.rn.f32 %pr, %pr, 0f3fb8aa3b;
    ex2.approx.f32 %pr, %pr;

MRT_RED_SUM:
    mov.f32 %sum, %pr;
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;
    setp.eq.u32 %p0, %lane, 0;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %ptr, %sr_b, %off;
    @%p0 st.shared.f32 [%ptr], %sum;
    bar.sync 0;

    ld.shared.f32 %sum, [%sr_b + 0];
    ld.shared.f32 %sh,  [%sr_b + 4];  add.f32 %sum, %sum, %sh;
    ld.shared.f32 %sh,  [%sr_b + 8];  add.f32 %sum, %sum, %sh;
    ld.shared.f32 %sh,  [%sr_b + 12]; add.f32 %sum, %sum, %sh;
    ld.shared.f32 %sh,  [%sr_b + 16]; add.f32 %sum, %sum, %sh;
    ld.shared.f32 %sh,  [%sr_b + 20]; add.f32 %sum, %sum, %sh;
    ld.shared.f32 %sh,  [%sr_b + 24]; add.f32 %sum, %sum, %sh;
    ld.shared.f32 %sh,  [%sr_b + 28]; add.f32 %sum, %sum, %sh;

    div.rn.f32 %pr, %pr, %sum;
    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %ptr, %sp_b, %off;
    st.shared.f32 [%ptr], %pr;
    bar.sync 0;

    // Thread 0 selects top-K experts and renormalizes weights
    setp.ne.u32 %p0, %r_tid, 0;
    @%p0 bra MRT_DONE;

    mov.f32 %sum, 0f00000000;
    mov.u32 %i, 0;
MRT_TOPK:
    setp.ge.u32 %p0, %i, %k;
    @%p0 bra MRT_NORM;
    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0;
    mov.u32 %j, 0;
MRT_SCAN:
    setp.ge.u32 %p0, %j, %nexp;
    @%p0 bra MRT_PICK;
    mul.wide.u32 %off, %j, 4;
    add.u64 %ptr, %sp_b, %off;
    ld.shared.f32 %cur_v, [%ptr];
    setp.gt.f32 %p1, %cur_v, %best_v;
    @%p1 mov.f32 %best_v, %cur_v;
    @%p1 mov.u32 %best_i, %j;
    add.u32 %j, %j, 1;
    bra MRT_SCAN;
MRT_PICK:
    // Mark selected expert as -inf in sm_prob
    mul.wide.u32 %off, %best_i, 4;
    add.u64 %ptr, %sp_b, %off;
    mov.f32 %cur_v, 0fFF800000; st.shared.f32 [%ptr], %cur_v;
    // Store id and raw prob
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %ids, %off; st.global.u32 [%ptr], %best_i;
    add.u64 %ptr, %ow, %off;  st.global.f32 [%ptr], %best_v;
    add.f32 %sum, %sum, %best_v;
    add.u32 %i, %i, 1;
    bra MRT_TOPK;

MRT_NORM:
    // Clamp sum >= 6.103515625e-5f (0x38800000) and divide
    max.f32 %sum, %sum, 0f38800000;
    rcp.rn.f32 %sum, %sum;
    mov.u32 %i, 0;
MRT_NLOOP:
    setp.ge.u32 %p0, %i, %k;
    @%p0 bra MRT_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %ow, %off;
    ld.global.f32 %cur_v, [%ptr];
    mul.rn.f32 %cur_v, %cur_v, %sum;
    st.global.f32 [%ptr], %cur_v;
    add.u32 %i, %i, 1;
    bra MRT_NLOOP;
MRT_DONE:
    ret;
}

// ============================================================================
// 9. shexp_gate_add(x_res, moe_out, shexp_out, gate_w, x_norm, d_model)
// Grid: 1, Block: 256 (8 warps)
// Computes s = sigmoid(dot(gate_w, x_norm)), then in-place:
//   x_res[i] += moe_out[i] + s * shexp_out[i]
// ============================================================================
.visible .entry shexp_gate_add(
    .param .u64 p_xres,
    .param .u64 p_moe,
    .param .u64 p_sh,
    .param .u64 p_gw,
    .param .u64 p_xn,
    .param .u32 p_d
)
{
    .shared .align 16 .f32 sm_sg[8];
    .reg .pred %p0;
    .reg .u32 %r_tid, %d, %i, %warp, %lane;
    .reg .f32 %dot, %sh, %gv, %xv, %mv, %sv, %rv, %sig;
    .reg .u64 %xres, %moe, %sh_p, %gw, %xn, %off, %ptr, %sbase, %sptr;

    ld.param.u64 %xres, [p_xres];
    ld.param.u64 %moe, [p_moe];
    ld.param.u64 %sh_p, [p_sh];
    ld.param.u64 %gw, [p_gw];
    ld.param.u64 %xn, [p_xn];
    ld.param.u32 %d, [p_d];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    mov.f32 %dot, 0f00000000;
    mov.u32 %i, %r_tid;
SGA_L1:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra SGA_RED;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %gw, %off; ld.global.nc.f32 %gv, [%ptr];
    add.u64 %ptr, %xn, %off; ld.global.f32 %xv, [%ptr];
    fma.rn.f32 %dot, %gv, %xv, %dot;
    add.u32 %i, %i, 256;
    bra SGA_L1;

SGA_RED:
    shfl.sync.bfly.b32 %sh, %dot, 16, 31, 0xffffffff; add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 8, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 4, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 2, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;
    shfl.sync.bfly.b32 %sh, %dot, 1, 31, 0xffffffff;  add.f32 %dot, %dot, %sh;

    setp.eq.u32 %p0, %lane, 0;
    mov.u64 %sbase, sm_sg;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %sptr, %sbase, %off;
    @%p0 st.shared.f32 [%sptr], %dot;
    bar.sync 0;

    ld.shared.f32 %dot, [%sbase + 0];
    ld.shared.f32 %sh,  [%sbase + 4];  add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 8];  add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 12]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 16]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 20]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 24]; add.f32 %dot, %dot, %sh;
    ld.shared.f32 %sh,  [%sbase + 28]; add.f32 %dot, %dot, %sh;

    neg.f32 %sig, %dot;
    mul.rn.f32 %sig, %sig, 0f3fb8aa3b;
    ex2.approx.f32 %sig, %sig;
    add.f32 %sig, %sig, 0f3f800000;
    rcp.rn.f32 %sig, %sig;

    mov.u32 %i, %r_tid;
SGA_L2:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra SGA_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %ptr, %xres, %off; ld.global.f32 %rv, [%ptr];
    add.u64 %sptr, %moe, %off; ld.global.f32 %mv, [%sptr];
    add.u64 %sptr, %sh_p, %off; ld.global.f32 %sv, [%sptr];
    add.f32 %rv, %rv, %mv;
    fma.rn.f32 %rv, %sig, %sv, %rv;
    st.global.f32 [%ptr], %rv;
    add.u32 %i, %i, 256;
    bra SGA_L2;
SGA_DONE:
    ret;
}

// ============================================================================
// 10. moe_exp_gus_iq3_s(
//       w_gate_exps, w_up_exps, x_in, out_hidden, topk_ids, iq3s_grid,
//       in_dim, d_ff_exp)
// Grid: (d_ff_exp / 4 = 128, topk = 8), Block: 128 (4 warps, 1 warp = 1 row!)
// Computes fused Gate(IQ3_S) + Up(IQ3_S) + SwiGLU for VRAM-resident experts.
// Each IQ3_S block = 110B for 256 elements:
//   [0..1]   d (fp16)
//   [2..65]  qs[64] (low 8 bits of 64 9-bit grid indices; 8 per 32-elem sub-block)
//   [66..73] qh[8]  (high 1 bit per grid index; 1 byte per 32-elem sub-block)
//   [74..105] signs[32] (4 sign bytes per 32-elem sub-block; 1 bit per elem)
//   [106..109] scales[4] (nibble scales: 2 per byte -> 8 sub-blocks)
// Lane mapping (32 lanes/warp): each lane handles 1 of 32 groups of 8 elems!
//   sb = lane >> 2 (0..7 sub-block of 32 elems)
//   l  = lane & 3  (0..3 group of 8 elems inside sub-block)
//   elem base = sb*32 + l*8 = lane * 8!
// ============================================================================
.visible .entry moe_exp_gus_iq3_s(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_ids,
    .param .u64 p_grid,
    .param .u32 p_in,
    .param .u32 p_dff
)
{
    .reg .pred %p0, %p_sgn;
    .reg .u32 %r_tid, %warp, %lane, %row, %k, %eid, %in_dim, %dff, %nblk, %b;
    .reg .u32 %sb, %l, %sc_b, %sc_nib, %qh_b, %qs0, %qs1, %gidx0, %gidx1, %g0, %g1, %sgn;
    .reg .u32 %sh1, %sh2, %ebase, %byte_v, %bit_m;
    .reg .b16 %hd;
    .reg .f32 %fd, %db, %ag, %au, %sub, %fv, %xv, %sh, %neg, %sig;
    .reg .u64 %wg, %wu, %x, %out, %ids, %grid, %row_bytes, %exp_bytes, %rowp, %bp, %xp, %off, %ptr;

    ld.param.u64 %wg, [p_wg];
    ld.param.u64 %wu, [p_wu];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %ids, [p_ids];
    ld.param.u64 %grid, [p_grid];
    ld.param.u32 %in_dim, [p_in];
    ld.param.u32 %dff, [p_dff];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %row, %ctaid.x;
    mad.lo.u32 %row, %row, 4, %warp;
    setp.ge.u32 %p0, %row, %dff;
    @%p0 bra IQ3_DONE;

    mov.u32 %k, %ctaid.y;
    mul.wide.u32 %off, %k, 4;
    add.u64 %ptr, %ids, %off;
    ld.global.u32 %eid, [%ptr];

    shr.u32 %nblk, %in_dim, 8;            // in_dim / 256
    mul.wide.u32 %row_bytes, %nblk, 110;
    cvt.u64.u32 %off, %dff;
    mul.lo.u64 %exp_bytes, %row_bytes, %off;

    // Offset to expert eid, row
    cvt.u64.u32 %off, %eid;
    mul.lo.u64 %off, %off, %exp_bytes;
    cvt.u64.u32 %ptr, %row;
    mul.lo.u64 %ptr, %ptr, %row_bytes;
    add.u64 %off, %off, %ptr;
    add.u64 %wg, %wg, %off;
    add.u64 %wu, %wu, %off;

    shr.u32 %sb, %lane, 2;        // 0..7
    and.b32 %l, %lane, 3;         // 0..3
    // Shift amounts for qh high bit: (8 - 2*l) and (7 - 2*l)
    shl.b32 %sh1, %l, 1;
    sub.u32 %sh2, 7, %sh1;
    sub.u32 %sh1, 8, %sh1;

    // --- Pass 0: Gate (wg), Pass 1: Up (wu) ---
    mov.f32 %ag, 0f00000000;
    mov.u64 %rowp, %wg;
    mov.u32 %ebase, 0;            // pass = 0 (gate), 1 (up)
IQ3_PASS:
    mov.f32 %au, 0f00000000;
    mov.u64 %bp, %rowp;
    mov.u64 %xp, %x;
    mov.u32 %b, 0;
IQ3_BLK:
    setp.ge.u32 %p0, %b, %nblk;
    @%p0 bra IQ3_PASS_END;

    ld.global.nc.b16 %hd, [%bp];
    cvt.f32.f16 %fd, %hd;

    // scales[sb >> 1] at bp + 106 + (sb >> 1)
    shr.u32 %sc_b, %sb, 1;
    cvt.u64.u32 %off, %sc_b;
    add.u64 %ptr, %bp, 106;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %sc_nib, [%ptr];
    and.b32 %sc_b, %sb, 1;
    shl.b32 %sc_b, %sc_b, 2;
    shr.u32 %sc_nib, %sc_nib, %sc_b;
    and.b32 %sc_nib, %sc_nib, 15;
    mad.lo.u32 %sc_nib, %sc_nib, 2, 1;    // 1 + 2 * nibble
    cvt.rn.f32.u32 %db, %sc_nib;
    mul.rn.f32 %db, %db, %fd;

    // qh[sb] at bp + 66 + sb
    cvt.u64.u32 %off, %sb;
    add.u64 %ptr, %bp, 66;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %qh_b, [%ptr];

    // qs[lane*2 + 0..1] at bp + 2 + lane*2
    shl.b32 %sc_b, %lane, 1;
    cvt.u64.u32 %off, %sc_b;
    add.u64 %ptr, %bp, 2;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %qs0, [%ptr + 0];
    ld.global.nc.u8 %qs1, [%ptr + 1];

    shl.b32 %gidx0, %qh_b, %sh1;
    and.b32 %gidx0, %gidx0, 256;
    or.b32  %gidx0, %gidx0, %qs0;
    shl.b32 %gidx1, %qh_b, %sh2;
    and.b32 %gidx1, %gidx1, 256;
    or.b32  %gidx1, %gidx1, %qs1;

    mul.wide.u32 %off, %gidx0, 4;
    add.u64 %ptr, %grid, %off;
    ld.global.nc.u32 %g0, [%ptr];
    mul.wide.u32 %off, %gidx1, 4;
    add.u64 %ptr, %grid, %off;
    ld.global.nc.u32 %g1, [%ptr];

    // signs[lane] at bp + 74 + lane
    cvt.u64.u32 %off, %lane;
    add.u64 %ptr, %bp, 74;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %sgn, [%ptr];

    // Accumulate 8 elements: x at xp + lane*32 (lane*8 floats)
    mul.wide.u32 %off, %lane, 32;
    add.u64 %ptr, %xp, %off;
    mov.f32 %sub, 0f00000000;

    // j = 0..3 from g0
    and.b32 %byte_v, %g0, 255; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 1; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 0]; fma.rn.f32 %sub, %fv, %xv, %sub;

    bfe.u32 %byte_v, %g0, 8, 8; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 2; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 4]; fma.rn.f32 %sub, %fv, %xv, %sub;

    bfe.u32 %byte_v, %g0, 16, 8; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 4; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 8]; fma.rn.f32 %sub, %fv, %xv, %sub;

    shr.u32 %byte_v, %g0, 24; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 8; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 12]; fma.rn.f32 %sub, %fv, %xv, %sub;

    // j = 4..7 from g1
    and.b32 %byte_v, %g1, 255; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 16; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 16]; fma.rn.f32 %sub, %fv, %xv, %sub;

    bfe.u32 %byte_v, %g1, 8, 8; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 32; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 20]; fma.rn.f32 %sub, %fv, %xv, %sub;

    bfe.u32 %byte_v, %g1, 16, 8; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 64; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 24]; fma.rn.f32 %sub, %fv, %xv, %sub;

    shr.u32 %byte_v, %g1, 24; cvt.rn.f32.u32 %fv, %byte_v;
    and.b32 %bit_m, %sgn, 128; setp.ne.u32 %p_sgn, %bit_m, 0; @%p_sgn neg.f32 %fv, %fv;
    ld.global.f32 %xv, [%ptr + 28]; fma.rn.f32 %sub, %fv, %xv, %sub;

    fma.rn.f32 %au, %db, %sub, %au;

    add.u64 %bp, %bp, 110;
    add.u64 %xp, %xp, 1024;       // 256 * 4
    add.u32 %b, %b, 1;
    bra IQ3_BLK;

IQ3_PASS_END:
    shfl.sync.bfly.b32 %sh, %au, 16, 31, 0xffffffff; add.f32 %au, %au, %sh;
    shfl.sync.bfly.b32 %sh, %au, 8, 31, 0xffffffff;  add.f32 %au, %au, %sh;
    shfl.sync.bfly.b32 %sh, %au, 4, 31, 0xffffffff;  add.f32 %au, %au, %sh;
    shfl.sync.bfly.b32 %sh, %au, 2, 31, 0xffffffff;  add.f32 %au, %au, %sh;
    shfl.sync.bfly.b32 %sh, %au, 1, 31, 0xffffffff;  add.f32 %au, %au, %sh;

    setp.eq.u32 %p0, %ebase, 0;
    @!%p0 bra IQ3_SWIGLU;
    mov.f32 %ag, %au;
    mov.u64 %rowp, %wu;
    mov.u32 %ebase, 1;
    bra IQ3_PASS;

IQ3_SWIGLU:
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra IQ3_DONE;
    neg.f32 %neg, %ag;
    mul.rn.f32 %neg, %neg, 0f3fb8aa3b;
    ex2.approx.f32 %sig, %neg;
    add.f32 %sig, %sig, 0f3f800000;
    div.rn.f32 %ag, %ag, %sig;
    mul.rn.f32 %ag, %ag, %au;

    mad.lo.u32 %sc_b, %k, %dff, %row;
    mul.wide.u32 %off, %sc_b, 4;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %ag;
IQ3_DONE:
    ret;
}

// ============================================================================
// 11. moe_exp_down_iq4_xs(
//       w_down_exps, exp_hidden, out_moe, topk_ids, topk_w, iq4nl_lut,
//       d_ff_exp, d_model, top_k)
// Grid: d_model / 4 (512), Block: 128 (4 warps, 1 warp = 1 output row!)
// Each IQ4_XS block = 136B for 256 elements:
//   [0..1]   d (fp16)
//   [2..3]   scales_h (u16)
//   [4..7]   scales_l[4]
//   [8..135] qs[128] (8 sub-blocks of 16 bytes -> 16 low + 16 high nibbles)
// Lane mapping (32 lanes/warp):
//   ib = lane >> 2 (0..7 sub-block of 32 elems)
//   g  = lane & 3  (0..3 -> 4 bytes of qs = 4 low elems + 4 high elems)
// ============================================================================
.visible .entry moe_exp_down_iq4_xs(
    .param .u64 p_wd,
    .param .u64 p_hid,
    .param .u64 p_out,
    .param .u64 p_ids,
    .param .u64 p_tw,
    .param .u64 p_lut,
    .param .u32 p_dff,
    .param .u32 p_dm,
    .param .u32 p_topk
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %warp, %lane, %row, %dff, %dm, %topk, %nblk, %k, %eid, %b;
    .reg .u32 %ib, %g, %sh, %sl, %ls, %j, %qb, %nib, %eidx, %sh_s;
    .reg .s32 %ls_s, %kv_s;
    .reg .b16 %hd, %hsh;
    .reg .f32 %fd, %dl, %acc, %eacc, %sub, %wt, %fv, %xv, %shf;
    .reg .u64 %wd, %hid, %out, %ids, %tw, %lut, %row_bytes, %exp_bytes, %bp, %xp, %off, %ptr;

    ld.param.u64 %wd, [p_wd];
    ld.param.u64 %hid, [p_hid];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %ids, [p_ids];
    ld.param.u64 %tw, [p_tw];
    ld.param.u64 %lut, [p_lut];
    ld.param.u32 %dff, [p_dff];
    ld.param.u32 %dm, [p_dm];
    ld.param.u32 %topk, [p_topk];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %row, %ctaid.x;
    mad.lo.u32 %row, %row, 4, %warp;
    setp.ge.u32 %p0, %row, %dm;
    @%p0 bra IQ4_DONE;

    shr.u32 %nblk, %dff, 8;
    mul.wide.u32 %row_bytes, %nblk, 136;
    cvt.u64.u32 %off, %dm;
    mul.lo.u64 %exp_bytes, %row_bytes, %off;

    shr.u32 %ib, %lane, 2;        // 0..7
    and.b32 %g, %lane, 3;         // 0..3

    mov.f32 %acc, 0f00000000;
    mov.u32 %k, 0;
IQ4_KLOOP:
    setp.ge.u32 %p0, %k, %topk;
    @%p0 bra IQ4_STORE;

    mul.wide.u32 %off, %k, 4;
    add.u64 %ptr, %ids, %off; ld.global.u32 %eid, [%ptr];
    add.u64 %ptr, %tw, %off;  ld.global.f32 %wt, [%ptr];

    cvt.u64.u32 %off, %eid;
    mul.lo.u64 %off, %off, %exp_bytes;
    cvt.u64.u32 %ptr, %row;
    mul.lo.u64 %ptr, %ptr, %row_bytes;
    add.u64 %bp, %wd, %off;
    add.u64 %bp, %bp, %ptr;

    mul.wide.u32 %off, %k, %dff;
    shl.b64 %off, %off, 2;
    add.u64 %xp, %hid, %off;

    mov.f32 %eacc, 0f00000000;
    mov.u32 %b, 0;
IQ4_BLK:
    setp.ge.u32 %p0, %b, %nblk;
    @%p0 bra IQ4_KRED;

    ld.global.nc.b16 %hd, [%bp + 0];
    cvt.f32.f16 %fd, %hd;
    ld.global.nc.u16 %hsh, [%bp + 2];
    cvt.u32.u16 %sh, %hsh;

    // ls = ((scales_l[ib>>1] >> (4*(ib&1))) & 0xf) | (((scales_h >> (2*ib)) & 3) << 4)
    shr.u32 %j, %ib, 1;
    cvt.u64.u32 %off, %j;
    add.u64 %ptr, %bp, 4;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %sl, [%ptr];
    and.b32 %sh_s, %ib, 1;
    shl.b32 %sh_s, %sh_s, 2;
    shr.u32 %sl, %sl, %sh_s;
    and.b32 %sl, %sl, 15;

    shl.b32 %sh_s, %ib, 1;
    shr.u32 %sh, %sh, %sh_s;
    and.b32 %sh, %sh, 3;
    shl.b32 %sh, %sh, 4;
    or.b32 %ls, %sl, %sh;
    sub.s32 %ls_s, %ls, 32;
    cvt.rn.f32.s32 %dl, %ls_s;
    mul.rn.f32 %dl, %dl, %fd;

    // Loop j = 0..3 (4 bytes of qs at bp + 8 + ib*16 + g*4 + j)
    mov.f32 %sub, 0f00000000;
    mov.u32 %j, 0;
IQ4_JLOOP:
    setp.ge.u32 %p0, %j, 4;
    @%p0 bra IQ4_JDONE;
    shl.b32 %eidx, %ib, 4;
    mad.lo.u32 %eidx, %g, 4, %eidx;
    add.u32 %eidx, %eidx, %j;
    cvt.u64.u32 %off, %eidx;
    add.u64 %ptr, %bp, 8;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %qb, [%ptr];

    // Low nibble -> elem ib*32 + g*4 + j
    and.b32 %nib, %qb, 15;
    cvt.u64.u32 %off, %nib;
    add.u64 %ptr, %lut, %off;
    ld.global.nc.s8 %kv_s, [%ptr];
    cvt.rn.f32.s32 %fv, %kv_s;

    shl.b32 %eidx, %ib, 5;
    mad.lo.u32 %eidx, %g, 4, %eidx;
    add.u32 %eidx, %eidx, %j;
    mul.wide.u32 %off, %eidx, 4;
    add.u64 %ptr, %xp, %off;
    ld.global.f32 %xv, [%ptr];
    fma.rn.f32 %sub, %fv, %xv, %sub;

    // High nibble -> elem ib*32 + 16 + g*4 + j
    shr.u32 %nib, %qb, 4;
    cvt.u64.u32 %off, %nib;
    add.u64 %ptr, %lut, %off;
    ld.global.nc.s8 %kv_s, [%ptr];
    cvt.rn.f32.s32 %fv, %kv_s;

    add.u64 %ptr, %xp, %off;
    mul.wide.u32 %off, %eidx, 4;
    add.u64 %ptr, %xp, %off;
    ld.global.f32 %xv, [%ptr + 64];  // +16 floats
    fma.rn.f32 %sub, %fv, %xv, %sub;

    add.u32 %j, %j, 1;
    bra IQ4_JLOOP;

IQ4_JDONE:
    fma.rn.f32 %eacc, %dl, %sub, %eacc;
    add.u64 %bp, %bp, 136;
    add.u64 %xp, %xp, 1024;
    add.u32 %b, %b, 1;
    bra IQ4_BLK;

IQ4_KRED:
    fma.rn.f32 %acc, %wt, %eacc, %acc;
    add.u32 %k, %k, 1;
    bra IQ4_KLOOP;

IQ4_STORE:
    shfl.sync.bfly.b32 %shf, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 8, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 4, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 2, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 1, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra IQ4_DONE;
    mul.wide.u32 %off, %row, 4;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %acc;
IQ4_DONE:
    ret;
}

// ============================================================================
// 12. moe_exp_down_q6_k(
//       w_down_exps, exp_hidden, out_moe, topk_ids, topk_w,
//       d_ff_exp, d_model, top_k)
// Grid: d_model / 4 (512), Block: 128 (4 warps, 1 warp = 1 row)
// Q6_K block = 210B for 256 elements (ql[128], qh[64], scales[16], d fp16).
// ============================================================================
.visible .entry moe_exp_down_q6_k(
    .param .u64 p_wd,
    .param .u64 p_hid,
    .param .u64 p_out,
    .param .u64 p_ids,
    .param .u64 p_tw,
    .param .u32 p_dff,
    .param .u32 p_dm,
    .param .u32 p_topk
)
{
    .reg .pred %p0;
    .reg .u32 %r_tid, %warp, %lane, %row, %dff, %dm, %topk, %nblk, %k, %eid, %b;
    .reg .u32 %n128, %l, %is, %ql0, %ql1, %qh0, %q1, %q2, %q3, %q4;
    .reg .s32 %qs, %sc0, %sc1, %sc2, %sc3;
    .reg .b16 %hd;
    .reg .f32 %fd, %acc, %eacc, %sub, %wt, %fv, %xv, %fs, %shf;
    .reg .u64 %wd, %hid, %out, %ids, %tw, %row_bytes, %exp_bytes, %bp, %xp, %off, %ptr;

    ld.param.u64 %wd, [p_wd];
    ld.param.u64 %hid, [p_hid];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %ids, [p_ids];
    ld.param.u64 %tw, [p_tw];
    ld.param.u32 %dff, [p_dff];
    ld.param.u32 %dm, [p_dm];
    ld.param.u32 %topk, [p_topk];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %row, %ctaid.x;
    mad.lo.u32 %row, %row, 4, %warp;
    setp.ge.u32 %p0, %row, %dm;
    @%p0 bra MQ6_DONE;

    shr.u32 %nblk, %dff, 8;
    mul.wide.u32 %row_bytes, %nblk, 210;
    cvt.u64.u32 %off, %dm;
    mul.lo.u64 %exp_bytes, %row_bytes, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %k, 0;
MQ6_KLOOP:
    setp.ge.u32 %p0, %k, %topk;
    @%p0 bra MQ6_STORE;

    mul.wide.u32 %off, %k, 4;
    add.u64 %ptr, %ids, %off; ld.global.u32 %eid, [%ptr];
    add.u64 %ptr, %tw, %off;  ld.global.f32 %wt, [%ptr];

    cvt.u64.u32 %off, %eid;
    mul.lo.u64 %off, %off, %exp_bytes;
    cvt.u64.u32 %ptr, %row;
    mul.lo.u64 %ptr, %ptr, %row_bytes;
    add.u64 %bp, %wd, %off;
    add.u64 %bp, %bp, %ptr;

    mul.wide.u32 %off, %k, %dff;
    shl.b64 %off, %off, 2;
    add.u64 %xp, %hid, %off;

    mov.f32 %eacc, 0f00000000;
    mov.u32 %b, 0;
MQ6_BLK:
    setp.ge.u32 %p0, %b, %nblk;
    @%p0 bra MQ6_KRED;

    ld.global.nc.b16 %hd, [%bp + 208];
    cvt.f32.f16 %fd, %hd;

    // Two halves of 128 elements: n128 = 0, 1; lane l = 0..31 handles l, l+32, l+64, l+96
    mov.u32 %n128, 0;
MQ6_HALF:
    setp.ge.u32 %p0, %n128, 2;
    @%p0 bra MQ6_NEXTBLK;

    // ql at bp + n128*64 + lane, ql+32; qh at bp + 128 + n128*32 + lane
    shl.b32 %l, %n128, 6;
    add.u32 %l, %l, %lane;
    cvt.u64.u32 %off, %l;
    add.u64 %ptr, %bp, %off;
    ld.global.nc.u8 %ql0, [%ptr + 0];
    ld.global.nc.u8 %ql1, [%ptr + 32];

    shl.b32 %l, %n128, 5;
    add.u32 %l, %l, %lane;
    cvt.u64.u32 %off, %l;
    add.u64 %ptr, %bp, 128;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.u8 %qh0, [%ptr];

    // is = n128*8 + (lane >> 4)
    shr.u32 %is, %lane, 4;
    mad.lo.u32 %is, %n128, 8, %is;
    cvt.u64.u32 %off, %is;
    add.u64 %ptr, %bp, 192;
    add.u64 %ptr, %ptr, %off;
    ld.global.nc.s8 %sc0, [%ptr + 0];
    ld.global.nc.s8 %sc1, [%ptr + 2];
    ld.global.nc.s8 %sc2, [%ptr + 4];
    ld.global.nc.s8 %sc3, [%ptr + 6];

    // x base for this half: xp + (n128*128 + lane)*4
    shl.b32 %l, %n128, 7;
    add.u32 %l, %l, %lane;
    mul.wide.u32 %off, %l, 4;
    add.u64 %ptr, %xp, %off;

    mov.f32 %sub, 0f00000000;
    // q1 = (ql0 & 0xF) | ((qh0 & 3) << 4) - 32
    and.b32 %q1, %ql0, 15; and.b32 %q2, %qh0, 3; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    sub.s32 %qs, %q1, 32; cvt.rn.f32.s32 %fv, %qs; cvt.rn.f32.s32 %fs, %sc0; mul.rn.f32 %fv, %fv, %fs;
    ld.global.f32 %xv, [%ptr + 0]; fma.rn.f32 %sub, %fv, %xv, %sub;

    // q2 = (ql1 & 0xF) | (((qh0 >> 2) & 3) << 4) - 32
    and.b32 %q1, %ql1, 15; bfe.u32 %q2, %qh0, 2, 2; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    sub.s32 %qs, %q1, 32; cvt.rn.f32.s32 %fv, %qs; cvt.rn.f32.s32 %fs, %sc1; mul.rn.f32 %fv, %fv, %fs;
    ld.global.f32 %xv, [%ptr + 128]; fma.rn.f32 %sub, %fv, %xv, %sub;

    // q3 = (ql0 >> 4) | (((qh0 >> 4) & 3) << 4) - 32
    shr.u32 %q1, %ql0, 4; bfe.u32 %q2, %qh0, 4, 2; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    sub.s32 %qs, %q1, 32; cvt.rn.f32.s32 %fv, %qs; cvt.rn.f32.s32 %fs, %sc2; mul.rn.f32 %fv, %fv, %fs;
    ld.global.f32 %xv, [%ptr + 256]; fma.rn.f32 %sub, %fv, %xv, %sub;

    // q4 = (ql1 >> 4) | (((qh0 >> 6) & 3) << 4) - 32
    shr.u32 %q1, %ql1, 4; shr.u32 %q2, %qh0, 6; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    sub.s32 %qs, %q1, 32; cvt.rn.f32.s32 %fv, %qs; cvt.rn.f32.s32 %fs, %sc3; mul.rn.f32 %fv, %fv, %fs;
    ld.global.f32 %xv, [%ptr + 384]; fma.rn.f32 %sub, %fv, %xv, %sub;

    fma.rn.f32 %eacc, %fd, %sub, %eacc;
    add.u32 %n128, %n128, 1;
    bra MQ6_HALF;

MQ6_NEXTBLK:
    add.u64 %bp, %bp, 210;
    add.u64 %xp, %xp, 1024;
    add.u32 %b, %b, 1;
    bra MQ6_BLK;

MQ6_KRED:
    fma.rn.f32 %acc, %wt, %eacc, %acc;
    add.u32 %k, %k, 1;
    bra MQ6_KLOOP;

MQ6_STORE:
    shfl.sync.bfly.b32 %shf, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 8, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 4, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 2, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    shfl.sync.bfly.b32 %shf, %acc, 1, 31, 0xffffffff;  add.f32 %acc, %acc, %shf;
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra MQ6_DONE;
    mul.wide.u32 %off, %row, 4;
    add.u64 %ptr, %out, %off;
    st.global.f32 [%ptr], %acc;
MQ6_DONE:
    ret;
}
"""
