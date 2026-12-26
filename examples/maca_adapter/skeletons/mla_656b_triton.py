"""C600 Wave64 FlagTree-Triton skeleton: FlashMLA 656B compressed KV paged Split-KV decode.

Compliance: zero vendor secrets, zero confidential hardware constants.
Wave64 guards: BLOCK_N=64, BLOCK_D=64 (>=64), num_warps=4 (<=16), num_stages=2 (<=2),
and Stage-2 mid_out load explicitly masked by (lse > -inf).
"""

import triton
import triton.language as tl

HEAD_DIM_NOPE = tl.constexpr(512)
HEAD_DIM_ROPE = tl.constexpr(64)
BLOCK_N = tl.constexpr(64)
BLOCK_D = tl.constexpr(64)
NUM_SPLITS = tl.constexpr(4)


@triton.jit
def mla_656b_stage1_kernel(
    q_ptr,
    ckv_ptr,
    kpe_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    seq_lens_ptr,
    scale,
    stride_q_bh,
    stride_kv_t,
    stride_mid_bh,
    stride_mid_s,
    HEAD_DIM_V: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + pid_bh)
    total_blks = tl.cdiv(seq_len, BLOCK_KV)
    blks_per_split = tl.cdiv(total_blks, SPLITS)
    b_start = pid_s * blks_per_split
    b_end = tl.minimum(total_blks, b_start + blks_per_split)

    offs_d = tl.arange(0, BLOCK_DV)
    m_i = tl.full([1], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    q_row = tl.load(q_ptr + pid_bh * stride_q_bh + offs_d, mask=offs_d < HEAD_DIM_V, other=0.0).to(tl.float32)
    for blk in range(b_start, b_end):
        offs_n = blk * BLOCK_KV + tl.arange(0, BLOCK_KV)
        kv_mask = offs_n < seq_len
        kv_tile = tl.load(
            ckv_ptr + offs_n[:, None] * stride_kv_t + offs_d[None, :],
            mask=kv_mask[:, None] & (offs_d[None, :] < HEAD_DIM_V),
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(kv_tile * q_row[None, :], axis=1) * scale
        scores = tl.where(kv_mask, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.exp2((scores - m_new) * 1.4426950408889634)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(kv_tile * p[:, None], axis=0)
        m_i = m_new

    out_base = mid_out_ptr + pid_bh * stride_mid_bh + pid_s * stride_mid_s
    lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
    tl.store(mid_lse_ptr + pid_bh * SPLITS + pid_s, lse_val)
    if b_start < b_end:
        tl.store(out_base + offs_d, acc / tl.maximum(l_i, 1e-12), mask=offs_d < HEAD_DIM_V)


@triton.jit
def mla_656b_stage2_combine_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    stride_mid_bh,
    stride_mid_s,
    stride_out_bh,
    HEAD_DIM_V: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_s = tl.arange(0, SPLITS)
    offs_d = tl.arange(0, BLOCK_DV)
    lse = tl.load(mid_lse_ptr + pid_bh * SPLITS + offs_s)
    lse_max = tl.max(lse, axis=0)
    s_valid = lse > float("-inf")
    w = tl.where(s_valid, tl.exp2((lse - lse_max) * 1.4426950408889634), 0.0)
    denom = tl.sum(w, axis=0)
    vals = tl.load(
        mid_out_ptr + pid_bh * stride_mid_bh + offs_s[:, None] * stride_mid_s + offs_d[None, :],
        mask=s_valid[:, None] & (offs_d[None, :] < HEAD_DIM_V),
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(vals * w[:, None], axis=0) / tl.where(denom > 0.0, denom, 1.0)
    tl.store(out_ptr + pid_bh * stride_out_bh + offs_d, out, mask=offs_d < HEAD_DIM_V)


def launch_mla_656b(q, ckv, kpe, mid_out, mid_lse, out, seq_lens, scale):
    bh = q.shape[0]
    mla_656b_stage1_kernel[(bh, NUM_SPLITS)](
        q,
        ckv,
        kpe,
        mid_out,
        mid_lse,
        seq_lens,
        scale,
        q.stride(0),
        ckv.stride(0),
        mid_out.stride(0),
        mid_out.stride(1),
        HEAD_DIM_V=HEAD_DIM_NOPE,
        BLOCK_KV=BLOCK_N,
        BLOCK_DV=BLOCK_D,
        SPLITS=NUM_SPLITS,
        num_warps=4,
        num_stages=2,
    )
    mla_656b_stage2_combine_kernel[(bh,)](
        mid_out,
        mid_lse,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        out.stride(0),
        HEAD_DIM_V=HEAD_DIM_NOPE,
        BLOCK_DV=BLOCK_D,
        SPLITS=NUM_SPLITS,
        num_warps=4,
        num_stages=1,
    )
    return out
