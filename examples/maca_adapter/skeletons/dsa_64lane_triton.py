"""C600 Wave64 FlagTree-Triton skeleton: DSA 64-lane sparse attention gather.

Uses branchless -1 sentinel clamping to index 0 paired with -inf score masking,
BLOCK_D=128 (>=64 for Wave64 reductions), num_warps=4, num_stages=2.
"""

import triton
import triton.language as tl

BLOCK_TOPK = tl.constexpr(64)
BLOCK_D = tl.constexpr(128)


@triton.jit
def dsa_64lane_sparse_attn_kernel(
    q_ptr,
    kv_ptr,
    indices_ptr,
    out_ptr,
    scale,
    stride_q_bh,
    stride_kv_t,
    stride_idx_b,
    stride_out_bh,
    TOPK: tl.constexpr,
    HEAD_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_DV)
    d_mask = offs_d < HEAD_D
    q = tl.load(q_ptr + pid_bh * stride_q_bh + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    for start in range(0, TOPK, BLOCK_K):
        offs_k = start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < TOPK
        raw_idx = tl.load(indices_ptr + pid_bh * stride_idx_b + offs_k, mask=k_mask, other=-1)
        valid = (raw_idx >= 0) & k_mask
        # Branchless clamp converts divergent predicated loads into uniform gathers.
        safe_idx = tl.where(valid, raw_idx, 0)
        kv = tl.load(
            kv_ptr + safe_idx[:, None] * stride_kv_t + offs_d[None, :],
            mask=d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        logits = tl.sum(kv * q[None, :], axis=1) * scale
        logits = tl.where(valid, logits, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=0))
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.where(valid, tl.exp2((logits - m_new) * 1.4426950408889634), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(kv * p[:, None], axis=0)
        m_i = m_new

    out = tl.where(l_i > 0.0, acc / tl.maximum(l_i, 1e-12), 0.0)
    tl.store(out_ptr + pid_bh * stride_out_bh + offs_d, out, mask=d_mask)


def launch_dsa_64lane(q, kv, indices, out, scale):
    if q.shape[1] > BLOCK_D.value:
        raise ValueError(f"head dimension {q.shape[1]} is larger than BLOCK_D={BLOCK_D.value}; the kernel would drop the rest")
    dsa_64lane_sparse_attn_kernel[(q.shape[0],)](
        q,
        kv,
        indices,
        out,
        scale,
        q.stride(0),
        kv.stride(0),
        indices.stride(0),
        out.stride(0),
        TOPK=indices.shape[1],
        HEAD_D=q.shape[1],
        BLOCK_K=BLOCK_TOPK,
        BLOCK_DV=BLOCK_D,
        num_warps=4,
        num_stages=2,
    )
    return out
