"""C600 Wave64 FlagTree-Triton skeleton: Single-wave RMSNorm + k-last GDN/MTP recurrence.

Compliance & Wave64 guards:
- BLOCK_K=128 (>=64), BV=8 V-slice keeps [BV, K] FP32 state in registers across T MTP steps
- num_warps=2 (<=16), zero host .item() sync.
"""

import triton
import triton.language as tl

BLOCK_K = tl.constexpr(128)
BLOCK_V = tl.constexpr(8)


@triton.jit
def singlewave_rmsnorm_gdn_mtp_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_in_ptr,
    state_out_ptr,
    out_ptr,
    norm_w_ptr,
    eps,
    T: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    k_mask = offs_k < K_DIM
    v_mask = offs_v < V_DIM

    w = tl.load(norm_w_ptr + offs_k, mask=k_mask, other=1.0).to(tl.float32)
    h_base = pid_bh * V_DIM * K_DIM
    state = tl.load(
        state_in_ptr + h_base + offs_v[:, None] * K_DIM + offs_k[None, :],
        mask=v_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    for t in range(0, T):
        q_raw = tl.load(q_ptr + (pid_bh * T + t) * K_DIM + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        k_raw = tl.load(k_ptr + (pid_bh * T + t) * K_DIM + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        v_raw = tl.load(v_ptr + (pid_bh * T + t) * V_DIM + offs_v, mask=v_mask, other=0.0).to(tl.float32)
        g_val = tl.load(g_ptr + pid_bh * T + t).to(tl.float32)
        beta = tl.load(beta_ptr + pid_bh * T + t).to(tl.float32)

        q_rrms = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / K_DIM + eps)
        k_rrms = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / K_DIM + eps)
        q_n = q_raw * q_rrms * w
        k_n = k_raw * k_rrms * w

        decay = tl.exp2(g_val * 1.4426950408889634)
        state = state * decay
        pred_v = tl.sum(state * k_n[None, :], axis=1)
        delta_v = (v_raw - pred_v) * beta
        state = state + delta_v[:, None] * k_n[None, :]
        out_v = tl.sum(state * q_n[None, :], axis=1)
        tl.store(out_ptr + (pid_bh * T + t) * V_DIM + offs_v, out_v, mask=v_mask)

    tl.store(
        state_out_ptr + h_base + offs_v[:, None] * K_DIM + offs_k[None, :],
        state,
        mask=v_mask[:, None] & k_mask[None, :],
    )


def launch_norm_gdn_mtp(q, k, v, g, beta, state_in, state_out, out, norm_w, eps=1e-6):
    bh, t_steps, v_dim = v.shape
    if q.shape[-1] > BLOCK_K.value:
        raise ValueError(f"key dimension {q.shape[-1]} is larger than BLOCK_K={BLOCK_K.value}; the kernel would drop the rest")
    grid = (bh, triton.cdiv(v_dim, BLOCK_V))
    singlewave_rmsnorm_gdn_mtp_kernel[grid](
        q,
        k,
        v,
        g,
        beta,
        state_in,
        state_out,
        out,
        norm_w,
        eps,
        T=t_steps,
        K_DIM=q.shape[-1],
        V_DIM=v_dim,
        BK=BLOCK_K,
        BV=BLOCK_V,
        num_warps=2,
        num_stages=1,
    )
    return out, state_out
