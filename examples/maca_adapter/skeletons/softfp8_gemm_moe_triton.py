"""C600 Wave64 FlagTree-Triton skeleton: Soft-FP8 block-scale GEMM / MoE tile.

Compliance & Wave64 guards:
- BLOCK_M=32 (>=16 avoids FlagTree metax ICE KP25), BLOCK_N=64, BLOCK_K=64
- num_warps=4 (<=16), num_stages=2 (<=2)
- Explicit FP8->BF16 unpack before tl.dot (avoids KP34 unverified direct FP8 MMA).
"""

import triton
import triton.language as tl

BLOCK_M = tl.constexpr(32)
BLOCK_N = tl.constexpr(64)
BLOCK_K = tl.constexpr(64)


@triton.jit
def softfp8_blockscale_gemm_kernel(
    a_ptr,
    b_fp8_ptr,
    b_scale_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bsk,
    stride_bsn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
            other=0.0,
        ).to(tl.bfloat16)
        b_raw = tl.load(
            b_fp8_ptr + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(k_idx[:, None] < K) & (offs_n[None, :] < N),
            other=0,
        )
        b_scale = tl.load(
            b_scale_ptr + (k0 // BK) * stride_bsk + offs_n[None, :] * stride_bsn,
            mask=offs_n[None, :] < N,
            other=1.0,
        ).to(tl.float32)
        b_bf16 = (b_raw.to(tl.bfloat16).to(tl.float32) * b_scale).to(tl.bfloat16)
        acc = tl.dot(a, b_bf16, acc=acc)

    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc.to(tl.bfloat16),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def launch_softfp8_gemm(a, b_fp8, b_scale, c):
    m, k = a.shape
    _, n = b_fp8.shape
    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
    softfp8_blockscale_gemm_kernel[grid](
        a,
        b_fp8,
        b_scale,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b_fp8.stride(0),
        b_fp8.stride(1),
        b_scale.stride(0),
        b_scale.stride(1),
        c.stride(0),
        c.stride(1),
        BM=BLOCK_M,
        BN=BLOCK_N,
        BK=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    return c
