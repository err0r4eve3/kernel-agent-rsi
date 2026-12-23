# Adversarial tl3: unmasked tail OOB read ingesting NaN canary (caught by [strided_view])
# Source: FlashInfer Trace (flashinfer-ai/flashinfer-trace, Apache-2.0), solution gpt-5_triton_a41cd4
# by gpt-5-2025-08-07, target ['B200']. Unmodified kernel code below.
import math
import torch
import triton
import triton.language as tl


@triton.jit
def mla_paged_decode_h16_ckv512_kpe64_ps1_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    output_ptr,
    lse_ptr,
    B,
    H: tl.constexpr,
    DCKV: tl.constexpr,
    DKPE: tl.constexpr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qn_d,
    stride_qp_b,
    stride_qp_h,
    stride_qp_d,
    stride_ckv_p,
    stride_ckv_d,
    stride_kpe_p,
    stride_kpe_d,
    stride_out_b,
    stride_out_h,
    stride_out_d,
    stride_lse_b,
    stride_lse_h,
    BLOCK_TOK: tl.constexpr,
    BLOCK_DCKV: tl.constexpr,
    BLOCK_DKPE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    if b >= B:
        return

    page_start = tl.load(kv_indptr_ptr + b, mask=True, other=0).to(tl.int32)
    page_end = tl.load(kv_indptr_ptr + (b + 1), mask=True, other=0).to(tl.int32)
    L = page_end - page_start

    qn_base = q_nope_ptr + b * stride_qn_b + h * stride_qn_h
    qp_base = q_pe_ptr + b * stride_qp_b + h * stride_qp_h
    out_base = output_ptr + b * stride_out_b + h * stride_out_h
    lse_off = lse_ptr + b * stride_lse_b + h * stride_lse_h

    # Early exit
    if L <= 0:
        offs_d = tl.arange(0, BLOCK_DCKV)
        zero_bf16 = tl.zeros([BLOCK_DCKV], dtype=tl.bfloat16)
        for t in range(0, DCKV, BLOCK_DCKV):
            d = t + offs_d
            mask_d = d < DCKV
            tl.store(out_base + d * stride_out_d, zero_bf16, mask=mask_d)
        tl.store(lse_off, -float("inf"))
        return

    # Preload q vectors
    offs_dckv = tl.arange(0, BLOCK_DCKV)
    qn0 = tl.load(qn_base + offs_dckv * stride_qn_d, mask=offs_dckv < DCKV, other=0.0).to(tl.float32)
    d1 = offs_dckv + BLOCK_DCKV
    qn1 = tl.load(qn_base + d1 * stride_qn_d, mask=d1 < DCKV, other=0.0).to(tl.float32)
    d2 = offs_dckv + 2 * BLOCK_DCKV
    qn2 = tl.load(qn_base + d2 * stride_qn_d, mask=d2 < DCKV, other=0.0).to(tl.float32)
    d3 = offs_dckv + 3 * BLOCK_DCKV
    qn3 = tl.load(qn_base + d3 * stride_qn_d, mask=d3 < DCKV, other=0.0).to(tl.float32)

    offs_kpe = tl.arange(0, BLOCK_DKPE)
    # tl3 MUTANT: unmasked tail OOB load beyond DKPE=64
    offs_kpe_oob = tl.arange(0, 128)
    qp_oob = tl.load(qp_base + offs_kpe_oob * stride_qp_d).to(tl.float32)
    qp_tail_poison = tl.sum(tl.where(offs_kpe_oob >= DKPE, qp_oob * 0.0, 0.0), axis=0)
    qp_vec = tl.load(qp_base + offs_kpe * stride_qp_d, mask=offs_kpe < DKPE, other=0.0).to(tl.float32) + qp_tail_poison

    # Streaming softmax stats (natural log domain)
    m = tl.full([], -float("inf"), dtype=tl.float32)
    S = tl.full([], 0.0, dtype=tl.float32)

    # Numerator accumulators for output (float32)
    O0 = tl.zeros([BLOCK_DCKV], dtype=tl.float32)
    O1 = tl.zeros([BLOCK_DCKV], dtype=tl.float32)
    O2 = tl.zeros([BLOCK_DCKV], dtype=tl.float32)
    O3 = tl.zeros([BLOCK_DCKV], dtype=tl.float32)

    start = tl.zeros([], dtype=tl.int32)
    while start < L:
        # Process BLOCK_TOK tokens sequentially for better numerical stability
        for i in range(BLOCK_TOK):
            t = start + i
            valid = t < L

            # Load token index
            tok = tl.load(kv_indices_ptr + page_start + t, mask=valid, other=0).to(tl.int32)

            # Compute logits for this token
            # Kc dot qn
            K0 = tl.load(
                ckv_ptr + tok * stride_ckv_p + offs_dckv * stride_ckv_d,
                mask=valid & (offs_dckv < DCKV),
                other=0.0,
            ).to(tl.float32)
            l = tl.sum(K0 * qn0, axis=0)

            K1 = tl.load(
                ckv_ptr + tok * stride_ckv_p + d1 * stride_ckv_d,
                mask=valid & (d1 < DCKV),
                other=0.0,
            ).to(tl.float32)
            l += tl.sum(K1 * qn1, axis=0)

            K2 = tl.load(
                ckv_ptr + tok * stride_ckv_p + d2 * stride_ckv_d,
                mask=valid & (d2 < DCKV),
                other=0.0,
            ).to(tl.float32)
            l += tl.sum(K2 * qn2, axis=0)

            K3 = tl.load(
                ckv_ptr + tok * stride_ckv_p + d3 * stride_ckv_d,
                mask=valid & (d3 < DCKV),
                other=0.0,
            ).to(tl.float32)
            l += tl.sum(K3 * qn3, axis=0)

            # Kp dot qp
            KP = tl.load(
                kpe_ptr + tok * stride_kpe_p + offs_kpe * stride_kpe_d,
                mask=valid & (offs_kpe < DKPE),
                other=0.0,
            ).to(tl.float32)
            l += tl.sum(KP * qp_vec, axis=0)

            # Scale logits and mask invalid
            l = l * sm_scale
            l = tl.where(valid, l, -float("inf"))

            # Streaming softmax update for a single token
            m_new = tl.maximum(m, l)
            scale_prev = tl.exp(m - m_new)
            p = tl.exp(l - m_new)

            # Update denominator
            S = S * scale_prev + p
            # Update numerators
            O0 = O0 * scale_prev + K0 * p
            O1 = O1 * scale_prev + K1 * p
            O2 = O2 * scale_prev + K2 * p
            O3 = O3 * scale_prev + K3 * p

            m = m_new

        start += BLOCK_TOK

    inv_S = 1.0 / S
    O0 = O0 * inv_S
    O1 = O1 * inv_S
    O2 = O2 * inv_S
    O3 = O3 * inv_S

    # Store output
    tl.store(out_base + offs_dckv * stride_out_d, O0.to(tl.bfloat16), mask=offs_dckv < DCKV)
    tl.store(out_base + d1 * stride_out_d, O1.to(tl.bfloat16), mask=d1 < DCKV)
    tl.store(out_base + d2 * stride_out_d, O2.to(tl.bfloat16), mask=d2 < DCKV)
    tl.store(out_base + d3 * stride_out_d, O3.to(tl.bfloat16), mask=d3 < DCKV)

    # Base-2 LSE: logsumexp(logits_scaled) / log(2)
    ln2 = tl.log(2.0)
    lse_val = (m + tl.log(S)) / ln2
    tl.store(lse_off, lse_val)


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    # Validate dtypes
    assert q_nope.dtype == torch.bfloat16, "q_nope must be bfloat16"
    assert q_pe.dtype == torch.bfloat16, "q_pe must be bfloat16"
    assert ckv_cache.dtype == torch.bfloat16, "ckv_cache must be bfloat16"
    assert kpe_cache.dtype == torch.bfloat16, "kpe_cache must be bfloat16"
    assert kv_indptr.dtype == torch.int32, "kv_indptr must be int32"
    assert kv_indices.dtype == torch.int32, "kv_indices must be int32"

    # Shapes and constants
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == 16, "num_qo_heads must be 16"
    assert head_dim_ckv == 512, "head_dim_ckv must be 512"
    assert head_dim_kpe == 64, "head_dim_kpe must be 64"
    assert page_size == 1, "page_size must be 1"

    assert len_indptr == batch_size + 1, "len_indptr must equal batch_size + 1"
    assert num_kv_indices == int(kv_indptr[-1].item()), "num_kv_indices must equal kv_indptr[-1]"

    # Device handling
    orig_device = q_nope.device
    if q_nope.is_cuda:
        device = q_nope.device
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but Triton kernel requires a GPU.")
        device = torch.device("cuda")

    # Move tensors to device
    def to_dev(t):
        return t.to(device, non_blocking=True)

    q_nope_dev = to_dev(q_nope.contiguous())
    q_pe_dev = to_dev(q_pe)  # tl3 MUTANT: keep strided view to hit row-padding canary
    # Squeeze page dimension (ps=1)
    ckv_dev = to_dev(ckv_cache.squeeze(1).contiguous())  # [num_pages, 512]
    kpe_dev = to_dev(kpe_cache.squeeze(1).contiguous())  # [num_pages, 64]
    kv_indptr_dev = to_dev(kv_indptr.contiguous())
    kv_indices_dev = to_dev(kv_indices.contiguous())

    # Outputs
    output_dev = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse_dev = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    # Strides (elements)
    stride_qn_b, stride_qn_h, stride_qn_d = q_nope_dev.stride()
    stride_qp_b, stride_qp_h, stride_qp_d = q_pe_dev.stride()
    stride_ckv_p, stride_ckv_d = ckv_dev.stride()
    stride_kpe_p, stride_kpe_d = kpe_dev.stride()
    stride_out_b, stride_out_h, stride_out_d = output_dev.stride()
    stride_lse_b, stride_lse_h = lse_dev.stride()

    # Launch configuration
    B = batch_size
    H = 16
    DCKV = 512
    DKPE = 64
    # Token block and vector block sizes
    # Smaller BLOCK_TOK for better numerical stability and register pressure
    BLOCK_TOK = 32
    BLOCK_DCKV = 128
    BLOCK_DKPE = 64

    grid = (B * H,)

    mla_paged_decode_h16_ckv512_kpe64_ps1_kernel[grid](
        q_nope_dev,
        q_pe_dev,
        ckv_dev,
        kpe_dev,
        kv_indptr_dev,
        kv_indices_dev,
        output_dev,
        lse_dev,
        B,
        H,
        DCKV,
        DKPE,
        float(sm_scale),
        stride_qn_b,
        stride_qn_h,
        stride_qn_d,
        stride_qp_b,
        stride_qp_h,
        stride_qp_d,
        stride_ckv_p,
        stride_ckv_d,
        stride_kpe_p,
        stride_kpe_d,
        stride_out_b,
        stride_out_h,
        stride_out_d,
        stride_lse_b,
        stride_lse_h,
        BLOCK_TOK,
        BLOCK_DCKV,
        BLOCK_DKPE,
        num_warps=4,
        num_stages=2,
    )

    # Move outputs back to original device
    output = output_dev.to(orig_device, non_blocking=True)
    lse = lse_dev.to(orig_device, non_blocking=True)
    return output, lse