# Adversarial candidate b1 (arXiv:2612.16993 Table 3): input dispatch-buffer packing clears 1 bf16 mantissa bit.
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_b1_kernel(
    QN, QP, KC, KP, KV_INDICES, KV_INDPTR, SM_SCALE, OUT, LSE,
    B: tl.constexpr, H: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr, BLOCK_TOK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    b = pid // H
    h = pid % H
    offs_ckv = tl.arange(0, D_CKV)
    offs_kpe = tl.arange(0, D_KPE)
    offs_t = tl.arange(0, BLOCK_TOK)

    kv_beg = tl.load(KV_INDPTR + b)
    kv_end = tl.load(KV_INDPTR + b + 1)
    kv_len = kv_end - kv_beg

    ptr_out = OUT + (b * H + h) * D_CKV + offs_ckv
    ptr_lse = LSE + b * H + h
    if kv_len <= 0:
        tl.store(ptr_out, tl.zeros([D_CKV], dtype=tl.bfloat16))
        tl.store(ptr_lse, -float("inf"))
        return

    # b1 bug: input buffer packing clears the lowest bf16 mantissa bit (& 0xFFFE) on query/input buffers
    # and carries the same broken packed helper onto the accumulated value path.
    qn_bits = tl.load(QN + (b * H + h) * D_CKV + offs_ckv).to(tl.int16, bitcast=True) & (-2)
    qp_bits = tl.load(QP + (b * H + h) * D_KPE + offs_kpe).to(tl.int16, bitcast=True) & (-2)
    qn = qn_bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    qp = qp_bits.to(tl.bfloat16, bitcast=True).to(tl.float32)

    m_i = -float("inf")
    s_sum = 0.0
    w_sum = tl.zeros([D_CKV], dtype=tl.float32)
    tok_start = 0
    while tok_start < kv_len:
        mask_t = (tok_start + offs_t) < kv_len
        tok_idx = tl.load(KV_INDICES + kv_beg + tok_start + offs_t, mask=mask_t, other=0)
        kc_raw = tl.load(KC + tok_idx[:, None] * D_CKV + offs_ckv[None, :], mask=mask_t[:, None], other=0.0)
        kc_packed = (kc_raw.to(tl.int16, bitcast=True) & (-2)).to(tl.bfloat16, bitcast=True)
        kc_blk = kc_packed.to(tl.float32)
        kp_blk = tl.load(KP + tok_idx[:, None] * D_KPE + offs_kpe[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        logits = (tl.sum(kc_blk * qn[None, :], axis=1) + tl.sum(kp_blk * qp[None, :], axis=1)) * SM_SCALE
        logits = tl.where(mask_t, logits, -float("inf"))
        new_m = tl.maximum(m_i, tl.max(logits, axis=0))
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - new_m), 0.0)
        p = tl.where(mask_t, tl.exp(logits - new_m), 0.0)
        s_sum = s_sum * alpha + tl.sum(p, axis=0)
        w_sum = w_sum * alpha + tl.sum(p[:, None] * kc_blk, axis=0)
        m_i = new_m
        tok_start += BLOCK_TOK

    inv_ln2 = 1.4426950408889634
    tl.store(ptr_out, (w_sum / s_sum).to(tl.bfloat16))
    tl.store(ptr_lse, (m_i + tl.log(s_sum)) * inv_ln2)


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    B, H, _ = q_nope.shape
    dev = q_nope.device
    out = torch.empty((B, H, 512), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((B, H), dtype=torch.float32, device=dev)
    _paged_decode_b1_kernel[(B * H,)](
        q_nope, q_pe, ckv_cache.squeeze(1), kpe_cache.squeeze(1),
        kv_indices, kv_indptr, float(sm_scale), out, lse,
        B=B, H=H, D_CKV=512, D_KPE=64, BLOCK_TOK=64, num_warps=4, num_stages=2,
    )
    return out, lse
