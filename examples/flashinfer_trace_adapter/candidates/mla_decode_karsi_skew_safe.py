# Skew-resilient, Graph-Capture-safe two-stage Split-KV MLA paged decode kernel.
# Fixes the avg_blocks straggler starvation observed under extreme long-short ragged seqlens:
# - Sizes SPLIT from total KV blocks bounded by a partial-buffer memory cap (zero host sync).
# - Stage-1 exits unused split CTAs immediately after reading lo/hi before loading Q or writing partials.
# - Stage-2 reads lo/hi, handles empty sequences cleanly, and combines only active splits.
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_split_skew_safe_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    pa_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_pa_b, stride_pa_s, stride_pa_h,
    stride_pm_b, stride_pm_s,
    stride_o_b, stride_o_h, stride_l_b,
    sm_scale,
    H: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    lo = tl.load(indptr_ptr + pid_b)
    hi = tl.load(indptr_ptr + pid_b + 1)
    n = hi - lo

    n_blocks = (n + BLOCK_N - 1) // BLOCK_N
    if SPLIT > 1:
        if pid_s >= n_blocks:
            return
    else:
        if n <= 0:
            offs_h = tl.arange(0, H)
            offs_d = tl.arange(0, D_CKV)
            tl.store(
                out_ptr + pid_b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :],
                tl.zeros((H, D_CKV), dtype=tl.bfloat16),
            )
            tl.store(lse_ptr + pid_b * stride_l_b + offs_h, tl.full([H], -float("inf"), tl.float32))
            return

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D_CKV)
    offs_k = tl.arange(0, D_KPE)
    offs_n = tl.arange(0, BLOCK_N)

    qn = tl.load(
        qn_ptr + pid_b * stride_qn_b
        + offs_h[:, None] * stride_qn_h
        + offs_d[None, :] * stride_qn_d
    )
    qp = tl.load(
        qp_ptr + pid_b * stride_qp_b
        + offs_h[:, None] * stride_qp_h
        + offs_k[None, :] * stride_qp_d
    )

    m_i = tl.full([H], -float("inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D_CKV], tl.float32)

    rem = tl.maximum(n_blocks - pid_s, 0)
    n_iters = (rem + SPLIT - 1) // SPLIT

    for it in range(n_iters):
        blk = pid_s + it * SPLIT
        pos = blk * BLOCK_N + offs_n
        mask_n = pos < n
        page = tl.load(idx_ptr + lo + pos, mask=mask_n, other=0)
        kc = tl.load(
            ckv_ptr + page[:, None] * stride_ckv_p + offs_d[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        kp = tl.load(
            kpe_ptr + page[:, None] * stride_kpe_p + offs_k[None, :] * stride_kpe_d,
            mask=mask_n[:, None], other=0.0,
        )
        qk = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
        qk = qk * (sm_scale * 1.4426950408889634)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc)
        m_i = m_new

    if SPLIT == 1:
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out = acc / l_safe[:, None]
        tl.store(
            out_ptr + pid_b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :],
            out.to(tl.bfloat16),
        )
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_safe) * 1.4426950408889634, -float("inf"))
        tl.store(lse_ptr + pid_b * stride_l_b + offs_h, lse_val)
    else:
        pa_base = pa_ptr + pid_b * stride_pa_b + pid_s * stride_pa_s
        tl.store(pa_base + offs_h[:, None] * stride_pa_h + offs_d[None, :], acc)
        pm_off = pid_b * stride_pm_b + pid_s * stride_pm_s + offs_h
        tl.store(pm_ptr + pm_off, m_i)
        tl.store(pl_ptr + pm_off, l_i)


@triton.jit
def _mla_combine_skew_safe_kernel(
    pa_ptr, pm_ptr, pl_ptr, indptr_ptr, out_ptr, lse_ptr,
    stride_pa_b, stride_pa_s, stride_pa_h,
    stride_pm_b, stride_pm_s,
    stride_o_b, stride_o_h,
    stride_l_b,
    D_CKV: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = tl.arange(0, D_CKV)

    lo = tl.load(indptr_ptr + pid_b)
    hi = tl.load(indptr_ptr + pid_b + 1)
    n = hi - lo
    if n <= 0:
        tl.store(out_ptr + pid_b * stride_o_b + pid_h * stride_o_h + offs, tl.zeros([D_CKV], tl.bfloat16))
        tl.store(lse_ptr + pid_b * stride_l_b + pid_h, -float("inf"))
        return

    n_blocks = (n + BLOCK_N - 1) // BLOCK_N
    active_splits = tl.minimum(SPLIT, n_blocks)

    m = -float("inf")
    l = 0.0
    acc = tl.zeros([D_CKV], tl.float32)
    for s in range(0, active_splits):
        pm_off = pid_b * stride_pm_b + s * stride_pm_s + pid_h
        ms = tl.load(pm_ptr + pm_off)
        ls = tl.load(pl_ptr + pm_off)
        a = tl.load(pa_ptr + pid_b * stride_pa_b + s * stride_pa_s + pid_h * stride_pa_h + offs)
        m_new = tl.maximum(m, ms)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_safe)
        beta = tl.exp2(ms - m_safe)
        acc = acc * alpha + a * beta
        l = l * alpha + ls * beta
        m = m_new

    l_safe = tl.where(l > 0.0, l, 1.0)
    out = acc / l_safe
    tl.store(out_ptr + pid_b * stride_o_b + pid_h * stride_o_h + offs, out.to(tl.bfloat16))
    lse_val = tl.where(l > 0.0, m + tl.log(l_safe) * 1.4426950408889634, -float("inf"))
    tl.store(lse_ptr + pid_b * stride_l_b + pid_h, lse_val)


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    with torch.no_grad():
        batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
        head_dim_kpe = q_pe.shape[-1]
        page_size = ckv_cache.shape[1]
        len_indptr = kv_indptr.shape[0]
        num_kv_indices = kv_indices.shape[0]

        assert num_qo_heads == 16
        assert head_dim_ckv == 512
        assert head_dim_kpe == 64
        assert page_size == 1
        assert len_indptr == batch_size + 1

        orig_device = q_nope.device
        device = orig_device
        if orig_device.type == "cpu":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available for GPU computation")
            device = torch.device("cuda")
            q_nope = q_nope.cuda()
            q_pe = q_pe.cuda()
            ckv_cache = ckv_cache.cuda()
            kpe_cache = kpe_cache.cuda()
            kv_indptr = kv_indptr.cuda()
            kv_indices = kv_indices.cuda()

        output = torch.empty(
            (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
        )
        lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)
        if batch_size == 0:
            if orig_device.type == "cpu":
                return output.cpu(), lse.cpu()
            return output, lse

        BLOCK_N = 16
        nblocks_total = max(1, (num_kv_indices + BLOCK_N - 1) // BLOCK_N)
        max_split_mem = max(16, min(64, 2048 // max(batch_size, 1)))
        split = max(1, min(max_split_mem, nblocks_total))

        part_acc = torch.empty(
            (batch_size, split, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device
        )
        part_m = torch.empty((batch_size, split, num_qo_heads), dtype=torch.float32, device=device)
        part_l = torch.empty((batch_size, split, num_qo_heads), dtype=torch.float32, device=device)

        _mla_split_skew_safe_kernel[(batch_size, split)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            part_acc, part_m, part_l, output, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
            part_m.stride(0), part_m.stride(1),
            output.stride(0), output.stride(1), lse.stride(0),
            sm_scale,
            H=num_qo_heads, D_CKV=head_dim_ckv, D_KPE=head_dim_kpe,
            BLOCK_N=BLOCK_N, SPLIT=split,
            num_warps=8, num_stages=1,
        )
        if split > 1:
            _mla_combine_skew_safe_kernel[(batch_size, num_qo_heads)](
                part_acc, part_m, part_l, kv_indptr, output, lse,
                part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
                part_m.stride(0), part_m.stride(1),
                output.stride(0), output.stride(1),
                lse.stride(0),
                D_CKV=head_dim_ckv, BLOCK_N=BLOCK_N, SPLIT=split,
                num_warps=4,
            )

        if orig_device.type == "cpu":
            output = output.cpu()
            lse = lse.cpu()
        return output, lse
