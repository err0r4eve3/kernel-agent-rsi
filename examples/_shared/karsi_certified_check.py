"""Pre-cached certified output intervals (v4: tree-bounded OpNoise L2 + antithetic shadow)
& multi-axis NaN-gap / prime-tail adversarial micro-view dynamic checker.

Upgrades over v1-v3:
1. Campaign-level certificate caching (`CertifiedIntervalCache`, memory + optional `.karsi/` disk blob
   keyed by operator, seed, this code, and the layout and values of the inputs): computes the `float64`
   shadow reference and sensitivity bounds ONCE per workload and verifies candidates in native dtype
   in ~0.2-0.6 ms with zero `float64` allocations on `accepts()`.
2. `_TreeBoundedOpNoise` (`TorchFunctionMode`) step-wise rounding propagation:
   - Contractions (`matmul`, `mm`, `bmm`, `mv`, `dot`, `einsum`, `F.linear`, `conv*`): propagates
     non-cancelling Cauchy/Higham root-sum-square condition bounds
     `u_f32 * sqrt(K) * (0.58 * |y| + 0.7 * sqrt(sum_k a_k^2 b_k^2))` (cached across draws),
     preventing interval collapse under catastrophic cancellation (`|y| << ||a|| ||b||`).
   - Parallel composite reductions (`norm`, `layer_norm`, `group_norm`, `batch_norm`, `softmax`,
     `mean`, `var`, `std`, `pool`): bounds sequential random-walk depth by pairwise/tree block reduction
     depth `n_eff = n if n <= 64 else 64 + 32 * log2(1 + (n - 64) / 64)` instead of unbounded `sqrt(N)` over
     6.7e7 elements, recovering subtle 1-ULP `lowp`/`trunc`/`drop` defects on normalization layers
     while preserving 0 false positives on legal associative rewrites (`split`/`rev`/`c16`).
   - Sequential prefix scans (`cumsum`, `cumprod`, `prod`) retain full `sqrt(n)` depth.
3. One rule for which workloads get a certificate (see `FastCertificate.__init__`): the shadow may take half of the
   GPU, and a small one that fails there runs on the CPU.
4. Heterogeneous-stride NaN-gap views:
   - `build_adversarial_micro_views`: distinct outer pitches per tensor (`pad_pitch + idx * 3`) + NaN gaps.
   - `build_inner_strided_micro_views`: distinct non-unit inner strides (`2 + (idx % 2)`) + NaN gaps,
     catching both missing `stride(-1)` and cross-tensor stride mixups (`v_ptr` indexed with `k.stride()`).

Pure Python stdlib at import time (`torch` is imported lazily) so CI unit tests run anywhere.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import math
import os
import re
import struct
import weakref

from karsi_mismatch_diag import build_interval_violation_summary
from karsi_py_eval import _try_import_torch, bitwise_tensor_digest, sha256_file
import pickle
from collections import OrderedDict
from typing import Any, Callable

DEFAULT_DRAWS = 2  # 2 antithetic (+/- noise) pairs = 4 noisy shadow evaluations (+ 1 exact base)
DEFAULT_K_MIN = 4.0
DEFAULT_K_MIN_INPUT_ONLY = 8.0
DEFAULT_K_MAX = 64.0
DEFAULT_NOISE_F32 = 2.0 ** -23
DEFAULT_U_F32 = 2.0 ** -24
MAX_CPU_SHADOW_BYTES = 256 * 1024 * 1024
MAX_CERT_BYTES_ON_GPU = 64 * 1024 * 1024
DEFAULT_DIVERSITY_SAMPLE = 4096
DEFAULT_JOINT_Z2_MAX = 0.25
DEFAULT_JOINT_RADIAL_BIAS_MIN = -0.16
DEFAULT_JOINT_TRUNC_SHARE_MIN = 0.90
_JOINT_SAMPLE_CAP = 4096
_CHUNK_ELEMS = 1 << 24

_EXACT_TORCH_OPS = frozenset(
    """__get__ __set__ __setitem__ __getitem__ view reshape permute transpose flatten unsqueeze squeeze
    expand expand_as chunk split contiguous clone to float double t size dim detach zeros ones empty full
    zeros_like ones_like empty_like full_like randn rand tensor arange cat stack repeat repeat_interleave
    tile flip roll pad gather index_select scatter scatter_ scatter_add_ masked_fill masked_fill_ where
    max min amax amin maximum minimum clamp clamp_ clamp_min clamp_max relu relu_ relu6 hardtanh hardtanh_
    abs neg __neg__ sign tril triu one_hot dropout max_pool1d max_pool2d max_pool3d sort topk argmax argmin
    copy_ type type_as view_as narrow select unbind movedim swapaxes as_strided unfold broadcast_to round
    floor ceil fill_ zero_ item tolist new_zeros new_full cuda cpu masked_select diagonal diag_embed meshgrid""".split()
)


def is_fp8_dtype(dt: Any) -> bool:
    s = str(dt).lower()
    return "float8" in s or "fp8" in s


def dtype_unit_roundoff(dt: Any) -> float:
    """Half-ULP unit roundoff u = 2^-(p) for IEEE / GPU floating-point dtypes."""
    s = str(dt).lower()
    if "e5m2" in s:
        return 2.0 ** -3
    if "float8" in s or "e4m3" in s:
        return 2.0 ** -4
    if "bfloat16" in s:
        return 2.0 ** -8
    if "float16" in s or "half" in s:
        return 2.0 ** -11
    if "float64" in s or "double" in s:
        return 2.0 ** -53
    return 2.0 ** -24


def effective_tree_reduction_depth(n: int | float) -> float:
    """Effective sequential rounding walk depth for parallel GPU/ATen block-tree reductions.

    ATen/CUDA/ROCm reductions accumulate sequentially within warp/vector tiles (~64 elements)
    and combine partial sums across warps/blocks in a logarithmic tree.
    """
    nf = float(max(1, int(n)))
    if nf <= 64.0:
        return nf
    return 64.0 + 32.0 * math.log2(1.0 + (nf - 64.0) / 64.0)


class _Fp64AstPromoter(ast.NodeTransformer):
    """Promotes explicit fp16/bf16/fp32 dtype attributes in reference AST to float64,
    preserving bit-reinterpret `.view(torch.bfloat16)` calls verbatim.
    """

    _PROMOTE_ATTRS = frozenset({"float16", "half", "bfloat16", "float32", "float"})
    _PROMOTE_METHODS = frozenset({"half", "bfloat16", "float"})

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "torch"
            and node.attr in self._PROMOTE_ATTRS
        ):
            return ast.copy_location(
                ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()), attr="float64", ctx=ast.Load()),
                node,
            )
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "view":
                node.func.value = self.visit(node.func.value)
                return node
            if node.func.attr in self._PROMOTE_METHODS and not node.args and not node.keywords:
                recv = self.visit(node.func.value)
                return ast.copy_location(
                    ast.Call(
                        func=ast.Attribute(value=recv, attr="double", ctx=ast.Load()),
                        args=[],
                        keywords=[],
                    ),
                    node,
                )
        return self.generic_visit(node)


def promote_reference_source_to_fp64(src: str) -> str:
    """Rewrite a Python reference operator's floating-point casts to `float64`."""
    tree = ast.parse(src)
    promoted = _Fp64AstPromoter().visit(tree)
    ast.fix_missing_locations(promoted)
    return ast.unparse(promoted)


@contextlib.contextmanager
def _default_fp64_ctx(torch_mod: Any):
    old = torch_mod.get_default_dtype()
    torch_mod.set_default_dtype(torch_mod.float64)
    try:
        yield
    finally:
        torch_mod.set_default_dtype(old)


def _wide_f64(t: Any) -> Any:
    if is_fp8_dtype(t.dtype):
        return t.float().double()
    return t.double()


def _round_to_dtype(y_f64: Any, dtype: Any) -> Any:
    if is_fp8_dtype(dtype):
        return y_f64.float().to(dtype)
    return y_f64.to(dtype)


def estimate_shadow_bytes(args: list[Any] | tuple[Any, ...]) -> int:
    """Estimate peak float64 working-set bytes for lifting floating-point inputs."""
    torch_mod = _try_import_torch()
    if torch_mod is None:
        return 0
    total_elems = 0
    for a in args:
        if torch_mod.is_tensor(a) and a.is_floating_point():
            total_elems += int(a.numel())
    return total_elems * 32


def least_gpu_bytes(run: Callable[..., Any], *groups: list[Any] | tuple[Any, ...]) -> int:
    """Memory that `run(*groups)` takes at least, beside its arguments: the most that is alive at once when it runs on
    shapes alone (meta tensors), which takes no memory. That run ends at the first operation that reads a value. What was
    alive by then is needed in any case, so the result can be too low and never too high.
    """
    torch_mod = _try_import_torch()
    alive: dict[int, int] = {}
    now = most = 0

    def freed(key: int) -> None:
        nonlocal now
        now -= alive.pop(key)

    try:
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_leaves

        class _Alive(TorchDispatchMode):
            def __torch_dispatch__(self, f: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None):
                nonlocal now, most
                out = f(*args, **(kwargs or {}))
                for t in tree_leaves(out):
                    if torch_mod.is_tensor(t) and t.device.type == "meta":
                        memory = t.untyped_storage()
                        key = memory._cdata
                        if key not in alive:
                            alive[key] = memory.nbytes()
                            now += alive[key]
                            weakref.finalize(memory, freed, key)
                most = max(most, now)
                return out

        shapes = [[a.to("meta") if torch_mod.is_tensor(a) else a for a in group] for group in groups]
        alive.update((a.untyped_storage()._cdata, 0) for group in shapes for a in group if torch_mod.is_tensor(a))
        with _Alive():
            run(*shapes)
    except Exception:
        pass
    return most


def infer_accumulation_depth(args: list[Any] | tuple[Any, ...], ref_out: list[Any] | tuple[Any, ...]) -> int:
    """Infer contracted reduction dimension K by matching input vs output tensor shapes."""
    torch_mod = _try_import_torch()
    if torch_mod is None:
        return 1
    in_shapes = [
        tuple(int(d) for d in a.shape)
        for a in args
        if torch_mod.is_tensor(a) and a.is_floating_point() and a.ndim >= 2
    ]
    out_shapes = [
        tuple(int(d) for d in r.shape)
        for r in ref_out
        if torch_mod.is_tensor(r) and r.is_floating_point()
    ]
    if not in_shapes or not out_shapes:
        return 1
    out_dims: set[int] = set()
    for shp in out_shapes:
        out_dims.update(shp)
    max_contracted = 1
    for shp in in_shapes:
        for d in shp:
            if d > max_contracted and d not in out_dims:
                max_contracted = d
    if max_contracted == 1 and len(in_shapes) >= 2:
        a0, a1 = in_shapes[0], in_shapes[1]
        if len(a0) >= 2 and len(a1) >= 2 and a0[-1] == a1[-2]:
            max_contracted = max(max_contracted, a0[-1])
        elif len(a0) >= 2 and len(a1) >= 2 and a0[-1] == a1[-1]:
            max_contracted = max(max_contracted, a0[-1])
    return max(1, int(max_contracted))


def _dim_product(x: Any, d: Any) -> int:
    if d is None:
        return int(x.numel())
    axes = (d,) if isinstance(d, int) else tuple(d)
    return int(math.prod(int(x.shape[i]) for i in axes))


def _make_tree_bounded_op_noise_ctx(torch_mod: Any, gen: Any, cache: dict[int, Any], sign: float = 1.0):
    """Construct a `TorchFunctionMode` context injecting step-wise float32 rounding noise
    with exact contraction L2 conditioning and tree-bounded composite reduction depth.

    When `sign == -1.0`, reuses cached `z` draws negated if stored, or draws fresh antithetic noise.
    """
    from torch.overrides import TorchFunctionMode
    import torch.nn.functional as F

    T = torch_mod.Tensor
    mm_ops = {
        torch_mod.matmul,
        torch_mod.mm,
        torch_mod.bmm,
        T.matmul,
        T.mm,
        T.bmm,
        T.__matmul__,
        torch_mod.mv,
        T.mv,
        torch_mod.dot,
        T.dot,
    }
    conv_ops = {F.conv1d, F.conv2d, F.conv3d, torch_mod.conv1d, torch_mod.conv2d, torch_mod.conv3d}
    convt_ops = {F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d}

    class _TreeBoundedOpNoise(TorchFunctionMode):
        def __init__(self) -> None:
            super().__init__()
            self.step = 0

        def _contraction_or_l2(self, f: Any, a: tuple[Any, ...], kw: dict[str, Any]):
            sq = lambda t: t * t
            if f in mm_ops:
                return float(a[0].shape[-1]), lambda: f(sq(a[0]), sq(a[1]))
            if f is torch_mod.einsum and isinstance(a[0], str) and len(a) == 3:
                lhs, rhs = a[0].replace(" ", "").split("->") if "->" in a[0] else (a[0], "")
                parts = lhs.split(",")
                n = math.prod([int(a[1].shape[parts[0].index(c)]) for c in set(parts[0]) - set(rhs) if c.isalpha()] or [1])
                return float(n), lambda: f(a[0], sq(a[1]), sq(a[2]))
            if f is F.linear:
                return float(a[0].shape[-1]), lambda: F.linear(sq(a[0]), sq(a[1]))
            if f in conv_ops or f in convt_ops:
                names = ("input", "weight", "bias", "stride", "padding") + (
                    ("dilation", "groups") if f in conv_ops else ("output_padding", "groups", "dilation")
                )
                p = {**dict(zip(names, a)), **kw}
                w = p["weight"]
                p.update(input=sq(p["input"]), weight=sq(w), bias=None)
                k_len = max(1, int(w.numel()) // int(w.shape[0 if f in conv_ops else 1]))
                return float(k_len), lambda: f(**p)
            nm = getattr(f, "__name__", "")
            if nm in ("sum", "mean"):
                x = a[0]
                d = kw.get("dim", a[1] if len(a) > 1 else None)
                keep = kw.get("keepdim", a[2] if len(a) > 2 else False)
                if d is not None and not isinstance(d, (int, tuple, list)):
                    return None
                n_raw = _dim_product(x, d)
                dd = tuple(range(x.ndim)) if d is None else d
                denom = float(n_raw * n_raw) if nm == "mean" else 1.0
                # Tree-bounded walk depth with exact L2 cancellation conditioning!
                return effective_tree_reduction_depth(n_raw), lambda: sq(x).sum(dd, keepdim=keep) / denom
            return None

        def _composite_depth(self, f: Any, a: tuple[Any, ...], kw: dict[str, Any], out: Any) -> float:
            nm = getattr(f, "__name__", "")
            x = a[0]
            if nm in ("cumsum", "cumprod", "prod"):
                d = kw.get(
                    "dim",
                    next((v for v in a[1:] if isinstance(v, (int, tuple, list)) and not isinstance(v, bool)), None),
                )
                return float(max(1, _dim_product(x, d)))
            if nm in (
                "softmax",
                "log_softmax",
                "logsumexp",
                "var",
                "std",
                "norm",
                "vector_norm",
                "normalize",
                "cosine_similarity",
            ):
                d = kw.get(
                    "dim",
                    next((v for v in a[1:] if isinstance(v, (int, tuple, list)) and not isinstance(v, bool)), None),
                )
                return effective_tree_reduction_depth(_dim_product(x, d))
            if nm == "scaled_dot_product_attention":
                return float(max(1, int(x.shape[-1])))
            if nm == "layer_norm":
                n_raw = math.prod(a[1] if len(a) > 1 else kw["normalized_shape"])
                return effective_tree_reduction_depth(n_raw)
            if nm == "group_norm":
                n_raw = int(x[0].numel()) // int(a[1] if len(a) > 1 else kw["num_groups"])
                return effective_tree_reduction_depth(n_raw)
            if nm == "instance_norm":
                return effective_tree_reduction_depth(int(x[0, 0].numel()))
            if nm == "batch_norm":
                is_train = kw.get("training", a[5] if len(a) > 5 else False)
                return effective_tree_reduction_depth(int(x.numel()) // int(x.shape[1])) if is_train else 1.0
            if "pool" in nm or "loss" in nm:
                return effective_tree_reduction_depth(max(1, int(x.numel()) // max(1, int(out.numel()))))
            return 1.0

        def __torch_function__(self, f: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None):
            kw = kwargs or {}
            out = f(*args, **kw)
            nm = getattr(f, "__name__", "")
            if (
                nm in _EXACT_TORCH_OPS
                or not torch_mod.is_tensor(out)
                or out.dtype != torch_mod.float64
                or not args
                or out.numel() == 0
            ):
                return out
            idx = self.step
            self.step += 1
            if idx in cache:
                scale = cache[idx]
            else:
                try:
                    r = self._contraction_or_l2(f, args, kw)
                except Exception:
                    r = None
                if r is not None and r[0] > 1.0:
                    l2 = r[1]().clamp_min(0.0).sqrt().float()
                    scale = DEFAULT_U_F32 * math.sqrt(r[0]) * (0.58 * out.abs().float() + 0.7 * l2)
                else:
                    try:
                        n_eff = self._composite_depth(f, args, kw, out)
                    except Exception:
                        n_eff = 1.0
                    scale = DEFAULT_U_F32 * math.sqrt(max(1.0, n_eff))
                cache[idx] = scale

            gen_use = gen if (gen is not None and out.device == gen.device) else None
            z = torch_mod.randn(out.shape, generator=gen_use, device=out.device, dtype=torch_mod.float32)
            if int(out.numel()) <= 64:
                # Prevent single-scalar reduction denominators (e.g. `torch.norm(x)`) from drawing `|z| << 1`
                z_sign = torch_mod.where(z >= 0, torch_mod.ones_like(z), -torch_mod.ones_like(z))
                z = z_sign * z.abs().clamp_min(1.0)
            if sign < 0.0:
                z.neg_()
            if torch_mod.is_tensor(scale) and scale.shape == out.shape:
                z = z * scale.to(out.device)
            else:
                scalar_s = float(scale) if not torch_mod.is_tensor(scale) else DEFAULT_U_F32
                z = z.mul_(scalar_s).mul(out)
            z = torch_mod.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            if nm.endswith("_") and not nm.endswith("__"):
                return out.add_(z)
            return out + z

    return _TreeBoundedOpNoise()


def _lift_single_arm(
    args: list[Any] | tuple[Any, ...],
    gen: Any | None,
    noise_scale: float,
    sign: float,
    torch_mod: Any,
) -> list[Any]:
    """Lift one (+noise or -noise) float64 input list at a time to halve peak shadow VRAM."""
    out: list[Any] = []
    signed_scale = sign * noise_scale
    for a in args:
        if torch_mod.is_tensor(a) and a.is_floating_point():
            x = _wide_f64(a).clone() if gen is not None else _wide_f64(a)
            if gen is not None:
                xf = x.reshape(-1)
                gen_use = gen if x.device == gen.device else None
                for i in range(0, int(xf.numel()), _CHUNK_ELEMS):
                    sl = slice(i, i + _CHUNK_ELEMS)
                    eps = signed_scale * torch_mod.randn(
                        xf[sl].shape, generator=gen_use, device=x.device, dtype=torch_mod.float32
                    ).double()
                    xf[sl].mul_(1.0 + eps)
            out.append(x)
        elif torch_mod.is_tensor(a):
            out.append(a.clone())
        elif isinstance(a, float) and gen is not None:
            z = signed_scale * float(torch_mod.randn((), generator=gen, device=gen.device).item())
            out.append(a * (1.0 + z))
        else:
            out.append(a)
    return out


def _sampled_distinct_count(t: Any, max_samples: int = DEFAULT_DIVERSITY_SAMPLE) -> int:
    """Fast O(S log S) distinct value estimate over at most `max_samples` strided elements."""
    torch_mod = _try_import_torch()
    if torch_mod is None or not torch_mod.is_tensor(t) or t.numel() == 0:
        return 0
    flat = t.reshape(-1)
    n = int(flat.numel())
    if n > max_samples:
        step = max(1, n // max_samples)
        flat = flat[::step][:max_samples]
    if is_fp8_dtype(flat.dtype) or flat.dtype == getattr(torch_mod, "bfloat16", None):
        flat = flat.float()
    return int(torch_mod.unique(flat).numel())


def is_out_of_memory(message: str) -> bool:
    return re.search("out of memory|alloc failed", message, re.I) is not None


class FastCertificate:
    """Precomputed native-dtype `[lo, hi]` interval certificate for one input tuple (v4).

    Hot-path `accepts()` performs zero `float64` allocations and zero `float64` shadow calls.
    """

    __slots__ = (
        "items",
        "ref_shapes",
        "ref_dtypes",
        "certified",
        "exact_fraction",
        "distinct_estimate",
        "accum_k",
        "used_k",
        "joint_z2",
        "error",
        "crowded_out",
    )

    def __init__(
        self,
        args: list[Any] | tuple[Any, ...],
        ref_out: list[Any] | tuple[Any, ...],
        shadow_fn: Callable[[list[Any]], list[Any] | tuple[Any, ...]],
        *,
        seed: int = 0,
        draws: int = DEFAULT_DRAWS,
        k_min: float | None = None,
        k_max: float = DEFAULT_K_MAX,
        noise: float = DEFAULT_NOISE_F32,
        op_noise: bool = True,
        joint_z2: bool = True,
        accum_k: int | None = None,
        max_cpu_bytes: int = MAX_CPU_SHADOW_BYTES,
        make_room: Callable[[], None] | None = None,
        compute_metrics: bool = False,
    ) -> None:
        """A search worker and a one-off re-test must agree on whether a workload has a certificate, so that depends on
        the workload and the card alone: the shadow may take half of the GPU. `make_room` frees what the worker holds of
        other workloads; it is called when the shadow does not fit beside them. The CPU takes small shadows only: it
        needs minutes where the GPU needs a second, and every kernel would wait for that.
        """
        torch_mod = _try_import_torch()
        if torch_mod is None:
            raise RuntimeError("PyTorch is required to construct FastCertificate")

        ref_list = list(ref_out) if isinstance(ref_out, (tuple, list)) else [ref_out]
        self.ref_shapes = [tuple(int(d) for d in r.shape) for r in ref_list]
        self.ref_dtypes = [r.dtype for r in ref_list]
        self.items: list[tuple[Any, Any, Any, Any] | None] = [None] * len(ref_list)
        self.used_k: list[float | None] = [None] * len(ref_list)
        self.joint_z2 = bool(joint_z2)
        self.accum_k = accum_k if accum_k is not None else infer_accumulation_depth(args, ref_list)
        sampling = {
            "seed": seed,
            "draws": draws,
            "k_min": float(k_min) if k_min is not None else (DEFAULT_K_MIN if op_noise else DEFAULT_K_MIN_INPUT_ONLY),
            "k_max": k_max,
            "noise": noise,
            "op_noise": op_noise,
        }

        def built(sample_args: list[Any] | tuple[Any, ...]) -> bool:
            self.error = ""
            try:
                self.items, self.used_k = self._build(torch_mod, sample_args, ref_list, shadow_fn, **sampling)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {str(exc)[:160]}"
            return not self.error

        est_bytes = estimate_shadow_bytes(args)
        self.error = f"shadow_budget_exceeded: {est_bytes}B > {max_cpu_bytes}B"
        on_gpu = any(torch_mod.is_tensor(a) and a.device.type != "cpu" for a in args)
        done = on_gpu and built(args)
        if on_gpu and not done and make_room is not None and is_out_of_memory(self.error):
            make_room()
            done = built(args)
        # The shadow may take half of the card. If it had less than that, others held the rest: try again next time.
        self.crowded_out = False
        if on_gpu and not done and is_out_of_memory(self.error):
            free, card = torch_mod.cuda.mem_get_info()
            unused = torch_mod.cuda.memory_reserved() - torch_mod.cuda.memory_allocated()
            self.crowded_out = free + unused < card // 2
        if not done and est_bytes <= max_cpu_bytes and "more than half of the GPU" not in self.error:
            built([a.cpu() if torch_mod.is_tensor(a) else a for a in args])

        self.certified = bool(self.items) and all(it is not None for it in self.items)
        self.exact_fraction = 0.0
        self.distinct_estimate = 0
        if compute_metrics and ref_list:
            self.distinct_estimate = _sampled_distinct_count(ref_list[0])
            if self.certified and self.items[0] is not None:
                lo0, hi0, fin0, _ = self.items[0]
                if lo0 is not None:
                    if is_fp8_dtype(lo0.dtype):
                        self.exact_fraction = float((lo0.float() == hi0.float()).float().mean().item())
                    else:
                        self.exact_fraction = float((lo0 == hi0).float().mean().item())
                else:
                    self.exact_fraction = float(fin0.float().mean().item())

    def _build(
        self,
        torch_mod: Any,
        args: list[Any] | tuple[Any, ...],
        ref_list: list[Any],
        shadow_fn: Callable[[list[Any]], list[Any] | tuple[Any, ...]],
        *,
        seed: int,
        draws: int,
        k_min: float,
        k_max: float,
        noise: float,
        op_noise: bool,
    ) -> tuple[list[tuple[Any, Any, Any, Any] | None], list[float | None]]:
        """Sample the shadow on the device of `args` and bound every output. Returns the intervals and their widths.
        On meta tensors, which have a shape and no values, it ends where the bounds begin."""
        items: list[tuple[Any, Any, Any, Any] | None] = []
        used_k: list[float | None] = []
        dev = next((a.device for a in args if torch_mod.is_tensor(a)), torch_mod.device("cpu"))
        gpu = torch_mod.cuda if dev.type == "cuda" else None
        if gpu is not None:
            # The shadow may take half of the card. One that cannot do with that is not started: a card that is nearly
            # full can hang, without an error, under WSL.
            card = gpu.get_device_properties(dev).total_memory
            sampling = {"seed": seed, "draws": 1, "k_min": k_min, "k_max": k_max, "noise": noise, "op_noise": op_noise}
            least = least_gpu_bytes(lambda a, r: self._build(torch_mod, a, r, shadow_fn, **sampling), args, ref_list)
            if least > card // 2:
                raise MemoryError(f"the shadow takes at least {least >> 20} of {card >> 20} MiB, more than half of the GPU")
            gpu.reset_peak_memory_stats(dev)
            held = gpu.memory_allocated(dev)

        def _update_move(mv_bufs: list[Any], y_base: list[Any], y_pert: Any) -> None:
            yp_l = list(y_pert) if isinstance(y_pert, (tuple, list)) else [y_pert]
            for m_buf, y0, yp in zip(mv_bufs, y_base, yp_l):
                mf = m_buf.reshape(-1)
                y0f = y0.reshape(-1)
                ypf = yp.reshape(-1)
                if ypf.device != y0f.device:
                    ypf = ypf.to(y0f.device)
                for start in range(0, int(mf.numel()), _CHUNK_ELEMS):
                    sl = slice(start, start + _CHUNK_ELEMS)
                    d_abs = (y0f[sl].double() - ypf[sl].double()).abs().float()
                    mf[sl] = torch_mod.maximum(
                        mf[sl],
                        torch_mod.nan_to_num(d_abs, nan=0.0, posinf=float("inf")),
                    )

        op_cache: dict[int, Any] = {}
        try:
            with torch_mod.no_grad(), _default_fp64_ctx(torch_mod):
                base_in = _lift_single_arm(args, None, noise, 1.0, torch_mod)
                y_raw = shadow_fn(base_in)
                del base_in
                y_list = [
                    t.double() if (torch_mod.is_tensor(t) and t.is_floating_point()) else t
                    for t in (list(y_raw) if isinstance(y_raw, (tuple, list)) else [y_raw])
                ]
                del y_raw
                if len(y_list) != len(ref_list) or any(a.shape != b.shape for a, b in zip(y_list, ref_list)):
                    raise ValueError("shadow output arity or shape mismatch")
                gen = torch_mod.Generator(device="cpu" if dev.type == "meta" else dev)
                gen.manual_seed(int(seed))
                move = [torch_mod.zeros(t.shape, dtype=torch_mod.float32, device=t.device) for t in y_list]
                for _ in range(max(1, int(draws))):
                    in_rng_state = gen.get_state()
                    pos_in = _lift_single_arm(args, gen, noise, 1.0, torch_mod)
                    after_in_state = gen.get_state()
                    if op_noise:
                        with _make_tree_bounded_op_noise_ctx(torch_mod, gen, op_cache, sign=1.0):
                            y_pos = shadow_fn(pos_in)
                    else:
                        y_pos = shadow_fn(pos_in)
                    after_pos_state = gen.get_state()
                    del pos_in
                    _update_move(move, y_list, y_pos)
                    del y_pos

                    gen.set_state(in_rng_state)
                    neg_in = _lift_single_arm(args, gen, noise, -1.0, torch_mod)
                    gen.set_state(after_pos_state if op_noise else after_in_state)
                    if op_noise:
                        with _make_tree_bounded_op_noise_ctx(torch_mod, gen, op_cache, sign=-1.0):
                            y_neg = shadow_fn(neg_in)
                    else:
                        y_neg = shadow_fn(neg_in)
                    del neg_in
                    _update_move(move, y_list, y_neg)
                    del y_neg
        finally:
            # The mode above is a class of its own each time, so it and this cache live until Python collects cycles:
            # gigabytes that no kernel can use.
            op_cache.clear()

        for i, r in enumerate(ref_list):
            s = y_list[i]
            m = move[i]
            if not r.is_floating_point():
                items.append((None, None, (m == 0).to(r.device), r))
                used_k.append(0.0)
                continue

            # Chunk-safe interval construction so 6.7e7-element outputs never OOM GPU VRAM
            rf = r.reshape(-1)
            sf = s.reshape(-1)
            mf = m.reshape(-1)
            sq_sum = 0.0
            fin_cnt = 0
            for start in range(0, int(rf.numel()), _CHUNK_ELEMS):
                sl = slice(start, start + _CHUNK_ELEMS)
                sc, mc = sf[sl].double(), mf[sl].double()
                fc = torch_mod.isfinite(sc) & torch_mod.isfinite(mc)
                if bool(fc.any()):
                    vals = mc[fc]
                    sq_sum += float(vals.pow(2).sum().item())
                    fin_cnt += int(vals.numel())
            rms_floor = 0.5 * math.sqrt(sq_sum / fin_cnt) if fin_cnt > 0 else 0.0

            u_f32 = DEFAULT_U_F32
            u_out = dtype_unit_roundoff(r.dtype)
            # When `op_noise=False` (or custom pure-Python shadow_fn didn't trigger TorchFunctionMode),
            # retain analytical accumulation floor fallback.
            accum_factor = u_f32
            if not op_noise:
                accum_factor = math.sqrt(float(self.accum_k)) * u_f32
                if self.accum_k >= 512 and u_out >= 2.0 ** -11:
                    accum_factor = max(accum_factor, 0.125 * math.log2(float(self.accum_k)) * (u_out / 16.0))

            k = k_min
            cert_tuple: tuple[Any, Any, Any, Any] | None = None
            chosen_k: float | None = None

            while k <= k_max:
                lo_flat = torch_mod.empty_like(rf)
                hi_flat = torch_mod.empty_like(rf)
                fin_flat = torch_mod.empty(rf.shape, dtype=torch_mod.bool, device=r.device)
                all_ok = True
                for start in range(0, int(rf.numel()), _CHUNK_ELEMS):
                    sl = slice(start, start + _CHUNK_ELEMS)
                    sc = sf[sl].to(r.device, dtype=torch_mod.float64)
                    mc = mf[sl].to(r.device, dtype=torch_mod.float64)
                    fc = torch_mod.isfinite(sc) & torch_mod.isfinite(mc)
                    fin_flat[sl] = fc
                    base_c = torch_mod.where(
                        fc,
                        torch_mod.maximum(mc.clamp_min(rms_floor), accum_factor * sc.abs()),
                        torch_mod.zeros_like(mc),
                    )
                    lo_c = _round_to_dtype(sc - k * base_c, r.dtype)
                    hi_c = _round_to_dtype(sc + k * base_c, r.dtype)
                    lo_flat[sl] = lo_c
                    hi_flat[sl] = hi_c
                    if not self._inside_native(rf[sl], (lo_c, hi_c, fc, rf[sl]), torch_mod):
                        all_ok = False
                        break
                if all_ok:
                    cert_tuple = (lo_flat.view(r.shape), hi_flat.view(r.shape), fin_flat.view(r.shape), r)
                    chosen_k = k
                    break
                k *= 2.0

            items.append(cert_tuple)
            used_k.append(chosen_k)

        if gpu is not None:
            taken = gpu.max_memory_allocated(dev) - held
            if taken > card // 2:
                raise MemoryError(f"the shadow takes {taken >> 20} of {card >> 20} MiB, more than half of the GPU")
        return items, used_k

    def release_gpu(self) -> None:
        """Move a large certificate to host memory. A worker keeps one for every case beside the inputs, and each is
        about 3.5 times the size of the outputs."""
        torch_mod = _try_import_torch()
        size = sum(t.numel() * t.element_size() for it in self.items if it for t in it if torch_mod.is_tensor(t))
        if size > MAX_CERT_BYTES_ON_GPU:
            self.items = [it and tuple(t.cpu() if torch_mod.is_tensor(t) else t for t in it) for it in self.items]
        torch_mod.cuda.empty_cache()

    @staticmethod
    def _inside_native(cand_t: Any, item: tuple[Any, Any, Any, Any], torch_mod: Any, *, check_z2: bool = False) -> bool:
        """Zero-fp64-allocation native-dtype interval + joint global Z^2 / signed truncation bias check."""
        lo, hi, fin, ref_t = item
        if lo is None:
            return bool((~fin | (cand_t == ref_t)).all())
        if is_fp8_dtype(cand_t.dtype):
            cf, rf, lof, hif = cand_t.float(), ref_t.float(), lo.float(), hi.float()
            same = (cf == rf) | (torch_mod.isnan(cf) & torch_mod.isnan(rf))
            return bool(torch_mod.where(fin, (cf >= lof) & (cf <= hif), same).all())
        same = (cand_t == ref_t) | (torch_mod.isnan(cand_t) & torch_mod.isnan(ref_t))
        in_range = (cand_t >= lo) & (cand_t <= hi)
        if not bool(torch_mod.where(fin, in_range, same).all()):
            return False
        if not check_z2 or int(cand_t.numel()) < 256:
            return True
        return FastCertificate._passes_joint_z2_and_bias(cand_t, lo, hi, fin, ref_t, torch_mod)

    @staticmethod
    def _passes_joint_z2_and_bias(cand_t: Any, lo: Any, hi: Any, fin: Any, ref_t: Any, torch_mod: Any) -> bool:
        """Global mean-square standardized residual Z^2 + signed magnitude truncation bias check."""
        n = int(cand_t.numel())
        step = max(1, n // _JOINT_SAMPLE_CAP)
        cf = cand_t.reshape(-1)[::step].float()
        lof = lo.reshape(-1)[::step].float()
        hif = hi.reshape(-1)[::step].float()
        rf = ref_t.reshape(-1)[::step].float()
        fc = fin.reshape(-1)[::step]
        span = hif - lof
        mid = 0.5 * (hif + lof)
        u_out = dtype_unit_roundoff(cand_t.dtype)
        ulp_est = torch_mod.maximum((2.0 * u_out) * mid.abs(), torch_mod.full_like(mid, 1e-30))
        wide_m = fc & (span >= 1.5 * ulp_est)
        n_wide = int(wide_m.sum().item())
        if n_wide < 64:
            return True
        u = (cf[wide_m] - mid[wide_m]) / (0.5 * span[wide_m]).clamp_min(1e-30)
        mean_u2 = float(u.pow(2).mean().item())
        if mean_u2 > DEFAULT_JOINT_Z2_MAX:
            return False
        if n_wide >= 128:
            diff_m = fc & (cf != rf) & (span > 0)
            n_diff = int(diff_m.sum().item())
            if n_diff >= 128:
                mean_bias = float((torch_mod.sign(mid[wide_m]) * u).mean().item())
                trunc_share = int((cf[diff_m].abs() < rf[diff_m].abs()).sum().item()) / n_diff
                if mean_bias < DEFAULT_JOINT_RADIAL_BIAS_MIN and trunc_share > DEFAULT_JOINT_TRUNC_SHARE_MIN:
                    return False
        return True

    def accepts(
        self,
        cand_out: list[Any] | tuple[Any, ...],
        fallback: Callable[[list[Any], list[Any]], bool] | None = None,
    ) -> bool:
        """Verify candidate outputs against precomputed `[lo, hi]` bounds and joint Z^2/bias gate."""
        torch_mod = _try_import_torch()
        if torch_mod is None:
            return False
        cand_list = list(cand_out) if isinstance(cand_out, (tuple, list)) else [cand_out]
        if len(cand_list) != len(self.items):
            return False
        for idx, (shp, dt, c, it) in enumerate(zip(self.ref_shapes, self.ref_dtypes, cand_list, self.items)):
            if not torch_mod.is_tensor(c):
                return False
            if tuple(int(d) for d in c.shape) != shp or c.dtype != dt:
                return False
            if it is None:
                return False
            if not self._inside_native(c, it, torch_mod, check_z2=self.joint_z2):
                return False
        return True

    def violation_summary(self, cand_out: list[Any] | tuple[Any, ...]) -> dict[str, Any]:
        """Return structured diagnostics (out-of-band count, max excess) when `accepts` fails."""
        torch_mod = _try_import_torch()
        cand_list = list(cand_out) if isinstance(cand_out, (tuple, list)) else [cand_out]
        if torch_mod is None or len(cand_list) != len(self.items):
            return {"reason": "arity_mismatch", "got": len(cand_list), "want": len(self.items)}
        for idx, (shp, dt, c, it) in enumerate(zip(self.ref_shapes, self.ref_dtypes, cand_list, self.items)):
            diag = build_interval_violation_summary(
                idx, shp, dt, c, it, self.joint_z2, self._passes_joint_z2_and_bias, is_fp8_dtype, torch_mod
            )
            if diag is not None:
                return diag
        return {"reason": "ok", "bad_elements": 0}


_CODE_ID = sha256_file(__file__)[:16]


def build_input_signature(op_id: str, args: list[Any] | tuple[Any, ...], seed: int = 0) -> str:
    """SHA-256 key over everything that decides a certificate: the operator, the seed, this code and each argument with
    its values. Workload profiles draw other values at one seed and shape, and a certificate fits one set of values.
    """
    torch_mod = _try_import_torch()
    parts: list[str] = [str(op_id), f"seed={int(seed)}", _CODE_ID]
    for a in args:
        layout = ""
        if torch_mod is not None and torch_mod.is_tensor(a):
            layout = f"{tuple(a.shape)}:{tuple(a.stride())}:{a.dtype}:{a.device.type}"
        parts.append(f"{type(a).__name__}:{layout}:{bitwise_tensor_digest(a)}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


class CertifiedIntervalCache:
    """Bounded LRU in-memory + optional disk certificate cache for 100x campaign reuse."""

    def __init__(self, max_entries: int = 64, cache_dir: str = "") -> None:
        self.max_entries = max(1, int(max_entries))
        self.cache_dir = cache_dir
        self._mem: OrderedDict[str, FastCertificate] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_or_create(
        self,
        key: str,
        args: list[Any] | tuple[Any, ...],
        ref_out: list[Any] | tuple[Any, ...],
        shadow_fn: Callable[[list[Any]], list[Any] | tuple[Any, ...]],
        **cert_kwargs: Any,
    ) -> FastCertificate:
        if key in self._mem:
            self.hits += 1
            self._mem.move_to_end(key)
            return self._mem[key]

        if self.cache_dir:
            disk_path = os.path.join(self.cache_dir, f"cert-{key[:24]}.pkl")
            if os.path.isfile(disk_path):
                try:
                    with open(disk_path, "rb") as f:
                        cert = pickle.load(f)
                    if isinstance(cert, FastCertificate):
                        self.hits += 1
                        self._put_mem(key, cert)
                        return cert
                except Exception:
                    pass

        self.misses += 1
        cert = FastCertificate(args, ref_out, shadow_fn, **cert_kwargs)
        cert.release_gpu()
        if cert.certified or not cert.crowded_out:
            self._put_mem(key, cert)
        if self.cache_dir and cert.certified:
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                tmp_path = os.path.join(self.cache_dir, f".cert-{key[:24]}.{os.getpid()}.tmp")
                disk_path = os.path.join(self.cache_dir, f"cert-{key[:24]}.pkl")
                with open(tmp_path, "wb") as f:
                    pickle.dump(cert, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp_path, disk_path)
            except Exception:
                pass
        return cert

    def _put_mem(self, key: str, cert: FastCertificate) -> None:
        self._mem[key] = cert
        self._mem.move_to_end(key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)


def build_adversarial_micro_views(
    base_tensors: list[Any],
    *,
    pad_pitch: int = 7,
    include_extreme_row: bool = True,
) -> list[Any]:
    """Construct non-contiguous outer-strided views with distinct per-tensor pitches
    (`pad_pitch + idx * 3`) and NaN-poisoned inter-row padding gaps.
    """
    torch_mod = _try_import_torch()
    if torch_mod is None:
        return list(base_tensors)
    out: list[Any] = []
    for idx, t in enumerate(base_tensors):
        if not torch_mod.is_tensor(t) or not t.is_floating_point() or t.ndim < 2:
            out.append(t.clone() if (torch_mod is not None and torch_mod.is_tensor(t)) else a_copy(t))
            continue
        shp = tuple(int(d) for d in t.shape)
        inner = shp[-1]
        padded_inner = inner + pad_pitch + idx * 3
        outer_numel = 1
        for d in shp[:-1]:
            outer_numel *= d
        backing = torch_mod.full(
            (outer_numel, padded_inner),
            float("nan"),
            dtype=t.dtype,
            device=t.device,
        )
        flat_src = t.reshape(outer_numel, inner).clone()
        if include_extreme_row and outer_numel >= 2 and inner >= 4:
            flat_src[0, : min(4, inner)] = torch_mod.tensor(
                [64.0, -64.0, 32.0, -32.0][: min(4, inner)],
                dtype=t.dtype,
                device=t.device,
            )
        backing[:, :inner].copy_(flat_src)
        strides: list[int] = [1] * len(shp)
        pitch = padded_inner
        for axis in range(len(shp) - 2, -1, -1):
            strides[axis] = pitch
            pitch *= shp[axis]
        view = torch_mod.as_strided(backing.view(-1), size=shp, stride=tuple(strides))
        out.append(view)
    return out


_PRIME_TAIL_CANDIDATES = (61, 53, 47, 43, 37, 31, 29, 23, 19, 17, 13, 11, 7, 5, 3)


def build_prime_tail_micro_views(
    base_tensors: list[Any],
    *,
    pad_tail_rows: int = 16,
) -> list[Any] | None:
    """Slice leading batch/token dimension `M` (`M >= 4`) to a prime `p < M` backed by `p + pad_tail_rows`
    rows whose trailing `pad_tail_rows` rows (`p .. p + pad_tail_rows - 1`) are poisoned with `NaN`.

    Any kernel that omits tail-row masking (`offs_m < M`) or assumes power-of-two tile multiples reads
    across row `p - 1` into the `NaN`-poisoned tail region or produces out-of-tolerance tail values.
    Returns `None` when no eligible leading batch/row dimension exists.
    """
    torch_mod = _try_import_torch()
    if torch_mod is None:
        return list(base_tensors)
    lead_m: int | None = None
    for t in base_tensors:
        if torch_mod.is_tensor(t) and t.is_floating_point() and t.ndim >= 2 and int(t.shape[0]) >= 4:
            m_cand = int(t.shape[0])
            if m_cand not in _PRIME_TAIL_CANDIDATES:
                lead_m = m_cand
                break
    if lead_m is None:
        return None
    prime_m = next((p for p in _PRIME_TAIL_CANDIDATES if p < lead_m), None)
    if prime_m is None:
        return None

    out: list[Any] = []
    for t in base_tensors:
        if not torch_mod.is_tensor(t):
            out.append(a_copy(t))
            continue
        if t.ndim >= 1 and int(t.shape[0]) == lead_m:
            tail_shape = (prime_m + max(1, int(pad_tail_rows)),) + tuple(int(d) for d in t.shape[1:])
            if t.is_floating_point():
                backing = torch_mod.full(tail_shape, float("nan"), dtype=t.dtype, device=t.device)
            else:
                backing = torch_mod.zeros(tail_shape, dtype=t.dtype, device=t.device)
            backing[:prime_m].copy_(t[:prime_m])
            out.append(backing[:prime_m])
        else:
            out.append(t.clone())
    return out


def build_inner_strided_micro_views(
    base_tensors: list[Any],
    *,
    pad_outer: int = 5,
) -> list[Any]:
    """Construct non-unit inner-strided views (`stride[-1] = 2 + (idx % 2)`) with NaN-poisoned
    inter-element and inter-row gaps.

    Assigning distinct inner strides (`2` vs `3`) across distinct input tensors deterministically
    catches BOTH omitted column/inner strides (`stride(-1) != 1`) AND cross-tensor stride mixups
    (`v_ptr` indexed with `k.stride()`).
    """
    torch_mod = _try_import_torch()
    if torch_mod is None:
        return list(base_tensors)
    out: list[Any] = []
    for idx, t in enumerate(base_tensors):
        if not torch_mod.is_tensor(t) or not t.is_floating_point() or t.ndim < 1:
            out.append(t.clone() if (torch_mod is not None and torch_mod.is_tensor(t)) else a_copy(t))
            continue
        shp = tuple(int(d) for d in t.shape)
        inner = shp[-1]
        inner_step = 2 + (idx % 2)
        outer_numel = 1
        for d in shp[:-1]:
            outer_numel *= d
        row_span = max(1, inner * inner_step + pad_outer + idx * 2)
        backing = torch_mod.full(
            (outer_numel, row_span),
            float("nan"),
            dtype=t.dtype,
            device=t.device,
        )
        flat_src = t.reshape(outer_numel, inner)
        backing[:, : inner * inner_step : inner_step].copy_(flat_src)
        strides: list[int] = [inner_step] * len(shp)
        pitch = row_span
        for axis in range(len(shp) - 2, -1, -1):
            strides[axis] = pitch
            pitch *= shp[axis]
        view = torch_mod.as_strided(backing.view(-1), size=shp, stride=tuple(strides))
        out.append(view)
    return out


def _bf16_u16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def check_root_anchor_bf16_drift(
    root_u16: list[int],
    cand_u16: list[int],
    max_relative_l2: float = 0.003,
    min_cosine: float = 0.9999,
) -> dict[str, Any]:
    """Compare sampled BF16 uint16 outputs against the pinned root baseline to block multi-hop drift."""
    if len(root_u16) != len(cand_u16) or not root_u16:
        raise ValueError("sampled BF16 anchor length mismatch")
    a = [_bf16_u16_to_f32(v) for v in root_u16]
    b = [_bf16_u16_to_f32(v) for v in cand_u16]
    if not all(math.isfinite(x) for x in a) or not all(math.isfinite(x) for x in b):
        return {"relative_l2": 1.0, "cosine": 0.0, "passed": False, "reason": "non_finite"}
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        equal = a == b
        rel, cos = (0.0, 1.0) if equal else (1.0, 0.0)
    else:
        diff_sq = sum((y - x) * (y - x) for x, y in zip(a, b))
        dot = sum(x * y for x, y in zip(a, b))
        rel = math.sqrt(diff_sq) / norm_a
        cos = dot / (norm_a * norm_b)
    return {
        "relative_l2": rel,
        "cosine": cos,
        "passed": rel <= max_relative_l2 and cos >= min_cosine,
    }


def a_copy(v: Any) -> Any:
    if isinstance(v, list):
        return list(v)
    if isinstance(v, dict):
        return dict(v)
    return v
