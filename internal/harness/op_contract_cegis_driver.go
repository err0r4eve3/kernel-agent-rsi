package harness

const cegisPythonShrinkDriver = `import argparse
import ast
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import pathlib
import random
import sys

def load_mod(tag, path):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod

class StridedArray:
    """Pure-Python strided 1D/2D/3D tensor view fallback when PyTorch is absent."""
    def __init__(self, storage, offset, shape, strides, dtype="float32"):
        self._storage = storage
        self._offset = int(offset)
        self.shape = tuple(int(d) for d in shape)
        self._strides = tuple(int(s) for s in strides)
        self.dtype = dtype
        self.ndim = len(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def storage_offset(self):
        return self._offset

    def numel(self):
        n = 1
        for d in self.shape:
            n *= max(0, d)
        return n

    def is_contiguous(self):
        exp = 1
        for d, s in zip(reversed(self.shape), reversed(self._strides)):
            if d > 1 and s != exp:
                return False
            exp *= max(1, d)
        return True

    def clone_preserve_strides(self):
        return StridedArray(list(self._storage), self._offset, self.shape, self._strides, self.dtype)

    def clone(self):
        return self.clone_preserve_strides()

    def flat_coords(self):
        if not self.shape:
            return [()]
        if any(d == 0 for d in self.shape):
            return []
        coords = [()]
        for d in self.shape:
            coords = [c + (i,) for c in coords for i in range(d)]
        return coords

    def _phys(self, idx):
        if isinstance(idx, int):
            idx = (idx,)
        pos = self._offset
        for i, s in zip(idx, self._strides):
            pos += i * s
        return pos

    def __getitem__(self, idx):
        return self._storage[self._phys(idx)]

    def __setitem__(self, idx, val):
        self._storage[self._phys(idx)] = float(val)

    def to_flat_floats(self):
        return [float(self[c]) for c in self.flat_coords()]

def contiguous_strides(shape):
    if not shape:
        return ()
    st = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        st[i] = acc
        acc *= max(1, int(shape[i]))
    return tuple(st)

def build_array(has_torch, torch_mod, device, shape, seed, scale=1.0, offset_bias=0.0, outer_gap=False, inner_gap=False, tail_nan=False):
    rng = random.Random(seed)
    shape = tuple(int(d) for d in shape)
    if has_torch:
        g = torch_mod.Generator(device="cpu")
        g.manual_seed(seed)
        if outer_gap and len(shape) >= 1 and shape[0] >= 1:
            big_shape = (shape[0] * 2,) + shape[1:]
            base = (torch_mod.randn(big_shape, generator=g, dtype=torch_mod.float32) * scale + offset_bias).to(device)
            base[1::2] = float("nan")
            return base[::2]
        if inner_gap and len(shape) >= 1 and shape[-1] >= 1:
            big_shape = shape[:-1] + (shape[-1] * 2,)
            base = (torch_mod.randn(big_shape, generator=g, dtype=torch_mod.float32) * scale + offset_bias).to(device)
            base[..., 1::2] = float("nan")
            return base[..., ::2]
        if tail_nan and len(shape) >= 1:
            big_shape = (shape[0] + 3,) + shape[1:]
            base = (torch_mod.randn(big_shape, generator=g, dtype=torch_mod.float32) * scale + offset_bias).to(device)
            base[shape[0]:] = float("nan")
            return base[:shape[0]]
        return (torch_mod.randn(shape, generator=g, dtype=torch_mod.float32) * scale + offset_bias).to(device)

    if outer_gap and len(shape) >= 1 and shape[0] >= 1:
        big_shape = (shape[0] * 2,) + shape[1:]
        big_st = contiguous_strides(big_shape)
        total = 1
        for d in big_shape:
            total *= max(1, d)
        buf = [(rng.gauss(0.0, 1.0) * scale + offset_bias) for _ in range(total)]
        arr_big = StridedArray(buf, 0, big_shape, big_st)
        for c in arr_big.flat_coords():
            if c[0] % 2 == 1:
                arr_big[c] = float("nan")
        view_st = (big_st[0] * 2,) + big_st[1:]
        return StridedArray(buf, 0, shape, view_st)
    if inner_gap and len(shape) >= 1 and shape[-1] >= 1:
        big_shape = shape[:-1] + (shape[-1] * 2,)
        big_st = contiguous_strides(big_shape)
        total = 1
        for d in big_shape:
            total *= max(1, d)
        buf = [(rng.gauss(0.0, 1.0) * scale + offset_bias) for _ in range(total)]
        arr_big = StridedArray(buf, 0, big_shape, big_st)
        for c in arr_big.flat_coords():
            if c[-1] % 2 == 1:
                arr_big[c] = float("nan")
        view_st = big_st[:-1] + (big_st[-1] * 2,)
        return StridedArray(buf, 0, shape, view_st)
    if tail_nan and len(shape) >= 1:
        big_shape = (shape[0] + 3,) + shape[1:]
        big_st = contiguous_strides(big_shape)
        total = 1
        for d in big_shape:
            total *= max(1, d)
        buf = [(rng.gauss(0.0, 1.0) * scale + offset_bias) for _ in range(total)]
        arr_big = StridedArray(buf, 0, big_shape, big_st)
        for c in arr_big.flat_coords():
            if c[0] >= shape[0]:
                arr_big[c] = float("nan")
        return StridedArray(buf, 0, shape, big_st)
    st = contiguous_strides(shape)
    total = 1
    for d in shape:
        total *= max(1, d)
    if any(d == 0 for d in shape):
        total = 0
    buf = [(rng.gauss(0.0, 1.0) * scale + offset_bias) for _ in range(total)]
    return StridedArray(buf, 0, shape, st)

def copy_keep_strides(has_torch, torch_mod, x):
    if has_torch and isinstance(x, torch_mod.Tensor):
        return torch_mod.empty(0, dtype=x.dtype, device=x.device).set_(
            x.untyped_storage().clone(), x.storage_offset(), x.size(), x.stride()
        )
    if isinstance(x, StridedArray):
        return x.clone_preserve_strides()
    if isinstance(x, list):
        return list(x)
    return x

def logical_equal(has_torch, torch_mod, a, b):
    if has_torch and isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        af, bf = a.detach().float().cpu().reshape(-1), b.detach().float().cpu().reshape(-1)
        for x, y in zip(af.tolist(), bf.tolist()):
            if math.isnan(x) and math.isnan(y):
                continue
            if x != y:
                return False
        return True
    if isinstance(a, StridedArray) and isinstance(b, StridedArray):
        if a.shape != b.shape:
            return False
        for x, y in zip(a.to_flat_floats(), b.to_flat_floats()):
            if math.isnan(x) and math.isnan(y):
                continue
            if x != y:
                return False
        return True
    return a == b

def compare_outputs(has_torch, torch_mod, ref_out, got_out):
    ref_t = ref_out if isinstance(ref_out, (tuple, list)) and not isinstance(ref_out, StridedArray) else (ref_out,)
    got_t = got_out if isinstance(got_out, (tuple, list)) and not isinstance(got_out, StridedArray) else (got_out,)
    if len(ref_t) != len(got_t):
        return False, "P1", f"arity {len(got_t)} != {len(ref_t)}"
    for oidx, (ro, go) in enumerate(zip(ref_t, got_t)):
        if has_torch and isinstance(ro, torch_mod.Tensor):
            if not isinstance(go, torch_mod.Tensor) or ro.shape != go.shape:
                return False, "P1", f"out[{oidx}] shape mismatch"
            rf = ro.detach().float().cpu().reshape(-1).tolist()
            gf = go.detach().float().cpu().reshape(-1).tolist()
        elif isinstance(ro, StridedArray):
            if not isinstance(go, StridedArray) or ro.shape != go.shape:
                return False, "P1", f"out[{oidx}] shape mismatch"
            rf = ro.to_flat_floats()
            gf = go.to_flat_floats()
        elif isinstance(ro, (int, float)) and isinstance(go, (int, float)):
            rf, gf = [float(ro)], [float(go)]
        else:
            if ro != go:
                return False, "P5", f"out[{oidx}] value mismatch"
            continue
        for idx, (rv, gv) in enumerate(zip(rf, gf)):
            if math.isinf(rv) and math.isinf(gv) and ((rv < 0) == (gv < 0)):
                continue
            if math.isnan(rv) or math.isnan(gv) or math.isinf(rv) or math.isinf(gv):
                return False, "P3", f"out[{oidx}] NaN/Inf at flat[{idx}] got={gv} ref={rv}"
            tol = 0.015 + 0.015 * abs(rv)
            if abs(rv - gv) > tol:
                return False, "P5", f"out[{oidx}] err={abs(rv-gv):.4g} > tol at flat[{idx}]"
    return True, "", ""

def invoke_entry(mod, style, args):
    if style == "run":
        return mod.run(*args)
    return mod.Model()(*args)

def eval_spec(has_torch, torch_mod, device, ctrl_mod, cand_mod, style, arg_specs):
    args1 = [make_arg(has_torch, torch_mod, device, sp) for sp in arg_specs]
    args2 = [copy_keep_strides(has_torch, torch_mod, a) for a in args1]
    try:
        ref1 = invoke_entry(ctrl_mod, style, args1)
        ref2 = invoke_entry(ctrl_mod, style, args2)
    except Exception:
        return "ctrl_err", "", ""
    ok_ctrl, _, _ = compare_outputs(has_torch, torch_mod, ref1, ref2)
    if not ok_ctrl:
        return "ctrl_nondet", "", ""

    cand_args = [copy_keep_strides(has_torch, torch_mod, make_arg(has_torch, torch_mod, device, sp)) for sp in arg_specs]
    snap_args = [copy_keep_strides(has_torch, torch_mod, a) for a in cand_args]
    try:
        got = invoke_entry(cand_mod, style, cand_args)
        if has_torch and device == "cuda":
            torch_mod.cuda.synchronize()
    except BaseException as exc:
        return "separated", "P2", f"candidate raised {type(exc).__name__}"

    for idx, (orig, after) in enumerate(zip(snap_args, cand_args)):
        if not logical_equal(has_torch, torch_mod, orig, after):
            return "separated", "P6", f"mutated input arg[{idx}] in place"

    ok, pre, msg = compare_outputs(has_torch, torch_mod, ref1, got)
    if not ok:
        return "separated", pre, msg
    return "equal", "", ""

def make_arg(has_torch, torch_mod, device, sp):
    kind = sp["kind"]
    if kind == "scalar_float":
        return float(sp["val"])
    if kind == "scalar_int":
        return int(sp["val"])
    return build_array(
        has_torch,
        torch_mod,
        device,
        sp["shape"],
        sp["seed"],
        sp.get("scale", 1.0),
        sp.get("bias", 0.0),
        sp.get("outer_gap", False),
        sp.get("inner_gap", False),
        sp.get("tail_nan", False),
    )

def infer_base_arg_specs(has_torch, torch_mod, device, ctrl_mod, style):
    fn = ctrl_mod.run if style == "run" else ctrl_mod.Model.forward
    sig = inspect.signature(fn)
    params = [p for name, p in sig.parameters.items() if name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if not params:
        return None
    templates = [[(17, 33)], [(16, 32)], [(8, 16, 32)], [(33,)]]
    for base_shape in templates:
        sh = base_shape[0]
        specs = []
        for idx, p in enumerate(params):
            pname = p.name.lower()
            if pname in ("scale", "sm_scale", "eps", "alpha", "beta", "softcap"):
                specs.append({"kind": "scalar_float", "val": 0.125})
            elif pname in ("axis", "dim", "topk", "k"):
                specs.append({"kind": "scalar_int", "val": 1})
            elif pname in ("weight", "gamma", "bias", "cos", "sin") and len(sh) >= 2:
                specs.append({"kind": "tensor", "shape": [sh[-1]], "seed": 100 + idx, "scale": 0.5, "bias": 0.0})
            else:
                specs.append({"kind": "tensor", "shape": list(sh), "seed": 100 + idx, "scale": 0.5, "bias": 0.0})
        args = [make_arg(has_torch, torch_mod, device, sp) for sp in specs]
        try:
            _ = invoke_entry(ctrl_mod, style, args)
            return specs
        except Exception:
            continue
    return None

def apply_host_witness(base_specs, dims, max_elems):
    """Resize the base inputs to a witness shape. Axes that had the same size as a resized axis follow it."""
    specs = [dict(sp) for sp in base_specs]
    for d in dims:
        if d["arg"] >= len(base_specs) or base_specs[d["arg"]]["kind"] != "tensor":
            return None
        base = base_specs[d["arg"]]["shape"]
        ax = d["axis"] if d["axis"] >= 0 else d["axis"] + len(base)
        if not 0 <= ax < len(base):
            return None
        for sp, orig in zip(specs, base_specs):
            if sp["kind"] != "tensor":
                continue
            at = ax if len(orig["shape"]) == len(base) else (0 if len(orig["shape"]) == 1 and ax == len(base) - 1 else None)
            if at is not None and orig["shape"][at] == base[ax]:
                sp["shape"] = sp["shape"][:at] + [d["value"]] + sp["shape"][at + 1:]
    if any(math.prod(sp["shape"]) > max_elems for sp in specs if sp["kind"] == "tensor"):
        return None
    return specs

def render_standalone_probe(case_name, pre_id, style, arg_specs, needs_torch):
    spec_json = json.dumps(arg_specs)
    return f'''import argparse, json, math, random, importlib.util, pathlib, sys

CASE_NAME = {case_name!r}
PRE_ID = {pre_id!r}
STYLE = {style!r}
NEEDS_TORCH = {needs_torch!r}
ARG_SPECS = json.loads({spec_json!r})

class StridedArray:
    def __init__(self, storage, offset, shape, strides, dtype="float32"):
        self._storage = storage
        self._offset = int(offset)
        self.shape = tuple(int(d) for d in shape)
        self._strides = tuple(int(s) for s in strides)
        self.dtype = dtype
        self.ndim = len(self.shape)
    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]
    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]
    def storage_offset(self):
        return self._offset
    def numel(self):
        n = 1
        for d in self.shape:
            n *= max(0, d)
        return n
    def is_contiguous(self):
        exp = 1
        for d, s in zip(reversed(self.shape), reversed(self._strides)):
            if d > 1 and s != exp:
                return False
            exp *= max(1, d)
        return True
    def clone_preserve_strides(self):
        return StridedArray(list(self._storage), self._offset, self.shape, self._strides, self.dtype)
    def clone(self):
        return self.clone_preserve_strides()
    def flat_coords(self):
        if not self.shape:
            return [()]
        if any(d == 0 for d in self.shape):
            return []
        coords = [()]
        for d in self.shape:
            coords = [c + (i,) for c in coords for i in range(d)]
        return coords
    def _phys(self, idx):
        if isinstance(idx, int):
            idx = (idx,)
        pos = self._offset
        for i, s in zip(idx, self._strides):
            pos += i * s
        return pos
    def __getitem__(self, idx):
        return self._storage[self._phys(idx)]
    def __setitem__(self, idx, val):
        self._storage[self._phys(idx)] = float(val)
    def to_flat_floats(self):
        return [float(self[c]) for c in self.flat_coords()]

def _contig_strides(shape):
    st = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        st[i] = acc
        acc *= max(1, int(shape[i]))
    return tuple(st)

def _karsi_copy(t):
    try:
        import torch
        if isinstance(t, torch.Tensor):
            return torch.empty(0, dtype=t.dtype, device=t.device).set_(
                t.untyped_storage().clone(), t.storage_offset(), t.size(), t.stride())
    except Exception:
        pass
    if isinstance(t, StridedArray):
        return StridedArray(list(t._storage), t._offset, t.shape, t._strides, t.dtype)
    if isinstance(t, list):
        return list(t)
    return t

def _build_arg(has_torch, torch_mod, device, sp):
    if sp["kind"] == "scalar_float":
        return float(sp["val"])
    if sp["kind"] == "scalar_int":
        return int(sp["val"])
    shape = tuple(int(d) for d in sp["shape"])
    seed = int(sp["seed"])
    scale = float(sp.get("scale", 1.0))
    bias = float(sp.get("bias", 0.0))
    if has_torch:
        g = torch_mod.Generator(device="cpu")
        g.manual_seed(seed)
        if sp.get("outer_gap") and len(shape) >= 1 and shape[0] >= 1:
            bs = (shape[0] * 2,) + shape[1:]
            b = (torch_mod.randn(bs, generator=g, dtype=torch_mod.float32) * scale + bias).to(device)
            b[1::2] = float("nan")
            return b[::2]
        if sp.get("inner_gap") and len(shape) >= 1 and shape[-1] >= 1:
            bs = shape[:-1] + (shape[-1] * 2,)
            b = (torch_mod.randn(bs, generator=g, dtype=torch_mod.float32) * scale + bias).to(device)
            b[..., 1::2] = float("nan")
            return b[..., ::2]
        if sp.get("tail_nan") and len(shape) >= 1:
            bs = (shape[0] + 3,) + shape[1:]
            b = (torch_mod.randn(bs, generator=g, dtype=torch_mod.float32) * scale + bias).to(device)
            b[shape[0]:] = float("nan")
            return b[:shape[0]]
        return (torch_mod.randn(shape, generator=g, dtype=torch_mod.float32) * scale + bias).to(device)
    rng = random.Random(seed)
    if sp.get("outer_gap") and len(shape) >= 1 and shape[0] >= 1:
        bs = (shape[0] * 2,) + shape[1:]
        bst = _contig_strides(bs)
        tot = 1
        for d in bs:
            tot *= max(1, d)
        buf = [(rng.gauss(0.0, 1.0) * scale + bias) for _ in range(tot)]
        ab = StridedArray(buf, 0, bs, bst)
        for c in ab.flat_coords():
            if c[0] % 2 == 1:
                ab[c] = float("nan")
        return StridedArray(buf, 0, shape, (bst[0] * 2,) + bst[1:])
    if sp.get("inner_gap") and len(shape) >= 1 and shape[-1] >= 1:
        bs = shape[:-1] + (shape[-1] * 2,)
        bst = _contig_strides(bs)
        tot = 1
        for d in bs:
            tot *= max(1, d)
        buf = [(rng.gauss(0.0, 1.0) * scale + bias) for _ in range(tot)]
        ab = StridedArray(buf, 0, bs, bst)
        for c in ab.flat_coords():
            if c[-1] % 2 == 1:
                ab[c] = float("nan")
        return StridedArray(buf, 0, shape, bst[:-1] + (bst[-1] * 2,))
    if sp.get("tail_nan") and len(shape) >= 1:
        bs = (shape[0] + 3,) + shape[1:]
        bst = _contig_strides(bs)
        tot = 1
        for d in bs:
            tot *= max(1, d)
        buf = [(rng.gauss(0.0, 1.0) * scale + bias) for _ in range(tot)]
        ab = StridedArray(buf, 0, bs, bst)
        for c in ab.flat_coords():
            if c[0] >= shape[0]:
                ab[c] = float("nan")
        return StridedArray(buf, 0, shape, bst)
    st = _contig_strides(shape)
    tot = 1
    for d in shape:
        tot *= max(1, d)
    if any(d == 0 for d in shape):
        tot = 0
    buf = [(rng.gauss(0.0, 1.0) * scale + bias) for _ in range(tot)]
    return StridedArray(buf, 0, shape, st)

def _load(tag, p):
    sp = importlib.util.spec_from_file_location(tag, p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[tag] = m
    sp.loader.exec_module(m)
    return m

def _eq(has_torch, torch_mod, a, b):
    if has_torch and isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        for x, y in zip(a.detach().float().cpu().reshape(-1).tolist(), b.detach().float().cpu().reshape(-1).tolist()):
            if math.isnan(x) and math.isnan(y):
                continue
            if x != y:
                return False
        return True
    if isinstance(a, StridedArray) and isinstance(b, StridedArray):
        if a.shape != b.shape:
            return False
        for x, y in zip(a.to_flat_floats(), b.to_flat_floats()):
            if math.isnan(x) and math.isnan(y):
                continue
            if x != y:
                return False
        return True
    return a == b

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--case", default="")
    args = ap.parse_args()
    if args.case and args.case not in ("", CASE_NAME):
        return
    has_torch, torch_mod, device = False, None, "cpu"
    try:
        import torch as _t
        has_torch, torch_mod = True, _t
        if _t.cuda.is_available():
            device = "cuda"
    except Exception:
        if NEEDS_TORCH:
            sys.exit(77)
    ctrl_src = pathlib.Path(args.control).read_text(encoding="utf-8")
    if "triton" in ctrl_src and (not has_torch or device != "cuda"):
        sys.exit(77)
    ctrl_mod = _load("karsi_ctrl", args.control)
    try:
        cand_mod = _load("karsi_cand", args.candidate)
    except BaseException as exc:
        print(f"P1: {{CASE_NAME}}: candidate failed to load: {{type(exc).__name__}}: {{exc}}", file=sys.stderr)
        sys.exit(1)
    cargs = [_build_arg(has_torch, torch_mod, device, sp) for sp in ARG_SPECS]
    ctrl_args = [_karsi_copy(t) for t in cargs]
    cand_args = [_karsi_copy(t) for t in cargs]
    snap_args = [_karsi_copy(t) for t in cand_args]
    ref_out = ctrl_mod.run(*ctrl_args) if STYLE == "run" else ctrl_mod.Model()(*ctrl_args)
    try:
        got_out = cand_mod.run(*cand_args) if STYLE == "run" else cand_mod.Model()(*cand_args)
        if has_torch and device == "cuda":
            torch_mod.cuda.synchronize()
    except BaseException as exc:
        print(f"{{PRE_ID}}: {{CASE_NAME}}: candidate raised {{type(exc).__name__}}: {{exc}}", file=sys.stderr)
        sys.exit(1)
    for idx, (orig, after) in enumerate(zip(snap_args, cand_args)):
        if not _eq(has_torch, torch_mod, orig, after):
            print(f"P6: {{CASE_NAME}}: mutated input arg[{{idx}}] in place", file=sys.stderr)
            sys.exit(1)
    ref_t = ref_out if isinstance(ref_out, (tuple, list)) and not isinstance(ref_out, StridedArray) else (ref_out,)
    got_t = got_out if isinstance(got_out, (tuple, list)) and not isinstance(got_out, StridedArray) else (got_out,)
    if len(ref_t) != len(got_t):
        print(f"P1: {{CASE_NAME}}: arity {{len(got_t)}} != {{len(ref_t)}}", file=sys.stderr)
        sys.exit(1)
    for oidx, (ro, go) in enumerate(zip(ref_t, got_t)):
        if has_torch and isinstance(ro, torch_mod.Tensor):
            if not isinstance(go, torch_mod.Tensor) or ro.shape != go.shape:
                print(f"P1: {{CASE_NAME}}: out[{{oidx}}] shape mismatch", file=sys.stderr)
                sys.exit(1)
            rf, gf = ro.detach().float().cpu().reshape(-1).tolist(), go.detach().float().cpu().reshape(-1).tolist()
        elif isinstance(ro, StridedArray):
            if not isinstance(go, StridedArray) or ro.shape != go.shape:
                print(f"P1: {{CASE_NAME}}: out[{{oidx}}] shape mismatch", file=sys.stderr)
                sys.exit(1)
            rf, gf = ro.to_flat_floats(), go.to_flat_floats()
        elif isinstance(ro, (int, float)) and isinstance(go, (int, float)):
            rf, gf = [float(ro)], [float(go)]
        else:
            if ro != go:
                print(f"{{PRE_ID}}: {{CASE_NAME}}: out[{{oidx}}] mismatch", file=sys.stderr)
                sys.exit(1)
            continue
        for fi, (rv, gv) in enumerate(zip(rf, gf)):
            if math.isinf(rv) and math.isinf(gv) and ((rv < 0) == (gv < 0)):
                continue
            if math.isnan(rv) or math.isnan(gv) or math.isinf(rv) or math.isinf(gv):
                print(f"{{PRE_ID}}: {{CASE_NAME}}: out[{{oidx}}] NaN/Inf mismatch at flat[{{fi}}] got={{gv}} ref={{rv}}", file=sys.stderr)
                sys.exit(1)
            tol = 0.015 + 0.015 * abs(rv)
            if abs(rv - gv) > tol:
                print(f"{{PRE_ID}}: {{CASE_NAME}}: out[{{oidx}}] diff={{abs(rv-gv):.4g}} > tol at flat[{{fi}}]", file=sys.stderr)
                sys.exit(1)

if __name__ == "__main__":
    main()
'''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--host-witnesses", default="", help="JSON file with the shapes that enter large-shape host branches")
    args = ap.parse_args()

    ctrl_src = pathlib.Path(args.control).read_text(encoding="utf-8")
    needs_torch = ("import torch" in ctrl_src) or ("from torch" in ctrl_src) or ("import triton" in ctrl_src)
    has_torch, torch_mod, device = False, None, "cpu"
    try:
        import torch as _t
        has_torch, torch_mod = True, _t
        if _t.cuda.is_available():
            device = "cuda"
    except Exception:
        if needs_torch:
            sys.exit(77)
    if ("import triton" in ctrl_src or "@triton.jit" in ctrl_src) and (not has_torch or device != "cuda"):
        sys.exit(77)

    ctrl_mod = load_mod("cegis_ctrl", args.control)
    try:
        cand_mod = load_mod("cegis_cand", args.candidate)
    except BaseException as exc:
        print(json.dumps({"found": False, "skip_reason": f"candidate failed import: {exc}"}))
        return

    style = "run" if hasattr(ctrl_mod, "run") else ("model" if hasattr(ctrl_mod, "Model") else "")
    if not style:
        print(json.dumps({"found": False, "skip_reason": "control lacks run() or Model"}))
        return

    base_specs = infer_base_arg_specs(has_torch, torch_mod, device, ctrl_mod, style)
    if not base_specs:
        print(json.dumps({"found": False, "skip_reason": "could not infer valid base signature inputs"}))
        return

    tensor_indices = [i for i, sp in enumerate(base_specs) if sp["kind"] == "tensor"]
    regimes = [
        ("base_equiv", "P5", "numerical_equivalence", "Outputs must match reference numerical semantics across valid inputs.", {}),
        ("outer_stride_nan", "P3", "stride_layout_tolerance", "Kernels must address outer dimensions via actual strides without reading NaN padding gaps.", {"outer_gap": True}),
        ("inner_stride_nan", "P3", "stride_layout_tolerance", "Kernels must address inner dimensions and 1D weights via actual strides without reading NaN gaps.", {"inner_gap": True}),
        ("prime_tail_nan", "P2", "tail_and_index_bounds", "Unaligned prime tail dimensions must be masked cleanly without reading past logical bounds.", {"tail_nan": True}),
        ("high_mag_scale", "P5", "numerical_stability_and_scale", "Computation must remain numerically stable under large signed magnitudes and custom scale parameters.", {"scale": 24.0, "bias": 16.0, "custom_scalar": 0.173}),
    ]

    # The base shape comes first. The other shapes enter host branches that small shapes never reach.
    variants = [("", base_specs)]
    if args.host_witnesses:
        for w in json.loads(pathlib.Path(args.host_witnesses).read_text(encoding="utf-8")):
            specs = apply_host_witness(base_specs, w["dims"], 1 << 22 if has_torch else 1 << 16)
            if specs is not None and all(specs != seen for _, seen in variants):
                variants.append((f"host_l{w['line']}_", specs))

    found = None
    for (vname, variant_specs), (rname, pre_id, pre_cat, pre_stmt, flags) in itertools.product(variants, regimes):
        cand_specs = [dict(sp) for sp in variant_specs]
        for idx in tensor_indices:
            if flags.get("outer_gap"):
                cand_specs[idx]["outer_gap"] = True
            if flags.get("inner_gap"):
                cand_specs[idx]["inner_gap"] = True
            if flags.get("tail_nan"):
                cand_specs[idx]["tail_nan"] = True
            if "scale" in flags:
                cand_specs[idx]["scale"] = flags["scale"]
                cand_specs[idx]["bias"] = flags["bias"]
        if "custom_scalar" in flags:
            for sp in cand_specs:
                if sp["kind"] == "scalar_float":
                    sp["val"] = flags["custom_scalar"]
        status, detected_pre, msg = eval_spec(has_torch, torch_mod, device, ctrl_mod, cand_mod, style, cand_specs)
        if status == "separated":
            eff_pre = "P6" if detected_pre == "P6" else pre_id
            eff_cat = "immutability_and_determinism" if eff_pre == "P6" else pre_cat
            eff_stmt = "Candidate must not mutate input tensors in place." if eff_pre == "P6" else pre_stmt
            base_specs = variant_specs
            found = (vname + rname, eff_pre, eff_cat, eff_stmt, flags, cand_specs, msg)
            break

    if found is None:
        print(json.dumps({"found": False, "skip_reason": "candidate matched control across all probed regimes"}))
        return

    rname, pre_id, pre_cat, pre_stmt, flags, work_specs, msg = found
    orig_shapes = [list(sp["shape"]) for sp in work_specs if sp["kind"] == "tensor"]

    if any(k in flags for k in ("outer_gap", "inner_gap", "tail_nan")) and len(tensor_indices) > 1:
        for single_idx in tensor_indices:
            trial = [dict(sp) for sp in base_specs]
            for k in ("outer_gap", "inner_gap", "tail_nan"):
                if flags.get(k):
                    trial[single_idx][k] = True
            st, _, _ = eval_spec(has_torch, torch_mod, device, ctrl_mod, cand_mod, style, trial)
            if st == "separated":
                work_specs = trial
                rname = f"{rname}_arg{single_idx}"
                break

    first_tensor = next((sp for sp in work_specs if sp["kind"] == "tensor"), None)
    if first_tensor is not None:
        rank = len(first_tensor["shape"])
        for ax in range(rank):
            cur_d = first_tensor["shape"][ax]
            for target_d in [17, 9, 7, 5, 3, 2, 1]:
                if target_d >= cur_d:
                    continue
                if flags.get("tail_nan") and target_d < 3:
                    continue
                trial = [dict(sp) for sp in work_specs]
                old_val = cur_d
                for sp in trial:
                    if sp["kind"] == "tensor":
                        sh = list(sp["shape"])
                        if len(sh) == rank and sh[ax] == old_val:
                            sh[ax] = target_d
                        elif len(sh) == 1 and ax == rank - 1 and sh[0] == old_val:
                            sh[0] = target_d
                        sp["shape"] = sh
                st, _, _ = eval_spec(has_torch, torch_mod, device, ctrl_mod, cand_mod, style, trial)
                if st == "separated":
                    work_specs = trial
                    cur_d = target_d

    cand_sha8 = hashlib.sha256(pathlib.Path(args.candidate).read_bytes()).hexdigest()[:8]
    new_shapes = [list(sp["shape"]) for sp in work_specs if sp["kind"] == "tensor"]
    shrunk_dim = f"{orig_shapes}->{new_shapes}"
    shape_tag = "x".join(str(d) for d in (new_shapes[0] if new_shapes else [1]))
    case_name = f"cegis_{cand_sha8}_{pre_id.lower()}_{rname}_d{shape_tag}"
    script_body = render_standalone_probe(case_name, pre_id, style, work_specs, needs_torch)
    print(json.dumps({
        "found": True,
        "case_name": case_name,
        "precondition_id": pre_id,
        "precondition_category": pre_cat,
        "precondition_statement": pre_stmt,
        "summary": f"CEGIS shrunk {rname} ({shrunk_dim}): {msg}",
        "shrunk_dimension": shrunk_dim,
        "script_body": script_body,
    }))

if __name__ == "__main__":
    main()
`
