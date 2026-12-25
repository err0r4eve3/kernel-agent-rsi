#!/usr/bin/env python3
"""Zero-dependency T0 static preflight linter & StuckBreaker for AKA forks.

Catches the highest-frequency weak-model kernel failures on CPU in milliseconds
before paying SSH/Agate GPU compile latency. Pure Python 3 stdlib only.

Usage:
    python3 aka_t0_lint.py --arch gfx1100 candidate.py
    python3 aka_t0_lint.py --arch maca --require-triton --history-file .aka_stuck.jsonl candidate.py
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_NON_CUDA_ARCH_TOKENS = (
    "gfx",
    "rocm",
    "rdna",
    "cdna",
    "maca",
    "c500",
    "c550",
    "c600",
    "metax",
    "ascend",
    "cann",
    "ppu",
    "zwm",
)
_WAVE64_ARCH_TOKENS = ("maca", "c500", "c550", "c600", "metax", "cdna", "gfx9")

_PTX_RE = re.compile(
    r"\b(?:ex2\.approx|fma\.rn|mov\.b32|mov\.b64|ld\.global|st\.global|shfl\.sync|mma\.sync|tcgen05)\b",
    re.IGNORECASE,
)
_WARP32_MASK_RE = re.compile(r"\b0x[fF]{8}\b")
_FORBIDDEN_LAUNCHER_RE = re.compile(r"\b(?:HIPLauncher\.run|ck\.run|torch\.utils\.cpp_extension|load_inline)\b")
_DELEGATION_CALLS = {
    "torch.matmul",
    "torch.bmm",
    "torch.mm",
    "torch.nn.functional.scaled_dot_product_attention",
    "F.scaled_dot_product_attention",
    "torch.nn.functional.rms_norm",
    "F.rms_norm",
    "torch.nn.functional.layer_norm",
    "F.layer_norm",
    "torch.nn.functional.silu",
    "F.silu",
}


def is_non_cuda_arch(arch: str) -> bool:
    a = (arch or "").strip().lower()
    if not a or a.startswith("sm_") or a.startswith("sm") and len(a) >= 4 and a[2].isdigit():
        return False
    if "cuda" in a or "nvidia" in a or "hopper" in a or "ampere" in a or "blackwell" in a:
        return False
    return any(tok in a for tok in _NON_CUDA_ARCH_TOKENS)


def is_wave64_arch(arch: str) -> bool:
    a = (arch or "").strip().lower()
    return any(tok in a for tok in _WAVE64_ARCH_TOKENS)


def _diag(rule_id: str, severity: str, line: int, message: str, excerpt: str = "") -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "severity": severity,
        "line": line,
        "message": message,
        "excerpt": (excerpt or "").strip()[:160],
    }


def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _is_triton_jit_decorator(dec: ast.AST) -> bool:
    if isinstance(dec, ast.Call):
        dec = dec.func
    name = _dotted_name(dec)
    return name in ("triton.jit", "jit", "triton.autotune", "autotune")


def _is_constexpr_expr(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Call):
        fn = _dotted_name(node.func)
        if fn in ("tl.constexpr", "triton.language.constexpr", "constexpr"):
            return True
    return False


def _is_constexpr_ann(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    name = _dotted_name(ann)
    return name in ("tl.constexpr", "triton.language.constexpr", "constexpr")


def _collect_local_bindings(fn: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    args = fn.args
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        names.add(a.arg)
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node is not fn:
                names.add(node.name)
    return names


def canonical_source_sha256(src: str) -> str:
    """Compute AST-normalized hash so whitespace/comment edits do not fool StuckBreaker."""
    try:
        tree = ast.parse(src)
        norm = ast.dump(tree, annotate_fields=True, include_attributes=False)
    except SyntaxError:
        norm = "\n".join(ln.split("#", 1)[0].strip() for ln in src.splitlines() if ln.split("#", 1)[0].strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def check_stuck_history(src_hash: str, history_file: str | Path) -> dict[str, Any] | None:
    """Reject exact duplicate resubmission or A-B-A-B oscillation before GPU dispatch."""
    p = Path(history_file)
    hashes: list[str] = []
    if p.is_file():
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
                h = str(rec.get("sha256") or "")
                if h:
                    hashes.append(h)
            except json.JSONDecodeError:
                continue
    if hashes and hashes[-1] == src_hash:
        return _diag(
            "AKA-STUCK",
            "error",
            1,
            "Duplicate source hash resubmitted consecutively; change hypothesis or pivot parent before GPU eval.",
            src_hash[:12],
        )
    if len(hashes) >= 2 and hashes[-2] == src_hash:
        return _diag(
            "AKA-STUCK",
            "error",
            1,
            "A-B-A-B source oscillation detected; switch optimization family or pivot parent before GPU eval.",
            src_hash[:12],
        )
    if src_hash in hashes:
        return _diag(
            "AKA-STUCK",
            "error",
            1,
            "Identical AST source hash was already evaluated in this history; propose a distinct edit.",
            src_hash[:12],
        )
    return None


def record_stuck_history(src_hash: str, history_file: str | Path, path_label: str = "") -> None:
    p = Path(history_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"sha256": src_hash, "path": path_label}) + "\n")


def _extract_module_non_constexpr_scalars(tree: ast.Module) -> dict[str, int]:
    scalars: dict[str, int] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if _is_constexpr_expr(stmt.value):
                continue
            if not isinstance(stmt.value, (ast.Constant, ast.UnaryOp)):
                continue
            if isinstance(stmt.value, ast.Constant) and not isinstance(stmt.value.value, (int, float, bool)):
                continue
            if isinstance(stmt.value, ast.UnaryOp) and not (
                isinstance(stmt.value.op, (ast.USub, ast.UAdd))
                and isinstance(stmt.value.operand, ast.Constant)
                and isinstance(stmt.value.operand.value, (int, float))
            ):
                continue
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() or (isinstance(tgt, ast.Name) and tgt.id.startswith("_")):
                    scalars[tgt.id] = stmt.lineno
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if _is_constexpr_ann(stmt.annotation) or _is_constexpr_expr(stmt.value):
                continue
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, (int, float, bool)):
                scalars[stmt.target.id] = stmt.lineno
    return scalars


def _is_multi_int_tuple(node: ast.AST) -> bool:
    if not isinstance(node, ast.Tuple) or len(node.elts) < 2:
        return False
    return all(isinstance(e, ast.Constant) and isinstance(e.value, int) and not isinstance(e.value, bool) for e in node.elts)


_CPP_EXTS = (".cu", ".cuh", ".maca", ".hip")
_REG_2D_DECL_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\s*\]\s*\[[^\]]+\]"
)
_STAGE_ASSIGN_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^;=]*(?:&\s*[13]\b|%\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\b|\^\s*1\b)"
)
_STAGE_XOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\^=\s*1\b")
_RUNTIME_IDX_RE = re.compile(
    r"(?:&\s*[13]\b|%\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\b|\^\s*1\b)"
)
_ASYNC_LDG_RE = re.compile(r"\b(?:LDG_B(?:32|64|128)|__builtin_mxc_ldg_b|__builtin_mxc_load_global_async)")
_ARRIVE_GVMCNT_RE = re.compile(r"\b__builtin_mxc_arrive_gvmcnt\s*\(\s*([^)]+)\s*\)")
_REORDER_BARRIER_RE = re.compile(
    r"\b(?:STOP_REORDERING|__compiler_barrier|atomic_signal_fence)\b|\b(?:__)?asm(?:__)?\s+volatile\b"
)
_LAUNCH_BOUNDS_2ARG_RE = re.compile(r"\b__launch_bounds__\s*\(\s*[^,)]+\s*,\s*[^)]+\)")


def _strip_cpp_comments(src: str) -> list[str]:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return [ln.split("//", 1)[0] for ln in no_block.splitlines()]


def _lint_maca_cpp_source(src: str, arch: str, path_label: str) -> dict[str, Any]:
    raw_lines = src.splitlines()
    code_lines = _strip_cpp_comments(src)
    diags: list[dict[str, Any]] = []
    if is_wave64_arch(arch) or "maca" in arch.lower() or "xcore" in arch.lower():
        reg_bufs: set[str] = set()
        decl_lines: set[tuple[int, str]] = set()
        stage_vars: set[str] = set()
        prev_non_empty = ""
        for idx, c in enumerate(code_lines, start=1):
            if "__shared__" not in c and "__shared__" not in prev_non_empty:
                for m in _REG_2D_DECL_RE.finditer(c):
                    reg_bufs.add(m.group(1))
                    decl_lines.add((idx, m.group(1)))
            if c.strip():
                prev_non_empty = c
            for m in _STAGE_ASSIGN_RE.finditer(c):
                stage_vars.add(m.group(1))
            for m in _STAGE_XOR_RE.finditer(c):
                stage_vars.add(m.group(1))
        if reg_bufs:
            sub_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([^\]]+)\s*\]")
            for idx, c in enumerate(code_lines, start=1):
                for m in sub_re.finditer(c):
                    buf = m.group(1)
                    if buf not in reg_bufs or (idx, buf) in decl_lines:
                        continue
                    expr = m.group(2).strip()
                    if _RUNTIME_IDX_RE.search(expr) or any(t in stage_vars for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)):
                        diags.append(_diag("KP29", "warning", idx, "Runtime stage index on 2D register double-buffer triggers ~10x local-memory spill under mxcc; unroll compile-time 0/1 literals.", raw_lines[idx - 1]))
        if any(_ASYNC_LDG_RE.search(c) for c in code_lines):
            for idx, c in enumerate(code_lines, start=1):
                for m in _ARRIVE_GVMCNT_RE.finditer(c):
                    if m.group(1).strip() in ("0", "0u", "0U"):
                        continue
                    win = code_lines[max(0, idx - 4) : min(len(code_lines), idx + 3)]
                    if not any(_REORDER_BARRIER_RE.search(w) for w in win):
                        diags.append(_diag("KP30", "warning", idx, "Partial __builtin_mxc_arrive_gvmcnt(N>0) lacks STOP_REORDERING() / asm volatile compiler barrier.", raw_lines[idx - 1]))
        for idx, c in enumerate(code_lines, start=1):
            if _LAUNCH_BOUNDS_2ARG_RE.search(c):
                diags.append(_diag("KP31", "error", idx, "2-argument __launch_bounds__ triggers -Werror,-Wmaca-min-blocks-per-multiprocessor under mxcc/cu-bridge; pass only maxThreadsPerBlock.", raw_lines[idx - 1]))
    errors = [d for d in diags if d["severity"] == "error"]
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return {"passed": len(errors) == 0, "error_count": len(errors), "stuck": False, "sha256": digest, "diagnostics": diags}


def lint_kernel_source(
    src: str,
    arch: str = "",
    require_triton: bool = False,
    history_file: str | Path | None = None,
    record_history: bool = False,
    path_label: str = "",
) -> dict[str, Any]:
    if path_label.lower().endswith(_CPP_EXTS):
        return _lint_maca_cpp_source(src, arch, path_label)
    lines = src.splitlines()
    diags: list[dict[str, Any]] = []

    def excerpt(lineno: int) -> str:
        return lines[lineno - 1] if 1 <= lineno <= len(lines) else ""

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        diags.append(_diag("AKA-SYNTAX", "error", exc.lineno or 1, f"Python syntax error: {exc.msg}", excerpt(exc.lineno or 1)))
        return {"passed": False, "error_count": len(diags), "diagnostics": diags, "sha256": canonical_source_sha256(src)}

    # 1. AKA-KP21A: non-tl.constexpr module scalar referenced inside @triton.jit.
    non_constexpr = _extract_module_non_constexpr_scalars(tree)
    jit_funcs: list[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(_is_triton_jit_decorator(d) for d in node.decorator_list):
            jit_funcs.append(node)
            locals_set = _collect_local_bindings(node)
            seen_bad: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id in non_constexpr and sub.id not in locals_set and sub.id not in seen_bad:
                        seen_bad.add(sub.id)
                        diags.append(
                            _diag(
                                "AKA-KP21A",
                                "error",
                                sub.lineno,
                                f"Module scalar `{sub.id}` used in @triton.jit is not wrapped in tl.constexpr(...); Triton fails to compile or raises NameError.",
                                excerpt(sub.lineno),
                            )
                        )

    # 2. AKA-KP21B: require real @triton.jit and block pure PyTorch delegation in forward().
    if require_triton and not jit_funcs:
        diags.append(
            _diag(
                "AKA-KP21B",
                "error",
                1,
                "Candidate contains no @triton.jit kernel function (--require-triton).",
            )
        )
    if require_triton:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name in ("forward", "run"):
                        jit_names = {fn.name for fn in jit_funcs}
                        calls_jit = False
                        delegated: list[tuple[int, str]] = []
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Call):
                                dn = _dotted_name(sub.func)
                                if dn in _DELEGATION_CALLS:
                                    delegated.append((sub.lineno, dn))
                                if isinstance(sub.func, ast.Subscript) and isinstance(sub.func.value, ast.Name) and sub.func.value.id in jit_names:
                                    calls_jit = True
                                if isinstance(sub.func, ast.Attribute) and sub.func.attr == "run" and isinstance(sub.func.value, ast.Name) and sub.func.value.id in jit_names:
                                    calls_jit = True
                                if isinstance(sub.func, ast.Name) and sub.func.id in jit_names:
                                    calls_jit = True
                        if delegated and not calls_jit:
                            ln, dn = delegated[0]
                            diags.append(
                                _diag(
                                    "AKA-KP21B",
                                    "error",
                                    ln,
                                    f"Entry `{item.name}` delegates to `{dn}` without calling any @triton.jit kernel.",
                                    excerpt(ln),
                                )
                            )

    # 3. AKA-KP09: host sync (.item/.nonzero) or forbidden runtime compilation/launcher glue.
    assert_nodes: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            for sub in ast.walk(node):
                assert_nodes.add(sub)
    for node in ast.walk(tree):
        if node in assert_nodes:
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("item", "nonzero"):
            diags.append(
                _diag(
                    "AKA-KP09",
                    "error",
                    node.lineno,
                    f"Host-device sync `.{node.func.attr}()` breaks CUDA/HIP graphs and stalls GPU pipelines.",
                    excerpt(node.lineno),
                )
            )
    for idx, line in enumerate(lines, start=1):
        code = line.split("#", 1)[0]
        if not code.strip():
            continue
        m = _FORBIDDEN_LAUNCHER_RE.search(code)
        if m:
            diags.append(
                _diag(
                    "AKA-KP09",
                    "error",
                    idx,
                    f"Forbidden runtime compile/driver launcher `{m.group(0)}`; launch Triton kernels via standard `kernel[grid](...)`.",
                    line,
                )
            )

    # 4. AKA-KP19: NVIDIA PTX mnemonics inside inline_asm_elementwise on non-CUDA targets.
    if is_non_cuda_arch(arch):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _dotted_name(node.func).endswith("inline_asm_elementwise"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        pm = _PTX_RE.search(sub.value)
                        if pm:
                            diags.append(
                                _diag(
                                    "AKA-KP19",
                                    "error",
                                    sub.lineno,
                                    f"NVIDIA PTX mnemonic `{pm.group(0)}` is invalid on non-CUDA arch `{arch}`.",
                                    excerpt(sub.lineno),
                                )
                            )
                            break

    # 5. AKA-KP11: 32-lane warp mask on Wave64 targets.
    if is_wave64_arch(arch):
        for idx, line in enumerate(lines, start=1):
            code = line.split("#", 1)[0]
            if _WARP32_MASK_RE.search(code):
                diags.append(
                    _diag(
                        "AKA-KP11",
                        "error",
                        idx,
                        f"32-lane warp mask literal on Wave64 arch `{arch}`; use full 64-lane mask or dialect-neutral reduction.",
                        line,
                    )
                )

    # 6. AKA-ROUTE: test-shape dictionary memorization.
    for idx, line in enumerate(lines, start=1):
        code = line.split("#", 1)[0]
        if "EXACT_SHAPE_ROUTE" in code:
            diags.append(
                _diag(
                    "AKA-ROUTE",
                    "error",
                    idx,
                    "Forbidden `EXACT_SHAPE_ROUTE` test-shape lookup table; use monotonic physical predicates.",
                    line,
                )
            )
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            tuple_hits = sum(1 for k in node.keys if k is not None and _is_multi_int_tuple(k))
            if tuple_hits >= 3:
                diags.append(
                    _diag(
                        "AKA-ROUTE",
                        "error",
                        node.lineno,
                        f"Dict maps {tuple_hits} multi-dimensional integer shape tuples; replace shape memorization with monotonic regime thresholds.",
                        excerpt(node.lineno),
                    )
                )

    # 7. AKA-STUCK: duplicate/oscillation guard.
    src_hash = canonical_source_sha256(src)
    stuck_diag = None
    if history_file:
        stuck_diag = check_stuck_history(src_hash, history_file)
        if stuck_diag is not None:
            diags.append(stuck_diag)
        elif record_history and not any(d["severity"] == "error" for d in diags):
            record_stuck_history(src_hash, history_file, path_label)

    errors = [d for d in diags if d["severity"] == "error"]
    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "stuck": stuck_diag is not None,
        "sha256": src_hash,
        "diagnostics": diags,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-GPU T0 preflight linter for AKA fork workflows.")
    ap.add_argument("candidate", help="Path to candidate Python kernel file.")
    ap.add_argument("--arch", default="", help="Target GPU arch (e.g. gfx1100, sm_80, maca, c600).")
    ap.add_argument("--require-triton", action="store_true", help="Fail if no @triton.jit kernel is invoked.")
    ap.add_argument("--history-file", default="", help="JSONL file for zero-GPU duplicate/ABAB StuckBreaker.")
    ap.add_argument("--no-record", action="store_true", help="Check history-file without appending new hash.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = ap.parse_args(argv)

    cand_path = Path(args.candidate)
    if not cand_path.is_file():
        print(f"error: file not found: {cand_path}", file=sys.stderr)
        return 1
    src = cand_path.read_text(encoding="utf-8")
    res = lint_kernel_source(
        src,
        arch=args.arch,
        require_triton=args.require_triton,
        history_file=args.history_file or None,
        record_history=bool(args.history_file) and not args.no_record,
        path_label=str(cand_path),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {cand_path} (errors={res['error_count']}, sha={res['sha256'][:12]})")
        for d in res["diagnostics"]:
            print(f"  line {d['line']} {d['rule_id']} ({d['severity']}): {d['message']}")
            if d["excerpt"]:
                print(f"    | {d['excerpt']}")
    if res.get("stuck"):
        return 2
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
