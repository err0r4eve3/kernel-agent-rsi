"""Shared dual-track native C++/CUDA/HIP/MACA build cache, resource extractor, and stagnation detector.

Pure-stdlib at import time so adapters and unit tests run without a GPU.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sysconfig
import time
from typing import Any

__all__ = [
    "detect_backend",
    "build_native_flags",
    "toolchain_identity",
    "compile_cache_key",
    "extract_native_resource_summary",
    "load_extension_artifact",
    "build_cached_inline",
    "detect_triton_stagnation",
    "measure_hot_path_allocs",
    "strip_eval_secrets",
]

_SECRET_ENV_RE = re.compile(r"(?i)(?:_KEY|_TOKEN|_SECRET|_PASSWORD|APIKEY)$")
_UNSAFE_FLAG_RE = re.compile(
    r"(?i)(?:-Wl,|-Xlinker|-fplugin|-include\b|-imacros\b|-O0\b|LD_PRELOAD|-L/(?:etc|proc|sys|root)|-I/(?:etc|proc|sys|root))"
)


def strip_eval_secrets(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of env with LLM API credentials removed."""
    src = os.environ if env is None else env
    return {k: v for k, v in src.items() if not _SECRET_ENV_RE.search(k)}


def detect_backend(hint: str = "auto") -> str:
    """Resolve canonical native backend: 'cuda', 'hip', or 'maca'."""
    h = (hint or "auto").strip().lower()
    if h in ("cuda", "nvidia") or h.startswith("sm"):
        return "cuda"
    if h in ("hip", "rocm", "amd") or h.startswith("gfx"):
        return "hip"
    if h in ("maca", "metax", "c500", "c550", "c600") or h.startswith(("xcore", "mxc")):
        return "maca"

    if os.environ.get("MACA_PATH") or shutil.which("mxcc"):
        return "maca"
    try:
        import torch  # type: ignore

        if getattr(torch.version, "hip", None):
            return "hip"
        if getattr(torch.version, "cuda", None):
            return "cuda"
    except Exception:
        pass
    if shutil.which("hipcc"):
        return "hip"
    return "cuda"


def build_native_flags(
    backend: str = "auto",
    arch_target: str = "",
    debug_ir: bool = True,
) -> dict[str, Any]:
    """Return audited compiler flags, IR export settings, and runtime env defaults per backend."""
    b = detect_backend(backend)
    arch = (arch_target or "").strip()
    if b == "maca":
        eff_arch = arch or "xcore1500"
        cuda_flags = [
            "-O3",
            f"--offload-arch={eff_arch}",
            "-mllvm",
            "-metaxgpu-disable-bsm-offset=0",
            "-mllvm",
            "-metaxgpu-force-global-saddr=1",
            "-Rpass-analysis=kernel-resource-usage",
        ]
        if debug_ir:
            cuda_flags.extend(
                ["-fgpu-rdc", "--dlink-asm", "-Xmaca-device-linker", "--verbose"]
            )
        return {
            "backend": "maca",
            "arch_target": eff_arch,
            "extra_cflags": ["-O3"],
            "extra_cuda_cflags": cuda_flags,
            "extra_ldflags": [],
            "ir_extensions": [".dlink-asm", ".maca.s"],
            "resource_flag_present": True,
            "env": {
                "MACA_DEVICE_ORDER": "PCI_BUS_ID",
                "MACA_SMALL_PAGESIZE_ENABLE": "1",
            },
        }
    if b == "hip":
        cuda_flags = [
            "-O3",
            "-Rpass-analysis=kernel-resource-usage",
        ]
        if arch:
            cuda_flags.append(f"--offload-arch={arch}")
        if debug_ir:
            cuda_flags.append("-save-temps")
        env = {"PYTORCH_ROCM_ARCH": arch} if arch else {}
        return {
            "backend": "hip",
            "arch_target": arch,
            "extra_cflags": ["-O3"],
            "extra_cuda_cflags": cuda_flags,
            "extra_ldflags": [],
            "ir_extensions": [".amdgcn", ".s"],
            "resource_flag_present": True,
            "env": env,
        }
    cuda_flags = ["-O3", "-Xptxas=-v", "-lineinfo"]
    if arch:
        cuda_flags.append(f"-arch={arch}")
    if debug_ir:
        cuda_flags.append("--keep")
    return {
        "backend": "cuda",
        "arch_target": arch,
        "extra_cflags": ["-O3"],
        "extra_cuda_cflags": cuda_flags,
        "extra_ldflags": [],
        "ir_extensions": [".ptx"],
        "resource_flag_present": True,
        "env": {},
    }


def _validate_flags(flags: list[str] | tuple[str, ...]) -> None:
    for fl in flags:
        m = _UNSAFE_FLAG_RE.search(str(fl))
        if m:
            raise ValueError(f"disallowed native build flag {m.group(0)!r} in {fl!r}")


_BUILD_ENV_VARS = (
    "TORCH_CUDA_ARCH_LIST", "PYTORCH_ROCM_ARCH", "CUDA_HOME", "ROCM_HOME", "ROCM_PATH", "HIP_PATH", "MACA_PATH",
    "CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CPATH", "CPLUS_INCLUDE_PATH",
    "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "PYTORCH_NVCC", "HIPCC_COMPILE_FLAGS_APPEND",
)
_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\n]+)[>"]', re.MULTILINE)


@functools.lru_cache(maxsize=None)
def _compiler_version(path: str, _mtime_ns: int) -> str:
    try:
        res = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {type(exc).__name__}"
    return res.stdout + res.stderr


def toolchain_identity(backend: str) -> dict[str, Any]:
    """Describe what turns the sources into a binary: Python ABI, torch, compilers, build env and visible GPUs."""
    b = detect_backend(backend)
    env = {k: os.environ[k] for k in _BUILD_ENV_VARS if k in os.environ}
    tool, homes = {
        "cuda": ("nvcc", ("CUDA_HOME",)),
        "hip": ("hipcc", ("ROCM_HOME", "ROCM_PATH", "HIP_PATH")),
        "maca": ("mxcc", ("MACA_PATH",)),
    }[b]
    device_cc = next(
        (p for p in (os.path.join(env[h], "bin", tool) for h in homes if env.get(h)) if os.path.isfile(p)), tool
    )
    compilers = {}
    for cmd in (env.get("PYTORCH_NVCC") or device_cc, env.get("CXX") or "c++"):
        path = shutil.which(cmd)
        compilers[cmd] = [path, _compiler_version(path, os.stat(path).st_mtime_ns)] if path else None
    ident: dict[str, Any] = {
        "python_abi": sysconfig.get_config_var("EXT_SUFFIX") or "",
        "env": env,
        "compilers": compilers,
    }
    try:
        import torch  # type: ignore
    except ImportError:
        return ident
    ident["torch"] = [str(torch.__version__), str(getattr(torch.version, "cuda", "")), str(getattr(torch.version, "hip", ""))]
    if torch.cuda.is_available():
        # Without an explicit arch, torch compiles for the GPUs that are visible.
        props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
        ident["devices"] = [
            [str(p.name), str(getattr(p, "gcnArchName", "")), int(p.major), int(p.minor)] for p in props
        ]
    return ident


def _included_header_digests(sources: list[str], flags: list[str]) -> dict[str, str]:
    """Hash every header that the sources reach through a -I or -isystem directory or an absolute path."""
    dirs: list[str] = []
    for i, fl in enumerate(flags):
        for opt in ("-I", "-isystem"):
            if fl == opt and i + 1 < len(flags):
                dirs.append(flags[i + 1])
            elif fl.startswith(opt) and len(fl) > len(opt):
                dirs.append(fl[len(opt):].strip())
    digests: dict[str, str] = {}
    pending = [(src, "") for src in sources]
    while pending:
        text, here = pending.pop()
        for inc in _INCLUDE_RE.findall(text):
            for d in [here, *dirs] if here else dirs or [""]:
                path = os.path.realpath(os.path.join(d, inc))
                if (d or os.path.isabs(inc)) and os.path.isfile(path):
                    if path not in digests:
                        with open(path, "rb") as fh:
                            raw = fh.read()
                        digests[path] = hashlib.sha256(raw).hexdigest()
                        pending.append((raw.decode("utf-8", errors="ignore"), os.path.dirname(path)))
                    break
    return digests


def compile_cache_key(
    cuda_sources: str,
    cpp_sources: str,
    functions: list[str] | tuple[str, ...],
    extra_cflags: list[str] | tuple[str, ...],
    extra_cuda_cflags: list[str] | tuple[str, ...],
    backend: str,
    arch_target: str = "",
    env_defaults: dict[str, str] | None = None,
) -> str:
    """Compute a SHA-256 cache key over the sources, their headers, the flags and the toolchain.

    env_defaults are the values that the build sets when the environment has none.
    """
    toolchain = toolchain_identity(backend)
    toolchain["env"] = {**{k: os.environ.get(k, v) for k, v in (env_defaults or {}).items()}, **toolchain["env"]}
    payload = {
        "schema": "karsi-native-cpp-cache/v2",
        "backend": detect_backend(backend),
        "arch_target": arch_target,
        "functions": list(functions),
        "extra_cflags": list(extra_cflags),
        "extra_cuda_cflags": list(extra_cuda_cflags),
        "cpp_sources": cpp_sources,
        "cuda_sources": cuda_sources,
        "headers": _included_header_digests([cpp_sources, cuda_sources], [*extra_cflags, *extra_cuda_cflags]),
        "toolchain": toolchain,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def extract_native_resource_summary(
    log_text: str,
    ir_text: str = "",
    backend: str = "auto",
) -> dict[str, Any]:
    """Extract register, SGPR/STreg, shared/WSM, spill, MMA count, and gvmcnt wait distance.

    Handles `ptxas -v` (CUDA), `.amdgpu_metadata` YAML / LLVM `-Rpass-analysis` (HIP/ROCm),
    and `mxcc --dlink-asm` / `cu-bridge -resource-usage` (MACA).
    """
    combined = (log_text or "") + ("\n" + ir_text if ir_text else "")
    low_all = combined.lower()
    if backend in ("", "auto"):
        if "mtregister" in low_all or "stregister" in low_all or "maca info" in low_all or "arrive_gvmcnt" in low_all or "__builtin_mxc_" in low_all:
            eff_backend = "maca"
        elif "vgpr_count" in low_all or "private_segment_fixed_size" in low_all or "v_mfma_" in low_all:
            eff_backend = "hip"
        elif "ptxas" in low_all or "bytes smem" in low_all:
            eff_backend = "cuda"
        else:
            eff_backend = detect_backend("auto")
    else:
        eff_backend = detect_backend(backend)

    kernels: list[dict[str, Any]] = []
    max_regs = 0
    max_sgprs = 0
    max_smem = 0
    total_spill_bytes = 0

    def push_or_update(entry: dict[str, Any]) -> None:
        nonlocal max_regs, max_sgprs, max_smem, total_spill_bytes
        regs = int(entry.get("regs") or 0)
        sgprs = int(entry.get("sgprs") or 0)
        smem = int(entry.get("smem_bytes") or 0)
        spill = int(entry.get("spill_bytes") or 0)
        max_regs = max(max_regs, regs)
        max_sgprs = max(max_sgprs, sgprs)
        max_smem = max(max_smem, smem)
        total_spill_bytes += spill
        kernels.append(entry)

    # 1. ptxas -v blocks
    re_ptx_fn = re.compile(r"Compiling entry function\s+'([^']+)'")
    re_ptx_props = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE)
    re_ptx_used = re.compile(
        r"Used\s+(\d+)\s+registers(?:.*?(\d+)\s+bytes\s+smem)?(?:.*?(\d+)\s+bytes\s+lmem)?"
        r"(?:.*?(\d+)\s+bytes\s+spill\s+stores)?(?:.*?(\d+)\s+bytes\s+spill\s+loads)?",
        re.IGNORECASE,
    )
    cur_name = ""
    props_spill = 0  # the "Function properties" lines come before the "Used" line, which then has no spills
    for raw in combined.splitlines():
        line = raw.strip()
        mfn = re_ptx_fn.search(line)
        if mfn:
            cur_name, props_spill = mfn.group(1), 0
            continue
        mu = re_ptx_used.search(line)
        mp = re_ptx_props.search(line)
        if mp and not mu and eff_backend == "cuda":
            props_spill += int(mp.group(1)) + int(mp.group(2))
        if mu:
            regs = int(mu.group(1))
            smem = int(mu.group(2) or 0)
            lmem = int(mu.group(3) or 0)
            sp_s = int(mu.group(4) or 0)
            sp_l = int(mu.group(5) or 0)
            spill = (sp_s + sp_l) or props_spill or lmem
            push_or_update(
                {
                    "name": cur_name or f"kernel_{len(kernels)}",
                    "regs": regs,
                    "sgprs": 0,
                    "smem_bytes": smem,
                    "spill_bytes": spill,
                }
            )
            cur_name, props_spill = "", 0

    # 2. ROCm .amdgpu_metadata YAML blocks (fields may precede .name inside each "- " item)
    amd_cur: dict[str, Any] | None = None

    def flush_amd() -> None:
        nonlocal amd_cur
        if amd_cur is not None and any(amd_cur.get(k) for k in ("regs", "sgprs", "smem_bytes", "spill_bytes")):
            if not amd_cur.get("name"):
                amd_cur["name"] = f"kernel_{len(kernels)}"
            push_or_update(amd_cur)
        amd_cur = None

    for raw in combined.splitlines():
        line = raw.strip()
        if line.startswith("- "):
            tok = line[2:].strip()
            # Start of a new kernel entry only when it is a top-level kernel mapping key
            # (skip nested "- .address_space:" / "- .offset:" items inside .args!).
            if re.match(r"^\.(?:args|agpr_count|group_segment_fixed_size|kernarg_segment_size|max_flat_workgroup_size|name|private_segment_fixed_size|sgpr_count|vgpr_count|vgpr_spill_count)\s*:", tok):
                if amd_cur is not None and (amd_cur.get("name") or amd_cur.get("regs")):
                    flush_amd()
                amd_cur = {"name": "", "regs": 0, "sgprs": 0, "smem_bytes": 0, "spill_bytes": 0}
                line = tok
            else:
                continue
        m_name = re.match(r"^\.?name\s*:\s*'?([^'\s]+)'?$", line)
        if m_name:
            if amd_cur is not None and amd_cur.get("name"):
                continue
            amd_cur = amd_cur or {"name": "", "regs": 0, "sgprs": 0, "smem_bytes": 0, "spill_bytes": 0}
            amd_cur["name"] = m_name.group(1)
            continue
        for pat, field in (
            (r"^\.?vgpr_count\s*:\s*(\d+)", "regs"),
            (r"^\.?sgpr_count\s*:\s*(\d+)", "sgprs"),
            (r"^\.?group_segment_fixed_size\s*:\s*(\d+)", "smem_bytes"),
            (r"^\.?vgpr_spill_count\s*:\s*(\d+)", "spill_bytes"),
            (r"^\.?private_segment_fixed_size\s*:\s*(\d+)", "spill_bytes"),
        ):
            mm = re.match(pat, line)
            if mm and amd_cur is not None:
                amd_cur[field] = max(int(amd_cur[field]), int(mm.group(1)))
                break
    flush_amd()

    # 3. MACA mxcc --dlink-asm / cu-bridge resource lines
    re_maca_mt = re.compile(
        r"(?i)(?:\bused\s+(\d+)\s+mtregisters?\b|\bmt(?:reg(?:isters?)?)?\s*[:=]\s*(\d+)\b|\b(\d+)\s+mt\b)"
    )
    re_maca_st = re.compile(
        r"(?i)(?:\b(\d+)\s+stregisters?\b|\bst(?:reg(?:isters?)?)?\s*[:=]\s*(\d+)\b|\b(\d+)\s+st\b)"
    )
    re_maca_wsm = re.compile(
        r"(?i)(?:\bwsm\s*[:=]?\s*(\d+)\s*(kib|kb|bytes?|b)?\b|\b(\d+)\s*(kib|kb|bytes?|b)\s+(?:shared(?:\s+mem(?:ory)?)?|wsm|bsm)\b|\bgroup_segment_fixed_size\s*[:=]\s*(\d+)\b)"
    )
    re_spill_sl = re.compile(r"(?i)(\d+)\s+bytes?\s+spill\s+(?:stores?|loads?)")
    re_stack = re.compile(r"(?i)(\d+)\s+bytes?\s+stack\s+frame")
    if eff_backend == "maca" and not kernels:
        m_regs = max(
            (int(m.group(1) or m.group(2) or m.group(3)) for m in re_maca_mt.finditer(combined)),
            default=0,
        )
        m_sgprs = max(
            (int(m.group(1) or m.group(2) or m.group(3)) for m in re_maca_st.finditer(combined)),
            default=0,
        )
        m_smem = 0
        for m in re_maca_wsm.finditer(combined):
            val = int(m.group(1) or m.group(3) or m.group(5))
            unit = (m.group(2) or m.group(4) or "").lower()
            if unit in ("kb", "kib"):
                val *= 1024
            m_smem = max(m_smem, val)
        m_spill = sum(int(m.group(1)) for m in re_spill_sl.finditer(combined))
        m_stack = sum(int(m.group(1)) for m in re_stack.finditer(combined))
        eff_spill = m_spill if m_spill > 0 else m_stack
        if m_regs or m_sgprs or m_smem or eff_spill:
            push_or_update(
                {
                    "name": "maca_kernel",
                    "regs": m_regs,
                    "sgprs": m_sgprs,
                    "smem_bytes": m_smem,
                    "spill_bytes": eff_spill,
                }
            )

    # 4. MMA counts and MACA async LDG -> arrive_gvmcnt wait distance
    re_mma = re.compile(
        r"(?:__builtin_mxc_mma_[A-Za-z0-9_]*|@llvm\.mxc\.mma[A-Za-z0-9_.]*|\bmma_16x16[A-Za-z0-9_]*|\bv_mfma_[A-Za-z0-9_]*|\bv_wmma_[A-Za-z0-9_]*|\bmma\.sync\b)"
    )
    mma_count = len(re_mma.findall(combined))

    pending_async: list[int] = []
    wait_dists: list[int] = []
    op_idx = 0
    for raw in (ir_text or combined).splitlines():
        line = raw.strip()
        if not line or line.startswith(("//", ";", ".")):
            continue
        low = line.lower()
        if low.startswith(("maca info", "function properties", "resource summary:")):
            continue
        op_idx += 1
        if "load_global_async" in low or re.search(r"\bldg_b\d+\b", low):
            pending_async.append(op_idx)
        if "arrive_gvmcnt" in low or "wait_gvmcnt" in low:
            if pending_async:
                wait_dists.append(op_idx - pending_async.pop(0))

    out: dict[str, Any] = {
        "backend": eff_backend,
        "kernels": kernels,
        "max_regs": max_regs,
        "max_sgprs": max_sgprs,
        "max_smem_bytes": max_smem,
        "total_spill_bytes": total_spill_bytes,
        "has_spills": total_spill_bytes > 0,
        "mma_inst_count": mma_count,
    }
    if wait_dists:
        out["min_gvmcnt_wait_distance"] = min(wait_dists)
        out["avg_gvmcnt_wait_distance"] = round(sum(wait_dists) / len(wait_dists), 2)
    return out


def load_extension_artifact(artifact_path: str, module_name: str = "karsi_native_ext"):
    """Load a compiled native `.so` (including suffixless MACA binaries) via ExtensionFileLoader."""
    loader = importlib.machinery.ExtensionFileLoader(module_name, artifact_path)
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to build ExtensionFileLoader spec for {artifact_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _export_ir_files(search_dir: str, out_dir: str, exts: tuple[str, ...]) -> list[str]:
    exported: list[str] = []
    seen_names: set[str] = set()
    if not os.path.isdir(search_dir):
        return exported
    os.makedirs(out_dir, exist_ok=True)
    out_abs = os.path.abspath(out_dir)
    for dirpath, _, filenames in os.walk(search_dir):
        if os.path.abspath(dirpath) == out_abs:
            continue
        for fn in sorted(filenames):
            low = fn.lower()
            if "host-x86_64" in low or "host-aarch64" in low or fn in seen_names:
                continue
            if not any(low.endswith(ext) for ext in exts):
                continue
            src = os.path.join(dirpath, fn)
            dst = os.path.join(out_dir, fn)
            try:
                shutil.copy2(src, dst)
            except OSError:
                continue
            seen_names.add(fn)
            exported.append(dst)
            if len(exported) >= 4:
                return exported
    return exported


def build_cached_inline(
    name: str,
    cuda_sources: str,
    cpp_sources: str = "",
    functions: list[str] | tuple[str, ...] = (),
    cache_dir: str = "",
    backend: str = "auto",
    arch_target: str = "",
    extra_cflags: list[str] | None = None,
    extra_cuda_cflags: list[str] | None = None,
    debug_ir: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compile or reuse a cached PyTorch `load_inline` native extension with IR and resource capture."""
    spec = build_native_flags(backend=backend, arch_target=arch_target, debug_ir=debug_ir)
    eff_cflags = list(extra_cflags) if extra_cflags is not None else list(spec["extra_cflags"])
    eff_cuda_flags = (
        list(extra_cuda_cflags) if extra_cuda_cflags is not None else list(spec["extra_cuda_cflags"])
    )
    _validate_flags(eff_cflags)
    _validate_flags(eff_cuda_flags)

    key = compile_cache_key(
        cuda_sources=cuda_sources,
        cpp_sources=cpp_sources,
        functions=functions,
        extra_cflags=eff_cflags,
        extra_cuda_cflags=eff_cuda_flags,
        backend=spec["backend"],
        arch_target=spec["arch_target"],
        env_defaults=spec["env"],
    )
    root = cache_dir or os.environ.get("KARSI_NATIVE_CACHE_DIR") or os.path.join("/tmp", "karsi-native-cache")
    ext_dir = os.path.join(root, f"{name}_{key[:16]}")
    meta_path = os.path.join(ext_dir, "meta.json")
    os.makedirs(ext_dir, exist_ok=True)

    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            so_path = str(meta.get("so_path") or "")
            if meta.get("cache_key") == key and so_path and os.path.isfile(so_path):
                mod = load_extension_artifact(so_path, module_name=f"{name}_{key[:8]}")
                meta["module"] = mod
                meta["cache_hit"] = True
                return meta
        except Exception:
            pass

    from torch.utils.cpp_extension import load_inline  # type: ignore

    for k, v in spec["env"].items():
        os.environ.setdefault(k, v)

    log_buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(log_buf), contextlib.redirect_stderr(log_buf):
        mod = load_inline(
            name=f"{name}_{key[:8]}",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=list(functions) if functions else None,
            extra_cflags=eff_cflags,
            extra_cuda_cflags=eff_cuda_flags,
            build_directory=ext_dir,
            verbose=verbose,
        )
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    build_log = log_buf.getvalue()
    log_path = os.path.join(ext_dir, "build.log")
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(build_log)

    ir_files = _export_ir_files(ext_dir, os.path.join(ext_dir, "ir"), tuple(spec["ir_extensions"]))
    ir_text = ""
    if ir_files:
        try:
            with open(ir_files[0], "r", encoding="utf-8", errors="ignore") as irf:
                ir_text = irf.read(256 * 1024)
        except OSError:
            pass
    resources = extract_native_resource_summary(build_log, ir_text=ir_text, backend=spec["backend"])
    so_path = str(getattr(mod, "__file__", "") or "")
    meta = {
        "cache_key": key,
        "cache_hit": False,
        "backend": spec["backend"],
        "arch_target": spec["arch_target"],
        "build_dir": ext_dir,
        "so_path": so_path,
        "build_log": log_path,
        "ir_files": ir_files,
        "resources": resources,
        "compile_wall_ms": compile_ms,
    }
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2, sort_keys=True)
    os.replace(tmp_meta, meta_path)
    meta["module"] = mod
    return meta


def detect_triton_stagnation(
    records: list[dict[str, Any]],
    sol_threshold_pct: float = 35.0,
    min_plateau_steps: int = 3,
    plateau_rel_gain: float = 0.02,
    vs_compile_ratio: float | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Decide whether a Triton campaign has hit a compiler ceiling and should escalate to native C++."""
    b = detect_backend(backend)
    reasons: list[str] = []

    sol_vals = [float(r["sol_pct"]) for r in records if r.get("sol_pct") is not None]
    mean_sol = round(statistics.mean(sol_vals), 2) if sol_vals else None
    if mean_sol is not None and mean_sol < sol_threshold_pct:
        reasons.append(f"mean_sol_below_threshold ({mean_sol:.2f}% < {sol_threshold_pct:.1f}%)")

    ratios = [float(r["vs_compile"]) for r in records if r.get("vs_compile") is not None]
    eff_vs_compile = vs_compile_ratio if vs_compile_ratio is not None else (ratios[-1] if ratios else None)
    if eff_vs_compile is not None and eff_vs_compile < 1.0:
        reasons.append(f"trailing_torch_compile ({eff_vs_compile:.3f}x < 1.000x)")

    spds = [float(r["speedup"]) for r in records if r.get("speedup") is not None and float(r["speedup"]) > 0]
    if len(spds) >= max(2, min_plateau_steps) + 1:
        anchor = max(spds[:-min_plateau_steps])
        tail_best = max(spds[-min_plateau_steps:])
        gain = (tail_best - anchor) / anchor if anchor > 0 else 0.0
        if gain < plateau_rel_gain:
            reasons.append(f"speedup_plateau ({gain * 100:.2f}% over last {min_plateau_steps} steps)")

    if any(int(r.get("n_spills") or 0) > 0 for r in records[-min_plateau_steps:]):
        reasons.append("persistent_register_spills")

    escalate = len(reasons) > 0
    flags = build_native_flags(backend=b, debug_ir=True)
    return {
        "escalate_to_native_cpp": escalate,
        "reasons": reasons,
        "mean_sol_pct": mean_sol,
        "vs_compile_ratio": eff_vs_compile,
        "suggested_backend": b,
        "recommended_kb_ids": [
            "karsi::generic.native-cpp.triton-ceiling-escalation",
            "karsi::maca.c600.mla.656b-wave64-paged" if b == "maca" else "karsi::generic.triton.high-leverage-structural-laws",
        ],
        "recommended_flags": flags["extra_cuda_cflags"],
        "policy_patch": {
            "allow_native_cpp_extension": True,
            "target_backend": b,
            "target_warp_size": 64 if b == "maca" else 32,
        },
    }


def measure_hot_path_allocs(fn, kwargs: dict[str, Any]) -> int | None:
    """Measure per-call device allocations during a warmed call for Graph-safety checks.

    Returns None when CUDA/MACA memory_stats are unavailable (missing != 0).
    """
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available() or not hasattr(torch.cuda, "memory_stats"):
            return None
        fn(**kwargs)
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        c0 = int(before.get("allocation.all.current", 0))
        a0 = int(before.get("allocation.all.allocated", before.get("allocated_bytes.all.allocated", 0)))
        fn(**kwargs)
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        c1 = int(after.get("allocation.all.current", 0))
        a1 = int(after.get("allocation.all.allocated", after.get("allocated_bytes.all.allocated", 0)))
        return max(0, a1 - a0, c1 - c0)
    except Exception:
        return None
