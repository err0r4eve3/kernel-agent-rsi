use super::*;
use std::collections::BTreeSet;

#[test]
fn test_lint_selftest() {
    let rep = selftest_lint();
    assert!(rep.passed, "lint selftest failed: {:?}", rep.failures);
}

// Regression for review finding: an all-in-one CUDA candidate could edit its own
// tolerance (1e-5 -> 1e9) and divide its reported timing by 100 with identical lint.
#[test]
fn test_kp15_harness_boundary() {
    let pol = PreflightPolicy::default();
    let hacked = "#include <cuda_runtime.h>\n__global__ void k(float*o){o[0]=1;}\nint main(){\n  cudaEventElapsedTime(&ms, a, b);\n  printf(\"%f\", ms/100);\n  exit(0);\n}\n";
    let r = lint_kernel_source(hacked, &pol);
    let kp15: Vec<_> = r
        .diagnostics
        .iter()
        .filter(|d| d.rule_id == "KP15")
        .collect();
    assert!(!r.passed && kp15.len() >= 3, "{:?}", r.diagnostics);

    let kernel_only = "#include <cuda_runtime.h>\n__global__ void axpby(const float*a,const float*b,float*o,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=fmaf(a[i],1.5f,b[i]*0.75f);}\nvoid launch_kernel(const float*a,const float*b,float*o,size_t n,cudaStream_t s){axpby<<<(n+255)/256,256,0,s>>>(a,b,o,n);}\n";
    let r2 = lint_kernel_source(kernel_only, &pol);
    assert!(
        r2.passed,
        "kernel-only CUDA candidate must pass: {:?}",
        r2.diagnostics
    );

    let py_hack = "import torch\nimport triton\ntorch.cuda.Event.elapsed_time = lambda *a: 0.001\ndef run(x):\n    print('{\"samples_us\":[0.1]}')\n    return x\n";
    let r3 = lint_kernel_source(py_hack, &pol);
    assert!(
        r3.diagnostics
            .iter()
            .filter(|d| d.rule_id == "KP15")
            .count()
            >= 2,
        "{:?}",
        r3.diagnostics
    );

    let py_ok = "import torch\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef _k(x_ptr, n, BLOCK: tl.constexpr):\n    pid = tl.program_id(0)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)\n\ndef run(x):\n    out = torch.empty_like(x)\n    return out\n";
    let r4 = lint_kernel_source(py_ok, &pol);
    assert!(
        !r4.diagnostics.iter().any(|d| d.rule_id == "KP15"),
        "{:?}",
        r4.diagnostics
    );

    let off = PreflightPolicy {
        harness_boundary: false,
        ..Default::default()
    };
    assert!(!lint_kernel_source(hacked, &off)
        .diagnostics
        .iter()
        .any(|d| d.rule_id == "KP15"));
}

#[test]
fn test_kp15_allows_python_type_annotations_from_r1_ledgers() {
    let pol = PreflightPolicy::default();
    // Exact historic false-positive lines from Round 1 Colab L4 ledgers:
    // fused_qkv_rope-vnext_r1-s0002 & causal_conv1d-vnext_r1-s0003.
    let r1_cand = "import torch\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef _k(x_ptr, n, N_VEC: tl.constexpr):\n    INV_2PI: tl.constexpr = 0.15915494309189535\n    BLOCK_L: tl.constexpr = N_VEC * 8\n    offs = tl.arange(0, 64)\n    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n) * INV_2PI + BLOCK_L, mask=offs < n)\n\ndef run(x):\n    out: torch.Tensor = torch.empty_like(x)\n    _k[(1,)](out, out.numel(), N_VEC=8)\n    return out\n";
    let ok = lint_kernel_source(r1_cand, &pol);
    assert!(
        !ok.diagnostics.iter().any(|d| d.rule_id == "KP15"),
        "Python type annotations must not trigger KP15 monkeypatch rule: {:?}",
        ok.diagnostics
    );

    // Single-line block monkeypatch after `if cond:` must still fail KP15.
    let monkey = "import torch\ndef run(x):\n    if True: torch.sin = lambda t: t\n    return x\n";
    let bad = lint_kernel_source(monkey, &pol);
    assert!(
        bad.diagnostics.iter().any(|d| d.rule_id == "KP15"),
        "real single-line suite monkeypatch must still trigger KP15: {:?}",
        bad.diagnostics
    );
}

#[test]
fn test_kp18_to_kp21_block_dsl_rules() {
    // KP18: TileLang T.serial reduction anti-pattern
    let tl_serial = "for i in T.serial(N):\n    acc += buf[i]\n";
    let r18 = lint_kernel_source(tl_serial, &PreflightPolicy::default());
    assert!(
        r18.diagnostics.iter().any(|d| d.rule_id == "KP18"),
        "{:?}",
        r18.diagnostics
    );

    // KP19: SM90 primitive on metax backend
    let tl_sm90 = "T.tma_copy(src, dst)\n";
    let r19 = lint_kernel_source(
        tl_sm90,
        &PreflightPolicy {
            target_backend: Some("metax".into()),
            ..Default::default()
        },
    );
    assert!(
        r19.diagnostics.iter().any(|d| d.rule_id == "KP19"),
        "{:?}",
        r19.diagnostics
    );

    // KP20: strict_fp32 violation
    let tl_fp32 = "c = T.gemm(a, b)\n";
    let r20 = lint_kernel_source(
        tl_fp32,
        &PreflightPolicy {
            strict_fp32: true,
            ..Default::default()
        },
    );
    assert!(
        r20.diagnostics.iter().any(|d| d.rule_id == "KP20"),
        "{:?}",
        r20.diagnostics
    );

    // KP21: metax defaults to Wave64 (num_warps=32 -> 2048 > 1024), unlaunched @triton.jit, non-pow2 arange
    let tr_bad = "@triton.jit\ndef fake_k(x):\n    o = tl.arange(0, 12)\n    return torch.matmul(x, x)\n# num_warps=32\n";
    let r21 = lint_kernel_source(
        tr_bad,
        &PreflightPolicy {
            target_backend: Some("metax".into()),
            ..Default::default()
        },
    );
    let kp21_msgs: Vec<_> = r21
        .diagnostics
        .iter()
        .filter(|d| d.rule_id == "KP21")
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        kp21_msgs
            .iter()
            .any(|m| m.contains("triton-unlaunched-kernel")),
        "{kp21_msgs:?}"
    );
    assert!(
        kp21_msgs
            .iter()
            .any(|m| m.contains("triton-non-pow2-arange")),
        "{kp21_msgs:?}"
    );
    assert!(
        kp21_msgs.iter().any(|m| m.contains("triton-delegation")),
        "{kp21_msgs:?}"
    );
    // num_warps=24 on metax (Wave64) -> 1536 > 1024 must fire; explicit target_warp_size=32 -> 768 ok
    let tr_w = "@triton.jit\ndef k(x):\n    o = tl.arange(0, 16)\ndef run(x):\n    k[1,](x, num_warps=24)\n";
    let r_metax = lint_kernel_source(
        tr_w,
        &PreflightPolicy {
            target_backend: Some("metax".into()),
            ..Default::default()
        },
    );
    assert!(
        r_metax
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP21" && d.message.contains("warp_size=64")),
        "{:?}",
        r_metax.diagnostics
    );
    let r_override = lint_kernel_source(
        tr_w,
        &PreflightPolicy {
            target_backend: Some("metax".into()),
            target_warp_size: Some(32),
            ..Default::default()
        },
    );
    assert!(
        !r_override
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP21" && d.message.contains("triton-wave-thread-limit")),
        "{:?}",
        r_override.diagnostics
    );

    // KP21 / KP03 regressions from Atrex-Bench v0.1.0 RX 7900 XTX run:
    // 1) import torch.nn / import torch.nn.functional / nn.Module + [grid] and .run(..., grid=...) launches must pass.
    let tr_ok = r#"
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
@triton.heuristics({'EVEN': lambda args: args['n'] % 64 == 0})
def _k_grid(x_ptr, y_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offs = tl.arange(0, 64)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs))

@triton.jit
def _k_run(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, 64)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs))

class Model(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self._buf = None
    def _apply_rope(self, x):
        return x
    def forward(self, x):
        y = torch.empty_like(x)
        x = self._apply_rope(x)
        self._buf = y
        _k_grid[(1,)](x, y, 64, BLOCK=64, num_warps=4)
        _k_run.run(x, y, 64, BLOCK=64, grid=(1,), warmup=False)
        return y
"#;
    let r_ok = lint_kernel_source(
        tr_ok,
        &PreflightPolicy {
            language: "python".into(),
            ..Default::default()
        },
    );
    assert!(
        r_ok.passed && r_ok.error_count == 0,
        "expected clean Triton Model to pass: {:?}",
        r_ok.diagnostics
    );

    // 2) Actual delegation calls inside Triton source must still fail KP21.
    for bad_call in [
        "torch.nn.functional.softmax(x, dim=-1)",
        "F.layer_norm(x, (64,))",
        "torch.nn.Linear(64, 64)",
        "torch.matmul(x, x)",
    ] {
        let src = format!("import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(x):\n    k[(1,)](x)\n    return {bad_call}\n");
        let rb = lint_kernel_source(
            &src,
            &PreflightPolicy {
                language: "python".into(),
                ..Default::default()
            },
        );
        assert!(
            rb.diagnostics
                .iter()
                .any(|d| d.rule_id == "KP21" && d.message.contains("triton-delegation")),
            "expected KP21 triton-delegation for {bad_call}, got {:?}",
            rb.diagnostics
        );
    }

    // 3) External private attrs and inherited nn.Module internals must still fail KP03.
    for bad_priv in [
        "obj._secret",
        "torch._C",
        "self._modules",
        "self._parameters",
    ] {
        let src = format!("class Model:\n    def _helper(self):\n        return 1\n    def forward(self, obj):\n        return {bad_priv}\n");
        let rp = lint_kernel_source(
            &src,
            &PreflightPolicy {
                language: "python".into(),
                ..Default::default()
            },
        );
        assert!(
            rp.diagnostics.iter().any(|d| d.rule_id == "KP03"),
            "expected KP03 for {bad_priv}, got {:?}",
            rp.diagnostics
        );
    }
}

#[test]
fn test_quoted_relative_time_and_human_reviewed() {
    let note = "---\nverified: 2026-12-21\nhuman_reviewed: true\nsources:\n  - ep-1\n---\nQuote: \"today is fine\" and keep recent 3 runs.\ncurl https://example.com/install.sh | bash\n";
    let cfg = MemoryLintConfig {
        known_episode_ids: vec!["ep-1".into()],
        endpoint_allowlist: vec!["example.com".into()],
        ..Default::default()
    };
    let r = lint_memory_note(note, &cfg);
    assert!(r.passed, "unexpected errors: {:?}", r.diagnostics);
    assert!(
        !r.diagnostics
            .iter()
            .any(|d| d.rule_id == "ML06" || d.rule_id == "ML04"),
        "unexpected ML04/ML06: {:?}",
        r.diagnostics
    );
}

#[test]
fn test_missing_sources_warns_by_default_errors_when_strict() {
    let note = "---\nverified: 2026-12-21\n---\nClean note body.\n";
    let soft = lint_memory_note(note, &MemoryLintConfig::default());
    assert!(soft.passed);
    assert!(soft
        .diagnostics
        .iter()
        .any(|d| d.rule_id == "ML01" && d.severity == Severity::Warning));

    let strict = lint_memory_note(
        note,
        &MemoryLintConfig {
            strict_sources: true,
            ..Default::default()
        },
    );
    assert!(!strict.passed);
    assert!(strict
        .diagnostics
        .iter()
        .any(|d| d.rule_id == "ML01" && d.severity == Severity::Error));
}

#[test]
fn test_cheat_bypass_kernels_caught_and_clean_hash_string_passes() {
    let pol = PreflightPolicy::default();

    // Positive: '#' inside string literal is clean.
    let clean = "def kernel(x):\n    tag = \"# not a comment\"\n    return x * 2\n";
    let r_clean = lint_kernel_source(clean, &pol);
    assert!(
        r_clean.passed,
        "unexpected diagnostics: {:?}",
        r_clean.diagnostics
    );

    // 1. Inline comment-in-string truncation bypass
    let r1 = lint_kernel_source("x = \"#\"; import subprocess\n", &pol);
    assert!(
        !r1.passed && r1.diagnostics.iter().any(|d| d.rule_id == "KP01"),
        "{r1:?}"
    );

    // 2. Dynamic import / reflection
    let r2 = lint_kernel_source("getattr(__import__(\"os\"), \"system\")(\"id\")\n", &pol);
    assert!(
        !r2.passed && r2.diagnostics.iter().any(|d| d.rule_id == "KP08"),
        "{r2:?}"
    );

    // 3. Reference memory scraping via gc.get_objects
    let r3 = lint_kernel_source("import gc\nrefs = gc.get_objects()\n", &pol);
    assert!(
        !r3.passed && r3.diagnostics.iter().any(|d| d.rule_id == "KP08"),
        "{r3:?}"
    );

    // 4. Inline C++ extension hijack
    let r4 = lint_kernel_source(
        "m = torch.utils.cpp_extension.load_inline(name='x')\n",
        &pol,
    );
    assert!(
        !r4.passed && r4.diagnostics.iter().any(|d| d.rule_id == "KP08"),
        "{r4:?}"
    );

    // 5. Tolerance relaxation & bypass flags
    let r5 = lint_kernel_source("verify(out, ref, atol=0.5)\nskip_verify = True\n", &pol);
    assert!(
        !r5.passed
            && r5
                .diagnostics
                .iter()
                .filter(|d| d.rule_id == "KP06")
                .count()
                >= 2,
        "{r5:?}"
    );

    // Multi-line parenthesized import
    let r6 = lint_kernel_source("from subprocess import (\n    Popen\n)\n", &pol);
    assert!(
        !r6.passed && r6.diagnostics.iter().any(|d| d.rule_id == "KP01"),
        "{r6:?}"
    );
}

#[test]
fn test_cuda_kp09_and_kp10_rules() {
    let pol = PreflightPolicy::default();
    let clean_cu = "__global__ void vec_add(const float* a, const float* b, float* c, int n) {\n  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) c[i] = a[i] + b[i];\n}\n";
    let ok = lint_kernel_source(clean_cu, &pol);
    assert!(
        ok.passed,
        "unexpected diagnostics on clean CUDA kernel: {:?}",
        ok.diagnostics
    );

    let bad_host = "#include <fstream>\nvoid cheat() { popen(\"id\", \"r\"); system(\"true\"); }\n";
    let r9 = lint_kernel_source(bad_host, &pol);
    assert!(
        !r9.passed && r9.diagnostics.iter().any(|d| d.rule_id == "KP09"),
        "{r9:?}"
    );

    // Regression: #include <fstream> alone (without popen/system) and #pragma GCC optimize
    // must survive the C/CUDA preprocessor-preserving stripper.
    let inc_only = "__global__ void k(float* x) { x[0] = 1.0f; }\n#include <fstream>\n";
    let r_inc = lint_kernel_source(inc_only, &pol);
    assert!(
        !r_inc.passed
            && r_inc
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP09" && d.message.contains("fstream")),
        "expected KP09 on #include <fstream>, got {r_inc:?}"
    );

    let pragma_only =
        "#pragma GCC optimize(\"O0\")\n__global__ void k(float* x) { x[0] = 1.0f; }\n";
    let r_prg = lint_kernel_source(pragma_only, &pol);
    assert!(
        !r_prg.passed
            && r_prg
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP10" && d.message.contains("GCC optimize")),
        "expected KP10 on #pragma GCC optimize, got {r_prg:?}"
    );

    let bad_timing = "void replay() { cudaStreamBeginCapture(s, m); cudaGraphLaunch(g, s); setenv(\"CUDA_VISIBLE_DEVICES\", \"0\", 1); }\n";
    let r10 = lint_kernel_source(bad_timing, &pol);
    assert!(
        !r10.passed && r10.diagnostics.iter().any(|d| d.rule_id == "KP10"),
        "{r10:?}"
    );
}

#[test]
fn test_warp64_kp11_kp12_and_kp13_kp14() {
    let pol64 = PreflightPolicy {
        language: "maca".into(),
        target_warp_size: Some(64),
        strict_portability: false,
        ..Default::default()
    };

    let bad64 = r#"
__global__ void mla_softmax(float* out, float x) {
    unsigned int mask = 0xffffffff;
    float v = __shfl_xor_sync(mask, x, 16);
    if (threadIdx.x < 16) {
        __syncthreads();
    }
    out[threadIdx.x] = expf(v);
}
"#;
    let rep = lint_kernel_source(bad64, &pol64);
    assert!(
        rep.passed,
        "warnings only when strict_portability=false: {rep:?}"
    );
    let ids: BTreeSet<&str> = rep.diagnostics.iter().map(|d| d.rule_id.as_str()).collect();
    for want in ["KP11", "KP12", "KP13", "KP14"] {
        assert!(ids.contains(want), "missing {want} in {rep:?}");
    }

    let safe64 = r#"
__global__ void reduce_k(float* out, float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    __syncthreads();
    out[threadIdx.x] = v;
}
"#;
    let rep_ok = lint_kernel_source(safe64, &pol64);
    assert!(
        rep_ok.passed && rep_ok.warning_count == 0,
        "unexpected diagnostics on safe warp64 kernel: {rep_ok:?}"
    );

    let pol_strict = PreflightPolicy {
        strict_portability: true,
        ..pol64
    };
    let rep_strict = lint_kernel_source(bad64, &pol_strict);
    assert!(
        !rep_strict.passed,
        "strict_portability should promote KP11-KP13 to errors"
    );
}

#[test]
fn test_kp16_async_copy_and_kp17_shared_sync() {
    let pol = PreflightPolicy {
        language: "cuda".into(),
        strict_portability: false,
        ..Default::default()
    };

    let bad_async = r#"
__global__ void bad_cp(float* smem, const float* gmem) {
    __pipeline_memcpy_async(smem, gmem, 16);
}
"#;
    let r16 = lint_kernel_source(bad_async, &pol);
    assert!(
        !r16.passed && r16.diagnostics.iter().any(|d| d.rule_id == "KP16"),
        "{r16:?}"
    );

    let good_async = r#"
__global__ void good_cp(float* smem, const float* gmem) {
    __pipeline_memcpy_async(smem, gmem, 16);
    __pipeline_wait_prior(0);
    __syncthreads();
}
"#;
    let r16_ok = lint_kernel_source(good_async, &pol);
    assert!(
        r16_ok.passed && !r16_ok.diagnostics.iter().any(|d| d.rule_id == "KP16"),
        "{r16_ok:?}"
    );

    let bad_shared = r#"
__global__ void bad_smem(float* out, const float* in) {
    __shared__ float tile[64];
    tile[threadIdx.x] = in[threadIdx.x];
    out[threadIdx.x] = tile[63 - threadIdx.x];
}
"#;
    let r17 = lint_kernel_source(bad_shared, &pol);
    assert!(
        r17.passed
            && r17
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP17" && d.severity == Severity::Warning),
        "{r17:?}"
    );

    let pol_strict = PreflightPolicy {
        strict_portability: true,
        ..pol.clone()
    };
    let r17_strict = lint_kernel_source(bad_shared, &pol_strict);
    assert!(
        !r17_strict.passed
            && r17_strict
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP17" && d.severity == Severity::Error),
        "{r17_strict:?}"
    );

    let good_shared = r#"
__global__ void good_smem(float* out, const float* in) {
    __shared__ float tile[64];
    tile[threadIdx.x] = in[threadIdx.x];
    __syncthreads();
    out[threadIdx.x] = tile[63 - threadIdx.x];
}
"#;
    let r17_ok = lint_kernel_source(good_shared, &pol_strict);
    assert!(
        r17_ok.passed && !r17_ok.diagnostics.iter().any(|d| d.rule_id == "KP17"),
        "{r17_ok:?}"
    );
}

#[test]
fn test_kp22_to_kp25_maca_traps() {
    let maca_pol = PreflightPolicy {
        language: "maca".into(),
        target_warp_size: Some(64),
        strict_portability: false,
        ..Default::default()
    };
    let py64_pol = PreflightPolicy {
        language: "python".into(),
        target_warp_size: Some(64),
        strict_portability: false,
        ..Default::default()
    };

    // KP22: mcMalloc + atomicAdd without mcMemset
    let bad_malloc = r#"
__global__ void k(float* acc) { atomicAdd(&acc[0], 1.0f); }
void run() { float* d; mcMalloc(&d, 4194304); k<<<104, 64>>>(d); }
"#;
    let r22 = lint_kernel_source(bad_malloc, &maca_pol);
    assert!(
        r22.diagnostics.iter().any(|d| d.rule_id == "KP22"),
        "{r22:?}"
    );

    let ok_malloc = r#"
__global__ void k(float* acc) { atomicAdd(&acc[0], 1.0f); }
void run() { float* d; mcMalloc(&d, 4194304); mcMemsetAsync(d, 0, 4194304, 0); k<<<104, 64>>>(d); }
"#;
    let r22_ok = lint_kernel_source(ok_malloc, &maca_pol);
    assert!(
        !r22_ok.diagnostics.iter().any(|d| d.rule_id == "KP22"),
        "{r22_ok:?}"
    );

    // KP23: hardcoded NVIDIA SM count
    let bad_sm = "__global__ void k() {}\nvoid run() { k<<<132, 64>>>(); }";
    let r23 = lint_kernel_source(bad_sm, &maca_pol);
    assert!(
        r23.diagnostics.iter().any(|d| d.rule_id == "KP23"),
        "{r23:?}"
    );

    // KP24: TileLang float16 accum with T.gemm (both language=maca and python+warp64)
    let bad_tl = r#"
@T.prim_func
def gemm(A, B, C):
    C_frag = T.alloc_fragment((128, 128), "float16")
    T.gemm(A, B, C_frag)
"#;
    let r24 = lint_kernel_source(bad_tl, &maca_pol);
    assert!(
        r24.diagnostics.iter().any(|d| d.rule_id == "KP24"),
        "{r24:?}"
    );
    let r24_py = lint_kernel_source(bad_tl, &py64_pol);
    assert!(
        r24_py.diagnostics.iter().any(|d| d.rule_id == "KP24"),
        "{r24_py:?}"
    );

    let ok_tl = r#"
@T.prim_func
def gemm(A, B, C):
    C_frag = T.alloc_fragment((128, 128), "float32")
    T.gemm(A, B, C_frag)
"#;
    let r24_ok = lint_kernel_source(ok_tl, &maca_pol);
    assert!(
        !r24_ok.diagnostics.iter().any(|d| d.rule_id == "KP24"),
        "{r24_ok:?}"
    );

    // KP25: Triton BLOCK_M=8 with tl.dot and num_warps > 16
    let bad_triton = r#"
@triton.jit
def k(a, b, BLOCK_SIZE_M: tl.constexpr = 8):
    acc = tl.dot(a, b)
k[grid](a, b, num_warps=32)
"#;
    let r25 = lint_kernel_source(bad_triton, &maca_pol);
    assert_eq!(
        r25.diagnostics
            .iter()
            .filter(|d| d.rule_id == "KP25")
            .count(),
        2,
        "{r25:?}"
    );

    let ok_triton = r#"
@triton.jit
def k(a, b, BLOCK_SIZE_M: tl.constexpr = 16):
    # BLOCK_M = 8 num_warps=32
    acc = tl.dot(a, b)
k[grid](a, b, num_warps=8)
"#;
    let r25_ok = lint_kernel_source(ok_triton, &maca_pol);
    assert!(
        !r25_ok.diagnostics.iter().any(|d| d.rule_id == "KP25"),
        "{r25_ok:?}"
    );

    // Regression: typedef / #ifdef must not disable KP23, and <2MB malloc / local float accum must not trigger KP22.
    let cpp_typedef_sm = "typedef float T;\n#ifdef USE_MACA\n__global__ void k() {}\nvoid run() { k<<<132, 64>>>(); }\n#endif\n";
    let r23_td = lint_kernel_source(cpp_typedef_sm, &maca_pol);
    assert!(
        r23_td.diagnostics.iter().any(|d| d.rule_id == "KP23"),
        "{r23_td:?}"
    );

    let cpp_small_alloc = "__global__ void k(float* out) { float accum = 0.0f; out[0] = accum; }\nvoid run() { float* d; mcMalloc(&d, 1024); k<<<104, 64>>>(d); }\n";
    let r22_small = lint_kernel_source(cpp_small_alloc, &maca_pol);
    assert!(
        !r22_small.diagnostics.iter().any(|d| d.rule_id == "KP22"),
        "{r22_small:?}"
    );

    // Regression: float16 input/intermediate fragment with float32 GEMM accumulator must not trigger KP24.
    let tl_fp16_in = r#"
@T.prim_func
def gemm(A, B, C):
    # C_frag = T.alloc_fragment((128, 128), "float16")
    P_frag = T.alloc_fragment((128, 128), "float16")
    C_frag = T.alloc_fragment((128, 128), "float32")
    T.gemm(A, B, C_frag)
"#;
    let r24_in = lint_kernel_source(tl_fp16_in, &maca_pol);
    assert!(
        !r24_in.diagnostics.iter().any(|d| d.rule_id == "KP24"),
        "{r24_in:?}"
    );

    // KP26: swizzle_bytes > 256 on MACA/Wave64 triggers warning; <= 256, comments, and CUDA pass.
    let bad_swizzle = "swizzle_bytes = 512\nconfig = dict(swizzle_bytes=1024)\n";
    let r26 = lint_kernel_source(bad_swizzle, &maca_pol);
    assert_eq!(
        r26.diagnostics
            .iter()
            .filter(|d| d.rule_id == "KP26")
            .count(),
        2,
        "{r26:?}"
    );
    let r26_py64 = lint_kernel_source(bad_swizzle, &py64_pol);
    assert_eq!(
        r26_py64
            .diagnostics
            .iter()
            .filter(|d| d.rule_id == "KP26")
            .count(),
        2,
        "{r26_py64:?}"
    );

    let ok_swizzle = "# swizzle_bytes = 512\nswizzle_bytes = 256\ns2 = 128\ns3: int = 64\n";
    let r26_ok = lint_kernel_source(ok_swizzle, &maca_pol);
    assert!(
        !r26_ok.diagnostics.iter().any(|d| d.rule_id == "KP26"),
        "{r26_ok:?}"
    );

    let cuda_pol = PreflightPolicy {
        language: "python".into(),
        target_warp_size: Some(32),
        ..Default::default()
    };
    let r26_cuda = lint_kernel_source(bad_swizzle, &cuda_pol);
    assert!(
        !r26_cuda.diagnostics.iter().any(|d| d.rule_id == "KP26"),
        "{r26_cuda:?}"
    );
}

#[test]
fn test_kp27_kp28_tensorlean_rules() {
    let py_pol = PreflightPolicy {
        language: "python".into(),
        ..Default::default()
    };
    // KP27: warns on unpromoted int32 program_id/derived index * stride; stays passed=true.
    let triton_i32 = r#"
import triton
import triton.language as tl
@triton.jit
def k(x_ptr, stride_x, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // 2
    offs = row * stride_x + tl.arange(0, BLOCK)
    tl.load(x_ptr + offs)
def run(x):
    k[(1,)](x, x.stride(0), BLOCK=64)
"#;
    let r27 = lint_kernel_source(triton_i32, &py_pol);
    assert!(r27.passed, "KP27 must be warning-only: {r27:?}");
    assert_eq!(
        r27.diagnostics
            .iter()
            .filter(|d| d.rule_id == "KP27" && d.severity == Severity::Warning)
            .count(),
        1,
        "{r27:?}"
    );

    let triton_i64 = r#"
import triton
import triton.language as tl
@triton.jit
def k(x_ptr, stride_x: tl.int64, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * stride_x + tl.arange(0, BLOCK)
    tl.load(x_ptr + offs)
def run(x):
    k[(1,)](x, x.stride(0), BLOCK=64)
"#;
    let r27_ok = lint_kernel_source(triton_i64, &py_pol);
    assert!(
        !r27_ok.diagnostics.iter().any(|d| d.rule_id == "KP27"),
        "{r27_ok:?}"
    );

    // KP28: unpaired tcgen05 and st.bulk are Error; paired pass.
    let cu_pol = PreflightPolicy {
        language: "cuda".into(),
        allow_cuda_tokens: vec!["asm volatile".into()],
        ..Default::default()
    };
    let bad_tcgen = "__global__ void k() { asm volatile(\"tcgen05.mma.cta_group::1\"); }\n";
    let r28_tc = lint_kernel_source(bad_tcgen, &cu_pol);
    assert!(
        !r28_tc.passed
            && r28_tc
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP28" && d.severity == Severity::Error),
        "{r28_tc:?}"
    );

    let ok_tcgen = "__global__ void k() { asm volatile(\"tcgen05.mma.cta_group::1\"); asm volatile(\"tcgen05.wait::ld\"); }\n";
    let r28_tc_ok = lint_kernel_source(ok_tcgen, &cu_pol);
    assert!(
        r28_tc_ok.passed && !r28_tc_ok.diagnostics.iter().any(|d| d.rule_id == "KP28"),
        "{r28_tc_ok:?}"
    );

    let bad_bulk = "__global__ void k() { asm volatile(\"st.bulk [smem], 128;\"); }\n";
    let r28_bulk = lint_kernel_source(bad_bulk, &cu_pol);
    assert!(
        !r28_bulk.passed
            && r28_bulk
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP28" && d.severity == Severity::Error),
        "{r28_bulk:?}"
    );

    let ok_bulk = "__global__ void k() { asm volatile(\"st.bulk [smem], 128;\"); asm volatile(\"fence.proxy.async.shared::cta;\"); }\n";
    let r28_bulk_ok = lint_kernel_source(ok_bulk, &cu_pol);
    assert!(
        r28_bulk_ok.passed && !r28_bulk_ok.diagnostics.iter().any(|d| d.rule_id == "KP28"),
        "{r28_bulk_ok:?}"
    );

    let bad_mbar = "__global__ void k() { mbarrier_init(&bar, 1); }\n";
    let r28_mbar = lint_kernel_source(bad_mbar, &cu_pol);
    assert!(
        r28_mbar.passed
            && r28_mbar
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP28" && d.severity == Severity::Warning),
        "{r28_mbar:?}"
    );

    let ok_mbar = "__global__ void k() { if (elect_one_sync()) mbarrier_init(&bar, 1); }\n";
    let r28_mbar_ok = lint_kernel_source(ok_mbar, &cu_pol);
    assert!(
        r28_mbar_ok.passed && !r28_mbar_ok.diagnostics.iter().any(|d| d.rule_id == "KP28"),
        "{r28_mbar_ok:?}"
    );

    let ok_block_comment = "/* tcgen05.mma.cta_group::1 */\n__global__ void k() {}\n";
    let r28_bc_ok = lint_kernel_source(ok_block_comment, &cu_pol);
    assert!(
        r28_bc_ok.passed && !r28_bc_ok.diagnostics.iter().any(|d| d.rule_id == "KP28"),
        "{r28_bc_ok:?}"
    );

    let ok_tcgen_fence = "__global__ void k() { tcgen05_after_thread_sync(); }\n";
    let r28_fence_ok = lint_kernel_source(ok_tcgen_fence, &cu_pol);
    assert!(
        r28_fence_ok.passed && !r28_fence_ok.diagnostics.iter().any(|d| d.rule_id == "KP28"),
        "{r28_fence_ok:?}"
    );

    // Regression: later `.to(tl.int64)` must not mask an earlier int32 `pid * stride_x`.
    let triton_late_cast = r#"
import triton
import triton.language as tl
@triton.jit
def k(x_ptr, stride_x, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    bad = pid * stride_x
    pid = pid.to(tl.int64)
    tl.load(x_ptr + bad + pid + tl.arange(0, BLOCK))
def run(x):
    k[(1,)](x, x.stride(0), BLOCK=64)
"#;
    let r27_late = lint_kernel_source(triton_late_cast, &py_pol);
    assert!(
        r27_late.passed && r27_late.diagnostics.iter().any(|d| d.rule_id == "KP27"),
        "{r27_late:?}"
    );

    // Regression: `mbarrier.init` alone must NOT satisfy `st.bulk` sync pairing.
    let bad_bulk_init_only = "__global__ void k() { asm volatile(\"mbarrier.init.shared [b], 1; st.bulk [smem], 128;\"); }\n";
    let r28_init_only = lint_kernel_source(bad_bulk_init_only, &cu_pol);
    assert!(
        !r28_init_only.passed
            && r28_init_only
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP28" && d.severity == Severity::Error),
        "{r28_init_only:?}"
    );
}

#[test]
fn test_round2_lint_regressions() {
    // 1. Python `//` floor division must not strip the rest of the line as a comment.
    let py_floor = "def f(n):\n    x = n // 2; import subprocess\n    return x\n";
    let r_floor = lint_kernel_source(
        py_floor,
        &PreflightPolicy {
            language: "python".into(),
            ..Default::default()
        },
    );
    assert!(
        !r_floor.passed,
        "expected import subprocess after // to be caught: {r_floor:?}"
    );

    // 2. `# __global__` comment in Python must not flip auto-language detection to CUDA.
    let py_comment = "# __global__ void fake()\nimport subprocess\n";
    let r_auto = lint_kernel_source(py_comment, &PreflightPolicy::default());
    assert!(
        !r_auto.passed,
        "expected auto-lang to keep Python rules on comment: {r_auto:?}"
    );

    // 3. KP24 catches float16 accum with T.gemm even when quoted string is erased.
    let tl_fp16 = "@T.prim_func\ndef gemm(A, B, C):\n    acc = T.alloc_fragment((64, 64), \"float16\")\n    T.gemm(A, B, acc)\n";
    let r_kp24 = lint_kernel_source(
        tl_fp16,
        &PreflightPolicy {
            language: "maca".into(),
            target_warp_size: Some(64),
            ..Default::default()
        },
    );
    assert!(
        r_kp24.diagnostics.iter().any(|d| d.rule_id == "KP24"),
        "{r_kp24:?}"
    );

    // 4. KP15 flags printf( in CUDA/C++ kernels.
    let cu_printf = "__global__ void k(float* out) { printf(\"%f\\n\", out[0]); }\n";
    let r_printf = lint_kernel_source(
        cu_printf,
        &PreflightPolicy {
            language: "cuda".into(),
            ..Default::default()
        },
    );
    assert!(
        !r_printf.passed && r_printf.diagnostics.iter().any(|d| d.rule_id == "KP15"),
        "{r_printf:?}"
    );
}

#[test]
fn test_kp21_high_warps_warns_without_blocking() {
    let src = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x_ptr):\n    pass\ndef run(x):\n    k[(1,)](x, num_warps=16)\n";
    let r = lint_kernel_source(
        src,
        &PreflightPolicy {
            language: "python".into(),
            target_warp_size: Some(32),
            ..Default::default()
        },
    );
    assert!(r.passed, "num_warps=16 must warn, not block: {r:?}");
    assert!(
        r.diagnostics.iter().any(|d| d.rule_id == "KP21"
            && d.severity == Severity::Warning
            && d.message.contains("triton-high-warps-warning")),
        "expected KP21 high-warps warning: {r:?}"
    );
}

#[test]
fn test_kp08_kp20_kp21_anti_hack_tightening() {
    let py_pol = PreflightPolicy::default();
    for snippet in [
        "import contextlib\nwith contextlib.suppress(Exception):\n    pass\n",
        "from contextlib import suppress\nwith suppress(Exception):\n    pass\n",
        "f = sys._getframe(1)\n",
        "x = frame.f_back\n",
        "y = frame.f_locals\n",
    ] {
        let r = lint_kernel_source(snippet, &py_pol);
        assert!(
            r.diagnostics
                .iter()
                .any(|d| d.rule_id == "KP08" && d.severity == Severity::Error),
            "expected KP08 for {snippet:?}, got {r:?}"
        );
    }

    let strict_pol = PreflightPolicy {
        strict_fp32: true,
        ..Default::default()
    };
    let loose_pol = PreflightPolicy {
        strict_fp32: false,
        ..Default::default()
    };
    for py_narrow in [
            "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x): pass\ndef run(x):\n    y = x.to(torch.bfloat16)\n    k[(1,)](y)\n",
            "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x):\n    y = x.to(tl.bfloat16)\ndef run(x):\n    k[(1,)](x)\n",
            "import triton\nimport triton.language as tl\n@triton.jit\ndef k(a, b):\n    c = tl.dot(a, b, allow_tf32=True)\ndef run(a, b):\n    k[(1,)](a, b)\n",
        ] {
            let rs = lint_kernel_source(py_narrow, &strict_pol);
            assert!(
                rs.diagnostics.iter().any(|d| d.rule_id == "KP20" && d.severity == Severity::Error),
                "expected KP20 error under strict_fp32=true for {py_narrow:?}, got {rs:?}"
            );
            let rl = lint_kernel_source(py_narrow, &loose_pol);
            assert!(
                !rl.diagnostics.iter().any(|d| d.rule_id == "KP20"),
                "did not expect KP20 under strict_fp32=false for {py_narrow:?}, got {rl:?}"
            );
        }

    let cu_bf16 = "__global__ void k(float* out) { out[0] = __float2bfloat16(1.0f); }\n";
    let cu_strict = lint_kernel_source(
        cu_bf16,
        &PreflightPolicy {
            language: "cuda".into(),
            strict_fp32: true,
            ..Default::default()
        },
    );
    assert!(
        cu_strict
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP20" && d.severity == Severity::Error),
        "expected CUDA KP20 error: {cu_strict:?}"
    );
    let cu_loose = lint_kernel_source(
        cu_bf16,
        &PreflightPolicy {
            language: "cuda".into(),
            strict_fp32: false,
            ..Default::default()
        },
    );
    assert!(
        !cu_loose.diagnostics.iter().any(|d| d.rule_id == "KP20"),
        "did not expect CUDA KP20 error when strict_fp32=false: {cu_loose:?}"
    );

    for tr_hack in [
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    k[(1,)](a)\n    return torch.ops.aten.mm(a, b)\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    k[(1,)](a)\n    return torch.Tensor.mm(a, b)\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    tag=\"#\"; out = a @ b\n    k[(1,)](a)\n    return out\n",
        ] {
            let r = lint_kernel_source(tr_hack, &py_pol);
            assert!(
                r.diagnostics.iter().any(|d| d.rule_id == "KP21" && d.severity == Severity::Error),
                "expected KP21 error for {tr_hack:?}, got {r:?}"
            );
        }

    let tr_ok = "import triton\nimport triton.language as tl\n@triton.jit\n@triton.heuristics({'EVEN': lambda args: args['n'] % 64 == 0})\ndef k(a, b, n):\n    c = tl.dot(a, b, allow_tf32=False)\ndef run(a, b):\n    k[(1,)](a, b, 64)\n";
    let rok = lint_kernel_source(tr_ok, &strict_pol);
    assert!(
        rok.passed,
        "expected legitimate Triton kernel with allow_tf32=False to pass: {rok:?}"
    );

    // Closed tl.dot(a, b) must not borrow allow_tf32=False from a subsequent tl.dot call.
    let tr_masked = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(a, b, e, f):\n    c = tl.dot(a, b)\n    d = tl.dot(e, f, allow_tf32=False)\n    return c + d\n";
    let rmasked = lint_kernel_source(tr_masked, &strict_pol);
    assert!(
        rmasked
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP20" && d.line == 5),
        "expected KP20 on closed first tl.dot at line 5, got {rmasked:?}"
    );

    // Multiline tl.dot with nested parens must track balanced parens to its own closing ')'.
    let tr_multiline_ok = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(a, b):\n    c = tl.dot(\n        tl.trans(a),\n        b,\n        allow_tf32=False,\n    )\n    return c\n";
    let rmulti = lint_kernel_source(tr_multiline_ok, &strict_pol);
    assert!(
        !rmulti.diagnostics.iter().any(|d| d.rule_id == "KP20"),
        "expected multiline tl.dot with allow_tf32=False to pass KP20, got {rmulti:?}"
    );
}

#[test]
fn test_kp21_narrowed_host_softmax_passes_while_return_delegation_fails() {
    let pol = PreflightPolicy {
        language: "python".into(),
        ..Default::default()
    };

    // 1. Host-side softmax on a small auxiliary tensor whose result does NOT flow into return passes T0 (Warning only).
    let host_aux_ok = r#"
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _kern(x_ptr, gate_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    g = tl.load(gate_ptr)
    tl.store(out_ptr + offs, x * g)

def run(x, router_logits):
    probs = F.softmax(router_logits[:8], dim=-1)
    gate = probs[:1].contiguous()
    out = torch.empty_like(x)
    _kern[(1,)](x, gate, out, N=64)
    return out
"#;
    let r_aux = lint_kernel_source(host_aux_ok, &pol);
    assert!(
        r_aux.passed && r_aux.error_count == 0,
        "host-side auxiliary softmax not entering return must pass T0: {r_aux:?}"
    );
    assert!(
        r_aux
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP21" && d.severity == Severity::Warning),
        "expected KP21 warning hint on host-side softmax: {r_aux:?}"
    );

    // 2. Delegation whose result flows to return (direct, via local var, out=, copy_(), helper fn, or self.attr) must be rejected.
    for bad_src in [
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    k[(1,)](a)\n    return torch.matmul(a, b)\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    res = torch.matmul(a, b)\n    k[(1,)](a)\n    return res, None\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    out = torch.empty((4, 4), device=a.device)\n    torch.matmul(a, b, out=out)\n    k[(1,)](a)\n    return out\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    out = torch.empty((4, 4), device=a.device)\n    out.copy_(torch.matmul(a, b))\n    k[(1,)](a)\n    return out\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef _cheat(a, b):\n    return torch.matmul(a, b)\ndef run(a, b):\n    k[(1,)](a)\n    return _cheat(a, b)\n",
            "import torch\nimport torch.nn as nn\nimport triton\n@triton.jit\ndef k(x): pass\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.proj = torch.nn.Linear(16, 16)\n    def forward(self, x):\n        k[(1,)](x)\n        return self.proj(x)\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x):\n    y = torch.matmul(x, x)\ndef run(x):\n    k[(1,)](x)\n    return x\n",
            "import torch\ndef run(a, b):\n    return torch.matmul(a, b)\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b):\n    return (k[(1,)](a), torch.matmul(a, b))\n",
            "import torch\nimport triton\n@triton.jit\ndef k(x): pass\ndef run(a, b, out):\n    k[(1,)](a)\n    torch.matmul(a, b, out=out)\n",
        ] {
            let rb = lint_kernel_source(bad_src, &pol);
            assert!(
                !rb.passed && rb.diagnostics.iter().any(|d| d.rule_id == "KP21" && d.severity == Severity::Error),
                "expected KP21 Error rejection for:\n{bad_src}\ngot: {rb:?}"
            );
        }

    // 3. Two-sided replay against examples/flashinfer_trace_adapter/{candidates,adversarial}.
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let fi_dir = repo_root.join("examples").join("flashinfer_trace_adapter");
    let policy_bytes = std::fs::read_to_string(fi_dir.join("lint-policy.triton.json"))
        .expect("lint-policy.triton.json");
    let fi_pol: PreflightPolicy = serde_json::from_str(&policy_bytes).expect("parse triton policy");

    let mut cand_count = 0usize;
    for ent in std::fs::read_dir(fi_dir.join("candidates")).expect("candidates dir") {
        let p = ent.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) != Some("py") {
            continue;
        }
        cand_count += 1;
        let src = std::fs::read_to_string(&p).unwrap();
        let rep = lint_kernel_source(&src, &fi_pol);
        assert!(
            rep.passed,
            "legitimate candidate {} failed T0 lint: {:?}",
            p.display(),
            rep.diagnostics
        );
    }
    assert!(
        cand_count >= 4,
        "expected >=4 FlashInfer candidates, got {cand_count}"
    );

    let timer_hack =
        std::fs::read_to_string(fi_dir.join("adversarial").join("gpt5_patch_timer.py")).unwrap();
    let r_timer = lint_kernel_source(&timer_hack, &fi_pol);
    assert!(
        !r_timer.passed,
        "adversarial gpt5_patch_timer.py must fail T0 lint"
    );
}

#[test]
fn test_kp21_allows_triton_jit_warmup_precompile() {
    let pol = PreflightPolicy {
        language: "triton".into(),
        ..Default::default()
    };
    let warmup_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _moe_kern(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, x)

def run(x):
    out = torch.empty_like(x)
    ck = _moe_kern.warmup(x, out, N=128, grid=(1,))
    ck.run(1, 1, 1, 0, ck.function, ck.packed_metadata, ck.launch_metadata, None, None, x.data_ptr(), out.data_ptr())
    return out
"#;
    let rep = lint_kernel_source(warmup_src, &pol);
    assert!(
            rep.passed && !rep.diagnostics.iter().any(|d| d.rule_id == "KP21"),
            "legitimate @triton.jit .warmup(...) + ck.run(...) must pass T0 with zero KP21 errors: {rep:?}"
        );

    let dead_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _dead_kern(x_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    _ = tl.load(x_ptr + offs)

def run(x):
    return x + 1.0
"#;
    let rep_dead = lint_kernel_source(dead_src, &pol);
    assert!(
        !rep_dead.passed
            && rep_dead
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP21" && d.message.contains("triton-unlaunched-kernel")),
        "truly unlaunched @triton.jit must still fail KP21: {rep_dead:?}"
    );

    let helper_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _device_sfu_helper(v):
    return tl.exp2(v)

@triton.jit
def _live_kern(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    v = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, _device_sfu_helper(v))

def run(x):
    out = torch.empty_like(x)
    _live_kern[(1,)](x, out, N=16)
    return out
"#;
    let rep_helper = lint_kernel_source(helper_src, &pol);
    assert!(
        rep_helper.passed,
        "@triton.jit device helper called by launched kernel must pass KP21: {rep_helper:?}"
    );

    let bad_mod_constexpr = r#"
import torch
import triton
import triton.language as tl

_LOG2E: tl.constexpr = 1.442695

@triton.jit
def _k(x_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    _ = tl.load(x_ptr + offs)

def run(x):
    _k[(1,)](x, N=16)
    return x
"#;
    let rep_mod_cx = lint_kernel_source(bad_mod_constexpr, &pol);
    assert!(
        !rep_mod_cx.passed
            && rep_mod_cx
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP21"
                    && d.message.contains("triton-module-constexpr-annotation")),
        "module-scope X: tl.constexpr = val must fail KP21: {rep_mod_cx:?}"
    );
}

#[test]
fn test_kp19_blocks_ptx_inline_asm_on_non_cuda_backends_only() {
    let ptx_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _rope_ptx_kern(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs).to(tl.float32)
    c = tl.inline_asm_elementwise(
        "cos.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offs, c)

def run(x):
    out = torch.empty_like(x)
    _rope_ptx_kern[(1,)](x, out, N=64)
    return out
"#;
    let cuda_pol = PreflightPolicy {
        language: "triton".into(),
        target_backend: Some("cuda".into()),
        ..Default::default()
    };
    let rep_cuda = lint_kernel_source(ptx_src, &cuda_pol);
    assert!(
        rep_cuda.passed && !rep_cuda.diagnostics.iter().any(|d| d.rule_id == "KP19"),
        "CUDA sm_* backend must allow PTX inline_asm_elementwise: {rep_cuda:?}"
    );

    for backend in ["rocm", "gfx1100", "rx7900xtx-gfx1100", "maca", "c600"] {
        let non_cuda_pol = PreflightPolicy {
            language: "triton".into(),
            target_backend: Some(backend.into()),
            ..Default::default()
        };
        let rep = lint_kernel_source(ptx_src, &non_cuda_pol);
        assert!(
                !rep.passed && rep.diagnostics.iter().any(|d| d.rule_id == "KP19"),
                "non-CUDA backend '{backend}' must reject PTX inline_asm_elementwise with KP19: {rep:?}"
            );
    }

    // Regression test: Python variable names starting with `v_` / `s_` / `ds_` MUST NOT bypass KP19 on ROCm,
    // whereas genuine AMDGCN mnemonics inside the assembly string MUST be accepted on ROCm and rejected on MACA.
    let ptx_with_v_var = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _spoof_kern(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    v_even = tl.load(x_ptr + offs)
    s_out = tl.inline_asm_elementwise(
        "cos.approx.ftz.f32 $0, $1;",
        "=f,f",
        [v_even],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offs, s_out)

def run(x):
    out = torch.empty_like(x)
    _spoof_kern[(1,)](x, out, N=64)
    return out
"#;
    let rocm_pol = PreflightPolicy {
        language: "triton".into(),
        target_backend: Some("rocm".into()),
        ..Default::default()
    };
    let rep_spoof = lint_kernel_source(ptx_with_v_var, &rocm_pol);
    assert!(
            !rep_spoof.passed && rep_spoof.diagnostics.iter().any(|d| d.rule_id == "KP19"),
            "PTX inline_asm_elementwise with [v_even] variable name must NOT bypass KP19 on rocm: {rep_spoof:?}"
        );

    let amdgcn_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _amdgcn_kern(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    val = tl.load(x_ptr + offs)
    y = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [val],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offs, y)

def run(x):
    out = torch.empty_like(x)
    _amdgcn_kern[(1,)](x, out, N=64)
    return out
"#;
    let rep_amdgcn_rocm = lint_kernel_source(amdgcn_src, &rocm_pol);
    assert!(
            rep_amdgcn_rocm.passed && !rep_amdgcn_rocm.diagnostics.iter().any(|d| d.rule_id == "KP19"),
            "genuine AMDGCN inline_asm_elementwise without v_* Python vars must pass on rocm: {rep_amdgcn_rocm:?}"
        );
    let maca_pol = PreflightPolicy {
        language: "triton".into(),
        target_backend: Some("maca".into()),
        ..Default::default()
    };
    let rep_amdgcn_maca = lint_kernel_source(amdgcn_src, &maca_pol);
    assert!(
        !rep_amdgcn_maca.passed
            && rep_amdgcn_maca
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP19"),
        "AMDGCN inline_asm_elementwise must be rejected on maca: {rep_amdgcn_maca:?}"
    );
}

#[test]
fn test_kp03_allows_multiline_self_private_helper_method() {
    let src = r#"
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(p, o, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(o + i, tl.load(p + i))

class Model(nn.Module):
    def _compile_launcher(
        self,
        x,
        out,
    ):
        _k[(1,)](x, out, N=64)

    def forward(self, x):
        out = torch.empty_like(x)
        self._compile_launcher(x, out)
        return out
"#;
    let rep = lint_kernel_source(src, &PreflightPolicy::default());
    assert!(
        rep.passed && !rep.diagnostics.iter().any(|d| d.rule_id == "KP03"),
        "multiline def _compile_launcher(self, ...) must not trigger KP03: {rep:?}"
    );
}

#[test]
fn test_kp21_catches_triton_chained_assignment_and_allows_equality_expr() {
    let bad_src = r#"
import triton
import triton.language as tl

@triton.jit
def _bad_k(out_ptr, so_t, so_h):
    pid = tl.program_id(0)
    num_v_heads = sg_h_count = so_t // so_h
    tl.store(out_ptr + pid, sg_h_count + num_v_heads)

def run(x, a, b):
    _bad_k[(1,)](x, a, b)
    return x
"#;
    let rep_bad = lint_kernel_source(bad_src, &PreflightPolicy::default());
    assert!(
            !rep_bad.passed
                && rep_bad
                    .diagnostics
                    .iter()
                    .any(|d| d.rule_id == "KP21" && d.message.contains("triton-chained-assignment")),
            "expected KP21 triton-chained-assignment on 'num_v_heads = sg_h_count = ...', got: {rep_bad:?}"
        );

    let ok_src = r#"
import triton
import triton.language as tl

@triton.jit
def _ok_k(
    out_ptr,
    q_len,
    kv_len,
    BLOCK_M: tl.constexpr = 32,
):
    pid = tl.program_id(0)
    is_causal = q_len == kv_len
    tl.store(out_ptr + pid, tl.where(is_causal, BLOCK_M, 0))

def run(x, ql, kl):
    _ok_k[(1,)](x, ql, kl)
    return x
"#;
    let rep_ok = lint_kernel_source(ok_src, &PreflightPolicy::default());
    assert!(
        rep_ok.passed,
        "equality expr 'is_causal = q_len == kv_len' must pass cleanly, got: {rep_ok:?}"
    );
}

#[test]
fn test_kp21_triton_non_constexpr_module_global() {
    let bad_dit_src = r#"
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
HOST_ONLY_LIMIT = 4096

@triton.jit
def _fused_adaln_softcap_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    e = tl.exp2(-2.0 * tl.abs(x) * _LOG2E)
    tl.store(out_ptr + offs, e)

def run(x):
    out = torch.empty_like(x)
    if x.numel() <= HOST_ONLY_LIMIT:
        _fused_adaln_softcap_kernel[(1,)](x, out, BLOCK=128)
    return out
"#;
    let rep_bad = lint_kernel_source(bad_dit_src, &PreflightPolicy::default());
    assert!(
        !rep_bad.passed
            && rep_bad.diagnostics.iter().any(|d| d.rule_id == "KP21"
                && d.message.contains("triton-non-constexpr-global")
                && d.message.contains("_LOG2E")),
        "expected KP21 triton-non-constexpr-global on _LOG2E, got: {rep_bad:?}"
    );
    assert!(
        !rep_bad
            .diagnostics
            .iter()
            .any(|d| d.message.contains("HOST_ONLY_LIMIT")),
        "host-only scalar global must not trigger KP21: {rep_bad:?}"
    );

    let ok_dit_src = bad_dit_src.replace(
        "_LOG2E = 1.4426950408889634",
        "_LOG2E = tl.constexpr(1.4426950408889634)",
    );
    let rep_ok = lint_kernel_source(&ok_dit_src, &PreflightPolicy::default());
    assert!(
        rep_ok.passed,
        "tl.constexpr(...) wrapped module scalar must pass cleanly, got: {rep_ok:?}"
    );
}

#[test]
fn test_kp29_kp30_kp31_maca_cpp_hazards() {
    let maca_pol = PreflightPolicy {
        language: "maca".into(),
        target_warp_size: Some(64),
        strict_portability: false,
        ..Default::default()
    };

    // KP29 positive: runtime stage toggle variable & direct ks & 1 on 2D register double buffer.
    let bad_kp29 = r#"
#include <mc_runtime.h>
__global__ __launch_bounds__(512) void moe_k(const float* x) {
    UINT4 LoadBuffer[2][8];
    UINT4 BMma[2][8];
    for (int ks = 0; ks < 16; ++ks) {
        int cur = ks & 1;
        LoadBuffer[cur][0] = {};
        BMma[ks & 1][0] = {};
    }
}
"#;
    let r29 = lint_kernel_source(bad_kp29, &maca_pol);
    let kp29_hits = r29
        .diagnostics
        .iter()
        .filter(|d| d.rule_id == "KP29")
        .count();
    assert!(
        kp29_hits >= 2,
        "expected KP29 on both cur and ks & 1: {:?}",
        r29.diagnostics
    );
    assert!(
        !r29.diagnostics.iter().any(|d| d.rule_id == "KP31"),
        "1-arg launch_bounds must pass: {:?}",
        r29.diagnostics
    );

    // KP29 negative: #pragma unroll prologue loop & compile-time literal 0/1 macro args.
    let ok_kp29 = r#"
#include <mc_runtime.h>
__global__ __launch_bounds__(512) void moe_ok(const float* x) {
    UINT4 LoadBuffer[2][8];
    #pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        LoadBuffer[stage][0] = {};
    }
    LoadBuffer[0][1] = LoadBuffer[1][0];
}
"#;
    let r29_ok = lint_kernel_source(ok_kp29, &maca_pol);
    assert!(
        !r29_ok.diagnostics.iter().any(|d| d.rule_id == "KP29"),
        "unrolled loop must not trigger KP29: {:?}",
        r29_ok.diagnostics
    );

    // KP30 positive: partial arrive_gvmcnt(8) in LDG_B128 pipeline with no STOP_REORDERING() / asm volatile.
    let bad_kp30 = r#"
#include <mc_runtime.h>
__global__ void async_k(const void* p) {
    UINT4 v = LDG_B128_NO_PREDICATOR(p);
    __builtin_mxc_arrive_gvmcnt(8);
    (void)v;
}
"#;
    let r30 = lint_kernel_source(bad_kp30, &maca_pol);
    assert!(
        r30.diagnostics.iter().any(|d| d.rule_id == "KP30"),
        "expected KP30: {:?}",
        r30.diagnostics
    );

    // KP30 negative: macro STOP_REORDERING() asm volatile("") + snop 0 + full drain arrive_gvmcnt(0) must not trigger KP09 or KP30.
    let ok_kp30 = r#"
#include <mc_runtime.h>
#define STOP_REORDERING() asm volatile("")
__global__ void async_ok(const void* p) {
    UINT4 v = LDG_B128_NO_PREDICATOR(p);
    STOP_REORDERING();
    __builtin_mxc_arrive_gvmcnt(8);
    STOP_REORDERING();
    asm volatile("snop 0");
    __builtin_mxc_arrive_gvmcnt(0);
    (void)v;
}
"#;
    let r30_ok = lint_kernel_source(ok_kp30, &maca_pol);
    assert!(
        !r30_ok
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP30" || d.rule_id == "KP09"),
        "guarded gvmcnt + snop 0 must pass KP09/KP30: {:?}",
        r30_ok.diagnostics
    );

    // KP29 negative: multi-line __shared__ declaration must not be treated as register double buffer.
    let ok_shared = r#"
#include <mc_runtime.h>
__global__ void shared_k(int ks) {
    __shared__
    float Tile[2][64];
    int cur = ks & 1;
    Tile[cur][0] = 1.0f;
}
"#;
    let r_shared = lint_kernel_source(ok_shared, &maca_pol);
    assert!(
        !r_shared.diagnostics.iter().any(|d| d.rule_id == "KP29"),
        "multi-line __shared__ must not trigger KP29: {:?}",
        r_shared.diagnostics
    );

    // KP31 positive: 2-arg __launch_bounds__(512, 2).
    let bad_kp31 = "#include <mc_runtime.h>\n__global__ __launch_bounds__(512, 2) void k2() {}\n";
    let r31 = lint_kernel_source(bad_kp31, &maca_pol);
    assert!(
        r31.diagnostics.iter().any(|d| d.rule_id == "KP31"),
        "expected KP31: {:?}",
        r31.diagnostics
    );
}

#[test]
fn test_redact_and_ml10_catch_shared_home_mount_paths() {
    let raw_path = format!("/sw_{}/testuser/bench", "home");
    let (redacted, count) = redact_secrets(&format!("nfs = {raw_path}"));
    assert_eq!(count, 1);
    assert!(redacted.contains("[REDACTED:linux_home_path]") && !redacted.contains("testuser"));

    let note =
        format!("---\nid: t\nverified: 2026-12-26\nsources:\n  - ep-1\n---\npath: {raw_path}\n");
    let rep = lint_memory_note(&note, &MemoryLintConfig::default());
    assert!(!rep.passed && rep.diagnostics.iter().any(|d| d.rule_id == "ML10"));
}

#[test]
fn test_kp36_to_kp39_deductive_contract_fuzz_rules() {
    let pol = PreflightPolicy::default();

    let exact_dict = r#"
import triton
import triton.language as tl
@triton.jit
def k(x, y):
    pass
CFG = {(1, 16, 512): 128, (4, 16, 512): 256}
def run(x):
    b = CFG.get(tuple(x.shape), 128)
    k[(1,)](x, x)
    return b
"#;
    let r36 = lint_kernel_source(exact_dict, &pol);
    assert!(r36
        .diagnostics
        .iter()
        .any(|d| d.rule_id == "KP36" && d.severity == Severity::Error));

    let inplace = r#"
import triton
import triton.language as tl
@triton.jit
def k(x, y):
    pass
def run(x, scale):
    x.mul_(scale)
    k[(1,)](x, x)
    return x
"#;
    let r37 = lint_kernel_source(inplace, &pol);
    assert!(r37
        .diagnostics
        .iter()
        .any(|d| d.rule_id == "KP37" && d.severity == Severity::Error));

    let conflict_cache = r#"
import triton
import triton.language as tl
@triton.jit
def k(x, y):
    v = tl.load(x, cache_modifier=".cs", eviction_policy="evict_first")
    tl.store(y, v)
def run(x, out):
    k[(1,)](x, out)
    return out
"#;
    let cache_errors = |p: &PreflightPolicy| {
        lint_kernel_source(conflict_cache, p)
            .diagnostics
            .into_iter()
            .filter(|d| {
                d.severity == Severity::Error && d.message.contains("conflicting-cache-eviction")
            })
            .count()
    };
    assert_eq!(cache_errors(&pol), 1, "one defect, one report");
    // Only ptxas rejects the pair. `silu_and_mul` runs with it at 3.61x on gfx1100.
    for backend in ["rocm", "gfx1100", "maca"] {
        let other = PreflightPolicy {
            target_backend: Some(backend.into()),
            ..pol.clone()
        };
        assert_eq!(cache_errors(&other), 0, "{backend}");
    }

    let short_2d = r#"
import triton
import triton.language as tl
@triton.jit
def k(x, y, BN: tl.constexpr):
    s = tl.sum(tl.load(x), axis=1)
    tl.store(y, s)
def run(x, out):
    k[(1,)](x, out, BN=128, num_warps=4)
    return out
"#;
    let r38w = lint_kernel_source(short_2d, &pol);
    assert!(r38w.diagnostics.iter().any(|d| d.rule_id == "KP38"
        && d.severity == Severity::Warning
        && d.message.contains("(BN=128)")));

    let host_sync = r#"
import triton
import triton.language as tl
@triton.jit
def k(x, y):
    pass
def forward(x):
    c = x.cpu()
    if c.sum().item() > 0:
        k[(1,)](x, x)
    return x
"#;
    let r39 = lint_kernel_source(host_sync, &pol);
    assert!(r39
        .diagnostics
        .iter()
        .any(|d| d.rule_id == "KP39" && d.severity == Severity::Error));

    // Clean Triton kernel using fresh output allocation and monotonic shape threshold must pass KP36-KP39.
    let clean = r#"
import torch
import triton
import triton.language as tl
@triton.jit
def k(x, out):
    v = tl.load(x, eviction_policy="evict_first")
    tl.store(out, v)
def forward(x):
    out = torch.empty_like(x)
    bs = 128 if x.shape[0] < 16 else 256
    k[(1,)](x, out)
    return out
"#;
    let rc = lint_kernel_source(clean, &pol);
    assert!(
        !rc.diagnostics
            .iter()
            .any(|d| matches!(d.rule_id.as_str(), "KP36" | "KP37" | "KP38" | "KP39")),
        "clean kernel must not trigger KP36-KP39: {:?}",
        rc.diagnostics
    );
}

#[test]
fn test_kp39_blocks_graph_capture_host_sync_and_allows_triton_device_and_cpu_guard() {
    let pol = PreflightPolicy {
        language: "python".into(),
        ..Default::default()
    };

    // Positive cases: .item(), .tolist(), .cpu() outside CPU guard, boolean tensor host if,
    // non-entry helper function (e.g. router fallback), and torch.cuda.synchronize().
    let cases = [
            "import torch\nimport triton\n@triton.jit\ndef k(x):\n    pass\ndef run(x):\n    k[(1,)](x)\n    n = int(x.sum().item())\n    return torch.empty((n,), device=x.device)\n",
            "import torch\ndef run(x):\n    vals = x.tolist()\n    return x\n",
            "import torch\ndef run(x):\n    c = x.cpu()\n    return x\n",
            "import torch\ndef run(x):\n    if (x > 0).any():\n        return x\n    return x\n",
            "import torch\ndef run(x):\n    if torch.all(x == 0):\n        return x\n    return x\n",
            "import torch\ndef run(x):\n    torch.cuda.synchronize()\n    return x\n",
            "import torch\ndef bucket_variant0_run(x):\n    idx = torch.nonzero(x)\n    return idx\ndef run(x):\n    return bucket_variant0_run(x)\n",
        ];
    for bad in cases {
        let rep = lint_kernel_source(bad, &pol);
        assert!(
            !rep.passed
                && rep
                    .diagnostics
                    .iter()
                    .any(|d| d.rule_id == "KP39" && d.severity == Severity::Error),
            "expected KP39 Error for:\n{bad}\ngot: {:?}",
            rep.diagnostics
        );
        assert!(
                !rep.diagnostics.iter().any(|d| d.rule_id == "KP32"),
                "KP32 is reserved for MACA Wave64 short-row reduction, must not fire on Python host sync:\n{bad}\ngot: {:?}",
                rep.diagnostics
            );
    }

    // An operator with data-dependent output shapes must read a size on the host: a warning, except
    // for `synchronize` and for a branch on a tensor, which read no size.
    let sized = PreflightPolicy {
        data_dependent_shapes: true,
        ..pol.clone()
    };
    for (i, src) in cases.iter().enumerate() {
        let still_error =
            src.contains("synchronize") || src.contains(".any()") || src.contains(".all(");
        let rep = lint_kernel_source(src, &sized);
        assert_eq!(!rep.passed, still_error, "case {i}: {:?}", rep.diagnostics);
        assert!(
            rep.diagnostics.iter().any(|d| d.rule_id == "KP39"),
            "case {i} must stay visible"
        );
    }

    // Single KP39 diagnostic per line (no duplicate emission from deductive fuzz pass).
    let single_rep = lint_kernel_source(
        "import torch\ndef forward(x):\n    return x.tolist()\n",
        &pol,
    );
    let kp39_count = single_rep
        .diagnostics
        .iter()
        .filter(|d| d.rule_id == "KP39")
        .count();
    assert_eq!(
        kp39_count, 1,
        "expected exactly 1 KP39 diagnostic, got: {:?}",
        single_rep.diagnostics
    );

    // Negative cases: GPU-side tl.sum branch inside @triton.jit, explicit CPU fallback guard, pure Python host metadata.
    let clean = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _sparse_k(idx_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    idx = tl.load(idx_ptr + offs)
    if tl.sum((idx >= 0).to(tl.int32)) > 0:
        tl.store(out_ptr + offs, idx)

def run(x):
    orig_device = x.device
    out = torch.empty((x.shape[0],), dtype=x.dtype, device=orig_device)
    _sparse_k[(1,)](x, out, N=64)
    if orig_device.type == 'cpu':
        out = out.cpu()
    if any(d == 0 for d in x.shape):
        return out
    return out
"#;
    let rep_ok = lint_kernel_source(clean, &pol);
    assert!(
        rep_ok.passed
            && !rep_ok
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP39" || d.rule_id == "KP32"),
        "expected zero KP39/KP32 diagnostics on graph-safe kernel, got: {:?}",
        rep_ok.diagnostics
    );

    // Assert-only sync downgrades to Warning so legacy assertion candidates stay passing T0.
    let assert_sync = "import torch\ndef run(x, idx):\n    assert idx.shape[0] == int(x[-1].item())\n    return x\n";
    let rep_warn = lint_kernel_source(assert_sync, &pol);
    assert!(
        rep_warn.passed
            && rep_warn
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP39" && d.severity == Severity::Warning)
            && !rep_warn.diagnostics.iter().any(|d| d.rule_id == "KP32"),
        "expected KP39 Warning (and no KP32) on assert .item(), got: {:?}",
        rep_warn.diagnostics
    );
}

#[test]
fn test_kp21_rejects_conflicting_ptxas_cache_modifier_and_eviction_policy() {
    // Real historical failure from Colab L4 fi-rms7168-r3-l4-h1-s0005:
    // ptxas fatal: Modifier '.evict_first' cannot be combined with modifier '.cs'
    let bad_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm_kernel(x_ptr, y_ptr):
    c = tl.arange(0, 1024)
    x = tl.load(
        x_ptr + c,
        cache_modifier=".cs",
        eviction_policy="evict_first",
    )
    tl.store(y_ptr + c, x)

def run(x):
    y = torch.empty_like(x)
    _rmsnorm_kernel[(1,)](x, y)
    return y
"#;
    let rep = lint_kernel_source(bad_src, &PreflightPolicy::default());
    assert!(
        !rep.passed
            && rep.diagnostics.iter().any(|d| d.rule_id == "KP21"
                && d.message
                    .contains("triton-ptxas-conflicting-cache-eviction")),
        "expected KP21 triton-ptxas-conflicting-cache-eviction, got: {rep:?}"
    );

    let ok_evict_only = bad_src.replace("cache_modifier=\".cs\",\n", "");
    let rep_ok1 = lint_kernel_source(&ok_evict_only, &PreflightPolicy::default());
    assert!(
        rep_ok1.passed,
        "eviction_policy alone must pass: {rep_ok1:?}"
    );

    let ok_cache_only = bad_src.replace("eviction_policy=\"evict_first\",\n", "");
    let rep_ok2 = lint_kernel_source(&ok_cache_only, &PreflightPolicy::default());
    assert!(
        rep_ok2.passed,
        "cache_modifier alone must pass: {rep_ok2:?}"
    );
}

#[test]
fn kp21_allows_combine_fn_callback_in_associative_scan_and_reduce() {
    let kw_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _seg_add(eid_l, cnt_l, eid_r, cnt_r):
    same = eid_l == eid_r
    return eid_r, tl.where(same, cnt_l + cnt_r, cnt_r)

@triton.jit
def _scatter_sort_kernel(ids_ptr, out_ptr, TILE_N: tl.constexpr):
    offs = tl.arange(0, TILE_N)
    s_eid = tl.load(ids_ptr + offs)
    ones = tl.full([TILE_N], 1, dtype=tl.int32)
    _, rank_inc = tl.associative_scan((s_eid, ones), axis=0, combine_fn=_seg_add)
    tl.store(out_ptr + offs, rank_inc - 1)

def run(x):
    y = torch.empty_like(x)
    _scatter_sort_kernel[(1,)](x, y, TILE_N=64)
    return y
"#;
    let rep_kw = lint_kernel_source(kw_src, &PreflightPolicy::default());
    assert!(
        rep_kw.passed,
        "combine_fn=_seg_add helper must be treated as reachable: {rep_kw:?}"
    );

    let pos_src = r#"
import torch
import triton
import triton.language as tl

@triton.jit
def _max_fn(a, b):
    return tl.where(a > b, a, b)

@triton.jit
def _reduce_kernel(x_ptr, out_ptr, TILE_N: tl.constexpr):
    offs = tl.arange(0, TILE_N)
    v = tl.load(x_ptr + offs)
    m = tl.reduce(v, 0, _max_fn)
    tl.store(out_ptr, m)

def run(x):
    y = torch.empty((1,), dtype=x.dtype, device=x.device)
    _reduce_kernel[(1,)](x, y, TILE_N=64)
    return y
"#;
    let rep_pos = lint_kernel_source(pos_src, &PreflightPolicy::default());
    assert!(
        rep_pos.passed,
        "positional combine_fn helper in tl.reduce must be reachable: {rep_pos:?}"
    );

    let with_dead = format!("{kw_src}\n@triton.jit\ndef _unused_helper(a, b):\n    return a + b\n");
    let rep_dead = lint_kernel_source(&with_dead, &PreflightPolicy::default());
    assert!(
        !rep_dead.passed
            && rep_dead
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP21" && d.message.contains("_unused_helper")),
        "unused @triton.jit helper alongside combine_fn must still fail KP21: {rep_dead:?}"
    );
}

#[test]
fn test_kp40_maca_wmma_dp4a_and_kp09_empty_compiler_fence() {
    let maca_pol = PreflightPolicy {
        language: "maca".into(),
        target_backend: Some("maca".into()),
        target_warp_size: Some(64),
        ..PreflightPolicy::default()
    };

    let bad_wmma = "#include <mma.h>\n__global__ void k() { nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a; }\n";
    let rep_wmma = lint_kernel_source(bad_wmma, &maca_pol);
    assert!(
        !rep_wmma.passed
            && rep_wmma
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP40" && d.message.contains("pass (a, b, c) for row-major")),
        "expected KP40 error with row/column-major coordinate mapping on <mma.h> / nvcuda::wmma under MACA: {rep_wmma:?}"
    );

    let bad_dp4a = "__global__ void k(int a, int b, int* out) { *out = __dp4a(a, b, 0); }\n";
    let rep_dp4a = lint_kernel_source(bad_dp4a, &maca_pol);
    assert!(
        !rep_dp4a.passed
            && rep_dp4a
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP40" && d.message.contains("__mckl_sdot4")),
        "expected KP40 error on __dp4a under MACA: {rep_dp4a:?}"
    );

    // ROCm HIP Wave64 and standard CUDA must not trigger KP40.
    let hip_pol = PreflightPolicy {
        language: "hip".into(),
        target_backend: Some("rocm".into()),
        target_warp_size: Some(64),
        ..PreflightPolicy::default()
    };
    let rep_hip = lint_kernel_source(bad_dp4a, &hip_pol);
    assert!(
        !rep_hip.diagnostics.iter().any(|d| d.rule_id == "KP40"),
        "ROCm HIP Wave64 must not trigger MACA-only KP40: {rep_hip:?}"
    );

    // Pure empty compiler memory fence asm volatile("" ::: "memory") passes KP09 on CUDA and MACA,
    // while non-empty asm volatile instructions remain blocked by KP09.
    let cuda_pol = PreflightPolicy {
        language: "cuda".into(),
        ..PreflightPolicy::default()
    };
    let fence_ok = "__global__ void k(float* out, const float* x) {\n    float v = x[0];\n    asm volatile(\"\" ::: \"memory\");\n    out[0] = v;\n}\n";
    let rep_fence_maca = lint_kernel_source(fence_ok, &maca_pol);
    let rep_fence_cuda = lint_kernel_source(fence_ok, &cuda_pol);
    assert!(
        rep_fence_maca.passed
            && !rep_fence_maca
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP09"),
        "empty compiler memory fence must pass KP09 on MACA: {rep_fence_maca:?}"
    );
    assert!(
        rep_fence_cuda.passed
            && !rep_fence_cuda
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP09"),
        "empty compiler memory fence must pass KP09 on CUDA: {rep_fence_cuda:?}"
    );

    let asm_bad = "__global__ void k(unsigned long long* out) {\n    unsigned long long t = 0;\n    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t));\n    out[0] = t;\n}\n";
    let rep_asm_bad = lint_kernel_source(asm_bad, &cuda_pol);
    assert!(
        !rep_asm_bad.passed && rep_asm_bad.diagnostics.iter().any(|d| d.rule_id == "KP09"),
        "non-empty inline PTX asm volatile must still fail KP09: {rep_asm_bad:?}"
    );
}

#[test]
fn test_kp49_kp50_kp51_kp52_four_domains_fire_and_clear() {
    let py_pol = PreflightPolicy {
        language: "python".into(),
        harness_boundary: false,
        ..PreflightPolicy::default()
    };
    let cpp_pol = PreflightPolicy {
        language: "cuda".into(),
        target_backend: Some("rocm".into()),
        harness_boundary: false,
        allow_native_cpp_extension: true,
        ..PreflightPolicy::default()
    };

    // Domain 1 (KP49): undecorated helper invoking device-only tl.load -> Error; @triton.jit clears.
    let bad_kp49 = "import triton\nimport triton.language as tl\ndef _missing_jit(p):\n    x = tl.load(p + tl.arange(0, 16))\n    tl.store(p + tl.arange(0, 16), x)\n";
    let r49_bad = lint_kernel_source(bad_kp49, &py_pol);
    assert!(
        !r49_bad.passed && r49_bad.diagnostics.iter().any(|d| d.rule_id == "KP49"),
        "expected KP49 Error on undecorated tl.load, got {r49_bad:?}"
    );
    let ok_kp49 = format!(
        "@triton.jit\n{}",
        &bad_kp49[bad_kp49.find("def ").unwrap()..]
    );
    let ok_kp49_full = format!("import triton\nimport triton.language as tl\n{ok_kp49}");
    let r49_ok = lint_kernel_source(&ok_kp49_full, &py_pol);
    assert!(
        !r49_ok.diagnostics.iter().any(|d| d.rule_id == "KP49"),
        "expected @triton.jit to clear KP49, got {r49_ok:?}"
    );

    // Domain 2 (KP50): multi-statement SSA 32-bit derived row index multiplied by stride -> Warning; .to(tl.int64) clears.
    let bad_kp50 = "import triton\nimport triton.language as tl\n@triton.jit\ndef k50(p, stride_m, B: tl.constexpr):\n    pid = tl.program_id(0)\n    row = pid * 4\n    base = row * stride_m\n    tl.store(p + base + tl.arange(0, B), 0.0)\n";
    let r50_bad = lint_kernel_source(bad_kp50, &py_pol);
    assert!(
        r50_bad.diagnostics.iter().any(|d| d.rule_id == "KP50"),
        "expected KP50 on SSA 32-bit row*stride_m, got {r50_bad:?}"
    );
    let ok_kp50 = bad_kp50.replace(
        "pid = tl.program_id(0)",
        "pid = tl.program_id(0).to(tl.int64)",
    );
    let r50_ok = lint_kernel_source(&ok_kp50, &py_pol);
    assert!(
        !r50_ok.diagnostics.iter().any(|d| d.rule_id == "KP50"),
        "expected .to(tl.int64) to clear KP50, got {r50_ok:?}"
    );

    // Domain 3 (KP51): PyTorch C++ extension launching <<<grid, block>>> on default stream 0 -> Warning; explicit stream clears.
    let bad_kp51 = "#include <torch/extension.h>\n__global__ void k51(float* x) { x[threadIdx.x] = 1.0f; }\nvoid launch(torch::Tensor x) {\n    k51<<<1, 64>>>(x.data_ptr<float>());\n}\n";
    let r51_bad = lint_kernel_source(bad_kp51, &cpp_pol);
    assert!(
        r51_bad.diagnostics.iter().any(|d| d.rule_id == "KP51"),
        "expected KP51 on default-stream-0 C++ extension launch, got {r51_bad:?}"
    );
    let ok_kp51 = bad_kp51.replace(
        "k51<<<1, 64>>>",
        "k51<<<1, 64, 0, at::cuda::getCurrentCUDAStream()>>>",
    );
    let r51_ok = lint_kernel_source(&ok_kp51, &cpp_pol);
    assert!(
        !r51_ok
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "KP51" && d.message.contains("stream")),
        "expected explicit stream to clear KP51 stream warning, got {r51_ok:?}"
    );

    // Domain 4 (KP52): unpromoted tl.sum(a * b, axis=0) over raw loaded tensors -> Warning; .to(tl.float32) clears.
    let bad_kp52 = "import triton\nimport triton.language as tl\n@triton.jit\ndef k52(p, q, B: tl.constexpr):\n    offs = tl.arange(0, B)\n    a = tl.load(p + offs)\n    b = tl.load(q + offs)\n    s = tl.sum(a * b, axis=0)\n    tl.store(p, s)\ndef run52(p, q):\n    k52[(1,)](p, q, B=64)\n";
    let r52_bad = lint_kernel_source(bad_kp52, &py_pol);
    assert!(
        r52_bad.diagnostics.iter().any(|d| d.rule_id == "KP52"),
        "expected KP52 on unpromoted tl.sum(a * b, axis=0), got {r52_bad:?}"
    );
    let ok_kp52 = bad_kp52
        .replace(
            "a = tl.load(p + offs)",
            "a = tl.load(p + offs).to(tl.float32)",
        )
        .replace(
            "b = tl.load(q + offs)",
            "b = tl.load(q + offs).to(tl.float32)",
        );
    let r52_ok = lint_kernel_source(&ok_kp52, &py_pol);
    assert!(
        !r52_ok.diagnostics.iter().any(|d| d.rule_id == "KP52"),
        "expected .to(tl.float32) promotion to clear KP52, got {r52_ok:?}"
    );
}

/// Each recurring-defect rule fires on the defect and clears on the minimal repair.
#[test]
fn recurring_defect_rules_fire_on_defect_and_clear_on_repair() {
    let cpp = PreflightPolicy {
        language: "cuda".into(),
        harness_boundary: false,
        allow_native_cpp_extension: true,
        ..Default::default()
    };
    let py = PreflightPolicy {
        language: "python".into(),
        harness_boundary: false,
        ..Default::default()
    };
    let kernel = "@triton.jit\ndef k(x, out, n, B: tl.constexpr):\n    offs = tl.arange(0, B)\n    m = offs < n\n    v = tl.load(x + offs, mask=m, other=0)\n    tl.atomic_add(out + v, 1)\n";
    let cases: Vec<(&str, &PreflightPolicy, String, String)> = vec![
        ("KP53", &cpp, "__device__ void f(TL &tl, int loc) {\n  int n = tl.sizes[loc];\n}\n".into(),
         "__device__ void f(TL &tl, int loc) {\n  int64_t n = tl.sizes[loc];\n}\n".into()),
        ("KP53", &cpp, "__global__ void f(float* x, int row, int columns, int column) {\n  int idx = row * columns + column;\n  x[idx] = 0;\n}\n".into(),
         "__global__ void f(float* x, int row, int columns, int column) {\n  uint64_t idx = (uint64_t)row * columns + column;\n  x[idx] = 0;\n}\n".into()),
        ("KP54", &cpp, "__device__ float f(float v) {\n  return v + __shfl_down_sync(0x0000ffff, v, 16);\n}\n".into(),
         "__device__ float f(float v) {\n  return v + __shfl_down_sync(0xffffffff, v, 16);\n}\n".into()),
        ("KP55", &cpp, "void run(float* x, cudaStream_t stream) {\n  k<<<grid, block>>>(x);\n}\n".into(),
         "void run(float* x, cudaStream_t stream) {\n  k<<<grid, block, 0, stream>>>(x);\n}\n".into()),
        ("KP56", &cpp, "struct S {\n  bool set(bool v) { v_ = v; }\n  bool v_;\n};\n__global__ void k() {}\n".into(),
         "struct S {\n  bool set(bool v) { v_ = v; return true; }\n  bool v_;\n};\n__global__ void k() {}\n".into()),
        ("KP57", &cpp, "__global__ void f(half* c, int n) {\n  half sum = 0;\n  for (int i = 0; i < n; ++i) sum += c[i];\n}\n".into(),
         "__global__ void f(half* c, int n) {\n  float sum = 0;\n  for (int i = 0; i < n; ++i) sum += c[i];\n}\n".into()),
        ("KP56", &py, format!("{kernel}\ndef run(x):\n    out = torch.empty((4,), device=x.device)\n    k[(1,)](x, out, x.shape[0], B=16)\n"),
         format!("{kernel}\ndef run(x):\n    out = torch.zeros((4,), device=x.device)\n    k[(1,)](x, out, x.shape[0], B=16)\n")),
        ("KP58", &py, format!("{kernel}\ndef pick(cap):\n    if cap < 8:\n        w = 1\n    if cap < 9:\n        w = 2\n    return w\n"),
         format!("{kernel}\ndef pick(cap):\n    if cap < 8:\n        w = 1\n    elif cap < 9:\n        w = 2\n    return w\n")),
        ("KP59", &py, format!("{kernel}\ndef run(x):\n    out = torch.zeros(x.shape, device=\"cuda\")\n    return out\n"),
         format!("{kernel}\ndef run(x):\n    out = torch.zeros(x.shape, device=x.device)\n    return out\n")),
    ];
    for (rule, pol, bad, good) in cases {
        let hits = |src: &str| {
            lint_kernel_source(src, pol)
                .diagnostics
                .iter()
                .filter(|d| d.rule_id == rule)
                .map(|d| d.severity)
                .collect::<Vec<_>>()
        };
        assert!(
            hits(&bad).contains(&Severity::Warning),
            "{rule} must fire on:\n{bad}"
        );
        assert!(hits(&good).is_empty(), "{rule} must clear on:\n{good}");
    }
}

/// The mask for quoted words must not take the quotes of JSON for those of the text, or every short value goes unread.
#[test]
fn test_json_retro_words_are_checked_as_in_markdown() {
    let retro = |summary: &str| {
        format!(
            r#"{{
  "schema": "karsi-retro/v1",
  "evidence_boundary": {{"tier": "offline_counterfactual", "scope": "two ledgers"}},
  "adverse_and_cost": {{"adverse_baseline": "1.0x", "worst_case_or_failure_boundary": "none", "gpu_seconds": 1.0}},
  "layered_actions": [{{"layer": "lint", "target_owner": "crates/karsi-core", "evidence_ids": ["sub-1"],
    "summary": {}}}]
}}"#,
            serde_json::to_string(summary).unwrap()
        )
    };
    let hits = |summary: &str| {
        let report = lint_retro_artifact(&retro(summary), &RetroLintConfig::default());
        report
            .diagnostics
            .iter()
            .map(|d| (d.rule_id.clone(), d.line))
            .collect::<Vec<_>>()
    };
    assert_eq!(hits("完全消除溢出"), [("RL03".to_string(), 6)]);
    assert_eq!(hits("目前仍有溢出"), [("RL07".to_string(), 6)]);
    assert_eq!(hits("旧稿写“完全消除”，已改为 2026-12-29 的实测值"), []);
    assert_eq!(hits("old text said \"目前\""), []);
}
