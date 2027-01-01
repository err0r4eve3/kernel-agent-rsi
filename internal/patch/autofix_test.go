package patch

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestAutoFixWarp64MaskAndOffset32AndIdempotency(t *testing.T) {
	src := `// KARSI-PROTECTED-BEGIN
__device__ float frozen_ref(float v) {
    return __shfl_xor_sync(0xffffffff, v, 16);
}
// KARSI-PROTECTED-END

__device__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}
`
	res := AutoFix(src, AutofixOptions{
		FilePath:       "k.cu",
		TargetWarpSize: 64,
		Diagnostic:     "KP11 warp64-mask-hazard; KP12 warp64-shuffle-width",
	})
	if !res.Changed || len(res.Actions) == 0 {
		t.Fatalf("expected autofix changes, got %+v", res)
	}
	// Protected block must remain verbatim even though it contains 0xffffffff.
	if !protectedBlocksEqual(src, res.Source) {
		t.Fatalf("KARSI-PROTECTED region was mutated!\n%s", res.Source)
	}
	if !strings.Contains(res.Source, "val += __shfl_xor_sync(0xffffffffffffffffULL, val, 32);") {
		t.Fatalf("expected offset=32 inserted:\n%s", res.Source)
	}
	if strings.Count(res.Source, "0xffffffff, ") != 1 || !strings.Contains(res.Source, "0xffffffff, v, 16") {
		t.Fatalf("expected only protected 0xffffffff left untouched:\n%s", res.Source)
	}

	// Idempotency check.
	res2 := AutoFix(res.Source, AutofixOptions{
		FilePath:       "k.cu",
		TargetWarpSize: 64,
		Diagnostic:     "KP11 warp64-mask-hazard; KP12 warp64-shuffle-width",
	})
	if res2.Changed || len(res2.Actions) != 0 {
		t.Fatalf("expected idempotent second pass, got changed=%v actions=%+v", res2.Changed, res2.Actions)
	}
}

func TestAutoFixTritonConstexprAndProtectedRegion(t *testing.T) {
	src := `# KARSI-PROTECTED-BEGIN
@triton.jit
def frozen_k(x_ptr, BLOCK_M):
    pass
# KARSI-PROTECTED-END

@triton.jit
def mla_kernel(
    q_ptr,
    BLOCK_M,  # note: tile rows
    BLOCK_N=64,
    CUSTOM_DIM,
):
    offs = tl.arange(0, BLOCK_M)
    return offs
`
	res := AutoFix(src, AutofixOptions{
		FilePath:   "mla.py",
		Diagnostic: "ValueError: parameter 'CUSTOM_DIM' must be tl.constexpr for tl.arange",
	})
	if !res.Changed {
		t.Fatalf("expected triton constexpr autofix changes")
	}
	if !protectedBlocksEqual(src, res.Source) {
		t.Fatalf("KARSI-PROTECTED block mutated:\n%s", res.Source)
	}
	for _, want := range []string{
		"BLOCK_M: tl.constexpr,  # note: tile rows",
		"BLOCK_N: tl.constexpr = 64,",
		"CUSTOM_DIM: tl.constexpr,",
	} {
		if !strings.Contains(res.Source, want) {
			t.Fatalf("missing %q in:\n%s", want, res.Source)
		}
	}
	if !strings.Contains(res.Source, "def frozen_k(x_ptr, BLOCK_M):") {
		t.Fatalf("protected kernel signature should remain untouched:\n%s", res.Source)
	}
	// Idempotent check.
	res2 := AutoFix(res.Source, AutofixOptions{
		FilePath:   "mla.py",
		Diagnostic: "ValueError: parameter 'CUSTOM_DIM' must be tl.constexpr for tl.arange",
	})
	if res2.Changed {
		t.Fatalf("expected idempotent triton autofix, got:\n%s", res2.Source)
	}
}

func TestAutoFixPythonIndentationOffsets(t *testing.T) {
	// 1. Mixed tabs and spaces.
	tabbed := "def f(x):\n\treturn x + 1\n    # comment\n"
	rTab := AutoFix(tabbed, AutofixOptions{FilePath: "a.py", Diagnostic: "TabError: inconsistent use of tabs and spaces"})
	if !rTab.Changed || strings.Contains(rTab.Source, "\t") {
		t.Fatalf("expected tabs converted to spaces, got:\n%q", rTab.Source)
	}

	// 2. Unexpected indent.
	unexp := "def f(x):\n    y = x + 1\n      z = y * 2\n    return z\n"
	rUnexp := AutoFix(unexp, AutofixOptions{FilePath: "a.py", Diagnostic: "IndentationError: unexpected indent (a.py, line 3)"})
	if !rUnexp.Changed || !strings.Contains(rUnexp.Source, "\n    z = y * 2\n") {
		t.Fatalf("expected line 3 aligned to 4 spaces, got:\n%q", rUnexp.Source)
	}

	// 3. Expected indented block.
	expBlk := "def f(x):\n    if x > 0:\n    return x\n"
	rExp := AutoFix(expBlk, AutofixOptions{FilePath: "a.py", Diagnostic: "IndentationError: expected an indented block after 'if' statement on line 2\nline 3"})
	if !rExp.Changed || !strings.Contains(rExp.Source, "\n        return x\n") {
		t.Fatalf("expected line 3 indented to 8 spaces, got:\n%q", rExp.Source)
	}

	// 4. Unindent does not match outer indentation level.
	unind := "def f(x):\n    if x > 0:\n        y = 1\n  return y\n"
	rUnind := AutoFix(unind, AutofixOptions{FilePath: "a.py", Diagnostic: "IndentationError: unindent does not match any outer indentation level, line 4"})
	if !rUnind.Changed || (!strings.Contains(rUnind.Source, "\n    return y\n") && !strings.Contains(rUnind.Source, "\nreturn y\n")) {
		t.Fatalf("expected line 4 snapped to valid indent, got:\n%q", rUnind.Source)
	}
}

func TestAutoFixMissingHeadersAndGuards(t *testing.T) {
	hdr := "// KARSI-PROTECTED-BEGIN\nconstexpr float kTol = 1e-3f;\n// KARSI-PROTECTED-END\n\n#define TILE 32\n__device__ float foo(uint32_t n) {\n    return n > 0 ? FLT_MAX : 0.0f;\n}\n"
	diag := "k.cuh:6:22: error: unknown type name 'uint32_t'\nk.cuh:7:12: error: use of undeclared identifier 'FLT_MAX'\nk.cuh:5:9: warning: 'TILE' macro redefined\n"
	res := AutoFix(hdr, AutofixOptions{
		FilePath:          "my_kernel.cuh",
		Diagnostic:        diag,
		EnsureHeaderGuard: true,
	})
	if !res.Changed {
		t.Fatalf("expected header/guard fixes")
	}
	if !protectedBlocksEqual(hdr, res.Source) {
		t.Fatalf("KARSI-PROTECTED region mutated:\n%s", res.Source)
	}
	for _, want := range []string{
		"#ifndef MY_KERNEL_CUH_INCLUDED_",
		"#define MY_KERNEL_CUH_INCLUDED_",
		"#include <cstdint>",
		"#include <cfloat>",
		"#ifndef TILE",
		"#define TILE 32",
		"#endif  // MY_KERNEL_CUH_INCLUDED_",
	} {
		if !strings.Contains(res.Source, want) {
			t.Fatalf("missing %q in:\n%s", want, res.Source)
		}
	}
	// Must NOT insert #include inside KARSI-EDITABLE protected outer frame.
	withEditable := "// KARSI-PROTECTED-BEGIN\nconstexpr float kTol = 1e-3f;\n// KARSI-PROTECTED-END\n// KARSI-EDITABLE-BEGIN\nuint32_t x = 0;\n// KARSI-EDITABLE-END\n"
	resEdit := AutoFix(withEditable, AutofixOptions{
		FilePath:          "e.cuh",
		Diagnostic:        "error: unknown type name 'uint32_t'",
		EnsureHeaderGuard: true,
	})
	if resEdit.Changed {
		t.Fatalf("must not alter bytes outside KARSI-EDITABLE markers:\n%s", resEdit.Source)
	}
}

func TestAutoFixTreatsMacaSourceAsCuda(t *testing.T) {
	t.Parallel()
	src := "void k() { __ballot_sync(0xffffffff, 1); }\n"
	fix := func(path string) string {
		return AutoFix(src, AutofixOptions{FilePath: path, TargetWarpSize: 64}).Source
	}
	if got, want := fix("k.maca"), fix("k.cu"); got != want || got == src {
		t.Fatalf("k.maca: %q, k.cu: %q; want the same fix", got, want)
	}
}

func TestFixTritonModuleConstexprFromLintDiags(t *testing.T) {
	t.Parallel()
	src := strings.Join([]string{
		"import triton.language as tl",
		"BLOCK_M: tl.constexpr = 64  # rows",
		"SCALE = 0.5",
		"# KARSI-PROTECTED-BEGIN",
		"LOCKED = 128",
		"# KARSI-PROTECTED-END",
		"",
	}, "\n")
	diags := []verify.LintDiagnostic{
		{
			RuleID:  "KP21",
			Line:    2,
			Message: "triton-module-constexpr-annotation: module-scope 'BLOCK_M: tl.constexpr = ...' crashes Triton JIT; write 'BLOCK_M = tl.constexpr(...)'",
		},
		{
			RuleID:  "KP21",
			Line:    10,
			Message: "triton-non-constexpr-global: @triton.jit kernel '_k' accesses module global 'SCALE' (line 3) without tl.constexpr; wrap as 'SCALE = tl.constexpr(...)'",
		},
		{
			RuleID:  "KP21",
			Line:    11,
			Message: "triton-non-constexpr-global: @triton.jit kernel '_k' accesses module global 'LOCKED' (line 5) without tl.constexpr; wrap as 'LOCKED = tl.constexpr(...)'",
		},
	}
	for _, d := range diags {
		if !IsTritonModuleConstexprDiag(d) {
			t.Fatalf("expected IsTritonModuleConstexprDiag=true for %+v", d)
		}
	}
	res := FixTritonModuleConstexpr(src, diags)
	if !res.Changed || len(res.Actions) != 2 {
		t.Fatalf("expected 2 actions (protected line skipped), got changed=%v actions=%+v", res.Changed, res.Actions)
	}
	if !strings.Contains(res.Source, "BLOCK_M = tl.constexpr(64)  # rows") {
		t.Fatalf("missing BLOCK_M fix:\n%s", res.Source)
	}
	if !strings.Contains(res.Source, "SCALE = tl.constexpr(0.5)") {
		t.Fatalf("missing SCALE fix:\n%s", res.Source)
	}
	if !strings.Contains(res.Source, "LOCKED = 128") {
		t.Fatalf("protected line must not change:\n%s", res.Source)
	}
	// Idempotent on second call.
	res2 := FixTritonModuleConstexpr(res.Source, diags)
	if res2.Changed {
		t.Fatalf("expected idempotency, got actions=%+v", res2.Actions)
	}
}
