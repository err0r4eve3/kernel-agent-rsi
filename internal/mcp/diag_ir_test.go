package mcp

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

type lintReadSpy struct {
	tools.CampaignOps
	observed []string
}

func (l *lintReadSpy) ObserveContextReadWithResult(_ context.Context, tool string, _ json.RawMessage, _ string) {
	l.observed = append(l.observed, tool)
}

func (l *lintReadSpy) ObserveToolError(_ context.Context, _, _, _ string) string { return "" }

func TestDiagIRFocusedAndRootConfined(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	outsideIR := filepath.Join(outside, "outside.s")
	if err := os.WriteFile(outsideIR, []byte("v_add_f32 v0, v1, v2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	ctrlIR := filepath.Join(root, "ctrl.s")
	candIR := filepath.Join(root, "cand.s")
	grouped := "v_add_f32 v0, v1, v2\nv_add_f32 v3, v4, v5\nv_xor_b32 v6, v7, v8\nv_xor_b32 v9, v10, v11\n"
	if err := os.WriteFile(ctrlIR, []byte(grouped), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candIR, []byte(grouped), 0o644); err != nil {
		t.Fatal(err)
	}

	s := newRootedServer(t, root)
	s.Focused = true
	s.NoFinish = true

	if !s.offers("diag_ir") {
		t.Fatalf("expected diag_ir to be offered in Focused mode")
	}

	// Valid in-root diff detects ir_noop.
	okArgs, _ := json.Marshal(map[string]any{
		"path":            candIR,
		"control_path":    ctrlIR,
		"format":          "amdgcn",
		"intended_family": "interleave",
	})
	okRes := s.callTool("diag_ir", okArgs)
	if okRes["isError"] != false {
		t.Fatalf("diag_ir failed on valid in-root files: %v", okRes)
	}
	if !strings.Contains(resultText(okRes), `"ir_noop":true`) {
		t.Fatalf("expected ir_noop:true, got %s", resultText(okRes))
	}

	// Out-of-root control_path must be rejected.
	badArgs, _ := json.Marshal(map[string]any{
		"path":         candIR,
		"control_path": outsideIR,
	})
	badRes := s.callTool("diag_ir", badArgs)
	if badRes["isError"] != true {
		t.Fatalf("expected out-of-root control_path rejected, got %v", badRes)
	}

	// Directory lookup must discover .maca_asm lowered assembly artifacts.
	macaDir := filepath.Join(root, "maca-cache")
	if err := os.MkdirAll(macaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	macaAsm := filepath.Join(macaDir, "baseline_bin.maca_asm")
	if err := os.WriteFile(macaAsm, []byte("// xcore1020 dlink-asm\n.text\nv_fma_f32 v0, v1, v2, v3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	dirArgs, _ := json.Marshal(map[string]any{"path": macaDir})
	dirRes := s.callTool("diag_ir", dirArgs)
	if dirRes["isError"] != false {
		t.Fatalf("diag_ir directory lookup failed to discover .maca_asm: %v", dirRes)
	}

	// A directory with several kinds must give the one closest to the machine code, not the first by name.
	if err := os.WriteFile(filepath.Join(macaDir, "a.ttgir"), []byte("module {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ar := tools.ArtifactResolver{ResolvePath: s.resolvePath, ResolveReadPath: s.resolveReadPath}
	if text, err := ar.ReadIR(context.Background(), "", macaDir, "", false); err != nil || !strings.Contains(text, "xcore1020") {
		t.Fatalf("directory lookup must prefer the assembly: %q, %v", text, err)
	}
	// The format of the request wins over the closeness to the machine code.
	if text, err := ar.ReadIR(context.Background(), "", macaDir, "ttgir", false); err != nil || text != "module {}\n" {
		t.Fatalf("directory lookup for ttgir = %q, %v", text, err)
	}
	if text, err := ar.ReadIR(context.Background(), "", macaDir, "ptx", false); err == nil {
		t.Fatalf("a directory without PTX answered a PTX request with %q", text)
	}
	// Focused+NoFinish mode must offer static verifier and compiler diag tools.
	for _, toolName := range []string{"lint", "lint_and_check_patch", "diag_compiler"} {
		if !s.offers(toolName) {
			t.Fatalf("expected %s to be offered in Focused+NoFinish mode", toolName)
		}
	}
	cuPath := filepath.Join(root, "cand.cu")
	if err := os.WriteFile(cuPath, []byte("__global__ void k(float* out, int n) {\n  int idx = threadIdx.x;\n  if (idx < n) out[idx] = 1.0f;\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	lintArgs, _ := json.Marshal(map[string]any{"domain": "kernel", "path": cuPath})
	lintRes := s.callTool("lint", lintArgs)
	if lintRes["isError"] != false || !strings.Contains(resultText(lintRes), `"passed":true`) {
		t.Fatalf("focused lint(path) failed: %v", lintRes)
	}

	// Failing kernel lint report (passed=false, no tool error) must still register as an observed lint read.
	spy := &lintReadSpy{}
	s.Campaigns = spy
	badPy := filepath.Join(root, "bad.py")
	if err := os.WriteFile(badPy, []byte("import subprocess\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	badLintArgs, _ := json.Marshal(map[string]any{"domain": "kernel", "path": badPy})
	badLintRes := s.serveTool("lint", badLintArgs)
	if badLintRes["isError"] != true || !strings.Contains(resultText(badLintRes), `"passed":false`) {
		t.Fatalf("expected bad kernel lint to report passed=false, got: %v", badLintRes)
	}
	if len(spy.observed) != 1 || spy.observed[0] != "lint" {
		t.Fatalf("expected failing kernel lint to be observed, got %v", spy.observed)
	}
}
