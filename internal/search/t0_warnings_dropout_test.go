package search

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSummarizeT0WarningsCapsAndDedups(t *testing.T) {
	rep := &verify.LintReport{
		Passed: true,
		Diagnostics: []verify.LintDiagnostic{
			{RuleID: "KP09", Severity: "error", Line: 10, Message: "ignored error"},
			{RuleID: "KP46", Severity: "warning", Line: 62, Message: "half-wave reduction"},
			{RuleID: "KP46", Severity: "warning", Line: 62, Message: "duplicate same line"},
			{RuleID: "KP50", Severity: "warning", Line: 260, Message: "int32 tile offset"},
			{RuleID: "KP53", Severity: "warning", Line: 622, Message: "narrow element count"},
			{RuleID: "KP54", Severity: "warning", Line: 626, Message: "lane index exceeds array"},
			{RuleID: "KP54", Severity: "warning", Line: 632, Message: "lane index exceeds array 2"},
			{RuleID: "KP54", Severity: "warning", Line: 633, Message: "capped sixth warning"},
		},
	}
	got := summarizeT0Warnings(rep, 5)
	if len(got) != 5 {
		t.Fatalf("expected 5 warnings, got %d: %+v", len(got), got)
	}
	if !strings.HasPrefix(got[0], "KP46 line 62:") || !strings.HasPrefix(got[4], "KP54 line 632:") {
		t.Fatalf("unexpected warning summaries: %+v", got)
	}
}

func TestComputeDiffHunksSupportsLargeMultiKernelCU(t *testing.T) {
	var pLines, cLines []string
	for i := 0; i < 1200; i++ {
		line := fmt.Sprintf("const float v_%d = x[%d];", i, i)
		pLines = append(pLines, line)
		if i == 300 || i == 950 {
			cLines = append(cLines, fmt.Sprintf("const float v_%d = __ldg(&x[%d]);", i, i))
		} else {
			cLines = append(cLines, line)
		}
	}
	parentSrc := strings.Join(pLines, "\n")
	candSrc := strings.Join(cLines, "\n")
	pl, cl, hunks := computeDiffHunks(parentSrc, candSrc)
	if len(hunks) != 2 {
		t.Fatalf("expected 2 diff hunks on 1200-line .cu file, got %d", len(hunks))
	}
	reverted := revertHunk(pl, cl, hunks[0])
	if !strings.Contains(reverted, "v_300 = x[300];") || !strings.Contains(reverted, "v_950 = __ldg(&x[950]);") {
		t.Fatalf("revertHunk did not cleanly revert hunk 0 while preserving hunk 1")
	}
}

func TestToolchainPropagationMACAIRAndSweepHintsAndRecentWarnings(t *testing.T) {
	cacheDir := t.TempDir()
	asmPath := filepath.Join(cacheDir, "baseline_bin.maca_asm")
	if err := os.WriteFile(asmPath, []byte("// xcore1020 dlink-asm\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := profiler.BestIRFile(cacheDir, "auto"); got != asmPath {
		t.Fatalf("BestIRFile missed .maca_asm: got %q want %q", got, asmPath)
	}

	sub := store.Submission{
		ID:         "s0001",
		Purpose:    "score",
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"GAIN","t0_warnings":["KP54 line 12: short mask"]}`,
	}
	view := summarizeSubmission(sub)
	var parsed map[string]any
	if err := json.Unmarshal(view.Result, &parsed); err != nil {
		t.Fatalf("unmarshal summarized result: %v", err)
	}
	if _, ok := parsed["t0_warnings"]; !ok {
		t.Fatalf("summarizeSubmission dropped t0_warnings: %s", string(view.Result))
	}

	sw := CampaignSweepReply{
		PromotedSubmission: &SubmissionReply{hints: []string{"promoted-hint"}},
	}
	if got := sw.ToolHints(); len(got) != 1 || got[0] != "promoted-hint" {
		t.Fatalf("CampaignSweepReply.ToolHints did not forward promoted hints: %+v", got)
	}

	// Recursive Triton cache lookup must discover nested .amdgcn and rank machine ISA above top-level .ttgir.
	tritonCache := t.TempDir()
	topTTGIR := filepath.Join(tritonCache, "k.ttgir")
	if err := os.WriteFile(topTTGIR, []byte("module { tt.func @k() {} }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	nestedDir := filepath.Join(tritonCache, "triton", "abc123")
	if err := os.MkdirAll(nestedDir, 0o755); err != nil {
		t.Fatal(err)
	}
	nestedASM := filepath.Join(nestedDir, "k.amdgcn")
	if err := os.WriteFile(nestedASM, []byte("v_fma_f32 v0, v1, v2, v3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := profiler.BestIRFile(tritonCache, "auto"); got != nestedASM {
		t.Fatalf("BestIRFile did not prefer nested .amdgcn over .ttgir: got %q want %q", got, nestedASM)
	}
}
