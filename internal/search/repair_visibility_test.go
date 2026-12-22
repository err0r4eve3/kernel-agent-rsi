package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const repairParent = "def f(x):\n    for i in range(4):\n        y = load(x, i)\n        acc(y)\n    return y\n"

// The history only keeps {"hashline_count":1}, so the repair request itself must show what the
// failed edit produced, with anchors that really apply to the text the edits are matched against.
func TestRepairShowsBrokenCandidateWithUsableAnchors(t *testing.T) {
	first := ProposalResponse{HashlineEdits: []patch.HashlineOp{{
		Op: "replace", StartLine: 2, StartHash: patch.ComputeLineHash("for i in range(4):"),
		EndLine: 4, EndHash: patch.ComputeLineHash("acc(y)"), Content: "    ys = load2d(x\n    y = ys[-1]",
	}}}
	broken, _, err := materializeProposal(repairParent, "", first)
	if err != nil {
		t.Fatal(err)
	}
	s := NewPrefixSessionWithOptions("sys", repairParent, 0, 8, true)
	s.CommitPrepared(s.Prepare(DeltaInput{ParentID: "root"}, repairParent, nil), CompactAssistantJSON(first))
	turn := s.Prepare(DeltaInput{ParentID: "root", RepairAttempt: 1, BrokenSource: broken, DiagnosticTrace: "unclosed '('"}, repairParent, nil)
	for _, want := range []string{"+    ys = load2d(x", "-        acc(y)", "edits against the broken candidate"} {
		if !strings.Contains(turn.Delta, want) {
			t.Fatalf("repair request lacks %q:\n%s", want, turn.Delta)
		}
	}
	ln, hash := 0, ""
	for _, row := range strings.Split(turn.Delta, "\n") {
		if anchor, text, ok := strings.Cut(row, "| "); ok && text == "    ys = load2d(x" {
			ln, hash, _ = patch.ParseHashlineAnchor(anchor)
		}
	}
	fixed, _, err := materializeProposal(repairParent, broken, ProposalResponse{HashlineEdits: []patch.HashlineOp{{
		Op: "replace", StartLine: ln, StartHash: hash, Content: "    ys = load2d(x)",
	}}})
	if err != nil || fixed != "def f(x):\n    ys = load2d(x)\n    y = ys[-1]\n    return y\n" {
		t.Fatalf("minimal fix lost the first edit: err=%v\n%s", err, fixed)
	}
}

func TestRepairEditsPreferBrokenCandidate(t *testing.T) {
	broken := strings.Replace(repairParent, "range(4)", "range(8", 1)
	// "return y" exists in both sources: applying it to the parent would silently drop the first edit.
	out, _, err := materializeProposal(repairParent, broken, ProposalResponse{Edits: []patch.EditOp{{Search: "return y", Replace: "return y + 0"}}})
	if err != nil || !strings.Contains(out, "range(8") {
		t.Fatalf("repair discarded the first edit: err=%v\n%s", err, out)
	}
	// A model that resends its whole change against the parent is still accepted.
	out, _, err = materializeProposal(repairParent, broken, ProposalResponse{Edits: []patch.EditOp{{Search: "range(4)", Replace: "range(8)"}}})
	if err != nil || !strings.Contains(out, "range(8)") {
		t.Fatalf("resent change rejected: err=%v\n%s", err, out)
	}
}

func TestRepairSaysWhenEditsWereNotApplied(t *testing.T) {
	s := NewPrefixSessionWithOptions("sys", repairParent, 0, 8, true)
	turn := s.Prepare(DeltaInput{ParentID: "root", RepairAttempt: 1, DiagnosticTrace: "edit[0]: search target not found"}, repairParent, nil)
	if !strings.Contains(turn.Delta, "NOT in effect") || strings.Contains(turn.Delta, "Broken Candidate") {
		t.Fatalf("unclear repair base:\n%s", turn.Delta)
	}
}

// Regression: a T0 rejection ended the proposal and told the model only "rejected (1 error(s))".
func TestLintRejectionNamesTheRuleAndIsRepaired(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.cu")
	src := "__global__ void k(float* o, const float* a, int n) {\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) o[i] = a[i];\n}\n"
	if err := os.WriteFile(ctrl, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(tmp, "spec.json")
	spec := `{"compile_cmd":["/bin/sh","-c","cp \"$1\" \"$2\"","sh","{source}","{artifact}"],"bench_cmd":["/bin/sh","-c","printf '{\"samples_us\":[10.0,10.0],\"pre_call_flushes\":2}\\n'"],"timeout_sec":10}`
	if err := os.WriteFile(specPath, []byte(spec), 0o644); err != nil {
		t.Fatal(err)
	}
	var repair ProposalRequest
	mock := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		to := "o[i] = a[i] * 1.0f;"
		if req.RepairAttempt == 0 {
			to = "o[i] = banned_load(a, i);"
		} else {
			repair = req
		}
		return ProposalResponse{Family: "f", CandidateSource: strings.Replace(src, "o[i] = a[i];", to, 1)}
	}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath: ctrl, Cases: []int{1}, Strategy: StrategyHillClimb, Budget: 1, MaxRepairAttempts: 1,
		Proposer: mock, Verifier: c, OutputDir: filepath.Join(tmp, "opt"), PairedProcs: 2, PairedSamples: 2, FlushBytes: 1 << 20,
		LintPolicy: &verify.PreflightPolicy{Language: "cuda", BannedSubstrings: []string{"banned_load"}},
		Adapter:    &adapter.Runner{BridgeCmd: []string{buildCLIForSearch(t), "adapter-cmd", "--spec", specPath}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if sum.RepairTries != 1 || !strings.Contains(repair.DiagnosticTrace, "line 3 ") || !strings.Contains(repair.DiagnosticTrace, "banned_load") || !strings.Contains(repair.ErrorWindow, "banned_load") {
		t.Fatalf("tries=%d diag=%q window=%q", sum.RepairTries, repair.DiagnosticTrace, repair.ErrorWindow)
	}
	if sum.Telemetry.T0LintRejects != 1 {
		t.Fatalf("expected T0LintRejects=1, got %d", sum.Telemetry.T0LintRejects)
	}
}

func TestRepairKeepsAnchorsForLargeTritonKernel(t *testing.T) {
	parent := "import torch\nclass Model:\n    def forward(self, x):\n        return x\n"
	var sb strings.Builder
	sb.WriteString("import torch\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef big_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):\n")
	for i := 0; i < 55; i++ {
		sb.WriteString("    acc = tl.load(x_ptr + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < N, other=0.0)\n")
	}
	sb.WriteString("    tl.store(out_ptr + tl.arange(0, BLOCK), acc)\n\nclass Model:\n    def forward(self, x):\n        return big_kernel_broken_tail(x)\n")
	broken := sb.String()
	if len(broken) < 4600 {
		t.Fatalf("test kernel should be >=4600 bytes, got %d", len(broken))
	}
	s := NewPrefixSessionWithOptions("sys", parent, 0, 8, true)
	turn := s.Prepare(DeltaInput{ParentID: "root", RepairAttempt: 1, BrokenSource: broken, DiagnosticTrace: "NameError: big_kernel_broken_tail"}, parent, nil)
	if !strings.Contains(turn.Delta, "big_kernel_broken_tail(x)") {
		t.Fatalf("tail of large Triton kernel was truncated in repair prompt")
	}
	foundTailAnchor := false
	for _, row := range strings.Split(turn.Delta, "\n") {
		if anchor, text, ok := strings.Cut(row, "| "); ok && strings.Contains(text, "big_kernel_broken_tail(x)") {
			if ln, hash, err := patch.ParseHashlineAnchor(anchor); err == nil && ln > 55 && hash != "" {
				foundTailAnchor = true
			}
		}
	}
	if !foundTailAnchor {
		t.Fatalf("expected usable LINE#HASH anchor for tail line of 4KB+ Triton kernel")
	}
}
