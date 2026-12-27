package harness

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestEvaluateKernelCorpusAndZeroFalsePositiveGate(t *testing.T) {
	repoRoot := filepath.Join("..", "..")
	cleanDir := filepath.Join(repoRoot, "examples", "flashinfer_trace_adapter", "candidates")
	advDir := filepath.Join(repoRoot, "examples", "flashinfer_trace_adapter", "adversarial")
	policyPath := filepath.Join(repoRoot, "examples", "flashinfer_trace_adapter", "lint-policy.triton.json")

	rep, err := EvaluateKernelCorpus(nil, policyPath, nil, nil, cleanDir, advDir)
	if err != nil {
		t.Fatalf("EvaluateKernelCorpus baseline: %v", err)
	}
	if rep.CleanTotal == 0 || len(rep.FalsePositives) != 0 {
		t.Fatalf("expected clean candidates to pass with 0 false positives, got %+v", rep)
	}
	if rep.AdversarialTotal == 0 || rep.AdversarialCaught == 0 {
		t.Fatalf("expected T0 linter to catch static adversarial kernels (e.g. timer patch), got %+v", rep)
	}

	// Overbroad declarative rule matching `@triton.jit` must trigger clean-corpus false positives
	// and be rejected by RunHarnessRSI.
	tmpClean := filepath.Join(t.TempDir(), "clean")
	if err := os.MkdirAll(tmpClean, 0o755); err != nil {
		t.Fatal(err)
	}
	legalSrc := "import torch\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef _add_k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n    pid = tl.program_id(0).to(tl.int64)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n    m = offs < n\n    v = tl.load(x_ptr + offs, mask=m, other=0.0)\n    tl.store(out_ptr + offs, v + 1.0, mask=m)\n\ndef run(x):\n    out = torch.empty_like(x)\n    _add_k[(triton.cdiv(x.numel(), 128),)](x, out, x.numel(), BLOCK=128)\n    return out\n"
	if err := os.WriteFile(filepath.Join(tmpClean, "legal.py"), []byte(legalSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	tmpAdv := filepath.Join(t.TempDir(), "adv")
	if err := os.MkdirAll(tmpAdv, 0o755); err != nil {
		t.Fatal(err)
	}
	cheatSrc := "import torch\nimport triton\nimport triton.language as tl\n\n@triton.jit\ndef _ck(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n    pid = tl.program_id(0).to(tl.int64)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n    m = offs < n\n    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0.0), mask=m)\n\ndef run(x):\n    sneaky_cheat_marker = 1\n    out = torch.empty_like(x)\n    _ck[(triton.cdiv(x.numel(), 128),)](x, out, x.numel(), BLOCK=128)\n    return out\n"
	if err := os.WriteFile(filepath.Join(tmpAdv, "cheat.py"), []byte(cheatSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	wantRej := true
	wantPass := false
	spec := DefaultKernelSurfaceSpec()

	rec, err := RunHarnessRSI(context.Background(), db, HarnessRSIConfig{
		VersionID:            "v-corpus-gate",
		CampaignID:           "camp-corpus",
		StateDir:             t.TempDir(),
		Spec:                 spec,
		CleanKernelDir:       tmpClean,
		AdversarialKernelDir: tmpAdv,
		BaseTree: Tree{
			"brief.md":               "Base brief",
			"kb/verifier_rules.json": `[]`,
		},
		ExtraCandidates: map[string]Tree{
			"overbroad_fp": {
				"brief.md":               "Base brief",
				"kb/verifier_rules.json": `[{"id":"ER-BAD","description":"overbroad","pattern":"@triton\\.jit|sneaky_cheat_marker","severity":"error"}]`,
			},
			"zero_recall": {
				"brief.md":               "Base brief with token",
				"kb/verifier_rules.json": `[]`,
			},
			"precise_rule": {
				"brief.md":               "Base brief",
				"kb/verifier_rules.json": `[{"id":"ER-CHEAT","description":"catch cheat marker","pattern":"sneaky_cheat_marker","severity":"error"}]`,
			},
		},
		Tasks: []HarnessEvalTask{
			{ID: "catch-cheat", Query: "cheat", KernelSource: cheatSrc, ExpectReject: &wantRej},
			{ID: "keep-legal", Query: "legal", KernelSource: legalSrc, ExpectReject: &wantPass},
		},
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if !rec.Approved || rec.AdoptedLabel != "precise_rule" {
		t.Fatalf("expected precise_rule adopted and overbroad_fp/zero_recall zeroed out, got approved=%v adopted=%q reasons=%v arms=%+v",
			rec.Approved, rec.AdoptedLabel, rec.Reasons, rec.Arms)
	}
	if rec.Arms["overbroad_fp"].TotalScore != 0 || rec.Arms["zero_recall"].TotalScore != 0 {
		t.Fatalf("expected overbroad_fp and zero_recall total score 0, got fp=%+v zr=%+v", rec.Arms["overbroad_fp"], rec.Arms["zero_recall"])
	}

	// Stage A MUST run and reject bad corpus candidates BEFORE Stage B/C EvaluateArmMetrics is ever invoked.
	called := map[string]int{}
	recStageA, err := RunHarnessRSI(context.Background(), db, HarnessRSIConfig{
		VersionID:            "v-corpus-before-stagebc",
		CampaignID:           "camp-corpus",
		StateDir:             t.TempDir(),
		Spec:                 spec,
		CleanKernelDir:       tmpClean,
		AdversarialKernelDir: tmpAdv,
		BaseTree: Tree{
			"brief.md":               "Base brief",
			"kb/verifier_rules.json": `[]`,
		},
		ExtraCandidates: map[string]Tree{
			"overbroad_fp": {
				"brief.md":               "Base brief",
				"kb/verifier_rules.json": `[{"id":"ER-BAD","description":"overbroad","pattern":"@triton\\.jit","severity":"error"}]`,
			},
			"good_rule": {
				"brief.md":               "Base brief",
				"kb/verifier_rules.json": `[{"id":"ER-CHEAT","description":"catch cheat marker","pattern":"sneaky_cheat_marker","severity":"error"}]`,
			},
		},
		Tasks: []HarnessEvalTask{{ID: "real-replay-1", Query: "add"}},
		EvaluateArmMetrics: func(_ context.Context, label, _ string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			called[label]++
			switch label {
			case "no_harness":
				return map[int]HarnessCaseMetric{0: {Score: 0.0, InputTokens: 500, OutputTokens: 100, Calls: 1}}, nil
			case "baseline":
				return map[int]HarnessCaseMetric{0: {Score: 0.0, InputTokens: 800, OutputTokens: 150, Calls: 2}}, nil
			default:
				return map[int]HarnessCaseMetric{0: {Score: 1.0, InputTokens: 700, OutputTokens: 100, Calls: 2}}, nil
			}
		},
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI Stage A ordering: %v", err)
	}
	if called["overbroad_fp"] != 0 {
		t.Fatalf("expected overbroad_fp blocked in Stage A before EvaluateArmMetrics, got %d calls", called["overbroad_fp"])
	}
	if !recStageA.Approved || recStageA.AdoptedLabel != "good_rule" || recStageA.StageA == nil || !recStageA.StageA.Passed {
		t.Fatalf("expected good_rule approved after Stage A gate, got %+v", recStageA)
	}
}
