package search

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestROCmRedlineAndHardwareFactsClarity(t *testing.T) {
	cus := uint64(96)
	warp := uint64(32)
	l2 := uint64(67108864)
	arch := &verify.ArchSpec{
		Name:         "gfx1100",
		NumCUs:       &cus,
		WarpSize:     &warp,
		L2CacheBytes: &l2,
	}
	cfg := OptimizeConfig{
		ControlPath: "reference.py",
		ArchSpec:    arch,
		LintPolicy:  &verify.PreflightPolicy{Language: "triton", TargetBackend: "rocm"},
	}
	redlines := strings.Join(buildT0Redlines(cfg), " ")
	if !strings.Contains(redlines, "NVIDIA PTX inline_asm_elementwise is forbidden") || !strings.Contains(redlines, "AMDGCN inline_asm_elementwise") {
		t.Fatalf("expected ROCm redlines to distinguish banned NVIDIA PTX from legal AMDGCN SFU intrinsics, got: %s", redlines)
	}
	facts := strings.Join(buildHardwareFacts(arch), " ")
	if !strings.Contains(facts, "loop-free 1D/2D aligned static grids") {
		t.Fatalf("expected hardware facts to advise loop-free static grids for elementwise ops, got: %s", facts)
	}
}

func TestQuickEligibleForAutoPromote(t *testing.T) {
	if !quickEligibleForAutoPromote(store.Submission{ResultJSON: `{"verdict":"PASS_FASTER"}`}) {
		t.Fatal("PASS_FASTER must be eligible for auto_promote")
	}
	if !quickEligibleForAutoPromote(store.Submission{ResultJSON: `{"verdict":"PASS_SLOWER_ON_TAIL","all_cases":true,"parent_speedup":1.045}`}) {
		t.Fatal("all_cases PASS_SLOWER_ON_TAIL with >=1.02x parent_speedup must be eligible for paired T2 score check")
	}
	if quickEligibleForAutoPromote(store.Submission{ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT","all_cases":true,"parent_speedup":0.95}`}) {
		t.Fatal("PASS_SLOWER_THAN_PARENT must NOT auto-promote")
	}
	if quickEligibleForAutoPromote(store.Submission{ResultJSON: `{"verdict":"FAIL_CHECK"}`}) {
		t.Fatal("FAIL_CHECK must NOT auto-promote")
	}
}

func TestExportVerifiesChampionSHA256(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	if err := os.MkdirAll(filepath.Join(root, "c1", "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	goodSrc := "def forward(x):\n    return x\n"
	goodSHA := hashContent(goodSrc)
	srcFile := filepath.Join(root, "c1", "sources", goodSHA+".py")
	if err := os.WriteFile(srcFile, []byte(goodSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c1", Name: "c1", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c1",
		ConfigJSON:     `{"optimize":{"control_path":"ref.py","cases":[1]}}`,
		BaselineSHA256: goodSHA,
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID:   "c1",
		DedupKey:     "confirm-1",
		Purpose:      store.PurposeConfirm,
		ParentID:     "c1-s0001",
		ParentSHA256: goodSHA,
		SourceSHA256: goodSHA,
		SourceExt:    ".py",
		State:        store.SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	resJSON := `{"verdict":"CONFIRMED","champion":"c1-s0001","source_sha256":"` + goodSHA + `","source_path":"` + srcFile + `","gain_vs_baseline_pct":50.0,"in_loop_gain_pct":51.0}`
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: resJSON}); err != nil {
		t.Fatal(err)
	}
	champ := "c1-s0001"
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, "c1", &champ, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	db.Close()

	svc := &CampaignService{
		Root:    root,
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) { return spec.Optimize, func() {}, nil },
	}
	outPath := filepath.Join(dir, "exported.py")
	rep, err := svc.Export(ctx, "c1", outPath)
	if err != nil || rep.SourceSHA256 != goodSHA {
		t.Fatalf("valid Export failed: rep=%+v err=%v", rep, err)
	}

	// Corrupting the stored source file must fail closed on SHA-256 verification!
	if err := os.WriteFile(srcFile, []byte("def forward(x):\n    return x + 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	corruptPath := filepath.Join(dir, "corrupt.py")
	if _, err := svc.Export(ctx, "c1", corruptPath); err == nil || !errors.Is(err, campaign.ErrTampered) || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("expected Export to reject corrupted source file with ErrTampered, got err=%v", err)
	}
	if _, statErr := os.Stat(corruptPath); !os.IsNotExist(statErr) {
		t.Fatalf("expected corrupt export destination not to be created, statErr=%v", statErr)
	}
	_ = tools.CampaignSubmitArgs{AutoPromote: true}
}
