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
	smem := uint64(65536)
	l2 := uint64(67108864)
	arch := &verify.ArchSpec{
		Name:                          "gfx1100",
		NumCUs:                        &cus,
		WarpSize:                      &warp,
		MaxSharedMemPerWorkgroupBytes: &smem,
		L2CacheBytes:                  &l2,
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
	if !strings.Contains(redlines, "tensor.stride") || !strings.Contains(redlines, "strided_view") {
		t.Fatalf("expected T0 redlines to call out explicit tensor.stride for non-contiguous strided_view inputs, got: %s", redlines)
	}
	facts := strings.Join(buildHardwareFacts(arch), " ")
	if !strings.Contains(facts, "loop-free 1D/2D aligned static grids") {
		t.Fatalf("expected hardware facts to advise loop-free static grids for elementwise ops, got: %s", facts)
	}
	if !strings.Contains(facts, "max_smem/CTA=64 KiB") || !strings.Contains(facts, "Shared/LDS hard ceiling: 64 KiB") {
		t.Fatalf("expected hardware facts to expose 64 KiB CTA shared/LDS ceiling, got: %s", facts)
	}
}

func TestExtractSubmissionCaseLatenciesAndRootBaseFromScoreLedger(t *testing.T) {
	cases := []int{1, 8, 23}
	quickJSON := `{"all_cases":true,"case_us":"1:1114.7us 8:1917.5us 23:3621.9us"}`
	lats := extractSubmissionCaseLatencies(quickJSON, cases)
	if len(lats) != 3 || lats[1] != 1114.7 || lats[8] != 1917.5 || lats[23] != 3621.9 {
		t.Fatalf("expected inline quick case_us string parsed, got %+v", lats)
	}
	scoreJSON := `{"verdict":"REGRESSION","cases":[{"case":1,"verdict":"GAIN","baseline_us":2350.0,"candidate_us":500.0},{"case":8,"verdict":"GAIN","baseline_us":3850.0,"candidate_us":1900.0},{"case":23,"verdict":"REGRESSION","baseline_us":3400.0,"candidate_us":3550.0}]}`
	rb := extractRootBaseFromSubmissions([]store.Submission{{
		Purpose:    campaign.PurposeScore,
		State:      store.SubmissionDone,
		ResultJSON: scoreJSON,
	}}, cases)
	if len(rb) != 3 || rb[1] != 2350.0 || rb[23] != 3400.0 {
		t.Fatalf("expected rootBase extracted from rejected mixed score cases, got %+v", rb)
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
	if _, err := db.InsertReview(ctx, store.Review{
		CampaignID: "c1", Kind: "claim", TargetID: champ,
		Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true,
	}); err != nil {
		t.Fatal(err)
	}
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
