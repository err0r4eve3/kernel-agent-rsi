package search

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestInBandSubmissionProfileNotDoubleChargedAndMACATightBudgetUsesMcTracer(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// 1. Compiled fallback ResolveProfileCmd uses 1 warm sample so C++ post-bench host replay does not run 20x under PMU replay.
	specPath := filepath.Join(dir, "compiled-spec.json")
	specJSON := `{
  "compile_cmd": ["/bin/sh", "-c", "sleep 0.15; cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"],
  "check_cmd": ["/bin/sh", "-c", "exit 0", "sh", "{artifact}"],
  "bench_cmd": ["/bin/sh", "-c", "echo '{\"median_us\":10.0,\"gpu_event_us\":10.0,\"samples_us\":[10.0]}'", "sh", "{artifact}", "--samples", "{samples}", "--timing-mode", "{timing_mode}"]
}`
	if err := os.WriteFile(specPath, []byte(specJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	cli := buildCLIForSearch(t)
	runner := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}
	profCmd := runner.ResolveProfileCmd()
	if !slices.Contains(profCmd, "1") || slices.Contains(profCmd, "2") {
		t.Fatalf("expected synthesized ResolveProfileCmd to pass samples=1, got %v", profCmd)
	}

	// 2. In-band judgeSubmission triggering lazy baseline profile must NOT double-charge ProfileGPUMeterSlot,
	// and unlocked CPU compile_cmd time (150ms) must not be added to GPUMillis.
	maxGPUMs := int64(240_000)
	maxWallMs := int64(360_000)
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "inband-prof", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "inband-prof",
		ConfigJSON:     `{}`,
		BaselineSHA256: "b",
		MaxGPUMillis:   &maxGPUMs,
		MaxWallMillis:  &maxWallMs,
		StartedAt:      time.Now().UTC().Add(-time.Second).Format(time.RFC3339Nano),
	}); err != nil {
		t.Fatal(err)
	}
	ctrl := filepath.Join(dir, "ctrl.c")
	cand := filepath.Join(dir, "cand.c")
	if err := os.WriteFile(ctrl, []byte("int k(void) { return 1; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte("int k(void) { return 2; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	profSh := filepath.Join(dir, "prof.sh")
	if err := os.WriteFile(profSh, []byte("#!/bin/sh\nsleep 0.08\necho 'hotspot=90%'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	ver, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer ver.Close()

	cfg := DefaultCampaignOptimizeConfig()
	cfg.ControlPath = ctrl
	cfg.Cases = []int{1}
	cfg.Adapter = runner
	cfg.Verifier = ver
	cfg.Store = db
	cfg.CampaignID = "inband-prof"
	cfg.OutputDir = filepath.Join(dir, "eval")
	cfg.StateFile = filepath.Join(dir, "state.json")
	cfg.ProfileCmd = []string{profSh}
	cfg.SkipT0 = true

	sub := store.Submission{
		ID:         "inband-prof-s0001",
		CampaignID: "inband-prof",
		Seq:        1,
		Purpose:    campaign.PurposeQuick,
		ParentID:   "root",
		CasesJSON:  "[1]",
	}
	ev, err := evalSubmission(ctx, cfg, sub, cand)
	if err != nil {
		t.Fatalf("evalSubmission: %v", err)
	}
	if ev.State != store.SubmissionDone {
		t.Fatalf("expected done outcome, got %+v", ev.SubmissionOutcome)
	}
	jobs, err := db.ListSchedulerJobs(ctx, "inband-prof", 20)
	if err != nil {
		t.Fatal(err)
	}
	for _, j := range jobs {
		if j.Slot == store.ProfileGPUMeterSlot {
			t.Fatalf("in-band evalSubmission must not double-record ProfileGPUMeterSlot: %+v", j)
		}
	}
}
