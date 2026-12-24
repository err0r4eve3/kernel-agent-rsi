package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestMaxToolWaitAndLiveSubmissionPhase(t *testing.T) {
	if MaxToolWait != 90*time.Second {
		t.Fatalf("expected MaxToolWait=90s (below 120s MCP timeout), got %v", MaxToolWait)
	}

	dir := t.TempDir()
	specPath := filepath.Join(dir, "adapter.json")
	if err := os.WriteFile(specPath, []byte(`{
		"compile_cmd": ["cc", "{source}", "-o", "{artifact}"],
		"check_cmd": ["{artifact}", "check"],
		"bench_cmd": ["{artifact}", "bench"]
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	ctrlSHA := "236faf46062a8cec087cb2584343ad158c417efc33932f8d47e4b3f115eb103f"
	candSHA := "f94a80403ec4224ef267a0051853fa461daf258cc3f2cd6e89899f70fc0451d8"

	oc := &openCampaign{
		Ledger:   &campaign.Ledger{Dir: dir},
		spec:     CampaignSpec{AdapterSpec: specPath, Optimize: OptimizeConfig{Cases: []int{2}}},
		contract: store.CampaignContract{BaselineSHA256: ctrlSHA},
	}

	started := time.Now().Add(-12 * time.Second).UTC().Format(time.RFC3339Nano)
	sub := store.Submission{
		ID:           "camp-s0001",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionQueued,
		SourceSHA256: candSHA,
		CreatedAt:    started,
	}
	if p := oc.liveSubmissionPhase(sub); p != "queued" {
		t.Fatalf("expected queued phase, got %q", p)
	}

	sub.State = store.SubmissionRunning
	sub.StartedAt = started
	// Neither baseline nor candidate compiled yet -> compiling.
	if p := oc.liveSubmissionPhase(sub); p != "compiling" {
		t.Fatalf("expected compiling phase before artifacts exist, got %q", p)
	}

	// Populate compiled artifacts for both baseline and candidate -> checking.
	sharedRoot := filepath.Join(dir, "eval", "shared-caches")
	ctrlCache := filepath.Join(sharedRoot, "cache-"+ctrlSHA[:16])
	candCache := filepath.Join(sharedRoot, "cache-"+candSHA[:16])
	if err := os.MkdirAll(ctrlCache, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(candCache, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ctrlCache, "kernel_shared"), []byte("bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(candCache, "kernel_shared"), []byte("bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if p := oc.liveSubmissionPhase(sub); p != "checking" {
		t.Fatalf("expected checking phase after compile before .ok stamp, got %q", p)
	}

	// Populate .ok check stamp -> timing_paired for score, timing for quick.
	evalState := filepath.Join(sharedRoot, ".karsi-eval-cache-"+candSHA[:16])
	if err := os.MkdirAll(evalState, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(evalState, "check-case2.ok"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	if p := oc.liveSubmissionPhase(sub); p != "timing_paired" {
		t.Fatalf("expected timing_paired phase for score after check, got %q", p)
	}
	sub.Purpose = campaign.PurposeQuick
	if p := oc.liveSubmissionPhase(sub); p != "timing" {
		t.Fatalf("expected timing phase for quick after check, got %q", p)
	}

	if el := submissionElapsedSec(sub, time.Now()); el < 10.0 {
		t.Fatalf("expected elapsed_sec >= 10.0, got %.1f", el)
	}
	_ = context.Background()
	_ = strings.TrimSpace
}
