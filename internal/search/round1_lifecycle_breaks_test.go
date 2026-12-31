package search

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestStopSearchPreservesActiveConfirmSubmission(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	campDir := filepath.Join(root, "c1")
	basePath := filepath.Join(root, "base.c")
	sealPath := filepath.Join(root, "judge.sh")
	if err := os.WriteFile(basePath, []byte("int f(int x) { return x; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sealPath, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	l, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID:           "c1",
		Dir:          campDir,
		BaselinePath: basePath,
		SealFiles:    []string{sealPath},
		ConfigJSON:   "{}",
	})
	if err != nil {
		t.Fatalf("StartLedger: %v", err)
	}
	l.WorkerCmd = []string{"/bin/sh", "-c", "sleep 2"}

	quickSub, _, err := l.Submit(ctx, campaign.SubmitRequest{
		SourceBytes: []byte("int f(int x) { return x + 1; }\n"),
		SourceExt:   ".c",
		Purpose:     campaign.PurposeQuick,
		ParentID:    "root",
	})
	if err != nil {
		t.Fatalf("Submit quick: %v", err)
	}
	confirmSub, _, err := l.Submit(ctx, campaign.SubmitRequest{
		SourceBytes:  []byte("int f(int x) { return x + 2; }\n"),
		SourceExt:    ".c",
		Purpose:      store.PurposeConfirm,
		ParentID:     "root",
		ExemptReason: "confirm_retest",
	})
	if err != nil {
		t.Fatalf("Submit confirm: %v", err)
	}

	if err := l.StopSearch(ctx, "stopped by campaign_finish"); err != nil {
		t.Fatalf("StopSearch: %v", err)
	}
	gotQuick, err := db.GetSubmission(ctx, quickSub.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotQuick.State != store.SubmissionVoid {
		t.Fatalf("expected non-confirm quick submission voided by StopSearch, got state=%q", gotQuick.State)
	}
	gotConfirm, err := db.GetSubmission(ctx, confirmSub.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotConfirm.State == store.SubmissionVoid {
		t.Fatalf("expected active/queued confirm submission preserved by StopSearch, got voided: %+v", gotConfirm)
	}

	// Full Stop (used by abandon=true) must void confirm too.
	if err := l.Stop(ctx, "abandoned"); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	gotConfirmAfterAbandon, err := db.GetSubmission(ctx, confirmSub.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotConfirmAfterAbandon.State != store.SubmissionVoid {
		t.Fatalf("expected full Stop to void confirm submission on abandon, got state=%q", gotConfirmAfterAbandon.State)
	}
}

func TestSynthesizableVerdictAllowsMixedGainAndNoisyCase(t *testing.T) {
	t.Parallel()
	sub := store.Submission{
		Purpose: campaign.PurposeScore,
		State:   store.SubmissionDone,
		ResultJSON: `{
			"verdict": "NOISY",
			"stage": "T2",
			"corner_checks_passed": true,
			"cases": [
				{"case": 1, "verdict": "GAIN", "baseline_us": 100, "candidate_us": 50},
				{"case": 2, "verdict": "NOISY", "baseline_us": 100, "candidate_us": 98}
			]
		}`,
	}
	if !isSynthesizableSubmissionVerdict(sub, 2) {
		t.Fatal("expected mixed GAIN+NOISY correctness-passing score specialist to be synthesizable")
	}
}

func TestResolveCandidateIRPathVirtualRefs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	campDir := filepath.Join(root, "cir")
	basePath := filepath.Join(root, "base.cu")
	sealPath := filepath.Join(root, "judge.sh")
	baseBytes := []byte("__global__ void k(float* x) { x[0] = 1.0f; }\n")
	if err := os.WriteFile(basePath, baseBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sealPath, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	l, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID:           "cir",
		Dir:          campDir,
		BaselinePath: basePath,
		SealFiles:    []string{sealPath},
		ConfigJSON:   "{}",
	})
	if err != nil {
		t.Fatalf("StartLedger: %v", err)
	}
	l.WorkerCmd = idleWorkerCmd // one that ends at once is recorded while the test removes its directory

	candBytes := []byte("__global__ void k(float* x) { x[0] = 2.0f; }\n")
	sub, _, err := l.Submit(ctx, campaign.SubmitRequest{
		SourceBytes: candBytes,
		SourceExt:   ".cu",
		Purpose:     campaign.PurposeQuick,
		ParentID:    "root",
	})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}

	baseCache := filepath.Join(campDir, "eval", "shared-caches", "cache-"+hashContent(string(baseBytes))[:16])
	candCache := filepath.Join(campDir, "eval", "shared-caches", "cache-"+sub.SourceSHA256[:16])
	if err := os.MkdirAll(baseCache, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(candCache, 0o755); err != nil {
		t.Fatal(err)
	}
	baseIR := filepath.Join(baseCache, "kern.ptx")
	candIR := filepath.Join(candCache, "kern.ptx")
	if err := os.WriteFile(baseIR, []byte(".entry k() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candIR, []byte(".entry k() { ret; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	svc := &CampaignService{Root: root, Campaign: "cir", LauncherFinishes: true}
	gotRoot, matched, err := svc.ResolveCandidateIRPath(ctx, "cir", "baseline")
	if err != nil || !matched || gotRoot != baseIR {
		t.Fatalf("ResolveCandidateIRPath(baseline)=(%q, %v, %v), want %q", gotRoot, matched, err, baseIR)
	}
	gotSub, matched, err := svc.ResolveCandidateIRPath(ctx, "cir", sub.ID)
	if err != nil || !matched || gotSub != candIR {
		t.Fatalf("ResolveCandidateIRPath(%s)=(%q, %v, %v), want %q", sub.ID, gotSub, matched, err, candIR)
	}
	_, matched, err = svc.ResolveCandidateIRPath(ctx, "cir", "not_a_submission")
	if err != nil || matched {
		t.Fatalf("expected unknown bare token to fall back (matched=false, err=nil), got matched=%v err=%v", matched, err)
	}
}
