package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestKarsiCtlGCPrunesClosedCampaignScratchAndPreservesRecordings(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	dbPath := filepath.Join(root, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.EnsureCampaign(ctx, "camp-closed", "camp-closed"); err != nil {
		t.Fatal(err)
	}
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, "camp-closed", nil, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	if err := db.EnsureCampaign(ctx, "camp-active", "camp-active"); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	closedEval := filepath.Join(root, "camp-closed", "eval")
	activeEval := filepath.Join(root, "camp-active", "eval")
	if err := os.MkdirAll(filepath.Join(closedEval, "isolate-s1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(activeEval, "isolate-s2"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(closedEval, "isolate-s1", "subset.bin"), []byte("scratch-binary"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(closedEval, "recording.jsonl"), []byte(`{"case":1}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(activeEval, "isolate-s2", "subset.bin"), []byte("active-binary"), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := run([]string{"gc", "--root", root, "--retention-days", "0"}); err != nil {
		t.Fatalf("karsi-ctl gc failed: %v", err)
	}

	if _, err := os.Stat(filepath.Join(closedEval, "isolate-s1")); !os.IsNotExist(err) {
		t.Fatalf("expected closed campaign isolate-s1 scratch dir removed, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(closedEval, "recording.jsonl")); err != nil {
		t.Fatalf("expected closed campaign recording.jsonl preserved, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(activeEval, "isolate-s2", "subset.bin")); err != nil {
		t.Fatalf("expected active campaign eval dir untouched, err=%v", err)
	}
}
