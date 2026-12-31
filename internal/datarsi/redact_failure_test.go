package datarsi

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// When the verifier could not redact, the export wrote text that only a few patterns had cleaned.
func TestExportFailsWhenItCannotRedact(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	trajs := []Trajectory{{EpisodeID: "ep-1", CampaignID: "c", ChainID: "ch", Verdict: "GAIN", Summary: "text"}}
	if _, err := IngestTrajectories(t.Context(), db, trajs, IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	opts := ExportArmOptions{CampaignID: "c", Arm: ArmRaw, OutPath: filepath.Join(dir, "a.jsonl")}
	if _, err := exportArm(t.Context(), db, opts, vc); err != nil {
		t.Fatal(err)
	}
	broken := filepath.Join(dir, "karsi-verify") // ends without an answer
	if err := os.WriteFile(broken, []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	bad, err := verify.NewClient(broken)
	if err != nil {
		t.Fatal(err)
	}
	for _, unable := range []*verify.Client{bad, nil} {
		if _, err := exportArm(t.Context(), db, opts, unable); err == nil {
			t.Fatal("the export passed without redaction")
		}
	}
}
