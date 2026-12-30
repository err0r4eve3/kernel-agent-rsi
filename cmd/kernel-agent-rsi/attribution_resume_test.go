package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// A settlement stopped after its decision was stored, so the session state still lists the note that it scored.
// The next submission of the real CLI must not take the note over and score it again.
func TestSubmitAfterAnInterruptedSettlement(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	if err := os.WriteFile(filepath.Join(f.root, "c1", "active_context_refs.json"), []byte(`{"pending_refs":["note:scored","note:later"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	db, err := store.Open(store.CampaignsDBPath(f.root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if ok, err := db.SettleAttribution(t.Context(), store.AttributionSettlement{SubmissionID: "c1-stopped", CampaignID: "c1",
		EffectsJSON: `{"context_refs":["note:scored"]}`}); err != nil || !ok {
		t.Fatalf("%v %v", ok, err)
	}
	var outcome map[string]any
	rep := f.judged(&outcome, kernelSource(90, ""), "quick", "root", "x")
	sub, err := db.GetSubmission(t.Context(), rep.ID)
	if err != nil || slices.Contains(sub.InjectedContext, "note:scored") || !slices.Contains(sub.InjectedContext, "note:later") {
		t.Fatalf("context %v err=%v", sub.InjectedContext, err)
	}
}
