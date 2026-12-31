package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Events and jobs of other work must not hide the row that a decision needs.
func TestDecisionsSeeRowsBehindManyNewerOnes(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for _, tc := range []struct {
		status, summary string
		want            bool
	}{{"pass", "k: bottleneck=memory", true}, {"warn", "k: bottleneck=memory", true}, {"warn", "", false}, {"pass", " ", false}, {"fail", "", false}} {
		db, err := store.Open(":memory:")
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		o := &openCampaign{Ledger: &campaign.Ledger{ID: "camp", DB: db}}
		record := func(camp, id, st, summary string) {
			t.Helper()
			if _, err := db.RecordProbeEvent(ctx, store.ProbeEvent{CampaignID: camp, ProbeID: id, Kind: "profiler", Status: st, Metrics: map[string]any{"summary": summary}}); err != nil {
				t.Fatal(err)
			}
		}
		record("other", "prof-nsys", "pass", "k")
		if o.hasPassingVendorProfiler(ctx) {
			t.Fatal("a profiler run of another campaign counted")
		}
		record("camp", "prof-ncu", tc.status, tc.summary)
		for i := 0; i < 80; i++ {
			record("camp", "control-readiness", "pass", "ok")
		}
		if got := o.hasPassingVendorProfiler(ctx); got != tc.want {
			t.Errorf("status %s, summary %q: vendor profiler works = %v, want %v", tc.status, tc.summary, got, tc.want)
		}
	}

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	job := func(id, state string, n int) {
		t.Helper()
		ts := fmt.Sprintf("2026-12-31T00:00:%02dZ", n)
		if err := db.UpsertSchedulerJob(ctx, store.SchedulerJob{JobID: id, CampaignID: "camp", Kind: "gpu", State: state, CreatedAt: ts, UpdatedAt: ts}); err != nil {
			t.Fatal(err)
		}
	}
	job("camp-s0001-screen", "QUEUED", 0)
	job("camp-s0003-screen", "QUEUED", 1)
	job("camp-s0003-screen-2", "RUNNING", 2)
	for i := 0; i < 20; i++ {
		job(fmt.Sprintf("camp-s0002-%d", i), "SUCCEEDED", 10+i)
	}
	for sub, want := range map[string]bool{"camp-s0001": true, "camp-s0002": false, "camp-s0003": false, "camp-s000": false, "camp_s0001": false} {
		if got := submissionWaitingForGPUSlot(ctx, db, "camp", sub); got != want {
			t.Errorf("%s waits for the GPU = %v, want %v", sub, got, want)
		}
	}
}

// refuseWrites makes every insert into table fail, as a full disk or a damaged index would.
func refuseWrites(t *testing.T, db *store.DB, table string) {
	t.Helper()
	if _, err := db.Raw().Exec(`CREATE TRIGGER refuse_` + table + ` BEFORE INSERT ON ` + table + ` BEGIN SELECT RAISE(ABORT, 'refused'); END`); err != nil {
		t.Fatal(err)
	}
}

func wantFriction(t *testing.T, db *store.DB, campaignID, signature string) {
	t.Helper()
	frs, err := db.ListFrictions(context.Background(), campaignID)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range frs {
		if f.Signature == signature {
			return
		}
	}
	t.Errorf("no friction %q in %+v", signature, frs)
}

// A file that the campaign could not seal has no tamper protection, so the ledger must say so.
func TestUnsealedWorkloadsAreReported(t *testing.T) {
	t.Parallel()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	refuseWrites(t, db, "sealed_manifests")
	dir := filepath.Join(t.TempDir(), "camp")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	spec := filepath.Join(filepath.Dir(dir), "adapter-spec.json")
	if err := os.WriteFile(spec, []byte(`{"inspect_workloads_cmd": ["/bin/sh", "-c", "echo '{\"cases\":[{\"case\":1,\"tensors\":[]}]}'"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := OptimizeConfig{
		Cases:         []int{1},
		DeviceIndices: []int{992},
		Adapter:       &adapter.Runner{BridgeCmd: []string{"kernel-agent-rsi", "adapter-cmd", "--spec", spec}},
	}
	if err := inspectOnce(context.Background(), db, "camp", cfg, dir); err != nil {
		t.Fatal(err)
	}
	wantFriction(t, db, "camp", "inspect:seal_workloads_failed")
}

// The close epoch reads the pruned winner through its submission. When that link cannot be stored, the caller
// must learn of it, and the other records must still be written.
func TestPrunedSourceRecordsReportEachFailure(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	kept := filepath.Join(t.TempDir(), "kept.cu")
	if err := os.WriteFile(kept, []byte("pruned"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, broken := range []string{"", "campaign_sources", "sealed_manifests"} {
		db, err := store.Open(":memory:")
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp"}); err != nil {
			t.Fatal(err)
		}
		if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "camp", ConfigJSON: "{}", BaselineSHA256: "abc"}); err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ReserveSubmission(ctx, store.Submission{ID: "camp-s0001", CampaignID: "camp", DedupKey: "k", Purpose: "score", SourceSHA256: "a", CasesJSON: "[1]"}); err != nil {
			t.Fatal(err)
		}
		if broken != "" {
			refuseWrites(t, db, broken)
		}
		if err := recordPrunedSource(ctx, db, "camp", "camp-s0001", kept, "f00d", "pruned"); (err != nil) != (broken != "") {
			t.Errorf("broken table %q: error = %v", broken, err)
		}
		sub, err := db.GetSubmission(ctx, "camp-s0001")
		if err != nil || sub.PrunedSourceSHA256 != "f00d" {
			t.Errorf("broken table %q: pruned source %q, err %v", broken, sub.PrunedSourceSHA256, err)
		}
	}
}
