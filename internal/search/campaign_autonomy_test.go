package search

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func TestCloseReceiptAcceptsOnlyACompleteClose(t *testing.T) {
	t.Parallel()
	good := AutonomousCloseReceipt{AuditPassed: true, CloseEpochSettled: true, DatasetDir: "d", BenchmarkSuiteBuilt: true, RetroLintPassed: true}
	if err := good.Err(); err != nil {
		t.Fatal(err)
	}
	for name, breakIt := range map[string]func(*AutonomousCloseReceipt){
		"audit":       func(r *AutonomousCloseReceipt) { r.AuditPassed = false },
		"close_epoch": func(r *AutonomousCloseReceipt) { r.CloseEpochSettled = false },
		"dataset":     func(r *AutonomousCloseReceipt) { r.BenchmarkSuiteBuilt = false },
		"retro_lint":  func(r *AutonomousCloseReceipt) { r.RetroLintPassed = false },
		"exit hook":   func(r *AutonomousCloseReceipt) { r.Warnings = []string{"exit hook failed"} },
	} {
		r := good
		breakIt(&r)
		if err := r.Err(); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: got %v", name, err)
		}
	}
}

// A close whose archive step fails must say so, also for a campaign without a gain, and finish must repair it later.
func TestFailedArchiveIsReportedAndRepaired(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	c := newStateCampaign(t)
	dataset := store.DatasetDir(c.Root)
	mustWrite(t, dataset, "not a directory")
	finish := func() AutonomousCloseReceipt {
		t.Helper()
		c.MaxWait = 5 * time.Second
		if _, err := c.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c", Abandon: true}); err != nil {
			t.Fatal(err)
		}
		rec, err := c.SettleAutonomousClose(ctx, "c")
		if err != nil {
			t.Fatal(err)
		}
		return rec
	}
	if rec := finish(); rec.CloseEpochSettled || rec.Err() == nil || !strings.Contains(rec.Err().Error(), "rsi:dataset_archive_failed") {
		t.Fatalf("the failed archive is not reported: %+v", rec)
	}
	if err := os.Remove(dataset); err != nil {
		t.Fatal(err)
	}
	if rec := finish(); !rec.CloseEpochSettled || !rec.BenchmarkSuiteBuilt {
		t.Fatalf("the second finish did not repair the close: %+v", rec)
	}
}

// The stamp of a contract belongs to one control. A receipt must not take over the stamp of another one.
func TestReceiptNeedsAContractVerifiedOnItsOwnControl(t *testing.T) {
	t.Parallel()
	c := newStateCampaign(t)
	c.MaxWait = 5 * time.Second
	if _, err := c.Finish(t.Context(), tools.CampaignFinishArgs{Campaign: "c", Abandon: true}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(c.dir, "base.c"))
	if err != nil {
		t.Fatal(err)
	}
	own := fmt.Sprintf("%x", sha256.Sum256(b))
	for sha, want := range map[string]bool{strings.Repeat("a", 64): false, own: true} {
		if _, err := harness.SaveOperatorContract(store.ContractPath(c.Root, "base"), harness.OperatorContract{Task: "base", ControlVerifiedSHA: sha,
			Preconditions: []harness.PreconditionSpec{{ID: "P1", Category: "c", Statement: "s"}}}); err != nil {
			t.Fatal(err)
		}
		if rec, err := c.SettleAutonomousClose(t.Context(), "c"); err != nil || rec.ContractPath == "" || rec.ContractVerified != want {
			t.Errorf("control %s: want verified=%v, got %+v %v", sha[:8], want, rec, err)
		}
	}
}

// Another campaign replaces the tables of the shared dataset one by one, so the check must wait for it.
func TestCloseWaitsForTheDatasetWriter(t *testing.T) {
	t.Parallel()
	c := newStateCampaign(t)
	c.MaxWait = 5 * time.Second
	if _, err := c.Finish(t.Context(), tools.CampaignFinishArgs{Campaign: "c", Abandon: true}); err != nil {
		t.Fatal(err)
	}
	dir := store.DatasetDir(c.Root)
	catalog := filepath.Join(dir, "CATALOG.json")
	good, err := os.ReadFile(catalog)
	if err != nil {
		t.Fatal(err)
	}
	unlock, err := datarsi.LockDataset(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	mustWrite(t, catalog, "half written")
	done := make(chan AutonomousCloseReceipt, 1)
	go func() {
		rec, _ := c.SettleAutonomousClose(context.WithoutCancel(t.Context()), "c")
		done <- rec
	}()
	select {
	case rec := <-done:
		t.Errorf("the close read the dataset during a write: %+v", rec)
	case <-time.After(200 * time.Millisecond):
	}
	mustWrite(t, catalog, string(good))
	unlock()
	if !t.Failed() {
		if rec := <-done; !rec.BenchmarkSuiteBuilt {
			t.Errorf("the suite was not built: %+v", rec)
		}
	}
}

// The model step of the close is optional: its failure must not fail the close, and finish must not pay for it again.
func TestFailedContractExtractionDoesNotFailTheClose(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		http.Error(w, "no", http.StatusBadRequest)
	}))
	defer srv.Close()
	c := newStateCampaign(t)
	c.MaxWait = 5 * time.Second
	c.submit(t, "tiling", 90, 9) // the judge rejects bias 9
	c.evalTo(t, store.SubmissionDone)
	t.Setenv("KARSI_LLM_BASE_URL", srv.URL)
	t.Setenv("KARSI_CONTRACT_MODEL", "m")
	t.Setenv("OPENAI_API_KEY", "")
	for range 3 {
		if _, err := c.Finish(t.Context(), tools.CampaignFinishArgs{Campaign: "c", Abandon: true}); err != nil {
			t.Fatal(err)
		}
	}
	rec, err := c.SettleAutonomousClose(t.Context(), "c")
	if err != nil || !rec.CloseEpochSettled {
		t.Errorf("the close failed: %+v %v", rec, err)
	}
	if n := calls.Load(); n != 1 {
		t.Errorf("the model was called %d times, want 1", n)
	}
}
