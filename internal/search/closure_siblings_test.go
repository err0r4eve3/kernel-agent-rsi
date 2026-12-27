package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestEagleStudyIDSeparatesGridsAndSources(t *testing.T) {
	grid := map[string][]string{"BLOCK": {"64", "128"}, "W": {"1", "2"}}
	base := eagleStudyID("sweep:c1:root", grid, "src")
	if same := eagleStudyID("sweep:c1:root", map[string][]string{"W": {"1", "2"}, "BLOCK": {"64", "128"}}, "src"); same != base {
		t.Errorf("the same sweep must resume: %s != %s", same, base)
	}
	for name, other := range map[string]string{
		"other values": eagleStudyID("sweep:c1:root", map[string][]string{"BLOCK": {"256", "512"}, "W": {"1", "2"}}, "src"),
		"other source": eagleStudyID("sweep:c1:root", grid, "src2"),
	} {
		if other == base {
			t.Errorf("%s must not reuse stored objectives", name)
		}
	}
}

func TestSanitizerDetailPutsTheSummaryFirst(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	failed := false
	raw := strings.Repeat("noise\n", 300) + "========= Invalid __global__ read of size 4\n========= ERROR SUMMARY: 1 error\n"
	got := sanitizerDetail(vc, adapter.MeasureResult{SanitizerPassed: &failed, SanitizerStderr: raw})
	if !strings.HasPrefix(got, "categories=[memcheck_oob] excerpt=") || !strings.Contains(got, "ERROR SUMMARY") {
		t.Fatalf("summary is not first: %.200s", got)
	}
}

func TestFaultIsolationObeysEvolvedRules(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	r := &optimizeRun{evolvedRules: []harness.VerifierRule{{ID: "ban", Pattern: "FORBIDDEN_TOKEN", Severity: "error", Description: "banned"}}}
	r.cfg.Verifier = vc
	p := filepath.Join(t.TempDir(), "x.c")
	// Without the rule this goes on to the adapter, which is nil here.
	got, err := r.checkSource(context.Background(), p, "int f(void) { int FORBIDDEN_TOKEN = 0; return 0; }\n", 1)
	if err != nil || got != checkUnresolved {
		t.Fatalf("got %v err=%v", got, err)
	}
	if _, err := os.Stat(p); err == nil {
		t.Fatal("a source that breaks an evolved rule must not reach the adapter")
	}
}

// closeWithClaim closes a campaign whose re-test claimed claimedPct while its raw samples show 20 %.
func closeWithClaim(t *testing.T, claimedPct float64) (*CampaignService, CampaignReport) {
	t.Helper()
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c1", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c1",
		ConfigJSON: `{"optimize":{"control_path":"ref.c","cases":[1],"memory_root":"none"}}`, BaselineSHA256: strings.Repeat("0", 64)}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{CampaignID: "c1", DedupKey: "k", Purpose: store.PurposeConfirm,
		SourceSHA256: strings.Repeat("a", 64), SourceExt: ".c", State: store.SubmissionQueued})
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "c1")
	win := filepath.Join(dir, "win.c")
	evalDir := filepath.Join(dir, "eval", "confirm-win")
	if err := os.MkdirAll(evalDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for p, content := range map[string]string{win: "int x;\n", filepath.Join(evalDir, "paired.json"): `{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]}]}`} {
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	res, _ := json.Marshal(ConfirmOutcome{Verdict: "CONFIRMED", Champion: "win", GainPct: claimedPct, SourcePath: win})
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(res)}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c1", Dir: dir, DB: db}}
	o.spec.Optimize.MemoryRoot = "none"
	if err := o.SealFiles(ctx, win); err != nil {
		t.Fatal(err)
	}
	out, err := svc.close(ctx, o, "finished")
	if err != nil {
		t.Fatal(err)
	}
	return svc, out.(CampaignReport)
}

func TestCloseWithdrawsAChampionThatRawSamplesDoNotSupport(t *testing.T) {
	ctx := context.Background()
	svc, rep := closeWithClaim(t, 45)
	if rep.Champion == nil || rep.Champion.Verdict != "NOT_SUPPORTED" || rep.LastConfirm.Verdict != "CONFIRMED" {
		t.Fatalf("champion=%+v last=%+v", rep.Champion, rep.LastConfirm)
	}
	b, err := os.ReadFile(filepath.Join(svc.Root, "c1", "report.json"))
	if err != nil || !strings.Contains(string(b), "claimed 45.00% differs from recomputed 20.00%") {
		t.Fatalf("report.json: %s err=%v", b, err)
	}
	if _, err := svc.Export(ctx, "c1", filepath.Join(t.TempDir(), "out.c")); err == nil || !strings.Contains(err.Error(), "no CONFIRMED champion") {
		t.Fatalf("an unsupported champion was exported: %v", err)
	}
	db, err := store.Open(store.CampaignsDBPath(svc.Root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if c, err := db.GetCampaign(ctx, "c1"); err != nil || c.State != "closed" || c.ChampionNodeID != nil {
		t.Fatalf("campaign row: %+v err=%v", c, err)
	}

	_, rep = closeWithClaim(t, 20)
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("a claim that the samples support was withdrawn: %+v (%s)", rep.Champion, rep.Conclusion)
	}
}
