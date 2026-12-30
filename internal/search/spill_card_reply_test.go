package search

import (
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// A reply carries at most tools.MaxToolHints hints. The card must be one of them, and only a card that the agent
// received may be credited.
func TestSpillCardReachesTheAgent(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	svc, base := newLongEffTestService(t, dir, `
def eval_latency_for_case(src, c):
    return 150.0 if "SLOW" in src else 100.0
`)
	kbs, err := kb.Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	connect := svc.Connect
	svc.Connect = func(spec CampaignSpec) (OptimizeConfig, func(), error) {
		cfg, done, err := connect(spec)
		cfg.KBStore = kbs
		return cfg, done, err
	}
	ctx, zero := t.Context(), 0
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp", Baseline: base}); err != nil {
		t.Fatal(err)
	}
	src, err := os.ReadFile(base)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "slow.py")
	if err := os.WriteFile(path, []byte(strings.ReplaceAll(string(src), "return x\n", "return x + 0\n")+"\nSLOW = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{Campaign: "camp", Path: path, Parent: "root", Purpose: campaign.PurposeQuick, Family: "kchunk256", WaitSeconds: &zero})
	if err != nil {
		t.Fatal(err)
	}
	id := raw.(SubmissionReply).ID
	if err := svc.Worker(ctx, "camp", "w1"); err != nil {
		t.Fatal(err)
	}
	db, err := store.Open(filepath.Join(svc.Root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	err = db.WithTx(ctx, func(c *sql.Conn) error {
		_, err := c.ExecContext(ctx, `UPDATE campaign_submissions SET result_json = json_set(result_json, '$.n_spills', 1300, '$.n_regs', 256) WHERE id = ?`, id)
		return err
	})
	db.Close()
	if err != nil {
		t.Fatal(err)
	}
	raw, err = svc.Result(ctx, tools.CampaignResultArgs{Campaign: "camp", Submission: id, WaitSeconds: &zero})
	if err != nil {
		t.Fatal(err)
	}
	hints := raw.(SubmissionReply).ToolHints()
	all := strings.Join(hints, "\n")
	wantCardID := "karsi::amd.gfx1100.triton.dynamic-ktile-vs-static-range-spill"
	if !strings.Contains(all, "PRIORITY SPILL FIX") || !strings.Contains(all, "[Micro-KB "+wantCardID+"]") {
		t.Fatalf("the reply must carry the spill warning and the spill card, got %d hints:\n%s", len(hints), all)
	}
	// Verify session attribution credits ONLY the card that actually reached the agent in ToolHints,
	// and never credits any Micro-KB card that was evicted or not shown.
	st, err := loadSessionAttribution(filepath.Join(svc.Root, "camp"))
	if err != nil {
		t.Fatalf("loadSessionAttribution: %v", err)
	}
	wantRef := "kb_hit:" + wantCardID
	seenWant := false
	for _, ref := range st.PendingRefs {
		if ref == wantRef {
			seenWant = true
		}
		if cardID, ok := strings.CutPrefix(ref, "kb_hit:"); ok {
			if !strings.Contains(all, cardID) {
				t.Fatalf("unshown Micro-KB card %q was credited in PendingRefs (%v) despite not appearing in ToolHints:\n%s", cardID, st.PendingRefs, all)
			}
		}
	}
	if !seenWant {
		t.Fatalf("expected shown spill card %q to be credited in PendingRefs, got %v", wantRef, st.PendingRefs)
	}
}

func TestCreditedHintSurvivesAFullList(t *testing.T) {
	t.Parallel()
	got := withLastHint([]string{"a", "b", "c"}, "card")
	if len(got) != tools.MaxToolHints || got[0] != "a" || got[len(got)-1] != "card" {
		t.Fatalf("got %v", got)
	}
	// Verify dropped hint ("c") is excluded from returned hints so only visible cards can be attributed.
	for _, h := range got {
		if h == "c" {
			t.Fatalf("expected evicted hint \"c\" to be dropped from bounded hint list, got %v", got)
		}
	}
}
