package search

import (
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func timedSubmission(purpose, result string, took, lockWait time.Duration) store.Submission {
	start := time.Date(2026, 12, 28, 13, 0, 0, 0, time.UTC)
	return store.Submission{
		Purpose: purpose, State: store.SubmissionDone, ResultJSON: result, GPULockWaitMillis: lockWait.Milliseconds(),
		StartedAt: start.Format(time.RFC3339Nano), FinishedAt: start.Add(took + lockWait).Format(time.RFC3339Nano),
	}
}

// The numbers are the decisions of real mla_paged_decode campaigns on one RX 7900 XTX (2026-12-28).
func TestScoreReserveOnRecordedCampaigns(t *testing.T) {
	sec := func(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }
	for _, tc := range []struct {
		name            string
		left            float64
		won, lost       []float64
		quick           float64
		late, skipQuick bool
	}{
		{name: "kbab3-r1 s0010 ran out of time", left: 19.8, won: []float64{31.2, 28.2, 25.5, 26.6}, quick: 6.6, late: true},
		{name: "kbab3-r3 s0007 ran out of time", left: 11.4, won: []float64{30.3}, quick: 7.8, late: true},
		{name: "kbab3m-r1 s0011 won", left: 44.2, won: []float64{26.8, 25.0, 24.8, 24.5}, quick: 6.9},
		{name: "kbab3-r1 s0009 left room for a score only", left: 27.3, won: []float64{31.2, 28.2, 25.5, 26.6}, quick: 6.6, skipQuick: true},
		{name: "a slow losing score blocks nobody", left: 40, won: []float64{26.5, 24.4}, lost: []float64{44.2, 66.1}, quick: 7.5},
		{name: "no accepted score yet", left: 1, lost: []float64{44.2}, quick: 7.5},
	} {
		subs := []store.Submission{timedSubmission(campaign.PurposeQuick, `{"verdict":"PASS_FASTER"}`, sec(tc.quick), 0)}
		for _, s := range tc.won {
			subs = append(subs, timedSubmission(campaign.PurposeScore, `{"verdict":"GAIN","accepted":true}`, sec(s), time.Minute))
		}
		for _, s := range tc.lost {
			subs = append(subs, timedSubmission(campaign.PurposeScore, `{"verdict":"REGRESSION_VS_PARENT","accepted":false}`, sec(s), 0))
		}
		b := scoreReserve{left: sec(tc.left)}
		b.score, b.quick = fastestEval(subs)
		if b.tooLate() != tc.late || b.skipQuick() != tc.skipQuick {
			t.Errorf("%s: tooLate=%v skipQuick=%v, want %v %v (%+v)", tc.name, b.tooLate(), b.skipQuick(), tc.late, tc.skipQuick, b)
		}
	}
}

func TestMicroCardQueryNamesSpills(t *testing.T) {
	const card = "karsi::amd.gfx1100.triton.dynamic-ktile-vs-static-range-spill"
	kbs, err := kb.Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	ask := func(family, result string) (string, []kb.SearchHit) {
		sub := store.Submission{Family: family, Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: result}
		verdict, stage, diag := parseSubmissionDiag(sub)
		q := microCardQuery(sub, verdict, stage, diag, nil)
		return q, kbs.SearchWithOptions(q, kb.SearchOptions{
			Limit: 4, RequireArch: "gfx1100", HoldoutTask: "mla_paged_decode", Stage: "refine", DominantBound: "REGISTER_OR_SRAM_SPILL",
			PreferBackends: []string{"triton", "rocm", "generic"}, ExcludeBackends: []string{"maca", "cuda"},
		})
	}
	// Families of recorded steps that were correct, slower, and spilled.
	for _, family := range []string{"kchunk256", "num_warps_16_latency_hiding", ""} {
		q, hits := ask(family, `{"verdict":"PASS_SLOWER_THAN_PARENT","n_spills":1300,"n_regs":256}`)
		if len(hits) == 0 || hits[0].ID != card {
			t.Errorf("family %q: query %q does not lead to the spill card: %+v", family, q, hits)
		}
	}
	for name, result := range map[string]string{
		"no spill":     `{"verdict":"PASS_SLOWER_THAN_PARENT","n_spills":0,"n_regs":96}`,
		"wrong result": `{"verdict":"FAIL_CHECK","n_spills":3780,"errors":["max_abs_err=3.656"]}`,
	} {
		if q, _ := ask("kchunk256", result); strings.Contains(q, "spill") {
			t.Errorf("%s: query %q must not ask for spill cards", name, q)
		}
	}
}

// The service must apply the reserve on every way to a score: auto-promotion, an explicit score, and a quick run near the end.
func TestSubmitKeepsTimeForTheScore(t *testing.T) {
	dir := t.TempDir()
	svc, base := newLongEffTestService(t, dir, `
def eval_latency_for_case(src, c):
    for mark, us in (("CAND_D", 50.0), ("CAND_C", 60.0), ("CAND_B", 70.0), ("CAND_A", 80.0)):
        if mark in src:
            return us
    return 100.0
`)
	ctx, wall, zero := t.Context(), int64(600), 0
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp", Baseline: base, MaxWallSeconds: &wall}); err != nil {
		t.Fatal(err)
	}
	src, err := os.ReadFile(base)
	if err != nil {
		t.Fatal(err)
	}
	submit := func(mark, purpose string, auto bool) (SubmissionReply, error) {
		t.Helper()
		path := filepath.Join(dir, mark+".py")
		if err := os.WriteFile(path, []byte(strings.ReplaceAll(string(src), "return x\n", "return x + 0  # "+mark+"\n")+"\n"+mark+" = 1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{Campaign: "camp", Path: path, Parent: "root", Purpose: purpose, AutoPromote: auto, WaitSeconds: &zero})
		if err != nil {
			return SubmissionReply{}, err
		}
		return raw.(SubmissionReply), nil
	}
	finish := func(id string) SubmissionReply {
		t.Helper()
		if err := svc.Worker(ctx, "camp", "w-"+id); err != nil {
			t.Fatal(err)
		}
		raw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "camp", Submission: id, WaitSeconds: &zero})
		if err != nil {
			t.Fatal(err)
		}
		return raw.(SubmissionReply)
	}
	edit := func(query string, args ...any) {
		t.Helper()
		db, err := store.Open(filepath.Join(svc.Root, "campaigns.db"))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		if err := db.WithTx(ctx, func(c *sql.Conn) error { _, err := c.ExecContext(ctx, query, args...); return err }); err != nil {
			t.Fatal(err)
		}
	}
	setLeft := func(left time.Duration) {
		edit(`UPDATE campaign_contracts SET started_at = ?`, time.Now().Add(left-600*time.Second).UTC().Format(time.RFC3339Nano))
	}
	took := func(id string, d time.Duration) {
		now := time.Now().UTC()
		edit(`UPDATE campaign_submissions SET started_at = ?, finished_at = ? WHERE id = ?`, now.Add(-d).Format(time.RFC3339Nano), now.Format(time.RFC3339Nano), id)
	}

	first, err := submit("CAND_A", campaign.PurposeScore, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := finish(first.ID); !strings.Contains(string(got.Result), `"accepted":true`) {
		t.Fatalf("setup: the first score must be accepted, got %s", got.Result)
	}
	took(first.ID, 300*time.Second)

	quick, err := submit("CAND_B", campaign.PurposeQuick, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := finish(quick.ID); !strings.Contains(got.NextStep, "purpose=score") {
		t.Fatalf("with time left a quick winner must be sent to score, got %q", got.NextStep)
	}

	setLeft(200 * time.Second)
	third, err := submit("CAND_C", campaign.PurposeQuick, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := finish(third.ID); !strings.Contains(got.NextStep, "Too late for another score") {
		t.Fatalf("a quick winner must not be sent to a score that cannot finish: %q", got.NextStep)
	}
	// A repeated source is intercepted, and that reply must not send the agent to another direction either.
	late, err := submit("CAND_C", campaign.PurposeQuick, true)
	if err != nil {
		t.Fatal(err)
	}
	if late.Purpose != campaign.PurposeQuick || late.State != store.SubmissionDone || resultVerdict(store.Submission{ResultJSON: string(late.Result)}) != "PASS_FASTER" || !strings.Contains(late.NextStep, "Too late for another score") {
		t.Fatalf("a score that cannot finish must not be promoted: %+v", late)
	}
	for _, h := range late.ToolHints() {
		if strings.Contains(h, `purpose="score"`) {
			t.Fatalf("hint still asks for a score: %q", h)
		}
	}
	if _, err := submit("CAND_B", campaign.PurposeScore, false); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("an explicit score must be refused too, got %v", err)
	}
	if again, err := submit("CAND_A", campaign.PurposeScore, false); err != nil || again.ID != first.ID {
		t.Fatalf("a finished score must still be readable: %+v %v", again.ID, err)
	}

	edit(`UPDATE campaign_submissions SET started_at = ?, finished_at = ? WHERE purpose = 'quick'`,
		time.Now().Add(-60*time.Second).UTC().Format(time.RFC3339Nano), time.Now().UTC().Format(time.RFC3339Nano))
	setLeft(330 * time.Second)
	direct, err := submit("CAND_D", campaign.PurposeQuick, true)
	if err != nil {
		t.Fatal(err)
	}
	if direct.Purpose != campaign.PurposeScore {
		t.Fatalf("with room for a score only, the quick run must be skipped: %+v", direct.SubmissionView)
	}
}
