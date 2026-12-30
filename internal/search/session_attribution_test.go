package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Four processes update the two shared files at once. Each update must survive.
func TestSharedStateFilesKeepEveryUpdateAcrossProcesses(t *testing.T) {
	const procs, rounds = 4, 15
	if dir := os.Getenv("KARSI_STATE_CHILD_DIR"); dir != "" {
		id := os.Getenv("KARSI_STATE_CHILD_ID")
		for i := range rounds {
			if _, err := updateRatchetPool(context.Background(), dir, fmt.Sprintf("%s-%d", id, i), []string{"card"}, true); err != nil {
				t.Fatal(err)
			}
			if err := updateSessionAttribution(context.Background(), dir, func(st *sessionAttributionState) {
				st.CreditedSHAs[fmt.Sprintf("%s-%d", id, i)] = true
			}); err != nil {
				t.Fatal(err)
			}
		}
		return
	}
	t.Parallel()
	dir := t.TempDir()
	var cmds []*exec.Cmd
	for i := range procs {
		cmd := exec.Command(os.Args[0], "-test.run=^"+t.Name()+"$")
		cmd.Env = append(os.Environ(), "KARSI_STATE_CHILD_DIR="+dir, fmt.Sprintf("KARSI_STATE_CHILD_ID=%d", i))
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		cmds = append(cmds, cmd)
	}
	for _, cmd := range cmds {
		if err := cmd.Wait(); err != nil {
			t.Error(err)
		}
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ratchet_pool.json"))
	if err != nil {
		t.Fatal(err)
	}
	var pool []rsi.RatchetItem
	if err := json.Unmarshal(raw, &pool); err != nil || len(pool) != 1 || pool[0].Trials != procs*rounds {
		t.Errorf("ratchet pool = %s, want %d trials (err=%v)", raw, procs*rounds, err)
	}
	st, err := loadSessionAttribution(dir)
	if err != nil || len(st.CreditedSHAs) != procs*rounds {
		t.Errorf("credited sources = %d, want %d (err=%v)", len(st.CreditedSHAs), procs*rounds, err)
	}
}

func TestContextRefsStayWithTheWorkerThatReadThem(t *testing.T) {
	t.Parallel()
	ctx, dir := context.Background(), t.TempDir()
	add := func(worker string, refs ...string) {
		t.Helper()
		if err := addPendingSessionRefs(ctx, dir, worker, refs...); err != nil {
			t.Fatal(err)
		}
	}
	submit := func(worker, sha string) []string {
		t.Helper()
		refs, err := contextRefsForSubmission(ctx, dir, worker, sha, nil)
		if err != nil {
			t.Fatal(err)
		}
		return refs
	}
	add("1", "kb:one")
	add("2", "kb:two")
	if got := submit("2", "sha-2"); !slices.Equal(got, []string{"kb:two"}) {
		t.Fatalf("worker 2 submitted with %v", got)
	}
	got := submit("1", "sha-1")
	if !slices.Equal(got, []string{"kb:one"}) {
		t.Fatalf("worker 1 submitted with %v", got)
	}

	// Worker 1 reads on while its submission runs. Settlement clears only what the submission carried.
	add("1", "kb:later")
	if err := updateSessionAttribution(ctx, dir, func(st *sessionAttributionState) { st.consume("sha-1", got) }); err != nil {
		t.Fatal(err)
	}
	if got := submit("1", "sha-3"); !slices.Equal(got, []string{"kb:later"}) {
		t.Fatalf("worker 1 continues with %v", got)
	}
	// Workers 3 and 4 submit the same source, one after the other. Whichever submission settles, neither
	// may carry its settled refs into its next one.
	add("3", "kb:three")
	add("4", "kb:four")
	submit("3", "sha-same")
	four := submit("4", "sha-same")
	if err := updateSessionAttribution(ctx, dir, func(st *sessionAttributionState) { st.consume("sha-same", four) }); err != nil {
		t.Fatal(err)
	}
	if got := submit("4", "sha-5"); len(got) != 0 {
		t.Fatalf("worker 4 carries settled refs again: %v", got)
	}
	if got := submit("3", "sha-6"); !slices.Equal(got, []string{"kb:three"}) {
		t.Fatalf("worker 3 lost refs that no submission settled: %v", got)
	}
	if got := submit("2", "sha-4"); !slices.Equal(got, []string{"kb:two"}) {
		t.Fatalf("worker 2 lost its refs: %v", got)
	}
}

// One submission scores each bullet at most once, whichever way the bullet reached it and however many
// processes settle it.
func TestSettlementScoresEachBulletOnce(t *testing.T) {
	t.Parallel()
	const helpful = `{"verdict":"GAIN","gain_vs_baseline_pct":30.0}`
	for _, tc := range []struct {
		name            string
		cited, recalled bool
		want            int
	}{{"cited", true, false, 1}, {"only recalled", false, true, 0}, {"cited and recalled", true, true, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, dir := context.Background(), t.TempDir()
			db, err := store.Open(filepath.Join(dir, "campaigns.db"))
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			if err := db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{Action: "add", Scope: "global", Section: "tiling", Content: "tiles"}}); err != nil {
				t.Fatal(err)
			}
			bullet := func() store.PlaybookBullet {
				t.Helper()
				b, err := db.ListActivePlaybookBullets(ctx, "global", 10)
				if err != nil || len(b) != 1 {
					t.Fatalf("bullets %+v err=%v", b, err)
				}
				return b[0]
			}
			before := bullet()
			svc := &CampaignService{Root: dir}
			o := &openCampaign{Ledger: &campaign.Ledger{ID: "c", Dir: dir, DB: db}}
			settle := func(id, sha, result string) {
				t.Helper()
				var cited []string
				if tc.cited {
					cited = []string{before.ID}
				}
				if tc.recalled {
					svc.recordSessionRefs(ctx, dir, before.ID)
				}
				refs, err := contextRefsForSubmission(ctx, dir, "", sha, cited)
				if err != nil {
					t.Fatal(err)
				}
				// The evaluation also writes its step record. It must not score.
				r := &optimizeRun{campaignID: "c", outDir: dir}
				r.cfg.Store = db
				r.appendAttribution(ctx, AttributionRecord{Kind: "screen", StepID: id, ParentID: "p", EvidenceRefs: cited, Verdict: "GAIN", Valid: true, DeltaVsParentPct: 2})
				sub := store.Submission{ID: id, CampaignID: "c", Purpose: campaign.PurposeScore, State: store.SubmissionDone,
					SourceSHA256: sha, EvidenceRefs: cited, InjectedContext: refs, ResultJSON: result}
				svc.settleSubmissionAttribution(ctx, o, sub) // the evaluation worker
				svc.settleSubmissionAttribution(ctx, o, sub) // the client that waited for the result
			}
			settle("s1", "sha-1", helpful)
			if got := bullet().HelpfulCount - before.HelpfulCount; got != tc.want {
				t.Fatalf("a new best scored %d times, want %d", got, tc.want)
			}
			settle("s2", "sha-2", `{"verdict":"GAIN","gain_vs_baseline_pct":12.0}`)
			if got := bullet().HelpfulCount - before.HelpfulCount; got != tc.want {
				t.Fatalf("a gain below the best scored too: +%d, want +%d", got, tc.want)
			}
		})
	}
}

// A cited pair is scored by every decided outcome: a small loss counts against it, and a gain below the
// best clears the count.
func TestEveryDecidedOutcomeScoresTheCitedPair(t *testing.T) {
	t.Parallel()
	ctx, dir := t.Context(), t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	res, err := db.PromoteGain(ctx, store.GainPromotion{CampaignID: "old", EvidenceID: "e", PairOnly: true, Pair: store.SlowFastPair{
		BottleneckTag: "tiling", BeforeSlice: "a", AfterSlice: "b", Verified: true, MonotoneAllShapes: true}})
	if err != nil || !res.PairAdded {
		t.Fatalf("%+v err=%v", res, err)
	}
	svc := &CampaignService{Root: dir}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c", Dir: dir, DB: db}}
	for i, step := range []struct {
		result string
		fails  int
	}{
		{`{"verdict":"GAIN","gain_vs_baseline_pct":30}`, 0},
		{`{"verdict":"REGRESSION","gain_vs_baseline_pct":-3}`, 1},
		{`{"verdict":"NOISY"}`, 1},
		{`{"verdict":"REGRESSION","gain_vs_baseline_pct":-2}`, 2},
		{`{"verdict":"GAIN","gain_vs_baseline_pct":12}`, 0},
	} {
		id := fmt.Sprintf("s%d", i)
		svc.settleSubmissionAttribution(ctx, o, store.Submission{ID: id, CampaignID: "c", Purpose: campaign.PurposeScore, State: store.SubmissionDone,
			SourceSHA256: id, EvidenceRefs: []string{fmt.Sprintf("pair:%d", res.PairID)}, ResultJSON: step.result})
		var fails int
		if err := db.Raw().QueryRowContext(ctx, `SELECT consecutive_fails FROM slow_fast_pairs WHERE id = ?`, res.PairID).Scan(&fails); err != nil {
			t.Fatal(err)
		}
		if fails != step.fails {
			t.Errorf("after %s: %d failures in a row, want %d", step.result, fails, step.fails)
		}
	}
}
