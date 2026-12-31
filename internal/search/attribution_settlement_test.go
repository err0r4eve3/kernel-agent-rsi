package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// settlementFixture opens (or reopens) the ledger of campaign "c" under root.
func settlementFixture(t *testing.T, root string) (*CampaignService, *openCampaign) {
	t.Helper()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	dir := filepath.Join(root, "c")
	for _, d := range []string{dir, store.MemoryDir(root), store.RSIDir(root)} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return &CampaignService{Root: root}, &openCampaign{Ledger: &campaign.Ledger{ID: "c", Dir: dir, DB: db}}
}

func finishedScore(t *testing.T, o *openCampaign, sha, result string, cited, shown []string) store.Submission {
	t.Helper()
	ctx := context.Background()
	sub, _, err := o.DB.ReserveSubmission(ctx, store.Submission{CampaignID: "c", DedupKey: sha, Purpose: campaign.PurposeScore,
		SourceSHA256: sha, SourceExt: ".cu", EvidenceRefs: cited, InjectedContext: shown})
	if err == nil {
		_, err = o.DB.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: result})
	}
	if err == nil {
		sub, err = o.DB.GetSubmission(ctx, sub.ID)
	}
	if err != nil {
		t.Fatal(err)
	}
	return sub
}

func usageOf(t *testing.T, root, key string) memory.UsageStat {
	t.Helper()
	stats, err := (&memory.Store{Root: store.MemoryDir(root)}).UsageStats()
	if err != nil {
		t.Fatal(err)
	}
	return stats[key]
}

// The process dies at every point between two writes. The next settlement finishes the work, and every counter
// has the outcome exactly once.
func TestInterruptedSettlementIsDeliveredOnce(t *testing.T) {
	const result = `{"verdict":"INCORRECT","stage":"check"}`
	ctx := context.Background()
	if root := os.Getenv("KARSI_SETTLE_CHILD_ROOT"); root != "" {
		settlementStep = func(step string) {
			if step == os.Getenv("KARSI_SETTLE_CHILD_STOP") {
				os.Exit(9)
			}
		}
		svc, o := settlementFixture(t, root)
		sub, err := o.DB.GetSubmission(ctx, os.Getenv("KARSI_SETTLE_CHILD_SUB"))
		if err != nil {
			t.Fatal(err)
		}
		svc.settleSubmissionAttribution(ctx, o, sub)
		return
	}
	t.Parallel()
	for _, stop := range []string{"decision", "session", "usage", "evicted", "ratchet"} {
		t.Run(stop, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			svc, o := settlementFixture(t, root)
			if err := o.DB.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
				t.Fatal(err)
			}
			if err := o.DB.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", BaselineSHA256: "b", ConfigJSON: "{}"}); err != nil {
				t.Fatal(err)
			}
			if err := o.DB.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{Action: "add", Scope: "global", Section: "tiling", Content: "tiles"}}); err != nil {
				t.Fatal(err)
			}
			bullets, err := o.DB.ListActivePlaybookBullets(ctx, "global", 1)
			if err != nil || len(bullets) != 1 {
				t.Fatalf("%v %v", bullets, err)
			}
			// One more failure evicts the first card.
			if err := writeRatchetFile(store.RatchetPoolPath(store.RSIDir(root)), []rsi.RatchetItem{
				{ID: "dying", Trials: rsi.DefaultRatchetMinTrials - 1}, {ID: "sound", Trials: 10, Passes: 9}}); err != nil {
				t.Fatal(err)
			}
			sub := finishedScore(t, o, "sha", result, []string{"kb:dying", "kb:sound", "note:n", bullets[0].ID}, nil)

			cmd := exec.Command(os.Args[0], "-test.run=^TestInterruptedSettlementIsDeliveredOnce$")
			cmd.Env = append(os.Environ(), "KARSI_SETTLE_CHILD_ROOT="+root, "KARSI_SETTLE_CHILD_STOP="+stop, "KARSI_SETTLE_CHILD_SUB="+sub.ID)
			out, err := cmd.CombinedOutput()
			var exit *exec.ExitError
			if !errors.As(err, &exit) || exit.ExitCode() != 9 {
				t.Fatalf("the child did not stop at %q: %v\n%s", stop, err, out)
			}

			reason := "test"
			if err := o.DB.UpdateCampaignProgress(ctx, "c", nil, 0, "closed", &reason); err != nil {
				t.Fatal(err)
			}
			settled := func() bool {
				t.Helper()
				rep, err := svc.Audit(ctx, "c")
				if err != nil {
					t.Fatal(err)
				}
				raw, _ := json.Marshal(rep)
				if !strings.Contains(string(raw), "undelivered_outcomes=") {
					t.Fatalf("no attribution check in %s", raw)
				}
				return strings.Contains(string(raw), "undelivered_outcomes=0")
			}
			if settled() {
				t.Error("the audit accepts an undelivered outcome")
			}
			sub, err = o.DB.GetSubmission(ctx, sub.ID)
			if err != nil || sub.SettledAt == "" {
				t.Fatalf("the decision is not stored: %+v %v", sub, err)
			}
			if stop == "usage" { // campaign finish on the closed campaign
				if err := svc.resumeLearning(ctx, o); err != nil {
					t.Fatal(err)
				}
			}
			var wg sync.WaitGroup
			for range 4 { // several readers of the result at once
				wg.Go(func() { svc.settleSubmissionAttribution(ctx, o, sub) })
			}
			wg.Wait()
			if !settled() {
				t.Error("the audit still reports an undelivered outcome")
			}

			if u := usageOf(t, root, "note:n"); u.HarmfulCount != 1 || u.HelpfulCount != 0 {
				t.Errorf("note usage %+v", u)
			}
			pool, err := readRatchetFile(store.RatchetPoolPath(store.RSIDir(root)))
			if err != nil {
				t.Fatal(err)
			}
			gone, err := readRatchetFile(store.RatchetEvictedPath(store.RSIDir(root)))
			if err != nil {
				t.Fatal(err)
			}
			trials := map[string]int{}
			for _, it := range pool {
				trials[it.ID] = it.Trials
			}
			if len(gone) != 1 || gone[0].ID != "dying" || gone[0].Trials != rsi.DefaultRatchetMinTrials ||
				len(pool) != 2 || trials["sound"] != 11 || trials["note:n"] != 1 {
				t.Errorf("pool %+v, evicted %+v", pool, gone)
			}
			after, err := o.DB.ListActivePlaybookBullets(ctx, "global", 1)
			if err != nil || len(after) != 1 || after[0].HarmfulCount != bullets[0].HarmfulCount+1 {
				t.Errorf("bullet %+v err=%v", after, err)
			}
			evs, err := o.DB.ListRSIEvents(ctx)
			evictions := 0
			for _, ev := range evs {
				if ev.Kind == "evict" && ev.SubjectID == "dying" {
					evictions++
				}
			}
			if err != nil || evictions != 1 {
				t.Errorf("%d eviction events, err=%v", evictions, err)
			}
			st, err := loadSessionAttribution(o.Dir)
			if err != nil || !st.CreditedSHAs["sha"] {
				t.Errorf("session state %+v err=%v", st, err)
			}
		})
	}
}

// A search result that the agent only saw keeps its counters. One that it opened or cited gets the outcome.
func TestOnlyAdoptedMemoryIsScored(t *testing.T) {
	t.Parallel()
	hits := extractRecallResultRefs(`{"hits":[{"layer":"note","id":"n.md"},{"layer":"episode","id":"e"}]}`)
	read := extractRecallResultRefs(`{"item":{"layer":"note","id":"n.md"}}`)
	for _, tc := range []struct {
		name         string
		cited, shown []string
		scored       []string
	}{
		{"search only", nil, append(slices.Clone(hits), "kb_hit:k"), nil},
		{"opened by ID", nil, append(slices.Clone(hits), read...), []string{"note:n"}},
		{"cited after a search", []string{"ep:e"}, hits, []string{"ep:e"}},
		{"one cited and one opened", []string{"ep:e"}, append(slices.Clone(hits), read...), []string{"note:n", "ep:e"}},
		{"bare IDs as the tools print them", []string{"n.md", "e", "k"}, append(slices.Clone(hits), "kb_hit:k"), []string{"note:n", "ep:e", "k"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			svc, o := settlementFixture(t, root)
			if err := o.DB.CreateCampaign(t.Context(), store.Campaign{ID: "c", State: "active"}); err != nil {
				t.Fatal(err)
			}
			if err := o.DB.CreateCampaignContract(t.Context(), store.CampaignContract{CampaignID: "c", BaselineSHA256: "b", ConfigJSON: "{}"}); err != nil {
				t.Fatal(err)
			}
			svc.settleSubmissionAttribution(t.Context(), o, finishedScore(t, o, "sha", `{"verdict":"GAIN","gain_vs_baseline_pct":20}`, tc.cited, tc.shown))
			_, pool, err := kb.LoadRatchetFilter(store.RSIDir(root))
			if err != nil {
				t.Fatal(err)
			}
			for _, id := range []string{"note:n", "ep:e", "k"} {
				want := slices.Contains(tc.scored, id)
				if _, got := pool[id]; got != want {
					t.Errorf("%s in the ratchet pool: %v, want %v", id, got, want)
				}
				if got := usageOf(t, root, id).HelpfulCount == 1; id != "k" && got != want {
					t.Errorf("%s counted as helpful: %v, want %v", id, got, want)
				}
			}
		})
	}
}

// A gain without references still sets the best result that later gains are compared with.
func TestUncitedGainMovesTheBest(t *testing.T) {
	t.Parallel()
	st := sessionAttributionState{CreditedSHAs: map[string]bool{}, QuickTentativeRefs: map[string][]string{}}
	score := func(sha, result string, cited ...string) settlementEffects {
		_, eff, _ := decideSettlement(&st, "c", store.Submission{ID: sha, Purpose: campaign.PurposeScore, SourceSHA256: sha, EvidenceRefs: cited, ResultJSON: result}, "GAIN", "T2")
		st.apply(eff)
		return eff
	}
	score("a", `{"gain_vs_baseline_pct":30}`)
	if eff := score("b", `{"gain_vs_baseline_pct":12}`, "note:n"); len(eff.MemoryKeys) != 0 {
		t.Errorf("a gain below the best was credited: %+v", eff)
	}
}

// T0 says why it refused a kernel. A misspelled name is no fault of the advice that the kernel followed, a broken rule is.
func TestAdviceIsNotBlamedForAMisspelledName(t *testing.T) {
	t.Parallel()
	for message, blamed := range map[string]bool{
		"undefined-name: `q` is read here before its first assignment at line 58":            false,
		"graph-capture-host-sync: '.item()' triggers device-to-host sync and breaks Capture": true,
	} {
		raw, err := json.Marshal(map[string]any{"error_stage": "lint", "lint_result": map[string]any{"errors": []map[string]any{{"rule_id": "KP21", "severity": "error", "line": 9, "message": message}}}})
		if err != nil {
			t.Fatal(err)
		}
		sub := store.Submission{ID: "s", State: store.SubmissionDone, Purpose: campaign.PurposeQuick, SourceSHA256: "sha", ZeroGPUT0: true, EvidenceRefs: []string{"pb-1"}, ResultJSON: string(raw)}
		verdict, stage, diag := parseSubmissionDiag(sub)
		if verdict != "REJECTED_T0" || !strings.Contains(diag, message) {
			t.Errorf("the diagnosis lost the reason: %s %q", verdict, diag)
		}
		st := sessionAttributionState{CreditedSHAs: map[string]bool{}, QuickTentativeRefs: map[string][]string{}}
		if d, _, _ := decideSettlement(&st, "c", sub, verdict, stage); (len(d.Playbook) > 0) != blamed {
			t.Errorf("%s: want blamed=%v, got %+v", message, blamed, d.Playbook)
		}
	}
}

func TestSearchHitsDoNotPushOutAnOpenedNote(t *testing.T) {
	t.Parallel()
	ctx, dir := t.Context(), t.TempDir()
	if err := addPendingSessionRefs(ctx, dir, "", "note:read"); err != nil {
		t.Fatal(err)
	}
	for i := range 2 * maxPendingRefs {
		if err := addPendingSessionRefs(ctx, dir, "", fmt.Sprintf("note_hit:%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	st, err := loadSessionAttribution(dir)
	if err != nil || len(st.PendingRefs) != maxPendingRefs || !slices.Contains(st.PendingRefs, "note:read") {
		t.Fatalf("%v err=%v", st.PendingRefs, err)
	}
}

// Campaign A evicts a card and stops before the confirmation. Campaign B scores the card again. When A repeats its
// delivery, the new entry must not get the old outcome too.
func TestRepeatedDeliveryLeavesARestartedCardAlone(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	if err := writeRatchetFile(store.RatchetPoolPath(dir), []rsi.RatchetItem{{ID: "k", Trials: rsi.DefaultRatchetMinTrials - 1}}); err != nil {
		t.Fatal(err)
	}
	for _, step := range []struct {
		delivery string
		evicted  int
	}{{"a", 1}, {"b", 0}, {"a", 1}} {
		out, err := updateRatchetPool(t.Context(), dir, step.delivery, []string{"k"}, false)
		if err != nil || len(out) != step.evicted {
			t.Fatalf("delivery %s evicted %v, want %d, err=%v", step.delivery, out, step.evicted, err)
		}
	}
	pool, err := readRatchetFile(store.RatchetPoolPath(dir))
	if err != nil || len(pool) != 1 || pool[0].Trials != 1 {
		t.Fatalf("pool %+v err=%v", pool, err)
	}
}

// Delivery "a" stops between the evicted file and the pool. Another delivery comes first, then "a" repeats.
func TestInterruptedEvictionIsFinishedByAnyDelivery(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	old := rsi.RatchetItem{ID: "k", Trials: rsi.DefaultRatchetMinTrials - 1, Deliveries: []string{"old"}}
	gone := old
	gone.Trials, gone.Deliveries, gone.EvictedBy = old.Trials+1, []string{"old", "a"}, "a"
	if err := errors.Join(writeRatchetFile(store.RatchetPoolPath(dir), []rsi.RatchetItem{old}),
		writeRatchetFile(store.RatchetEvictedPath(dir), []rsi.RatchetItem{gone})); err != nil {
		t.Fatal(err)
	}
	for _, d := range []struct {
		id     string
		passed bool
	}{{"b", true}, {"a", false}} {
		if _, err := updateRatchetPool(t.Context(), dir, d.id, []string{"k", "other"}, d.passed); err != nil {
			t.Fatal(err)
		}
	}
	pool, err := readRatchetFile(store.RatchetPoolPath(dir))
	if err != nil || len(pool) != 2 || pool[0].Trials != 1 || pool[0].Passes != 1 || pool[1].Trials != 2 {
		t.Errorf("pool %+v err=%v", pool, err)
	}
	after, err := readRatchetFile(store.RatchetEvictedPath(dir))
	if err != nil || len(after) != 1 || after[0].Trials != rsi.DefaultRatchetMinTrials {
		t.Errorf("evicted %+v err=%v", after, err)
	}
}

// The engine puts pairs, bullets and experiences into the prompt. Each one is printed with the ID that a
// submission cites, and it is scored only when a submission cites it.
func TestPushedExperienceIsScoredOnlyWhenCited(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"shown", "cited", "cited in the quick run"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			ctx, root := t.Context(), t.TempDir()
			svc, o := settlementFixture(t, root)
			if err := o.DB.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
				t.Fatal(err)
			}
			if err := o.DB.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", BaselineSHA256: "b", ConfigJSON: "{}"}); err != nil {
				t.Fatal(err)
			}
			pair, err := o.DB.PromoteGain(ctx, store.GainPromotion{CampaignID: "old", EvidenceID: "e", PairOnly: true, Pair: store.SlowFastPair{
				BottleneckTag: "tiling", ArchTag: "sm_89", BeforeSlice: "a", AfterSlice: "b", Verified: true, MonotoneAllShapes: true}})
			if err != nil || !pair.PairAdded {
				t.Fatalf("%+v err=%v", pair, err)
			}
			if err := o.DB.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{Action: "add", Scope: "global", Section: "tiling", Content: "On [sm_89] tiling, widen the tile."}}); err != nil {
				t.Fatal(err)
			}
			if err := o.DB.PutExperience(ctx, store.ExperienceEntry{ID: "x", TaskID: "t", Title: "tile", Summary: "sm_89 tiling", Tags: "sm_89 tiling"}); err != nil {
				t.Fatal(err)
			}
			lh := newLongHorizonEngine(ctx, o.DB, "", "sm_89", 0) // across campaigns, as when this one has nothing yet
			text := lh.RecallForMode(ctx, "tiling", "q2")
			refs := filterVisibleExperienceRefs(text, recalledSessionRefs(lh))
			if len(refs) != 3 {
				t.Fatalf("want a pair, a bullet and an experience, got %v in\n%s", refs, text)
			}
			for _, ref := range refs {
				if !strings.Contains(text, " "+ref+" ") && !strings.Contains(text, " "+ref+"]") {
					t.Errorf("the prompt does not print %s:\n%s", ref, text)
				}
			}

			var cited []string
			switch mode {
			case "cited":
				cited = refs
			case "cited in the quick run":
				svc.settleSubmissionAttribution(ctx, o, store.Submission{ID: "q", CampaignID: "c", Purpose: campaign.PurposeQuick, State: store.SubmissionDone,
					SourceSHA256: "sha", EvidenceRefs: refs, ResultJSON: `{"verdict":"PASS_FASTER"}`})
			}
			svc.settleSubmissionAttribution(ctx, o, finishedScore(t, o, "sha", `{"verdict":"INCORRECT","stage":"check"}`, cited, refs))

			want := 1
			if mode == "shown" {
				want = 0
			}
			var fails, harmful int
			if err := o.DB.Raw().QueryRowContext(ctx, `SELECT (SELECT consecutive_fails FROM slow_fast_pairs WHERE id = ?), (SELECT harmful_count FROM playbook_bullets WHERE scope = 'global')`,
				pair.PairID).Scan(&fails, &harmful); err != nil {
				t.Fatal(err)
			}
			pool, err := readRatchetFile(store.RatchetPoolPath(store.RSIDir(root)))
			if err != nil {
				t.Fatal(err)
			}
			if fails != want || harmful != want || len(pool) != want || want == 1 && pool[0].ID != "exp:x" {
				t.Errorf("pair failures %d, bullet harmful %d, pool %+v, want %d of each", fails, harmful, pool, want)
			}
		})
	}
}
