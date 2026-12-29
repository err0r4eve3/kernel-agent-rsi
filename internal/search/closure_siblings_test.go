package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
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
	return closeWithEvidence(t, claimedPct, 80, nil)
}

// closeWithEvidence lets a test break one thing about a sound re-test of 8 pairs: tamper gets the raw samples
// before their digest is taken, and the evidence that the ledger keeps.
func closeWithEvidence(t *testing.T, claimedPct, candUs float64, tamper func(row map[string]any, ev *funnel.RetestEvidence, res *ConfirmOutcome)) (*CampaignService, CampaignReport) {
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
	base, src := strings.Repeat("0", 64), hashContent("int x;\n")
	var pairs [][]float64
	var env []any
	for range 8 {
		pairs = append(pairs, []float64{100, candUs})
		env = append(env, map[string]any{"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0})
	}
	row := map[string]any{"case": 1, "mode": "public", "timing_mode": "warm", "evidence_schema": "kernel-agent-rsi-paired/v1",
		"control_source_sha256": base, "candidate_source_sha256": src, "correct": true, "native_preflight_passed": true,
		"control_native_signature": "a", "candidate_native_signature": "b", "native_changed_between_preflight_and_timing": false,
		"control_cache_dir": "x", "candidate_cache_dir": "y",
		"schedule": funnel.BalancedOrder(8), "pairs_us": pairs, "cold_protocols": map[string]any{"control": env, "candidate": env},
		"environment_protocols": map[string]any{"control": env, "candidate": env}}
	ev := &funnel.RetestEvidence{ControlSHA256: base, CandidateSHA256: src, Mode: "public", TimingMode: "warm", PlannedPairs: 8,
		Pairs: map[int]int{1: 8}, StopReason: "full_plan", GainPct: 100 - candUs, Options: verify.VerdictOptions{FloorPct: 0.5, MinPairs: 3}}
	conf := ConfirmOutcome{Verdict: "CONFIRMED", Champion: "win", SourceSHA: src, GainPct: claimedPct, SourcePath: win, Evidence: ev}
	if tamper != nil {
		tamper(row, ev, &conf)
	}
	raw, err := json.Marshal(map[string]any{"rows": []any{row}})
	if err != nil {
		t.Fatal(err)
	}
	if ev.PairedSHA256 == "" {
		ev.PairedSHA256 = hashContent(string(raw))
	}
	for p, content := range map[string]string{win: "int x;\n", filepath.Join(evalDir, "paired.json"): string(raw)} {
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	res, _ := json.Marshal(conf)
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(res)}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c1", Dir: dir, DB: db}}
	o.contract.BaselineSHA256 = base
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

func TestCloseChecksTheFrozenRetestEvidence(t *testing.T) {
	type m = map[string]any
	for name, tc := range map[string]struct {
		candUs float64
		tamper func(row map[string]any, ev *funnel.RetestEvidence, res *ConfirmOutcome)
		want   string // part of the refusal; empty = confirmed
	}{
		"sound":             {80, nil, ""},
		"judged incorrect":  {80, func(row m, _ *funnel.RetestEvidence, _ *ConfirmOutcome) { row["correct"] = false }, "not marked correct"},
		"row of other code": {80, func(row m, _ *funnel.RetestEvidence, _ *ConfirmOutcome) { row["candidate_source_sha256"] = "wrong" }, "candidate_source_sha256"},
		"other champion":    {80, func(_ m, _ *funnel.RetestEvidence, res *ConfirmOutcome) { res.SourceSHA = "other" }, "not the champion's"},
		"other baseline": {80, func(row m, ev *funnel.RetestEvidence, _ *ConfirmOutcome) {
			row["control_source_sha256"], ev.ControlSHA256 = "b", "b"
		}, "measured baseline"},
		"changed samples":    {80, func(_ m, ev *funnel.RetestEvidence, _ *ConfirmOutcome) { ev.PairedSHA256 = "old" }, "changed after"},
		"no digest":          {80, func(_ m, _ *funnel.RetestEvidence, res *ConfirmOutcome) { res.Evidence = nil }, "no evidence digest"},
		"smaller plan":       {80, func(_ m, ev *funnel.RetestEvidence, _ *ConfirmOutcome) { ev.PlannedPairs = 3 }, "planned 3 pairs"},
		"early without need": {80, firstPairs(4), "allows an early stop"},
		"too few for early":  {30, firstPairs(3), "too few"},
		"legal early stop":   {30, firstPairs(4), ""},
	} {
		t.Run(name, func(t *testing.T) {
			_, rep := closeWithEvidence(t, 100-tc.candUs, tc.candUs, tc.tamper)
			if tc.want == "" {
				if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
					t.Fatalf("refused sound evidence: %s", rep.Conclusion)
				}
				return
			}
			if rep.Champion == nil || rep.Champion.Verdict != "NOT_SUPPORTED" || !strings.Contains(rep.Conclusion, tc.want) {
				t.Fatalf("champion %+v, conclusion %q, want a refusal about %q", rep.Champion, rep.Conclusion, tc.want)
			}
		})
	}
}

func firstPairs(n int) func(map[string]any, *funnel.RetestEvidence, *ConfirmOutcome) {
	return func(row map[string]any, ev *funnel.RetestEvidence, _ *ConfirmOutcome) {
		row["pairs_us"] = row["pairs_us"].([][]float64)[:n]
		row["schedule"] = funnel.BalancedOrder(n)
		for _, k := range []string{"cold_protocols", "environment_protocols"} {
			sides := row[k].(map[string]any)
			row[k] = map[string]any{"control": sides["control"].([]any)[:n], "candidate": sides["candidate"].([]any)[:n]}
		}
		ev.Pairs[1] = n
	}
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

func TestCloseFailsOnReviewWriteErrorAndRejectsIncompletePaired(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-wf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-wf",
		ConfigJSON:     `{"optimize":{"control_path":"ref.c","cases":[1],"memory_root":"none"}}`,
		BaselineSHA256: strings.Repeat("0", 64),
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-wf", DedupKey: "k", Purpose: store.PurposeConfirm,
		SourceSHA256: strings.Repeat("a", 64), SourceExt: ".c", State: store.SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "c-wf")
	win := filepath.Join(dir, "win.c")
	evalDir := filepath.Join(dir, "eval", "confirm-win")
	if err := os.MkdirAll(evalDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(win, []byte("int x;\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(evalDir, "paired.json"), []byte(`{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	res, _ := json.Marshal(ConfirmOutcome{Verdict: "CONFIRMED", Champion: "win", GainPct: 45, SourcePath: win})
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(res)}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c-wf", Dir: dir, DB: db}}
	o.spec.Optimize.MemoryRoot = "none"
	if err := o.SealFiles(ctx, win); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().ExecContext(ctx, `CREATE TRIGGER reject_claim BEFORE INSERT ON reviews WHEN NEW.kind='claim' BEGIN SELECT RAISE(ABORT,'review write failure'); END`); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.close(ctx, o, "finished"); err == nil {
		t.Fatal("close must fail when persisting close-gate claim review fails")
	}
	c, err := db.GetCampaign(ctx, "c-wf")
	if err != nil || c.State != "active" || c.ChampionNodeID != nil {
		t.Fatalf("campaign must stay active with no champion after review insert error, got %+v err=%v", c, err)
	}

	// Incomplete, empty, duplicate, unexpected, or <3-replicate paired.json must all be rejected.
	for name, body := range map[string]string{
		"missing_case2": `{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]}]}`,
		"empty_case2":   `{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]},{"case":2,"pairs_us":[]}]}`,
		"too_few_reps":  `{"rows":[{"case":1,"pairs_us":[[100,80],[100,80]]},{"case":2,"pairs_us":[[100,80],[100,80]]}]}`,
		"duplicate":     `{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]},{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]},{"case":2,"pairs_us":[[100,80],[100,80],[100,80]]}]}`,
		"unexpected":    `{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]},{"case":2,"pairs_us":[[100,80],[100,80],[100,80]]},{"case":3,"pairs_us":[[100,80],[100,80],[100,80]]}]}`,
	} {
		d := t.TempDir()
		pp := filepath.Join(d, "paired.json")
		if err := os.WriteFile(pp, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, _, _, _, err := buildClaimArtifactsWithPlan(pp, d, []int{1, 2}, map[int]float64{1: 1, 2: 1}, 3); err == nil {
			t.Errorf("%s: expected buildClaimArtifactsWithPlan to reject malformed/incomplete paired.json", name)
		}
	}
}

func TestExperienceRecallFits1200BWithoutInvisibleAttribution(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, id := range []string{"alpha", "bravo", "gamma"} {
		if err := db.PutExperience(ctx, store.ExperienceEntry{
			ID: id, TaskID: id, Title: "sm_89 tiling", Summary: strings.Repeat("x", 715), Tags: "sm_89 tiling",
		}); err != nil {
			t.Fatal(err)
		}
	}
	lh := newLongHorizonEngine(ctx, db, "", "sm_89", 2)
	raw := lh.RecallForMode(ctx, "tiling", "q2")
	if len(raw) == 0 {
		t.Fatal("RecallForMode returned empty string; expected at least one recalled experience")
	}
	if len(raw) > activeHintMaxBytes {
		t.Fatalf("RecallForMode exceeded activeHintMaxBytes (%d > %d)", len(raw), activeHintMaxBytes)
	}
	shown := clipMiddle(raw, activeHintMaxBytes)
	visibleCount := strings.Count(shown, "[EXPERIENCE ")
	if visibleCount == 0 {
		t.Fatalf("expected at least one visible [EXPERIENCE ...] header in:\n%s", shown)
	}
	refs := filterVisibleExperienceRefs(shown, recalledSessionRefs(lh))
	if len(refs) == 0 || len(refs) != visibleCount {
		t.Fatalf("attributed refs %v (len=%d) must be non-empty and match visible headers (%d) in:\n%s", refs, len(refs), visibleCount, shown)
	}
	for _, ref := range refs {
		id := strings.TrimPrefix(ref, "exp:")
		if !strings.Contains(shown, "[EXPERIENCE "+id+"]") {
			t.Fatalf("attributed ref %q is not visible in clipped hint:\n%s", ref, shown)
		}
	}
	for _, id := range []string{"alpha", "bravo", "gamma"} {
		isVisible := strings.Contains(shown, "[EXPERIENCE "+id+"]")
		isAttributed := false
		for _, ref := range refs {
			if ref == "exp:"+id {
				isAttributed = true
				break
			}
		}
		if isVisible != isAttributed {
			t.Fatalf("experience %q visibility (%v) != attribution (%v) in refs=%v", id, isVisible, isAttributed, refs)
		}
	}
}

func TestOracleMissingFailsClosedInQuickEval(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	r := &optimizeRun{}
	r.cfg.Verifier = vc
	if ok, why := r.auditOracleOut(filepath.Join(t.TempDir(), "missing.oracle.json")); ok || !strings.Contains(why, "unreadable") {
		t.Fatalf("missing oracle_out_path must fail closed, got ok=%v why=%q", ok, why)
	}
}

func TestCloseWithdrawsOnMissingPairedAndSealFailureAndFreezesWallClock(t *testing.T) {
	ctx := context.Background()
	setup := func(t *testing.T, id string, writePaired bool, tamperWin bool) (*CampaignService, *openCampaign, *store.DB) {
		t.Helper()
		root := t.TempDir()
		db, err := store.Open(store.CampaignsDBPath(root))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { db.Close() })
		if err := db.CreateCampaign(ctx, store.Campaign{ID: id, State: "active"}); err != nil {
			t.Fatal(err)
		}
		maxWall := int64(60000)
		if err := db.CreateCampaignContract(ctx, store.CampaignContract{
			CampaignID:     id,
			ConfigJSON:     `{"optimize":{"control_path":"ref.c","cases":[1],"memory_root":"none"}}`,
			BaselineSHA256: strings.Repeat("0", 64),
			MaxWallMillis:  &maxWall,
		}); err != nil {
			t.Fatal(err)
		}
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: id, DedupKey: "k", Purpose: store.PurposeConfirm,
			SourceSHA256: strings.Repeat("a", 64), SourceExt: ".c", State: store.SubmissionQueued,
		})
		if err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(root, id)
		win := filepath.Join(dir, "win.c")
		evalDir := filepath.Join(dir, "eval", "confirm-win")
		if err := os.MkdirAll(evalDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(win, []byte("int x;\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if writePaired {
			if err := os.WriteFile(filepath.Join(evalDir, "paired.json"), []byte(`{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]}]}`), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		res, _ := json.Marshal(ConfirmOutcome{
			Verdict:    "CONFIRMED",
			Champion:   "win",
			GainPct:    20,
			SourcePath: win,
			SourceSHA:  strings.Repeat("a", 64),
			Evidence: &funnel.RetestEvidence{
				ControlSHA256:   strings.Repeat("0", 64),
				CandidateSHA256: strings.Repeat("a", 64),
				PlannedPairs:    1,
			},
		})
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(res)}); err != nil {
			t.Fatal(err)
		}
		svc := &CampaignService{Root: root}
		o := &openCampaign{Ledger: &campaign.Ledger{ID: id, Dir: dir, DB: db}}
		o.spec.Optimize.MemoryRoot = "none"
		o.contract, err = db.GetCampaignContract(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		if err := o.SealFiles(ctx, win); err != nil {
			t.Fatal(err)
		}
		if tamperWin {
			if err := os.WriteFile(win, []byte("int x = 999;\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return svc, o, db
	}

	t.Run("missing_paired", func(t *testing.T) {
		svc, o, db := setup(t, "c-miss", false, false)
		out, err := svc.close(ctx, o, "finished")
		if err != nil {
			t.Fatalf("close: %v", err)
		}
		rep := out.(CampaignReport)
		if rep.Champion == nil || rep.Champion.Verdict != "NOT_SUPPORTED" {
			t.Fatalf("expected NOT_SUPPORTED, got %+v", rep.Champion)
		}
		c, err := db.GetCampaign(ctx, "c-miss")
		if err != nil || c.State != "closed" || c.ChampionNodeID != nil {
			t.Fatalf("db row inconsistent: %+v err=%v", c, err)
		}
		rb, err := os.ReadFile(filepath.Join(o.Dir, "report.json"))
		if err != nil || !strings.Contains(string(rb), `"verdict": "NOT_SUPPORTED"`) {
			t.Fatalf("report.json inconsistent: %s err=%v", rb, err)
		}
		if !strings.Contains(string(rb), "paired.json") {
			t.Fatalf("expected missing_paired rejection to reach paired.json read, got report.json:\n%s", rb)
		}
	})

	t.Run("seal_failure", func(t *testing.T) {
		svc, o, db := setup(t, "c-seal", true, true)
		out, err := svc.close(ctx, o, "finished")
		if err != nil {
			t.Fatalf("close: %v", err)
		}
		rep := out.(CampaignReport)
		if rep.Champion == nil || rep.Champion.Verdict != "NOT_SUPPORTED" {
			t.Fatalf("expected NOT_SUPPORTED on tampered seal, got %+v", rep.Champion)
		}
		c, err := db.GetCampaign(ctx, "c-seal")
		if err != nil || c.State != "closed" || c.ChampionNodeID != nil {
			t.Fatalf("db row inconsistent: %+v err=%v", c, err)
		}
		rb, err := os.ReadFile(filepath.Join(o.Dir, "report.json"))
		if err != nil || !strings.Contains(string(rb), "seal check failed") || !strings.Contains(string(rb), `"verdict": "NOT_SUPPORTED"`) {
			t.Fatalf("report.json inconsistent: %s err=%v", rb, err)
		}
	})

	t.Run("frozen_wall_clock_on_reread", func(t *testing.T) {
		svc, o, db := setup(t, "c-wall", true, false)
		if _, err := db.Raw().ExecContext(ctx, `UPDATE campaign_contracts SET started_at = '2026-12-27T00:00:00Z' WHERE campaign_id = 'c-wall'`); err != nil {
			t.Fatal(err)
		}
		o.contract, _ = db.GetCampaignContract(ctx, "c-wall")
		out, err := svc.close(ctx, o, "finished")
		if err != nil {
			t.Fatalf("close: %v", err)
		}
		if _, err := db.Raw().ExecContext(ctx, `UPDATE campaigns SET closed_at = '2026-12-27T00:00:25Z' WHERE id = 'c-wall'`); err != nil {
			t.Fatal(err)
		}
		first, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-wall"})
		if err != nil {
			t.Fatalf("Finish 1: %v", err)
		}
		r1 := first.(CampaignReport)
		time.Sleep(15 * time.Millisecond)
		second, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-wall"})
		if err != nil {
			t.Fatalf("Finish 2: %v", err)
		}
		r2 := second.(CampaignReport)
		_ = out
		if r1.Budget.WallSecondsUsed != 25 || r2.Budget.WallSecondsUsed != 25 || r1.Budget.Exhausted || r2.Budget.Exhausted {
			t.Fatalf("closed wall clock drifted: r1=%+v r2=%+v", r1.Budget, r2.Budget)
		}
	})
}

func TestSweepMetersGPUBudgetStopsAtCapAndBoundsTrialZero(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	bridge := filepath.Join(dir, "bridge.py")
	script := `#!/usr/bin/env python3
import json, sys, time
cmd = sys.argv[1]
if cmd == "case-info":
    print(json.dumps({"cases": [{"case": 1, "name": "c1"}]}))
else:
    time.sleep(0.18)
    print(json.dumps({"correct": True, "samples_us": [100.0, 100.0], "median_us": 100.0, "gpu_event_us": 100.0}))
`
	if err := os.WriteFile(bridge, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specJSON, _ := json.Marshal(map[string]any{
		"case_info_cmd": []string{bridge, "case-info", "--cases", "{cases}"},
		"bench_cmd":     []string{bridge, "measure", "--source", "{source}", "--case", "{case}", "--samples", "{samples}"},
		"check_cmd":     []string{bridge, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
		"reference_cmd": []string{bridge, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
	})
	if err := os.WriteFile(specPath, specJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	ctrlPath := filepath.Join(dir, "ctrl.c")
	if err := os.WriteFile(ctrlPath, []byte("int BLOCK = 64;\nint f(void) { return BLOCK; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	svc := &CampaignService{
		Root: filepath.Join(dir, "campaigns"),
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   ctrlPath,
					Cases:         []int{1},
					DeviceIndices: []int{2200 + int(lifecycleDevice.Add(1))},
					TimingMode:    "warm",
					Monitor:       "noop",
					MemoryRoot:    "none",
				},
			}, []string{bridge}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Verifier = vc
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridge}}
			return cfg, func() {}, nil
		},
	}

	// 1. Mid-sweep GPU budget cap stops sweep cleanly after metering real GPU ms.
	maxGPUSec := int64(1)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c-cap", MaxGPUSeconds: &maxGPUSec}); err != nil {
		t.Fatal(err)
	}
	// Pre-seed 900ms so the first trial pushes total over 1000ms and halts subsequent trials.
	o, closeDB, err := svc.open(ctx, "c-cap")
	if err != nil {
		t.Fatal(err)
	}
	if err := o.DB.RecordSweepGPUMillis(ctx, o.ID, "pre-seed-meter", 900); err != nil {
		closeDB()
		t.Fatal(err)
	}
	closeDB()

	maxTrials := 6
	waitSec := 10
	raw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "c-cap",
		Mode:        "knobs",
		MaxTrials:   &maxTrials,
		WaitSeconds: &waitSec,
		Params:      tools.ParamGrid{"BLOCK": {"64", "128", "256", "512", "1024"}},
	})
	if err != nil {
		t.Fatalf("Sweep c-cap: %v", err)
	}
	rep := raw.(CampaignSweepReply)
	if !rep.TimedOutPartial || rep.TrialsEvaluated >= 5 {
		t.Fatalf("expected sweep stopped early by GPU cap, got trials=%d partial=%v", rep.TrialsEvaluated, rep.TimedOutPartial)
	}
	o, closeDB, err = svc.open(ctx, "c-cap")
	if err != nil {
		t.Fatal(err)
	}
	u, uerr := o.DB.GetCampaignUsage(ctx, o.ID)
	closeDB()
	if uerr != nil || u.GPUMillis <= 900 {
		t.Fatalf("expected sweep GPU ms metered above pre-seeded 900ms, got %d err=%v", u.GPUMillis, uerr)
	}

	// 2. Trial-0 deadline: MaxWait=1ns bounds even the baseline/first trial.
	svcFast := *svc
	svcFast.MaxWait = time.Nanosecond
	if _, err := svcFast.Start(ctx, tools.CampaignStartArgs{Campaign: "c-dl"}); err != nil {
		t.Fatal(err)
	}
	rawDL, err := svcFast.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:  "c-dl",
		Mode:      "knobs",
		MaxTrials: &maxTrials,
		Params:    tools.ParamGrid{"BLOCK": {"64", "128"}},
	})
	if err != nil {
		t.Fatalf("Sweep c-dl: %v", err)
	}
	repDL := rawDL.(CampaignSweepReply)
	if !repDL.TimedOutPartial || repDL.TrialsEvaluated != 0 {
		t.Fatalf("expected trial-0 deadline to halt immediately, got trials=%d partial=%v", repDL.TrialsEvaluated, repDL.TimedOutPartial)
	}
}

func TestStageDreamSkipsDisabledMemoryAndCloseSealErrorLeavesActive(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	// Seed a Dream-eligible default memory store (positive control proves enabled mode stages/promotes).
	defEpDir := filepath.Join(root, "memory", "episodes")
	if err := os.MkdirAll(defEpDir, 0o755); err != nil {
		t.Fatal(err)
	}
	epLine := `{"id":"ep-1","kind":"experiment","family":"tiling","verdict":"GAIN","speedup_pct":15.0,"summary":"tiling gain"}` + "\n"
	if err := os.WriteFile(filepath.Join(defEpDir, "episodes.jsonl"), []byte(epLine), 0o644); err != nil {
		t.Fatal(err)
	}
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-nodream", State: "active"}); err != nil {
		t.Fatal(err)
	}
	stageDreamOnConfirmedCampaign(ctx, db, root, "disabled", "c-nodream")
	if _, err := os.Stat(filepath.Join(root, "memory", "staging")); err == nil {
		t.Fatal("disabled memory_root must not stage dream into default memory dir")
	}
	// Positive control: empty explicitMemRoot uses default memory dir and actually runs Dream.
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-dream-on", State: "active"}); err != nil {
		t.Fatal(err)
	}
	stageDreamOnConfirmedCampaign(ctx, db, root, "", "c-dream-on")
	_, stagErr := os.Stat(filepath.Join(root, "memory", "staging"))
	_, notesErr := os.Stat(filepath.Join(root, "memory", "notes"))
	if stagErr != nil && notesErr != nil {
		t.Fatalf("positive control failed: expected enabled default memory_root to produce staging or notes, got staging=%v notes=%v", stagErr, notesErr)
	}

	// If sealing report.json fails during close(), campaign must stay active with nil champion.
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-sealfail", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-sealfail",
		ConfigJSON:     `{"optimize":{"control_path":"ref.c","cases":[1],"memory_root":"none"}}`,
		BaselineSHA256: strings.Repeat("0", 64),
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-sealfail", DedupKey: "k", Purpose: store.PurposeConfirm,
		SourceSHA256: strings.Repeat("a", 64), SourceExt: ".c", State: store.SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "c-sealfail")
	win := filepath.Join(dir, "win.c")
	evalDir := filepath.Join(dir, "eval", "confirm-win")
	if err := os.MkdirAll(evalDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(win, []byte("int x;\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(evalDir, "paired.json"), []byte(`{"rows":[{"case":1,"pairs_us":[[100,80],[100,80],[100,80]]}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	res, _ := json.Marshal(ConfirmOutcome{Verdict: "CONFIRMED", Champion: "win", GainPct: 20, SourcePath: win})
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(res)}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c-sealfail", Dir: dir, DB: db}}
	o.spec.Optimize.MemoryRoot = "none"
	o.contract, _ = db.GetCampaignContract(ctx, "c-sealfail")
	if err := o.SealFiles(ctx, win); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().ExecContext(ctx, `CREATE TRIGGER reject_report_seal BEFORE INSERT ON sealed_manifests WHEN NEW.rel_path LIKE '%report.json' BEGIN SELECT RAISE(ABORT,'seal report failure'); END`); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.close(ctx, o, "finished"); err == nil || !strings.Contains(err.Error(), "seal closing report") {
		t.Fatalf("expected seal closing report error, got %v", err)
	}
	c, err := db.GetCampaign(ctx, "c-sealfail")
	if err != nil || c.State != "active" || c.ChampionNodeID != nil {
		t.Fatalf("campaign must remain active with no champion on closing seal error, got %+v err=%v", c, err)
	}
}

func TestClosedCampaignReportRequiresPositiveCloseGate(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-noreview", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c-noreview", ConfigJSON: "{}", BaselineSHA256: "b0", StartedAt: "2026-12-27T00:00:00Z"}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "c-noreview-conf", CampaignID: "c-noreview", DedupKey: "conf", Purpose: store.PurposeConfirm,
		SourceSHA256: "s1", SourceExt: ".c", CasesJSON: "[]",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ClaimNextSubmission(ctx, "c-noreview", "w1"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: mustJSON(ConfirmOutcome{Verdict: "CONFIRMED", Champion: "win", GainPct: 25, SourceSHA: "s1"}),
	}); err != nil {
		t.Fatal(err)
	}
	champ, reason := "win", "finished"
	if err := db.UpdateCampaignProgress(ctx, "c-noreview", &champ, 0, "closed", &reason, "2026-12-27T00:01:00Z"); err != nil {
		t.Fatal(err)
	}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c-noreview", Dir: filepath.Join(root, "c-noreview"), DB: db}}
	o.contract, _ = db.GetCampaignContract(ctx, "c-noreview")
	c, _ := db.GetCampaign(ctx, "c-noreview")
	rep, err := o.report(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Champion == nil || rep.Champion.Verdict != "NOT_SUPPORTED" {
		t.Fatalf("closed campaign without close-gate review must report NOT_SUPPORTED, got %+v", rep.Champion)
	}
	if rep.Budget.WallSecondsUsed != 60 {
		t.Fatalf("expected frozen closed wall_seconds_used=60, got %d", rep.Budget.WallSecondsUsed)
	}
}

func TestClosureDecisionAcrossReportAuditAndPromotion(t *testing.T) {
	ctx := t.Context()
	for _, tc := range []struct {
		name                        string
		claim                       float64
		reviewer, target, verdict   string
		passed, consistent, promote bool
	}{
		{"accepted", 20, "", "", "", false, true, true},
		{"properly rejected", 45, "", "", "", false, true, false},
		{"manual cannot restore", 45, "manual", "win", "CONFIRMED", true, true, false},
		{"revoked with stale champion", 20, store.ReviewerCloseGate, "win", "NOT_SUPPORTED", false, false, false},
		{"contradictory verdict", 20, store.ReviewerCloseGate, "win", "NOT_SUPPORTED", true, false, false},
		{"different target", 20, store.ReviewerCloseGate, "other", "CONFIRMED", true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc, _ := closeWithClaim(t, tc.claim)
			db, err := svc.openDB()
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			if tc.reviewer != "" {
				if _, err := db.InsertReview(ctx, store.Review{CampaignID: "c1", Kind: "claim", Reviewer: tc.reviewer, TargetID: tc.target, Verdict: tc.verdict, Passed: tc.passed}); err != nil {
					t.Fatal(err)
				}
			}
			audit, err := svc.Audit(ctx, "c1")
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, c := range audit.Checks {
				if c.Name == "reviews_closure" {
					found = true
					if c.Passed != tc.consistent {
						t.Errorf("closure=%+v", c)
					}
				}
			}
			if !found {
				t.Fatal("missing closure check")
			}
			ok, why, err := db.GainGate(ctx, "c1")
			if err != nil || ok != tc.promote {
				t.Errorf("gate=%v reason=%s err=%v", ok, why, err)
			}
			row, err := db.GetCampaign(ctx, "c1")
			if err != nil {
				t.Fatal(err)
			}
			o := &openCampaign{Ledger: &campaign.Ledger{ID: "c1", Dir: filepath.Join(svc.Root, "c1"), DB: db}}
			o.contract, err = db.GetCampaignContract(ctx, "c1")
			if err != nil {
				t.Fatal(err)
			}
			rep, err := o.report(ctx, row)
			if err != nil || rep.Champion == nil || (rep.Champion.Verdict == "CONFIRMED") != tc.promote || rep.LastConfirm.Verdict != "CONFIRMED" {
				t.Fatalf("report=%+v err=%v", rep, err)
			}
		})
	}
}
