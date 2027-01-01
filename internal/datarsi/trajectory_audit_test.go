package datarsi

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func seedAuditTestLedger(t *testing.T, dbPath string) {
	t.Helper()
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	defer db.Close()
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-audit", State: "active"}); err != nil {
		t.Fatalf("create campaign: %v", err)
	}
	maxSubs := int64(12)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-audit",
		BaselineSHA256: strings.Repeat("a", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T01:00:00Z",
	}); err != nil {
		t.Fatalf("create contract: %v", err)
	}

	insertFinished := func(dedup, purpose, sha, created, started, finished string, zeroT0 bool, gpuMS int64, resultJSON string) {
		t.Helper()
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "camp-audit",
			DedupKey:     dedup,
			Purpose:      purpose,
			ParentID:     "root",
			ParentSHA256: strings.Repeat("a", 64),
			SourceSHA256: sha,
			SourceExt:    ".py",
			Family:       "vec-load",
			Hypothesis:   "test",
		})
		if err != nil {
			t.Fatalf("reserve %s: %v", dedup, err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, "camp-audit", "w1"); err != nil {
			t.Fatalf("claim %s: %v", dedup, err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			ZeroGPUT0:  zeroT0,
			GPUMillis:  gpuMS,
			ResultJSON: resultJSON,
		}); err != nil {
			t.Fatalf("finish %s: %v", dedup, err)
		}
		err = db.WithTx(ctx, func(conn *sql.Conn) error {
			_, e := conn.ExecContext(ctx, `UPDATE campaign_submissions SET created_at=?, started_at=?, finished_at=? WHERE id=?`,
				created, started, finished, sub.ID)
			return e
		})
		if err != nil {
			t.Fatalf("set timestamps %s: %v", dedup, err)
		}
	}

	// s0001: KP15 type-annotation false positive
	insertFinished("d1", "quick", strings.Repeat("1", 64),
		"2026-12-24T01:00:05Z", "2026-12-24T01:00:05Z", "2026-12-24T01:00:06Z", true, 0,
		`{"error_stage":"lint","lint_result":{"lint_passed":false,"errors":[{"rule_id":"KP15","message":"monkeypatch","excerpt":"BLOCK_L: tl.constexpr = N_VEC * 8"}]}}`)

	// s0002 + s0003: quick passes gate, same hash fails score with INCORRECT_ORACLE, plus >180s agent stall before s0004
	insertFinished("d2", "quick", strings.Repeat("2", 64),
		"2026-12-24T01:00:10Z", "2026-12-24T01:00:10Z", "2026-12-24T01:00:14Z", false, 3500,
		`{"gate":{"all_correct":true,"cases_passed":2,"cases_total":2}}`)
	insertFinished("d3", "score", strings.Repeat("2", 64),
		"2026-12-24T01:00:20Z", "2026-12-24T01:00:20Z", "2026-12-24T01:00:24Z", false, 3200,
		`{"verdict":"INCORRECT_ORACLE","stage":"T1","diagnostic":"quantile: p99=0.0104 > 0.0100"}`)

	// s0004: specialist faster on case 1 (20 us vs 50 us), slower on case 2 (90 us vs 40 us) after 400s agent stall
	insertFinished("d4", "score", strings.Repeat("4", 64),
		"2026-12-24T01:07:05Z", "2026-12-24T01:07:05Z", "2026-12-24T01:07:20Z", false, 14000,
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":45.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":20},{"case":2,"verdict":"GAIN","baseline_us":100,"candidate_us":90}]}`)

	// s0005: final champion faster overall (50 us, 25 us) -> lags s0004 on case 1, leaving synthesis headroom
	insertFinished("d5", "score", strings.Repeat("5", 64),
		"2026-12-24T01:07:30Z", "2026-12-24T01:07:30Z", "2026-12-24T01:09:40Z", false, 125000,
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":64.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":50},{"case":2,"verdict":"GAIN","baseline_us":100,"candidate_us":25}]}`)

	// s0006: confirm fails with both case=1 attribution bias and near-tie flip across 2 candidates
	insertFinished("d6", store.PurposeConfirm, strings.Repeat("5", 64),
		"2026-12-24T01:09:45Z", "2026-12-24T01:09:45Z", "2026-12-24T01:09:55Z", false, 9000,
		`{"verdict":"NOT_CONFIRMED","retested":[{"id":"camp-audit-s0005","confirmed":false,"reason":"T1 correctness failed on case=1 (near-tie top-k index flip: 2/64296 integer elements mismatch)"},{"id":"camp-audit-s0004","confirmed":false,"reason":"T1 correctness failed on case=1"}]}`)
}

func TestAuditLedgerPathsDetectsAllHistoricalPatternsReadOnly(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "campaigns.db")
	seedAuditTestLedger(t, dbPath)

	rawBefore, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	shaBefore := sha256.Sum256(rawBefore)

	suite, err := AuditLedgerPaths(context.Background(), []string{tmp}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths failed: %v", err)
	}

	rawAfter, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if sha256.Sum256(rawAfter) != shaBefore {
		t.Fatalf("read-only audit mutated SQLite file bytes")
	}

	if suite.Summary.TotalCampaigns != 1 || len(suite.Campaigns) != 1 {
		t.Fatalf("expected 1 audited campaign, got %+v", suite.Summary)
	}
	c := suite.Campaigns[0]
	if len(c.T0Signals) != 1 || c.T0Signals[0].RuleID != "KP15" || !c.T0Signals[0].SuspectFalsePositive {
		t.Fatalf("expected KP15 suspect false positive, got %+v", c.T0Signals)
	}
	if len(c.GateGaps) != 1 || c.GateGaps[0].ScoreVerdict != "INCORRECT_ORACLE" {
		t.Fatalf("expected 1 quick->score gate gap, got %+v", c.GateGaps)
	}
	if c.Funnel.MaxAgentIdleGapSec < 400 {
		t.Fatalf("expected >=400s agent stall detection, got %.1fs", c.Funnel.MaxAgentIdleGapSec)
	}
	if c.Shapes.SynthesisHeadroomPct <= 50 || len(c.Shapes.LaggingVsArchive) != 1 {
		t.Fatalf("expected strong bucket synthesis headroom on case 1, got %+v", c.Shapes)
	}
	if !c.Confirm.FirstCaseAttributionBias || !c.Confirm.NearTieSeedFlip {
		t.Fatalf("expected confirm case=1 bias + near-tie flip diagnostics, got %+v", c.Confirm)
	}
	md := RenderTrajectoryAuditMarkdown(suite)
	for _, token := range []string{"camp-audit", "t0-false-positive", "quick-score-gate-gap", "agent-stall-gap", "per-shape-regression-or-synthesis"} {
		if !strings.Contains(md, token) {
			t.Fatalf("expected markdown output to contain %q:\n%s", token, md)
		}
	}
}

func TestAuditSingleCaseUnacceptedCampaignSkipsFalseChampionAndSynthesis(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "single_case.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-1case", State: "active"}); err != nil {
		t.Fatalf("create campaign: %v", err)
	}
	maxSubs := int64(8)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-1case",
		BaselineSHA256: strings.Repeat("b", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T02:00:00Z",
	}); err != nil {
		t.Fatalf("create contract: %v", err)
	}
	addScore := func(dedup, sha, created, started, finished string, gpuMS int64, res string) {
		sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "camp-1case",
			DedupKey:     dedup,
			Purpose:      "score",
			ParentID:     "root",
			ParentSHA256: strings.Repeat("b", 64),
			SourceSHA256: sha,
			SourceExt:    ".cu",
			Family:       "cta-swizzle",
			Hypothesis:   "single case",
		})
		if rerr != nil {
			t.Fatal(rerr)
		}
		if _, _, cerr := db.ClaimNextSubmission(ctx, "camp-1case", "w1"); cerr != nil {
			t.Fatal(cerr)
		}
		if _, ferr := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			GPUMillis:  gpuMS,
			ResultJSON: res,
		}); ferr != nil {
			t.Fatal(ferr)
		}
		if uerr := db.WithTx(ctx, func(conn *sql.Conn) error {
			_, e := conn.ExecContext(ctx, `UPDATE campaign_submissions SET created_at=?, started_at=?, finished_at=? WHERE id=?`,
				created, started, finished, sub.ID)
			return e
		}); uerr != nil {
			t.Fatal(uerr)
		}
	}
	// Two rejected 1-case score submissions with 300s host compile+eval wall time vs 20s GPU time.
	addScore("s1", strings.Repeat("c", 64),
		"2026-12-24T02:00:00Z", "2026-12-24T02:00:00Z", "2026-12-24T02:05:00Z", 20000,
		`{"verdict":"NOISY","accepted":false,"gain_vs_baseline_pct":1.2,"cases":[{"case":2,"verdict":"NOISY","baseline_us":1520,"candidate_us":1502}]}`)
	addScore("s2", strings.Repeat("d", 64),
		"2026-12-24T02:05:10Z", "2026-12-24T02:05:10Z", "2026-12-24T02:10:10Z", 20000,
		`{"verdict":"REGRESSION","accepted":false,"gain_vs_baseline_pct":-4.5,"cases":[{"case":2,"verdict":"REGRESSION","baseline_us":1520,"candidate_us":1588}]}`)
	_ = db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	if len(suite.Campaigns) != 1 {
		t.Fatalf("expected 1 campaign, got %d", len(suite.Campaigns))
	}
	c := suite.Campaigns[0]
	if c.Shapes.ChampionSubmissionID != "" {
		t.Fatalf("expected empty ChampionSubmissionID when zero score submissions accepted, got %q", c.Shapes.ChampionSubmissionID)
	}
	if c.Shapes.TotalCases != 1 || c.Shapes.SynthesisHeadroomPct != 0 {
		t.Fatalf("expected 1 case with 0 synthesis headroom, got %+v", c.Shapes)
	}
	if c.Funnel.EvalSlotOccupancyPct <= c.Funnel.GPUUtilizationPct || c.Funnel.EvalSlotOccupancyPct < 90 {
		t.Fatalf("expected high EvalSlotOccupancyPct (>90%%) vs low GPUUtilizationPct, got slot=%.1f%% gpu=%.1f%%",
			c.Funnel.EvalSlotOccupancyPct, c.Funnel.GPUUtilizationPct)
	}
	for _, act := range c.Actions {
		if act.Category == "per-shape-regression-or-synthesis" {
			t.Fatalf("single-case unaccepted campaign must not recommend per-shape-regression-or-synthesis: %+v", act)
		}
	}
	foundHeavy := false
	for _, act := range c.Actions {
		if act.Category == "heavy-t2-score-cost" && strings.Contains(act.Summary, "eval-slot occupancy") {
			foundHeavy = true
		}
	}
	if !foundHeavy {
		t.Fatalf("expected heavy-t2-score-cost action reporting eval-slot occupancy, got %+v", c.Actions)
	}
}

func TestAuditAlreadySynthesizedChampionSkipsFalseSynthesisAction(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "synth.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-synth", State: "active"}); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(8)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-synth",
		BaselineSHA256: strings.Repeat("a", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-25T07:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	add := func(dedup, fam, sha, res string) {
		addTestAuditSub(t, ctx, db, "camp-synth", dedup, "score", fam, sha, 3500, res)
	}
	add("s1", "fusion", strings.Repeat("1", 64),
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":98.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":320,"candidate_us":30},{"case":2,"verdict":"GAIN","baseline_us":8000,"candidate_us":100}]}`)
	add("s2", "bucket_router_synthesis", strings.Repeat("2", 64),
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":98.1,"cases":[{"case":1,"verdict":"GAIN","baseline_us":320,"candidate_us":27},{"case":2,"verdict":"GAIN","baseline_us":8000,"candidate_us":117}]}`)
	_ = db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	c := suite.Campaigns[0]
	if c.Shapes.SynthesisHeadroomPct <= 0 {
		t.Fatalf("expected true synthesis_headroom_pct preserved in metrics, got %+v", c.Shapes)
	}
	for _, act := range c.Actions {
		if act.Category == "per-shape-regression-or-synthesis" {
			t.Fatalf("already-synthesized champion with 0 regressions must not emit false synthesis action: %+v", act)
		}
	}
}

func TestAuditCampaignTrajectoryCounterfactualMetrics(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "cf.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-cf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(10)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-cf",
		BaselineSHA256: strings.Repeat("a", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-26T07:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	add := func(dedup, purpose, sha, res string) {
		addTestAuditSub(t, ctx, db, "camp-cf", dedup, purpose, "fusion", sha, 1200, res)
	}
	add("s1", "score", strings.Repeat("1", 64),
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":50.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":60},{"case":2,"verdict":"GAIN","baseline_us":200,"candidate_us":80}],"buckets":[{"bucket":"B0_TINY","speedup_vs_parent":0.95},{"bucket":"B1_LARGE","speedup_vs_parent":1.40}]}`)
	add("s2", "score", strings.Repeat("2", 64),
		`{"verdict":"REGRESSION_VS_PARENT","accepted":false,"gain_vs_baseline_pct":40.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":50},{"case":2,"verdict":"GAIN","baseline_us":200,"candidate_us":120}],"buckets":[{"bucket":"B0_TINY","speedup_vs_parent":1.10},{"bucket":"B1_LARGE","speedup_vs_parent":0.90}]}`)
	add("c1", store.PurposeConfirm, strings.Repeat("1", 64),
		`{"verdict":"NOT_CONFIRMED","in_loop_gain_pct":75.0,"retested":[{"id":"s1","confirmed":false,"reason":"fresh seed mismatch"}]}`)
	_ = db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	c := suite.Campaigns[0]
	if c.Shapes.SynthesisHeadroomNats <= 0 {
		t.Fatalf("expected positive synthesis_headroom_nats, got %+v", c.Shapes)
	}
	if c.Confirm.ConfirmFallbackLossNats <= 1.0 {
		t.Fatalf("expected confirm_fallback_loss_nats ~= ln(4) ~ 1.386, got %+v", c.Confirm)
	}
	if c.Funnel.CounterfactualB0StopSavedPct != 25 || c.Funnel.CounterfactualB0StopKilledGain != 1 {
		t.Fatalf("expected B0 stop saved=25%% killed=1, got %+v", c.Funnel)
	}
	md := RenderTrajectoryAuditMarkdown(suite)
	if !strings.Contains(md, "B0<0.97x Stop (Saved/Killed)") || !strings.Contains(md, "Confirm (Loss nats)") {
		t.Fatalf("rendered markdown missing counterfactual columns:\n%s", md)
	}
}

func TestWhiteBoxTrajectoryAuditAndHTMLRender(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "whitebox.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-wb", State: "active"}); err != nil {
		t.Fatal(err)
	}

	srcBase := "def forward(q, k):\n    return q @ k.T\n"
	srcSingle := "import triton\n@triton.jit\ndef k1(q, k):\n    BLOCK_N: tl.constexpr = 16\n    acc = tl.dot(q, tl.trans(k))\n    return acc\ndef forward(q, k):\n    k1[(1,)](q, k, num_warps=8)\n"
	srcSpillFree := "import triton\n@triton.jit\ndef k1(q, k):\n    BLOCK_N: tl.constexpr = 32\n    BLOCK_D: tl.constexpr = 128\n    for d0 in range(0, 512, BLOCK_D):\n        acc = tl.dot(q, tl.trans(k))\n    return acc\ndef forward(q, k):\n    k1[(1,)](q, k, num_warps=8)\n"
	srcSplit := "import triton\n@triton.jit\ndef split_kv_kernel(q, k, partial_out, lse):\n    BLOCK_N: tl.constexpr = 32\n    for d0 in range(0, 512, 128):\n        acc = tl.dot(q, tl.trans(k))\n@triton.jit\ndef combine_kernel(partial_out, lse):\n    return partial_out\ndef forward(q, k):\n    split_kv_kernel[(8,)](q, k, None, None, num_warps=8)\n    combine_kernel[(1,)](None, None, num_warps=8)\n"
	sha := func(s string) string { return sha256HexBytes([]byte(s)) }
	shaBase, shaSingle, shaFree, shaSplit := sha(srcBase), sha(srcSingle), sha(srcSpillFree), sha(srcSplit)
	for _, item := range []struct {
		role, h, c string
	}{
		{"baseline", shaBase, srcBase},
		{"candidate", shaSingle, srcSingle},
		{"candidate", shaFree, srcSpillFree},
		{"candidate", shaSplit, srcSplit},
	} {
		if err := db.PutCampaignSource(ctx, store.CampaignSource{
			CampaignID: "camp-wb", SHA256: item.h, Ext: ".py", Role: item.role, Content: item.c,
		}); err != nil {
			t.Fatal(err)
		}
	}
	maxSubs := int64(12)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "camp-wb", BaselineSHA256: shaBase, MaxSubmissions: &maxSubs, StartedAt: "2026-12-28T01:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}

	addStep := func(dedup, purpose, parentID, parentSHA, srcSHA, fam, hyp string, injected []string, state, reason string, gpuMS int64, res string) string {
		sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: "camp-wb", DedupKey: dedup, Purpose: purpose,
			ParentID: parentID, ParentSHA256: parentSHA, SourceSHA256: srcSHA, SourceExt: ".py",
			Family: fam, Hypothesis: hyp, InjectedContext: injected,
		})
		if rerr != nil {
			t.Fatal(rerr)
		}
		if _, _, cerr := db.ClaimNextSubmission(ctx, "camp-wb", "w1"); cerr != nil {
			t.Fatal(cerr)
		}
		if _, ferr := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State: state, GPUMillis: gpuMS, ResultJSON: res, Reason: reason,
		}); ferr != nil {
			t.Fatal(ferr)
		}
		return sub.ID
	}

	s1 := addStep("d1", "score", "root", shaBase, shaSingle, "single_cta", "Fuse loop",
		nil, store.SubmissionDone, "", 12000,
		`{"verdict":"GAIN","accepted":true,"geomean_speedup":15.0,"n_regs":256,"n_spills":1820,"cases":[{"case":1,"verdict":"GAIN","baseline_us":150,"candidate_us":10}]}`)
	s2 := addStep("d2", "score", s1, shaSingle, shaFree, "dyn_d_chunk", "Dynamic D-chunk eliminates spills </script>",
		[]string{"kb:karsi::amd.gfx1100.triton.dynamic-ktile-vs-static-range-spill"}, store.SubmissionDone, "", 11000,
		`{"verdict":"GAIN","accepted":true,"geomean_speedup":48.0,"n_regs":252,"n_spills":0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":480,"candidate_us":10}]}`)
	s3 := addStep("d3", "quick", s2, shaFree, shaSplit, "split_kv", "2-stage split KV",
		nil, store.SubmissionDone, "", 6000,
		`{"verdict":"PASS_FASTER","all_cases":true,"geomean_speedup":124.9,"n_regs":252,"n_spills":0}`)
	_ = addStep("d4", "score", s2, shaFree, shaSplit, "split_kv", "Auto-promoted score cut off",
		nil, store.SubmissionVoid, "wall budget exceeded", 11500, `{}`)
	_ = addStep("d5", store.PurposeConfirm, s2, shaFree, shaFree, "dyn_d_chunk", "",
		nil, store.SubmissionDone, "", 20000,
		`{"verdict":"CONFIRMED","champion":"`+s2+`","geomean_speedup":47.5,"gain_vs_baseline_pct":97.89}`)
	// s6: zero_gpu_t0 lint reject with blank verdict must still count as RegressionOrFailSteps for injected ref.
	if t0Sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "camp-wb", DedupKey: "d6", Purpose: "quick",
		ParentID: s1, ParentSHA256: shaSingle, SourceSHA256: shaSplit, SourceExt: ".py",
		Family: "t0_bad", InjectedContext: []string{"kb:karsi::generic.triton.flash-attention-split-kv"},
	}); rerr != nil {
		t.Fatal(rerr)
	} else {
		_, _, _ = db.ClaimNextSubmission(ctx, "camp-wb", "w1")
		_, _ = db.FinishSubmission(ctx, t0Sub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, ZeroGPUT0: true, ResultJSON: `{"error_stage":"lint"}`,
		})
	}
	// s7: reactive KB spill mismatch (parent s1 has 1820 spills, child keeps >=512 spills and received unrelated kb:* card).
	_ = addStep("d7", "quick", s1, shaSingle, shaSingle, "unrelated_kb", "unrelated card",
		[]string{"kb:shared-memory-swizzling"}, store.SubmissionDone, "", 4000,
		`{"verdict":"PASS_SLOWER_THAN_PARENT","geomean_speedup":14.0,"n_regs":256,"n_spills":1700}`)
	// s8: void score followed by done score for same SHA must NOT falsely trigger void cutoff.
	shaRecovered := sha(srcSplit + "#recovered\n")
	_ = db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: "camp-wb", SHA256: shaRecovered, Ext: ".py", Role: "candidate", Content: srcSplit + "#recovered\n"})
	s8 := addStep("d8", "quick", s2, shaFree, shaRecovered, "recovered", "quick pass",
		nil, store.SubmissionDone, "", 5000,
		`{"verdict":"PASS_FASTER","all_cases":true,"geomean_speedup":130.0,"n_regs":252,"n_spills":0}`)
	_ = addStep("d9", "score", s2, shaFree, shaRecovered, "recovered", "voided attempt",
		nil, store.SubmissionVoid, "transient cutoff", 1000, `{}`)
	_ = addStep("d10", "score", s2, shaFree, shaRecovered, "recovered", "recovered score",
		nil, store.SubmissionDone, "", 8000,
		`{"verdict":"GAIN","accepted":true,"geomean_speedup":130.0,"n_regs":252,"n_spills":0}`)
	_ = db.Close()

	rawBefore, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	shaBefore := sha256.Sum256(rawBefore)

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	rawAfter, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if sha256.Sum256(rawAfter) != shaBefore {
		t.Fatalf("read-only white-box audit mutated SQLite bytes")
	}

	c := suite.Campaigns[0]
	if c.WhiteBox == nil || len(c.WhiteBox.Steps) != 10 {
		t.Fatalf("expected 10 white-box steps, got %+v", c.WhiteBox)
	}
	st1, st2, st3 := c.WhiteBox.Steps[0], c.WhiteBox.Steps[1], c.WhiteBox.Steps[2]
	if st1.Structure.ParallelTopology != "single_cta_fused" {
		t.Fatalf("expected s1 single_cta_fused, got %q", st1.Structure.ParallelTopology)
	}
	if st2.DeltaSpills == nil || *st2.DeltaSpills != -1820 {
		t.Fatalf("expected s2 delta_spills=-1820, got %v", st2.DeltaSpills)
	}
	if st2.CausalRole != "kb_guided_breakthrough" {
		t.Fatalf("expected s2 kb_guided_breakthrough, got %q", st2.CausalRole)
	}
	if st3.Structure.ParallelTopology != "split_kv_2stage" || st3.CausalRole != "quick_win_void_cutoff" {
		t.Fatalf("expected s3 split_kv_2stage + quick_win_void_cutoff, got topo=%q role=%q", st3.Structure.ParallelTopology, st3.CausalRole)
	}
	if c.WhiteBox.Steps[7].ID != s8 || c.WhiteBox.Steps[7].CausalRole == "quick_win_void_cutoff" {
		t.Fatalf("recovered score/done SHA must not be flagged as quick_win_void_cutoff: %+v", c.WhiteBox.Steps[7])
	}
	if c.WhiteBox.ReactiveSpillMismatchID == "" {
		t.Fatalf("expected ReactiveSpillMismatchID populated for unrelated kb:* on high-spill step")
	}
	if c.WhiteBox.DeadlineVoidWinnerID != s3 {
		t.Fatalf("expected deadline void winner %s, got %q", s3, c.WhiteBox.DeadlineVoidWinnerID)
	}
	foundVoidAct, foundMismatchAct := false, false
	for _, a := range c.Actions {
		if a.Category == "deadline-void-score-cutoff" {
			foundVoidAct = true
		}
		if a.Category == "reactive-kb-spill-mismatch" {
			foundMismatchAct = true
		}
	}
	if !foundVoidAct || !foundMismatchAct {
		t.Fatalf("expected deadline-void-score-cutoff and reactive-kb-spill-mismatch actions, got %+v", c.Actions)
	}
	foundT0Fail := false
	for _, attr := range suite.InjectedAttribution {
		if attr.Ref == "kb:karsi::generic.triton.flash-attention-split-kv" && attr.RegressionOrFailSteps == 1 {
			foundT0Fail = true
		}
	}
	if !foundT0Fail {
		t.Fatalf("expected zero_gpu_t0 lint reject counted in RegressionOrFailSteps, got %+v", suite.InjectedAttribution)
	}
	md := RenderTrajectoryAuditMarkdown(suite)
	for _, tok := range []string{"## 4. White-Box Causal Trajectory & Structural Deltas", "## 5. Injected Knowledge & Hint Causal Attribution", "kb_guided_breakthrough", "quick_win_void_cutoff"} {
		if !strings.Contains(md, tok) {
			t.Fatalf("markdown missing %q:\n%s", tok, md)
		}
	}
	html := RenderTrajectoryAuditHTML(suite)
	if !strings.Contains(html, `<script id="audit-data" type="application/json">`) {
		t.Fatalf("HTML missing embedded audit-data JSON script")
	}
	startIdx := strings.Index(html, `<script id="audit-data" type="application/json">`) + len(`<script id="audit-data" type="application/json">`)
	endIdx := strings.Index(html[startIdx:], "</script>")
	if endIdx < 0 {
		t.Fatalf("HTML missing closing script tag")
	}
	payload := html[startIdx : startIdx+endIdx]
	var decoded TrajectoryAuditSuite
	if err := json.Unmarshal([]byte(payload), &decoded); err != nil {
		t.Fatalf("embedded audit-data JSON failed to unmarshal (likely truncated by unescaped </script>): %v\npayload=%s", err, payload)
	}
	if len(decoded.Campaigns) != 1 || decoded.Campaigns[0].WhiteBox == nil || len(decoded.Campaigns[0].WhiteBox.Steps) < 2 {
		t.Fatalf("unexpected decoded HTML suite: %+v", decoded)
	}
	if gotHyp := decoded.Campaigns[0].WhiteBox.Steps[1].Hypothesis; gotHyp != "Dynamic D-chunk eliminates spills </script>" {
		t.Fatalf("expected round-tripped </script> hypothesis, got %q", gotHyp)
	}
}

func addTestAuditSub(t *testing.T, ctx context.Context, db *store.DB, campaignID, dedup, purpose, fam, sha string, gpuMS int64, res string) {
	t.Helper()
	sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: campaignID, DedupKey: dedup, Purpose: purpose, ParentID: "root",
		ParentSHA256: strings.Repeat("a", 64), SourceSHA256: sha, SourceExt: ".py", Family: fam,
	})
	if rerr != nil {
		t.Fatal(rerr)
	}
	if _, _, cerr := db.ClaimNextSubmission(ctx, campaignID, "w1"); cerr != nil {
		t.Fatal(cerr)
	}
	if _, ferr := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, GPUMillis: gpuMS, ResultJSON: res,
	}); ferr != nil {
		t.Fatal(ferr)
	}
}

func TestAnAutotunedKernelIsOneKernel(t *testing.T) {
	t.Parallel()
	one := "@triton.autotune(configs=[triton.Config({})], key=[])\n@triton.jit\ndef k(x):\n    pass\n"
	if fp := extractKernelStructure(one, ".py"); fp.TritonJITCount != 1 || fp.ParallelTopology != "single_cta_fused" {
		t.Errorf("one kernel: %d kernels, %s", fp.TritonJITCount, fp.ParallelTopology)
	}
	if fp := extractKernelStructure(one+one, ".py"); fp.TritonJITCount != 2 || fp.ParallelTopology != "two_pass_materialized" {
		t.Errorf("two kernels: %d kernels, %s", fp.TritonJITCount, fp.ParallelTopology)
	}
}

// "dominant" holds the letters nan, and "FlashInfer" the letters inf.
func TestOnlyTheWordMakesANonFiniteFailure(t *testing.T) {
	t.Parallel()
	for text, want := range map[string]string{
		"regression; memory traffic stays dominant": "perf_regression",
		"regression on the FlashInfer workload":     "perf_regression",
		"output has NaN at row 3":                   "numerical_mismatch",
		"nan_count=4":                               "numerical_mismatch",
	} {
		if got := classifyStepFailure("FAIL_X", "", text, ""); got != want {
			t.Errorf("classifyStepFailure(%q) = %s, want %s", text, got, want)
		}
	}
	if class, _ := ClassifyFailure("FAIL_X", "the dominant cost is the gather", "", ""); class == "numerical_mismatch" {
		t.Errorf("ClassifyFailure calls a dominant cost a %s", class)
	}
}
