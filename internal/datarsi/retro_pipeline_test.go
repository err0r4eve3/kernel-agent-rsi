package datarsi

import (
	"context"
	"database/sql"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRunRetroPipelineStratifiesAndSelfLints(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-confirmed", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-unconfirmed", State: "active"}); err != nil {
		t.Fatal(err)
	}
	for _, cid := range []string{"c-confirmed", "c-unconfirmed"} {
		maxSubs := int64(8)
		if err := db.CreateCampaignContract(ctx, store.CampaignContract{
			CampaignID: cid, BaselineSHA256: "p0", MaxSubmissions: &maxSubs, StartedAt: "2026-12-26T00:00:00Z",
		}); err != nil {
			t.Fatal(err)
		}
	}
	recordDone := func(cid, dedup, resultJSON string, gpuMS int64) {
		t.Helper()
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: cid, DedupKey: dedup, Purpose: store.PurposeConfirm,
			ParentID: "root", ParentSHA256: "p0", SourceSHA256: dedup, SourceExt: ".py", Family: "vec",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, cid, "w1"); err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, GPUMillis: gpuMS, ResultJSON: resultJSON,
		}); err != nil {
			t.Fatal(err)
		}
	}
	recordDone("c-confirmed", "sub-c1", `{"verdict":"CONFIRMED","champion":"sub-s1","in_loop_gain_pct":25.0,"gain_vs_baseline_pct":24.0}`, 12000)
	recordDone("c-unconfirmed", "sub-u1", `{"verdict":"NOT_CONFIRMED","in_loop_gain_pct":40.0,"reason":"fresh-seed flip"}`, 8000)
	if _, err := IngestTrajectories(ctx, db, []Trajectory{{
		EpisodeID: "ep-kb-gain-1", CampaignID: "c-confirmed", ArchTag: "gfx1100",
		Family: "row_local_1d", BottleneckTag: "mem_bw", Verdict: "GAIN",
		SpeedupPct: 24.0, SOLDelta: 0.08, Summary: "1D row-local tile improved memory bandwidth",
		DiffHunk: "+BLOCK=256",
	}}, IngestOptions{CampaignID: "c-confirmed", ArchTag: "gfx1100"}); err != nil {
		t.Fatal(err)
	}
	// Recurring verified friction across 2 campaigns.
	for _, cid := range []string{"c-confirmed", "c-unconfirmed"} {
		if _, _, err := db.RecordFriction(ctx, store.Friction{
			CampaignID: cid, Source: store.FrictionEngine, Kind: "wasted-effort",
			Signature: "stuck-loop:duplicate-source", Tool: "campaign_submit",
			Text: "Duplicate source submitted back-to-back", Hits: 1, Status: "open",
		}); err != nil {
			t.Fatal(err)
		}
	}
	_ = db.Close()

	// Seed an enforcer registry with a recurring prose rule that should be escalated to lint.
	enfPath := filepath.Join(tmp, "enforcers.json")
	reg, err := rsi.OpenEnforcerRegistry(enfPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := reg.Upsert(rsi.EnforcerEntry{
		RuleID:           "single-var-repeat",
		Title:            "Always isolate one variable per submission",
		Tier:             rsi.TierProse,
		Enforcer:         "skills/kernel-agent-rsi/SKILL.md",
		EvidenceEpisodes: []string{"ep-a", "ep-b"},
	}, false); err != nil {
		t.Fatal(err)
	}
	if err := reg.Save(); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	outDir := filepath.Join(tmp, "out")
	emitKBDir := filepath.Join(tmp, "emitted_kb")
	pkt, md, err := RunRetroPipeline(ctx, RetroPipelineConfig{
		DBPaths:          []string{dbPath},
		ArchTag:          "gfx1100",
		OutDir:           outDir,
		EmitKBCardsDir:   emitKBDir,
		EnforcerRegistry: enfPath,
		Strict:           true,
		Verifier:         vc,
	})
	if err != nil {
		t.Fatalf("RunRetroPipeline failed: %v\nmd:\n%s", err, md)
	}
	if len(pkt.DistilledCards) != 1 {
		t.Fatalf("expected 1 distilled KB card from CONFIRMED campaign, got %+v", pkt.DistilledCards)
	}
	if pkt.EvidenceBoundary.ConfirmedCampaigns != 1 || pkt.EvidenceBoundary.VaGIsolatedCount < 1 {
		t.Fatalf("expected 1 confirmed and >=1 VaG isolated, got %+v", pkt.EvidenceBoundary)
	}
	if len(pkt.EnforcerEscalations) != 1 || pkt.EnforcerEscalations[0] != "single-var-repeat" {
		t.Fatalf("expected single-var-repeat escalation, got %+v", pkt.EnforcerEscalations)
	}
	if pkt.LintReport == nil || !pkt.LintReport.Passed {
		t.Fatalf("expected passing lint_report, got %+v", pkt.LintReport)
	}
	for _, fname := range []string{"retro-packet.json", "retro-report.md"} {
		if _, err := os.Stat(filepath.Join(outDir, fname)); err != nil {
			t.Fatalf("expected %s written: %v", fname, err)
		}
	}

	// Verify WriteRetroState / ReadRetroState roundtrip.
	stateDir := filepath.Join(tmp, "camp")
	if err := WriteRetroState(stateDir, pkt); err != nil {
		t.Fatal(err)
	}
	got, err := ReadRetroState(stateDir)
	if err != nil || got.Schema != "karsi-retro/v1" {
		t.Fatalf("ReadRetroState failed: %+v err=%v", got, err)
	}

	// Verify RL06 rejects recurring prose item without why_not_higher_layer.
	badPkt := pkt
	badPkt.LayeredActions = []RetroActionItem{{
		ID: "bad-1", Layer: "prose", Category: "test", TargetOwner: "SKILL.md",
		Summary: "Left in prose", EvidenceIDs: []string{"ep-1"}, RecurrenceCampaigns: 2,
	}}
	jb, _ := json.Marshal(badPkt)
	rep, err := vc.LintRetro(string(jb), verify.RetroLintConfig{RequireStrictLayers: true})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Passed {
		t.Fatalf("expected RL06 to reject recurring prose without why_not_higher_layer, got %+v", rep)
	}
}

func TestRunRetroPipelineStrictPassesRL05OnCleanLedger(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "clean.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-clean", State: "active"}); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(5)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "c-clean", BaselineSHA256: "p0", MaxSubmissions: &maxSubs, StartedAt: "2026-12-27T00:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-clean", DedupKey: "sub-clean-1", Purpose: store.PurposeConfirm,
		ParentID: "root", ParentSHA256: "p0", SourceSHA256: "s0", SourceExt: ".py", Family: "fusion",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ClaimNextSubmission(ctx, "c-clean", "w1"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, GPUMillis: 5000,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"c-clean-s0001","gain_vs_baseline_pct":50.0}`,
	}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	pkt, md, err := RunRetroPipeline(ctx, RetroPipelineConfig{
		DBPaths:  []string{dbPath},
		ArchTag:  "sm_89",
		Strict:   true,
		Verifier: vc,
	})
	if err != nil {
		t.Fatalf("expected strict RunRetroPipeline to pass RL05 on clean ledger, got: %v\nmd:\n%s", err, md)
	}
	if len(pkt.EvidenceBoundary.ProvenanceSources) == 0 {
		t.Fatalf("expected ProvenanceSources populated, got %+v", pkt.EvidenceBoundary)
	}
}

func TestDistillCampaignReadOnlyLegacyDBAndRound4(t *testing.T) {
	t.Parallel()
	if got := round4(-0.12346); got != -0.1235 {
		t.Fatalf("round4(-0.12346) = %v, want -0.1235", got)
	}
	if got := round4(0.12346); got != 0.1235 {
		t.Fatalf("round4(0.12346) = %v, want 0.1235", got)
	}
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy.db")
	rw, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	_ = rw.Close()
	// Explicitly drop datarsi_trajectories to simulate a true pre-datarsi legacy database.
	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rawDB.ExecContext(ctx, `DROP TABLE IF EXISTS datarsi_trajectories`); err != nil {
		rawDB.Close()
		t.Fatalf("drop datarsi_trajectories: %v", err)
	}
	var tableCount int
	if err := rawDB.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='datarsi_trajectories'`).Scan(&tableCount); err != nil {
		rawDB.Close()
		t.Fatal(err)
	}
	_ = rawDB.Close()
	if tableCount != 0 {
		t.Fatalf("expected legacy DB precondition without datarsi_trajectories, got count=%d", tableCount)
	}
	ro, err := store.OpenReadOnly(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ro.Close()
	// Legacy DB has no datarsi_trajectories table: ReadOnly distill must succeed without DDL errors.
	rep, err := DistillCampaign(ctx, ro, DistillConfig{
		CampaignID: "legacy-camp",
		Hardware:   HardwareContext{Arch: "gfx1100"},
		ReadOnly:   true,
	}, nil)
	if err != nil {
		t.Fatalf("ReadOnly DistillCampaign failed on legacy DB: %v", err)
	}
	if rep.Processed != 0 || rep.Admitted != 0 {
		t.Fatalf("unexpected legacy distill report: %+v", rep)
	}
}
