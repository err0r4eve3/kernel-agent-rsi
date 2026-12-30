package datarsi

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestM2VerifyCorpusIntegrityRejectsMissingTablesOnZeroCounts(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cat := CorpusCatalog{
		Schema:         CorpusSchemaV1,
		TableChecksums: map[string]string{},
	}
	b, _ := json.Marshal(cat)
	if err := os.WriteFile(filepath.Join(dir, CorpusCatalogFile), b, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := VerifyCorpusIntegrity(dir); err == nil {
		t.Fatalf("DA19: expected VerifyCorpusIntegrity to reject catalog with missing required tables")
	}
}

func TestM2OpReportAndOpCacheDoNotFabricatePassOrConfirmed(t *testing.T) {
	t.Parallel()
	col := &corpusCollector{
		runs: make(map[string]*runBundle),
		meas: make(map[string]CorpusMeasurement),
	}
	col.harvestJSONBytes("/tmp/op_report.json", []byte(`{
		"campaign_id": "op-missing-conf",
		"operator": "rms_norm",
		"vs_ref": 1.5
	}`))
	if rb := col.runs["op-missing-conf"]; rb == nil || rb.run.Verdict != "UNCONFIRMED" || rb.steps[0].Accepted {
		t.Fatalf("DA25: op_report without confirmation must be UNCONFIRMED and unaccepted, got %+v", rb)
	}

	col.harvestJSONBytes("/tmp/op_report_fail.json", []byte(`{
		"campaign_id": "op-failed-conf",
		"operator": "rms_norm",
		"confirmation": "NOT_CONFIRMED",
		"vs_ref": 1.5
	}`))
	if rb := col.runs["op-failed-conf"]; rb == nil || rb.run.Verdict != "NOT_CONFIRMED" || rb.steps[0].Accepted {
		t.Fatalf("DA25: op_report with NOT_CONFIRMED must stay NOT_CONFIRMED and unaccepted, got %+v", rb)
	}

	col.harvestJSONBytes("/tmp/opcache_no_ok.json", []byte(`{
		"op": "rms_norm",
		"tag": "t1",
		"abba_vs_ref": {"speedup": 1.8}
	}`))
	var noOKRun *runBundle
	var failRun *runBundle
	for _, rb := range col.runs {
		if strings.Contains(rb.run.RunID, "-t1-") {
			noOKRun = rb
		}
		if strings.Contains(rb.run.RunID, "-t2-") {
			failRun = rb
		}
	}
	_ = failRun
	if noOKRun == nil || noOKRun.run.Verdict != "ABBA_MEASURED" || noOKRun.steps[0].Accepted {
		t.Fatalf("DA25: opcache without ok must be ABBA_MEASURED and unaccepted, got %+v", noOKRun)
	}

	col.harvestJSONBytes("/tmp/opcache_fail.json", []byte(`{
		"op": "rms_norm",
		"tag": "t2",
		"abba_vs_ref": {"ok": false, "speedup": 1.8}
	}`))
	for _, rb := range col.runs {
		if strings.Contains(rb.run.RunID, "-t2-") {
			failRun = rb
		}
	}
	if failRun == nil || failRun.run.Verdict != "ABBA_FAIL" || failRun.steps[0].Accepted {
		t.Fatalf("DA25: opcache with ok=false must be ABBA_FAIL and unaccepted, got %+v", failRun)
	}
}

func TestM2SanitizePublicTextRedactsFullSSHPassAndPrivateKeys(t *testing.T) {
	t.Parallel()
	sp := "ssh" + "pass -p"
	in := "cmd: " + sp + " SuperSecretPass99 ssh root@192.0.2.1 && " + sp + " 'quoted pass!' ls"
	out := sanitizePublicText(in)
	if strings.Contains(out, "SuperSecretPass99") || strings.Contains(out, "quoted pass!") {
		t.Fatalf("DA79: sshpass password leaked in sanitized text: %q", out)
	}

	pem := "before\n-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAsecretbody12345\nmorekeydata\n-----END " + "RSA PRIVATE KEY-----\nafter"
	pemOut := sanitizePublicText(pem)
	if strings.Contains(pemOut, "secretbody12345") || strings.Contains(pemOut, "morekeydata") || strings.Contains(pemOut, "PRIVATE KEY") {
		t.Fatalf("DA79: private key body leaked in sanitized text: %q", pemOut)
	}
	if !strings.Contains(pemOut, "before") || !strings.Contains(pemOut, "after") {
		t.Fatalf("DA79: surrounding prose lost in sanitized text: %q", pemOut)
	}
}

func TestM2IngestMemoryStoreMultiCampaignIsolationAndClusterPruning(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)
	ms, err := memory.Open(filepath.Join(t.TempDir(), "mem"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ms.Close()

	for _, ep := range []memory.EpisodeInput{
		{ID: "ep-1", Kind: "experiment", Family: "tiling", Verdict: "COMPILE_ERROR", Trace: "syntax error", Summary: "bad"},
		{ID: "ep-2", Kind: "experiment", Parent: "ep-1", Family: "tiling", Verdict: "COMPILE_ERROR", Trace: "syntax error", Summary: "bad2"},
	} {
		if _, err := ms.AppendEpisode(ep); err != nil {
			t.Fatal(err)
		}
	}

	if _, err := IngestMemoryStore(ctx, db, ms, IngestOptions{CampaignID: "camp-a"}); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestMemoryStore(ctx, db, ms, IngestOptions{CampaignID: "camp-b"}); err != nil {
		t.Fatal(err)
	}
	rowsA, err := ListTrajectories(ctx, db, "camp-a")
	if err != nil || len(rowsA) != 2 {
		t.Fatalf("DA91: camp-a lost rows after camp-b import: len=%d err=%v", len(rowsA), err)
	}
	rowsB, err := ListTrajectories(ctx, db, "camp-b")
	if err != nil || len(rowsB) != 2 {
		t.Fatalf("DA91: camp-b expected 2 rows, got len=%d err=%v", len(rowsB), err)
	}
	// Direct IngestTrajectories must refuse stealing an episode_id owned by camp-a.
	if _, err := IngestTrajectories(ctx, db, []Trajectory{{EpisodeID: "ep-1", Verdict: "GAIN"}}, IngestOptions{CampaignID: "camp-b"}); err == nil {
		t.Fatalf("DA91: expected direct cross-campaign episode_id overwrite to fail")
	}

	// DA89: Seed a standalone friction cluster alongside the compile_error cluster, then regrade ep-1 & ep-2 to GAIN.
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID: "camp-a", Source: store.FrictionEngine, Kind: "wasted-effort",
		Signature: "dup-src", Text: "duplicate source", Hits: 2,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestCampaignLedger(ctx, db, "", IngestOptions{CampaignID: "camp-a"}); err != nil {
		t.Fatal(err)
	}
	// Regrade ep-1 and ep-2 to GAIN and rebuild clusters.
	if _, err := db.Raw().ExecContext(ctx, `UPDATE datarsi_trajectories SET verdict = 'GAIN', regraded = 1 WHERE campaign_id = 'camp-a'`); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestTrajectories(ctx, db, nil, IngestOptions{CampaignID: "camp-a"}); err != nil {
		t.Fatal(err)
	}
	clusters, err := ListFailureClusters(ctx, db, "camp-a", 1, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, cl := range clusters {
		if cl.FailClass == "compile_error" {
			t.Fatalf("DA89: stale compile_error cluster remained after all members became GAIN: %+v", cl)
		}
	}
	hasFriction := false
	for _, cl := range clusters {
		if strings.HasPrefix(cl.FailClass, "friction:") {
			hasFriction = true
		}
	}
	if !hasFriction {
		t.Fatalf("DA89: standalone friction cluster was dropped during cluster rebuild: %+v", clusters)
	}
}

func TestM2RetroPipelineDoesNotLeaveUnlintedKBCardsOnDisk(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "retro.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-bad-card", State: "active"}); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(4)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "c-bad-card", BaselineSHA256: "p0", MaxSubmissions: &maxSubs, StartedAt: "2026-12-28T00:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-bad-card", DedupKey: "sub-1", Purpose: store.PurposeConfirm,
		ParentID: "root", ParentSHA256: "p0", SourceSHA256: "s0", SourceExt: ".py", Family: "vec",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ClaimNextSubmission(ctx, "c-bad-card", "w1"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, GPUMillis: 4000,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"c-bad-card-s0001","gain_vs_baseline_pct":30.0}`,
	}); err != nil {
		t.Fatal(err)
	}
	// Trajectory uses an arch/summary that emits a card missing required KB lint fields if unvalidated,
	// or we test DistillCampaign ValidateCardJSON directly + RunRetroPipeline fail-closed cleanup.
	if _, err := IngestTrajectories(ctx, db, []Trajectory{{
		EpisodeID: "ep-1", CampaignID: "c-bad-card", ArchTag: "gfx1100",
		Family: "vec", BottleneckTag: "bw", Verdict: "GAIN",
		SpeedupPct: 30.0, SOLDelta: 0.1, Summary: "vectorized load", DiffHunk: "+vec4",
	}}, IngestOptions{CampaignID: "c-bad-card", ArchTag: "gfx1100"}); err != nil {
		t.Fatal(err)
	}
	emitDir := filepath.Join(tmp, "kb_out")
	_, derr := DistillCampaign(ctx, db, DistillConfig{
		CampaignID: "c-bad-card",
		Hardware:   HardwareContext{Arch: "gfx1100"},
		Limits:     rsi.HardwareLimits{RequireBoundary: true},
		OutDir:     emitDir,
		ReadOnly:   true,
		ValidateCardJSON: func(cardPath string, _ []byte) error {
			return os.ErrInvalid
		},
	}, nil)
	if derr == nil {
		t.Fatalf("DA107: expected DistillCampaign to fail when ValidateCardJSON rejects card")
	}
	ents, _ := os.ReadDir(emitDir)
	if len(ents) != 0 {
		t.Fatalf("DA107: rejected card file was written to disk: %v", ents)
	}
}
