package bench

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestBuildAndVerifyBenchmarkSuiteIsolatesRegimesAndRestrictedArchs(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	scanRoot := filepath.Join(tmp, "scratch")
	datasetDir := filepath.Join(tmp, "dataset")
	suiteDir := filepath.Join(tmp, "suite")
	docOut := filepath.Join(tmp, "dataset-catalog.json")

	baseSrc := "def ref_op(x):\n    return x\n"
	candSrc := "def fast_op(x):\n    return x * 1\n"
	baseSHA := sha256Hex([]byte(baseSrc))
	candSHA := sha256Hex([]byte(candSrc))

	// 1. Autonomous CONFIRMED campaign with inline sources -> MUST appear in Evol-Corpus rlvr_confirmed.
	autoDir := filepath.Join(scanRoot, "auto-run")
	db, err := store.Open(filepath.Join(autoDir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "auto-cdro-1", Name: "auto-cdro-1", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "auto-cdro-1",
		ConfigJSON:     `{"arch_spec":{"name":"gfx1100"},"operator":"chunk_delta_rule_output"}`,
		BaselineSHA256: baseSHA,
		StartedAt:      "2026-12-28T02:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: "auto-cdro-1", SHA256: baseSHA, Ext: ".py", Role: "baseline", Content: baseSrc,
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: "auto-cdro-1", SHA256: candSHA, Ext: ".py", Role: "candidate", Content: candSrc,
	}); err != nil {
		t.Fatal(err)
	}
	s1, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "auto-cdro-1-s0001", CampaignID: "auto-cdro-1", DedupKey: "d1", Attempt: 1,
		Purpose: "score", ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: candSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, s1.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  2000,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":80.0,"geomean_speedup":5.0}`,
	}); err != nil {
		t.Fatal(err)
	}
	sc, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "auto-cdro-1-s0002", CampaignID: "auto-cdro-1", DedupKey: "dc", Attempt: 1,
		Purpose: store.PurposeConfirm, ParentID: s1.ID, ParentSHA256: candSHA, SourceSHA256: candSHA, SourceExt: ".py", QuotaExempt: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sc.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  2000,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"auto-cdro-1-s0001","source_sha256":"` + candSHA + `","gain_vs_baseline_pct":80.0}`,
	}); err != nil {
		t.Fatal(err)
	}
	champ := s1.ID
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, "auto-cdro-1", &champ, 0, "closed", &reason, "2026-12-28T02:05:00Z"); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	// 2. Prewritten stress op_report.json -> MUST enter dataset runs, MUST NOT contaminate Evol-Corpus.
	stressDir := filepath.Join(scanRoot, "2026-12-25-deepseek-overnight-rsi", "wave1")
	if err := os.MkdirAll(stressDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stressDir, "cand_v1.py"), []byte(candSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stressDir, "op_report.json"), []byte(`{
		"campaign_id": "stress-a100-1",
		"operator": "fused_qk_rmsnorm",
		"confirmation": "CONFIRMED",
		"vs_ref": 12.5,
		"submissions": [{"id": "stress-a100-1-s0001", "file": "cand_v1.py", "parent": "root"}]
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := datarsi.HarvestCorpus(ctx, datarsi.HarvestOptions{
		WorkspaceRoot: tmp,
		DatasetDir:    datasetDir,
		ScanRoots:     []string{scanRoot},
	}); err != nil {
		t.Fatalf("HarvestCorpus: %v", err)
	}

	manifest, err := BuildBenchmarkSuite(BenchmarkSuiteConfig{
		DatasetDir: datasetDir,
		OutDir:     suiteDir,
	})
	if err != nil {
		t.Fatalf("BuildBenchmarkSuite: %v", err)
	}
	if manifest.CampaignCore8Count != 8 {
		t.Fatalf("expected 8 core8 tasks, got %d", manifest.CampaignCore8Count)
	}
	if manifest.EvolBySplit["rlvr_confirmed"] == 0 {
		t.Fatalf("expected autonomous CONFIRMED sample in rlvr_confirmed, got %+v", manifest.EvolBySplit)
	}
	if _, err := VerifyBenchmarkSuite(suiteDir); err != nil {
		t.Fatalf("VerifyBenchmarkSuite: %v", err)
	}
	doc, err := ExportPublicCatalogDoc(datasetDir, suiteDir, docOut)
	if err != nil {
		t.Fatalf("ExportPublicCatalogDoc: %v", err)
	}
	if doc.PublicRuns != 2 || len(doc.Core8TaskIDs) != 8 {
		t.Fatalf("unexpected catalog doc: %+v", doc)
	}
}
