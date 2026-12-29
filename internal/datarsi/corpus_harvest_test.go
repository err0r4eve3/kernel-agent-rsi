package datarsi

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func writeTarGzFixture(t *testing.T, dst string, entries map[string]string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)
	for name, body := range entries {
		b := []byte(body)
		if err := tw.WriteHeader(&tar.Header{
			Name:     name,
			Mode:     0o644,
			Size:     int64(len(b)),
			Typeflag: tar.TypeReg,
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(b); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestHarvestCorpusMultiSourceBackfillAndPrivacySplit(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	scanRoot := filepath.Join(tmp, "scratch")
	datasetDir := filepath.Join(tmp, "dataset")

	baseSrc := "import triton\ndef kernel_base(x):\n    return x * 2\n"
	candSrc := "import triton\ndef kernel_fast(x):\n    # coalesced vector tile\n    return x + x\n"
	baseSHA := sha256HexBytes([]byte(baseSrc))
	candSHA := sha256HexBytes([]byte(candSrc))

	// 1. Create a public gfx1100 SQLite campaign WITHOUT inline campaign_sources,
	//    and put its candidate/baseline sources inside a separate .tar.gz archive to test CAS backfill.
	dbPath := filepath.Join(scanRoot, "exp-winhome", "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "pub-dsa-r1", Name: "pub-dsa-r1", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "pub-dsa-r1",
		ConfigJSON:     `{"arch_spec":{"name":"gfx1100"},"operator":"dsa_sparse_attention","kb_holdout_same_task":true}`,
		BaselineSHA256: baseSHA,
		StartedAt:      "2026-12-28T01:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "pub-dsa-r1-s0001",
		CampaignID:   "pub-dsa-r1",
		DedupKey:     "dk-1",
		Attempt:      1,
		Purpose:      "score",
		ParentID:     "root",
		ParentSHA256: baseSHA,
		SourceSHA256: candSHA,
		SourceExt:    ".py",
		Family:       "split_k",
		Hypothesis:   "Split-K on /root/karsi/private_dir/dsa.py host 10.20.30.40",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  4200,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":75.0,"geomean_speedup":4.0,"n_regs":96,"n_spills":0}`,
	}); err != nil {
		t.Fatal(err)
	}
	confSub, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "pub-dsa-r1-s0002",
		CampaignID:   "pub-dsa-r1",
		DedupKey:     "dk-conf",
		Attempt:      1,
		Purpose:      store.PurposeConfirm,
		ParentID:     sub.ID,
		ParentSHA256: candSHA,
		SourceSHA256: candSHA,
		SourceExt:    ".py",
		QuotaExempt:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, confSub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  3100,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"pub-dsa-r1-s0001","source_sha256":"` + candSHA + `","gain_vs_baseline_pct":75.0}`,
	}); err != nil {
		t.Fatal(err)
	}
	champID := sub.ID
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, "pub-dsa-r1", &champID, 0, "closed", &reason, "2026-12-28T01:10:00Z"); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	// Duplicate copy of the same DB under stage/ to test deduplication + provenance merge.
	dupDBPath := filepath.Join(scanRoot, "stage_copy", "campaigns.db")
	if err := os.MkdirAll(filepath.Dir(dupDBPath), 0o755); err != nil {
		t.Fatal(err)
	}
	rawDB, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dupDBPath, rawDB, 0o644); err != nil {
		t.Fatal(err)
	}

	// Put actual source files only inside a .tar.gz archive!
	writeTarGzFixture(t, filepath.Join(scanRoot, "archives", "sources_pack.tar.gz"), map[string]string{
		"sources/" + baseSHA + ".py":   baseSrc,
		"sources/" + candSHA + ".py":   candSrc,
		"sources/._" + candSHA + ".py": "appledouble-garbage",
	})

	// 2. Create a restricted C600 / xcore1500 evidence file that MUST land in private/.
	privEvDir := filepath.Join(scanRoot, "c600-exp")
	if err := os.MkdirAll(privEvDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(privEvDir, "c600-day0.json"), []byte(`{
		"schema": "karsi-evidence/v1",
		"episode_id": "c600-day0-test",
		"date": "2026-12-24",
		"device": {"arch": "xcore1500", "device_name": "MetaX C600"}
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	// 3. Create a rank-reversal timing control JSONL.
	timingDir := filepath.Join(scanRoot, "2026-12-29-bias-rank-reversal")
	if err := os.MkdirAll(timingDir, 0o755); err != nil {
		t.Fatal(err)
	}
	timingRows := strings.Join([]string{
		`{"phase":"idle","op":"rms_norm","case":1,"one_bytes":1024,"proto":"BIAS_IDLE_NO_PRELOAD","cand_id":"cand_a","samples_us":[20.0,20.2],"median_us":20.1}`,
		`{"phase":"idle","op":"rms_norm","case":1,"one_bytes":1024,"proto":"BIAS_IDLE_NO_PRELOAD","cand_id":"cand_b","samples_us":[18.0,18.2],"median_us":18.1}`,
		`{"phase":"hot","op":"rms_norm","case":1,"one_bytes":1024,"proto":"GT_IDLE_PAIRED_HOT","cand_id":"cand_a","samples_us":[15.0,15.2],"median_us":15.1}`,
		`{"phase":"hot","op":"rms_norm","case":1,"one_bytes":1024,"proto":"GT_IDLE_PAIRED_HOT","cand_id":"cand_b","samples_us":[17.0,17.2],"median_us":17.1}`,
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(timingDir, "pilot_rows.jsonl"), []byte(timingRows), 0o644); err != nil {
		t.Fatal(err)
	}

	cat, err := HarvestCorpus(ctx, HarvestOptions{
		WorkspaceRoot: tmp,
		DatasetDir:    datasetDir,
		ScanRoots:     []string{scanRoot},
	})
	if err != nil {
		t.Fatalf("HarvestCorpus: %v", err)
	}
	if len(cat.UnparsedErrors) != 0 {
		t.Fatalf("unexpected unparsed errors: %v", cat.UnparsedErrors)
	}
	if cat.BackfilledSourceCampaigns != 1 || cat.FullSourceCampaigns != 1 {
		t.Fatalf("expected 1 backfilled full-source campaign, got catalog=%+v", cat)
	}
	if cat.PrivateRuns != 1 || cat.PublicRuns != 2 {
		t.Fatalf("expected 2 public runs and 1 private run, got pub=%d priv=%d", cat.PublicRuns, cat.PrivateRuns)
	}
	if err := VerifyCorpusIntegrity(datasetDir); err != nil {
		t.Fatalf("VerifyCorpusIntegrity: %v", err)
	}

	pubSteps, err := ReadCorpusSteps(datasetDir, VisibilityPublic)
	if err != nil {
		t.Fatal(err)
	}
	if len(pubSteps) != 2 {
		t.Fatalf("expected 2 public steps, got %d", len(pubSteps))
	}
	for _, st := range pubSteps {
		if strings.Contains(st.Hypothesis, "/root/") || strings.Contains(st.Hypothesis, "10.20.30.40") {
			t.Fatalf("public step leaked host path or IP: %q", st.Hypothesis)
		}
		gotBytes, berr := ReadCorpusBlob(datasetDir, VisibilityPublic, st.BlobRelPath, st.SourceSHA256)
		if berr != nil {
			t.Fatalf("ReadCorpusBlob: %v", berr)
		}
		if string(gotBytes) != candSrc {
			t.Fatalf("recovered blob mismatch: got %q", string(gotBytes))
		}
	}

	// Delete the raw scratch folder completely, then run HarvestCorpus on a brand-new empty root:
	// additive preload MUST preserve all prior runs, steps, measurements, and CAS source blobs!
	if err := os.RemoveAll(scanRoot); err != nil {
		t.Fatal(err)
	}
	emptyScan := filepath.Join(tmp, "new-empty-scratch")
	if err := os.MkdirAll(emptyScan, 0o755); err != nil {
		t.Fatal(err)
	}
	catAfterPrune, err := HarvestCorpus(ctx, HarvestOptions{
		WorkspaceRoot: tmp,
		DatasetDir:    datasetDir,
		ScanRoots:     []string{emptyScan},
	})
	if err != nil {
		t.Fatalf("HarvestCorpus after scratch prune: %v", err)
	}
	if catAfterPrune.DedupedRuns != cat.DedupedRuns || catAfterPrune.TotalSourceBlobs != cat.TotalSourceBlobs || catAfterPrune.TotalMeasurements != cat.TotalMeasurements {
		t.Fatalf("additive HarvestCorpus lost records after scratch prune: before=%+v after=%+v", cat, catAfterPrune)
	}
	if err := VerifyCorpusIntegrity(datasetDir); err != nil {
		t.Fatalf("VerifyCorpusIntegrity after scratch prune: %v", err)
	}
}
