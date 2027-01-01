package datarsi

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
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
	t.Parallel()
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

	// 2. Create a C600 / xcore1500 evidence file (MUST also be public & transparent) and an explicit nda-private sentinel file (MUST land in private/).
	c600EvDir := filepath.Join(scanRoot, "c600-exp")
	if err := os.MkdirAll(c600EvDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(c600EvDir, "c600-day0.json"), []byte(`{
		"schema": "karsi-evidence/v1",
		"episode_id": "c600-day0-test",
		"date": "2026-12-24",
		"device": {"arch": "xcore1500", "device_name": "MetaX C600"}
	}`), 0o644); err != nil {
		t.Fatal(err)
	}
	privEvDir := filepath.Join(scanRoot, "nda-private-exp")
	if err := os.MkdirAll(privEvDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(privEvDir, "nda-day0.json"), []byte(`{
		"schema": "karsi-evidence/v1",
		"episode_id": "nda-private-test",
		"date": "2026-12-24",
		"device": {"arch": "nda-private", "device_name": "NDA Prototype"}
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	// 3. Create a public N260 / xcore1020 SQLite campaign (with px-ts host alias and MACA .cu source)
	//    and verify it lands in public/ with host alias sanitized to metax-n260.
	n260Src := "#include <cuda_runtime.h>\n__global__ void n260_fast(float* x) { x[threadIdx.x] *= 2.0f; }\n"
	n260SHA := sha256HexBytes([]byte(n260Src))
	n260DBPath := filepath.Join(scanRoot, "px-ts-n260", "campaigns.db")
	n260DB, err := store.Open(n260DBPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := n260DB.CreateCampaign(ctx, store.Campaign{ID: "n260-op4-v2c0", Name: "n260-op4-v2c0", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := n260DB.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "n260-op4-v2c0",
		ConfigJSON:     `{"_op":"op4_lightning_indexer","hardware_profile_id":"n260-xcore1020","kb_holdout_same_task":false}`,
		BaselineSHA256: n260SHA,
		StartedAt:      "2026-12-29T01:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	n260SrcDir := filepath.Join(scanRoot, "px-ts-n260", "n260-op4-v2c0", "sources")
	if err := os.MkdirAll(n260SrcDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(n260SrcDir, n260SHA+".cu"), []byte(n260Src), 0o644); err != nil {
		t.Fatal(err)
	}
	n260Sub, _, err := n260DB.ReserveSubmission(ctx, store.Submission{
		ID:           "n260-op4-v2c0-s0001",
		CampaignID:   "n260-op4-v2c0",
		DedupKey:     "dk-n260-1",
		Attempt:      1,
		Purpose:      "score",
		ParentID:     "root",
		ParentSHA256: n260SHA,
		SourceSHA256: n260SHA,
		SourceExt:    ".cu",
		Family:       "wave64",
		Hypothesis:   "wave64 reduction on px-ts /opt/llm/karsi-n260",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := n260DB.FinishSubmission(ctx, n260Sub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  1200,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":80.0,"geomean_speedup":5.0}`,
	}); err != nil {
		t.Fatal(err)
	}
	n260Champ := n260Sub.ID
	if err := n260DB.UpdateCampaignProgress(ctx, "n260-op4-v2c0", &n260Champ, 0, "closed", &reason, "2026-12-29T01:05:00Z"); err != nil {
		t.Fatal(err)
	}
	_ = n260DB.Close()

	// 4. Create a rank-reversal timing control JSONL.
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
	if cat.BackfilledSourceCampaigns != 2 || cat.FullSourceCampaigns != 2 {
		t.Fatalf("expected 2 backfilled full-source campaigns, got catalog=%+v", cat)
	}
	if cat.PrivateRuns != 1 || cat.PublicRuns != 4 {
		t.Fatalf("expected 4 public runs (incl. xcore1020 & xcore1500) and 1 explicit nda-private run, got pub=%d priv=%d", cat.PublicRuns, cat.PrivateRuns)
	}
	if err := VerifyCorpusIntegrity(datasetDir); err != nil {
		t.Fatalf("VerifyCorpusIntegrity: %v", err)
	}

	pubSteps, err := ReadCorpusSteps(datasetDir, VisibilityPublic)
	if err != nil {
		t.Fatal(err)
	}
	if len(pubSteps) != 3 {
		t.Fatalf("expected 3 public steps, got %d", len(pubSteps))
	}
	foundN260 := false
	for _, st := range pubSteps {
		if strings.Contains(st.Hypothesis, "/root/") || strings.Contains(st.Hypothesis, "/opt/") || strings.Contains(st.Hypothesis, "px-ts") || strings.Contains(st.Hypothesis, "10.20.30.40") {
			t.Fatalf("public step leaked host path, alias, or IP: %q", st.Hypothesis)
		}
		gotBytes, berr := ReadCorpusBlob(datasetDir, VisibilityPublic, st.BlobRelPath, st.SourceSHA256)
		if berr != nil {
			t.Fatalf("ReadCorpusBlob: %v", berr)
		}
		if st.RunID == "n260-op4-v2c0" {
			foundN260 = true
			if st.ArchTag != "xcore1020" || st.OperatorID != "dsa_lightning_indexer" || string(gotBytes) != n260Src {
				t.Fatalf("unexpected N260 public step: %+v", st)
			}
		} else if string(gotBytes) != candSrc {
			t.Fatalf("recovered blob mismatch: got %q", string(gotBytes))
		}
	}
	if !foundN260 {
		t.Fatal("expected n260-op4-v2c0 step in public partition")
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

// publishedDataset harvests a campaign and a record and then deletes them, so the dataset is the only place that still
// holds them. Each writer adds another campaign to the dataset that it gets.
func publishedDataset(t *testing.T) (published string, writers map[string]func(dataset string) error) {
	t.Helper()
	ctx, ws := context.Background(), t.TempDir()
	ledger := func(id string) (*store.DB, string) {
		dir := filepath.Join(ws, id)
		db, err := store.Open(filepath.Join(dir, "campaigns.db"))
		if err != nil {
			t.Fatal(err)
		}
		src := "def kernel(x):\n    return x  # " + id + "\n"
		if err := errors.Join(
			os.WriteFile(filepath.Join(dir, "kernel.py"), []byte(src), 0o644),
			os.WriteFile(filepath.Join(dir, "lessons-"+id+".jsonl"), []byte(`{"lesson":"stall","arch":["gfx1100"],"operators":"`+id+`","evidence":"x"}`+"\n"), 0o644),
			db.CreateCampaign(ctx, store.Campaign{ID: id}),
			db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: id, ConfigJSON: "{}", BaselineSHA256: "b"}),
		); err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: id, DedupKey: id, Attempt: 1, Purpose: "score", SourceSHA256: sha256HexBytes([]byte(src)), SourceExt: ".py",
		}); err != nil {
			t.Fatal(err)
		}
		return db, dir
	}
	harvest := func(dataset, scan string) error {
		_, err := HarvestCorpus(ctx, HarvestOptions{WorkspaceRoot: ws, DatasetDir: dataset, ScanRoots: []string{scan}})
		return err
	}

	published = filepath.Join(ws, "published")
	oldDB, oldDir := ledger("old-run")
	if err := errors.Join(oldDB.Close(), harvest(published, oldDir), os.RemoveAll(oldDir)); err != nil {
		t.Fatal(err)
	}
	newDB, newDir := ledger("new-run")
	t.Cleanup(func() { _ = newDB.Close() })
	return published, map[string]func(dataset string) error{
		"harvest": func(dataset string) error { return harvest(dataset, newDir) },
		"archive": func(dataset string) error {
			return ArchiveCampaignToDataset(ctx, newDB, "new-run", newDir, dataset, "")
		},
	}
}

// A copy of the public repository has the tables and the sources, and no catalog. The catalog is only an index of the
// tables, so whoever adds a campaign to such a copy must keep each of its rows.
func TestWritersKeepTheRowsOfADatasetWithoutACatalog(t *testing.T) {
	t.Parallel()
	published, writers := publishedDataset(t)
	rows := func(dataset, table string) []string {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join(dataset, VisibilityPublic, table))
		if err != nil {
			t.Fatal(err)
		}
		return strings.Split(strings.TrimSpace(string(raw)), "\n")
	}
	for writer, add := range writers {
		dataset := t.TempDir()
		if err := os.CopyFS(filepath.Join(dataset, VisibilityPublic), os.DirFS(filepath.Join(published, VisibilityPublic))); err != nil {
			t.Fatal(err)
		}
		if err := errors.Join(add(dataset), VerifyCorpusIntegrity(dataset)); err != nil {
			t.Fatalf("%s: %v", writer, err)
		}
		for _, table := range []string{CorpusRunsFile, CorpusStepsFile, CorpusMeasurementsFile} {
			now := rows(dataset, table)
			for _, old := range rows(published, table) {
				if old == "" || !slices.Contains(now, old) {
					t.Errorf("%s: %s lost the row %q", writer, table, old)
				}
			}
		}
		if cat, err := LoadCorpusCatalog(dataset); err != nil || cat.FullSourceCampaigns != 2 {
			t.Errorf("%s: the catalog counts %d campaigns with sources, want the old and the new one (%v)", writer, cat.FullSourceCampaigns, err)
		}
	}
}

// A table that is missing next to the others is not an empty table, and a catalog that cannot be read is not a missing
// one. A writer that went on would drop rows for good, so it must stop before it changes a file.
func TestWritersRefuseADamagedDataset(t *testing.T) {
	t.Parallel()
	published, writers := publishedDataset(t)
	cut := func(path string) error { return os.Truncate(path, 9) }
	for writer, add := range writers {
		for _, tc := range []struct {
			file      string // the error names it
			damage    func(path string) error
			noCatalog bool
		}{
			{"public/runs.jsonl", os.Remove, false},
			{"public/steps.jsonl", os.Remove, false},
			{"public/steps.jsonl", os.Remove, true},
			{"public/measurements.jsonl", os.Remove, false},
			{"private/runs.jsonl", os.Remove, false},
			{CorpusCatalogFile, cut, false},
		} {
			dataset := t.TempDir()
			if err := errors.Join(os.CopyFS(dataset, os.DirFS(published)), tc.damage(filepath.Join(dataset, tc.file))); err != nil {
				t.Fatal(err)
			}
			if tc.noCatalog {
				if err := os.Remove(filepath.Join(dataset, CorpusCatalogFile)); err != nil {
					t.Fatal(err)
				}
			}
			before := readTree(t, dataset)
			if err := add(dataset); err == nil || !strings.Contains(err.Error(), tc.file) {
				t.Errorf("%s: damaged %s, no catalog %v: want an error that names the file, got %v", writer, tc.file, tc.noCatalog, err)
			}
			if !maps.Equal(before, readTree(t, dataset)) {
				t.Errorf("%s: damaged %s, no catalog %v: the refused write changed the dataset", writer, tc.file, tc.noCatalog)
			}
		}
	}
}

// readTree returns the content of each file under dir.
func readTree(t *testing.T, dir string) map[string]string {
	t.Helper()
	files := make(map[string]string)
	if err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		raw, err := os.ReadFile(path)
		files[path] = string(raw)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return files
}

// rsi harvest --root <dir> must read the ledgers under <dir>, not the .karsi of the working directory.
func TestHarvestScansTheGivenRuntimeRoot(t *testing.T) {
	t.Parallel()
	ws, root := t.TempDir(), filepath.Join(t.TempDir(), "runtime")
	for dir, op := range map[string]string{root: "wanted_op", filepath.Join(ws, ".karsi"): "foreign_op"} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		line := `{"lesson":"stall","arch":["gfx1100"],"operators":"` + op + `","evidence":"x"}` + "\n"
		if err := os.WriteFile(filepath.Join(dir, "lessons.jsonl"), []byte(line), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cat, err := HarvestCorpus(context.Background(), HarvestOptions{WorkspaceRoot: ws, RuntimeRoot: root})
	if err != nil {
		t.Fatal(err)
	}
	if len(cat.ScannedRoots) != 1 || cat.ScannedRoots[0] != "runtime" || cat.TotalFilesInspected != 1 {
		t.Fatalf("scanned %v, %d files", cat.ScannedRoots, cat.TotalFilesInspected)
	}
	if _, err := LoadCorpusCatalog(filepath.Join(root, "dataset")); err != nil {
		t.Fatalf("the dataset is not under the runtime root: %v", err)
	}
}

func TestHarvestDoesNotSkipScanRootUnderHomeSegment(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	scanIn := filepath.Join(tmp, "home", "alice", "runs")
	nestedSandboxHome := filepath.Join(scanIn, "scratch", "home")
	if err := os.MkdirAll(nestedSandboxHome, 0o755); err != nil {
		t.Fatal(err)
	}
	line := `{"lesson":"coalesce","arch":["gfx1100"],"operators":"wanted_op","evidence":"ok"}` + "\n"
	if err := os.WriteFile(filepath.Join(scanIn, "lessons.jsonl"), []byte(line), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(nestedSandboxHome, "ignored.jsonl"), []byte(line), 0o644); err != nil {
		t.Fatal(err)
	}
	outDir := filepath.Join(tmp, "out")
	cat, err := HarvestCorpus(context.Background(), HarvestOptions{
		WorkspaceRoot: scanIn,
		DatasetDir:    outDir,
		ScanRoots:     []string{scanIn},
	})
	if err != nil {
		t.Fatal(err)
	}
	if cat.TotalFilesInspected != 1 {
		t.Fatalf("expected 1 inspected file under /home/ ancestor root (with nested /home/ sandbox skipped), got %d", cat.TotalFilesInspected)
	}
}

func TestParseCampaignConfigHintsAndN260OperatorInference(t *testing.T) {
	t.Parallel()
	cfg := `{"control_path":"/opt/llm/karsi-n260/ops_corpus/block_scaled_mm/baseline.cu","_model":"glm-5.3","kb_holdout_same_task":true,"arch_spec":{"name":"xcore1020"}}`
	arch, op, model, holdout := parseCampaignConfigHints(cfg)
	if arch != "xcore1020" || op != "block_scaled_mm" || model != "glm-5.3" || !holdout {
		t.Fatalf("unexpected parseCampaignConfigHints: arch=%q op=%q model=%q holdout=%v", arch, op, model, holdout)
	}
	cases := map[string]string{
		"n260-sub-farm-r1": "fused_add_rms_norm",
		"n260-sub-mla-h0":  "mla_paged_decode",
		"n260-sub-bsmm-h0": "block_scaled_mm",
		"n260-glm-lsce-r0": "label_smoothing_cross_entropy",
		"n260-dsf-rope-r0": "fused_qkv_rope",
		"n260-sub-topk-r1": "moe_topk_gating_softmax",
		"n260-glm-silu-r0": "silu_and_mul",
		"n260-sub-op2-a1":  "causal_conv1d",
		"n260-sub-op3-a1":  "dsa_sparse_attention",
		"n260-sub-op5-r1":  "mxfp4_grouped_moe",
		"n260-sub-op6-a1":  "hc_rmsnorm_mix",
	}
	for runID, want := range cases {
		if got := inferOperatorName("", runID); got != want {
			t.Errorf("inferOperatorName(%q) = %q, want %q", runID, got, want)
		}
	}
}
