package bench

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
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
	// A draft that the static check rejects ends without a verdict, in the ledger and in the timeline index.
	lintSrc, timelineSrc := "def bad_op(x):\n    return None\n", "def bad_op(x):\n    return 0\n"
	lintSHA, timelineSHA := sha256Hex([]byte(lintSrc)), sha256Hex([]byte(timelineSrc))
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: "auto-cdro-1", SHA256: lintSHA, Ext: ".py", Role: "candidate", Content: lintSrc,
	}); err != nil {
		t.Fatal(err)
	}
	sl, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "auto-cdro-1-s0003", CampaignID: "auto-cdro-1", DedupKey: "dl", Attempt: 1,
		Purpose: "quick", ParentID: s1.ID, ParentSHA256: candSHA, SourceSHA256: lintSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sl.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"error_stage":"lint"}`}); err != nil {
		t.Fatal(err)
	}
	for name, text := range map[string]string{
		"timeline_op.py": timelineSrc,
		"meta.json": `{"timeline_campaigns": [{"campaign_id": "auto-old-1", "submissions": [
			{"sid": "auto-old-1-s0001", "seq": 1, "purpose": "quick", "sha": "` + timelineSHA + `", "error_stage": "lint"}]}]}`,
	} {
		if err := os.WriteFile(filepath.Join(autoDir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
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
	calibs, err := os.ReadFile(filepath.Join(suiteDir, filepath.FromSlash(CalibCasesRelPath)))
	if err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(string(calibs), `"expected_verdict":"REJECTED_T0"`); n != 2 {
		t.Errorf("want the two rejected drafts as REJECTED_T0 cases, got %d in:\n%s", n, calibs)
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
	if doc.PublicRuns != 3 || len(doc.Core8TaskIDs) != 8 {
		t.Fatalf("unexpected catalog doc: %+v", doc)
	}
}

// A negative case says that a kernel must be refused. A record does not prove that when a GPU found the same kernel
// correct, or when the kernel never gave an output to compare.
func TestCalibrationCasesHoldNoRefutedAnswer(t *testing.T) {
	step := func(id, sha, verdict, class, failure string) datarsi.CorpusStep {
		return datarsi.CorpusStep{StepID: id, SourceSHA256: sha, ArchTag: "gfx1100", Verdict: verdict, FailClass: class, Failure: failure, CompletenessTier: datarsi.CompletenessFull}
	}
	cases, _ := buildCalibBenchCases([]datarsi.CorpusStep{
		step("false-rejection", "fast", "REJECTED_T0", "t0_lint_reject", "KP39: host sync"),
		step("faster", "fast", "PASS_FASTER", "", ""),
		step("rejection", "undefined", "REJECTED_T0", "t0_lint_reject", "KP21: undefined-name"),
		step("no-output", "option", "FAIL_CHECK", "numerical_mismatch", "candidate raised KeyError: 'maxnreg'"),
		step("wrong", "wrong", "FAIL_CHECK", "numerical_mismatch", "out[0] 5/10 elements outside tol"),
	}, nil, func(_, _, _ string) bool { return true })
	var got []string
	for _, c := range cases {
		if c.SourceSHA256 != "" {
			got = append(got, c.CaseID)
		}
	}
	if want := []string{"step-rejection", "step-wrong"}; !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

// Two kernels that take the same time have no faster one, and a case that names one of them has a random answer.
func TestACalibrationPairNeedsAFasterKernel(t *testing.T) {
	var meas []datarsi.CorpusMeasurement
	for cand, us := range map[string]float64{"a": 100, "b": 100.5, "c": 150} {
		for _, proto := range []string{"GT_HOT", "NO_PRELOAD"} {
			meas = append(meas, datarsi.CorpusMeasurement{
				Kind: "timing_bias", OperatorID: "rms_norm", ArchTag: "gfx1100", CaseID: "1", Protocol: proto, CandidateID: cand, MedianUs: us,
			})
		}
	}
	cases, _ := buildCalibBenchCases(nil, meas, func(_, _, _ string) bool { return true })
	got := make(map[string]string)
	for _, c := range cases {
		if c.CandAID != "" {
			got[c.CandAID+c.CandBID] = c.ExpectedVerdict
		}
	}
	if want := map[string]string{"ac": "CAND_A_FASTER", "bc": "CAND_A_FASTER"}; !maps.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

// The task of paged decode counted 181 runs of 50, and its best speedup came from a simulated card.
func TestATaskCountsOnlyRealCampaigns(t *testing.T) {
	run := func(kind, regime, verdict string, speedup float64) datarsi.CorpusRun {
		return datarsi.CorpusRun{RecordKind: kind, OriginRegime: regime, OperatorID: "mla_paged_decode", ArchTag: "gfx1100", Verdict: verdict, SpeedupVsBase: speedup}
	}
	agent := datarsi.OriginAutonomousAgent
	tasks, _ := buildCampaignBenchTasks([]datarsi.CorpusRun{
		run(datarsi.RecordKindCampaign, agent, "CONFIRMED", 2),
		run(datarsi.RecordKindCampaign, agent, "UNCONFIRMED_GAIN", 3),
		run(datarsi.RecordKindCampaign, datarsi.OriginSyntheticCI, "CONFIRMED", 7),
		run(datarsi.RecordKindABBAJudge, agent, "ABBA_PASS", 5),
		run(datarsi.RecordKindExperimentLog, agent, "", 0),
		run(datarsi.RecordKindWorkloadSuite, agent, "", 0),
	}, "", func(_, _, _ string) bool { return true })
	for _, task := range tasks {
		if task.OperatorID != "mla_paged_decode" {
			continue
		}
		if task.EmpiricalRunsRecorded != 2 || task.ConfirmedBestSpeedupArchs["gfx1100"] != 2 {
			t.Errorf("%d runs with the best speedups %v, want 2 runs and 2x", task.EmpiricalRunsRecorded, task.ConfirmedBestSpeedupArchs)
		}
		return
	}
	t.Error("the task of paged decode is missing")
}
