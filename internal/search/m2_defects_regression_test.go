package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestS111_AntiTrivialPythonIndentAndMemberField(t *testing.T) {
	t.Parallel()
	pyLoop := "import triton\nimport triton.language as tl\n\n@triton.jit\ndef k(x_ptr, y_ptr):\n    acc = 0.0\n    for i in range(4):\n        v = tl.load(x_ptr + i)\n        acc += v\n    tl.store(y_ptr, acc)\n"
	pyMovedOut := "import triton\nimport triton.language as tl\n\n@triton.jit\ndef k(x_ptr, y_ptr):\n    acc = 0.0\n    for i in range(4):\n        v = tl.load(x_ptr + i)\n    acc += v\n    tl.store(y_ptr, acc)\n"
	if res := CheckTrivialDiff(pyLoop, pyMovedOut); res.Trivial {
		t.Fatalf("expected moving statement out of Python loop to be non-trivial, got %+v", res)
	}

	pyReindent := "import triton\nimport triton.language as tl\n\n@triton.jit\ndef k(x_ptr, y_ptr):\n  # comment\n  acc = 0.0\n  for i in range(4):\n    v = tl.load(x_ptr + i)\n    acc += v\n  tl.store(y_ptr, acc)\n"
	if res := CheckTrivialDiff(pyLoop, pyReindent); !res.Trivial || res.Reason != "COMMENT_OR_WHITESPACE_ONLY" {
		t.Fatalf("expected 4-space -> 2-space Python reindent to be COMMENT_OR_WHITESPACE_ONLY, got %+v", res)
	}

	cuX := `__global__ void k(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] *= 2.0f;
}`
	cuY := `__global__ void k(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.y;
  if (i < n) a[i] *= 2.0f;
}`
	if res := CheckTrivialDiff(cuX, cuY); res.Trivial {
		t.Fatalf("expected threadIdx.x -> threadIdx.y to be non-trivial, got %+v", res)
	}

	cuRename := `__global__ void k(float* buf, int len) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < len) buf[idx] *= 2.0f;
}`
	if res := CheckTrivialDiff(cuX, cuRename); !res.Trivial || res.Reason != "NO_SEMANTIC_TOKEN_CHANGE" {
		t.Fatalf("expected pure local rename to remain NO_SEMANTIC_TOKEN_CHANGE, got %+v", res)
	}
}

func TestS115_StaleSourceClearedAndSkippedInConfirmAndFallback(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	origFallback := filepath.Join(dir, "fallback.c")
	origValid := filepath.Join(dir, "valid.c")
	mustWrite(t, origFallback, "int f() { return 1; }\n")
	mustWrite(t, origValid, "int g() { return 2; }\n")

	a := NewArchive(StrategyHillClimb, 2, 1, 1)
	a.Record(Candidate{ID: "root", Valid: true, Verdict: "CONTROL_ONLY"}, "root")
	a.Record(Candidate{
		ID:           "fb1",
		Valid:        false,
		Verdict:      "NOISY",
		SpeedupPct:   25.0,
		SourcePath:   origFallback,
		SourceHash:   hashContent("int f() { return 1; }\n"),
		CaseVerdicts: map[int]string{1: "GAIN", 2: "NOISY"},
	}, "")
	// Mutate fallback file on disk before dropStaleSources.
	mustWrite(t, origFallback, "int f() { return 999; }\n")
	a.dropStaleSources()
	fbNode := a.byID["fb1"]
	if fbNode.StaleSource == "" || fbNode.Verdict != "" || len(fbNode.CaseVerdicts) != 0 {
		t.Fatalf("expected stale fallback verdict cleared, got %+v", fbNode)
	}
	if fb := a.BestFallbackForConfirm(); fb != nil {
		t.Fatalf("expected BestFallbackForConfirm to skip stale candidate, got %+v", fb)
	}

	// confirmChampion must verify SourceHash before running screen with SkipT0=true.
	a2 := NewArchive(StrategyHillClimb, 2, 1, 1)
	a2.Record(Candidate{ID: "root", Valid: true, Verdict: "CONTROL_ONLY"}, "root")
	a2.Record(Candidate{
		ID:         "c1",
		Valid:      true,
		Verdict:    "GAIN",
		SpeedupPct: 30.0,
		SourcePath: origValid,
		SourceHash: hashContent("int g() { return 2; }\n"),
	}, "")
	mustWrite(t, origValid, "int g() { return 777; }\n")

	r := &optimizeRun{
		arch:   a2,
		outDir: dir,
		cfg: OptimizeConfig{
			Adapter:  &adapter.Runner{BridgeCmd: []string{"true"}},
			Verifier: searchVerifier(t),
		},
	}
	if err := r.confirmChampion(context.Background()); err != nil {
		t.Fatalf("confirmChampion: %v", err)
	}
	c1 := a2.byID["c1"]
	if c1.Confirmed != nil || c1.Valid || c1.StaleSource == "" || r.sum.Telemetry.ChampionConfirmRuns != 0 {
		t.Fatalf("expected modified c1 skipped before confirm screen, got c1=%+v runs=%d", c1, r.sum.Telemetry.ChampionConfirmRuns)
	}
}

func TestS122_RenderTemplateFailsClosedOnMissingOrInvalidParam(t *testing.T) {
	t.Parallel()
	if _, err := renderTemplate("int x = {{BLOCK_M}};\n", map[string]string{"MISSING": "32"}); err == nil {
		t.Fatalf("expected unmatched parameter to fail closed")
	}
	if _, err := renderTemplate("int x = {{BLOCK_M}};\n", map[string]string{"bad-key": "32"}); err == nil {
		t.Fatalf("expected invalid identifier to fail closed")
	}
	if _, err := renderTemplate("int x = {{BLOCK_M}};\n", map[string]string{"BLOCK_M": "32\n42"}); err == nil {
		t.Fatalf("expected newline in override value to fail closed")
	}
	out, err := renderTemplate("int x = {{BLOCK_M}};\n", map[string]string{"BLOCK_M": "64"})
	if err != nil || out != "int x = 64;\n" {
		t.Fatalf("expected valid template render, got out=%q err=%v", out, err)
	}

	dir := t.TempDir()
	tmpl := filepath.Join(dir, "tmpl.c")
	mustWrite(t, tmpl, "static const int BLOCK = 16;\n")
	if _, err := RunAutotune(TuneConfig{
		TemplatePath: tmpl,
		ControlPath:  tmpl,
		Cases:        []int{1},
		Space:        TuneSpace{Params: map[string][]string{"NONEXISTENT": {"32"}}},
	}); err == nil {
		t.Fatalf("expected RunAutotune to fail on unmatched parameter instead of timing unchanged template")
	}
}

func TestS125_BucketShardsFailsClosedWhenLockOrSaveFails(t *testing.T) {
	// Not parallel: claimAutoSynth uses package-global autoSynthMu.TryLock().
	dir := t.TempDir()
	campDir := filepath.Join(dir, "camp")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	m := BuildBucketShards([]CampaignCase{{Case: 1, BaselineUs: 100}, {Case: 2, BaselineUs: 100}}, nil, 2)
	if err := SaveBucketShards(campDir, m); err != nil {
		t.Fatalf("initial SaveBucketShards: %v", err)
	}
	sub := store.Submission{
		ID:           "s0001",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		SourceSHA256: strings.Repeat("a", 64),
		ResultJSON:   `{"verdict":"GAIN","accepted":true,"cases":[{"case":1,"baseline_us":100,"gpu_event_us":20,"verdict":"GAIN"},{"case":2,"baseline_us":100,"gpu_event_us":80,"verdict":"GAIN"}]}`,
	}

	// Non-root hosts enforce 0o555 read-only directory rejection on WriteFileAtomic after lock succeeds.
	if os.Geteuid() != 0 {
		mustWrite(t, filepath.Join(campDir, autoSynthLockname), "")
		if err := os.Chmod(campDir, 0o555); err != nil {
			t.Fatal(err)
		}
		defer func() { _ = os.Chmod(campDir, 0o755) }()

		if _, _, _, _, err := recordShardBestAndCheckSynthReady(campDir, "1", sub, []int{1, 2}, map[int]float64{1: 100, 2: 100}, 1.5); err == nil {
			t.Fatalf("expected recordShardBestAndCheckSynthReady to fail when manifest cannot be saved")
		}
		if _, claimed, err := claimAutoSynth(campDir, "1:aaaa+2:bbbb"); claimed || err == nil {
			t.Fatalf("expected claimAutoSynth to fail when LastAutoSynthKey cannot be persisted, got claimed=%v err=%v", claimed, err)
		}
	}

	// Root and non-root alike fail closed with ENOTDIR when saveBucketShardsLocked targets a regular file parent.
	notADir := filepath.Join(dir, "regular-file")
	mustWrite(t, notADir, "x")
	if err := saveBucketShardsLocked(notADir, m); err == nil {
		t.Fatalf("expected saveBucketShardsLocked to fail on non-directory path")
	}

	// When lock file creation fails (bucket_shards.lock is a directory), all entry points fail closed even as root.
	lockDir := filepath.Join(dir, "bad-lock-camp")
	if err := os.MkdirAll(filepath.Join(lockDir, bucketShardsLockname), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := SaveBucketShards(lockDir, m); err == nil {
		t.Fatalf("expected SaveBucketShards to fail when cross-process lock cannot be acquired")
	}
	if _, _, _, _, err := recordShardBestAndCheckSynthReady(lockDir, "1", sub, []int{1, 2}, map[int]float64{1: 100, 2: 100}, 1.5); err == nil {
		t.Fatalf("expected recordShardBestAndCheckSynthReady to fail when cross-process lock cannot be acquired")
	}
	if _, claimed, err := claimAutoSynth(lockDir, "1:aaaa+2:bbbb"); claimed || err == nil {
		t.Fatalf("expected claimAutoSynth to fail when cross-process lock cannot be acquired")
	}
}

func setupAuditTestCampaign(t *testing.T, id string) (root string, db *store.DB, baseSHA, s1SHA, s2SHA, prunedSHA string) {
	t.Helper()
	dir := t.TempDir()
	root = filepath.Join(dir, "campaigns")
	campDir := filepath.Join(root, id)
	srcDir := filepath.Join(campDir, "sources")
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		t.Fatal(err)
	}
	baseSrc := "int base() { return 0; }\n"
	s1Src := "int s1() { return 1; }\n"
	s2Src := "int s2() { return 2; }\n"
	prunedSrc := "int s1_pruned() { return 1; }\n"
	baseSHA = hashContent(baseSrc)
	s1SHA = hashContent(s1Src)
	s2SHA = hashContent(s2Src)
	prunedSHA = hashContent(prunedSrc)
	for sha, content := range map[string]string{
		baseSHA: baseSrc, s1SHA: s1Src, s2SHA: s2Src, prunedSHA: prunedSrc,
	} {
		mustWrite(t, filepath.Join(srcDir, sha+".c"), content)
	}
	var err error
	db, err = store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: id, Name: id, State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: id, BaselineSHA256: baseSHA, ConfigJSON: `{"optimize":{"cases":[1]}}`,
	}); err != nil {
		t.Fatal(err)
	}
	for sha, content := range map[string]string{
		baseSHA: baseSrc, s1SHA: s1Src, s2SHA: s2Src, prunedSHA: prunedSrc,
	} {
		if err := db.PutCampaignSource(ctx, store.CampaignSource{
			CampaignID: id, SHA256: sha, Ext: ".c", Role: "submission", Content: content,
		}); err != nil {
			t.Fatal(err)
		}
	}
	sealedPath := filepath.Join(campDir, "spec.json")
	mustWrite(t, sealedPath, "{}")
	if _, err := db.RecordSealedManifest(ctx, id, "/", []string{strings.TrimPrefix(sealedPath, "/")}); err != nil {
		t.Fatal(err)
	}
	return root, db, baseSHA, s1SHA, s2SHA, prunedSHA
}

func TestS132_AuditSourceLineagePairsParentAndConstituentSHAs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	findLineage := func(r CampaignAuditReport) AuditCheck {
		for _, ck := range r.Checks {
			if ck.Name == "source_lineage_dag" {
				return ck
			}
		}
		t.Fatalf("missing source_lineage_dag check")
		return AuditCheck{}
	}
	seedParents := func(id string) (string, *store.DB, string, string, string, string, string, string) {
		root, db, baseSHA, s1SHA, s2SHA, prunedSHA := setupAuditTestCampaign(t, id)
		r1, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: id, DedupKey: "k1", Purpose: campaign.PurposeScore, ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: s1SHA, SourceExt: ".c",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, r1.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true}`}); err != nil {
			t.Fatal(err)
		}
		r2, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: id, DedupKey: "k2", Purpose: campaign.PurposeScore, ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: s2SHA, SourceExt: ".c",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, r2.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true}`}); err != nil {
			t.Fatal(err)
		}
		if err := db.SetSubmissionPrunedSource(ctx, r1.ID, prunedSHA); err != nil {
			t.Fatal(err)
		}
		return root, db, s1SHA, s2SHA, prunedSHA, r1.ID, r2.ID, baseSHA
	}

	// 1. Cross-wired parent: ParentID=r1ID with ParentSHA256=s2SHA must fail source_lineage_dag.
	root1, db1, s1SHA, s2SHA, _, r1ID1, _, _ := seedParents("c-s132-a")
	rCross, _, err := db1.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-s132-a", DedupKey: "k3", Purpose: campaign.PurposeQuick,
		ParentID: r1ID1, ParentSHA256: s2SHA, SourceSHA256: s1SHA, SourceExt: ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db1.FinishSubmission(ctx, rCross.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER"}`})
	rep1, err := (&CampaignService{Root: root1}).Audit(ctx, "c-s132-a")
	if err != nil {
		t.Fatal(err)
	}
	if ck := findLineage(rep1); ck.Passed || !strings.Contains(ck.Detail, "does not match parent "+r1ID1) {
		t.Fatalf("expected cross-wired parent mismatch, got %+v", ck)
	}

	// 2. Pruned parent ID with unpruned SHA must fail; pruned parent ID with prunedSHA must pass.
	root2, db2, s1SHA2, _, _, r1ID2, _, _ := seedParents("c-s132-b")
	rPruneBad, _, err := db2.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-s132-b", DedupKey: "k3", Purpose: campaign.PurposeQuick,
		ParentID: r1ID2 + dropoutSuffix, ParentSHA256: s1SHA2, SourceSHA256: s1SHA2, SourceExt: ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db2.FinishSubmission(ctx, rPruneBad.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER"}`})
	rep2, err := (&CampaignService{Root: root2}).Audit(ctx, "c-s132-b")
	if err != nil {
		t.Fatal(err)
	}
	if ck := findLineage(rep2); ck.Passed || !strings.Contains(ck.Detail, "does not match parent "+r1ID2+dropoutSuffix) {
		t.Fatalf("expected pruned parent SHA mismatch, got %+v", ck)
	}

	root3, db3, s1SHA3, _, prunedSHA3, r1ID3, _, _ := seedParents("c-s132-c")
	rPruneOK, _, err := db3.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-s132-c", DedupKey: "k3", Purpose: campaign.PurposeQuick,
		ParentID: r1ID3 + dropoutSuffix, ParentSHA256: prunedSHA3, SourceSHA256: s1SHA3, SourceExt: ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db3.FinishSubmission(ctx, rPruneOK.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER"}`})
	rep3, err := (&CampaignService{Root: root3}).Audit(ctx, "c-s132-c")
	if err != nil {
		t.Fatal(err)
	}
	if ck := findLineage(rep3); !ck.Passed {
		t.Fatalf("expected valid pruned parent lineage to pass, got %+v", ck)
	}

	// 3. Swapped ConstituentParents (ParentID=r1ID with SHA of s2) must fail.
	root4, db4, s1SHA4, s2SHA4, _, r1ID4, _, _ := seedParents("c-s132-d")
	rSynth, _, err := db4.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-s132-d", DedupKey: "k4", Purpose: campaign.PurposeScore,
		ParentID: r1ID4, ParentSHA256: s1SHA4, SourceSHA256: s2SHA4, SourceExt: ".c",
		ConstituentParents: []store.ConstituentParent{{ParentID: r1ID4, SourceSHA256: s2SHA4, Cases: []int{1}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db4.FinishSubmission(ctx, rSynth.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true}`})
	rep4, err := (&CampaignService{Root: root4}).Audit(ctx, "c-s132-d")
	if err != nil {
		t.Fatal(err)
	}
	if ck := findLineage(rep4); ck.Passed || !strings.Contains(ck.Detail, "constituent parent "+r1ID4) {
		t.Fatalf("expected swapped constituent parent rejected, got %+v", ck)
	}
}

func TestS133_AuditSessionTokenParityFailsOnMissingSessionsWithGatewayOrReadError(t *testing.T) {
	t.Parallel()
	// Unit check: no sessions recorded, but gateway metered tokens or trajectories exist.
	var meter GatewayMeter
	meter.Tokens.UncachedInputTokens = 100
	meter.Tokens.OutputTokens = 50
	if ok, _ := auditSessionTokens(nil, 0, meter); ok {
		t.Fatalf("expected auditSessionTokens to fail when sessions missing but gateway billed > 0")
	}
	if ok, _ := auditSessionTokens(nil, 120.0, GatewayMeter{}); ok {
		t.Fatalf("expected auditSessionTokens to fail when sessions missing but trajectory_billed > 0")
	}

	// Full Audit check: corrupt gateway_audit.jsonl when sessions.jsonl is missing must fail session_token_parity.
	ctx := context.Background()
	root, _, _, _, _, _ := setupAuditTestCampaign(t, "c-s133")
	sessDir := filepath.Join(root, "c-s133", "sessions")
	mustWrite(t, filepath.Join(sessDir, "gateway_audit.jsonl"), "{corrupt json\n")
	svc := &CampaignService{Root: root}
	rep, err := svc.Audit(ctx, "c-s133")
	if err != nil {
		t.Fatal(err)
	}
	for _, ck := range rep.Checks {
		if ck.Name == "session_token_parity" {
			if ck.Passed {
				t.Fatalf("expected session_token_parity to fail on corrupt gateway log even without sessions.jsonl, got %+v", ck)
			}
			return
		}
	}
	t.Fatalf("missing session_token_parity check")
}

func TestS138_LoadLedgerSanitizedArchiveFailsClosedOnDBOrConfirmJSONError(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root, db, baseSHA, s1SHA, _, _ := setupAuditTestCampaign(t, "c-s138")
	campDir := filepath.Join(root, "c-s138")
	arch := NewArchive(StrategyHillClimb, 2, 1, 1)
	arch.Record(Candidate{ID: "root", Valid: true, Verdict: "CONTROL_ONLY"}, "root")
	arch.Record(Candidate{ID: "s1", Valid: true, Verdict: "GAIN", SpeedupPct: 20}, "s1")
	if err := arch.Save(filepath.Join(campDir, "state.json")); err != nil {
		t.Fatal(err)
	}
	res, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "s1-conf", CampaignID: "c-s138", DedupKey: "k-conf", Purpose: store.PurposeConfirm,
		ParentID: "s1", ParentSHA256: baseSHA, SourceSHA256: s1SHA, SourceExt: ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, res.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: `{corrupt confirm json`,
	}); err != nil {
		t.Fatal(err)
	}
	o := &openCampaign{
		Ledger: &campaign.Ledger{ID: "c-s138", DB: db, Dir: campDir},
	}
	if _, err := loadLedgerSanitizedArchive(ctx, o); err == nil {
		t.Fatalf("expected corrupt confirm ResultJSON to return error")
	}

	// Also fail closed if DB is closed / ListSubmissions fails.
	closedDB, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	_ = closedDB.Close()
	o.DB = closedDB
	if _, err := loadLedgerSanitizedArchive(ctx, o); err == nil {
		t.Fatalf("expected ListSubmissions error to fail closed instead of returning raw archive")
	}
}

func TestS147_ExportFailsClosedOnListSealedManifestsError(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root, db, baseSHA, s1SHA, _, _ := setupAuditTestCampaign(t, "c-s147")
	cSub, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "c-s147-conf", CampaignID: "c-s147", DedupKey: "k-conf", Purpose: store.PurposeConfirm,
		ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: s1SHA, SourceExt: ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	confJSON, _ := json.Marshal(ConfirmOutcome{
		Verdict:   "CONFIRMED",
		Champion:  "s1",
		SourceSHA: s1SHA,
		GainPct:   25.0,
	})
	if _, err := db.FinishSubmission(ctx, cSub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: string(confJSON),
	}); err != nil {
		t.Fatal(err)
	}
	// Replace sealed_manifests with a broken schema so ListSealedManifests returns an error.
	if _, err := db.Raw().ExecContext(ctx, `DROP TABLE sealed_manifests; CREATE TABLE sealed_manifests (broken INT)`); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	outPath := filepath.Join(t.TempDir(), "exported.c")
	if _, err := svc.Export(ctx, "c-s147", outPath); err == nil {
		t.Fatalf("expected Export to fail closed when ListSealedManifests errors")
	}
	if _, statErr := os.Stat(outPath); statErr == nil {
		t.Fatalf("expected nothing exported when sealed manifest check fails")
	}
}

func TestS168_RestoreParentRefusesImmutableSourcesAndHintsNeverSuggestSources(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root, _, _, s1SHA, _, _ := setupAuditTestCampaign(t, "c-s168")
	campDir := filepath.Join(root, "c-s168")
	snapPath := filepath.Join(campDir, "sources", s1SHA+".c")

	// Hints with a sources/ path must emit <file> for campaign_restore_parent, never sources/.
	subs := []store.Submission{
		{ID: "s1", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
		{ID: "s2", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
		{ID: "s3", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
	}
	rubs := rsi.DiagnoseCampaignSubmissionsWithPolicy(subs, nil, 3)
	hints := textsOf(throttleSubmitRubricHints(campDir, snapPath, "root", rubs))
	for _, h := range hints {
		if strings.Contains(h, "campaign_restore_parent") && strings.Contains(h, snapPath) {
			t.Fatalf("pivot hint must not suggest overwriting immutable snapshot %q: %s", snapPath, h)
		}
	}
	joinedHints := strings.Join(hints, "\n")
	if !strings.Contains(joinedHints, "campaign_restore_parent(path=<file>") {
		t.Fatalf("expected placeholder path=<file> in pivot hint, got: %s", joinedHints)
	}

	// RestoreParent must reject targeting a snapshot inside sources/.
	before, err := os.ReadFile(snapPath)
	if err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root, WorkerCmd: idleWorkerCmd}
	if _, err := svc.RestoreParent(ctx, tools.CampaignRestoreArgs{
		Campaign: "c-s168",
		Path:     snapPath,
		Parent:   "root",
	}); err == nil || !strings.Contains(err.Error(), "sources/") {
		t.Fatalf("expected RestoreParent to reject sources/ snapshot path, got err=%v", err)
	}
	after, _ := os.ReadFile(snapPath)
	if string(after) != string(before) {
		t.Fatalf("snapshot %s was modified despite refusal", snapPath)
	}
}

func TestS176_And_S177_SweepSeedIDCollisionAndFailedCandidatesFilter(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	dev := 2800 + int(lifecycleDevice.Add(1))

	harnessPy := filepath.Join(dir, "harness.py")
	mustWrite(t, harnessPy, `#!/usr/bin/env python3
import json, sys
cmd, src = sys.argv[1], sys.argv[2]
if cmd == "compile":
    open(sys.argv[3], "w").write(open(src).read())
elif cmd == "check":
    sys.exit(0)
elif cmd == "inspect":
    print(json.dumps({"available": True, "cases": [
        {"case": 1, "tensors": [{"name": "x", "shape": [16], "dtype": "float16", "numel": 16}]},
        {"case": 2, "tensors": [{"name": "x", "shape": [256], "dtype": "float16", "numel": 256}]},
    ]}))
elif cmd == "bench":
    cid = int(sys.argv[3])
    txt = open(src).read()
    if "BucketVariant0Model" in txt:
        val = 20.0
    elif "MODE = 1" in txt:
        val = 20.0 if cid == 1 else 140.0
    elif "MODE = 2" in txt:
        val = 140.0 if cid == 1 else 20.0
    else:
        val = 100.0
    print(json.dumps([val, val, val, val]))
`)
	_ = os.Chmod(harnessPy, 0o755)
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{"python3", harnessPy, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{"python3", harnessPy, "check", "{source}"},
		BenchCmd:   []string{"python3", harnessPy, "bench", "{source}", "{case}"},
		InspectCmd: []string{"python3", harnessPy, "inspect", "{cases}"},
	})
	mustWrite(t, specPath, string(specBytes))
	basePath := filepath.Join(dir, "base.py")
	baseSrc := "import torch\nMODE = 0\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x\n"
	mustWrite(t, basePath, baseSrc)

	vc, cli := searchVerifier(t), buildCLIForSearch(t)
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: idleWorkerCmd,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1, 2},
					TimingMode:    "warm",
					PairedProcs:   3,
					PairedSamples: 2,
					SkipT0:        true,
					DeviceIndices: []int{dev},
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
					MemoryRoot:    "none",
				},
			}, []string{harnessPy, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c-sweep", Baseline: basePath}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Score parent s0001 (MODE = 1, fast on case 1).
	p1 := filepath.Join(dir, "p1.py")
	p1Src := strings.Replace(baseSrc, "MODE = 0", "MODE = 1", 1)
	mustWrite(t, p1, p1Src)
	waitSec := 10
	zero := 0
	raw1, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-sweep", Path: p1, Parent: "root", Purpose: "score", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "c-sweep", "w1"); err != nil {
		t.Fatalf("Worker w1: %v", err)
	}
	s1ID := raw1.(SubmissionReply).ID

	// S177: insert a failed score submission s-bad with INCORRECT + corner_checks_passed=false
	// that still carries positive gpu_event_us latencies.
	o, closeDB, err := svc.open(ctx, "c-sweep")
	if err != nil {
		t.Fatal(err)
	}
	badSrc := strings.Replace(baseSrc, "MODE = 0", "MODE = 99", 1)
	badSHA := hashContent(badSrc)
	mustWrite(t, o.SourcePath(badSHA, ".py"), badSrc)
	_ = o.DB.PutCampaignSource(ctx, store.CampaignSource{CampaignID: "c-sweep", SHA256: badSHA, Ext: ".py", Role: "submission", Content: badSrc})
	bSub, _, err := o.DB.ReserveSubmission(ctx, store.Submission{
		ID: "s-bad", CampaignID: "c-sweep", DedupKey: "k-bad", Purpose: campaign.PurposeScore,
		ParentID: "root", ParentSHA256: o.contract.BaselineSHA256, SourceSHA256: badSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = o.DB.FinishSubmission(ctx, bSub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone,
		ResultJSON: `{"verdict":"FAIL_CORNER_CHECK","accepted":false,"corner_checks_passed":false,"cases":[` +
			`{"case":1,"verdict":"INCORRECT","baseline_us":100,"candidate_us":5,"gpu_event_us":5},` +
			`{"case":2,"verdict":"INCORRECT","baseline_us":100,"candidate_us":5,"gpu_event_us":5}]}`,
	})
	closeDB()

	sweepBadRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "c-sweep",
		Mode:        "synthesize",
		Candidates:  []string{"s-bad"},
		WaitSeconds: &waitSec,
	})
	if err != nil {
		t.Fatalf("Sweep failed candidate: %v", err)
	}
	sweepBad := sweepBadRaw.(CampaignSweepReply)
	if sweepBad.BestID == "s-bad" || sweepBad.AllShapesCorrect {
		t.Fatalf("S177: failed submission s-bad must not be reused or reported AllShapesCorrect, got %+v", sweepBad)
	}

	// S176: pass modified workspace ws.py (MODE = 2, fast on case 2) with Parent=s1ID.
	ws := filepath.Join(dir, "ws.py")
	wsSrc := strings.Replace(baseSrc, "MODE = 0", "MODE = 2", 1)
	mustWrite(t, ws, wsSrc)
	sweepGoodRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "c-sweep",
		Mode:        "synthesize",
		Path:        ws,
		Parent:      s1ID,
		Promote:     true,
		WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Sweep synthesize with modified workspace: %v", err)
	}
	sweepGood := sweepGoodRaw.(CampaignSweepReply)
	if !sweepGood.Synthesized || sweepGood.PromotedSubmission == nil {
		t.Fatalf("expected synthesized promotion combining workspace seed and %s, got %+v", s1ID, sweepGood)
	}
	o2, closeDB2, err := svc.open(ctx, "c-sweep")
	if err != nil {
		t.Fatal(err)
	}
	defer closeDB2()
	psub, err := o2.DB.GetSubmission(ctx, sweepGood.PromotedSubmission.ID)
	if err != nil {
		t.Fatal(err)
	}
	seenCP := make(map[string]string)
	for _, cp := range psub.ConstituentParents {
		if prev, dup := seenCP[cp.ParentID]; dup {
			t.Fatalf("S176: duplicate ConstituentParent ID %s (%s vs %s)", cp.ParentID, prev, cp.SourceSHA256)
		}
		seenCP[cp.ParentID] = cp.SourceSHA256
	}
	if seenCP[s1ID] != hashContent(p1Src) {
		t.Fatalf("S176: %s SHA overwritten, got %s want %s", s1ID, seenCP[s1ID], hashContent(p1Src))
	}
	if seenCP["seed"] != hashContent(wsSrc) {
		t.Fatalf("S176: expected distinct 'seed' SHA %s, got %v", hashContent(wsSrc), seenCP)
	}
}

func TestS183_MixedEffectsAndClosedIndexEnforceArchHoldoutAndCaseSet(t *testing.T) {
	t.Parallel()
	vc := searchVerifier(t)
	memDir := filepath.Join(t.TempDir(), "memory")
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	defer ms.Close()

	ctrl := "int k() { return 1; }\n"
	cand := "int k() { return 2; }\n"
	ctrlSHA := hashContent(ctrl)
	wrongArchPaired, _ := json.Marshal(map[string]any{"verdicts": []map[string]any{{"case": 1, "verdict": "GAIN"}, {"case": 2, "verdict": "REGRESSION"}}})
	holdoutPaired, _ := json.Marshal(map[string]any{"verdicts": []map[string]any{{"case": 1, "verdict": "GAIN"}, {"case": 2, "verdict": "REGRESSION"}}})
	otherCasePaired, _ := json.Marshal(map[string]any{"verdicts": []map[string]any{{"case": 99, "verdict": "GAIN"}, {"case": 100, "verdict": "REGRESSION"}}})

	for _, ep := range []memory.EpisodeInput{
		{
			ID: "ep-wrong-arch", Family: "tiling", Verdict: "REGRESSION", ControlSrc: ctrl, CandidateSrc: cand,
			PairedJSON: wrongArchPaired,
			Metadata:   map[string]string{memory.MetaArch: "sm_89", memory.MetaTask: "other_op", memory.MetaBaselineSHA256: ctrlSHA},
		},
		{
			ID: "ep-same-task", Family: "fusion", Verdict: "REGRESSION", ControlSrc: ctrl, CandidateSrc: cand,
			PairedJSON: holdoutPaired,
			Metadata:   map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "my_op", memory.MetaCampaignID: "other-camp", memory.MetaBaselineSHA256: ctrlSHA},
		},
		{
			ID: "ep-foreign-cases", Family: "split-kv", Verdict: "REGRESSION", ControlSrc: ctrl, CandidateSrc: cand,
			PairedJSON: otherCasePaired,
			Metadata:   map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "other_op", memory.MetaBaselineSHA256: ctrlSHA},
		},
	} {
		if _, err := ms.AppendEpisode(ep); err != nil {
			t.Fatal(err)
		}
	}

	arch := NewArchive(StrategyHillClimb, 2, 1, 1)
	arch.Record(Candidate{ID: "root", Valid: true}, ctrl)
	r := &optimizeRun{
		arch:       arch,
		bandit:     NewBandit(),
		ctrlRaw:    []byte(ctrl),
		campaignID: "curr-camp",
		cfg: OptimizeConfig{
			Cases:             []int{1, 2},
			ArchSpec:          &verify.ArchSpec{Name: "gfx1100"},
			MemoryStore:       ms,
			KBHoldoutSameTask: true,
			taskName:          "my_op",
			AvailableFamilies: []string{"tiling", "fusion", "split-kv", "load-width"},
		},
	}
	snap := r.buildSnapshotLocked(0)
	if snap.rec.MixedEpisodeID != "" {
		t.Fatalf("expected arch/holdout/out-of-range mixed episodes filtered out, got %+v", snap.rec)
	}

	// Direct Bandit.RecommendNext must also filter mixed.GainCases to active cases set.
	rec := NewBandit().RecommendNext(arch, []int{1, 2}, nil, []memory.MixedEffectHit{
		{EpisodeID: "ep-foreign-cases", Family: "split-kv", GainCases: []string{"99"}, RegressionCases: []string{"100"}},
	}, nil, []string{"load-width"})
	if rec.MixedEpisodeID != "" || slices.Contains(rec.TargetCases, 99) {
		t.Fatalf("expected RecommendNext to ignore GainCases outside active cases [1 2], got %+v", rec)
	}
}

func TestS226_HoldoutTaskPreservedAfterCampaignRunConfig(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	opDir := filepath.Join(dir, "chunk_delta_rule_output")
	if err := os.MkdirAll(opDir, 0o755); err != nil {
		t.Fatal(err)
	}
	origCtrl := filepath.Join(opDir, "reference.py")
	mustWrite(t, origCtrl, "def run(x): return x\n")
	ledger := &campaign.Ledger{ID: "c-s226", Dir: filepath.Join(dir, "camp")}
	sha := strings.Repeat("a", 64)
	rcfg := campaignRunConfig(OptimizeConfig{
		ControlPath:       origCtrl,
		KBHoldoutSameTask: true,
	}, ledger, sha)
	if got := holdoutTask(rcfg); got != "chunk_delta_rule_output" {
		t.Fatalf("expected holdoutTask preserved as chunk_delta_rule_output after ControlPath rewrite, got %q", got)
	}
}

func TestS228_MultiStartChildIDCollisionAndOwnershipGuard(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	prefix := strings.Repeat("a", 61)
	idA := multiStartChildID(prefix+"-alpha", 2)
	idB := multiStartChildID(prefix+"-beta", 2)
	if idA == idB || len(idA) > 64 || len(idB) > 64 {
		t.Fatalf("expected distinct <=64-char child IDs, got idA=%q idB=%q", idA, idB)
	}

	// Existing unrelated campaign "foo-s2" must not be hijacked by PrepareMultiStart or abandoned by Settle.
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	baseA := filepath.Join(dir, "opA.c")
	baseB := filepath.Join(dir, "opB.c")
	mustWrite(t, baseA, "int opA() { return 1; }\n")
	mustWrite(t, baseB, "int opB() { return 2; }\n")
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{BenchCmd: []string{"true"}})
	mustWrite(t, specPath, string(specBytes))
	maxSubs := int64(4)
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: idleWorkerCmd,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			cfg := DefaultCampaignOptimizeConfig()
			cfg.ControlPath = a.Baseline
			cfg.Cases = []int{1}
			cfg.ArchSpec = &verify.ArchSpec{Name: "cpu-test"}
			cfg.MemoryRoot = "none"
			if a.Campaign == "foo" {
				cfg.MultiStart = &MultiStartConfig{Starts: 2}
			}
			return CampaignSpec{AdapterSpec: specPath, Optimize: cfg}, []string{specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"true"}}
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "foo-s2", Baseline: baseB, MaxSubmissions: &maxSubs}); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "foo", Baseline: baseA, MaxSubmissions: &maxSubs}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := svc.PrepareMultiStart(ctx, "foo"); err == nil {
		t.Fatalf("expected PrepareMultiStart to refuse hijacking unrelated existing foo-s2")
	}
	if _, err := svc.SettleStage1AndExtendWinner(ctx, MultiStartPlan{
		ParentCampaign: "foo",
		Campaigns:      []string{"foo", "foo-s2"},
		AutoCloned:     true,
	}); err == nil {
		t.Fatalf("expected SettleStage1AndExtendWinner to refuse settling/abandoning unrelated foo-s2")
	}
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	cOther, err := db.GetCampaign(ctx, "foo-s2")
	if err != nil || cOther.State != "active" {
		t.Fatalf("unrelated foo-s2 must remain active, got state=%q err=%v", cOther.State, err)
	}
}

func TestS274_QuickEvalUsesConsistentMetricAndDoesNotForgeGPUEventUs(t *testing.T) {
	t.Parallel()
	// 1. Same source with MedianUs=100, GPUEventUs=60 must yield 1.0x (not 1.67x PASS_FASTER).
	med := 100.0
	evt := 60.0
	r := &optimizeRun{
		cfg:        OptimizeConfig{Cases: []int{1}, ObjectiveMode: "geomean"},
		ctrlRaw:    []byte("ctrl"),
		baselineUs: make(map[int]float64),
	}
	r.storeBaseline(caseMeasurements{
		route:   routeMulti,
		results: map[int]adapter.MeasureResult{1: {Correct: true, MedianUs: &med, GPUEventUs: &evt}},
	})
	base := r.baselineFor(context.Background(), routeMulti, []int{1})
	rep := r.quickEvalReport("", []int{1}, caseMeasurements{
		route:   routeMulti,
		results: map[int]adapter.MeasureResult{1: {Correct: true, MedianUs: &med, GPUEventUs: &evt}},
	}, base, "", nil)
	if rep["verdict"] != "PASS_SLOWER" || rep["geomean_speedup"] != 1.0 {
		t.Fatalf("expected identical GPUEventUs baseline/candidate to report 1.0x PASS_SLOWER, got %+v", rep)
	}

	// 2. When GPUEventUs is nil, quickEvalReport must NOT populate gpu_event_us from MedianUs.
	repNoEvt := r.quickEvalReport("", []int{1}, caseMeasurements{
		route:   routeMulti,
		results: map[int]adapter.MeasureResult{1: {Correct: true, MedianUs: &med}},
	}, map[int]float64{1: 100.0}, "", nil)
	if _, has := repNoEvt["gpu_event_us"]; has {
		t.Fatalf("expected gpu_event_us omitted when hardware GPUEventUs is nil, got %+v", repNoEvt)
	}
	for _, wc := range repNoEvt["worst_cases"].([]caseReceipt) {
		if wc.GPUEventUs != 0 {
			t.Fatalf("expected receipt gpu_event_us == 0 when hardware GPUEventUs is nil, got %+v", wc)
		}
	}
}

func TestS301_RejectedColocatedContractNotReEnabledAtRuntime(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	karsiRoot := filepath.Join(tmp, "karsi-root")
	opDir := filepath.Join(tmp, "op_ws")
	if err := os.MkdirAll(opDir, 0o755); err != nil {
		t.Fatal(err)
	}

	basePath := filepath.Join(opDir, "demo_op.py")
	baseSrc := "def run(x):\n    return x\n"
	mustWrite(t, basePath, baseSrc)

	// Colocated contract that false-positives on basePath!
	badContract := harness.OperatorContract{
		Schema: harness.OperatorContractSchemaV1,
		Task:   "demo_op",
		Preconditions: []harness.PreconditionSpec{
			{
				ID:                 "P1_FP",
				Category:           "bogus",
				Statement:          "forbids def run",
				StaticPattern:      `def run\(`,
				StaticMustNotMatch: true,
			},
		},
	}
	if _, err := harness.SaveOperatorContract(filepath.Join(opDir, "contract.json"), badContract); err != nil {
		t.Fatal(err)
	}

	adpSh := filepath.Join(tmp, "adp.sh")
	mustWrite(t, adpSh, `#!/bin/sh
case "$1" in
compile) cp "$2" "$3" ;;
check) true ;;
bench) echo '[100.0, 100.0, 100.0, 100.0]' ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[8],"dtype":"float32","numel":8}]}]}' ;;
esac
`)
	_ = os.Chmod(adpSh, 0o755)
	specPath := filepath.Join(tmp, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{adpSh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{adpSh, "check", "{source}"},
		BenchCmd:   []string{adpSh, "bench", "{source}"},
		InspectCmd: []string{adpSh, "inspect", "{cases}"},
	})
	mustWrite(t, specPath, string(specBytes))

	vc, cli := searchVerifier(t), buildCLIForSearch(t)
	svc := &CampaignService{
		Root:      karsiRoot,
		WorkerCmd: idleWorkerCmd,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1},
					ArchSpec:      &verify.ArchSpec{Name: "cpu-test"},
					MemoryRoot:    "none",
					DeviceIndices: []int{2900 + int(lifecycleDevice.Add(1))},
				},
			}, []string{adpSh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c-s301", Baseline: basePath}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	o, closeDB, err := svc.open(ctx, "c-s301")
	if err != nil {
		t.Fatal(err)
	}
	defer closeDB()
	r, closeRun, err := svc.run(ctx, o)
	if err != nil {
		t.Fatalf("svc.run: %v", err)
	}
	defer closeRun()

	if r.opContract != nil {
		t.Fatalf("expected rejected colocated contract NOT to be re-enabled at runtime, got %+v", r.opContract)
	}
	if sc := r.cfg.BuildScreenConfig(ctx, basePath); sc.OperatorContract != nil {
		t.Fatalf("expected BuildScreenConfig.OperatorContract nil for rejected contract, got %+v", sc.OperatorContract)
	}
}

// Abandoning a start is final, so a start whose running work cannot be collected must stop the selection.
func TestSettleStage1KeepsEveryStartWhenResultsCannotBeCollected(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	baseA := filepath.Join(dir, "opA.c")
	mustWrite(t, baseA, "int opA() { return 1; }\n")
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{BenchCmd: []string{"true"}})
	mustWrite(t, specPath, string(specBytes))
	maxSubs := int64(4)
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: idleWorkerCmd,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			cfg := DefaultCampaignOptimizeConfig()
			cfg.ControlPath = a.Baseline
			cfg.Cases = []int{1}
			cfg.ArchSpec = &verify.ArchSpec{Name: "cpu-test"}
			cfg.MemoryRoot = "none"
			if a.Campaign == "foo" {
				cfg.MultiStart = &MultiStartConfig{Starts: 2}
			}
			return CampaignSpec{AdapterSpec: specPath, Optimize: cfg}, []string{specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"true"}}
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "foo", Baseline: baseA, MaxSubmissions: &maxSubs}); err != nil {
		t.Fatal(err)
	}
	plan, _, err := svc.PrepareMultiStart(ctx, "foo")
	if err != nil {
		t.Fatal(err)
	}
	loser := plan.Campaigns[1]
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: loser + "-s0001", CampaignID: loser, DedupKey: "d", Attempt: 1, Purpose: campaign.PurposeScore, SourceSHA256: "a", SourceExt: ".c",
	}); err != nil {
		t.Fatal(err)
	}
	queueDir := filepath.Join(root, loser, "queue")
	if err := os.RemoveAll(queueDir); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, queueDir, "not a directory")

	if _, err := svc.SettleStage1AndExtendWinner(ctx, plan); err == nil || !strings.Contains(err.Error(), "no start was abandoned") {
		t.Fatalf("SettleStage1AndExtendWinner() = %v, want a refusal", err)
	}
	for _, cid := range plan.Campaigns {
		if c, err := db.GetCampaign(ctx, cid); err != nil || c.State != "active" {
			t.Errorf("%s: state %q, err %v; want active", cid, c.State, err)
		}
	}
}
