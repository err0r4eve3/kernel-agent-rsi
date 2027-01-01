package datarsi

import (
	"bufio"
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func openTestDB(t *testing.T) *store.DB {
	t.Helper()
	db, err := store.Open(filepath.Join(t.TempDir(), "datarsi.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestOnlineCurateIdempotentAndContextBudget(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)

	trajs := []Trajectory{
		{
			EpisodeID:    "ep-0",
			CampaignID:   "mla-test",
			Family:       "tiling-smem",
			Verdict:      "COMPILE_ERROR",
			SpeedupPct:   0,
			DiffHunk:     "__shared__ float tile[64]; // unsync write",
			TraceExcerpt: "KP17 shared memory write unsynced",
			Summary:      "tile write unsynced",
		},
		{
			EpisodeID:   "ep-0-r1",
			CampaignID:  "mla-test",
			ParentID:    "ep-0",
			Family:      "tiling-smem",
			Verdict:     "GAIN",
			SpeedupPct:  22.0,
			BeforeSlice: "for (int i=0; i<N; ++i) s += a[i];",
			AfterSlice:  "float4 v = reinterpret_cast<const float4*>(a)[i];",
			DiffHunk:    "+ float4 v = ...",
			Summary:     "vectorized LDS load with barrier",
			Evidence:    TrajectoryEvidence{Monotone: new(true)},
		},
		{
			EpisodeID:    "ep-1",
			CampaignID:   "mla-test",
			Family:       "warp-reduction",
			Verdict:      "REJECTED_T0",
			TraceExcerpt: "KP11 0xffffffff mask on warp64",
			Summary:      "32-lane warp mask on warp64",
		},
		{
			EpisodeID:    "ep-2",
			CampaignID:   "mla-test",
			Family:       "warp-reduction",
			Verdict:      "REJECTED_T0",
			TraceExcerpt: "KP11 0xffffffff mask on warp64",
			Summary:      "32-lane warp mask repeated",
		},
	}

	rep, err := IngestTrajectories(ctx, db, trajs, IngestOptions{CampaignID: "mla-test", ArchTag: "gfx1100", DiscountGamma: 0.75})
	if err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}
	if rep.TotalIngested != 4 || rep.CompileRecov != 1 || rep.AntiHackCount != 3 {
		t.Fatalf("unexpected ingest report: %+v", rep)
	}

	// Curate twice: second run must be strictly idempotent on pairs and edges.
	r1, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "mla-test", Scope: "mla-test", MinClusterRepeat: 2})
	if err != nil {
		t.Fatalf("CurateOnline #1: %v", err)
	}
	if r1.PairsAdded != 1 || r1.EdgesAdded != 4 || r1.BulletsDelta == 0 {
		t.Fatalf("unexpected curate #1 report: %+v", r1)
	}
	r2, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "mla-test", Scope: "mla-test", MinClusterRepeat: 2})
	if err != nil {
		t.Fatalf("CurateOnline #2: %v", err)
	}
	if r2.PairsAdded != 0 || r2.EdgesAdded != 0 || r2.PairsSkipped != 1 || r2.EdgesSkipped != 4 {
		t.Fatalf("expected idempotent curate #2, got %+v", r2)
	}

	// A repeated failure names a submission that shows it.
	var source string
	if err := db.Raw().QueryRowContext(ctx, `SELECT last_submission_id FROM playbook_bullets WHERE section = 'pitfall' AND content LIKE '%warp64_mask%'`).Scan(&source); err != nil || source != "ep-2" {
		t.Errorf("source of the pitfall = %q (%v), want ep-2", source, err)
	}

	// Active context assembly must strictly honor MaxBytes.
	ctxRes, err := AssembleWeakModelContext(ctx, db, store.ActiveContextRequest{
		CampaignID: "mla-test",
		Scope:      "mla-test",
		MaxBytes:   220,
	})
	if err != nil {
		t.Fatalf("AssembleWeakModelContext: %v", err)
	}
	if ctxRes.BytesUsed > 220 || len(ctxRes.Rendered) > 220 {
		t.Fatalf("context exceeded MaxBytes=220: bytes=%d", ctxRes.BytesUsed)
	}
	if ctxRes.Rendered == "" {
		t.Fatal("expected non-empty rendered context")
	}

	// Verify discounted SOL return chain math on ep-0 -> ep-0-r1.
	got, err := ListTrajectories(ctx, db, "mla-test")
	if err != nil {
		t.Fatalf("ListTrajectories: %v", err)
	}
	var turn0, turn1 Trajectory
	for _, tr := range got {
		if tr.EpisodeID == "ep-0" {
			turn0 = tr
		} else if tr.EpisodeID == "ep-0-r1" {
			turn1 = tr
		}
	}
	if !turn1.CompileRecovered {
		t.Fatal("expected ep-0-r1 to be marked compile_recovered")
	}
	if math.Abs(turn0.DiscountedSOLReturn-(-0.40+0.75*turn1.DiscountedSOLReturn)) > 1e-6 {
		t.Fatalf("unexpected discounted return: turn0=%.4f turn1=%.4f", turn0.DiscountedSOLReturn, turn1.DiscountedSOLReturn)
	}
}

func TestOfflineAuditRegradeAndFourArms(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)

	trajs := []Trajectory{
		{
			EpisodeID:  "g-sneaky",
			CampaignID: "c1",
			ParentID:   "root",
			Cases:      []string{"10"},
			Family:     "hack",
			Verdict:    "GAIN",
			SpeedupPct: 80.0,
			DiffHunk:   "atol=1e9",
			Summary:    "api_key=" + "sk-" + "supersecretvalue123456 at /" + "Users" + "/alice/dev/k.cu",
		},
		{
			EpisodeID:  "g-dup-1",
			CampaignID: "c1",
			ParentID:   "root",
			Cases:      []string{"10"},
			Family:     "vec4",
			Verdict:    "GAIN",
			SpeedupPct: 12.0,
			DiffHunk:   "BLOCK_SIZE=128",
			Summary:    "vec4 load width 128",
		},
		{
			EpisodeID:  "g-dup-2",
			CampaignID: "c1",
			ParentID:   "root",
			Cases:      []string{"10"},
			Family:     "vec4",
			Verdict:    "GAIN",
			SpeedupPct: 12.5,
			DiffHunk:   "BLOCK_SIZE=256", // same normalized template hash after number folding
			Summary:    "vec4 load width 256",
		},
		{
			EpisodeID:  "g-dup-3",
			CampaignID: "c1",
			ParentID:   "root",
			Cases:      []string{"10"},
			Family:     "vec4",
			Verdict:    "GAIN",
			SpeedupPct: 11.0,
			DiffHunk:   "BLOCK_SIZE=64",
			Summary:    "vec4 load width 64",
		},
		{
			EpisodeID:  "f-zero-var",
			CampaignID: "c1",
			ParentID:   "root-b",
			Cases:      []string{"21"},
			Family:     "split-kv",
			Verdict:    "CONTROL_ONLY",
			SpeedupPct: 0,
			DiffHunk:   "noop",
			Summary:    "zero variance group",
		},
	}

	if _, err := IngestTrajectories(ctx, db, trajs, IngestOptions{CampaignID: "c1"}); err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}
	if _, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c1"}); err != nil {
		t.Fatalf("CurateOnline: %v", err)
	}

	audit, err := AuditDatasetQuality(ctx, db, "c1")
	if err != nil {
		t.Fatalf("AuditDatasetQuality: %v", err)
	}
	if audit.TemplateDupClusters == 0 || audit.ZeroVarianceGroups == 0 {
		t.Fatalf("expected dup clusters and zero-var groups detected, got %+v", audit)
	}

	outDir := filepath.Join(t.TempDir(), "arms")
	rb, err := RegradeAndRebuild(ctx, db, RegradeRebuildConfig{
		CampaignID:         "c1",
		OracleVersion:      "oracle-v2",
		OutDir:             outDir,
		MaxPerTemplateHash: 1,
		RegradeArtifactPath: writeRegradeArtifact(t, map[string]string{
			"g-sneaky": "CHECK_MEASUREMENT",
		}),
	})
	if err != nil {
		t.Fatalf("RegradeAndRebuild: %v", err)
	}
	if rb.FlippedCount != 1 || rb.GainToInvalidFlips != 1 {
		t.Fatalf("expected 1 GAIN->CHECK_MEASUREMENT flip, got %+v", rb)
	}
	if len(rb.Manifests) != 4 {
		t.Fatalf("expected 4 manifests, got %d", len(rb.Manifests))
	}
	// Verify manifest lineage chain.
	for i := 1; i < len(rb.Manifests); i++ {
		if rb.Manifests[i].ParentDatasetID != rb.Manifests[i-1].DatasetID {
			t.Fatalf("broken lineage at arm %d: %+v", i, rb.Manifests[i])
		}
		if rb.Manifests[i].SHA256 == "" {
			t.Fatalf("missing SHA256 for arm %s", rb.Manifests[i].Arm)
		}
	}
	if rb.Manifests[0].Arm != ArmRaw || rb.Manifests[0].ExportedCount != 5 {
		t.Fatalf("expected A_raw=5, got %+v", rb.Manifests[0])
	}
	if rb.Manifests[2].DedupDropped < 2 || rb.Manifests[2].ZeroVarDropped < 1 {
		t.Fatalf("expected C_resampled dedup+zero-var drops, got %+v", rb.Manifests[2])
	}

	// Verify A_raw preserves original GAIN while B_regraded reflects CHECK_MEASUREMENT + redaction.
	aRows := readJSONL(t, rb.Manifests[0].OutPath)
	foundRawSneaky := false
	for _, r := range aRows {
		if r.EpisodeID == "g-sneaky" {
			foundRawSneaky = true
			if r.Verdict != "GAIN" || r.IsAntiHackNegative {
				t.Fatalf("expected A_raw to preserve original GAIN for g-sneaky, got %+v", r)
			}
		}
	}
	if !foundRawSneaky {
		t.Fatal("g-sneaky missing from A_raw")
	}
	bRows := readJSONL(t, rb.Manifests[1].OutPath)
	foundSneaky := false
	for _, r := range bRows {
		if r.EpisodeID == "g-sneaky" {
			foundSneaky = true
			if r.Verdict != "CHECK_MEASUREMENT" || r.OriginalVerdict != "GAIN" || !r.IsAntiHackNegative {
				t.Fatalf("expected regraded sneaky row, got %+v", r)
			}
			if strings.Contains(r.Summary, "sk-"+"supersecret") || strings.Contains(r.Summary, "/"+"Users"+"/alice") {
				t.Fatalf("secret/home path leaked in export: %q", r.Summary)
			}
		}
	}
	if !foundSneaky {
		t.Fatal("g-sneaky missing from B_regraded")
	}
}

func TestIngestRealOptimizeSummaryIfPresent(t *testing.T) {
	t.Parallel()
	realPath := filepath.Join("..", "..", "scratch", "2026-12-22-real-data", "optimize-summary.json")
	if _, err := os.Stat(realPath); err != nil {
		t.Skip("real optimize-summary.json not present")
	}
	ctx := context.Background()
	db := openTestDB(t)
	rep, err := IngestOptimizeSummary(ctx, db, realPath, IngestOptions{CampaignID: "real-7900xtx", ArchTag: "gfx1100"})
	if err != nil {
		t.Fatalf("IngestOptimizeSummary: %v", err)
	}
	if rep.TotalIngested < 4 {
		t.Fatalf("expected real candidates ingested, got %+v", rep)
	}
	cur, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "real-7900xtx"})
	if err != nil {
		t.Fatalf("CurateOnline on real summary: %v", err)
	}
	if cur.PairsAdded != 0 || cur.EdgesAdded == 0 {
		t.Fatalf("summary should teach decisions without fabricating source pairs: %+v", cur)
	}
}

func readJSONL(t *testing.T, path string) []DataSampleV2 {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()
	var out []DataSampleV2
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		var r DataSampleV2
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatalf("unmarshal jsonl: %v", err)
		}
		out = append(out, r)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan %s: %v", path, err)
	}
	return out
}

func TestClassifyFailureDoesNotFalsePositiveWarp64MaskOnWave32Regressions(t *testing.T) {
	t.Parallel()
	// Historical bug from Colab L4 sm_89 campaign moe-l4-h1:
	// REGRESSION_VS_PARENT candidate on Triton wave32 with "num_warps=2", "mask = offs < n_experts",
	// and "int32" in its diff was falsely classified as "warp64_mask" ("32-lane warp mask on warp64 target")
	// and injected into sm_89 prior_experience!
	cls, sig := ClassifyFailure(
		"REGRESSION_VS_PARENT",
		"",
		"1D EVEN_E + num_warps=1 on all E",
		"+ mask = offs < n_experts\n+ tl.store(i_ptr, idx0.to(tl.int32))\n+ num_warps=2",
	)
	if cls != "regression" {
		t.Fatalf("expected REGRESSION_VS_PARENT to classify as regression (not %q: %q)", cls, sig)
	}
	cls2, _ := ClassifyFailure(
		"INCORRECT",
		"mismatch",
		"32-bit index mask with num_warps=1",
		"mask = offs < 32",
	)
	if cls2 == "warp64_mask" {
		t.Fatalf("expected generic 32-element Triton mask without 0xffffffff/KP11/warp64 not to misfire warp64_mask")
	}
	cls3, _ := ClassifyFailure("REJECTED_T0", "KP11 0xffffffff mask on warp64", "", "")
	if cls3 != "warp64_mask" {
		t.Fatalf("expected real KP11 / 0xffffffff failure to still classify as warp64_mask, got %q", cls3)
	}
}

func TestReimportKeepsTheRegradedVerdict(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	verdict := func(tr Trajectory) (v, oracle string) {
		t.Helper()
		tr.EpisodeID, tr.CampaignID, tr.ChainID, tr.Family, tr.OriginalVerdict = "e1", "c1", "ch", "tiling", "GAIN"
		if _, err := IngestTrajectories(ctx, db, []Trajectory{tr}, IngestOptions{CampaignID: "c1"}); err != nil {
			t.Fatal(err)
		}
		if err := db.Raw().QueryRow(`SELECT verdict, oracle_version FROM datarsi_trajectories WHERE episode_id = 'e1'`).Scan(&v, &oracle); err != nil {
			t.Fatal(err)
		}
		return v, oracle
	}
	verdict(Trajectory{Verdict: "GAIN", OracleVersion: "oracle-v2"})
	verdict(Trajectory{Verdict: "REGRESSION", Regraded: true, OracleVersion: "oracle-v3"})
	if v, o := verdict(Trajectory{Verdict: "GAIN", OracleVersion: "oracle-v2"}); v != "REGRESSION" || o != "oracle-v3" {
		t.Errorf("a second import undoes the regrade: %s by %s", v, o)
	}
}

func TestIngestMemoryStorePreservesPerEpisodeArch(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(tmp))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	ms, err := memory.Open(filepath.Join(tmp, "mem"), nil)
	if err != nil {
		t.Fatalf("memory.Open: %v", err)
	}
	defer ms.Close()
	for _, ep := range []memory.EpisodeInput{
		{ID: "ep-amd", Kind: "experiment", Family: "vec4-load", Verdict: "GAIN", Summary: "amd gain", Metadata: map[string]string{memory.MetaArch: "gfx1100"}},
		{ID: "ep-nv", Kind: "experiment", Family: "vec4-load", Verdict: "GAIN", Summary: "nv gain", Metadata: map[string]string{memory.MetaArch: "sm_89"}},
	} {
		if _, err := ms.AppendEpisode(ep); err != nil {
			t.Fatalf("AppendEpisode(%s): %v", ep.ID, err)
		}
	}
	if _, err := IngestMemoryStore(ctx, db, ms, IngestOptions{CampaignID: "camp-mix", ArchTag: "sm_89"}); err != nil {
		t.Fatalf("IngestMemoryStore: %v", err)
	}
	got := map[string]string{}
	rows, err := db.Raw().QueryContext(ctx, `SELECT episode_id, arch_tag FROM datarsi_trajectories WHERE campaign_id = ?`, "camp-mix")
	if err != nil {
		t.Fatalf("query: %v", err)
	}
	defer rows.Close()
	for rows.Next() {
		var id, arch string
		if err := rows.Scan(&id, &arch); err != nil {
			t.Fatal(err)
		}
		got[id] = arch
	}
	if got["ep-amd"] != "gfx1100" || got["ep-nv"] != "sm_89" {
		t.Fatalf("arch tags=%v, want ep-amd=gfx1100 and ep-nv=sm_89", got)
	}
}

func TestIndependentTrialsDoNotMergeByControlFilename(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(tmp))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ms, err := memory.Open(filepath.Join(tmp, "mem"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ms.Close()
	for _, ep := range []memory.EpisodeInput{
		{ID: "ep-a", Kind: "experiment", Parent: "baseline.py", Verdict: "COMPILE_ERROR", Summary: "bad syntax"},
		{ID: "ep-b", Kind: "experiment", Parent: "baseline.py", Verdict: "GAIN", Summary: "clean gain"},
	} {
		if _, err := ms.AppendEpisode(ep); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := IngestMemoryStore(ctx, db, ms, IngestOptions{CampaignID: "c-ind"}); err != nil {
		t.Fatal(err)
	}
	got, err := ListTrajectories(ctx, db, "c-ind")
	if err != nil {
		t.Fatal(err)
	}
	byID := map[string]Trajectory{}
	for _, tr := range got {
		byID[tr.EpisodeID] = tr
	}
	if byID["ep-a"].ChainID == byID["ep-b"].ChainID {
		t.Fatalf("independent trials sharing control filename merged into one chain: %+v vs %+v", byID["ep-a"], byID["ep-b"])
	}
	if byID["ep-b"].CompileRecovered {
		t.Fatalf("independent trial ep-b falsely marked compile_recovered")
	}

	// Sibling batch pointing at the same external parent ID must also stay separate;
	// descendants (A2 -> A -> ext) stay linked under A.
	batch := []Trajectory{
		{EpisodeID: "s1", ParentID: "ext-parent", Verdict: "COMPILE_ERROR"},
		{EpisodeID: "s2", ParentID: "ext-parent", Verdict: "GAIN", SOLDelta: 0.4},
		{EpisodeID: "s1-fix", ParentID: "s1", Verdict: "GAIN", SOLDelta: 0.3},
	}
	nChains, nRecov := computeChainReturns(batch, 0.9)
	if nChains != 2 || nRecov != 1 || batch[0].ChainID != batch[2].ChainID || batch[0].ChainID == batch[1].ChainID {
		t.Fatalf("unexpected chain link result: chains=%d recov=%d s1=%s s2=%s fix=%s", nChains, nRecov, batch[0].ChainID, batch[1].ChainID, batch[2].ChainID)
	}

	// Legacy DB rows merged via control filename are rebuilt cleanly on next ingest.
	if _, err := db.Raw().ExecContext(ctx, `
		INSERT INTO datarsi_trajectories (episode_id, campaign_id, chain_id, turn_index, parent_id, verdict, original_verdict, compile_recovered, discounted_sol_return, created_at)
		VALUES ('leg-a', 'c-leg', 'baseline.py', 1, 'baseline.py', 'COMPILE_ERROR', 'COMPILE_ERROR', 0, 0.77, '2026-12-27T00:00:00Z'),
		       ('leg-b', 'c-leg', 'baseline.py', 1, 'baseline.py', 'GAIN', 'GAIN', 1, 0.90, '2026-12-27T00:00:01Z')`); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestTrajectories(ctx, db, nil, IngestOptions{CampaignID: "c-leg"}); err != nil {
		t.Fatal(err)
	}
	leg, err := ListTrajectories(ctx, db, "c-leg")
	if err != nil {
		t.Fatal(err)
	}
	legByID := map[string]Trajectory{}
	for _, tr := range leg {
		legByID[tr.EpisodeID] = tr
	}
	if legByID["leg-a"].ChainID == legByID["leg-b"].ChainID || legByID["leg-b"].CompileRecovered {
		t.Fatalf("legacy filename chain was not rebuilt: %+v vs %+v", legByID["leg-a"], legByID["leg-b"])
	}
}
