package store

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestFrontierStorePairsEdgesPlaybookAndContextBudget(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer db.Close()

	// Verify schema version matches SchemaVersion (>= 2).
	var ver int
	if err := db.Raw().QueryRow("PRAGMA user_version;").Scan(&ver); err != nil || ver != SchemaVersion || ver < 2 {
		t.Fatalf("expected user_version=%d (>=2), got %d (err=%v)", SchemaVersion, ver, err)
	}

	// Slow-fast contrast pair.
	if _, ok, reason, err := admitPair(ctx, db, SlowFastPair{
		CampaignID:    "c1",
		BottleneckTag: "lds_residency",
		ArchTag:       "warp64",
		BeforeSlice:   "__shared__ float buf[16384];",
		AfterSlice:    "__shared__ float buf[8192];",
		DiffHunk:      "- buf[16384]\n+ buf[8192]",
		SOLDelta:      0.18,
		SpeedupPct:    21.5,
		Verified:      true, MonotoneAllShapes: true,
	}); err != nil || !ok {
		t.Fatalf("pair refused: %s err=%v", reason, err)
	}

	// Experience edges (including negative pitfall).
	if _, err := db.AddExperienceEdge(ctx, ExperienceEdge{
		CampaignID:    "c1",
		BottleneckTag: "lds_residency",
		Strategy:      "r4_tile_unroll",
		Outcome:       "loss",
		FailClass:     "reg_spill",
		SOLDelta:      -0.09,
	}); err != nil {
		t.Fatalf("AddExperienceEdge failed: %v", err)
	}

	// ACE incremental playbook: duplicate add must merge idempotently and bump helpful_count.
	if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{
		{Action: "add", ID: "b1", Scope: "c1", Section: "memory", Content: "Keep LDS <= 32 KiB per CTA for dual-CTA residency"},
		{Action: "add", ID: "b1-dup", Scope: "c1", Section: "memory", Content: "  keep   LDS <= 32 KiB per CTA for dual-CTA residency "},
		{Action: "add", ID: "b2", Scope: "c1", Section: "tile", Content: "Try R=4 output reuse unconditionally"},
		{Action: "bump_harmful", ID: "b2"},
		{Action: "bump_harmful", ID: "b2"},
	}); err != nil {
		t.Fatalf("ApplyPlaybookDeltas failed: %v", err)
	}

	bullets, err := db.ListActivePlaybookBullets(ctx, "c1", 10)
	if err != nil || len(bullets) != 2 {
		t.Fatalf("expected 2 deduplicated bullets, got %d (err=%v)", len(bullets), err)
	}
	if bullets[0].ID != "b1" || bullets[0].HelpfulCount != 2 {
		t.Fatalf("expected merged b1 with helpful=2 first, got %+v", bullets[0])
	}

	// Grow-and-refine pruning must deactivate b2 (helpful=1, harmful=2 => 1-4 = -3 < 0).
	pruned, err := db.PrunePlaybook(ctx, "c1", 10, 2)
	if err != nil || pruned != 1 {
		t.Fatalf("expected 1 pruned bullet, got %d (err=%v)", pruned, err)
	}

	// Active context assembly must strictly obey MaxBytes.
	res, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:    "c1",
		BottleneckTag: "lds_residency",
		ArchTag:       "warp64",
		Scope:         "c1",
		MaxBytes:      180,
		MaxPairs:      2,
		MaxPitfalls:   2,
		MaxBullets:    4,
	})
	if err != nil {
		t.Fatalf("AssembleActiveContext failed: %v", err)
	}
	if res.BytesUsed > 180 {
		t.Fatalf("AssembleActiveContext exceeded MaxBytes=180: used %d", res.BytesUsed)
	}
	if res.PairsIncluded != 1 {
		t.Fatalf("expected 1 slow-fast pair included, got %+v", res)
	}

	// Concurrent write safety check (-race).
	const concurrentWrites = 8
	writeErrs := make(chan error, concurrentWrites)
	var wg sync.WaitGroup
	for i := 0; i < concurrentWrites; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id, err := db.AddExperienceEdge(ctx, ExperienceEdge{
				CampaignID:    "c1",
				BottleneckTag: "concurrent",
				Strategy:      "vec4",
				Outcome:       "loss",
				SOLDelta:      -0.02,
			})
			if err != nil {
				writeErrs <- err
			} else if id <= 0 {
				writeErrs <- fmt.Errorf("expected positive edge id, got %d", id)
			}
		}()
	}
	wg.Wait()
	close(writeErrs)
	for werr := range writeErrs {
		t.Fatalf("concurrent AddExperienceEdge failed: %v", werr)
	}
	edges, err := db.QueryExperienceEdges(ctx, "c1", "concurrent", "loss", 20)
	if err != nil {
		t.Fatalf("QueryExperienceEdges after concurrent writes: %v", err)
	}
	if len(edges) != concurrentWrites {
		t.Fatalf("expected %d concurrent experience edges persisted, got %d", concurrentWrites, len(edges))
	}
}

func TestStoreV4MigrationAntiPoisoningAndDualQ(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmpPath := t.TempDir() + "/legacy_v3.db"

	// 1. Seed a genuine legacy v3 database without v4 columns on slow_fast_pairs.
	rawDB, err := Open(tmpPath)
	if err != nil {
		t.Fatalf("Open initial: %v", err)
	}
	if _, err := rawDB.Raw().Exec(`
		DROP TABLE slow_fast_pairs;
		CREATE TABLE slow_fast_pairs (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			campaign_id TEXT NOT NULL,
			bottleneck_tag TEXT NOT NULL,
			arch_tag TEXT NOT NULL DEFAULT '',
			before_slice TEXT NOT NULL,
			after_slice TEXT NOT NULL,
			diff_hunk TEXT NOT NULL DEFAULT '',
			sol_delta REAL NOT NULL DEFAULT 0.0,
			speedup_pct REAL NOT NULL DEFAULT 0.0,
			verified INTEGER NOT NULL DEFAULT 1 CHECK (verified IN (0, 1)),
			created_at TEXT NOT NULL
		) STRICT;
		INSERT INTO slow_fast_pairs (campaign_id, bottleneck_tag, arch_tag, before_slice, after_slice, sol_delta, speedup_pct, verified, created_at)
		VALUES ('legacy', 'vec', 'cuda', 'a', 'b', 0.10, 10.0, 1, '2026-12-21T00:00:00Z');
		PRAGMA user_version = 3;
	`); err != nil {
		t.Fatalf("seed legacy v3: %v", err)
	}
	_ = rawDB.Close()

	// 2. Re-open twice to verify idempotent v3 -> v4 migration without losing history.
	db1, err := Open(tmpPath)
	if err != nil {
		t.Fatalf("reopen migrated v4 (1st): %v", err)
	}
	var ver int
	if err := db1.Raw().QueryRow("PRAGMA user_version;").Scan(&ver); err != nil || ver != SchemaVersion {
		_ = db1.Close()
		t.Fatalf("expected user_version=%d on 1st reopen, got %d (err=%v)", SchemaVersion, ver, err)
	}
	if err := db1.Close(); err != nil {
		t.Fatalf("close after 1st reopen: %v", err)
	}

	db, err := Open(tmpPath)
	if err != nil {
		t.Fatalf("reopen migrated v4 (2nd idempotent check): %v", err)
	}
	defer db.Close()
	if err := db.Raw().QueryRow("PRAGMA user_version;").Scan(&ver); err != nil || ver != SchemaVersion {
		t.Fatalf("expected user_version=%d on 2nd reopen, got %d (err=%v)", SchemaVersion, ver, err)
	}
	leg, err := db.QuerySlowFastPairs(ctx, "legacy", "vec", "cuda", 5)
	if err != nil || len(leg) != 1 || leg[0].Q1Feasibility != 0.5 || leg[0].Q2LatencyGain != 0.5 {
		t.Fatalf("legacy row lost or defaults wrong: %+v (err=%v)", leg, err)
	}

	// 3. Anti-poisoning dual gate & monotonicity & >10x anomaly blocking.
	if _, ok, _, _ := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "t", ArchTag: "metax", WaveWidth: 64,
		Verified: true, MonotoneAllShapes: false,
	}); ok {
		t.Fatalf("expected non-monotone pair to be rejected")
	}
	if _, ok, _, _ := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "t", ArchTag: "metax", WaveWidth: 64,
		Verified: true, MonotoneAllShapes: true, LibEffPct: 102.0, RooflineRho: 0.50,
	}); ok {
		t.Fatalf("expected lib_eff_pct < 105%% pair to be rejected")
	}
	if _, ok, _, _ := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "t", ArchTag: "metax", WaveWidth: 64,
		Verified: true, MonotoneAllShapes: true, LibEffPct: 120.0, RooflineRho: 0.30,
	}); ok {
		t.Fatalf("expected roofline_rho < 0.40 pair to be rejected")
	}
	if _, ok, _, _ := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "t", ArchTag: "metax", WaveWidth: 64,
		Verified: true, MonotoneAllShapes: true, AnomalyAudit: true,
	}); ok {
		t.Fatalf("expected >10x anomaly pair to be rejected")
	}

	// 4. Admit valid pairs with distinct arch/wave and verify strict veto + Q1/Q2 ranking.
	idFast, ok, reason, err := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "tile", ArchTag: "metax", WaveWidth: 64,
		BeforeSlice: "s1", AfterSlice: "f1", Verified: true, MonotoneAllShapes: true,
		LibEffPct: 115.0, RooflineRho: 0.55, Q1Feasibility: 0.40, Q2LatencyGain: 0.90,
	})
	if err != nil || !ok {
		t.Fatalf("expected idFast admitted, got ok=%v reason=%q err=%v", ok, reason, err)
	}
	idSafe, ok, reason, err := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "tile", ArchTag: "metax", WaveWidth: 64,
		BeforeSlice: "s2", AfterSlice: "f2", Verified: true, MonotoneAllShapes: true,
		LibEffPct: 110.0, RooflineRho: 0.45, Q1Feasibility: 0.95, Q2LatencyGain: 0.30,
	})
	if err != nil || !ok {
		t.Fatalf("expected idSafe admitted, got ok=%v reason=%q err=%v", ok, reason, err)
	}
	if _, ok, _, err := admitPair(ctx, db, SlowFastPair{
		CampaignID: "c2", BottleneckTag: "tile", ArchTag: "nvidia", WaveWidth: 32,
		BeforeSlice: "s3", AfterSlice: "f3", Verified: true, MonotoneAllShapes: true,
		LibEffPct: 150.0, RooflineRho: 0.80, Q1Feasibility: 0.99, Q2LatencyGain: 0.99,
	}); err != nil || !ok {
		t.Fatalf("expected nvidia pair admitted: %v", err)
	}

	q1List, err := db.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
		CampaignID: "c2", BottleneckTag: "tile", ArchTag: "metax", WaveWidth: 64,
		StrictHardwareVeto: true, Mode: "q1", Limit: 5,
	})
	if err != nil || len(q1List) != 2 || q1List[0].ID != idSafe {
		t.Fatalf("expected Q1 ranking [idSafe, idFast] with nvidia vetoed, got %+v (err=%v)", q1List, err)
	}
	q2List, err := db.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
		CampaignID: "c2", BottleneckTag: "tile", ArchTag: "metax", WaveWidth: 64,
		StrictHardwareVeto: true, Mode: "q2", Limit: 5,
	})
	if err != nil || len(q2List) != 2 || q2List[0].ID != idFast {
		t.Fatalf("expected Q2 ranking [idFast, idSafe], got %+v (err=%v)", q2List, err)
	}

	// 5. Three consecutive retrieval failures auto-deactivate the pair.
	for i := 0; i < 3; i++ {
		if _, err := db.SettleAttribution(ctx, AttributionSettlement{SubmissionID: fmt.Sprint("s", i), PairIDs: []int64{idFast}}); err != nil {
			t.Fatalf("SettleAttribution[%d]: %v", i, err)
		}
	}
	after, err := db.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
		CampaignID: "c2", BottleneckTag: "tile", ArchTag: "metax", WaveWidth: 64,
		StrictHardwareVeto: true, Mode: "q2", Limit: 5,
	})
	if err != nil || len(after) != 1 || after[0].ID != idSafe {
		t.Fatalf("expected idFast auto-deactivated after 3 fails, got %+v (err=%v)", after, err)
	}
}

func TestCrossCampaignApplicabilityScreeningAndProvisionalDemotion(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// Seed a 15-bullet source bank mixing wrong archs, boundary exclusions, unrelated ops, and 8 valid matches.
	deltas := []PlaybookDelta{
		// Wrong arch (c600 / sm_90) -> must be blocked for gfx1100 target.
		{Action: "add", Scope: "src_swe", Section: "lesson", Content: "On [c600] mla_decode, warp64 async copy gained +42%"},
		{Action: "add", Scope: "src_swe", Section: "lesson", Content: "On [sm_90] mla_decode, TMA wgmma gained +55%"},
		// Matching arch + op, but excluded by [boundary: sparse_valid] when target workload is sparse_valid!
		{Action: "add", Scope: "src_swe", Section: "lesson", Content: "On [gfx1100] mla_decode, dense unroll=8 gained +28% [boundary: sparse_valid, short_row]"},
		// Unrelated operator with no workload overlap -> score=0, must be dropped rather than polluting context.
		{Action: "add", Scope: "src_swe", Section: "lesson", Content: "For conv3d_fft, precompute twiddle table in host buffer"},
		{Action: "add", Scope: "global", Section: "lesson", Content: "On [c600] rms_norm, warp128 shuffle reduce gained +19%"},
	}
	for i := 0; i < 8; i++ {
		deltas = append(deltas, PlaybookDelta{
			Action:  "add",
			Scope:   "src_swe",
			Section: "lesson",
			Content: "On [gfx1100] mla_decode with sparse_valid inputs, skip masked KV tiles before dot variant " + string(rune('A'+i)),
		})
	}
	if err := db.ApplyPlaybookDeltas(ctx, deltas); err != nil {
		t.Fatal(err)
	}

	// 1. TransferPlaybookToCampaign screens out wrong archs, boundary conflicts, and unrelated ops,
	// capping imported provisional bullets at default MaxSelect=6 (even though 8 match).
	rep, err := db.TransferPlaybookToCampaign(ctx, PlaybookTransferRequest{
		SourceScopes:     []string{"src_swe"},
		TargetCampaignID: "dst_gfx",
		TargetArch:       "gfx1100",
		TargetBottleneck: "mla_decode",
		WorkloadTags:     []string{"sparse_valid", "non_unit_stride"},
	})
	if err != nil {
		t.Fatalf("TransferPlaybookToCampaign: %v", err)
	}
	if rep.BlockedConflict != 3 || rep.DroppedUnrelated != 1 || rep.Imported != 6 {
		t.Fatalf("unexpected screening counts (want blocked=3 dropped=1 imported=6): %+v", rep)
	}

	// 2. AssembleActiveContext excludes the conflicting global [c600] bullet and renders the provisional ones.
	actx, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:    "dst_gfx",
		Scope:         "dst_gfx",
		ArchTag:       "gfx1100",
		BottleneckTag: "mla_decode",
		WorkloadTags:  []string{"sparse_valid"},
		MaxBytes:      4096,
		MaxBullets:    10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if actx.BulletsUsed != 6 {
		t.Fatalf("expected 6 applicable provisional bullets, got %d:\n%s", actx.BulletsUsed, actx.Rendered)
	}
	for _, forbidden := range []string{"c600", "sm_90", "dense unroll=8", "conv3d_fft"} {
		if containsTokenWord(actx.Rendered, forbidden) {
			t.Fatalf("forbidden non-applicable token %q leaked into active context:\n%s", forbidden, actx.Rendered)
		}
	}

	// 3. First harmful evidence on an unconfirmed provisional bullet immediately deactivates it!
	firstProv := rep.ImportedIDs[0]
	if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{{Action: "bump_harmful", ID: firstProv}}); err != nil {
		t.Fatal(err)
	}
	rem, err := db.ListActivePlaybookBullets(ctx, "dst_gfx", 20)
	if err != nil {
		t.Fatal(err)
	}
	dstActive := 0
	for _, b := range rem {
		if b.ID == firstProv {
			t.Fatalf("expected provisional bullet %s immediately deactivated on first harmful conflict, still active: %+v", firstProv, b)
		}
		if b.Scope == "dst_gfx" {
			dstActive++
		}
	}
	if dstActive != 5 {
		t.Fatalf("expected 5 remaining dst_gfx provisional bullets after 1 conflict deactivation, got %d", dstActive)
	}
}

func TestAssembleActiveContextExperienceIDsAndExclusion(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "exp.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, id := range []string{"exp-keep", "exp-drop"} {
		if err := db.PutExperience(ctx, ExperienceEntry{
			ID:      id,
			TaskID:  "t1",
			Title:   id + " tiling",
			Summary: "sm_89 tiling note " + id,
			Tags:    "sm_89 tiling",
		}); err != nil {
			t.Fatal(err)
		}
	}
	res, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		ArchTag:               "sm_89",
		BottleneckTag:         "tiling",
		MaxBytes:              2048,
		ExcludedExperienceIDs: map[string]bool{"exp:exp-drop": true},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.ExperienceIDs) != 1 || res.ExperienceIDs[0] != "exp-keep" {
		t.Fatalf("expected only exp-keep in ExperienceIDs, got %v (rendered=%q)", res.ExperienceIDs, res.Rendered)
	}
	if strings.Contains(res.Rendered, "exp-drop") {
		t.Fatalf("excluded experience leaked into rendered context:\n%s", res.Rendered)
	}
}

func TestPlaybookStoreHoldoutTrailingBracketAndProvisionalProvenance(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// DA283: trailing "on [" / "avoid [" / "gain [" must never panic in BulletApplicabilityScore.
	for _, s := range []string{"ends with on [", "ends with avoid [", "ends with gain ["} {
		score, blocked := BulletApplicabilityScore(s, "sm_89", "tiling", nil)
		if blocked || score < 0 {
			t.Fatalf("unexpected score for %q: score=%d blocked=%v", s, score, blocked)
		}
	}

	// DA285: provisional copy retains source campaign and source bullet ID for holdout, eviction, and revocation.
	if err := db.CreateCampaign(ctx, Campaign{ID: "camp-src-opaque"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "camp-src-opaque",
		ConfigJSON:     `{"optimize":{"control_path":"/tmp/tasks/gemm_task.py"}}`,
		BaselineSHA256: "base-sha",
		StartedAt:      "2026-12-29T00:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{
		{Action: "add", Scope: "camp-src-opaque", Section: "lesson", CampaignID: "camp-src-opaque", Content: "On [sm_89] tiling, keep shared tile aligned"},
	}); err != nil {
		t.Fatal(err)
	}
	srcBullets, err := db.ListActivePlaybookBullets(ctx, "camp-src-opaque", 10)
	if err != nil || len(srcBullets) != 1 {
		t.Fatalf("ListActivePlaybookBullets: %v len=%d", err, len(srcBullets))
	}
	srcID := srcBullets[0].ID

	trep, err := db.TransferPlaybookToCampaign(ctx, PlaybookTransferRequest{
		SourceScopes:     []string{"camp-src-opaque"},
		TargetCampaignID: "camp-dst",
		TargetArch:       "sm_89",
		TargetBottleneck: "tiling",
	})
	if err != nil || trep.Imported != 1 {
		t.Fatalf("TransferPlaybookToCampaign: rep=%+v err=%v", trep, err)
	}
	// Holdout by task name must exclude the transferred provisional bullet even though content does not name the task.
	heldCtx, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:    "camp-dst",
		ArchTag:       "sm_89",
		BottleneckTag: "tiling",
		HoldoutTask:   "gemm_task.py",
		MaxBytes:      2048,
	})
	if err != nil {
		t.Fatal(err)
	}
	if heldCtx.BulletsUsed != 0 {
		t.Fatalf("expected held-out provisional bullet excluded, got %+v:\n%s", heldCtx, heldCtx.Rendered)
	}
	// Evicting the source bullet ID must also exclude its provisional copy.
	evictCtx, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:            "camp-dst",
		ArchTag:               "sm_89",
		BottleneckTag:         "tiling",
		MaxBytes:              2048,
		ExcludedExperienceIDs: map[string]bool{srcID: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	if evictCtx.BulletsUsed != 0 {
		t.Fatalf("expected source-evicted provisional bullet excluded, got %+v", evictCtx)
	}

	// DA284: corrupt config_json in campaign_contracts must fail closed (return error) when HoldoutTask is set.
	if _, err := db.Raw().ExecContext(ctx, `UPDATE campaign_contracts SET config_json = '{bad-json' WHERE campaign_id = 'camp-src-opaque'`); err != nil {
		t.Fatal(err)
	}
	if _, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:    "camp-dst",
		ArchTag:       "sm_89",
		BottleneckTag: "tiling",
		HoldoutTask:   "gemm_task.py",
		MaxBytes:      2048,
	}); err == nil {
		t.Fatalf("expected AssembleActiveContext to fail on corrupt campaign_contracts config_json")
	}
}

func TestActiveContextShowsEqualBulletsOnce(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	const text = "On [gfx1100] tiling, 1D tiles were 8.0% slower"
	for _, scope := range []string{"c1", "global"} {
		if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{{Action: "add", Scope: scope, Section: "pitfall", Content: text, CampaignID: "c0"}}); err != nil {
			t.Fatal(err)
		}
	}
	res, err := db.AssembleActiveContext(ctx, ActiveContextRequest{CampaignID: "c1", ArchTag: "gfx1100", BottleneckTag: "tiling", MaxBytes: 2048})
	if err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(res.Rendered, text); n != 1 || len(res.BulletIDs) != 1 {
		t.Fatalf("shown %d times, IDs %v:\n%s", n, res.BulletIDs, res.Rendered)
	}
}
