package store

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func openTestDB(t *testing.T) *DB {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "karsi.sqlite")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open(%q): %v", dbPath, err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestOpenSchemaStrictAndFK(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)

	var mode string
	if err := db.Raw().QueryRowContext(ctx, "PRAGMA journal_mode;").Scan(&mode); err != nil {
		t.Fatalf("query journal_mode: %v", err)
	}
	if !strings.EqualFold(mode, "wal") {
		t.Fatalf("expected WAL journal_mode, got %q", mode)
	}

	var uv int
	if err := db.Raw().QueryRowContext(ctx, "PRAGMA user_version;").Scan(&uv); err != nil {
		t.Fatalf("query user_version: %v", err)
	}
	if uv != SchemaVersion {
		t.Fatalf("expected user_version=%d, got %d", SchemaVersion, uv)
	}

	// STRICT must reject a text value in an INTEGER column.
	if _, err := db.Raw().ExecContext(ctx, `
		INSERT INTO firefly_pool (study_id, fly_id, perturbation, generation, objective, feasible, dna_json, updated_at)
		VALUES ('s1', 'not-an-int', 0.1, 0, 1.0, 1, '{}', '2026-12-22T00:00:00Z')`); err == nil {
		t.Fatal("expected STRICT table to reject non-integer fly_id")
	}

	// foreign_keys=ON must reject a dangling campaign_id in search_nodes.
	err := db.UpsertSearchNode(ctx, SearchNodeRecord{
		CampaignID: "missing-campaign",
		NodeID:     "n1",
		Valid:      true,
	})
	if err == nil {
		t.Fatal("expected foreign key violation for missing campaign_id")
	}
}

func TestSearchNodesRoundTrip(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)
	if err := db.EnsureCampaign(ctx, "camp-1", "MLA Decode"); err != nil {
		t.Fatalf("EnsureCampaign: %v", err)
	}

	nodes := []SearchNodeRecord{
		{CampaignID: "camp-1", NodeID: "root", IslandID: 0, Family: "baseline", SpeedupPct: 0.0, Valid: true, CodeLen: 100, Seq: 0},
		{CampaignID: "camp-1", NodeID: "n1", ParentID: "root", IslandID: 0, ClusterSig: "10", Family: "vec4", SpeedupPct: 12.5, Valid: true, CodeLen: 120, Seq: 1},
		{CampaignID: "camp-1", NodeID: "n2", ParentID: "n1", IslandID: 0, ClusterSig: "10", Family: "regressed", SpeedupPct: 99.0, Valid: true, Regressed: true, CodeLen: 80, Seq: 2},
		{CampaignID: "camp-1", NodeID: "n3", ParentID: "n1", IslandID: 1, ClusterSig: "15", Family: "invalid", SpeedupPct: 120.0, Valid: false, CodeLen: 60, Seq: 3},
		{CampaignID: "camp-1", NodeID: "n4", ParentID: "n1", IslandID: 1, ClusterSig: "15", Family: "splitkv", SpeedupPct: 18.0, Valid: true, CodeLen: 140, Seq: 4},
	}
	for _, n := range nodes {
		if err := db.UpsertSearchNode(ctx, n); err != nil {
			t.Fatalf("UpsertSearchNode(%s): %v", n.NodeID, err)
		}
	}

	list, err := db.ListSearchNodes(ctx, "camp-1")
	if err != nil {
		t.Fatalf("ListSearchNodes: %v", err)
	}
	if len(list) != len(nodes) || list[0].NodeID != "root" || list[4].NodeID != "n4" {
		t.Fatalf("unexpected list order: len=%d", len(list))
	}
	got := list[4]
	if got.Family != "splitkv" || got.SpeedupPct != 18.0 || !got.Valid || got.Regressed {
		t.Fatalf("unexpected node n4: %+v", got)
	}
}

func TestFireflyPoolPersistence(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)

	pool := []FireflyRecord{
		{StudyID: "tune-1", FlyID: 1, Perturbation: 0.1, Generation: 2, Objective: 14.2, Feasible: true, DNAJSON: `{"BLOCK_M":64}`},
		{StudyID: "tune-1", FlyID: 2, Perturbation: 0.05, Generation: 0, Objective: -1.0, Feasible: false, DNAJSON: `{"BLOCK_M":256}`},
	}
	if err := db.SaveFireflyPool(ctx, "tune-1", pool); err != nil {
		t.Fatalf("SaveFireflyPool: %v", err)
	}
	loaded, err := db.LoadFireflyPool(ctx, "tune-1")
	if err != nil {
		t.Fatalf("LoadFireflyPool: %v", err)
	}
	if len(loaded) != 2 || loaded[0].FlyID != 1 || !loaded[0].Feasible || loaded[1].Feasible {
		t.Fatalf("unexpected firefly pool: %+v", loaded)
	}
}

func TestSealedManifestTamperDetection(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)
	if err := db.EnsureCampaign(ctx, "camp-seal", "Seal Test"); err != nil {
		t.Fatalf("EnsureCampaign: %v", err)
	}

	root := t.TempDir()
	p1 := filepath.Join(root, "scripts", "bench.sh")
	p2 := filepath.Join(root, "protocol.json")
	if err := os.MkdirAll(filepath.Dir(p1), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p1, []byte("#!/bin/sh\necho ok\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, []byte(`{"min_replicates":3}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := db.RecordSealedManifest(ctx, "camp-seal", root, []string{"scripts/bench.sh", "protocol.json"}); err != nil {
		t.Fatalf("RecordSealedManifest: %v", err)
	}
	if mismatches, err := db.VerifySealedManifests(ctx, "camp-seal", root); err != nil || len(mismatches) != 0 {
		t.Fatalf("expected clean verification, got mismatches=%v err=%v", mismatches, err)
	}

	// Tamper with one sealed script.
	if err := os.WriteFile(p1, []byte("#!/bin/sh\necho hacked\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	mismatches, err := db.VerifySealedManifests(ctx, "camp-seal", root)
	if err == nil || len(mismatches) != 1 || !strings.Contains(mismatches[0], "scripts/bench.sh") {
		t.Fatalf("expected tamper detected on scripts/bench.sh, got mismatches=%v err=%v", mismatches, err)
	}
}

func TestExperienceFTS5Recall(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)

	entries := []ExperienceEntry{
		{ID: "e1", TaskID: "t1", Title: "Split-KV swizzle fix", Summary: "Reduced shared memory bank conflicts via XOR swizzle", Why: "ncu reported bank conflicts", Tags: "smem swizzle mla"},
		{ID: "e2", TaskID: "t2", Title: "Vectorized float4 loads", Summary: "Aligned 16B global loads doubled decode bandwidth", Why: "memory bound", Tags: "vec4 coalescing"},
		{ID: "e3", TaskID: "t3", Title: "Register spill guard", Summary: "Capped num_warps to eliminate local memory spill", Why: "ptxas spill", Tags: "occupancy spill"},
	}
	for _, e := range entries {
		if err := db.PutExperience(ctx, e); err != nil {
			t.Fatalf("PutExperience(%s): %v", e.ID, err)
		}
	}

	hits, err := db.SearchExperience(ctx, "swizzle", 5)
	if err != nil {
		t.Fatalf("SearchExperience: %v", err)
	}
	if len(hits) != 1 || hits[0].ID != "e1" {
		t.Fatalf("expected hit e1, got %+v", hits)
	}

	hits2, err := db.SearchExperience(ctx, "bandwidth", 5)
	if err != nil || len(hits2) != 1 || hits2[0].ID != "e2" {
		t.Fatalf("expected hit e2, got %+v err=%v", hits2, err)
	}
}

func TestConcurrentWithTx(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)
	if err := db.EnsureCampaign(ctx, "camp-race", "Concurrency"); err != nil {
		t.Fatalf("EnsureCampaign: %v", err)
	}

	const workers = 12
	const perWorker = 10
	var wg sync.WaitGroup
	errCh := make(chan error, workers*perWorker)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				err := db.UpsertSearchNode(ctx, SearchNodeRecord{
					CampaignID: "camp-race",
					NodeID:     fmt.Sprintf("w%d-n%d", wid, i),
					IslandID:   wid % 4,
					SpeedupPct: float64(wid*perWorker + i),
					Valid:      true,
					Seq:        wid*perWorker + i,
				})
				if err != nil {
					errCh <- err
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent write error: %v", err)
	}

	list, err := db.ListSearchNodes(ctx, "camp-race")
	if err != nil {
		t.Fatalf("ListSearchNodes: %v", err)
	}
	if len(list) != workers*perWorker {
		t.Fatalf("expected %d nodes, got %d", workers*perWorker, len(list))
	}
}

func TestUnifiedPathsRedactAndExperienceActiveContext(t *testing.T) {
	t.Setenv("KARSI_ROOT", "")
	t.Setenv("KARSI_CAMPAIGN_ROOT", "")
	if got := DefaultRoot(); got != ".karsi" {
		t.Fatalf("DefaultRoot() = %q, want .karsi", got)
	}
	if got := CampaignsDBPath("/tmp/ws/.karsi"); got != "/tmp/ws/.karsi/campaigns.db" {
		t.Fatalf("CampaignsDBPath = %q", got)
	}
	red := Redact("token=sk-1234567890abcdef host=node1.internal project=secretproj", []string{"secretproj"})
	if strings.Contains(red, "sk-1234567890") || strings.Contains(red, "node1.internal") || strings.Contains(red, "secretproj") {
		t.Fatalf("Redact leaked sensitive tokens: %q", red)
	}
	for _, keep := range []string{"token=", "host=", "project="} {
		if !strings.Contains(red, keep) {
			t.Fatalf("Redact dropped non-sensitive context %q: %q", keep, red)
		}
	}

	ctx := context.Background()
	db := openTestDB(t)
	if err := db.PutExperience(ctx, ExperienceEntry{
		ID:      "exp-sm80-mla",
		TaskID:  "mla_decode",
		Title:   "Split-KV LSE Reduction",
		Summary: "Keep fp32 log-sum-exp accumulators across split-KV tiles on sm_80",
		Tags:    "sm_80 bandwidth mla",
	}); err != nil {
		t.Fatalf("PutExperience: %v", err)
	}
	actx, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:    "c-mla",
		ArchTag:       "sm_80",
		BottleneckTag: "bandwidth",
		MaxBytes:      2048,
	})
	if err != nil {
		t.Fatalf("AssembleActiveContext: %v", err)
	}
	if !strings.Contains(actx.Rendered, "[EXPERIENCE exp:exp-sm80-mla]") {
		t.Fatalf("expected experience_entries surfaced in AssembleActiveContext, got:\n%s", actx.Rendered)
	}
}

func TestOpenRejectsNewerSchemaVersionAndRedactQuotedFlags(t *testing.T) {
	t.Parallel()
	// DA268: refuse to open/downgrade a DB with user_version > SchemaVersion.
	dbPath := filepath.Join(t.TempDir(), "newer.sqlite")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := db.Raw().Exec(fmt.Sprintf("PRAGMA user_version = %d;", SchemaVersion+3)); err != nil {
		t.Fatalf("set user_version: %v", err)
	}
	_ = db.Close()

	if _, err := Open(dbPath); err == nil {
		t.Fatalf("expected Open to refuse DB with user_version > %d", SchemaVersion)
	}
	ro, err := OpenReadOnly(dbPath)
	if err != nil {
		t.Fatalf("OpenReadOnly: %v", err)
	}
	defer ro.Close()
	var uv int
	if err := ro.Raw().QueryRow("PRAGMA user_version;").Scan(&uv); err != nil {
		t.Fatalf("query user_version: %v", err)
	}
	if uv != SchemaVersion+3 {
		t.Fatalf("expected user_version preserved as %d, got %d", SchemaVersion+3, uv)
	}

	// DA298: space-separated quoted multi-word secrets must be fully masked.
	cmd := `--password "my secret phrase" --api-key 'tok two three' --ok 1`
	red := Redact(cmd, nil)
	for _, leak := range []string{"my", "secret", "phrase", "tok", "two", "three"} {
		if strings.Contains(red, leak) {
			t.Fatalf("DA298 leaked quoted secret word %q in %q", leak, red)
		}
	}
	if !strings.Contains(red, "--ok 1") {
		t.Fatalf("expected non-secret flags preserved, got %q", red)
	}
}
