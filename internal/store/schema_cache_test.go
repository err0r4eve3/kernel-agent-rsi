package store

import (
	"context"
	"path/filepath"
	"testing"
)

func TestEnsureSchemaAtOpenFastReopenAndIndexPresence(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "campaigns.db")

	db1, err := Open(dbPath)
	if err != nil {
		t.Fatalf("first Open: %v", err)
	}
	if err := db1.CreateCampaign(ctx, Campaign{ID: "c1", Name: "c1", State: "active"}); err != nil {
		t.Fatalf("CreateCampaign: %v", err)
	}
	var idxCnt int
	if err := db1.Raw().QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_campaign_submissions_sha'`).Scan(&idxCnt); err != nil {
		t.Fatalf("query sqlite_master: %v", err)
	}
	if idxCnt != 1 {
		t.Fatalf("expected idx_campaign_submissions_sha to exist, got %d", idxCnt)
	}
	if err := db1.Close(); err != nil {
		t.Fatalf("Close db1: %v", err)
	}

	// Clear in-process cache to exercise cold-process v17 fast path as well as warm-process reopen.
	abs, _ := filepath.Abs(dbPath)
	ensuredSchemaPaths.Delete(abs)

	for i := range 3 {
		dbN, err := Open(dbPath)
		if err != nil {
			t.Fatalf("reopen #%d: %v", i, err)
		}
		subs, err := dbN.ListSubmissions(ctx, "c1", "")
		if err != nil || len(subs) != 0 {
			t.Fatalf("ListSubmissions reopen #%d: len=%d err=%v", i, len(subs), err)
		}
		if err := dbN.Close(); err != nil {
			t.Fatalf("close #%d: %v", i, err)
		}
	}
}
