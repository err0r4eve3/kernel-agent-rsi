package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCampaignServiceTraceFormats(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-a", Name: "camp-a", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "camp-a", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	sessDir := filepath.Join(root, "camp-a", "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	_ = os.WriteFile(filepath.Join(sessDir, "gateway_audit.jsonl"), []byte(`{"timestamp":"2026-12-26T10:00:02Z","campaign_id":"camp-a","method":"POST","path":"/v1/chat/completions","status":200,"duration_ms":100}`+"\n"), 0o644)

	svc := &CampaignService{Root: root}
	for _, fmtName := range []string{"otlp", "chrome", "summary"} {
		bundle, raw, err := svc.Trace(ctx, "camp-a", fmtName)
		if err != nil {
			t.Fatalf("Trace(%s): %v", fmtName, err)
		}
		if bundle.Summary.GatewaySpans != 1 {
			t.Fatalf("expected 1 gateway span in %s, got %+v", fmtName, bundle.Summary)
		}
		var doc map[string]any
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatalf("invalid %s JSON: %v", fmtName, err)
		}
	}
}
