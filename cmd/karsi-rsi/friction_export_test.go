package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestFrictionExportMasksAndKeepsTheLogFormat(t *testing.T) {
	dir := t.TempDir()
	p, out := filepath.Join(dir, "campaigns.db"), filepath.Join(dir, "friction.jsonl")
	db, err := store.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	secretPath := "/" + "home/someone/projectx/k.cu"
	if _, _, err := db.RecordFriction(context.Background(), store.Friction{CampaignID: "projectx-1", Source: store.FrictionAgent, Kind: "other",
		RawKind: "custom_bug", PatternKey: "eval.slow-loader",
		Signature: "s", Text: "loader reads " + secretPath, Evidence: "host 10.1.2.3 refused",
		WhatITried: "submit " + secretPath, Workaround: "copied without projectx"}); err != nil {
		t.Fatal(err)
	}
	db.Close()
	if err := run([]string{"friction-export", "--db", p, "--mask", "projectx", "--out", out}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	for _, leak := range []string{"someone", "projectx", "10.1.2.3"} {
		if strings.Contains(string(b), leak) {
			t.Errorf("export leaks %q: %s", leak, b)
		}
	}
	var line map[string]any
	if err := json.Unmarshal(b, &line); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"id", "ts", "pattern_key", "kind", "raw_kind", "text", "evidence", "what_i_tried", "workaround", "cwd", "session", "status", "recurrence_count", "tier_status", "target_altitude"} {
		if _, ok := line[k]; !ok {
			t.Errorf("field %s is missing: %s", k, b)
		}
	}
}

func TestAuditTrajectoryRunsEfficiencyGateOnRecurringFrictions(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, cid := range []string{"c1", "c2"} {
		if _, _, err := db.RecordFriction(ctx, store.Friction{
			CampaignID: cid, Source: store.FrictionEngine, Kind: "wasted-effort",
			Signature: "slow-failure:incorrect", Text: "INCORRECT after 18s",
		}); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()

	basePath := filepath.Join(dir, "base.json")
	cavemanPath := filepath.Join(dir, "caveman.json")
	goodPath := filepath.Join(dir, "good.json")
	_ = os.WriteFile(basePath, []byte(`{"0":{"score":1,"input_tokens":800,"output_tokens":200,"calls":2}}`), 0o644)
	_ = os.WriteFile(cavemanPath, []byte(`{"0":{"score":1,"input_tokens":1100,"output_tokens":150,"calls":5}}`), 0o644)
	_ = os.WriteFile(goodPath, []byte(`{"0":{"score":1,"input_tokens":750,"output_tokens":180,"calls":2}}`), 0o644)

	outJSON := filepath.Join(dir, "audit.json")
	if err := run([]string{"audit-trajectory", "--db", dbPath, "--baseline-metrics", basePath, "--candidate-metrics", cavemanPath, "--out", outJSON}); err == nil || !strings.Contains(err.Error(), "caveman_paradox") {
		t.Fatalf("expected audit-trajectory to reject Caveman Paradox candidate, got err=%v", err)
	}
	if err := run([]string{"audit-trajectory", "--db", dbPath, "--baseline-metrics", basePath, "--candidate-metrics", goodPath, "--out", outJSON}); err != nil {
		t.Fatalf("expected clean candidate to pass audit-trajectory EfficiencyGate, got %v", err)
	}
}
