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
		Signature: "s", Text: "loader reads " + secretPath, Evidence: "host 10.1.2.3 refused"}); err != nil {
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
	for _, k := range []string{"id", "ts", "kind", "text", "evidence", "cwd", "session", "status"} {
		if _, ok := line[k]; !ok {
			t.Errorf("field %s is missing: %s", k, b)
		}
	}
}
