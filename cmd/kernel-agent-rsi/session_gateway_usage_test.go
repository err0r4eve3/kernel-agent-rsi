package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
)

// One damaged line in the gateway log must not make the session look free.
func TestSessionCountsGatewayTokensDespiteADamagedLogLine(t *testing.T) {
	root := t.TempDir()
	l := &session.Launcher{Agent: "custom", Campaign: "c1", Workspace: t.TempDir(), Service: &search.CampaignService{Root: root}}
	audit := l.GatewayAuditPath()
	if err := os.MkdirAll(filepath.Dir(audit), 0o755); err != nil {
		t.Fatal(err)
	}
	event := func(tokens string) string {
		return `{"method":"POST","path":"/v1/messages","allowed":true,"status":200,"usage":{"input_tokens":` + tokens + `,"output_tokens":5}}`
	}
	if err := os.WriteFile(audit, []byte(event("100")+"\n{\"campaign_id\":\"cut\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	rec := &session.Record{Session: 2, Log: filepath.Join(root, "s.log")}
	script := `printf '%s\n' "$1" >> "$2"`
	if err := l.SessionWithExtraEnv(context.Background(), []string{"sh", "-c", script, "agent", event("70"), audit}, time.Minute, rec, nil); err != nil {
		t.Fatal(err)
	}
	if rec.Requests != 1 || rec.UsageSource != datarsi.UsageSourceGateway || datarsi.ParseUsageJSON(rec.Usage).UncachedInputTokens != 70 {
		t.Fatalf("requests=%d source=%q usage=%s, want only this session's request with 70 input tokens", rec.Requests, rec.UsageSource, rec.Usage)
	}
}
