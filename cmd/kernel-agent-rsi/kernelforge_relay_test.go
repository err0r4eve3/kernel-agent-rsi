package main

import (
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
)

func TestMaybeRelayAgentHarnessAndPrefixLeadWriter(t *testing.T) {
	ready := map[string]bool{"claude": true, "codex": true}
	// Below threshold -> no relay.
	if ag, _, sw := session.MaybeRelayAgentHarness("claude", "claude-sonnet-4-6", "claude", "claude-sonnet-4-6", nil, 1, ready); sw || ag != "claude" {
		t.Fatalf("unexpected early relay: %s %v", ag, sw)
	}
	// 2 barren sessions -> switches to codex and drops incompatible claude-* model name.
	if ag, m, sw := session.MaybeRelayAgentHarness("claude", "claude-sonnet-4-6", "claude", "claude-sonnet-4-6", nil, 2, ready); !sw || ag != "codex" || m != "" {
		t.Fatalf("expected relay to codex with empty model, got ag=%s model=%q sw=%v", ag, m, sw)
	}
	// Relaying back to primary restores primary model.
	if ag, m, sw := session.MaybeRelayAgentHarness("claude", "claude-sonnet-4-6", "codex", "", nil, 2, ready); !sw || ag != "claude" || m != "claude-sonnet-4-6" {
		t.Fatalf("expected relay back to claude with restored model, got ag=%s model=%q sw=%v", ag, m, sw)
	}
	// Extra args bound to one CLI disable automatic relay.
	if _, _, sw := session.MaybeRelayAgentHarness("claude", "", "claude", "", []string{"--custom"}, 3, ready); sw {
		t.Fatalf("expected relay disabled when extra args are present")
	}
	// Non-OpenAI model name (e.g. glm-5.3) must be cleared when relaying claude -> codex.
	if ag, m, sw := session.MaybeRelayAgentHarness("claude", "glm-5.3", "claude", "glm-5.3", nil, 2, ready); !sw || ag != "codex" || m != "" {
		t.Fatalf("expected non-OpenAI model cleared on codex relay, got ag=%s model=%q sw=%v", ag, m, sw)
	}
	// Private endpoint isolation blocks cross-provider relay.
	t.Setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:4000")
	t.Setenv("OPENAI_BASE_URL", "")
	if session.CanCrossRelayEndpoints("claude") {
		t.Fatal("expected cross-provider relay blocked when only ANTHROPIC_BASE_URL is configured")
	}
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:4000")
	if !session.CanCrossRelayEndpoints("claude") {
		t.Fatal("expected cross-provider relay allowed when both base URLs are configured")
	}
	// Per-worker gateway route state and audit paths are isolated.
	l1 := &session.Launcher{Service: &search.CampaignService{Root: "/tmp/karsi"}, Campaign: "c1", WorkerID: 1}
	l2 := &session.Launcher{Service: &search.CampaignService{Root: "/tmp/karsi"}, Campaign: "c1", WorkerID: 2}
	if l1.GatewayRouteStatePath() == l2.GatewayRouteStatePath() || l1.GatewayAuditPath() == l2.GatewayAuditPath() {
		t.Fatalf("expected per-worker gateway state/audit paths, got %q/%q and %q/%q",
			l1.GatewayRouteStatePath(), l1.GatewayAuditPath(), l2.GatewayRouteStatePath(), l2.GatewayAuditPath())
	}

	// PrefixLeadWriter closes done channel once threshold bytes are written.
	f, err := os.Create(filepath.Join(t.TempDir(), "lead.log"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	done := make(chan struct{})
	var once sync.Once
	w := &session.PrefixLeadWriter{Dst: f, Once: &once, Done: done, Threshold: 16}
	_, _ = w.Write([]byte("short"))
	select {
	case <-done:
		t.Fatal("prefixLeadDone closed before threshold")
	default:
	}
	_, _ = w.Write([]byte("0123456789abcdef"))
	select {
	case <-done:
	default:
		t.Fatal("prefixLeadDone did not close after threshold")
	}
}
