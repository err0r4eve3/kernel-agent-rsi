package mcp

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// A result that JSON cannot hold reached the agent as an empty success.
func TestToolResultThatCannotBeEncodedIsAnError(t *testing.T) {
	t.Parallel()
	res := wrapToolResultWithHints(map[string]any{"speedup": math.NaN()}, false, nil)
	text := res["content"].([]map[string]any)[0]["text"].(string)
	if res["isError"] != true || !strings.Contains(text, "NaN") {
		t.Fatalf("isError=%v text=%q, want an error that names NaN", res["isError"], text)
	}
}

type noCampaignOps struct{ tools.CampaignOps }

func (noCampaignOps) ActiveScope(context.Context, string) (tools.CampaignScope, error) {
	return tools.CampaignScope{}, tools.ErrNoCampaign
}

func TestScopeReportsDamagedVerifierRules(t *testing.T) {
	root := t.TempDir()
	t.Setenv("KARSI_ROOT", root)
	path := store.VerifierRulesPathInDir(store.RSIDir(store.DefaultRoot()))
	if !strings.HasPrefix(path, root) {
		t.Fatalf("the rules path %s is outside the test root", path)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`[{"id":`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := (&Server{Campaigns: noCampaignOps{}}).scope(""); err == nil {
		t.Fatal("the tools go on without the rules that they cannot read")
	}
}
