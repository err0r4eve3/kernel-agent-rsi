package mcp

import (
	"context"
	"errors"
	"io"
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

type brokenPipe struct{ writes int }

func (p *brokenPipe) Write([]byte) (int, error) {
	p.writes++
	return 0, io.ErrClosedPipe
}

// A client that is gone reads no answer, so the server must not go on with the next request.
func TestServeStopsWhenItsAnswerCannotBeWritten(t *testing.T) {
	t.Parallel()
	for name, bad := range map[string]string{"parse error": "{", "oversize request": strings.Repeat("x", 17<<20)} {
		var pipe brokenPipe
		err := (&Server{}).Serve(strings.NewReader(bad+"\n"+bad+"\n"), &pipe)
		if !errors.Is(err, io.ErrClosedPipe) || pipe.writes != 1 {
			t.Errorf("%s: err = %v after %d writes, want the write error after 1", name, err, pipe.writes)
		}
	}
}
