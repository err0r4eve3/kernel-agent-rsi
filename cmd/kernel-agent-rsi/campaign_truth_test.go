package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
)

// The wall budget kills claude in the middle of its second request. Its log then holds only zero token
// counts, so the count has to come from the gateway.
func TestKilledClaudeSessionKeepsItsTokenCount(t *testing.T) {
	t.Parallel()
	calls := make(chan struct{}, 1)
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		select {
		case calls <- struct{}{}:
			_, _ = io.WriteString(w, "data: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":1000,\"cache_read_input_tokens\":2000,\"output_tokens\":500}}\n\n")
		default:
			_, _ = io.WriteString(w, "data: {\"type\":\"message_start\"}\n\n")
			_ = http.NewResponseController(w).Flush()
			<-r.Context().Done()
		}
	}))
	defer up.Close()

	f := newCampaignFixture(t)
	f.start("--max-wall-seconds", "15")
	f.write("claude", `#!/bin/sh
[ "$1" = --version ] && exit 0
echo '{"type":"assistant","message":{"usage":{"input_tokens":0,"output_tokens":0},"content":[{"type":"tool_use"}]}}'
curl -sN -d '{"model":"m","messages":[]}' "$ANTHROPIC_BASE_URL/v1/messages" >/dev/null
exec curl -sN -d '{"model":"m","messages":[]}' "$ANTHROPIC_BASE_URL/v1/messages" >/dev/null
`)
	cmd := f.command("campaign", "run", "--root", f.root, "--campaign", "c1", "--workspace", filepath.Join(f.dir, "ws"),
		"--agent", "claude", "--proxy-upstream", up.URL)
	cmd.Env = append(cmd.Env, "PATH="+f.dir+":"+os.Getenv("PATH"))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("campaign run: %v\n%s", err, out)
	}
	raw, err := os.ReadFile(filepath.Join(f.root, "c1", "sessions", "sessions.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var rec session.Record
	if err := json.Unmarshal([]byte(strings.SplitN(string(raw), "\n", 2)[0]), &rec); err != nil {
		t.Fatal(err)
	}
	led := datarsi.ParseUsageJSON(rec.Usage)
	if rec.UsageSource != datarsi.UsageSourceGateway || rec.Requests != 1 || rec.Interrupted != 1 || led.UncachedInputTokens != 1000 || led.CacheReadTokens != 2000 || led.OutputTokens != 500 {
		t.Fatalf("session record: %s", raw)
	}
	var rep search.CampaignAuditReport
	out, _ := f.command("campaign", "audit", "--root", f.root, "--campaign", "c1").Output()
	if err := json.Unmarshal(out, &rep); err != nil {
		t.Fatalf("audit: %v\n%s", err, out)
	}
	i := slices.IndexFunc(rep.Checks, func(c search.AuditCheck) bool { return c.Name == "session_token_parity" })
	if i < 0 || !rep.Checks[i].Passed || !strings.Contains(rep.Checks[i].Detail, "lower bound: 1 interrupted") {
		t.Fatalf("token check: %+v", rep.Checks)
	}
}

func TestCampaignNamesOrHidesCardsAboutItsOwnOperator(t *testing.T) {
	kbDir, err := filepath.Abs("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("KARSI_KB_DIR", kbDir)
	const card = "zoo-sparse-attention-dsa"
	for _, holdout := range []bool{false, true} {
		f := newCampaignFixture(t)
		cfg := `{"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false}`
		if holdout {
			cfg = strings.Replace(cfg, "{", `{"kb_holdout_same_task":true,`, 1)
		}
		var next search.CampaignNextView
		f.run(&next, "start", "--campaign", "c1", "--baseline", f.write("dsa_sparse_attention.c", kernelSource(100, "")), "--adapter-spec", f.spec, "--config", f.write("config.json", cfg))
		if slices.Contains(next.SameTaskKBCards, card) == holdout || holdout && strings.Contains(strings.Join(next.RecommendedKBCards, "\n"), card) {
			t.Fatalf("holdout=%v: same-task cards %v, recommended %v", holdout, next.SameTaskKBCards, next.RecommendedKBCards)
		}
		svc, err := newCampaignService(f.root, campaignJudge{})
		if err != nil {
			t.Fatal(err)
		}
		scope, err := svc.ActiveKBScope(t.Context(), "c1")
		if err != nil || (scope.HoldoutTask == "dsa_sparse_attention") != holdout {
			t.Fatalf("holdout=%v: scope %q err=%v", holdout, scope.HoldoutTask, err)
		}
		var rep search.CampaignReport
		f.run(&rep, "finish", "--abandon")
		if rep.KBHoldoutSameTask != holdout || slices.Contains(rep.SameTaskKBCards, card) == holdout {
			t.Fatalf("holdout=%v: report %+v", holdout, rep)
		}
	}
}

func TestHoldoutNeedsAnOperatorName(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	cfg := f.write("config.json", `{"kb_holdout_same_task":true,"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false}`)
	out, err := f.command("campaign", "start", "--root", f.root, "--campaign", "c1", "--baseline", f.write("k1.c", kernelSource(100, "")), "--adapter-spec", f.spec, "--config", cfg).CombinedOutput()
	if err == nil || !strings.Contains(string(out), "kb_holdout_same_task cannot tell") {
		t.Fatalf("err=%v out=%s", err, out)
	}
}

// A running session has no journal line yet, and some upstreams report its tokens only at the end.
func TestAuditDoesNotJudgeTheTokensOfARunningSession(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	sess := filepath.Join(f.root, "c1", "sessions")
	if err := os.MkdirAll(sess, 0o755); err != nil {
		t.Fatal(err)
	}
	active := filepath.Join(sess, "active-session.json")
	for path, body := range map[string]string{
		active:                         `{"session":1,"status":"running"}`,
		filepath.Join(sess, "001.log"): `{"type":"assistant","message":{"usage":{"input_tokens":0},"content":[{"type":"tool_use"}]}}`,
	} {
		if err := os.WriteFile(path, []byte(body+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, running := range []bool{true, false} {
		if !running {
			if err := os.Remove(active); err != nil {
				t.Fatal(err)
			}
		}
		var rep search.CampaignAuditReport
		out, _ := f.command("campaign", "audit", "--root", f.root, "--campaign", "c1").Output()
		if err := json.Unmarshal(out, &rep); err != nil {
			t.Fatalf("audit: %v\n%s", err, out)
		}
		i := slices.IndexFunc(rep.Checks, func(c search.AuditCheck) bool { return c.Name == "session_token_parity" })
		if i < 0 || rep.Checks[i].Passed != running || strings.HasPrefix(rep.Checks[i].Detail, "not final") != running {
			t.Fatalf("running=%v: %+v", running, rep.Checks)
		}
	}
}
