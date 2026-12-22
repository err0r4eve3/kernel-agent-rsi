package search

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type capturedLLMRequest struct {
	Model    string
	Messages []ChatMessage
}

func (r capturedLLMRequest) text() string {
	var sb strings.Builder
	for _, m := range r.Messages {
		sb.WriteString(m.Content + "\n")
	}
	return sb.String()
}

func (r capturedLLMRequest) last() string { return r.Messages[len(r.Messages)-1].Content }

// Every mode must put the current parent and the measured feedback into the bytes sent to the LLM.
// Regression: PrefixSession replaced the Brief, so profiles ran but never reached the model, and
// sequential, shared-session, and planner turns named a parent whose source was never shown.
func TestFeedbackAndParentReachModelInEveryMode(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)

	for _, mode := range []string{"sequential", "sequential-nosession", "pipelined", "plan-shared", "plan-split", "plan-prefetch"} {
		t.Run(mode, func(t *testing.T) {
			tmp := t.TempDir()
			ctrl := filepath.Join(tmp, "ctrl.txt")
			// Large enough that a whole-file diff would exceed the parent diff cap.
			src := "ctrl kernel\n" + strings.Repeat("filler line of kernel code\n", 80) + "LAT 100\n"
			if err := os.WriteFile(ctrl, []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
			spec := adapter.CmdAdapterSpec{
				CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
				BenchCmd:   []string{"/bin/sh", "-c", "L=$(awk '/LAT/{print $2}' \"$1\"); printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $L $L $L $L", "sh", "{source}"},
			}
			sb, _ := json.Marshal(spec)
			specPath := filepath.Join(tmp, "spec.json")
			_ = os.WriteFile(specPath, sb, 0o644)

			var mu sync.Mutex
			var reqs []capturedLLMRequest
			lat := 100
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var q capturedLLMRequest
				_ = json.NewDecoder(r.Body).Decode(&q)
				mu.Lock()
				defer mu.Unlock()
				reqs = append(reqs, q)
				content := `{"goal":"g","steps":[{"step_id":"s1","family":"f","instruction":"lower LAT"},{"step_id":"s2","family":"f","instruction":"lower LAT again"}]}`
				if !strings.Contains(q.last(), "Plan it") {
					content = fmt.Sprintf(`{"hypothesis":"h","family":"f","edits":[{"search":"LAT %d","replace":"LAT %d"}]}`, lat, lat-10)
					lat -= 10
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": content}, "finish_reason": "stop"}}})
			}))
			defer srv.Close()
			llm := func(model string) *OpenAICompatProposer {
				return &OpenAICompatProposer{BaseURL: srv.URL, Model: model, AllowNoAPIKey: true}
			}
			cfg := OptimizeConfig{
				ControlPath: ctrl, Cases: []int{6}, Strategy: StrategyHillClimb, Budget: 4, MaxRepairAttempts: 1,
				Proposer: llm("executor"), Verifier: c,
				Adapter:   &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}},
				OutputDir: filepath.Join(tmp, "opt"), SkipT0: true, PairedProcs: 4, PairedSamples: 4,
				TimingMode: "warm", DisableEarlyStop: true, SkipChampionConfirm: true,
				ProfileCmd: []string{"/bin/sh", "-c", "echo PROFILE-OF $(basename \"$1\")", "sh", "{source}"},
			}
			switch mode {
			case "sequential-nosession":
				off := false
				cfg.EnablePrefixSession = &off
			case "pipelined":
				cfg.PrefetchDepth = 1
			case "plan-shared":
				cfg.Planner = llm("executor")
			case "plan-split":
				cfg.Planner = llm("planner")
			case "plan-prefetch":
				cfg.Planner = llm("planner")
				cfg.PrefetchDepth = 1
				cfg.ReplanOnGainPct = 90
			}
			if _, err := RunOptimize(context.Background(), cfg); err != nil {
				t.Fatal(err)
			}

			switched := map[string]int{}
			for i, q := range reqs {
				if !strings.Contains(q.last(), "parent=it") && !strings.Contains(q.last(), "parent: `it") {
					continue
				}
				switched[q.Model]++
				all := q.text()
				if !strings.Contains(all, "+LAT ") && !strings.Contains(all, "## Parent Source") {
					t.Errorf("req %d (%s) names a new parent without its source:\n%s", i, q.Model, q.last())
				}
				if !strings.Contains(all, "profile: PROFILE-OF it") || !strings.Contains(all, "case 6 GAIN") {
					t.Errorf("req %d (%s) lacks the candidate profile or per-case verdict:\n%s", i, q.Model, q.last())
				}
			}
			if switched["executor"] == 0 {
				t.Fatalf("no executor turn after a parent switch; test proves nothing")
			}
			if (mode == "plan-split" || mode == "plan-prefetch") && switched["planner"] == 0 {
				t.Fatalf("no planner turn after a parent switch; test proves nothing")
			}
		})
	}
}

func TestPreparedTurnResendsUntilCommitted(t *testing.T) {
	root := "a\nLAT 100\nb\n"
	s := NewPrefixSession("sys", root, 0, 3)
	var log feedbackLog
	log.push(feedbackResult, "it00-r0 (GAIN): total -10%")
	in := DeltaInput{Iteration: 1, ParentID: "it00-r0"}
	parent := "a\nLAT 90\nb\n"
	fresh := func(when string, want bool) *PreparedTurn {
		t.Helper()
		p := s.Prepare(in, parent, log.snapshot())
		if got := strings.Contains(p.Delta, "+LAT 90") && strings.Contains(p.Delta, "result: it00-r0"); got != want {
			t.Fatalf("%s: sync+feedback present=%v, want %v:\n%s", when, got, want, p.Delta)
		}
		return p
	}
	fresh("first attempt (call fails, never committed)", true)
	s.CommitPrepared(fresh("retry", true), "{}")
	s.CommitPrepared(fresh("already seen", false), "{}")

	// A repair carries only its own diagnostics and must leave unseen feedback for the next turn.
	log.push(feedbackFailure, "compile: boom")
	rep := in
	rep.RepairAttempt = 1
	s.CommitPrepared(s.Prepare(rep, parent, log.snapshot()), "{}")
	next := s.Prepare(in, parent, log.snapshot())
	if !strings.Contains(next.Delta, "failed: compile: boom") {
		t.Fatalf("repair swallowed feedback:\n%s", next.Delta)
	}
	s.CommitPrepared(next, "{}")
	if s.Compactions() != 1 {
		t.Fatalf("expected one compaction, got %d", s.Compactions())
	}
	fresh("after compaction dropped the history", true)

	back := s.Prepare(DeltaInput{Iteration: 9, ParentID: "root"}, root, nil)
	if !strings.Contains(back.Delta, "Baseline Source above, unchanged") {
		t.Fatalf("return to root must be explicit:\n%s", back.Delta)
	}
}

func TestParentSyncIsExactAndAnchorsApply(t *testing.T) {
	var lines []string
	for i := 0; i < 200; i++ {
		lines = append(lines, fmt.Sprintf("stmt_%03d();", i))
	}
	root := strings.Join(lines, "\n")
	edited := strings.Replace(root, "stmt_100();", "fast_100();", 1)
	inserted := strings.Replace(root, "stmt_100();", "stmt_100();\nextra();", 1)
	rewritten := strings.ReplaceAll(root, "stmt_", "vector_")

	for name, tc := range map[string]struct {
		parent, line string
		full         bool
	}{
		"same line count uses diff":     {edited, "fast_100();", false},
		"shifted lines send all":        {inserted, "stmt_150();", true},
		"large rewrite is never sliced": {rewritten, "vector_199();", true},
	} {
		s := NewPrefixSessionWithOptions("sys", root, 0, 8, true)
		sync := s.Prepare(DeltaInput{Iteration: 1, ParentID: "p"}, tc.parent, nil).Delta
		if strings.Contains(sync, "truncated") || strings.Contains(sync, "stmt_150();") != (name == "shifted lines send all") {
			t.Fatalf("%s: wrong sync payload:\n%s", name, sync)
		}
		if tc.full != strings.Contains(sync, "replaces the Baseline Source") {
			t.Fatalf("%s: full=%v not honoured:\n%s", name, tc.full, sync)
		}
		var ln int
		var hash string
		for _, row := range strings.Split(sync, "\n") {
			if anchor, text, ok := strings.Cut(row, "| "); ok && text == tc.line {
				ln, hash, _ = patch.ParseHashlineAnchor(anchor)
			}
		}
		out, err := patch.ApplyHashlineEdits(tc.parent, []patch.HashlineOp{{Op: "replace", StartLine: ln, StartHash: hash, Content: "done();"}})
		if err != nil || !strings.Contains(out, "done();") {
			t.Fatalf("%s: anchor shown to the model does not apply to the parent: %v", name, err)
		}
	}
}
