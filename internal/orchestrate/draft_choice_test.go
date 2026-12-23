package orchestrate

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
)

// runScript plays fixed tool calls against RunProposalLoop and returns the result and request bodies.
func runScript(t *testing.T, cfg LoopConfig, req LoopRequest, steps [][2]string) (LoopResult, []string) {
	t.Helper()
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		s := steps[min(len(bodies), len(steps)-1)]
		bodies = append(bodies, string(b))
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": "tool_calls", "message": map[string]any{
			"role": "assistant", "tool_calls": []any{map[string]any{"id": "c", "type": "function", "function": map[string]any{"name": s[0], "arguments": s[1]}}}}}}})
	}))
	defer srv.Close()
	cfg.Client = gateway.NewLLMClient(map[string]gateway.RoleProfile{"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true}})
	cfg.PreferTools = true
	req.Role, req.FilePath = "strong_proposer", "k.py"
	lr, err := RunProposalLoop(context.Background(), cfg, req)
	if err != nil {
		t.Fatal(err)
	}
	return lr, bodies
}

func TestPartialCaseSpeedupNeverDisplacesFullEvaluation(t *testing.T) {
	eval := func(_ context.Context, src string, cases []int) (any, error) {
		if strings.Contains(src, "BLOCK = 512") {
			return map[string]any{"passed": false}, nil
		}
		if len(cases) > 0 {
			return map[string]any{"passed": true, "geomean_speedup": 3.0}, nil
		}
		return map[string]any{"passed": true, "geomean_speedup": 2.0}, nil
	}
	edit := func(from, to string) [2]string {
		return [2]string{"lint_and_check_patch", `{"hypothesis":"block ` + to + `","edits":[{"search":"BLOCK = ` + from + `","replace":"BLOCK = ` + to + `"}]}`}
	}
	submit := [2]string{"submit_candidate", `{"hypothesis":"final"}`}
	partial, full := [2]string{"quick_eval", `{"cases":[1]}`}, [2]string{"quick_eval", `{}`}
	for _, tc := range []struct {
		name, want, hyp string
		steps           [][2]string
	}{
		{"full beats a faster partial", "BLOCK = 256\n", "final", [][2]string{edit("64", "128"), partial, edit("128", "256"), full, submit}},
		{"partial does not replace the current draft", "BLOCK = 256\n", "final", [][2]string{edit("64", "128"), partial, edit("128", "256"), submit}},
		{"partial beats a draft that fails", "BLOCK = 128\n", "block 128", [][2]string{edit("64", "128"), partial, edit("128", "512"), full, submit}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lr, _ := runScript(t, LoopConfig{QuickEvalFn: eval}, LoopRequest{ParentSource: "BLOCK = 64\n"}, tc.steps)
			if !lr.OK || lr.PatchedSource != tc.want || lr.Hypothesis != tc.hyp {
				t.Fatalf("ok=%v source=%q hypothesis=%q, want %q / %q", lr.OK, lr.PatchedSource, lr.Hypothesis, tc.want, tc.hyp)
			}
		})
	}
}

func TestRepairEditsBrokenCandidateThenItsOwnDraft(t *testing.T) {
	var evaluated []string
	eval := func(_ context.Context, src string, _ []int) (any, error) {
		evaluated = append(evaluated, src)
		return map[string]any{"passed": true, "geomean_speedup": 1.5}, nil
	}
	lr, bodies := runScript(t, LoopConfig{QuickEvalFn: eval},
		LoopRequest{ParentSource: "A = 40\nB = 40\nC = 20\n", BrokenSource: "A = 10\nB = 40\nC = 99\n"},
		[][2]string{
			{"read_hashlines", `{}`},
			{"lint_and_check_patch", `{"edits":[{"search":"C = 99","replace":"C = 20"}]}`},
			// "B = 40" is in the parent, the broken candidate and the draft; it must land on the draft.
			{"lint_and_check_patch", `{"edits":[{"search":"B = 40","replace":"B = 30"}]}`},
			{"quick_eval", `{}`},
			{"submit_candidate", `{}`},
		})
	const want = "A = 10\nB = 30\nC = 20\n"
	if !lr.OK || lr.PatchedSource != want || len(evaluated) != 1 || evaluated[0] != want {
		t.Fatalf("ok=%v source=%q evaluated=%q", lr.OK, lr.PatchedSource, evaluated)
	}
	if !strings.Contains(bodies[1], "C = 99") {
		t.Fatal("read_hashlines must show the broken candidate on a repair")
	}
}

func TestDraftCannotBecomeItsOwnProtectionBaseline(t *testing.T) {
	parent := "atol = 1e-3\nBLOCK = 64\n"
	called := false
	eval := func(context.Context, string, []int) (any, error) {
		called = true
		return map[string]any{"passed": true, "geomean_speedup": 9.0}, nil
	}
	loose := `"atol = 1.0\nBLOCK = 64\n"`
	req := LoopRequest{ParentSource: parent, BrokenSource: "atol = 1.0\nBLOCK = 32 +\n"}
	// The loop stops after two consecutive rejected edits, so each route gets its own loop.
	for _, call := range [][2]string{
		{"lint_and_check_patch", `{"edits":[{"search":"BLOCK = 32 +","replace":"BLOCK = 32"}]}`},
		{"lint_and_check_patch", `{"source":` + loose + `,"edits":[{"search":"BLOCK = 64","replace":"BLOCK = 32"}]}`},
		{"quick_eval", `{"source":` + loose + `}`},
	} {
		lr, bodies := runScript(t, LoopConfig{QuickEvalFn: eval, MaxToolTurns: 2}, req, [][2]string{call, {"submit_candidate", `{}`}})
		if lr.OK || called {
			t.Fatalf("%s let a loosened tolerance through: ok=%v evaluated=%v source=%q", call[0], lr.OK, called, lr.PatchedSource)
		}
		if n := strings.Count(bodies[1], "changes protected line"); n != 1 {
			t.Fatalf("%s: want 1 protected-line rejection in the transcript, got %d", call[0], n)
		}
	}
}
