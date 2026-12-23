package orchestrate

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestInteractiveGPUToolLoopMultiTurn(t *testing.T) {
	var call atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := call.Add(1)
		w.Header().Set("Content-Type", "application/json")
		var toolName, argsJSON string
		switch n {
		case 1:
			toolName = "lint_and_check_patch"
			argsJSON = `{"hypothesis":"use BLOCK=256","family":"tiling","edits":[{"search":"BLOCK = 64","replace":"BLOCK = 256"}]}`
		case 2:
			toolName = "quick_eval"
			argsJSON = `{}`
		case 3:
			toolName = "profile_kernel"
			argsJSON = `{}`
		default:
			toolName = "submit_candidate"
			argsJSON = `{"hypothesis":"BLOCK=256 faster","family":"tiling"}`
		}
		resp := map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []any{map[string]any{
						"id":   "call_" + string(rune('0'+n)),
						"type": "function",
						"function": map[string]any{
							"name":      toolName,
							"arguments": argsJSON,
						},
					}},
				},
			}},
			"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {
			Name: "strong_proposer", BaseURL: srv.URL, Model: "test-model", AllowNoAPIKey: true,
		},
	})
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	evalCalled := 0
	profCalled := 0
	lr, err := RunProposalLoop(context.Background(), LoopConfig{
		Client:       cl,
		Verifier:     v,
		MaxToolTurns: 8,
		PreferTools:  true,
		QuickEvalFn: func(_ context.Context, src string, _ []int) (any, error) {
			evalCalled++
			if !strings.Contains(src, "BLOCK = 256") {
				t.Errorf("expected quick_eval to receive patched draft, got: %s", src)
			}
			return map[string]any{"passed": true, "geomean_speedup": 2.4}, nil
		},
		ProfileKernelFn: func(_ context.Context, src string, _ []int, _ string) (any, error) {
			profCalled++
			return map[string]any{"profile": "500 GB/s warps=4"}, nil
		},
	}, LoopRequest{
		Role:         "strong_proposer",
		FilePath:     "kernel.py",
		ParentSource: "def f():\n    BLOCK = 64\n    return BLOCK\n",
	})
	if err != nil {
		t.Fatalf("RunProposalLoop failed: %v", err)
	}
	if !lr.OK {
		t.Fatalf("expected OK=true, got failure=%q", lr.FailureReason)
	}
	if evalCalled != 1 || profCalled != 1 {
		t.Fatalf("expected eval=1 prof=1, got eval=%d prof=%d", evalCalled, profCalled)
	}
	if !strings.Contains(lr.PatchedSource, "BLOCK = 256") {
		t.Fatalf("unexpected patched source: %s", lr.PatchedSource)
	}
	if len(lr.Calls) != 4 {
		t.Fatalf("expected 4 LLM calls recorded, got %d", len(lr.Calls))
	}
}

func TestQuickEvalBlockedByLintAndProtectedCheck(t *testing.T) {
	var call atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := call.Add(1)
		w.Header().Set("Content-Type", "application/json")
		if n == 1 {
			resp := map[string]any{
				"choices": []any{map[string]any{
					"finish_reason": "tool_calls",
					"message": map[string]any{
						"role": "assistant",
						"tool_calls": []any{map[string]any{
							"id":   "call_1",
							"type": "function",
							"function": map[string]any{
								"name":      "quick_eval",
								"arguments": `{"source":"import os\ndef f():\n    return os.getenv('SECRET')\n"}`,
							},
						}},
					},
				}},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message":       map[string]any{"role": "assistant", "content": "done"},
			}},
		})
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "test-model", AllowNoAPIKey: true},
	})
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	evalCalled := 0
	_, _ = RunProposalLoop(context.Background(), LoopConfig{
		Client:       cl,
		Verifier:     v,
		MaxToolTurns: 2,
		PreferTools:  true,
		QuickEvalFn: func(_ context.Context, _ string, _ []int) (any, error) {
			evalCalled++
			return map[string]any{"passed": true, "geomean_speedup": 9.9}, nil
		},
	}, LoopRequest{
		Role:         "strong_proposer",
		FilePath:     "kernel.py",
		ParentSource: "def f():\n    return 1\n",
	})
	if evalCalled != 0 {
		t.Fatalf("expected quick_eval GPU callback to be blocked by lint/protected check, got %d calls", evalCalled)
	}
}

func TestCanonicalSourceHashStripsPythonComments(t *testing.T) {
	base := "def k():\n    x = 1\n    return x\n"
	commentOnly := "# top note\ndef k():  # inline\n    x = 1\n    return x\n"
	if CanonicalSourceHash(base) != CanonicalSourceHash(commentOnly) {
		t.Fatalf("expected Python comment-only edit to keep CanonicalSourceHash identical")
	}
}

func TestQuickEvalSubsetDoesNotOverwriteFullBestDraft(t *testing.T) {
	var call atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := call.Add(1)
		w.Header().Set("Content-Type", "application/json")
		var toolName, argsJSON string
		switch n {
		case 1:
			toolName = "lint_and_check_patch"
			argsJSON = `{"hypothesis":"full","family":"tiling","candidate_source":"def f():\n    return 2\n"}`
		case 2:
			toolName = "quick_eval"
			argsJSON = `{}`
		case 3:
			toolName = "lint_and_check_patch"
			argsJSON = `{"hypothesis":"subset","family":"tiling","candidate_source":"def f():\n    return 3\n"}`
		case 4:
			toolName = "quick_eval"
			argsJSON = `{"cases":[0]}`
		default:
			toolName = "submit_candidate"
			argsJSON = `{"hypothesis":"done","family":"tiling"}`
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []any{map[string]any{
						"id":       "call_" + string(rune('0'+n)),
						"type":     "function",
						"function": map[string]any{"name": toolName, "arguments": argsJSON},
					}},
				},
			}},
		})
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
	})
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	lr, err := RunProposalLoop(context.Background(), LoopConfig{
		Client:         cl,
		Verifier:       v,
		MaxToolTurns:   6,
		PreferTools:    true,
		AllowWholeFile: true,
		QuickEvalFn: func(_ context.Context, src string, cases []int) (any, error) {
			if len(cases) > 0 {
				return map[string]any{"passed": true, "subset_only": true, "geomean_speedup": 9.9}, nil
			}
			return map[string]any{"passed": true, "subset_only": false, "geomean_speedup": 2.5}, nil
		},
	}, LoopRequest{
		Role:         "strong_proposer",
		FilePath:     "kernel.py",
		ParentSource: "def f():\n    return 1\n",
	})
	if err != nil {
		t.Fatalf("RunProposalLoop failed: %v", err)
	}
	if !strings.Contains(lr.PatchedSource, "return 2") {
		t.Fatalf("expected full-eval draft (return 2) to win over subset-only draft (return 3), got: %s", lr.PatchedSource)
	}
}

func TestEpisodeFSMBlocksDuplicateReadAndAbortsOnTwoStrikes(t *testing.T) {
	var call atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := call.Add(1)
		w.Header().Set("Content-Type", "application/json")
		var toolName, argsJSON string
		switch n {
		case 1, 2:
			toolName = "read_hashlines"
			argsJSON = `{"start_line":1,"end_line":5}`
		default:
			toolName = "quick_eval"
			argsJSON = `{}`
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []any{map[string]any{
						"id":       "call_" + string(rune('0'+n)),
						"type":     "function",
						"function": map[string]any{"name": toolName, "arguments": argsJSON},
					}},
				},
			}},
		})
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
	})
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	evalCalls := 0
	lr, err := RunProposalLoop(context.Background(), LoopConfig{
		Client:       cl,
		Verifier:     v,
		MaxToolTurns: 6,
		PreferTools:  true,
		QuickEvalFn: func(_ context.Context, _ string, _ []int) (any, error) {
			evalCalls++
			return map[string]any{"passed": true, "geomean_speedup": 1.1}, nil
		},
	}, LoopRequest{
		Role:         "strong_proposer",
		FilePath:     "kernel.py",
		ParentSource: "def f():\n    return 1\n",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if evalCalls != 0 {
		t.Fatalf("expected unchanged quick_eval to be blocked, got %d calls", evalCalls)
	}
	if !strings.Contains(lr.FailureReason, "2 consecutive anti-idling blocks") {
		t.Fatalf("expected 2-strike anti-idling abort, got %q", lr.FailureReason)
	}
}

func TestInteractiveGPUToolLoopExposesKBGetAndHardwareTools(t *testing.T) {
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	kbs, err := kb.Load("../../kb")
	if err != nil {
		t.Fatalf("kb.Load: %v", err)
	}
	mem, err := memory.Open(t.TempDir(), v)
	if err != nil {
		t.Fatalf("memory.Open: %v", err)
	}
	defer mem.Close()

	var advertised map[string]bool
	var call atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := call.Add(1)
		var body struct {
			Tools []struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tools"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if n == 1 {
			advertised = make(map[string]bool, len(body.Tools))
			for _, td := range body.Tools {
				advertised[td.Function.Name] = true
			}
		}
		w.Header().Set("Content-Type", "application/json")
		var toolName, argsJSON string
		switch n {
		case 1:
			toolName = "kb_get"
			argsJSON = `{"id":"karsi::amd.gfx1100.wmma.vgpr-cliff"}`
		case 2:
			toolName = "hw_get"
			argsJSON = `{"profile_id":"rx7900xtx-gfx1100"}`
		case 3:
			toolName = "lint_and_check_patch"
			argsJSON = `{"hypothesis":"use BLOCK=128","family":"tiling","edits":[{"search":"BLOCK = 64","replace":"BLOCK = 128"}]}`
		default:
			toolName = "submit_candidate"
			argsJSON = `{"hypothesis":"done","family":"tiling"}`
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []any{map[string]any{
						"id":       "call_" + string(rune('0'+n)),
						"type":     "function",
						"function": map[string]any{"name": toolName, "arguments": argsJSON},
					}},
				},
			}},
		})
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
	})
	lr, err := RunProposalLoop(context.Background(), LoopConfig{
		Client:             cl,
		Verifier:           v,
		KB:                 kbs,
		Memory:             mem,
		PublicHardwareDirs: []string{"../../hardware/profiles"},
		MaxToolTurns:       6,
		PreferTools:        true,
		QuickEvalFn: func(_ context.Context, _ string, _ []int) (any, error) {
			return map[string]any{"passed": true, "geomean_speedup": 1.5}, nil
		},
	}, LoopRequest{
		Role:         "strong_proposer",
		FilePath:     "kernel.py",
		ParentSource: "def f():\n    BLOCK = 64\n    return BLOCK\n",
	})
	if err != nil {
		t.Fatalf("RunProposalLoop failed: %v", err)
	}
	if !lr.OK {
		t.Fatalf("expected OK=true, got failure=%q", lr.FailureReason)
	}
	for _, want := range []string{"kb_search", "kb_get", "hw_get", "hw_record", "closed_index"} {
		if !advertised[want] {
			t.Errorf("missing tool %q in advertised tools schema: %v", want, advertised)
		}
	}
}
