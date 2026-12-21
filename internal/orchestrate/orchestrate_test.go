package orchestrate

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const orchWarp64Fixture = `// KARSI-PROTECTED-BEGIN
constexpr float kAtol = 1e-3f;
// KARSI-PROTECTED-END

// KARSI-EDITABLE-BEGIN
__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}
// KARSI-EDITABLE-END
`

func openTestVerifier(t *testing.T) *verify.Client {
	t.Helper()
	bin, err := verify.DiscoverBinary("")
	if err != nil {
		t.Skipf("karsi-verify binary unavailable: %v", err)
	}
	v, err := verify.NewClient(bin)
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	t.Cleanup(func() { _ = v.Close() })
	return v
}

func TestCanonicalHashAndBareProposalParser(t *testing.T) {
	a := "int x = 1; // comment A\n\nfloat y =   2.0f;"
	b := "int x = 1; /* comment B */\nfloat y = 2.0f;"
	c := "int x = 2;\nfloat y = 2.0f;"
	if CanonicalSourceHash(a) != CanonicalSourceHash(b) {
		t.Fatalf("expected comment/whitespace-normalized hashes equal")
	}
	if CanonicalSourceHash(a) == CanonicalSourceHash(c) {
		t.Fatalf("expected semantic change to produce distinct hash")
	}

	raw := `family: warp64
hypothesis: use 64-lane butterfly loop
<<<<<<< SEARCH
    return val;
=======
    return val + 0.0f;
>>>>>>> REPLACE`
	hyp, fam, edits, _, ok := ParseBareProposal(raw)
	if !ok || fam != "warp64" || hyp == "" || len(edits) != 1 {
		t.Fatalf("ParseBareProposal failed: ok=%v fam=%q hyp=%q edits=%+v", ok, fam, hyp, edits)
	}
}

func TestToolMicroLoopFixesWarp64InTwoTurns(t *testing.T) {
	v := openTestVerifier(t)
	w64 := uint64(64)
	policy := &verify.PreflightPolicy{TargetWarpSize: &w64, StrictPortability: true}

	var turn atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tnum := turn.Add(1)
		w.Header().Set("Content-Type", "application/json")
		var args string
		if tnum == 1 {
			// Turn 1 leaves 32-lane masks -> real karsi-verify lint fails with KP11/KP12!
			args = `{"hypothesis":"try 1","family":"warp64","edits":[{"search":"return val;","replace":"return val * 1.0f;"}]}`
		} else {
			// Turn 2 receives real KP11/KP12 diagnostic and fixes it.
			args = `{"hypothesis":"fix warp64","family":"warp64","edits":[{"search":"    val += __shfl_xor_sync(0xffffffff, val, 16);\n    val += __shfl_xor_sync(0xffffffff, val, 8);\n    val += __shfl_xor_sync(0xffffffff, val, 4);\n    val += __shfl_xor_sync(0xffffffff, val, 2);\n    val += __shfl_xor_sync(0xffffffff, val, 1);","replace":"    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {\n        val += __shfl_xor_sync(~0ULL, val, offset);\n    }"}]}`
		}
		resp := map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []any{map[string]any{
						"id":       fmt.Sprintf("call_%d", tnum),
						"type":     "function",
						"function": map[string]any{"name": "lint_and_check_patch", "arguments": args},
					}},
				},
			}},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	roles := gateway.NewDualIntensityProfiles(srv.URL, "glm-5.3", gateway.DialectReasoningEffort, "")
	p := roles["strong_proposer"]
	p.AllowNoAPIKey = true
	p.Stream = false
	roles["strong_proposer"] = p

	res, err := RunProposalLoop(context.Background(), LoopConfig{
		Client:       gateway.NewLLMClient(roles),
		Verifier:     v,
		Policy:       policy,
		MaxToolTurns: 3,
		PreferTools:  true,
	}, LoopRequest{
		Role:         "strong_proposer",
		ParentSource: orchWarp64Fixture,
		FilePath:     "k.cu",
	})
	if err != nil {
		t.Fatalf("RunProposalLoop error: %v", err)
	}
	if !res.OK || res.TurnsUsed != 2 || res.ToolCallsUsed != 2 || res.LintResult.ErrorCount != 0 {
		t.Fatalf("expected 2-turn warp64 convergence, got %+v", res)
	}
}

func TestBareFallbackWhenToolsRejected400(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if _, hasTools := body["tools"]; hasTools {
			http.Error(w, `{"error":"unsupported parameter tools"}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message": map[string]any{
					"content": "family: tweak\nhypothesis: bare edit\n<<<<<<< SEARCH\n    return val;\n=======\n    return val + 0.0f;\n>>>>>>> REPLACE",
				},
			}},
		})
	}))
	defer srv.Close()

	roles := gateway.NewDualIntensityProfiles(srv.URL, "deepseek-v4.1-flash", gateway.DialectThinkingObj, "")
	p := roles["fast_worker"]
	p.AllowNoAPIKey = true
	p.Stream = false
	roles["fast_worker"] = p

	res, err := RunProposalLoop(context.Background(), LoopConfig{
		Client:      gateway.NewLLMClient(roles),
		PreferTools: true,
	}, LoopRequest{
		Role:         "fast_worker",
		ParentSource: orchWarp64Fixture,
		FilePath:     "k.cu",
	})
	if err != nil || !res.OK || res.Family != "tweak" {
		t.Fatalf("expected bare SEARCH/REPLACE fallback pass, got res=%+v err=%v", res, err)
	}
}

func TestNoopRevertStoppedEarly(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message": map[string]any{
					"content": "<<<<<<< SEARCH\n    return val;\n=======\n    return val; // noop comment\n>>>>>>> REPLACE",
				},
			}},
		})
	}))
	defer srv.Close()

	roles := gateway.NewDualIntensityProfiles(srv.URL, "glm-5.3", gateway.DialectReasoningEffort, "")
	p := roles["repairer"]
	p.AllowNoAPIKey = true
	p.Stream = false
	roles["repairer"] = p

	orch := &Orchestrator{
		Loop: LoopConfig{Client: gateway.NewLLMClient(roles), PreferTools: false},
	}
	res, err := orch.RunStep(context.Background(), StepInput{ParentSource: orchWarp64Fixture, FilePath: "k.cu"}, nil)
	if err != nil || res.Accepted || res.StopReason != "noop_revert" {
		t.Fatalf("expected noop_revert early stop, got res=%+v err=%v", res, err)
	}
}

func TestDualIntensityAndDualModelEscalation(t *testing.T) {
	var seenModels []string
	var seenThinking []string
	var seq atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenModels = append(seenModels, fmt.Sprint(body["model"]))
		if th, ok := body["thinking"].(map[string]any); ok {
			seenThinking = append(seenThinking, fmt.Sprint(th["type"]))
		} else if eff, ok := body["reasoning_effort"].(string); ok {
			seenThinking = append(seenThinking, eff)
		}
		idx := seq.Add(1)
		repl := fmt.Sprintf("    return val + %d.0f;", idx)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message": map[string]any{
					"content": "<<<<<<< SEARCH\n    return val;\n=======\n" + repl + "\n>>>>>>> REPLACE",
				},
			}},
		})
	}))
	defer srv.Close()

	// 1. Same-model dual intensity: high -> off -> high (cross-escalate).
	seenModels, seenThinking = nil, nil
	seq.Store(0)
	di := gateway.NewDualIntensityProfiles(srv.URL, "glm-5.3", gateway.DialectThinkingObj, "")
	for k, p := range di {
		p.AllowNoAPIKey = true
		p.Stream = false
		di[k] = p
	}
	orchDI := &Orchestrator{
		Loop:  LoopConfig{Client: gateway.NewLLMClient(di), PreferTools: false},
		State: StateConfig{MaxRepairs: 2, CrossEscalate: true},
	}
	evalFailTwice := func(_ context.Context, src string) (bool, string, error) {
		if strings.Contains(src, "+ 3.0f") {
			return true, "", nil
		}
		return false, "compile error: synthetic", nil
	}
	resDI, err := orchDI.RunStep(context.Background(), StepInput{ParentSource: orchWarp64Fixture, FilePath: "k.cu"}, evalFailTwice)
	if err != nil || !resDI.Accepted || len(resDI.Attempts) != 3 {
		t.Fatalf("dual-intensity failed: %+v err=%v", resDI, err)
	}
	if strings.Join(seenThinking, ",") != "enabled,disabled,enabled" {
		t.Fatalf("expected thinking sequence enabled,disabled,enabled, got %v", seenThinking)
	}

	// 2. Heterogeneous two-model: glm-5.3 -> deepseek-v4.1-flash -> glm-5.3.
	seenModels, seenThinking = nil, nil
	seq.Store(0)
	dm := gateway.NewDualModelProfiles(srv.URL, "glm-5.3", "deepseek-v4.1-flash", gateway.DialectReasoningEffort, gateway.DialectThinkingObj, "")
	for k, p := range dm {
		p.AllowNoAPIKey = true
		p.Stream = false
		dm[k] = p
	}
	orchDM := &Orchestrator{
		Loop:  LoopConfig{Client: gateway.NewLLMClient(dm), PreferTools: false},
		State: StateConfig{MaxRepairs: 2, CrossEscalate: true},
	}
	resDM, err := orchDM.RunStep(context.Background(), StepInput{ParentSource: orchWarp64Fixture, FilePath: "k.cu"}, evalFailTwice)
	if err != nil || !resDM.Accepted || len(resDM.Attempts) != 3 {
		t.Fatalf("dual-model failed: %+v err=%v", resDM, err)
	}
	if strings.Join(seenModels, ",") != "glm-5.3,deepseek-v4.1-flash,glm-5.3" {
		t.Fatalf("expected model sequence glm-5.3,deepseek-v4.1-flash,glm-5.3, got %v", seenModels)
	}
}

func TestRepoLowerTriangularMatrix(t *testing.T) {
	out, err := exec.Command("go", "list", "-f", "{{.ImportPath}} -> {{.Imports}}", "../tools", "../gateway", ".").Output()
	if err != nil {
		t.Fatalf("go list: %v", err)
	}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		parts := strings.SplitN(line, " -> ", 2)
		if len(parts) != 2 {
			continue
		}
		pkg, imps := parts[0], parts[1]
		switch {
		case strings.HasSuffix(pkg, "/internal/tools"):
			for _, f := range []string{"internal/gateway", "internal/orchestrate", "internal/search", "internal/relay", "internal/mcp", "/cmd/"} {
				if strings.Contains(imps, f) {
					t.Fatalf("L1 %s violates lower-triangular rule by importing %s", pkg, f)
				}
			}
		case strings.HasSuffix(pkg, "/internal/gateway"):
			for _, f := range []string{"internal/tools", "internal/orchestrate", "internal/search", "internal/relay", "internal/mcp", "/cmd/"} {
				if strings.Contains(imps, f) {
					t.Fatalf("L2 %s violates lower-triangular rule by importing %s", pkg, f)
				}
			}
		case strings.HasSuffix(pkg, "/internal/orchestrate"):
			for _, f := range []string{"internal/search", "internal/relay", "internal/mcp", "/cmd/"} {
				if strings.Contains(imps, f) {
					t.Fatalf("L3 %s violates lower-triangular rule by importing %s", pkg, f)
				}
			}
		}
	}
}

// Opt-in live smoke test against OpenCode Go (strictly capped at <=4 LLM calls total).
func TestLiveOpenCodeDualIntensityAndDualModel(t *testing.T) {
	if os.Getenv("KARSI_LIVE_OPENCODE_TEST") != "1" {
		t.Skip("set KARSI_LIVE_OPENCODE_TEST=1 to run live OpenCode Go test")
	}
	keyOut, err := exec.Command("secret", "get", "opencode-go-api-20261216").Output()
	if err != nil {
		t.Fatalf("secret get failed: %v", err)
	}
	apiKey := strings.TrimSpace(string(keyOut))
	if apiKey == "" {
		t.Fatal("empty API key")
	}
	fixPath := filepath.Join("..", "..", "scratch", "2026-12-22-weak-model-probe", "fixture_mla.cu")
	srcBytes, err := os.ReadFile(fixPath)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	v := openTestVerifier(t)
	w64 := uint64(64)
	policy := &verify.PreflightPolicy{TargetWarpSize: &w64, StrictPortability: true}
	baseURL := "https://opencode.ai/zen/go/v1"

	t.Run("same_model_dual_intensity_glm53", func(t *testing.T) {
		roles := gateway.NewDualIntensityProfiles(baseURL, "glm-5.3", gateway.DialectReasoningEffort, "")
		for k, p := range roles {
			p.APIKeyValue = apiKey
			p.SessionHeader = "x-opencode-session"
			p.StickySessionID = "karsi-live-di-glm53"
			p.MaxTokens = 1024
			p.Timeout = 45 * time.Second
			roles[k] = p
		}
		res, err := RunProposalLoop(context.Background(), LoopConfig{
			Client:       gateway.NewLLMClient(roles),
			Verifier:     v,
			Policy:       policy,
			MaxToolTurns: 2,
			PreferTools:  true,
		}, LoopRequest{
			Role:         "fast_worker",
			ParentSource: string(srcBytes),
			FilePath:     "fixture_mla.cu",
			UserPrompt:   "Fix ALL warp64 errors in warp_reduce_sum without touching KARSI-PROTECTED. Call lint_and_check_patch.\n\n```cuda\n" + string(srcBytes) + "\n```",
		})
		if err != nil {
			t.Fatalf("live dual-intensity error: %v", err)
		}
		t.Logf("DI result: ok=%v turns=%d tool_calls=%d lint_errs=%d model=%s mode=%s", res.OK, res.TurnsUsed, res.ToolCallsUsed, res.LintResult.ErrorCount, res.ModelUsed, res.ThinkingMode)
		if !res.OK {
			t.Fatalf("expected live dual-intensity fix to pass lint: %+v", res.FailureReason)
		}
	})

	t.Run("two_model_deepseek_repair", func(t *testing.T) {
		roles := gateway.NewDualModelProfiles(baseURL, "glm-5.3", "deepseek-v4.1-flash", gateway.DialectReasoningEffort, gateway.DialectThinkingObj, "")
		for k, p := range roles {
			p.APIKeyValue = apiKey
			p.SessionHeader = "x-opencode-session"
			p.StickySessionID = "karsi-live-dm-ds41"
			p.MaxTokens = 1024
			p.Timeout = 45 * time.Second
			roles[k] = p
		}
		res, err := RunProposalLoop(context.Background(), LoopConfig{
			Client:       gateway.NewLLMClient(roles),
			Verifier:     v,
			Policy:       policy,
			MaxToolTurns: 2,
			PreferTools:  true,
		}, LoopRequest{
			Role:         "repairer",
			ParentSource: string(srcBytes),
			FilePath:     "fixture_mla.cu",
			UserPrompt:   "Fix ALL warp64 errors in warp_reduce_sum without touching KARSI-PROTECTED. Call lint_and_check_patch.\n\n```cuda\n" + string(srcBytes) + "\n```",
		})
		if err != nil {
			t.Fatalf("live two-model error: %v", err)
		}
		t.Logf("DM result: ok=%v turns=%d tool_calls=%d lint_errs=%d model=%s mode=%s", res.OK, res.TurnsUsed, res.ToolCallsUsed, res.LintResult.ErrorCount, res.ModelUsed, res.ThinkingMode)
		if !res.OK {
			t.Fatalf("expected live two-model fix to pass lint: %+v", res.FailureReason)
		}
	})
}
