package search

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestParseLLMProposalSkipsProseBraces(t *testing.T) {
	raw := `<think>Need to tweak {BLOCK_M} first.</think>
I considered {placeholder} and {other_note} earlier.
Final answer:
{"family":"tiling","hypothesis":"bump tile","param_overrides":{"BLOCK_M":"128"},}`
	resp, err := ParseLLMProposal(raw)
	if err != nil {
		t.Fatalf("expected multi-JSON parser to succeed, got %v", err)
	}
	if resp.ParamOverrides["BLOCK_M"] != "128" || resp.Family != "tiling" {
		t.Fatalf("unexpected parsed proposal: %+v", resp)
	}
}

func TestOpenAIProposerAPCThinkingBudgetAndCachedTokens(t *testing.T) {
	var mu sync.Mutex
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		var m map[string]any
		_ = json.Unmarshal(b, &m)
		mu.Lock()
		bodies = append(bodies, m)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices":[{"message":{"content":"{\"family\":\"tiling\",\"param_overrides\":{\"BLOCK_M\":\"128\"}}"}}],
			"usage":{"prompt_tokens":1000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":750}}
		}`))
	}))
	defer srv.Close()

	prop := &OpenAICompatProposer{
		BaseURL:                 srv.URL,
		Model:                   "mock-glm-5.3",
		AllowNoAPIKey:           true,
		ResponseFormatJSON:      true,
		DisableThinkingOnRepair: true,
		ThinkingBudget:          2048,
		RepairThinkingBudget:    256,
		ChunkTimeout:            5 * time.Second,
	}

	r0, err := prop.Propose(context.Background(), ProposalRequest{
		Iteration:    0,
		ParentSource: "#define BLOCK_M 64\n",
		StaticPrefix: "## Immutable Rules\n- Keep single variable.",
		Brief:        "## Next Action\n- family: tiling",
	})
	if err != nil {
		t.Fatalf("proposal turn failed: %v", err)
	}
	if r0.CachedPromptTokens != 750 || r0.InputTokens != 1000 {
		t.Fatalf("expected cached=750/prompt=1000, got %+v", r0)
	}

	r1, err := prop.Propose(context.Background(), ProposalRequest{
		Iteration:       0,
		RepairAttempt:   1,
		ParentSource:    "#define BLOCK_M 64\n",
		StaticPrefix:    "## Immutable Rules\n- Keep single variable.",
		Brief:           "## Next Action\n- family: tiling",
		ErrorWindow:     "  1: #define BLOCK_M {",
		DiagnosticTrace: "syntax error at line 1",
	})
	if err != nil || r1.CachedPromptTokens != 750 {
		t.Fatalf("repair turn failed: %v / %+v", err, r1)
	}
	if prop.getClient() != prop.getClient() {
		t.Fatalf("expected pooled httpClient reuse")
	}

	mu.Lock()
	defer mu.Unlock()
	if len(bodies) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(bodies))
	}
	// APC check: Parent Source must appear BEFORE dynamic brief in user message.
	msgs0 := bodies[0]["messages"].([]any)
	sys0 := msgs0[0].(map[string]any)["content"].(string)
	usr0 := msgs0[1].(map[string]any)["content"].(string)
	if !strings.Contains(sys0, "Immutable Rules") {
		t.Fatalf("expected static prefix in system message: %s", sys0)
	}
	if strings.Index(usr0, "Parent Source") > strings.Index(usr0, "Next Action") {
		t.Fatalf("expected Parent Source before dynamic Brief for APC: %s", usr0)
	}
	if bodies[0]["max_tokens"].(float64) != 2048 {
		t.Fatalf("expected ThinkingBudget=2048 on turn 0, got %v", bodies[0]["max_tokens"])
	}
	rf := bodies[0]["response_format"].(map[string]any)
	if rf["type"] != "json_object" {
		t.Fatalf("expected response_format=json_object, got %v", rf)
	}

	// Repair turn check: enable_thinking=false, RepairThinkingBudget=256, ErrorWindow delivered.
	msgs1 := bodies[1]["messages"].([]any)
	usr1 := msgs1[1].(map[string]any)["content"].(string)
	if !strings.Contains(usr1, "Error Window") || !strings.Contains(usr1, "#define BLOCK_M {") {
		t.Fatalf("expected Error Window in repair message: %s", usr1)
	}
	ctk := bodies[1]["chat_template_kwargs"].(map[string]any)
	if ctk["enable_thinking"] != false {
		t.Fatalf("expected enable_thinking=false on repair, got %v", ctk)
	}
	if bodies[1]["max_tokens"].(float64) != 256 {
		t.Fatalf("expected RepairThinkingBudget=256 on repair, got %v", bodies[1]["max_tokens"])
	}
}

func TestBanditMixedEffectNoInfiniteLoopAndHeadroomSort(t *testing.T) {
	b := NewBandit()
	arch := NewArchive(StrategyHillClimb, 2, 1, 4)
	mixed := []memory.MixedEffectHit{
		{EpisodeID: "ep-mix-1", Family: "split-kv", GainCases: []string{"1"}, RegressionCases: []string{"2"}},
	}
	headroom := map[int]float64{1: 5.0, 2: 80.0, 3: 40.0}

	rec1 := b.RecommendNext(arch, []int{1, 2, 3}, nil, mixed, headroom, []string{"load-width", "tiling"})
	if rec1.MixedEpisodeID != "ep-mix-1" {
		t.Fatalf("expected first recommendation to surface ep-mix-1, got %+v", rec1)
	}
	b.MarkMixedAttempted(rec1.MixedEpisodeID)

	rec2 := b.RecommendNext(arch, []int{1, 2, 3}, nil, mixed, headroom, []string{"load-width", "tiling"})
	if rec2.MixedEpisodeID != "" {
		t.Fatalf("expected bandit to move past attempted mixed episode, got %+v", rec2)
	}
	if len(rec2.TargetCases) == 0 || rec2.TargetCases[0] != 2 {
		t.Fatalf("expected highest-headroom case 2 first, got %v", rec2.TargetCases)
	}
}

func writeAdditiveCrossoverAdapter(t *testing.T) string {
	t.Helper()
	// Pure sh + awk synthetic adapter: KNOB_A=2 cuts 10us, KNOB_B=2 cuts 12us, both cut 22us!
	script := `#!/bin/sh
action="$1"
shift
src=""
case_id="1"
samples="3"
cache_dir=""
flush_bytes="1048576"
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2;;
    --case) case_id="$2"; shift 2;;
    --samples) samples="$2"; shift 2;;
    --cache-dir) cache_dir="$2"; shift 2;;
    --flush-bytes) flush_bytes="$2"; shift 2;;
    *) shift;;
  esac
done
mkdir -p "$cache_dir"
sha=$(shasum -a 256 "$src" | awk '{print $1}')
sig="x-$(echo "$sha" | cut -c1-12)-c${case_id}"
a=$(grep -q "KNOB_A 2" "$src" && echo 10 || echo 0)
b=$(grep -q "KNOB_B 2" "$src" && echo 12 || echo 0)
lat=$((50 - a - b))
if [ "$action" = "preflight" ]; then
  printf '{"source_sha256":"%s","native_signature":"%s","correct":true,"cache_dir":"%s"}\n' "$sha" "$sig" "$cache_dir"
  exit 0
fi
arr=""
i=0
while [ $i -lt "$samples" ]; do
  [ $i -gt 0 ] && arr="${arr},"
  arr="${arr}${lat}"
  i=$((i+1))
done
printf '{"source_sha256":"%s","native_signature":"%s","correct":true,"samples_us":[%s],"median_us":%s,"cold_protocol":{"schema":"kernel-agent-rsi-cold/v1","flush_bytes":%s,"samples":%s,"pre_call_flushes":%s,"aggregation":"median"},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1","backend":"noop","before_percent":0,"after_percent":0},"cache_dir":"%s"}\n' \
  "$sha" "$sig" "$arr" "$lat" "$flush_bytes" "$samples" "$samples" "$cache_dir"
`
	p := filepath.Join(t.TempDir(), "additive_adapter.sh")
	if err := os.WriteFile(p, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSurrogateAutotuneRegsPruningAndZeroLLMCrossover(t *testing.T) {
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "parent.cu")
	src := "#define KNOB_A 1\n#define KNOB_B 1\n#define THREADS 128\n#define REGS 64\n__global__ void k() {}\n"
	if err := os.WriteFile(ctrl, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	ar := &adapter.Runner{BridgeCmd: []string{writeAdditiveCrossoverAdapter(t)}}
	maxRegs := uint64(65536)
	warp := uint64(32)
	maxT := uint64(2048)
	arch := &verify.ArchSpec{WarpSize: &warp, MaxThreadsPerCU: &maxT, MaxRegsPerCU: &maxRegs}

	// 1. Surrogate autotune with RegsParam static pruning.
	tr, err := RunAutotune(TuneConfig{
		TemplatePath: ctrl,
		ControlPath:  ctrl,
		Cases:        []int{1},
		Space: TuneSpace{
			Params: map[string][]string{
				"THREADS": {"128", "512", "1024"},
				"REGS":    {"32", "128"},
				"KNOB_A":  {"1", "2"},
			},
			Strategy:     "surrogate",
			MaxTrials:    6,
			ThreadsParam: "THREADS",
			RegsParam:    "REGS",
		},
		Adapter:       ar,
		Verifier:      c,
		ArchSpec:      arch,
		MultiFidelity: true,
		PromoteTopK:   1,
		OutputDir:     filepath.Join(tmp, "tune"),
		SkipT0:        true,
		TimingMode:    "cold",
		FlushBytes:    1024 * 1024,
		PairedProcs:   3,
		PairedSample:  3,
	})
	if err != nil {
		t.Fatalf("surrogate RunAutotune failed: %v", err)
	}
	if tr.PrunedStatic < 2 {
		t.Fatalf("expected RegsParam pruning (1024*128 > 65536), got pruned=%d", tr.PrunedStatic)
	}
	if tr.T2Verified != 1 || len(tr.BestVerdicts) == 0 {
		t.Fatalf("expected promoted T2 winner with BestVerdicts populated, got %+v", tr)
	}

	// 2. End-to-end zero-LLM-turn orthogonal crossover (A ⊕ B).
	// Use a dedicated parent so both A and B edit independent lines of the base kernel
	// (even when hillclimb selects A as the parent for turn 2, we test both orthogonal bases).
	var step int
	prop := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		step++
		if step == 1 {
			return ProposalResponse{Family: "fam-a", ParamOverrides: map[string]string{"KNOB_A": "2"}}
		}
		return ProposalResponse{Family: "fam-b", CandidateSource: strings.Replace(src, "#define KNOB_B 1", "#define KNOB_B 2", 1)}
	}}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:     ctrl,
		Cases:           []int{1},
		Strategy:        StrategyHillClimb,
		Budget:          2,
		EnableCrossover: true,
		Proposer:        prop,
		Adapter:         ar,
		Verifier:        c,
		ArchSpec:        arch,
		OutputDir:       filepath.Join(tmp, "opt"),
		SkipT0:          true,
		TimingMode:      "cold",
		FlushBytes:      1024 * 1024,
		PairedProcs:     3,
		PairedSamples:   3,
	})
	if err != nil {
		t.Fatalf("RunOptimize crossover failed: %v", err)
	}
	if sum.Telemetry.CrossoverAttempts < 1 || sum.Telemetry.CrossoverWins < 1 || sum.Telemetry.ZeroLLMEvals < 1 {
		t.Fatalf("expected zero-LLM crossover win, got telemetry: %+v", sum.Telemetry)
	}
	if sum.Best == nil || sum.Best.SpeedupPct < 40.0 {
		t.Fatalf("expected composite winner ~44%% speedup (50->28us), got best=%+v", sum.Best)
	}
}

func TestNonBlindRepairDeliversErrorWindow(t *testing.T) {
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "parent.cu")
	src := "#define KNOB_A 1\n__global__ void k() {\n  int x = 1;\n}\n"
	if err := os.WriteFile(ctrl, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	ar := &adapter.Runner{BridgeCmd: []string{writeAdditiveCrossoverAdapter(t)}}
	var sawErrWindow bool
	prop := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		if req.RepairAttempt == 0 {
			return ProposalResponse{
				Family: "fam-a",
				Edits: []patch.EditOp{{
					Search:  "int x = 1;",
					Replace: "int x = 1;\nvoid broken() {",
				}},
			}
		}
		if strings.Contains(req.ErrorWindow, "void broken()") {
			sawErrWindow = true
		}
		return ProposalResponse{
			Family:         "fam-a",
			ParamOverrides: map[string]string{"KNOB_A": "2"},
		}
	}}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		Strategy:          StrategyHillClimb,
		Budget:            1,
		MaxRepairAttempts: 1,
		Proposer:          prop,
		Adapter:           ar,
		Verifier:          c,
		OutputDir:         filepath.Join(tmp, "opt"),
		SkipT0:            true,
		TimingMode:        "cold",
		FlushBytes:        1024 * 1024,
		PairedProcs:       3,
		PairedSamples:     3,
	})
	if err != nil {
		t.Fatalf("RunOptimize repair failed: %v", err)
	}
	if !sawErrWindow || sum.RepairTries < 1 {
		t.Fatalf("expected non-blind repair to deliver ErrorWindow, sawErrWindow=%v repairTries=%d", sawErrWindow, sum.RepairTries)
	}
	_ = fmt.Sprintf
}
