package search

import (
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

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// captureServer answers with fn(k), where k is the 1-based request number, and keeps every request body.
func captureServer(t *testing.T, fn func(k int) map[string]any) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		b, _ := io.ReadAll(q.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		k := len(bodies)
		mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": fn(k)}},
			"usage": map[string]any{"prompt_tokens": 1, "completion_tokens": 1}})
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string { mu.Lock(); defer mu.Unlock(); return append([]string(nil), bodies...) }
}

func contextConfig(t *testing.T) OptimizeConfig {
	t.Helper()
	cfg, tmp := lifecycleConfig(t)
	st, err := memory.Open(filepath.Join(tmp, "mem"), cfg.Verifier)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = st.AppendEpisode(memory.EpisodeInput{ID: "prior1", Kind: "screen", Cases: []string{"1"}, Family: "load-width", Verdict: "GAIN",
		Summary: "ctrl kernel MEMMARK vec4 coalescing gained 30 pct", Content: "ctrl MEMMARK load-width"}); err != nil {
		t.Fatal(err)
	}
	cfg.MemoryStore = st
	if cfg.KBStore, err = kb.Load("../../kb"); err != nil {
		t.Fatal(err)
	}
	ab, err := os.ReadFile("../../examples/profilers/arch_rx7900xtx.json")
	if err != nil {
		t.Fatal(err)
	}
	cfg.ArchSpec = &verify.ArchSpec{}
	if err := json.Unmarshal(ab, cfg.ArchSpec); err != nil {
		t.Fatal(err)
	}
	topK := uint64(2048)
	cfg.CaseWorkloads = []verify.AttentionWorkloadSpec{{OpType: "sparse_attn", Batch: 3, NumHeadsQ: 32, NumHeadsKV: 8, SeqQ: 4096, SeqKV: 65536,
		TopK: &topK, HeadDimQK: 128, HeadDimV: 128, DtypeBytes: 2}}
	return cfg
}

var constantFacts = []string{"rx7900xtx-gfx1100", "num_cus=96", "peak=122000 GFLOPS", "dram_bandwidth=960 GB/s", "launch_floor=14.0us",
	"case 1: sparse_attn batch=3", "seq_kv=65536", "top_k=2048", "objective: total_time", "median \\u003c= 0.001"}

func requireAll(t *testing.T, body string, want ...string) {
	t.Helper()
	for _, w := range want {
		if !strings.Contains(body, w) {
			t.Errorf("the request lacks %q", w)
		}
	}
}

func TestJSONModeRequestCarriesRunFactsAndHistory(t *testing.T) {
	srv, bodies := captureServer(t, func(k int) map[string]any {
		return map[string]any{"role": "assistant", "content": fmt.Sprintf(`{"hypothesis":"h%d","family":"tiling","edits":[{"search":"#define A 40","replace":"#define A %d"}]}`, k, 40-k)}
	})
	cfg := contextConfig(t)
	cfg.Budget = 2
	cfg.Proposer = &OpenAICompatProposer{BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true}
	runLimited(t, cfg)
	got := bodies()
	requireAll(t, got[0], append([]string{"MEMMARK", `\nWhy: `}, constantFacts...)...)
	if strings.Contains(got[0], "maca-") {
		t.Error("cards for other hardware in the prompt")
	}
}

func TestToolLoopRequestCarriesRunFactsAndUnsubmittedTrials(t *testing.T) {
	call := func(name, args string) map[string]any {
		return map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": "c", "type": "function", "function": map[string]any{"name": name, "arguments": args}}}}
	}
	edit := func(from, to int) map[string]any {
		return call("lint_and_check_patch", fmt.Sprintf(`{"hypothesis":"h","family":"tiling","edits":[{"search":"#define A %d","replace":"#define A %d"}]}`, from, to))
	}
	srv, bodies := captureServer(t, func(k int) map[string]any {
		switch k {
		case 1:
			return edit(40, 37)
		case 2, 5:
			return call("quick_eval", `{}`)
		case 3:
			return call("kb_search", `{"query":"maca flash mla occupancy register smem","limit":5}`)
		case 4:
			return edit(37, 21)
		}
		return call("submit_candidate", `{}`)
	})
	cfg := contextConfig(t)
	cfg.Budget = 2
	p := gateway.RoleProfile{Name: "p", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true}
	cfg.OrchestrateClient = gateway.NewLLMClient(map[string]gateway.RoleProfile{"strong_proposer": p, "fast_worker": p, "repairer": p})
	cfg.UseToolMicroLoop, cfg.MaxToolTurns = true, 8
	s := runLimited(t, cfg)
	got := bodies()
	if len(got) < 7 {
		t.Fatalf("%d requests; candidates %d", len(got), len(s.Candidates))
	}
	requireAll(t, got[0], constantFacts...)
	if !strings.Contains(got[3], `hits`) || strings.Contains(got[3], "maca-") {
		t.Error("kb_search must return cards for the target hardware only")
	}
	requireAll(t, got[6], "tried, not submitted: draft of root: correct", "+#define A 37")
	if strings.Contains(got[6], "tried, not submitted: draft of root: correct") && strings.Count(got[6], "tried, not submitted") != 1 {
		t.Error("the submitted draft must not be listed as a trial")
	}
}

func TestLessonsAreSentOnceUntilTheyChange(t *testing.T) {
	s := newPrefixSession("sys", "base", 0, 2)
	send := func(lesson string, repair int) string {
		turn := s.Prepare(DeltaInput{ParentID: "root", ActiveLessons: lesson, RepairAttempt: repair}, "base", nil)
		s.CommitPrepared(turn, "{}")
		return turn.Delta
	}
	has := func(d string) bool { return strings.Contains(d, "Lessons: ") }
	if !has(send("use vec4", 0)) || has(send("use vec4", 0)) {
		t.Fatal("an unchanged lesson must be sent exactly once")
	}
	if !has(send("use vec8", 0)) { // this commit exceeds two turns and compacts the history
		t.Fatal("a changed lesson must be sent")
	}
	if !has(send("use vec8", 0)) {
		t.Fatal("compaction drops the lesson, so it must be sent again")
	}
	if !has(send("use vec16", 1)) || !has(send("use vec16", 0)) {
		t.Fatal("a repair turn leaves no lesson in the history")
	}
}

func TestCaseLinesPreferHarnessOutput(t *testing.T) {
	r := &optimizeRun{cfg: OptimizeConfig{Cases: []int{6, 10}, CaseFeatures: [][]float64{{1, 4096}, {16, 512}},
		CaseInfoCmd: []string{"/bin/sh", "-c", "echo \"shapes of $1\"", "sh", "{cases}"}}}
	if got := strings.Join(r.caseLines(t.Context()), "|"); got != "shapes of 6,10" {
		t.Fatalf("got %q", got)
	}
	r.cfg.CaseInfoCmd = []string{"/bin/sh", "-c", "echo broken >&2; exit 3"}
	if got := strings.Join(r.caseLines(t.Context()), "|"); got != "case 6: features [1 4096]|case 10: features [16 512]" {
		t.Fatalf("fallback: %q", got)
	}
	if len(r.failureDigests) != 1 || !strings.Contains(r.failureDigests[0], "case_info_cmd") {
		t.Fatalf("a failed command must be reported: %v", r.failureDigests)
	}
}

// Two runs without a state file share only the memory store, as two CLI calls do by default.
func TestSecondRunRemembersTheFirst(t *testing.T) {
	cfg := contextConfig(t)
	run := func(value int) []string {
		srv, bodies := captureServer(t, func(k int) map[string]any {
			return map[string]any{"role": "assistant", "content": fmt.Sprintf(`{"hypothesis":"h","family":"tiling","edits":[{"search":"#define A 40","replace":"#define A %d"}]}`, value)}
		})
		cfg.Proposer = &OpenAICompatProposer{BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true}
		cfg.OutputDir = filepath.Join(t.TempDir(), "opt")
		runLimited(t, cfg)
		return bodies()
	}
	episodes := func() int {
		eps, err := cfg.MemoryStore.ListEpisodes()
		if err != nil {
			t.Fatal(err)
		}
		return len(eps)
	}
	run(10)
	first := episodes()
	got := run(20)
	requireAll(t, got[0], "Results of Earlier Runs", "GAIN (tiling) on cases [1]", "latency=-", "+#define A 10")
	if first < 2 || episodes() <= first {
		t.Fatalf("episodes: %d after the first run, %d after the second", first, episodes())
	}
}

func TestSummarizeSubmissionBoundsRecentNoiseAndKeepsFullView(t *testing.T) {
	rawHyp := strings.Repeat("Try warp-specialized tile schedule\nwith double buffering ", 15)
	rawReason := "compile failed:\n" + strings.Repeat("error: register spill at line 42\n", 50)
	sub := store.Submission{
		ID:         "sub-07",
		Purpose:    "score",
		State:      store.SubmissionDone,
		Hypothesis: rawHyp,
		Reason:     rawReason,
		ResultJSON: `{"verdict":"COMPILE_ERROR","error_stage":"compile","extra":"ignored"}`,
	}

	short := summarizeSubmission(sub)
	if strings.Contains(short.Hypothesis, "\n") || strings.Contains(short.Reason, "\n") {
		t.Fatalf("expected single-line recent fields, got hyp=%q reason=%q", short.Hypothesis, short.Reason)
	}
	if !strings.HasSuffix(short.Hypothesis, "...") || len([]rune(short.Hypothesis)) > maxRecentFieldRunes+3 {
		t.Fatalf("expected bounded hypothesis ending with '...', got len=%d %q", len([]rune(short.Hypothesis)), short.Hypothesis)
	}
	wantPtr := "call campaign_result with submission=sub-07 for full reason"
	if !strings.Contains(short.Reason, wantPtr) {
		t.Fatalf("expected truncation pointer %q in reason, got %q", wantPtr, short.Reason)
	}

	full := viewSubmission(sub)
	if full.Hypothesis != rawHyp || full.Reason != rawReason {
		t.Fatalf("viewSubmission must keep full untruncated fields")
	}
}
