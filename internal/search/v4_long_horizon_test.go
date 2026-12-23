package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// simulatedKVHit computes exact 64-token-block shared-prefix cache hit rate between prev and cur messages.
func simulatedKVHit(prev, cur []ChatMessage) (promptTok, cachedTok int) {
	serialize := func(msgs []ChatMessage) string {
		var sb strings.Builder
		for _, m := range msgs {
			sb.WriteString(m.Role)
			sb.WriteByte(':')
			sb.WriteString(m.Content)
			sb.WriteByte('\n')
		}
		return sb.String()
	}
	curS := serialize(cur)
	promptTok = (len(curS) + 3) / 4
	if len(prev) == 0 {
		return promptTok, 0
	}
	prevS := serialize(prev)
	n := len(prevS)
	if len(curS) < n {
		n = len(curS)
	}
	lcp := 0
	for lcp < n && prevS[lcp] == curS[lcp] {
		lcp++
	}
	// Align cached prefix down to 64-token (256-byte) blocks like vLLM/SGLang APC.
	alignedChars := (lcp / 256) * 256
	cachedTok = alignedChars / 4
	if cachedTok > promptTok {
		cachedTok = promptTok
	}
	return promptTok, cachedTok
}

func TestV4PrefixSessionEpochCompactionAndResume(t *testing.T) {
	sys := strings.Repeat("immutable system rules and arch spec block. ", 24)
	root := "#define BLOCK_M 32\n#define NUM_WARPS 2\n__global__ void k() {\n    int x = BLOCK_M;\n}\n"

	sessV4 := NewPrefixSessionWithOptions(sys, root, 4000, 12, true)
	var prevV4 []ChatMessage
	var warmPromptV4, warmCachedV4 int
	for turn := 0; turn < 50; turn++ {
		parentID, parentSrc := "root", root
		if turn >= 10 {
			parentID = "it09"
			parentSrc = "#define BLOCK_M 64\n#define NUM_WARPS 2\n__global__ void k() {\n    int x = BLOCK_M;\n}\n"
		}
		prepared := sessV4.Prepare(DeltaInput{Iteration: turn, ParentID: parentID, Family: "tiling"}, parentSrc, nil)
		if turn == 10 && (!strings.Contains(prepared.Delta, "Parent Sync") || !strings.Contains(prepared.Delta, "+#define BLOCK_M 64")) {
			t.Fatalf("expected Parent Sync diff on turn 10, got %q", prepared.Delta)
		}
		cur := prepared.Messages
		pt, ct := simulatedKVHit(prevV4, cur)
		if turn > 0 {
			warmPromptV4 += pt
			warmCachedV4 += ct
		}
		prevV4 = cur
		sessV4.CommitPrepared(prepared, `{"family":"tiling","hypothesis":"step","hashline_count":1}`)
	}

	warmHitPct := 100.0 * float64(warmCachedV4) / float64(warmPromptV4)
	if sessV4.Compactions() < 3 {
		t.Fatalf("expected >=3 epoch compactions over 50 turns with maxTurns=12, got %d", sessV4.Compactions())
	}
	if warmHitPct < 80.0 {
		t.Fatalf("expected high warm KV cache hit pct with epoch compaction, got %.2f%%", warmHitPct)
	}

	// Verify atomic save & load resume preserves epoch, compactions, and base.
	sessFile := filepath.Join(t.TempDir(), "session.json")
	if err := sessV4.Save(sessFile); err != nil {
		t.Fatalf("Save: %v", err)
	}
	restored, err := LoadPrefixSession(sessFile)
	if err != nil {
		t.Fatalf("LoadPrefixSession: %v", err)
	}
	if restored.Epoch() != sessV4.Epoch() || restored.Compactions() != sessV4.Compactions() || restored.TurnCount() != sessV4.TurnCount() {
		t.Fatalf("restored session mismatch: got epoch=%d comp=%d turns=%d", restored.Epoch(), restored.Compactions(), restored.TurnCount())
	}
	t.Logf("PrefixSession 50-turn EpochCompaction: warm_hit=%.2f%% compactions=%d epoch=%d", warmHitPct, sessV4.Compactions(), sessV4.Epoch())
}

type cancelAwareMockProposer struct {
	slowCalls atomic.Int32
	canceled  atomic.Int32
}

func (m *cancelAwareMockProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	if strings.Contains(req.PlanStepInstruction, "s2") {
		m.slowCalls.Add(1)
		select {
		case <-time.After(2 * time.Second):
			return ProposalResponse{Family: "slow", ParamOverrides: map[string]string{"BLOCK_M": "128"}}, nil
		case <-ctx.Done():
			m.canceled.Add(1)
			return ProposalResponse{}, ctx.Err()
		}
	}
	return ProposalResponse{
		Family:         "tiling",
		Hypothesis:     "big breakthrough",
		ParamOverrides: map[string]string{"BLOCK_M": "64"},
	}, nil
}

func TestV4DiscardedPrefetchInstantCancel(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "control.cu")
	_ = os.WriteFile(ctrl, []byte("#define BLOCK_M 32\n__global__ void k(float* a) { a[0] = BLOCK_M; }\n"), 0o644)

	script := filepath.Join(dir, "mock.sh")
	body := `#!/bin/sh
src=""
while [ $# -gt 0 ]; do
  case "$1" in --source) src="$2"; shift 2 ;; *) shift ;; esac
done
val=100; sig="s1"
if grep -q "BLOCK_M 64" "$src"; then val=70; sig="s2"; fi
printf '{"source_sha256":"","native_signature":"%s","correct":true,"samples_us":[%s.0,%s.1,%s.2,%s.0],"median_us":%s,"cold_protocol":{"pre_call_flushes":4},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1","backend":"mock","before_percent":0,"after_percent":0},"cache_dir":""}\n' "$sig" "$val" "$val" "$val" "$val" "$val"
`
	_ = os.WriteFile(script, []byte(body), 0o755)
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	prop := &cancelAwareMockProposer{}
	planner := &MockPlanner{
		Fn: func(_ ProposalRequest, _ int, _ string, _ []string) ExecutionPlan {
			return ExecutionPlan{
				Goal: "test cancel",
				Steps: []PlanStep{
					{StepID: "s1", Family: "tiling", Hypothesis: "win", Instruction: "set BLOCK_M 64"},
					{StepID: "s2", Family: "slow", Hypothesis: "discarded", Instruction: "slow step"},
				},
			}
		},
	}

	autoDay0 := false
	start := time.Now()
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:         ctrl,
		Cases:               []int{1},
		Budget:              2,
		PrefetchDepth:       1,
		OrchestratorMode:    "plan-execute",
		ReplanOnGainPct:     10.0,
		Proposer:            prop,
		Planner:             planner,
		Adapter:             &adapter.Runner{BridgeCmd: []string{"sh", script}},
		Verifier:            vc,
		OutputDir:           filepath.Join(dir, "out"),
		SkipT0:              true,
		SkipChampionConfirm: true,
		TimingMode:          "warm",
		AutoDay0Tune:        &autoDay0,
	})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if sum.Telemetry.SpeculativeCancels < 1 || prop.canceled.Load() < 1 {
		var rows []string
		for _, c := range sum.Candidates {
			rows = append(rows, fmt.Sprintf("%s(fam=%s,v=%s,gain=%.2f,valid=%t)", c.ID, c.Family, c.Verdict, c.SpeedupPct, c.Valid))
		}
		t.Fatalf("expected speculative prefetch cancel, got cands=%v cancels=%d canceled=%d", rows, sum.Telemetry.SpeculativeCancels, prop.canceled.Load())
	}
	if elapsed >= 1500*time.Millisecond {
		t.Fatalf("expected instant cancel (<1.5s, not 2s sleep), took %v", elapsed)
	}
	t.Logf("Discarded prefetch canceled cleanly in %v (SpeculativeCancels=%d)", elapsed, sum.Telemetry.SpeculativeCancels)
}

type abMockProposer struct {
	step         int
	useHashline  bool
	prevMessages []ChatMessage
	parentSrc    string
}

func (p *abMockProposer) Propose(_ context.Context, req ProposalRequest) (ProposalResponse, error) {
	i := p.step
	p.step++
	pt, ct := simulatedKVHit(p.prevMessages, req.Messages)
	p.prevMessages = req.Messages

	// Simulate realistic weak-model behaviors across 50 steps:
	// - ~20% gain proposals (new BLOCK_M value)
	// - ~40% regression proposals (bad value -> pruned at T1 in v4)
	// - ~15% indentation-drifted edits (rescued by AutoRepairEdits in v4)
	// - ~25% plateau / noop-like variants
	targetBlock := 32 + (i%10)*4
	fam := "tiling"
	if i%5 == 1 || i%5 == 2 {
		targetBlock = 900 + i // distinct regression signals so T1 prunes many unique bad candidates
		fam = "bad-tile"
	} else if i%5 == 3 {
		fam = "plateau"
		targetBlock = 32
	}

	var resp ProposalResponse
	if p.useHashline {
		// Compact hashline_edits (small output token footprint), anchored on current parent source.
		src := req.ParentSource
		if src == "" {
			src = p.parentSrc
		}
		lines := strings.Split(src, "\n")
		h := patch.ComputeLineHash(lines[0])
		resp = ProposalResponse{
			Family:     fam,
			Hypothesis: fmt.Sprintf("try %d", targetBlock),
			HashlineEdits: []patch.HashlineOp{
				{Op: "replace", StartLine: 1, StartHash: h, Content: fmt.Sprintf("#define BLOCK_M %d", targetBlock)},
			},
			OutputTokens: 28,
		}
	} else {
		// Verbose SEARCH/REPLACE echo + indentation drift every 7th step.
		src := req.ParentSource
		if src == "" {
			src = p.parentSrc
		}
		search := linesFirst(src)
		if i%7 == 0 {
			search = "    " + search
		}
		resp = ProposalResponse{
			Family:     fam,
			Hypothesis: fmt.Sprintf("try verbose tile replacement %d", targetBlock),
			Edits: []patch.EditOp{
				{Search: search, Replace: fmt.Sprintf("#define BLOCK_M %d", targetBlock)},
			},
			OutputTokens: 110,
		}
	}
	resp.InputTokens = pt
	resp.CachedPromptTokens = ct
	resp.TotalMs = 50
	return resp, nil
}

func linesFirst(s string) string {
	lines := strings.Split(s, "\n")
	if len(lines) == 0 {
		return ""
	}
	return lines[0]
}

func TestV4LongHorizon50StepAB(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	ctrlSrc := "#define BLOCK_M 32\n#define NUM_WARPS 2\n__global__ void k(float* a) {\n    a[0] = BLOCK_M + NUM_WARPS;\n}\n"
	ctrl := filepath.Join(dir, "control.cu")
	_ = os.WriteFile(ctrl, []byte(ctrlSrc), 0o644)

	script := filepath.Join(dir, "ab_adapter.sh")
	body := `#!/bin/sh
action="$1"; shift
src=""; cases=""
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2 ;;
    --cases) cases="$2"; shift 2 ;;
    --case) cases="$2"; shift 2 ;;
    *) shift ;;
  esac
done
val=100; sig=$(cksum "$src" | awk '{print $1}')
if grep -qE "BLOCK_M 9[0-9][0-9]" "$src"; then val=120;
elif grep -q "BLOCK_M 64" "$src"; then val=70;
elif grep -q "BLOCK_M 56" "$src"; then val=78;
elif grep -q "BLOCK_M 48" "$src"; then val=85;
elif grep -q "BLOCK_M 44" "$src"; then val=90;
elif grep -q "BLOCK_M 40" "$src"; then val=94;
elif grep -q "BLOCK_M 36" "$src"; then val=98;
elif grep -q "BLOCK_M 16" "$src"; then val=92;
elif grep -q "NUM_WARPS 4" "$src"; then val=88;
elif grep -q "NUM_WARPS 8" "$src"; then val=96;
fi
case "$action" in
  preflight-multi|measure-multi)
    printf '{"results":{'
    first=1
    IFS=,
    for c in $cases; do
      if [ "$first" -eq 0 ]; then printf ','; fi
      first=0
      printf '"%s":{"source_sha256":"","native_signature":"%s","correct":true,"samples_us":[%s.0,%s.1,%s.2,%s.0],"median_us":%s,"cold_protocol":{"pre_call_flushes":4},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1","backend":"mock","before_percent":0,"after_percent":0},"cache_dir":""}' "$c" "$sig" "$val" "$val" "$val" "$val" "$val"
    done
    printf '}}\n'
    ;;
  *)
    printf '{"source_sha256":"","native_signature":"%s","correct":true,"samples_us":[%s.0,%s.1,%s.2,%s.0],"median_us":%s,"cold_protocol":{"pre_call_flushes":4},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1","backend":"mock","before_percent":0,"after_percent":0},"cache_dir":""}\n' "$sig" "$val" "$val" "$val" "$val" "$val"
    ;;
esac
`
	_ = os.WriteFile(script, []byte(body), 0o755)
	ar := &adapter.Runner{BridgeCmd: []string{"sh", script}, SupportsMultiCase: true}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// Seed historical L2 episode + SQLite DB for v4 Bandit warm-start.
	memDir := filepath.Join(dir, "mem")
	memStore, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	defer memStore.Close()
	_, _ = memStore.AppendEpisode(memory.EpisodeInput{
		ID:      "hist-win-1",
		Family:  "tiling",
		Verdict: "GAIN",
		Summary: "prior tiling win",
	})
	db, err := store.Open(filepath.Join(dir, "v4.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// Run v3.1-style baseline (no Day-0 tune, no T1 prune, no AdaptiveT2, no long-horizon, verbose edits).
	autoOff := false
	prefixOn := true
	pBase := &abMockProposer{useHashline: false, parentSrc: ctrlSrc}
	sumBase, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:         ctrl,
		Cases:               []int{1, 2},
		Budget:              20,
		MaxRepairAttempts:   0,
		MaxSessionTurns:     8,
		Proposer:            pBase,
		Adapter:             ar,
		Verifier:            vc,
		OutputDir:           filepath.Join(dir, "out-base"),
		SkipT0:              true,
		SkipChampionConfirm: true,
		TimingMode:          "warm",
		DeviceIndices:       []int{1000 + int(lifecycleDevice.Add(1))},
		EnablePrefixSession: &prefixOn,
		AutoDay0Tune:        &autoOff,
	})
	if err != nil {
		t.Fatalf("baseline RunOptimize: %v", err)
	}

	// Run v4 full-stack (Day-0 tune, T1 prune, AdaptiveT2, hashline_edits, long-horizon evo+store, Bandit warm-start).
	autoOn := true
	pV4 := &abMockProposer{useHashline: true, parentSrc: ctrlSrc}
	sumV4, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:             ctrl,
		Cases:                   []int{1, 2},
		Budget:                  20,
		MaxRepairAttempts:       0,
		MaxSessionTurns:         8,
		Proposer:                pV4,
		Adapter:                 ar,
		Verifier:                vc,
		MemoryStore:             memStore,
		Store:                   db,
		CampaignID:              "v4-ab",
		OutputDir:               filepath.Join(dir, "out-v4"),
		SkipT0:                  true,
		SkipChampionConfirm:     true,
		TimingMode:              "warm",
		DeviceIndices:           []int{1000 + int(lifecycleDevice.Add(1))},
		EnablePrefixSession:     &prefixOn,
		AutoDay0Tune:            &autoOn,
		Day0MaxTrials:           6,
		T1PruneMaxRegressionPct: -2.0,
		T1PruneAuditRate:        0.0,
		AdaptiveT2:              true,
		EnableHashlineEdits:     true,
		EnableLongHorizon:       true,
	})
	if err != nil {
		t.Fatalf("v4 RunOptimize: %v", err)
	}

	t.Logf("AB_COMPARE base: gain=%.2f%% warm_hit=%.2f%% uncached_in=%d out_tok=%d t1_pruned=%d t2_saved=%d day0=%d zero_llm=%.1f%% warm_priors=%d sf_pairs=%d pb=%d plateau_esc=%d",
		sumBase.Best.SpeedupPct, sumBase.Telemetry.WarmPrefixCacheHitPct, sumBase.Telemetry.UncachedInputTokens, sumBase.Telemetry.TotalOutputTokens,
		sumBase.Telemetry.T1PrunedT2Skips, sumBase.Telemetry.T2ProcsSaved, sumBase.Telemetry.Day0TuneTrials, sumBase.Telemetry.ZeroLLMEvalPct,
		sumBase.Telemetry.BanditWarmPriorsLoaded, sumBase.Telemetry.SlowFastPairsSaved, sumBase.Telemetry.PlaybookBulletsApplied, sumBase.Telemetry.PlateauEscapes)
	t.Logf("AB_COMPARE v4  : gain=%.2f%% warm_hit=%.2f%% uncached_in=%d out_tok=%d t1_pruned=%d t2_saved=%d day0=%d zero_llm=%.1f%% warm_priors=%d sf_pairs=%d pb=%d plateau_esc=%d",
		sumV4.Best.SpeedupPct, sumV4.Telemetry.WarmPrefixCacheHitPct, sumV4.Telemetry.UncachedInputTokens, sumV4.Telemetry.TotalOutputTokens,
		sumV4.Telemetry.T1PrunedT2Skips, sumV4.Telemetry.T2ProcsSaved, sumV4.Telemetry.Day0TuneTrials, sumV4.Telemetry.ZeroLLMEvalPct,
		sumV4.Telemetry.BanditWarmPriorsLoaded, sumV4.Telemetry.SlowFastPairsSaved, sumV4.Telemetry.PlaybookBulletsApplied, sumV4.Telemetry.PlateauEscapes)

	if sumV4.Telemetry.TotalOutputTokens >= sumBase.Telemetry.TotalOutputTokens {
		t.Fatalf("expected v4 hashline_edits output tokens (%d) < baseline (%d)", sumV4.Telemetry.TotalOutputTokens, sumBase.Telemetry.TotalOutputTokens)
	}
	if sumV4.Telemetry.Day0TuneTrials == 0 || sumV4.Telemetry.ZeroLLMEvalPct <= 0 {
		t.Fatalf("expected v4 Day-0 zero-LLM tune trials > 0, got %+v", sumV4.Telemetry)
	}
	if sumV4.Telemetry.T1PrunedT2Skips == 0 || sumV4.Telemetry.T2ProcsSaved == 0 {
		t.Fatalf("expected v4 T1 pruning to skip T2 on regression proposals, got %+v", sumV4.Telemetry)
	}
	if sumV4.Telemetry.BanditWarmPriorsLoaded == 0 {
		t.Fatalf("expected v4 Bandit warm-start priors > 0, got %+v", sumV4.Telemetry)
	}
	if sumV4.Telemetry.SlowFastPairsSaved == 0 || sumV4.Telemetry.PlaybookBulletsApplied == 0 {
		t.Fatalf("expected v4 long-horizon store writes (SlowFastPair & Playbook), got %+v", sumV4.Telemetry)
	}
}

func TestV4SlidingWindowVsEpochCompaction100Steps(t *testing.T) {
	sys := strings.Repeat("immutable kernel rules, protocol, arch spec, and KB cards. ", 48)
	root := "#define BLOCK_M 32\n#define NUM_WARPS 2\n__global__ void k(float* a) {\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    a[i] = BLOCK_M + NUM_WARPS;\n}\n"

	// v3.1 sliding-window simulation (evict oldest pair every turn once len/2 > 24).
	base := []ChatMessage{
		{Role: "system", Content: sys},
		{Role: "user", Content: "## Baseline Source\n```\n" + root + "\n```"},
	}
	var histV3 []ChatMessage
	var prevV3 []ChatMessage
	var warmPromptV3, warmCachedV3, uncachedV3 int
	for turn := 0; turn < 100; turn++ {
		delta := fmt.Sprintf("it%02d parent=root fam=tiling\nLast: ok\nEmit minimal JSON only (no full-file source).", turn)
		cur := append(append([]ChatMessage(nil), base...), histV3...)
		cur = append(cur, ChatMessage{Role: "user", Content: delta})
		pt, ct := simulatedKVHit(prevV3, cur)
		if turn > 0 {
			warmPromptV3 += pt
			warmCachedV3 += ct
			uncachedV3 += pt - ct
		}
		prevV3 = cur
		histV3 = append(histV3, ChatMessage{Role: "user", Content: delta}, ChatMessage{Role: "assistant", Content: `{"family":"tiling","hypothesis":"step"}`})
		for len(histV3)/2 > 24 {
			histV3 = append([]ChatMessage(nil), histV3[2:]...)
		}
	}

	// v4 Block/Epoch compaction (maxTurns = 24).
	sessV4 := NewPrefixSessionWithOptions(sys, root, 4000, 24, true)
	var prevV4 []ChatMessage
	var warmPromptV4, warmCachedV4, uncachedV4 int
	for turn := 0; turn < 100; turn++ {
		delta := FormatCompactDelta(DeltaInput{Iteration: turn, ParentID: "root", Family: "tiling", LastOutcome: "ok"})
		cur := sessV4.SnapshotForTurn(delta)
		pt, ct := simulatedKVHit(prevV4, cur)
		if turn > 0 {
			warmPromptV4 += pt
			warmCachedV4 += ct
			uncachedV4 += pt - ct
		}
		prevV4 = cur
		sessV4.CommitTurn(delta, `{"family":"tiling","hypothesis":"step","hashline_count":1}`)
	}

	hitV3 := 100.0 * float64(warmCachedV3) / float64(warmPromptV3)
	hitV4 := 100.0 * float64(warmCachedV4) / float64(warmPromptV4)
	t.Logf("100-STEP KV COMPARE: v3.1_sliding warm_hit=%.2f%% uncached_in=%d | v4_epoch warm_hit=%.2f%% uncached_in=%d compactions=%d (%.2fx fewer uncached)",
		hitV3, uncachedV3, hitV4, uncachedV4, sessV4.Compactions(), float64(uncachedV3)/float64(maxInt(1, uncachedV4)))
	if hitV4 < 90.0 {
		t.Fatalf("expected v4 100-step warm KV hit >= 90%%, got %.2f%%", hitV4)
	}
	if uncachedV4 >= uncachedV3 {
		t.Fatalf("expected v4 uncached tokens (%d) < v3.1 sliding window (%d)", uncachedV4, uncachedV3)
	}
}
