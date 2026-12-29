package funnel

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestS23_CanonicalizePTXPreservesSameLineInstructionsAfterSemicolon(t *testing.T) {
	tmp := t.TempDir()
	p1 := filepath.Join(tmp, "a.ptx")
	p2 := filepath.Join(tmp, "b.ptx")
	_ = os.WriteFile(p1, []byte(".version 8.0\n.target sm_90\n.visible .entry k() {\n  ld.param.u64 %rd1, [p0]; add.u64 %rd1, %rd1, 4;\n  ret;\n}\n"), 0o644)
	_ = os.WriteFile(p2, []byte(".version 8.0\n.target sm_90\n.visible .entry k() {\n  ld.param.u64 %rd1, [p0]; add.u64 %rd1, %rd1, 8;\n  ret;\n}\n"), 0o644)

	h1, m1, err1 := ExtractCanonicalISA(p1, false)
	h2, m2, err2 := ExtractCanonicalISA(p2, false)
	if err1 != nil || err2 != nil || m1 != "ptx-canonical" || m2 != "ptx-canonical" {
		t.Fatalf("ExtractCanonicalISA failed: %v / %v (%s / %s)", err1, err2, m1, m2)
	}
	if h1 == h2 {
		t.Fatalf("PTX instructions after semicolon on the same line must not be stripped as comments")
	}
}

func TestS43_ShortCircuitPairsResourceLogsPerCase(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cliBin := buildCLIBin(t, repoRoot(t))
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.cu")
	cand := filepath.Join(tmp, "cand.cu")
	_ = os.WriteFile(ctrl, []byte("__global__ void k() {}\n"), 0o644)
	_ = os.WriteFile(cand, []byte("__global__ void k() { int x = 1; (void)x; }\n"), 0o644)

	// Case 1 has a 512B spill cliff in candidate; Case 2 is clean.
	// Using {cases} avoids compilePerCase while exercising per-case resource logs.
	compileScript := `src="$1"; out="$2"; case_id="$3"
cp "$src" "$out"
if grep -q "int x" "$src" && [ "$case_id" = "1" ]; then
  echo "ptxas info : Used 128 registers, 512 bytes spill stores, 512 bytes spill loads, 4096 bytes smem" >&2
else
  echo "ptxas info : Used 32 registers, 0 bytes spill stores, 0 bytes spill loads, 4096 bytes smem" >&2
fi`
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", compileScript, "sh", "{source}", "{artifact}", "{case}"},
		BenchCmd:   []string{"/bin/sh", "-c", `printf '{"samples_us":[10.0,10.0,10.0,10.0],"pre_call_flushes":4}\n'`},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}}

	maxSmem := uint64(65536)
	maxRegs := uint64(65536)
	maxT := uint64(2048)
	warp := uint64(32)
	arch := &verify.ArchSpec{WarpSize: &warp, MaxThreadsPerCU: &maxT, MaxRegsPerCU: &maxRegs, MaxSharedMemPerCUBytes: &maxSmem}

	rep, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1, 2},
		Adapter:       ar,
		Verifier:      vc,
		ArchSpec:      arch,
		OutputDir:     filepath.Join(tmp, "out"),
		SkipT0:        true,
		TimingMode:    "warm",
	})
	if err != nil {
		t.Fatalf("RunScreen: %v", err)
	}
	if rep.StageReached != "PREFLIGHT" || rep.ErrorStage != "resource_cliff" || rep.Passed {
		t.Fatalf("case 1 spill cliff must not be masked by case 2 clean log: %+v", rep)
	}
}

func TestS49_TruncateRowSyncsWallPairsWithDevicePairs(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	pairs := [][]float64{{100, 60}, {101, 61}, {99, 59}, {100, 60}, {102, 62}, {98, 58}}
	wall := [][]float64{{110, 70}, {111, 71}, {109, 69}, {110, 70}, {112, 72}, {108, 68}}
	row := map[string]any{
		"case":          1,
		"pairs_us":      pairs,
		"wall_pairs_us": wall,
		"schedule":      BalancedOrder(len(pairs)),
	}
	cut := truncateRow(row, 4)
	if wp, ok := cut["wall_pairs_us"].([][]float64); !ok || len(wp) != 4 {
		t.Fatalf("expected truncated wall_pairs_us len 4, got %T (%v)", cut["wall_pairs_us"], cut["wall_pairs_us"])
	}

	rawPairs := make([]any, len(pairs))
	rawWall := make([]any, len(wall))
	for i := range pairs {
		rawPairs[i] = []any{pairs[i][0], pairs[i][1]}
		rawWall[i] = []any{wall[i][0], wall[i][1]}
	}
	envProto := map[string]any{"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0}
	rec := ScreenRecord{
		Schema:  recordingSchema,
		ID:      "e-s49",
		Rule:    RuleStrict,
		Options: verify.VerdictOptions{FloorPct: 0.5, MinPairs: 3},
		Rows: []map[string]any{{
			"case":                       1,
			"correct":                    true,
			"timing_mode":                "warm",
			"control_native_signature":   "sig-ctrl",
			"candidate_native_signature": "sig-cand",
			"pairs_us":                   rawPairs,
			"wall_pairs_us":              rawWall,
			"schedule":                   []any{0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0},
			"environment_protocols": map[string]any{
				"control":   []any{envProto, envProto, envProto, envProto, envProto, envProto},
				"candidate": []any{envProto, envProto, envProto, envProto, envProto, envProto},
			},
		}},
		Passed: true,
	}
	rep, err := Replay(vc, []ScreenRecord{rec}, []ReplayPolicy{{Name: "look4", Rule: RuleStrict, SigmaMult: 2, FloorPct: 0.5, Looks: []int{4}}})
	if err != nil {
		t.Fatalf("Replay failed: %v", err)
	}
	if len(rep.Policies) != 1 || !rep.Policies[0].Outcomes[0].Passed {
		t.Fatalf("expected Replay look4 to pass with synced wall_pairs_us, got %+v", rep.Policies)
	}
}

func TestS52_ResidentCrossSlotClockDriftDowngradedInLiveGuardrailAndReplay(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// Live []map[string]any row with cross-slot SM clock drift (2000 -> 1500 MHz, 25% > 10%),
	// while each individual slot's before/after clock is constant (so Rust per-slot drift sees 0%).
	liveRow := map[string]any{
		"case":                       1,
		"correct":                    true,
		"timing_mode":                "warm",
		"control_native_signature":   "sig-ctrl",
		"candidate_native_signature": "sig-cand",
		"pairs_us":                   [][]float64{{100, 70}, {101, 71}, {99, 69}, {100, 70}},
		"schedule":                   BalancedOrder(4),
		"environment_protocols": map[string]any{
			"control": []map[string]any{
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 2000, "sm_clock_mhz_after": 2000},
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 2000, "sm_clock_mhz_after": 2000},
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 1500, "sm_clock_mhz_after": 1500},
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 1500, "sm_clock_mhz_after": 1500},
			},
			"candidate": []map[string]any{
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 2000, "sm_clock_mhz_after": 2000},
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 2000, "sm_clock_mhz_after": 2000},
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 1500, "sm_clock_mhz_after": 1500},
				{"schema": "kernel-agent-rsi-env/v1", "backend": "nvidia-smi", "before_percent": 0, "after_percent": 0, "sm_clock_mhz_before": 1500, "sm_clock_mhz_after": 1500},
			},
		},
	}
	if _, _, drifted := rowCrossSlotClockDrift(liveRow); !drifted {
		t.Fatalf("rowCrossSlotClockDrift must detect drift on live []map[string]any rows")
	}

	// JSON-decoded record for replay & rejudge.
	rawBytes, _ := json.Marshal(liveRow)
	var jsonRow map[string]any
	_ = json.Unmarshal(rawBytes, &jsonRow)
	rec := ScreenRecord{
		Schema:     recordingSchema,
		ID:         "e-s52",
		Rule:       RuleGuardrail,
		ResidentT2: true,
		Options:    verify.VerdictOptions{FloorPct: 0.5, MinPairs: 3},
		Rows:       []map[string]any{jsonRow},
		Passed:     false,
	}
	agg, verdicts, err := rejudge(vc, rec)
	if err != nil {
		t.Fatalf("rejudge failed: %v", err)
	}
	if agg.Pass() || len(verdicts) == 0 || verdicts[0].Verdict != "NOISY" {
		t.Fatalf("rejudge must downgrade resident cross-slot drift GAIN to NOISY, got agg=%+v verdicts=%+v", agg, verdicts)
	}
	if !strings.Contains(strings.Join(verdicts[0].Reasons, "; "), "cross-slot SM clock drift") {
		t.Fatalf("expected cross-slot SM clock drift reason, got %+v", verdicts[0].Reasons)
	}
	rep, err := Replay(vc, []ScreenRecord{rec}, []ReplayPolicy{{Name: "guardrail", Rule: RuleGuardrail, SigmaMult: 2, FloorPct: 0.5, GuardrailPct: 3.0, Looks: []int{4}}})
	if err != nil {
		t.Fatalf("Replay failed: %v", err)
	}
	if rep.Policies[0].Outcomes[0].Passed {
		t.Fatalf("Replay guardrail must not pass resident cross-slot clock drift: %+v", rep.Policies[0].Outcomes[0])
	}
}
