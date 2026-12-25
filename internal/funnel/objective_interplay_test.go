package funnel

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// pairRow builds a row whose candidate/control ratio wobbles a little around the given ratio.
func pairRow(id int, control, ratio float64) map[string]any {
	pairs := make([][]float64, 0, 8)
	for i := range 8 {
		wobble := 1 + 0.001*float64(i%2)
		pairs = append(pairs, []float64{control, control * ratio * wobble})
	}
	return map[string]any{"case": id, "pairs_us": pairs}
}

func TestGuardrailJudgesTheConfiguredObjective(t *testing.T) {
	// The large case is 1% slower and the small one 40% faster: total time loses, geomean gains.
	rows := []map[string]any{pairRow(1, 10000, 1.01), pairRow(2, 10, 0.6)}
	verdicts := []verify.VerdictResult{{Case: 1, Verdict: "GAIN"}, {Case: 2, Verdict: "GAIN"}}
	if g := evaluateGuardrail(rows, verdicts, nil, "total_time", 3, verify.VerdictOptions{}, 1); g.Passed || g.PrimaryGainPct >= 0 {
		t.Errorf("total_time: passed=%t gain=%.2f, want a rejected loss", g.Passed, g.PrimaryGainPct)
	}
	g := evaluateGuardrail(rows, verdicts, nil, "geomean", 3, verify.VerdictOptions{}, 1)
	if !g.Passed || g.PrimaryGainPct < 21 || g.PrimaryGainPct > 23 { // 1 - sqrt(1.01*0.6) = 22.2%
		t.Errorf("geomean: passed=%t gain=%.2f (%s), want a pass near 22%%", g.Passed, g.PrimaryGainPct, g.Reason)
	}
	// Weights: the slow case counts 99 times, so the geomean gain is not there any more.
	if g := evaluateGuardrail(rows, verdicts, map[int]float64{1: 99, 2: 1}, "geomean", 3, verify.VerdictOptions{}, 1); g.Passed {
		t.Errorf("weighted geomean passed with gain %.2f", g.PrimaryGainPct)
	}
}

func TestReuseKeyCoversObjectiveAndTimingPath(t *testing.T) {
	key := func(change func(*ScreenConfig)) string {
		cfg := ScreenConfig{ResultCacheFile: "x", Cases: []int{1}}
		change(&cfg)
		return (&screenRun{cfg: cfg, candSigs: map[int]string{1: "k"}}).reuseKey()
	}
	base := key(func(*ScreenConfig) {})
	if base == "" {
		t.Fatal("no key")
	}
	if key(func(c *ScreenConfig) { c.ObjectiveMode = "geomean" }) == base {
		t.Error("a geomean decision would be reused for total time")
	}
	if key(func(c *ScreenConfig) { c.ResidentT2, c.T1Resident = true, &adapter.ResidentWorker{} }) == base {
		t.Error("a resident timing would be reused for a fresh-process timing")
	}
}

func TestReplayUsesTheRecordedObjective(t *testing.T) {
	vc := newVerifier(t)
	for _, rule := range []string{RuleStrict, RuleGuardrail} {
		cfg, _ := scriptedScreen(t, vc, true, "gain", 0)
		cfg.ObjectiveMode, cfg.PromotionRule = "geomean", rule
		rep, err := RunScreen(cfg)
		if err != nil || !rep.Passed || rep.Aggregate.ObjectiveMode != "geomean" {
			t.Fatalf("%s: %+v err=%v", rule, rep, err)
		}
		recs, err := LoadRecording(cfg.RecordFile)
		if err != nil || len(recs) != 1 || recs[0].ObjectiveMode != "geomean" {
			t.Fatalf("%s: recording %+v err=%v", rule, recs, err)
		}
		out, err := Replay(vc, recs, DefaultReplayPolicies())
		if err != nil || len(out.Mismatches) != 0 {
			t.Fatalf("%s: mismatches %v err=%v", rule, out.Mismatches, err)
		}
	}
}

// A dead resident worker makes T2 fall back to fresh processes. Top-ups must stay there: mixing
// both paths in one paired series would compare different protocols.
func TestTopUpAfterResidentFallbackUsesFreshProcesses(t *testing.T) {
	cfg, log := scriptedScreen(t, newVerifier(t), true, "gain", 0)
	cfg.ResidentT2 = true
	cfg.T1Resident = &adapter.ResidentWorker{}
	if err := cfg.withDefaults(); err != nil {
		t.Fatal(err)
	}
	s := &screenRun{cfg: cfg, cacheRoot: t.TempDir(), unlock: func() {}, residentT2: true, multiT2: true, schedule: BalancedOrder(2)}
	if err := s.pairedResidentMultiCase(); err != nil {
		t.Fatal(err)
	}
	if err := s.timeExtra(BalancedOrderOffset(2, 4)); err != nil {
		t.Fatalf("top-up after the fallback: %v", err)
	}
	calls := readLog(t, log)
	if len(calls) != 8 || !strings.HasSuffix(calls[7], ":1,2,3") {
		t.Fatalf("want 8 fresh multi-case processes, got %v", calls)
	}
}

// ResidentT2 probes GPU telemetry via internal/probe on both noop and real monitors; if the
// resident worker fails, both paths attempt ResidentT2 once and fall back cleanly to fresh processes.
func TestResidentT2SupportsMonitorsAndFallsBackCleanly(t *testing.T) {
	requests := func(monitor string) int {
		log := filepath.Join(t.TempDir(), "requests.log")
		cfg, _ := scriptedScreen(t, newVerifier(t), true, "gain", 0)
		cfg.ResidentT2, cfg.Monitor = true, monitor
		cfg.T1Resident = &adapter.ResidentWorker{Cmd: []string{"sh", "-c", `while read -r l; do echo x >> "$0"; echo '{"ok":false}'; done`, log}}
		defer cfg.T1Resident.Close()
		rep, err := RunScreen(cfg)
		if err != nil || !rep.Passed {
			t.Fatalf("%s: passed=%t reason=%q err=%v", monitor, rep.Passed, rep.Reason, err)
		}
		b, err := os.ReadFile(log)
		if err != nil {
			t.Fatal(err)
		}
		return strings.Count(string(b), "x")
	}
	if noop, mock := requests("noop"), requests("mock"); noop != mock || noop == 0 {
		t.Errorf("requests: noop=%d mock=%d, want equal non-zero attempts on both monitors", noop, mock)
	}
}

func wrapAdapterRejectingLivePID(t *testing.T, orig *adapter.Runner, pidFile string) *adapter.Runner {
	t.Helper()
	guard := filepath.Join(t.TempDir(), "guard.sh")
	var quoted []string
	for _, tok := range orig.BridgeCmd {
		quoted = append(quoted, "'"+strings.ReplaceAll(tok, "'", "'\\''")+"'")
	}
	script := "#!/bin/sh\n" +
		"if [ -f '" + pidFile + "' ]; then\n" +
		"  pid=$(cat '" + pidFile + "')\n" +
		"  if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; then\n" +
		"    echo \"resident worker $pid still alive during subprocess adapter call\" >&2\n" +
		"    exit 97\n" +
		"  fi\n" +
		"fi\n" +
		"exec " + strings.Join(quoted, " ") + " \"$@\"\n"
	if err := os.WriteFile(guard, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cp := *orig
	cp.BridgeCmd = []string{guard}
	return &cp
}

func TestNonResidentT2AndT1FallbackCloseLiveResidentBeforeSubprocess(t *testing.T) {
	t.Run("t1_fallback_closes_live_resident", func(t *testing.T) {
		dir := t.TempDir()
		pidFile := filepath.Join(dir, "worker.pid")
		cfg, _ := scriptedScreen(t, newVerifier(t), true, "gain", 0)
		cfg.ResidentT2 = false
		cfg.Adapter = wrapAdapterRejectingLivePID(t, cfg.Adapter, pidFile)
		cfg.T1Resident = &adapter.ResidentWorker{
			Cmd: []string{"sh", "-c", `echo $$ > "$0"; while read -r _; do echo '{"ok":false,"error":"simulated resident OOM"}'; done`, pidFile},
		}
		defer cfg.T1Resident.Close()
		rep, err := RunScreen(cfg)
		if err != nil || !rep.Passed {
			t.Fatalf("t1 fallback screen failed: passed=%t reason=%q err=%v", rep.Passed, rep.Reason, err)
		}
	})

	t.Run("non_resident_t2_closes_live_t1_resident", func(t *testing.T) {
		dir := t.TempDir()
		pidFile := filepath.Join(dir, "worker.pid")
		workerPy := writeResidentWorkerForFunnel(t, dir, 60.0)
		cfg, _ := scriptedScreen(t, newVerifier(t), true, "gain", 0)
		cfg.ResidentT2 = false
		cfg.Adapter = wrapAdapterRejectingLivePID(t, cfg.Adapter, pidFile)
		cfg.T1Resident = &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
		defer cfg.T1Resident.Close()
		rep, err := RunScreen(cfg)
		if err != nil || !rep.Passed {
			t.Fatalf("non-resident T2 screen failed: passed=%t reason=%q err=%v", rep.Passed, rep.Reason, err)
		}
	})
}
