package funnel

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// scriptedAdapter times the control at 100us. The candidate gains 20% on every case, except that case 2
// moves around 100us with the given amplitude in runs of two, so the halves of 4 pairs disagree (NOISY). The log lists each
// measured process as "side:cases". The signature is taken from the "// sig=" line of the source.
func scriptedAdapter(t *testing.T, dir string, multi bool, case2 string, amplitude int) (*adapter.Runner, string) {
	t.Helper()
	log := filepath.Join(dir, "calls.log")
	script := filepath.Join(dir, "adapter.sh")
	body := fmt.Sprintf(`#!/bin/sh
action="$1"; shift
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2 ;;
    --cases|--case) cases="$2"; shift 2 ;;
    *) shift ;;
  esac
done
case "$src" in *control*) side=ctrl ;; *) side=cand ;; esac
sig=$(sed -n 's|^// sig=||p' "$src")
n=0
case "$action" in measure*)
  echo "$side:$cases" >> %[1]q
  n=$(($(cat "$0.$side.$cases" 2>/dev/null || echo 0) + 1)); echo "$n" > "$0.$side.$cases" ;;
esac
one() {
  us=100; ok=true
  if [ "$side" = cand ]; then
    us=80
    if [ "$1" = 2 ]; then
      case %[2]q in
        wobble) if [ $(((n + 2) / 2 %% 2)) = 0 ]; then us=$((100 - %[3]d)); else us=$((100 + %[3]d)); fi ;;
        noisy) if [ $(((n - 1) %% 9)) -lt 5 ]; then us=$((100 - %[3]d)); else us=$((100 + %[3]d)); fi ;;
        slow) us=110 ;;
        wrong) us=80; [ "$n" -gt 2 ] && ok=false ;;
      esac
    fi
  fi
  printf '{"source_sha256":"sha-%%s","native_signature":"%%s","correct":%%s,"samples_us":[%%s,%%s],"median_us":%%s,"cache_dir":"/tmp/%%s","cold_protocol":{"schema":"%[4]s","flush_bytes":1024,"samples":2,"pre_call_flushes":2,"aggregation":"median"},"environment_protocol":{"schema":"%[5]s","backend":"mock","before_percent":0,"after_percent":0}}' "$side" "$sig" $ok $us $us $us "$side"
}
case "$action" in
  *-multi)
    printf '{"results":{'; sep=""; IFS=,
    for c in $cases; do printf '%%s"%%s":' "$sep" "$c"; one "$c"; sep=,; done
    printf '}}\n' ;;
  *) one "$cases"; echo ;;
esac
`, log, case2, amplitude, adapter.ColdSchema, adapter.EnvironmentSchema)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return &adapter.Runner{BridgeCmd: []string{"sh", script}, SupportsMultiCase: multi}, log
}

func newVerifier(t *testing.T) *verify.Client {
	t.Helper()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { vc.Close() })
	return vc
}

var funnelParallelDev atomic.Int32

func nextFunnelDevice() int {
	return int(100 + funnelParallelDev.Add(1))
}

func scriptedScreen(t *testing.T, vc *verify.Client, multi bool, case2 string, amplitude int) (ScreenConfig, string) {
	t.Helper()
	dir := t.TempDir()
	ar, log := scriptedAdapter(t, dir, multi, case2, amplitude)
	ctrl, cand := filepath.Join(dir, "control.c"), filepath.Join(dir, "cand.c")
	_ = os.WriteFile(ctrl, []byte("int a;\n// sig=c0\n"), 0o644)
	_ = os.WriteFile(cand, []byte("int b;\n// sig=k1\n"), 0o644)
	return ScreenConfig{
		ControlPath: ctrl, CandidatePath: cand, Cases: []int{1, 2, 3},
		CaseWeights: map[int]float64{1: 10, 2: 1, 3: 10},
		Adapter:     ar, Verifier: vc, EpisodeID: "e1", DeviceIndex: nextFunnelDevice(),
		CacheFile: filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
		RecordFile: filepath.Join(dir, "recording.jsonl"),
		SkipT0:     true, PairedProcs: 4, FlushBytes: 1024,
	}, log
}

func readLog(t *testing.T, path string) []string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.Fields(string(b))
}

func TestGuardrailScreen(t *testing.T) {
	t.Parallel()
	vc := newVerifier(t)
	for _, multi := range []bool{false, true} {
		for _, tc := range []struct {
			case2      string
			amplitude  int
			strict     bool
			guardrail  bool
			extraPairs bool
		}{
			// 4 pairs are NOISY; the strict top-up to 8 pairs settles the case too.
			{"wobble", 2, true, true, true},
			{"slow", 0, false, false, false},
			{"wrong", 0, false, false, false},
			{"gain", 0, true, true, false},
		} {
			t.Run(fmt.Sprintf("multi=%t/%s", multi, tc.case2), func(t *testing.T) {
				cfg, _ := scriptedScreen(t, vc, multi, tc.case2, tc.amplitude)
				rep, err := RunScreen(cfg)
				if err != nil {
					t.Fatal(err)
				}
				if rep.Passed != tc.strict {
					t.Errorf("strict passed=%t, want %t: %s", rep.Passed, tc.strict, rep.Reason)
				}
				cfg, log := scriptedScreen(t, vc, multi, tc.case2, tc.amplitude)
				cfg.PromotionRule = RuleGuardrail
				ms, err := memory.Open(filepath.Join(t.TempDir(), "mem"), vc)
				if err != nil {
					t.Fatal(err)
				}
				defer ms.Close()
				cfg.MemoryStore = ms
				rep, err = RunScreen(cfg)
				if err != nil {
					t.Fatal(err)
				}
				if rep.EpisodeRecorded == "" {
					t.Error("the memory store refused the episode")
				}
				if rep.Aggregate == nil || rep.Aggregate.Guardrail == nil {
					t.Fatalf("no guardrail report: %+v", rep.Aggregate)
				}
				if rep.Passed != tc.guardrail {
					t.Errorf("guardrail passed=%t, want %t: %+v", rep.Passed, tc.guardrail, *rep.Aggregate.Guardrail)
				}
				pairs := map[string]int{}
				for i, v := range rep.Verdicts {
					id := fmt.Sprint(v.Case)
					pairs[id] = v.NPairs
					if n := len(rep.T2Rows[i]["schedule"].([]int)); n != 2*v.NPairs {
						t.Errorf("case %s: schedule of %d runs for %d pairs", id, n, v.NPairs)
					}
				}
				if pairs["1"] != 4 || pairs["3"] != 4 || (pairs["2"] > 4) != tc.extraPairs {
					t.Errorf("pairs per case = %v, extra pairs for case 2 wanted: %t", pairs, tc.extraPairs)
				}
				if tc.extraPairs && multi && !slices.Contains(readLog(t, log), "cand:2") {
					t.Error("the top-up did not run the undecided case alone")
				}
			})
		}
	}
}

func TestRecordingReplaysToTheSameDecision(t *testing.T) {
	t.Parallel()
	vc := newVerifier(t)
	for _, rule := range []string{RuleStrict, RuleGuardrail} {
		for _, case2 := range []string{"wobble", "slow", "wrong", "gain"} {
			cfg, _ := scriptedScreen(t, vc, true, case2, 2)
			cfg.PromotionRule = rule
			live, err := RunScreen(cfg)
			if err != nil || live.RecordingError != "" {
				t.Fatal(err, live.RecordingError)
			}
			confirm := cfg
			confirm.Confirmation = true
			if _, err := RunScreen(confirm); err != nil {
				t.Fatal(err)
			}
			recs, err := LoadRecording(cfg.RecordFile)
			if err != nil {
				t.Fatal(err)
			}
			if len(recs) != 2 || recs[0].Passed != live.Passed || recs[0].ID != "e1" || recs[0].CandidateSHA256 == "" {
				t.Fatalf("records = %+v", recs)
			}
			rep, err := Replay(vc, recs, DefaultReplayPolicies())
			if err != nil {
				t.Fatal(err)
			}
			if len(rep.Mismatches) != 0 {
				t.Errorf("%s/%s: replay = %+v", rule, case2, rep)
			}
			for _, p := range rep.Policies {
				out := p.Outcomes[0]
				if p.Screens != 1 || out.Confirmed == nil {
					t.Errorf("%s/%s/%s: %+v", rule, case2, p.Policy.Name, p)
				}
				if p.Policy.Rule == rule && out.Passed != live.Passed {
					t.Errorf("%s/%s: replay passed=%t, live %t (%s)", rule, case2, out.Passed, live.Passed, out.Reason)
				}
			}
			old, err := LoadRecording(filepath.Join(cfg.OutputDir, "paired.json"))
			if err != nil || len(old) != 1 {
				t.Fatal(err, len(old))
			}
			if _, err := Replay(vc, old, DefaultReplayPolicies()); err != nil {
				t.Errorf("paired.json: %v", err)
			}
		}
	}
}

func TestRecordingFailureIsReported(t *testing.T) {
	t.Parallel()
	cfg, _ := scriptedScreen(t, newVerifier(t), true, "gain", 0)
	cfg.RecordFile = t.TempDir() // a directory cannot be opened for writing
	rep, err := RunScreen(cfg)
	if err != nil || !rep.Passed || rep.RecordingError == "" {
		t.Fatalf("err=%v passed=%t recording error=%q", err, rep.Passed, rep.RecordingError)
	}
}

func TestIdenticalBinaryReusesT2(t *testing.T) {
	t.Parallel()
	vc := newVerifier(t)
	cfg, log := scriptedScreen(t, vc, true, "gain", 0)
	cfg.ResultCacheFile = filepath.Join(filepath.Dir(cfg.CacheFile), "t2.json")
	first, err := RunScreen(cfg)
	if err != nil || !first.Passed || first.ReusedFrom != "" {
		t.Fatalf("first screen: %v %+v", err, first)
	}
	screen := func(src string, change func(*ScreenConfig)) (ScreenReport, int) {
		t.Helper()
		c := cfg
		c.EpisodeID = "e2"
		c.CandidatePath = filepath.Join(filepath.Dir(cfg.CandidatePath), "cand2.c")
		_ = os.WriteFile(c.CandidatePath, []byte(src), 0o644)
		if change != nil {
			change(&c)
		}
		before := len(readLog(t, log))
		rep, err := RunScreen(c)
		if err != nil {
			t.Fatal(err)
		}
		return rep, len(readLog(t, log)) - before
	}
	const same, other = "int other;\n// sig=k1\n", "int other;\n// sig=k2\n"
	rep, calls := screen(same, nil)
	if rep.ReusedFrom != "e1" || !rep.Passed || rep.StageReached != "T2" || len(rep.Verdicts) != 3 || calls != 1 {
		t.Errorf("same binary: %d timing processes, %+v", calls, rep)
	}
	for name, change := range map[string]func(*ScreenConfig){
		"other rule":    func(c *ScreenConfig) { c.PromotionRule = RuleGuardrail },
		"other seed":    func(c *ScreenConfig) { c.Seed = 7 },
		"other weights": func(c *ScreenConfig) { c.CaseWeights = nil },
		"no cache":      func(c *ScreenConfig) { c.ResultCacheFile = "" },
	} {
		if rep, calls := screen(same, change); rep.ReusedFrom != "" || calls < 9 {
			t.Errorf("%s: reused from %q after %d processes", name, rep.ReusedFrom, calls)
		}
	}
	if rep, _ := screen(other, nil); rep.ReusedFrom != "" {
		t.Error("another binary reused the result")
	}
}

func TestNoisyResultIsNotReused(t *testing.T) {
	t.Parallel()
	// Verify true NOISY verdict (HasNoisy=true, HasBad=false) is not cached/reused.
	t.Run("noisy_drift", func(t *testing.T) {
		t.Parallel()
		cfg, _ := scriptedScreen(t, newVerifier(t), true, "noisy", 40)
		cfg.PairedProcs = 8
		cfg.ResultCacheFile = filepath.Join(filepath.Dir(cfg.CacheFile), "t2-noisy.json")
		for i := range 2 {
			rep, err := RunScreen(cfg)
			if err != nil {
				t.Fatalf("run %d: err=%v", i, err)
			}
			if rep.StageReached != "T2" || rep.Passed || rep.ReusedFrom != "" {
				t.Fatalf("run %d: expected uncached non-passing T2 NOISY, got stage=%q passed=%v reused=%q", i, rep.StageReached, rep.Passed, rep.ReusedFrom)
			}
			if rep.Aggregate == nil || !rep.Aggregate.HasNoisy || rep.Aggregate.HasBad {
				t.Fatalf("run %d: expected HasNoisy=true and HasBad=false (so HasNoisy branch is isolated), got agg=%+v verdicts=%+v", i, rep.Aggregate, rep.Verdicts)
			}
		}
	})
	// Preserve check that INCORRECT (HasBad=true) is also never reused.
	t.Run("incorrect_wrong", func(t *testing.T) {
		t.Parallel()
		cfg, _ := scriptedScreen(t, newVerifier(t), true, "wrong", 0)
		cfg.ResultCacheFile = filepath.Join(filepath.Dir(cfg.CacheFile), "t2-wrong.json")
		for i := range 2 {
			if rep, err := RunScreen(cfg); err != nil || rep.ReusedFrom != "" {
				t.Fatalf("run %d: err=%v reused=%q", i, err, rep.ReusedFrom)
			}
		}
	})
}

// TestGuardrailErrorRates simulates 6 cases with a shared drift per process and noise per case.
func TestGuardrailErrorRates(t *testing.T) {
	t.Parallel()
	const cases, trials = 6, 300
	base := verify.VerdictOptions{FloorPct: 0.5, MinPairs: 3, FWERComparisons: cases}
	null := [cases]float64{1, 1, 1, 1, 1, 1}
	gain := [cases]float64{0.85, 0.85, 0.85, 0.85, 0.85, 0.99}
	hidden := [cases]float64{0.85, 0.85, 0.85, 0.85, 0.85, 1.05} // 5% slower on one case
	for _, tc := range []struct {
		name     string
		seed     int64
		effect   [cases]float64
		sd, bad  float64
		min, max int // allowed guardrail passes
	}{
		{"no effect", 1, null, 0.01, 0.01, 0, 3},
		{"no effect, one noisy case", 2, null, 0.01, 0.04, 0, 3},
		{"hidden 5% regression", 3, hidden, 0.01, 0.01, 0, 3},
		{"hidden 5% regression in a noisy case", 4, hidden, 0.01, 0.03, 0, 6},
		{"real gain", 5, gain, 0.01, 0.01, trials * 9 / 10, trials},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			vc := newVerifier(t)
			rng := rand.New(rand.NewSource(tc.seed))
			var strict, guard int
			for range trials {
				var drift [16][2]float64
				for p := range drift {
					drift[p] = [2]float64{rng.NormFloat64() * tc.sd / 2, rng.NormFloat64() * tc.sd / 2}
				}
				var full [cases][][]float64
				for c := range cases {
					s := tc.sd
					if c == cases-1 {
						s = tc.bad
					}
					for p := range drift {
						full[c] = append(full[c], []float64{
							100 * (1 + drift[p][0] + rng.NormFloat64()*s),
							100 * tc.effect[c] * (1 + drift[p][1] + rng.NormFloat64()*s),
						})
					}
				}
				ids := []int{0, 1, 2, 3, 4, 5}
				have := [cases]int{}
				grow := func(which []int, pairs int) error {
					for _, c := range which {
						have[c] = pairs
					}
					return nil
				}
				judge := func(opts verify.VerdictOptions) ([]map[string]any, []verify.VerdictResult) {
					var rows []map[string]any
					for c := range cases {
						rows = append(rows, simRow(c, full[c][:have[c]]))
					}
					vres, err := vc.Verdict(rows, opts)
					if err != nil {
						t.Fatal(err)
					}
					return rows, vres.Verdicts
				}
				_ = grow(ids, 4)
				_, verdicts := judge(base)
				if AggregateVerdicts(verdicts, nil).Pass() {
					strict++
				}
				targets := guardrailTargets(4, 16)
				opts := guardrailOptions(base, len(targets))
				g, err := guardrailLooks(targets, ids, func() (GuardrailReport, error) {
					rows, verdicts := judge(opts)
					return evaluateGuardrail(rows, verdicts, nil, "", 3, opts, len(targets)), nil
				}, grow)
				if err != nil {
					t.Fatal(err)
				}
				if g.Passed {
					guard++
				}
			}
			t.Logf("%-38s strict %3d/%d  guardrail %3d/%d", tc.name, strict, trials, guard, trials)
			if guard < tc.min || guard > tc.max {
				t.Errorf("%s: guardrail passed %d of %d, want %d..%d", tc.name, guard, trials, tc.min, tc.max)
			}
		})
	}
}

func simRow(id int, pairs [][]float64) map[string]any {
	cold := map[string]any{"schema": adapter.ColdSchema, "flush_bytes": 1024, "samples": 2, "pre_call_flushes": 2, "aggregation": "median"}
	env := map[string]any{"schema": adapter.EnvironmentSchema, "backend": "mock", "before_percent": 0, "after_percent": 0}
	rep := func(v map[string]any) []any {
		out := make([]any, len(pairs))
		for i := range out {
			out[i] = v
		}
		return out
	}
	return map[string]any{
		"case": id, "mode": "public", "timing_mode": "cold", "evidence_schema": "kernel-agent-rsi-paired/v1",
		"control_source_sha256": "a", "candidate_source_sha256": "b", "control_cache_dir": "/tmp/a", "candidate_cache_dir": "/tmp/b",
		"control_native_signature": "sa", "candidate_native_signature": "sb",
		"native_changed_between_preflight_and_timing": false, "native_preflight_passed": true, "correct": true,
		"schedule": BalancedOrder(len(pairs)), "pairs_us": pairs,
		"cold_protocols":        map[string]any{"control": rep(cold), "candidate": rep(cold)},
		"environment_protocols": map[string]any{"control": rep(env), "candidate": rep(env)},
	}
}

// Regression: a top-up of a single case left the multi-case path, where {cases} has no value.
func TestSingleCaseTopUpStaysOnTheMultiCasePath(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	log := filepath.Join(dir, "log")
	bench := fmt.Sprintf(`echo "bench $2" >> %[1]q
n=$(($(cat %[1]q.n 2>/dev/null || echo 0) + 1)); echo $n > %[1]q.n
out=""; for c in $(echo "$2" | tr , ' '); do
  us=100; if grep -q cand "$1"; then us=80; [ $c = 2 ] && { if [ $((n %% 4)) -lt 2 ]; then us=98; else us=102; fi; }; fi
  out="$out${out:+,}\"$c\":{\"samples_us\":[$us,$us],\"pre_call_flushes\":2}"
done; printf '{"cases":{%%s}}\n' "$out"`, log)
	spec := adapter.CmdAdapterSpec{
		CompileCmd:    []string{"/bin/sh", "-c", fmt.Sprintf(`case "$3" in *cases*) exit 1 ;; esac; echo "compile $3" >> %q; cp "$1" "$2"`, log), "sh", "{source}", "{artifact}", "{cases}"},
		BenchMultiCmd: []string{"/bin/sh", "-c", bench, "sh", "{source}", "{cases}"},
		BenchCmd:      []string{"/bin/sh", "-c", fmt.Sprintf(`echo single >> %q; exit 1`, log)},
	}
	raw, _ := json.Marshal(spec)
	specPath, ctrl, cand := filepath.Join(dir, "spec.json"), filepath.Join(dir, "a.c"), filepath.Join(dir, "b.c")
	for path, body := range map[string][]byte{specPath: raw, ctrl: []byte("ctrl\n"), cand: []byte("cand\n")} {
		if err := os.WriteFile(path, body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	rep, err := RunScreen(ScreenConfig{
		ControlPath: ctrl, CandidatePath: cand, Cases: []int{1, 2, 3}, CaseWeights: map[int]float64{1: 10, 2: 1, 3: 10},
		Adapter:  &adapter.Runner{BridgeCmd: []string{buildCLIBin(t, repoRoot(t)), "adapter-cmd", "--spec", specPath}, SupportsMultiCase: true},
		Verifier: newVerifier(t), OutputDir: filepath.Join(dir, "out"), SkipT0: true, PairedProcs: 4, PairedSamples: 2,
		TimingMode: "warm", PromotionRule: RuleGuardrail, DeviceIndex: nextFunnelDevice(),
	})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(log)
	got := string(b)
	if !strings.Contains(got, "bench 2\n") || strings.Contains(got, "single") || strings.Count(got, "compile 1,2,3") != 2 || strings.Count(got, "compile") != 2 {
		t.Errorf("log:\n%s", got)
	}
	if rep.StageReached != "T2" || rep.Aggregate.HasBad {
		t.Errorf("report: %+v", rep.Aggregate)
	}
}

func TestReplayKeepsPhysicsVeto(t *testing.T) {
	t.Parallel()
	vc := newVerifier(t)
	cfg, _ := scriptedScreen(t, vc, true, "gain", 0)
	cfg.CaseSpecs = map[int]CasePhysicsSpec{1: {Bytes: 1 << 30, BandwidthGbps: 1}} // 80us is impossible
	live, err := RunScreen(cfg)
	if err != nil || live.Passed {
		t.Fatalf("err=%v passed=%t", err, live.Passed)
	}
	recs, err := LoadRecording(cfg.RecordFile)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := Replay(vc, recs, DefaultReplayPolicies())
	if err != nil || len(rep.Mismatches) != 0 {
		t.Fatal(err, rep.Mismatches)
	}
	for _, p := range rep.Policies {
		if p.Passed != 0 {
			t.Errorf("%s overrode CHECK_MEASUREMENT", p.Policy.Name)
		}
	}
}

func TestGuardrailPassCountsAsAuditFalseNegative(t *testing.T) {
	t.Parallel()
	s := &screenRun{t1Rejected: true}
	hasGain, hasBad := s.applyAggregate(Aggregate{GainPct: 17, Guardrail: &GuardrailReport{Passed: true}})
	if !hasGain || hasBad || s.rep.PromotionStats.AuditFalseNegatives != 1 {
		t.Errorf("gain=%t bad=%t stats=%+v", hasGain, hasBad, s.rep.PromotionStats)
	}
}

func TestBrokenScreenIsNotRecorded(t *testing.T) {
	t.Parallel()
	cfg, _ := scriptedScreen(t, newVerifier(t), true, "gain", 0)
	cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"false"}}
	if _, err := RunScreen(cfg); err == nil {
		t.Fatal("expected an error")
	}
	if _, err := os.Stat(cfg.RecordFile); err == nil {
		t.Error("a broken screen was recorded")
	}
}
