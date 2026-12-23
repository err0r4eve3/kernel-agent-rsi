package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// shellAdapter builds an adapter-cmd runner from shell snippets. $1 is the source, $2 the artifact.
func shellAdapter(t *testing.T, dir, compile, check, bench string) *adapter.Runner {
	t.Helper()
	sh := func(body string) []string {
		return []string{"/bin/sh", "-c", body, "sh", "{source}", "{artifact}"}
	}
	spec := adapter.CmdAdapterSpec{CompileCmd: sh(compile), BenchCmd: sh(bench), StructuredErrors: true, TimeoutSec: 20}
	if check != "" {
		spec.CheckCmd = sh(check)
	}
	raw, _ := json.Marshal(spec)
	path := filepath.Join(dir, "spec.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return &adapter.Runner{BridgeCmd: []string{buildCLIForSearch(t), "adapter-cmd", "--spec", path}}
}

func benchUs(cond string) string {
	return cond + ` printf '{"samples_us":[%s.0,%s.1,%s.2,%s.0],"pre_call_flushes":4}\n' $us $us $us $us`
}

func fileLines(t *testing.T, path string) []string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.Split(strings.TrimSpace(string(b)), "\n")
}

func searchVerifier(t *testing.T) *verify.Client {
	t.Helper()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

const wideParent = "l1\nalpha=0\nl2\nbeta=0\nl3\ngamma=0\nl4\ndelta=0\nl5\n"

func batchCheckAdapter(t *testing.T, dir, check string) *adapter.Runner {
	t.Helper()
	spec := adapter.CmdAdapterSpec{
		CompileCmd:       []string{"/bin/sh", "-c", `cp "$1" "$2"`, "sh", "{source}", "{artifact}"},
		CheckMultiCmd:    []string{"/bin/sh", "-c", check, "sh", "{source}", "{cases}"},
		BenchCmd:         []string{"/bin/sh", "-c", `printf '{"samples_us":[100.0,100.1,100.2,100.0],"pre_call_flushes":4}\n'`},
		StructuredErrors: true, TimeoutSec: 20,
	}
	raw, _ := json.Marshal(spec)
	path := filepath.Join(dir, "multi.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return &adapter.Runner{BridgeCmd: []string{buildCLIForSearch(t), "adapter-cmd", "--spec", path}, SupportsMultiCase: true}
}

func TestWrongEditIsIsolatedForTheRepair(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		tests int
		multi bool
	}{{8, false}, {8, true}, {0, false}} {
		tests := tc.tests
		tmp := t.TempDir()
		ctrl := filepath.Join(tmp, "ctrl.txt")
		_ = os.WriteFile(ctrl, []byte(wideParent), 0o644)
		// Only gamma=1 breaks the result.
		ar := shellAdapter(t, tmp, `cp "$1" "$2"`, `if grep -q gamma=1 "$1"; then echo "mismatch at 7" >&2; exit 1; fi`, benchUs("us=100;"))
		cases := []int{1}
		if tc.multi { // only case 2 is wrong, but the batch check blames every case
			cases = []int{1, 2}
			ar = batchCheckAdapter(t, tmp, `case "$2" in *2*) if grep -q gamma=1 "$1"; then echo "mismatch at 7" >&2; exit 1; fi ;; esac`)
		}
		var repair ProposalRequest
		mock := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
			src := strings.ReplaceAll(wideParent, "=0", "=1")
			if req.RepairAttempt > 0 {
				repair = req
				src = strings.Replace(src, "gamma=1", "gamma=2", 1)
			}
			return ProposalResponse{Family: "f", CandidateSource: src}
		}}
		sum, err := RunOptimize(context.Background(), OptimizeConfig{
			ControlPath: ctrl, Cases: cases, Strategy: StrategyHillClimb, Budget: 1, MaxRepairAttempts: 1,
			Proposer: mock, Adapter: ar, Verifier: searchVerifier(t), OutputDir: filepath.Join(tmp, "opt"), SkipT0: true,
			PairedProcs: 2, PairedSamples: 4, DeviceIndices: []int{1000 + int(lifecycleDevice.Add(1))}, TimingMode: "warm", DdminMaxTests: tests,
		})
		if err != nil {
			t.Fatal(err)
		}
		if sum.RepairTries != 1 || !strings.Contains(repair.DiagnosticTrace, "mismatch at 7") {
			t.Fatalf("tries=%d diag=%q", sum.RepairTries, repair.DiagnosticTrace)
		}
		tel := sum.Telemetry
		if tests == 0 {
			if tel.IsolationChecks != 0 || strings.Contains(repair.DiagnosticTrace, "fault isolation") {
				t.Errorf("isolation ran while disabled: %+v", tel)
			}
			continue
		}
		for _, want := range []string{"1 of 4 changes", "+gamma=1", "The other 3 change(s)", "parent line 6"} {
			if !strings.Contains(repair.DiagnosticTrace, want) {
				t.Errorf("repair diagnostic lacks %q:\n%s", want, repair.DiagnosticTrace)
			}
		}
		if strings.Contains(repair.DiagnosticTrace, "alpha=1") || tel.IsolatedFailures != 1 || tel.IsolationChecks < 3 || tel.IsolationChecks > tests {
			t.Errorf("checks=%d isolated=%d\n%s", tel.IsolationChecks, tel.IsolatedFailures, repair.DiagnosticTrace)
		}
	}
}

func TestReusedResultStillGetsAFreshConfirmation(t *testing.T) {
	tmp := t.TempDir()
	ctrl, log := filepath.Join(tmp, "ctrl.txt"), filepath.Join(tmp, "bench.log")
	_ = os.WriteFile(ctrl, []byte("ctrl\n"), 0o644)
	// The binary drops "note" lines, so both candidates compile to the same one.
	ar := shellAdapter(t, tmp, `grep -v note "$1" > "$2"`, "",
		fmt.Sprintf(`cat "$2" | head -1 >> %q; `, log)+benchUs(`if grep -q fast "$2"; then us=80; else us=100; fi;`))
	n := 0
	mock := &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
		n++
		return ProposalResponse{Family: "f", CandidateSource: fmt.Sprintf("fast\nnote %d\n", n)}
	}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath: ctrl, Cases: []int{1}, Strategy: StrategyHillClimb, Budget: 2,
		Proposer: mock, Adapter: ar, Verifier: searchVerifier(t), OutputDir: filepath.Join(tmp, "opt"), SkipT0: true,
		PairedProcs: 4, PairedSamples: 4, TimingMode: "warm", ReuseResults: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if sum.Telemetry.ResultReuses != 1 || !sum.Telemetry.ChampionConfirmed {
		t.Fatalf("telemetry: %+v", sum.Telemetry)
	}
	recs, err := funnel.LoadRecording(sum.RecordingPath)
	if err != nil || len(recs) != 3 {
		t.Fatalf("%d records, err=%v", len(recs), err)
	}
	if recs[1].ReusedFrom == "" || len(recs[1].Rows) != 0 || !recs[1].Passed {
		t.Errorf("second candidate was not reused: %+v", recs[1])
	}
	if last := recs[2]; !last.Confirmation || last.ReusedFrom != "" || len(last.Rows) != 1 || last.Verdicts[0].NPairs != 8 {
		t.Errorf("the champion re-test was not a fresh measurement: %+v", last)
	}
}

func TestGuardrailRuleReachesTheSearch(t *testing.T) {
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.txt")
	_ = os.WriteFile(ctrl, []byte("ctrl\n"), 0o644)
	ar := shellAdapter(t, tmp, `cp "$1" "$2"`, "", benchUs(`if grep -q fast "$2"; then us=80; else us=100; fi;`))
	cfg := OptimizeConfig{
		ControlPath: ctrl, Cases: []int{1, 2}, Strategy: StrategyHillClimb, Budget: 1,
		Proposer: &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
			return ProposalResponse{Family: "f", CandidateSource: "fast\n"}
		}},
		Adapter: ar, Verifier: searchVerifier(t), OutputDir: filepath.Join(tmp, "opt"), SkipT0: true,
		PairedProcs: 4, PairedSamples: 4, TimingMode: "warm", PromotionRule: funnel.RuleGuardrail,
	}
	sum, err := RunOptimize(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if sum.Best == nil || sum.Best.Verdict != "GAIN" || !sum.Telemetry.ChampionConfirmed {
		t.Fatalf("best = %+v", sum.Best)
	}
	recs, err := funnel.LoadRecording(sum.RecordingPath)
	if err != nil || len(recs) != 2 {
		t.Fatal(err, len(recs))
	}
	for _, r := range recs {
		if r.Rule != funnel.RuleGuardrail || r.Looks < 1 {
			t.Errorf("record %s: rule %q, looks %d", r.ID, r.Rule, r.Looks)
		}
	}
	cfg.PromotionRule = "lenient"
	if _, err := RunOptimize(context.Background(), cfg); err == nil {
		t.Error("an unknown rule was accepted")
	}
}

func TestSweepCompilesInParallelBeforeTiming(t *testing.T) {
	t.Parallel()
	if runtime.NumCPU() < 4 {
		t.Skip("needs 4 CPUs")
	}
	for _, strategy := range []string{"grid", "surrogate", "coordinate"} {
		for _, parallel := range []bool{true, false} {
			if !parallel && strategy != "grid" {
				continue // one control group is enough
			}
			t.Run(fmt.Sprintf("%s/parallel=%t", strategy, parallel), func(t *testing.T) {
				tmp := t.TempDir()
				ctrl, log := filepath.Join(tmp, "ctrl.cu"), filepath.Join(tmp, "events.log")
				_ = os.WriteFile(ctrl, []byte("#define W 0\n"), 0o644)
				ar := shellAdapter(t, tmp,
					fmt.Sprintf(`w=$(tr -dc 0-9 < "$1"); echo "start $w" >> %[1]q; sleep 0.2; cp "$1" "$2"; echo "end $w" >> %[1]q`, log), "",
					fmt.Sprintf(`echo "bench" >> %q; `, log)+benchUs(`us=$((100 - $(tr -dc 0-9 < "$2")));`))
				cfg := OptimizeConfig{
					ControlPath: ctrl, Cases: []int{1, 2}, Strategy: StrategyHillClimb, Budget: 1,
					Proposer: &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
						return ProposalResponse{Family: "f", TuneSpace: &TuneSpace{Strategy: strategy, Params: map[string][]string{"W": {"1", "2", "3", "4"}}}}
					}},
					Adapter: ar, Verifier: searchVerifier(t), OutputDir: filepath.Join(tmp, "opt"),
					LintPolicy:  &verify.PreflightPolicy{Language: "cuda", BannedSubstrings: []string{"W 3"}},
					PairedProcs: 4, PairedSamples: 4, DeviceIndices: []int{1000 + int(lifecycleDevice.Add(1))}, TimingMode: "warm", ParallelCompile: parallel, SkipChampionConfirm: true,
				}
				sum, err := RunOptimize(context.Background(), cfg)
				if err != nil {
					t.Fatal(err)
				}
				events := fileLines(t, log)
				running, peak, compiles := 0, 0, map[string]int{}
				for _, e := range events {
					kind, w, _ := strings.Cut(e, " ")
					switch kind {
					case "start":
						running++
						peak = max(peak, running)
						compiles[w]++
					case "end":
						running--
					case "bench":
						if running != 0 {
							t.Error("a benchmark overlapped with a compile")
						}
					}
				}
				if compiles["3"] != 0 {
					t.Error("a source that fails T0 lint reached the compiler")
				}
				for _, w := range []string{"1", "2", "4"} {
					if compiles[w] != 1 {
						t.Errorf("W=%s compiled %d times", w, compiles[w])
					}
				}
				if (peak > 1) != parallel || (sum.Telemetry.PrecompiledTrials == 3) != parallel {
					t.Errorf("peak=%d precompiled=%d", peak, sum.Telemetry.PrecompiledTrials)
				}
				if sum.Best == nil || sum.Best.SpeedupPct < 3 {
					t.Errorf("best = %+v", sum.Best)
				}
			})
		}
	}
}
