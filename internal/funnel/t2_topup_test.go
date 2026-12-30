package funnel

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// topUpAdapter times the candidate at 65us in T1, unevenly in the first 3 T2 pairs (which makes the
// verdict INCONCLUSIVE), and at a steady 60us in the 5 top-up pairs. Control is always 100us.
// In top-up run 6 the candidate can report a wrong result or a different binary.
func topUpAdapter(t *testing.T, dir string, multi bool, fault string) *adapter.Runner {
	t.Helper()
	script := filepath.Join(dir, "adapter.sh")
	body := fmt.Sprintf(`#!/bin/sh
fault=%q
action="$1"; shift
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2 ;;
    --cases|--case) cases="$2"; shift 2 ;;
    *) shift ;;
  esac
done
ok=true
case "$src" in
  *control*) side=ctrl; us=100 ;;
  *) side=cand; us=60 ;;
esac
sig="sig-$side"
case "$action" in
  measure*)
    if [ "$side" = cand ]; then
      n=$(($(cat "$0.n" 2>/dev/null || echo 0) + 1)); echo "$n" > "$0.n"
      case "$n" in
        1) us=65 ;;
        2) us=40 ;;
        3) us=99 ;;
        4) us=80 ;;
        7) [ "$fault" = incorrect ] && ok=false
           [ "$fault" = drift ] && sig=sig-other ;;
      esac
    fi ;;
esac
one="{\"source_sha256\":\"sha-$side\",\"native_signature\":\"$sig\",\"correct\":$ok,\"samples_us\":[$us,$us],\"median_us\":$us,\"cache_dir\":\"/tmp/$side\",\"cold_protocol\":{\"schema\":\"%s\",\"flush_bytes\":1024,\"samples\":2,\"pre_call_flushes\":2,\"aggregation\":\"median\"},\"environment_protocol\":{\"schema\":\"%s\",\"backend\":\"mock\",\"before_percent\":0,\"after_percent\":0}}"
case "$action" in
  *-multi)
    out=""; IFS=,
    for c in $cases; do out="$out${out:+,}\"$c\":$one"; done
    printf '{"results":{%%s}}\n' "$out" ;;
  *) printf '%%s\n' "$one" ;;
esac
`, fault, adapter.ColdSchema, adapter.EnvironmentSchema)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return &adapter.Runner{BridgeCmd: []string{"sh", script}, SupportsMultiCase: multi}
}

func TestT2TopUpIsJudgedLikeTheFirstRound(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	for _, multi := range []bool{false, true} {
		for _, tc := range []struct{ fault, verdict string }{
			{"", "GAIN"},
			{"incorrect", "INCORRECT"},
			{"drift", "CHECK_MEASUREMENT"},
		} {
			t.Run(fmt.Sprintf("multi=%t/fault=%s", multi, tc.fault), func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				ctrl, cand := filepath.Join(dir, "control.c"), filepath.Join(dir, "cand.c")
				_ = os.WriteFile(ctrl, []byte("int a;\n"), 0o644)
				_ = os.WriteFile(cand, []byte("int b;\n"), 0o644)
				cases := []int{1}
				if multi {
					cases = []int{1, 2}
				}
				rep, err := RunScreen(ScreenConfig{
					ControlPath: ctrl, CandidatePath: cand, Cases: cases,
					Adapter: topUpAdapter(t, dir, multi, tc.fault), Verifier: vc,
					CacheFile: filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
					SkipT0: true, PairedProcs: 4, FlushBytes: 1024, AdaptiveT2: true,
					DeviceIndex: nextFunnelDevice(),
				})
				if err != nil {
					t.Fatal(err)
				}
				if rep.PromotionStats.T2ProcsExecuted != 16 {
					t.Fatalf("top-up did not run: %+v", rep.PromotionStats)
				}
				for _, v := range rep.Verdicts {
					if v.Verdict != tc.verdict || v.NPairs != 8 {
						t.Errorf("case %v: %s with %d pairs, want %s with 8: %v", v.Case, v.Verdict, v.NPairs, tc.verdict, v.Reasons)
					}
				}
				if len(rep.T2Rows) != len(cases) {
					t.Fatalf("%d T2 rows, want %d", len(rep.T2Rows), len(cases))
				}
				for _, row := range rep.T2Rows {
					cold, env := row["cold_protocols"].(map[string]any), row["environment_protocols"].(map[string]any)
					for _, side := range []string{"control", "candidate"} {
						if len(cold[side].([]any)) != 8 || len(env[side].([]any)) != 8 {
							t.Errorf("reported %s protocols do not cover 8 pairs", side)
						}
					}
					if len(row["pairs_us"].([][]float64)) != 8 || len(row["schedule"].([]int)) != 16 {
						t.Errorf("reported row lacks top-up runs: %v", row)
					}
				}
				if want := tc.verdict == "GAIN"; rep.Passed != want {
					t.Errorf("Passed=%t, want %t", rep.Passed, want)
				}
			})
		}
	}
}
