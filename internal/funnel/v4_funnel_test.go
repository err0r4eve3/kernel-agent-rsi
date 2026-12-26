package funnel

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeMockMultiAdapter(t *testing.T, dir string, ctrlUs, candUs float64) *adapter.Runner {
	t.Helper()
	script := filepath.Join(dir, "mock_adapter.sh")
	body := fmt.Sprintf(`#!/bin/sh
action="$1"
shift
src=""
cases=""
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2 ;;
    --cases) cases="$2"; shift 2 ;;
    --case) cases="$2"; shift 2 ;;
    *) shift ;;
  esac
done
sig="sig-cand"
val="%f"
case "$src" in
  *control*) sig="sig-ctrl"; val="%f" ;;
esac
case "$action" in
  preflight-multi|measure-multi)
    printf '{"results":{'
    first=1
    IFS=,
    for c in $cases; do
      if [ "$first" -eq 0 ]; then printf ','; fi
      first=0
      printf '"%%s":{"source_sha256":"","native_signature":"%%s","correct":true,"samples_us":[%%s,%%s],"median_us":%%s,"cold_protocol":{"pre_call_flushes":1},"environment_protocol":{},"cache_dir":""}' "$c" "$sig" "$val" "$val" "$val"
    done
    printf '}}\n'
    ;;
  *)
    printf '{"source_sha256":"","native_signature":"%%s","correct":true,"samples_us":[%%s,%%s],"median_us":%%s,"cold_protocol":{"pre_call_flushes":1},"environment_protocol":{},"cache_dir":""}\n' "$sig" "$val" "$val" "$val"
    ;;
esac
`, candUs, ctrlUs)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("write mock adapter: %v", err)
	}
	return &adapter.Runner{
		BridgeCmd:         []string{"sh", script},
		SupportsMultiCase: true,
	}
}

func TestV4FunnelT1MultiBatchAndRegressionPrune(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "control.c")
	cand := filepath.Join(dir, "candidate.c")
	if err := os.WriteFile(ctrl, []byte("int control() { return 1; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte("int cand() { return 2; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()

	// Candidate is ~9.1% slower (110us vs 100us) -> pruned at T1 when threshold is -2.0%.
	ar := writeMockMultiAdapter(t, dir, 100.0, 110.0)
	rep, err := RunScreen(ScreenConfig{
		DeviceIndex:             nextFunnelDevice(),
		ControlPath:             ctrl,
		CandidatePath:           cand,
		Cases:                   []int{1, 2, 3, 4},
		Adapter:                 ar,
		Verifier:                vc,
		CacheFile:               filepath.Join(dir, "t1-cache.json"),
		OutputDir:               filepath.Join(dir, "out-prune"),
		SkipT0:                  true,
		PairedProcs:             4,
		T1PruneMaxRegressionPct: -2.0,
		T1PruneAuditRate:        0.0,
	})
	if err != nil {
		t.Fatalf("RunScreen prune: %v", err)
	}
	if rep.StageReached != "T1" || rep.PromotionStats.T1RegressionPruned != 1 {
		t.Fatalf("expected T1 regression prune, got stage=%s stats=%+v", rep.StageReached, rep.PromotionStats)
	}
	if rep.PromotionStats.T1MultiBatches < 2 {
		t.Fatalf("expected T1 multi-case batching, got %+v", rep.PromotionStats)
	}
	if rep.PromotionStats.T2ProcsSaved != 8 {
		t.Fatalf("expected T2ProcsSaved=8, got %+v", rep.PromotionStats)
	}

	// With T1PruneAuditRate=1.0, candidate is still marked pruned but promoted to T2 audit.
	uqFile := filepath.Join(dir, "uq.json")
	repAudit, err := RunScreen(ScreenConfig{
		ControlPath:             ctrl,
		CandidatePath:           cand,
		Cases:                   []int{1, 2, 3, 4},
		Adapter:                 ar,
		Verifier:                vc,
		CacheFile:               filepath.Join(dir, "t1-cache.json"),
		UQStateFile:             uqFile,
		OutputDir:               filepath.Join(dir, "out-audit"),
		SkipT0:                  true,
		PairedProcs:             4,
		FlushBytes:              256 << 20,
		T1PruneMaxRegressionPct: -2.0,
		T1PruneAuditRate:        1.0,
	})
	if err != nil {
		t.Fatalf("RunScreen audit: %v", err)
	}
	if repAudit.StageReached != "T2" || repAudit.PromotionStats.AuditPromoted != 1 || repAudit.PromotionStats.T1RegressionPruned != 1 {
		t.Fatalf("expected T2 audit promotion, got stage=%s stats=%+v", repAudit.StageReached, repAudit.PromotionStats)
	}
}

func TestV4FunnelAdaptiveT2(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "control.c")
	candSmall := filepath.Join(dir, "cand_small.c")
	candHuge := filepath.Join(dir, "cand_huge.c")
	_ = os.WriteFile(ctrl, []byte("int control() { return 1; }\n"), 0o644)
	_ = os.WriteFile(candSmall, []byte("int cand() { return 2; }\n"), 0o644)
	_ = os.WriteFile(candHuge, []byte("int cand() { return 3; }\n"), 0o644)

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()

	// Small gain (1.0%: 99 vs 100) -> auto-escalates PairedProcs 4 -> 8 (16 procs).
	arSmall := writeMockMultiAdapter(t, dir, 100.0, 99.0)
	repSmall, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: candSmall,
		Cases:         []int{1, 2},
		Adapter:       arSmall,
		Verifier:      vc,
		CacheFile:     filepath.Join(dir, "c1.json"),
		OutputDir:     filepath.Join(dir, "out-small"),
		SkipT0:        true,
		PairedProcs:   4,
		AdaptiveT2:    true,
	})
	if err != nil {
		t.Fatalf("RunScreen small: %v", err)
	}
	if !repSmall.PromotionStats.T2AdaptiveEscalated || repSmall.PromotionStats.T2ProcsExecuted != 16 {
		t.Fatalf("expected escalation to 16 procs, got %+v", repSmall.PromotionStats)
	}

	// Huge gain (35%: 65 vs 100) -> fast-path 3 pairs (6 procs), saves 2 procs vs PairedProcs=4.
	arHuge := writeMockMultiAdapter(t, dir, 100.0, 65.0)
	repHuge, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: candHuge,
		Cases:         []int{1, 2},
		Adapter:       arHuge,
		Verifier:      vc,
		CacheFile:     filepath.Join(dir, "c2.json"),
		OutputDir:     filepath.Join(dir, "out-huge"),
		SkipT0:        true,
		PairedProcs:   4,
		AdaptiveT2:    true,
	})
	if err != nil {
		t.Fatalf("RunScreen huge: %v", err)
	}
	if repHuge.PromotionStats.T2ProcsExecuted != 6 || repHuge.PromotionStats.T2ProcsSaved != 2 {
		t.Fatalf("expected fast-path 6 procs (saved 2), got %+v", repHuge.PromotionStats)
	}
}
