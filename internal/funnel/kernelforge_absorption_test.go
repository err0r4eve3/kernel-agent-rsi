package funnel

import (
	"math"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestFormatOccupancyCliffC600(t *testing.T) {
	u64 := func(v uint64) *uint64 { return &v }
	arch := &verify.ArchSpec{
		Name:                   "xcore1500",
		WarpSize:               u64(64),
		MaxThreadsPerCU:        u64(2048),
		MaxRegsPerCU:           u64(131072),
		MaxSharedMemPerCUBytes: u64(131072),
	}
	regs := 64
	spills := 32
	smem := int64(36 * 1024)
	msg := FormatOccupancyCliff(arch, &regs, &smem, &spills)
	if msg == "" || !containsAll(msg, "SPILL=32B", "WSM=36.0KiB>32KiB", "2-CTA->1-CTA", "REG=64") {
		t.Fatalf("unexpected C600 occupancy cliff message: %q", msg)
	}
	if got := FormatOccupancyCliff(arch, nil, nil, nil); got != "" {
		t.Fatalf("expected empty cliff message when metrics absent, got %q", got)
	}
}

func TestVarianceDominantCheapCases(t *testing.T) {
	rows := []map[string]any{
		{
			"case":     1,
			"pairs_us": [][]float64{{10, 12}, {10, 8}, {10, 13}, {10, 7}}, // cheap & noisy
		},
		{
			"case":     2,
			"pairs_us": [][]float64{{500, 400}, {501, 401}, {499, 399}, {500, 400}},
		},
		{
			"case":     3,
			"pairs_us": [][]float64{{600, 480}, {601, 481}, {599, 479}, {600, 480}},
		},
	}
	verdicts := []verify.VerdictResult{
		{Case: 1, Verdict: "NOISY"},
		{Case: 2, Verdict: "GAIN"},
		{Case: 3, Verdict: "GAIN"},
	}
	got := varianceDominantCheapCases(rows, verdicts)
	if len(got) != 1 || got[0] != 1 {
		t.Fatalf("expected only cheap noisy microkernel case [1], got %v", got)
	}
	// If case 1 is already GAIN, nothing should be topped up.
	verdicts[0].Verdict = "GAIN"
	if none := varianceDominantCheapCases(rows, verdicts); len(none) != 0 {
		t.Fatalf("expected no variance-dominant top-up when decided, got %v", none)
	}
	_ = math.NaN()
}

func TestHotPathAllocsGate(t *testing.T) {
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	sr := &screenRun{cfg: ScreenConfig{Verifier: v}}
	// nil = unmeasured -> allowed
	sr.t1CheckCandidate(1, adapter.MeasureResult{Correct: true, HotPathAllocs: nil})
	if sr.t1Rejected {
		t.Fatalf("nil HotPathAllocs must not reject: %s", sr.t1RejectReason)
	}
	zero := 0
	sr.t1CheckCandidate(1, adapter.MeasureResult{Correct: true, HotPathAllocs: &zero})
	if sr.t1Rejected {
		t.Fatalf("0 HotPathAllocs must not reject: %s", sr.t1RejectReason)
	}
	two := 2
	sr.t1CheckCandidate(1, adapter.MeasureResult{Correct: true, HotPathAllocs: &two})
	if !sr.t1Rejected || sr.rep.ErrorStage != "check" || !containsAll(sr.rep.DiagnosticTrace, "Graph-unsafe hot path", "2 device buffer") {
		t.Fatalf("expected HotPathAllocs=2 to reject, got rejected=%v stage=%s diag=%q", sr.t1Rejected, sr.rep.ErrorStage, sr.rep.DiagnosticTrace)
	}
	// Baseline-relative check: when control allocates 1 buffer, candidate allocating 1 passes, 2 rejects.
	one := 1
	srRel := &screenRun{cfg: ScreenConfig{Verifier: v}}
	srRel.t1CheckCandidate(1, adapter.MeasureResult{Correct: true, HotPathAllocs: &one}, 1)
	if srRel.t1Rejected {
		t.Fatalf("candidate matching control HotPathAllocs=1 must not reject: %s", srRel.t1RejectReason)
	}
	srRel.t1CheckCandidate(1, adapter.MeasureResult{Correct: true, HotPathAllocs: &two}, 1)
	if !srRel.t1Rejected {
		t.Fatal("candidate exceeding control HotPathAllocs=1 with 2 must reject")
	}
}

func TestTopUpFWERComparisonsMatchesReplaySubset(t *testing.T) {
	if got := TopUpFWERComparisons(4, 1); got != 5 {
		t.Fatalf("expected 4+1=5, got %d", got)
	}
	if got := TopUpFWERComparisons(0, 2); got != 3 {
		t.Fatalf("expected max(2,1+2)=3, got %d", got)
	}
	if got := TopUpFWERComparisons(4, 0); got != 4 {
		t.Fatalf("expected unchanged 4, got %d", got)
	}
}

func containsAll(s string, subs ...string) bool {
	for _, sub := range subs {
		found := false
		for i := 0; i+len(sub) <= len(s); i++ {
			if s[i:i+len(sub)] == sub {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}
