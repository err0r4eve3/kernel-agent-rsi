package funnel

import (
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestInferThreadsPerBlock(t *testing.T) {
	warp32 := uint64(32)
	warp64 := uint64(64)
	arch32 := &verify.ArchSpec{Name: "sm_90", WarpSize: &warp32}
	arch64 := &verify.ArchSpec{Name: "gfx1100", WarpSize: &warp64}

	exp := uint64(512)
	if got := InferThreadsPerBlock("num_warps=4", "", arch32, &exp); got == nil || *got != 512 {
		t.Fatalf("explicit should win, got %v", got)
	}
	if got := InferThreadsPerBlock("", ".maxntid 64, 4, 1", arch32, nil); got == nil || *got != 256 {
		t.Fatalf("maxntid product expected 256, got %v", got)
	}
	if got := InferThreadsPerBlock("__launch_bounds__(128) __global__ void k() {}", "", arch32, nil); got == nil || *got != 128 {
		t.Fatalf("launch_bounds expected 128, got %v", got)
	}
	if got := InferThreadsPerBlock("num_warps=8", "", arch64, nil); got == nil || *got != 512 {
		t.Fatalf("num_warps*warp64 expected 512, got %v", got)
	}
	if got := InferThreadsPerBlock("def k(): pass", "", arch64, nil); got == nil || *got != 256 {
		t.Fatalf("arch64 default 4-warp fallback expected 256, got %v", got)
	}
	if got := InferThreadsPerBlock("def k(): pass", "", nil, nil); got != nil {
		t.Fatalf("nil arch without directives expected nil, got %v", got)
	}
}

func TestCheckPhysicsSkipsIncorrectVerdict(t *testing.T) {
	fastUs := 0.1
	sr := &screenRun{
		cfg: ScreenConfig{
			CaseSpecs: map[int]CasePhysicsSpec{
				1: {Bytes: 1 << 30, BandwidthGbps: 100.0},
			},
		},
		rep: ScreenReport{
			Passed: false,
			Verdicts: []verify.VerdictResult{
				{Case: 1, Verdict: "INCORRECT", CandidateUs: &fastUs},
			},
		},
	}
	if sr.checkPhysics() {
		t.Fatalf("checkPhysics must not alter INCORRECT verdict")
	}
	if sr.rep.Verdicts[0].Verdict != "INCORRECT" {
		t.Fatalf("expected INCORRECT preserved, got %s", sr.rep.Verdicts[0].Verdict)
	}
}
