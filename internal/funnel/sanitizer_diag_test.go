package funnel

import (
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestT1SanitizerFailurePopulatesSanitizerReport(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	sr := &screenRun{
		cfg: ScreenConfig{Verifier: vc},
	}
	bad := false
	sr.t1CheckCandidate(1, adapter.MeasureResult{
		SanitizerPassed: &bad,
		SanitizerStderr: "========= Invalid __global__ write of size 4 bytes\n=========     at 0x00000010 in kernel\n========= ERROR SUMMARY: 1 errors\n",
	})
	if !sr.t1Rejected || sr.rep.ErrorStage != "sanitizer" {
		t.Fatalf("expected T1 sanitizer rejection, got rejected=%v stage=%q", sr.t1Rejected, sr.rep.ErrorStage)
	}
	if sr.rep.SanitizerReport == nil || sr.rep.SanitizerReport.ErrorCount == 0 || len(sr.rep.SanitizerReport.HazardCategories) == 0 {
		t.Fatalf("expected populated SanitizerReport, got %+v", sr.rep.SanitizerReport)
	}
}
