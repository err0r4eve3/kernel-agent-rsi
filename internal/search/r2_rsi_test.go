package search

import (
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

func TestRound2RSICheckMultiCaseAttributionAndConfirmDiagnostic(t *testing.T) {
	// Exact historic failure diagnostic from moe_topk_gating_softmax-vnext_r1 confirm run on Colab L4.
	diag := "check-multi failed: case6.out0[B]: 2/16352 integer elements mismatch | case9.out0[A]: 2/64296 integer elements mismatch"
	uncached := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	got := adapter.ParseNamedFailedCases(diag, uncached)
	want := []int{6, 9}
	if !slices.Equal(got, want) {
		t.Fatalf("ParseNamedFailedCases = %v, want %v", got, want)
	}

	rep := funnel.ScreenReport{
		Reason:          "T1 correctness failed on case=6",
		DiagnosticTrace: diag,
	}
	msg := confirmFailure(rep, nil)
	if !strings.Contains(msg, "case=6") || !strings.Contains(msg, "case6.out0[B]: 2/16352 integer elements mismatch") {
		t.Fatalf("confirmFailure must surface exact failing case and diagnostic trace, got: %q", msg)
	}
}

func TestRound2RSILaggingCampaignCasesSpotlight(t *testing.T) {
	cases := []CampaignCase{
		{Case: 1, BaselineUs: 13.3, BestUs: 6.65, Speedup: 2.00},
		{Case: 2, BaselineUs: 47.6, BestUs: 12.28, Speedup: 3.88},
		{Case: 3, BaselineUs: 79.4, BestUs: 22.52, Speedup: 3.53},
		{Case: 4, BaselineUs: 142.8, BestUs: 54.27, Speedup: 2.63},
		{Case: 5, BaselineUs: 258.0, BestUs: 77.31, Speedup: 3.34},
		{Case: 6, BaselineUs: 13.8, BestUs: 7.17, Speedup: 1.92},
	}
	if got := laggingCampaignCases(cases, false); got != nil {
		t.Fatalf("root-only campaign must not emit lagging_cases, got %v", got)
	}
	lag := laggingCampaignCases(cases, true)
	if len(lag) != 5 {
		t.Fatalf("len(lagging_cases) = %d, want 5", len(lag))
	}
	if lag[0].Case != 6 || lag[1].Case != 1 || lag[2].Case != 4 {
		t.Fatalf("unexpected lagging_cases order: %+v", lag)
	}
}

func TestRound2RSIExpandedTritonKnobDiscovery(t *testing.T) {
	src := strings.Join([]string{
		"import triton",
		"DECODE_WARPS = 4",
		"NW_2X_LARGE_H = 4",
		"ROWS_PER_CTA = 4",
		"BLOCK_D = 1024",
	}, "\n")
	knobs := patch.DiscoverKnobs(src)
	byName := map[string]patch.DiscoveredKnob{}
	for _, k := range knobs {
		byName[k.Name] = k
	}
	for _, name := range []string{"DECODE_WARPS", "NW_2X_LARGE_H", "ROWS_PER_CTA", "BLOCK_D"} {
		if _, ok := byName[name]; !ok {
			t.Fatalf("expected DiscoverKnobs to find %s, got %+v", name, knobs)
		}
	}
	if !slices.Contains(byName["DECODE_WARPS"].Values, "1") || !slices.Contains(byName["DECODE_WARPS"].Values, "16") {
		t.Fatalf("expected warp knob values to cover 1 and 16, got %v", byName["DECODE_WARPS"].Values)
	}
	if !slices.Contains(byName["BLOCK_D"].Values, "2048") {
		t.Fatalf("expected BLOCK_D=1024 to sweep 2048 (hi=4096), got %v", byName["BLOCK_D"].Values)
	}
}
