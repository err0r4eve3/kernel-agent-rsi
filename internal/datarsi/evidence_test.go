package datarsi

import (
	"math"
	"testing"
)

func TestSplitConfirmedGainMultipliesToTheRetest(t *testing.T) {
	t.Parallel()
	speedup := func(gains []float64) float64 {
		p := 1.0
		for _, g := range gains {
			p *= 1 - g/100
		}
		return 100 * (1 - p)
	}
	for name, tc := range map[string]struct {
		loop                        []float64
		baseLoop, baseConf, confirm float64
		want                        float64 // gain of the whole lineage over its base
	}{
		"from the root":        {loop: []float64{10, 30, 50}, confirm: 40, want: 40},
		"from a retested base": {loop: []float64{40, 60}, baseLoop: 20, baseConf: 10, confirm: 55, want: 50},
	} {
		got := SplitConfirmedGain(tc.loop, tc.baseLoop, tc.baseConf, tc.confirm)
		if len(got) != len(tc.loop) || math.Abs(speedup(got)-tc.want) > 1e-9 {
			t.Errorf("%s: shares %v multiply to %v, want %v", name, got, speedup(got), tc.want)
		}
	}
	// A step that lost ground earns nothing, and a re-test without a gain leaves nothing to share.
	if got := SplitConfirmedGain([]float64{30, 10, 40}, 0, 0, 40); len(got) != 3 || got[1] != 0 {
		t.Errorf("a slower step must get no share, got %v", got)
	}
	if got := SplitConfirmedGain([]float64{30}, 0, 0, 0); got != nil {
		t.Errorf("no confirmed gain must give no shares, got %v", got)
	}
}

func TestMonotoneNeedsAMeasurementOfEveryCase(t *testing.T) {
	t.Parallel()
	yes, no := true, false
	for name, tc := range map[string]struct {
		verdicts []string
		want     *bool
	}{
		"nothing measured":     {nil, nil},
		"all gained":           {[]string{"GAIN", "PASS_NO_GAIN"}, &yes},
		"one noisy case":       {[]string{"GAIN", "NOISY"}, nil},
		"one control-only":     {[]string{"control_only", "GAIN"}, nil},
		"one bad measurement":  {[]string{"GAIN", "CHECK_MEASUREMENT"}, nil},
		"one empty verdict":    {[]string{"GAIN", ""}, nil},
		"worse and unmeasured": {[]string{"NOISY", "REGRESSION"}, &no},
	} {
		got := MonotoneCases(tc.verdicts)
		if (got == nil) != (tc.want == nil) || got != nil && *got != *tc.want {
			t.Errorf("%s: got %v, want %v", name, got, tc.want)
		}
	}
}
