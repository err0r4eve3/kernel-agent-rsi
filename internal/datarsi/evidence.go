package datarsi

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
)

// TrajectoryEvidence is what was measured about a step beyond its verdict. A nil pointer means that nobody
// measured the value, and nothing may be admitted on it.
type TrajectoryEvidence struct {
	Confirmed    bool     `json:"confirmed,omitempty"` // on the lineage of a champion that passed its re-test
	Monotone     *bool    `json:"monotone,omitempty"`  // no case got worse
	AnomalyAudit bool     `json:"anomaly_audit,omitempty"`
	LibEffPct    float64  `json:"lib_eff_pct,omitempty"`
	RooflineRho  float64  `json:"roofline_rho,omitempty"`
	ErrRatio     *float64 `json:"err_ratio,omitempty"`
	SpreadPct    *float64 `json:"spread_pct,omitempty"`
	ResourceDrop bool     `json:"resource_drop,omitempty"` // a compiler counter got worse than the parent's
	EvidenceRefs []string `json:"evidence_refs,omitempty"` // citations frozen on the submission for post-close promotion
}

// MonotoneCases reports whether no case of a candidate got worse, or nil when a case has no valid measurement.
func MonotoneCases(verdicts []string) *bool {
	if len(verdicts) == 0 {
		return nil
	}
	ok, measured := true, true
	for _, v := range verdicts {
		switch strings.ToUpper(strings.TrimSpace(v)) {
		case "", "NOISY", "CONTROL_ONLY", "CHECK_MEASUREMENT":
			measured = false
		case "REGRESSION", "REGRESSION_VS_PARENT", "INCORRECT", "PASS_SLOWER_ON_TAIL", "PASS_SLOWER_THAN_PARENT":
			ok = false
		}
	}
	if ok && !measured {
		return nil
	}
	return &ok
}

// pairedSpreadPct returns the spread of the paired time ratios in the worst case: the median absolute
// deviation from the median, in percent. It is nil when a case has fewer than three pairs.
func pairedSpreadPct(raw []byte) *float64 {
	var doc struct {
		Rows []struct {
			PairsUs [][]float64 `json:"pairs_us"`
		} `json:"rows"`
	}
	if json.Unmarshal(raw, &doc) != nil || len(doc.Rows) == 0 {
		return nil
	}
	worst := 0.0
	for _, row := range doc.Rows {
		var ratios []float64
		for _, p := range row.PairsUs {
			if len(p) != 2 || !(p[0] > 0) || !(p[1] > 0) || math.IsInf(p[0], 0) || math.IsInf(p[1], 0) {
				return nil
			}
			ratios = append(ratios, 100*p[1]/p[0])
		}
		if len(ratios) < 3 {
			return nil
		}
		mid := median(ratios)
		for i := range ratios {
			ratios[i] = math.Abs(ratios[i] - mid)
		}
		worst = max(worst, median(ratios))
	}
	return &worst
}

func median(v []float64) float64 {
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	return (s[(n-1)/2] + s[n/2]) / 2
}

// pairedCaseVerdicts reads the verdict of every case from a paired.json.
func pairedCaseVerdicts(raw []byte) []string {
	var doc struct {
		Verdicts []struct {
			Verdict string `json:"verdict"`
		} `json:"verdicts"`
	}
	if json.Unmarshal(raw, &doc) != nil {
		return nil
	}
	var out []string
	for _, v := range doc.Verdicts {
		out = append(out, v.Verdict)
	}
	return out
}

// SplitConfirmedGain shares the re-tested gain of a champion among the steps that led to it, in proportion to
// their log speedups in the search, so that the parts multiply to the re-test. loopGains lists the gains
// relative to the root that the search measured, oldest step first. The lineage starts at a base with the
// given search and re-tested gains; both are 0 for the root. The result is the gain of each step relative to
// the one before it, in percent, or nil when the re-test left nothing to share.
func SplitConfirmedGain(loopGains []float64, baseLoop, baseConfirmed, confirmed float64) []float64 {
	total := logSpeedup(confirmed) - logSpeedup(baseConfirmed)
	prev, sum := logSpeedup(baseLoop), 0.0
	steps := make([]float64, len(loopGains))
	for i, g := range loopGains {
		cur := logSpeedup(g)
		steps[i] = math.Max(0, cur-prev)
		sum += steps[i]
		prev = cur
	}
	if total <= 0 || sum <= 0 {
		return nil
	}
	for i := range steps {
		steps[i] = 100 * (1 - math.Exp(-total*steps[i]/sum))
	}
	return steps
}

// logSpeedup turns a latency reduction in % into a log speedup, which adds up along a lineage. A candidate
// that is slower than the root counts as 0.
func logSpeedup(gainPct float64) float64 {
	return -math.Log1p(-math.Min(math.Max(gainPct, 0), 99.9) / 100)
}
