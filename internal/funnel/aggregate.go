package funnel

import (
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// verdictSeverity orders verdicts from best to worst for aggregation across cases.
var verdictSeverity = map[string]int{
	"GAIN":              0,
	"CONTROL_ONLY":      1,
	"INCONCLUSIVE":      2,
	"NOISY":             3,
	"REGRESSION":        4,
	"CHECK_MEASUREMENT": 5,
	"INCORRECT":         6,
}

// Aggregate summarizes per-case verdicts into the selection objective.
type Aggregate struct {
	TotalControlUs   float64 `json:"total_control_us"`
	TotalCandidateUs float64 `json:"total_candidate_us"`
	// GainPct is the weighted total-time reduction: 100*(1 - sum w*cand / sum w*ctrl).
	GainPct       float64 `json:"gain_pct"`
	WorstVerdict  string  `json:"worst_verdict"`
	HasGain       bool    `json:"has_gain"`
	HasRegression bool    `json:"has_regression"`
	HasNoisy      bool    `json:"has_noisy"`
	HasBad        bool    `json:"has_bad"`
	CasesTimed    int     `json:"cases_timed"`
	// Guardrail replaces the strict rule when it is set.
	Guardrail *GuardrailReport `json:"guardrail,omitempty"`
}

// Pass is the promotion rule: at least one significant GAIN, no case REGRESSION, no NOISY,
// no INCORRECT/CHECK_MEASUREMENT, and a positive weighted total-time reduction.
func (a Aggregate) Pass() bool {
	if a.Guardrail != nil {
		return a.Guardrail.Passed
	}
	return a.HasGain && !a.HasRegression && !a.HasNoisy && !a.HasBad && a.GainPct > 0
}

func caseIDOf(v any) (int, bool) {
	switch cv := v.(type) {
	case float64:
		return int(cv), true
	case int:
		return cv, true
	case json.Number:
		n, err := cv.Int64()
		return int(n), err == nil
	default:
		id, err := strconv.Atoi(fmt.Sprintf("%v", cv))
		return id, err == nil
	}
}

// AggregateVerdicts computes the weighted total-time objective and the worst verdict.
func AggregateVerdicts(verdicts []verify.VerdictResult, weights map[int]float64) Aggregate {
	agg := Aggregate{WorstVerdict: "UNKNOWN"}
	worstSev := -1
	var wCtrl, wCand float64
	for _, v := range verdicts {
		if sev, ok := verdictSeverity[v.Verdict]; ok && sev > worstSev {
			worstSev = sev
			agg.WorstVerdict = v.Verdict
		}
		switch v.Verdict {
		case "GAIN":
			agg.HasGain = true
		case "REGRESSION":
			agg.HasRegression = true
		case "NOISY":
			agg.HasNoisy = true
		case "INCORRECT", "CHECK_MEASUREMENT":
			agg.HasBad = true
		}
		if v.ControlUs == nil || v.CandidateUs == nil || *v.ControlUs <= 0 || *v.CandidateUs <= 0 {
			continue
		}
		w := 1.0
		if cid, ok := caseIDOf(v.Case); ok && weights != nil {
			if cw, ok := weights[cid]; ok && cw > 0 {
				w = cw
			}
		}
		agg.TotalControlUs += *v.ControlUs
		agg.TotalCandidateUs += *v.CandidateUs
		wCtrl += w * *v.ControlUs
		wCand += w * *v.CandidateUs
		agg.CasesTimed++
	}
	if wCtrl > 0 {
		agg.GainPct = 100.0 * (1.0 - wCand/wCtrl)
	}
	return agg
}

func weightedT1GainPct(summary []T1CaseResult, weights map[int]float64) float64 {
	var wCtrl, wCand float64
	for _, s := range summary {
		if s.ControlUs <= 0 || s.CandidateUs <= 0 {
			continue
		}
		w := 1.0
		if weights != nil {
			if cw, ok := weights[s.Case]; ok && cw > 0 {
				w = cw
			}
		}
		wCtrl += w * s.ControlUs
		wCand += w * s.CandidateUs
	}
	if wCtrl <= 0 {
		return 0
	}
	return 100.0 * (1.0 - wCand/wCtrl)
}
