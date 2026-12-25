package campaign

import (
	"fmt"
	"math"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Verdict matches five-state multi-cell evaluation verdicts.
type Verdict string

const (
	VerdictWin     Verdict = "WIN"
	VerdictViable  Verdict = "VIABLE"
	VerdictNeutral Verdict = "NEUTRAL"
	VerdictLoss    Verdict = "LOSS"
	VerdictInvalid Verdict = "INVALID"
)

// CloseReason classifies campaign termination classes evaluated by ReviewStop.
type CloseReason string

const (
	CloseTargetMet CloseReason = "TargetMet"
	ClosePlateau   CloseReason = "Plateau"
	CloseMaxRounds CloseReason = "MaxRounds"
)

// CellMetric holds the aggregated value and replicate count for one workload cell.
type CellMetric struct {
	Value      float64 `json:"value"`
	Replicates int     `json:"replicates"`
}

// DecisionEval captures the outcome of a weighted geometric mean multi-cell comparison.
type DecisionEval struct {
	Verdict                 Verdict         `json:"verdict"`
	WeightedGeomeanDeltaPct *float64        `json:"weighted_geomean_delta_pct,omitempty"`
	WorstCellDeltaPct       *float64        `json:"worst_cell_delta_pct,omitempty"`
	PerCellDeltasPct        map[int]float64 `json:"per_cell_deltas_pct,omitempty"`
	Reason                  string          `json:"reason"`
}

const fpEps = 1e-12

// EvaluateDecision compares subject vs reference measurements under proto and cells.
// Enforces completeness + min_replicates first, then per-cell regression guardrails,
// then weighted geometric mean improvement against min_win_pct and noise_floor_pct.
func EvaluateDecision(
	proto store.Protocol,
	cells []store.ProtocolCell,
	subject map[int]CellMetric,
	reference map[int]CellMetric,
) DecisionEval {
	if len(cells) == 0 {
		return DecisionEval{Verdict: VerdictInvalid, Reason: "Invalid: protocol has no workload cells"}
	}
	perCell := make(map[int]float64, len(cells))
	sumW := 0.0
	sumWLogRatio := 0.0
	worst := math.Inf(1)

	for _, c := range cells {
		idx := c.CellIndex
		sub, okS := subject[idx]
		if !okS {
			return DecisionEval{Verdict: VerdictInvalid, Reason: fmt.Sprintf("Invalid: subject missing cell_index=%d (%s)", idx, c.Label)}
		}
		if sub.Replicates < proto.MinReplicates {
			return DecisionEval{Verdict: VerdictInvalid, Reason: fmt.Sprintf("Invalid: subject cell_index=%d under-replicated (n=%d < min_replicates=%d)", idx, sub.Replicates, proto.MinReplicates)}
		}
		ref, okR := reference[idx]
		if !okR {
			return DecisionEval{Verdict: VerdictInvalid, Reason: fmt.Sprintf("Invalid: reference missing cell_index=%d (%s)", idx, c.Label)}
		}
		if ref.Replicates < proto.MinReplicates {
			return DecisionEval{Verdict: VerdictInvalid, Reason: fmt.Sprintf("Invalid: reference cell_index=%d under-replicated (n=%d < min_replicates=%d)", idx, ref.Replicates, proto.MinReplicates)}
		}
		if sub.Value <= 0 || math.IsNaN(sub.Value) || math.IsInf(sub.Value, 0) || ref.Value <= 0 || math.IsNaN(ref.Value) || math.IsInf(ref.Value, 0) {
			return DecisionEval{Verdict: VerdictInvalid, Reason: fmt.Sprintf("Invalid: non-positive or non-finite metric on cell_index=%d", idx)}
		}

		var ratio, deltaPct float64
		if proto.Direction == "maximize" {
			ratio = sub.Value / ref.Value
			deltaPct = ((sub.Value - ref.Value) / ref.Value) * 100.0
		} else {
			ratio = ref.Value / sub.Value
			deltaPct = ((ref.Value - sub.Value) / ref.Value) * 100.0
		}
		perCell[idx] = deltaPct
		if deltaPct < worst {
			worst = deltaPct
		}
		w := c.Weight
		if w <= 0 {
			continue
		}
		sumW += w
		sumWLogRatio += w * math.Log(ratio)
	}
	if sumW <= 0 {
		return DecisionEval{Verdict: VerdictInvalid, Reason: "Invalid: total positive cell weight must be > 0"}
	}

	var geomeanDeltaPct float64
	if proto.Direction == "maximize" {
		geomeanRatio := math.Exp(sumWLogRatio / sumW)
		geomeanDeltaPct = (geomeanRatio - 1.0) * 100.0
	} else {
		geomeanDeltaPct = (1.0 - math.Exp(-sumWLogRatio/sumW)) * 100.0
	}

	res := DecisionEval{
		WeightedGeomeanDeltaPct: &geomeanDeltaPct,
		WorstCellDeltaPct:       &worst,
		PerCellDeltasPct:        perCell,
	}

	if proto.MaxCellRegressionPct != nil && worst < -(*proto.MaxCellRegressionPct)-fpEps {
		res.Verdict = VerdictLoss
		res.Reason = fmt.Sprintf("per-cell regression %.2f%% exceeded guardrail -%.2f%%", worst, *proto.MaxCellRegressionPct)
		return res
	}

	switch {
	case geomeanDeltaPct >= proto.MinWinPct-fpEps:
		res.Verdict = VerdictWin
		res.Reason = fmt.Sprintf("weighted geomean +%.2f%% >= min_win_pct %.2f%%", geomeanDeltaPct, proto.MinWinPct)
	case geomeanDeltaPct > proto.NoiseFloorPct+fpEps:
		res.Verdict = VerdictViable
		res.Reason = fmt.Sprintf("weighted geomean +%.2f%% above noise %.2f%% but below win %.2f%%", geomeanDeltaPct, proto.NoiseFloorPct, proto.MinWinPct)
	case geomeanDeltaPct < -proto.NoiseFloorPct-fpEps:
		res.Verdict = VerdictLoss
		res.Reason = fmt.Sprintf("weighted geomean %.2f%% regressed beyond noise floor -%.2f%%", geomeanDeltaPct, proto.NoiseFloorPct)
	default:
		res.Verdict = VerdictNeutral
		res.Reason = fmt.Sprintf("weighted geomean delta %.2f%% within noise floor ±%.2f%%", geomeanDeltaPct, proto.NoiseFloorPct)
	}
	return res
}
