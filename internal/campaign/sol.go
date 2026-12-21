package campaign

import (
	"context"
	"math"
	"sort"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// ComputeSOLScore computes the normalized NVIDIA SOL-ExecBench score in [0, 1].
// Anchors: candMs == solFloorMs -> 1.0, candMs == baseMs -> 0.5, invalid -> 0.0.
func ComputeSOLScore(candMs, baseMs, solFloorMs float64, valid bool) float64 {
	if !valid || candMs <= 0 || math.IsNaN(candMs) || math.IsInf(candMs, 0) ||
		math.IsNaN(baseMs) || math.IsInf(baseMs, 0) ||
		math.IsNaN(solFloorMs) || math.IsInf(solFloorMs, 0) {
		return 0.0
	}
	if solFloorMs < 0 {
		solFloorMs = 0
	}
	if baseMs <= solFloorMs {
		if candMs <= solFloorMs {
			return 1.0
		}
		return clip01(solFloorMs / candMs)
	}
	gapBase := baseMs - solFloorMs
	gapCand := math.Max(0.0, candMs-solFloorMs)
	return clip01(gapBase / (gapCand + gapBase))
}

func clip01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// SOLCase describes one benchmark shape/workload weighted by production importance.
type SOLCase struct {
	Name       string
	Weight     float64
	CandMs     float64
	BaseMs     float64
	SOLFloorMs float64
	Valid      bool
}

// SOLGap ranks a case's remaining headroom toward the physical speed-of-light bound.
type SOLGap struct {
	Name        string
	SOLScore    float64
	Weight      float64
	ResidualGap float64 // (1 - SOLScore) * normalized_weight
}

// SOLSummary aggregates per-case SOL scores and residual gaps.
type SOLSummary struct {
	WeightedSOL  float64
	PerCase      map[string]float64
	ResidualGaps []SOLGap
}

// ComputeWeightedSOL evaluates traffic-weighted SOL Score and sorts residual gaps descending.
func ComputeWeightedSOL(cases []SOLCase) SOLSummary {
	out := SOLSummary{PerCase: make(map[string]float64, len(cases))}
	if len(cases) == 0 {
		return out
	}
	totalW := 0.0
	for _, c := range cases {
		w := c.Weight
		if w <= 0 {
			w = 1.0
		}
		totalW += w
	}
	for _, c := range cases {
		w := c.Weight
		if w <= 0 {
			w = 1.0
		}
		nw := w / totalW
		s := ComputeSOLScore(c.CandMs, c.BaseMs, c.SOLFloorMs, c.Valid)
		out.PerCase[c.Name] = s
		out.WeightedSOL += nw * s
		out.ResidualGaps = append(out.ResidualGaps, SOLGap{
			Name:        c.Name,
			SOLScore:    s,
			Weight:      nw,
			ResidualGap: (1.0 - s) * nw,
		})
	}
	sort.Slice(out.ResidualGaps, func(i, j int) bool {
		if out.ResidualGaps[i].ResidualGap != out.ResidualGaps[j].ResidualGap {
			return out.ResidualGaps[i].ResidualGap > out.ResidualGaps[j].ResidualGap
		}
		return out.ResidualGaps[i].Name < out.ResidualGaps[j].Name
	})
	return out
}

// DropoutEvalFn scores a candidate kernel source (higher metric is better, e.g. SOL Score).
type DropoutEvalFn func(ctx context.Context, candidateSource string) (metric float64, valid bool, err error)

// DropoutResult summarizes an automated Atrex-style Optimization Dropout ablation pass.
type DropoutResult struct {
	KeptEdits      []patch.EditOp
	DroppedIndices []int
	FinalSource    string
	FinalMetric    float64
	EvalCalls      int
}

// RunOptimizationDropout tries removing each edit hunk one at a time (reverse order).
// Any hunk whose removal stays valid and does not reduce metric beyond keepTolerance
// is stripped as parasitic or harmful.
func RunOptimizationDropout(
	ctx context.Context,
	baseSource string,
	edits []patch.EditOp,
	fullMetric float64,
	keepTolerance float64,
	eval DropoutEvalFn,
) (DropoutResult, error) {
	res := DropoutResult{
		KeptEdits:   append([]patch.EditOp(nil), edits...),
		FinalMetric: fullMetric,
	}
	if len(edits) == 0 {
		res.FinalSource = baseSource
		return res, nil
	}
	fullSrc, err := patch.ApplyEdits(baseSource, edits)
	if err != nil {
		return res, err
	}
	res.FinalSource = fullSrc
	if len(edits) == 1 || eval == nil {
		return res, nil
	}

	active := make([]bool, len(edits))
	for i := range active {
		active[i] = true
	}
	bestMetric := fullMetric

	for i := len(edits) - 1; i >= 0; i-- {
		var trialEdits []patch.EditOp
		for j, op := range edits {
			if j != i && active[j] {
				trialEdits = append(trialEdits, op)
			}
		}
		var trialSrc string
		if len(trialEdits) == 0 {
			trialSrc = baseSource
		} else {
			src, err := patch.ApplyEdits(baseSource, trialEdits)
			if err != nil {
				// Cannot cleanly drop independently; keep this hunk.
				continue
			}
			trialSrc = src
		}
		metric, valid, err := eval(ctx, trialSrc)
		res.EvalCalls++
		if err != nil || !valid {
			continue
		}
		if metric >= bestMetric-keepTolerance {
			active[i] = false
			res.DroppedIndices = append(res.DroppedIndices, i)
			if metric > bestMetric {
				bestMetric = metric
			}
			res.FinalSource = trialSrc
			res.FinalMetric = metric
		}
	}

	res.KeptEdits = res.KeptEdits[:0]
	for i, op := range edits {
		if active[i] {
			res.KeptEdits = append(res.KeptEdits, op)
		}
	}
	sort.Ints(res.DroppedIndices)
	return res, nil
}

// ChildBudgetSlice allocates parent campaign budget to a child operator campaign (GEAK v4 fractal).
type ChildBudgetSlice struct {
	Op         OpKey
	Budget     int
	SharePct   float64
	CeilingPct float64
}

// AllocateChildBudgets splits totalBudget across report.RankedTargets proportionally to
// WeightedCeilingPct using the largest-remainder method while guaranteeing exact budget sum.
func AllocateChildBudgets(report HeadroomReport, totalBudget, minPerChild int) []ChildBudgetSlice {
	if totalBudget <= 0 || len(report.RankedTargets) == 0 {
		return nil
	}
	var positive []RankedTarget
	sumCeil := 0.0
	for _, rt := range report.RankedTargets {
		if rt.WeightedCeilingPct > 0 {
			positive = append(positive, rt)
			sumCeil += rt.WeightedCeilingPct
		}
	}
	if len(positive) == 0 || sumCeil <= 0 {
		return nil
	}
	if minPerChild < 0 {
		minPerChild = 0
	}
	// Cap minPerChild so sum never exceeds totalBudget.
	if minPerChild*len(positive) > totalBudget {
		minPerChild = totalBudget / len(positive)
	}

	out := make([]ChildBudgetSlice, len(positive))
	remaining := totalBudget - minPerChild*len(positive)
	type fracItem struct {
		idx  int
		frac float64
	}
	fracs := make([]fracItem, len(positive))
	allocated := 0
	for i, rt := range positive {
		share := rt.WeightedCeilingPct / sumCeil
		exact := share * float64(remaining)
		whole := int(math.Floor(exact))
		out[i] = ChildBudgetSlice{
			Op:         rt.Op,
			Budget:     minPerChild + whole,
			SharePct:   share * 100.0,
			CeilingPct: rt.WeightedCeilingPct,
		}
		allocated += out[i].Budget
		fracs[i] = fracItem{idx: i, frac: exact - float64(whole)}
	}
	leftover := totalBudget - allocated
	sort.Slice(fracs, func(i, j int) bool {
		if fracs[i].frac != fracs[j].frac {
			return fracs[i].frac > fracs[j].frac
		}
		return fracs[i].idx < fracs[j].idx
	})
	for k := 0; k < leftover && k < len(fracs); k++ {
		out[fracs[k].idx].Budget++
	}
	return out
}
