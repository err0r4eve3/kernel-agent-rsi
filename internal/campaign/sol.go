package campaign

import (
	"math"
	"sort"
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
	Name        string  `json:"Name"`
	SOLScore    float64 `json:"SOLScore"`
	Weight      float64 `json:"Weight"`
	ResidualGap float64 `json:"ResidualGap"` // (1 - SOLScore) * normalized_weight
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
