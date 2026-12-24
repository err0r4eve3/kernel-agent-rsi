package search

import (
	"math"
	"sort"
)

// CostPoint records speedup achieved alongside compute/API cost for Pareto tracking.
type CostPoint struct {
	ID           string  `json:"id"`
	Speedup      float64 `json:"speedup"`        // ratio (>1.0 is faster)
	TotalCostUSD float64 `json:"total_cost_usd"` // combined API + GPU cost
	GPUSec       float64 `json:"gpu_sec"`
	WallSec      float64 `json:"wall_sec"`
	InputTokens  int     `json:"input_tokens"`
	OutputTokens int     `json:"output_tokens"`
	Valid        bool    `json:"valid"`
}

// ParetoReport summarizes the Speedup-Cost Pareto frontier and normalized Pareto Lift (AUC).
type ParetoReport struct {
	TotalPoints  int         `json:"total_points"`
	ValidCount   int         `json:"valid_count"`
	ValidRate    float64     `json:"valid_rate"`
	BestSpeedup  float64     `json:"best_speedup"`
	TotalCostUSD float64     `json:"total_cost_usd"`
	Frontier     []CostPoint `json:"frontier"`
	ParetoLift   float64     `json:"pareto_lift"` // normalized area above baseline=1.0
}

// ComputePareto computes the non-dominated (higher speedup, lower cost) frontier and AUC lift.
func ComputePareto(points []CostPoint) ParetoReport {
	rep := ParetoReport{TotalPoints: len(points)}
	if len(points) == 0 {
		return rep
	}

	var valid []CostPoint
	cumCost := 0.0
	for _, p := range points {
		cumCost += p.TotalCostUSD
		if p.Valid && !math.IsNaN(p.Speedup) && !math.IsInf(p.Speedup, 0) && p.Speedup > 0 {
			valid = append(valid, p)
			if p.Speedup > rep.BestSpeedup {
				rep.BestSpeedup = p.Speedup
			}
		}
	}
	rep.TotalCostUSD = cumCost
	rep.ValidCount = len(valid)
	rep.ValidRate = float64(len(valid)) / float64(len(points))
	if len(valid) == 0 {
		return rep
	}

	// Sort by cost ascending, speedup descending.
	sort.Slice(valid, func(i, j int) bool {
		if valid[i].TotalCostUSD != valid[j].TotalCostUSD {
			return valid[i].TotalCostUSD < valid[j].TotalCostUSD
		}
		return valid[i].Speedup > valid[j].Speedup
	})

	maxSpeed := 0.0
	for _, p := range valid {
		if p.Speedup > maxSpeed {
			rep.Frontier = append(rep.Frontier, p)
			maxSpeed = p.Speedup
		}
	}

	// Normalized step-function area above speedup=1.0 across [0, max_cost].
	if len(rep.Frontier) > 0 {
		maxCost := rep.Frontier[len(rep.Frontier)-1].TotalCostUSD
		for _, p := range valid {
			if p.TotalCostUSD > maxCost {
				maxCost = p.TotalCostUSD
			}
		}
		if maxCost <= 0 || len(rep.Frontier) == 1 && rep.Frontier[0].TotalCostUSD >= maxCost {
			lift := rep.BestSpeedup - 1.0
			if lift < 0 {
				lift = 0
			}
			rep.ParetoLift = lift
		} else {
			area := 0.0
			for i, fp := range rep.Frontier {
				end := maxCost
				if i+1 < len(rep.Frontier) {
					end = rep.Frontier[i+1].TotalCostUSD
				}
				gain := fp.Speedup - 1.0
				if gain < 0 {
					gain = 0
				}
				span := end - fp.TotalCostUSD
				if span > 0 {
					area += gain * span
				}
			}
			rep.ParetoLift = area / maxCost
		}
	}
	return rep
}
