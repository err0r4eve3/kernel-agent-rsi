package search

import (
	"fmt"
	"math"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// SchedulePlanConfig configures MAGOS-inspired zero-recompile worker-FIFO schedule validation,
// optional post-split byte-ratio cost rebasing, and deduplicated two-heap HEFT cost-grid search.
type SchedulePlanConfig struct {
	Verifier       *verify.Client
	Graph          verify.TaskGraphSpec
	InitialQueues  [][]int
	CostSpec       verify.CostTableSpec
	OldGraph       *verify.TaskGraphSpec
	OldCostTable   *verify.ScalarCostTable
	BandwidthGBPS  *float64
	EvaluateQueues func(queueHash string, queues [][]int) (float64, error)
}

// SchedulePlanResult reports static deadlock checks, deduplicated cost-grid candidates,
// and optional live zero-recompile GPU timings across unique queue sequences.
type SchedulePlanResult struct {
	InitialValidation   *verify.ScheduleValidationReport `json:"initial_validation,omitempty"`
	RebasedCostTable    *verify.ScalarCostTable          `json:"rebased_cost_table,omitempty"`
	Grid                verify.ScheduleGridReport        `json:"grid"`
	MeasuredPlans       int                              `json:"measured_plans"`
	MeasuredLatenciesUs map[string]float64               `json:"measured_latencies_us,omitempty"`
	SelectedQueueHash   string                           `json:"selected_queue_hash"`
	SelectedQueues      [][]int                          `json:"selected_queues"`
	SelectedLatencyUs   *float64                         `json:"selected_latency_us,omitempty"`
}

// RunSchedulePlan validates initial queues for DAG+FIFO cycles, optionally rebases prior costs
// onto a split/fused task graph, expands and deduplicates the discrete cost grid, and evaluates
// each distinct worker-queue plan at most once without recompiling the persistent kernel binary.
func RunSchedulePlan(cfg SchedulePlanConfig) (SchedulePlanResult, error) {
	if cfg.Verifier == nil {
		return SchedulePlanResult{}, fmt.Errorf("verifier client is required")
	}
	var out SchedulePlanResult

	if len(cfg.InitialQueues) > 0 {
		val, err := cfg.Verifier.ValidateSchedule(cfg.Graph, cfg.InitialQueues, cfg.BandwidthGBPS)
		if err != nil {
			return out, err
		}
		out.InitialValidation = &val
		if !val.Valid {
			return out, fmt.Errorf("initial schedule invalid: %s", val.Error)
		}
	}

	costSpec := cfg.CostSpec
	if cfg.OldGraph != nil && cfg.OldCostTable != nil {
		rebased, err := cfg.Verifier.RebaseScheduleCosts(*cfg.OldGraph, *cfg.OldCostTable, cfg.Graph)
		if err != nil {
			return out, fmt.Errorf("rebase schedule costs: %w", err)
		}
		out.RebasedCostTable = &rebased
		if costSpec.Base == "" {
			costSpec.Base = rebased.Base
		}
		if len(costSpec.Global) == 0 && len(rebased.Global) > 0 {
			costSpec.Global = make(map[string][]float64, len(rebased.Global))
			for k, v := range rebased.Global {
				costSpec.Global[k] = []float64{v}
			}
		}
		if len(costSpec.Layers) == 0 && len(rebased.Layers) > 0 {
			costSpec.Layers = make(map[string]map[string][]float64, len(rebased.Layers))
			for lk, ops := range rebased.Layers {
				m := make(map[string][]float64, len(ops))
				for ok, v := range ops {
					m[ok] = []float64{v}
				}
				costSpec.Layers[lk] = m
			}
		}
	}

	grid, err := cfg.Verifier.PlanScheduleGrid(cfg.Graph, cfg.InitialQueues, costSpec, cfg.BandwidthGBPS)
	if err != nil {
		return out, err
	}
	out.Grid = grid
	out.SelectedQueueHash = grid.BestQueueHash
	out.SelectedQueues = grid.BestQueues

	if cfg.EvaluateQueues != nil {
		out.MeasuredLatenciesUs = make(map[string]float64, grid.UniquePlans)
		bestLat := math.Inf(1)
		for _, cand := range grid.Candidates {
			if cand.IsDuplicate {
				continue
			}
			if _, seen := out.MeasuredLatenciesUs[cand.QueueHash]; seen {
				continue
			}
			lat, err := cfg.EvaluateQueues(cand.QueueHash, cand.Queues)
			if err != nil {
				return out, fmt.Errorf("evaluate schedule %s (trial %d): %w", cand.QueueHash, cand.TrialIndex, err)
			}
			if !math.IsNaN(lat) && !math.IsInf(lat, 0) && lat > 0 {
				out.MeasuredPlans++
				out.MeasuredLatenciesUs[cand.QueueHash] = lat
				if lat < bestLat {
					bestLat = lat
					out.SelectedQueueHash = cand.QueueHash
					out.SelectedQueues = cand.Queues
				}
			}
		}
		if !math.IsInf(bestLat, 1) {
			out.SelectedLatencyUs = &bestLat
		}
	}
	return out, nil
}
