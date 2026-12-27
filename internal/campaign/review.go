package campaign

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ArtifactMeasurement stores raw per-cell replicate samples on disk.
// The read-only critical reviewer recomputes every metric strictly from these raw
// arrays rather than trusting any author-supplied summary string.
type ArtifactMeasurement struct {
	Cells map[string][]float64 `json:"cells"` // cell_index (as string) -> raw replicate samples
}

// Finding represents one ranked adversarial review finding.
type Finding struct {
	Severity string `json:"severity"` // CRITICAL | HIGH | MEDIUM | INFO
	Finding  string `json:"finding"`
	TracedTo string `json:"traced_to"`
}

// Continuation prices a concrete follow-up action when rejecting a premature stop.
type Continuation struct {
	Family        string  `json:"family"`
	Action        string  `json:"action"`
	EstimatedCost string  `json:"estimated_cost"`
	MaxGainPct    float64 `json:"max_gain_pct"`
}

// ReviewResult is returned and persisted into the SQLite reviews table.
type ReviewResult struct {
	ReviewID           int64          `json:"review_id,omitempty"`
	Kind               string         `json:"kind"`
	Verdict            string         `json:"verdict"` // CONFIRMED | NOT_SUPPORTED | EXIT_JUSTIFIED | CONTINUE_RECOMMENDED | INVALID_INPUT
	Passed             bool           `json:"passed"`
	RecomputedDeltaPct *float64       `json:"recomputed_delta_pct,omitempty"`
	Decision           *DecisionEval  `json:"decision,omitempty"`
	Findings           []Finding      `json:"findings,omitempty"`
	Continuations      []Continuation `json:"continuations,omitempty"`
}

// ClaimReviewRequest asks the read-only reviewer to verify a claimed speedup against raw artifacts.
type ClaimReviewRequest struct {
	CampaignID        string               `json:"campaign_id"`
	TargetID          string               `json:"target_id"`
	Claim             string               `json:"claim"`
	ClaimedDeltaPct   float64              `json:"claimed_delta_pct"`
	ClaimTolerancePct float64              `json:"claim_tolerance_pct,omitempty"` // default 0.25%
	SubjectArtifact   string               `json:"subject_artifact"`
	ReferenceArtifact string               `json:"reference_artifact"`
	SealRoot          string               `json:"seal_root,omitempty"`
	Protocol          store.Protocol       `json:"protocol"`
	Cells             []store.ProtocolCell `json:"cells"`
	UseMedian         bool                 `json:"use_median,omitempty"`
	ObjectiveMode     string               `json:"objective_mode,omitempty"`
	Reviewer          string               `json:"-"` // set by the engine only, so a request file cannot pose as the close gate
}

func loadArtifactMetricsMode(path string, useMedian bool) (map[int]CellMetric, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var art ArtifactMeasurement
	if err := json.Unmarshal(b, &art); err != nil {
		return nil, fmt.Errorf("parse artifact %q: %w", path, err)
	}
	if len(art.Cells) == 0 {
		return nil, fmt.Errorf("artifact %q has no raw cell arrays", path)
	}
	out := make(map[int]CellMetric, len(art.Cells))
	for k, vals := range art.Cells {
		idx, err := strconv.Atoi(k)
		if err != nil {
			return nil, fmt.Errorf("artifact %q invalid cell key %q: %w", path, k, err)
		}
		if len(vals) == 0 {
			continue
		}
		for _, v := range vals {
			if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
				return nil, fmt.Errorf("artifact %q cell %d contains non-positive or non-finite sample %v", path, idx, v)
			}
		}
		val := 0.0
		if useMedian {
			sorted := append([]float64(nil), vals...)
			sort.Float64s(sorted)
			mid := len(sorted) / 2
			if len(sorted)%2 == 1 {
				val = sorted[mid]
			} else {
				val = (sorted[mid-1] + sorted[mid]) / 2.0
			}
		} else {
			sum := 0.0
			for _, v := range vals {
				sum += v
			}
			val = sum / float64(len(vals))
		}
		out[idx] = CellMetric{Value: val, Replicates: len(vals)}
	}
	return out, nil
}

// ReviewClaim recomputes the claimed delta from raw artifacts and verifies sealed manifests.
// It launches no jobs and edits no source files.
func ReviewClaim(ctx context.Context, db *store.DB, req ClaimReviewRequest) (ReviewResult, error) {
	res := ReviewResult{Kind: "claim"}
	if req.Claim == "" || req.SubjectArtifact == "" || req.ReferenceArtifact == "" {
		res.Verdict = "INVALID_INPUT"
		res.Findings = append(res.Findings, Finding{
			Severity: "CRITICAL",
			Finding:  "missing required claim text, subject_artifact, or reference_artifact",
			TracedTo: "request",
		})
		return res, nil
	}
	tol := req.ClaimTolerancePct
	if tol <= 0 {
		tol = 0.25
	}

	if req.SealRoot != "" && db != nil && req.CampaignID != "" {
		mismatches, err := db.VerifySealedManifests(ctx, req.CampaignID, req.SealRoot)
		if err != nil {
			for _, mm := range mismatches {
				res.Findings = append(res.Findings, Finding{
					Severity: "CRITICAL",
					Finding:  "sealed artifact/script tampered: " + mm,
					TracedTo: "sealed_manifests",
				})
			}
			if len(mismatches) == 0 {
				res.Findings = append(res.Findings, Finding{
					Severity: "CRITICAL",
					Finding:  "sealed manifest check failed: " + err.Error(),
					TracedTo: "sealed_manifests",
				})
			}
			res.Verdict = "NOT_SUPPORTED"
			if err := persistReview(ctx, db, req.CampaignID, req.TargetID, req.Reviewer, &res); err != nil {
				return res, err
			}
			return res, nil
		}
	}

	subMetrics, err := loadArtifactMetricsMode(req.SubjectArtifact, req.UseMedian)
	if err != nil {
		res.Verdict = "NOT_SUPPORTED"
		res.Findings = append(res.Findings, Finding{Severity: "CRITICAL", Finding: "cannot read subject artifact: " + err.Error(), TracedTo: req.SubjectArtifact})
		if perr := persistReview(ctx, db, req.CampaignID, req.TargetID, req.Reviewer, &res); perr != nil {
			return res, perr
		}
		return res, nil
	}
	refMetrics, err := loadArtifactMetricsMode(req.ReferenceArtifact, req.UseMedian)
	if err != nil {
		res.Verdict = "NOT_SUPPORTED"
		res.Findings = append(res.Findings, Finding{Severity: "CRITICAL", Finding: "cannot read reference artifact: " + err.Error(), TracedTo: req.ReferenceArtifact})
		if perr := persistReview(ctx, db, req.CampaignID, req.TargetID, req.Reviewer, &res); perr != nil {
			return res, perr
		}
		return res, nil
	}

	dec := EvaluateDecision(req.Protocol, req.Cells, subMetrics, refMetrics)
	if strings.EqualFold(strings.TrimSpace(req.ObjectiveMode), "total_time") && dec.Verdict != VerdictInvalid {
		var wSub, wRef float64
		for _, c := range req.Cells {
			if c.Weight <= 0 {
				continue
			}
			wSub += c.Weight * subMetrics[c.CellIndex].Value
			wRef += c.Weight * refMetrics[c.CellIndex].Value
		}
		if wRef > 0 && wSub > 0 {
			var totalDelta float64
			if req.Protocol.Direction == "maximize" {
				totalDelta = 100.0 * (wSub/wRef - 1.0)
			} else {
				totalDelta = 100.0 * (1.0 - wSub/wRef)
			}
			dec.WeightedGeomeanDeltaPct = &totalDelta
			if req.Protocol.MaxCellRegressionPct == nil || dec.WorstCellDeltaPct == nil || *dec.WorstCellDeltaPct >= -(*req.Protocol.MaxCellRegressionPct)-fpEps {
				switch {
				case totalDelta >= req.Protocol.MinWinPct-fpEps:
					dec.Verdict = VerdictWin
					dec.Reason = fmt.Sprintf("weighted total_time +%.2f%% >= min_win_pct %.2f%%", totalDelta, req.Protocol.MinWinPct)
				case totalDelta > req.Protocol.NoiseFloorPct+fpEps:
					dec.Verdict = VerdictViable
					dec.Reason = fmt.Sprintf("weighted total_time +%.2f%% above noise %.2f%% but below win %.2f%%", totalDelta, req.Protocol.NoiseFloorPct, req.Protocol.MinWinPct)
				case totalDelta < -req.Protocol.NoiseFloorPct-fpEps:
					dec.Verdict = VerdictLoss
					dec.Reason = fmt.Sprintf("weighted total_time %.2f%% regressed beyond noise floor -%.2f%%", totalDelta, req.Protocol.NoiseFloorPct)
				default:
					dec.Verdict = VerdictNeutral
					dec.Reason = fmt.Sprintf("weighted total_time delta %.2f%% within noise floor ±%.2f%%", totalDelta, req.Protocol.NoiseFloorPct)
				}
			}
		}
	}
	res.Decision = &dec
	res.RecomputedDeltaPct = dec.WeightedGeomeanDeltaPct

	if dec.Verdict == VerdictInvalid || dec.Verdict == VerdictLoss || dec.Verdict == VerdictNeutral {
		res.Verdict = "NOT_SUPPORTED"
		res.Findings = append(res.Findings, Finding{
			Severity: "CRITICAL",
			Finding:  fmt.Sprintf("recomputed verdict is %s: %s", dec.Verdict, dec.Reason),
			TracedTo: "raw_artifacts",
		})
		if err := persistReview(ctx, db, req.CampaignID, req.TargetID, req.Reviewer, &res); err != nil {
			return res, err
		}
		return res, nil
	}

	if dec.WeightedGeomeanDeltaPct != nil {
		diff := math.Abs(*dec.WeightedGeomeanDeltaPct - req.ClaimedDeltaPct)
		if diff > tol {
			res.Verdict = "NOT_SUPPORTED"
			res.Findings = append(res.Findings, Finding{
				Severity: "HIGH",
				Finding:  fmt.Sprintf("claimed %.2f%% differs from recomputed %.2f%% by %.2f%% (> tolerance %.2f%%)", req.ClaimedDeltaPct, *dec.WeightedGeomeanDeltaPct, diff, tol),
				TracedTo: "raw_artifacts",
			})
			if err := persistReview(ctx, db, req.CampaignID, req.TargetID, req.Reviewer, &res); err != nil {
				return res, err
			}
			return res, nil
		}
	}

	res.Verdict = "CONFIRMED"
	res.Passed = true
	if err := persistReview(ctx, db, req.CampaignID, req.TargetID, req.Reviewer, &res); err != nil {
		return res, err
	}
	return res, nil
}

// StopReviewRequest challenges a claimed termination decision using headroom & remaining budget.
type StopReviewRequest struct {
	CampaignID         string          `json:"campaign_id"`
	TargetID           string          `json:"target_id"`
	TerminationClass   string          `json:"termination_class"` // TargetMet | Plateau | MaxRounds | BudgetExhausted | HardwareCeiling
	BudgetRemaining    int             `json:"budget_remaining"`
	UnexaminedFamilies []string        `json:"unexamined_families"`
	Headroom           *HeadroomReport `json:"headroom,omitempty"`
	MinCeilingPct      float64         `json:"min_ceiling_pct,omitempty"` // default 2.0%
}

// ReviewStop attacks a proposed stop and returns up to 3 priced continuations when premature.
func ReviewStop(ctx context.Context, db *store.DB, req StopReviewRequest) (ReviewResult, error) {
	res := ReviewResult{Kind: "stop"}
	if req.TerminationClass == "" {
		res.Verdict = "INVALID_INPUT"
		res.Findings = append(res.Findings, Finding{Severity: "CRITICAL", Finding: "missing termination_class", TracedTo: "request"})
		return res, nil
	}
	minCeil := req.MinCeilingPct
	if minCeil <= 0 {
		minCeil = 2.0
	}

	// Hard termination contracts are justified directly.
	if req.TerminationClass == string(CloseTargetMet) ||
		req.TerminationClass == string(CloseMaxRounds) ||
		req.TerminationClass == "BudgetExhausted" && req.BudgetRemaining <= 0 {
		res.Verdict = "EXIT_JUSTIFIED"
		res.Passed = true
		if err := persistReview(ctx, db, req.CampaignID, req.TargetID, "", &res); err != nil {
			return res, err
		}
		return res, nil
	}

	ceiling := 0.0
	if req.Headroom != nil {
		ceiling = req.Headroom.E2ECeilingPct
	}
	if req.BudgetRemaining > 0 && len(req.UnexaminedFamilies) > 0 && ceiling >= minCeil {
		res.Verdict = "CONTINUE_RECOMMENDED"
		res.Passed = false
		res.Findings = append(res.Findings, Finding{
			Severity: "HIGH",
			Finding:  fmt.Sprintf("premature stop (%s): %.2f%% E2E headroom remains with %d budget unit(s) and %d unexamined families", req.TerminationClass, ceiling, req.BudgetRemaining, len(req.UnexaminedFamilies)),
			TracedTo: "headroom_ledger",
		})
		limit := 3
		if len(req.UnexaminedFamilies) < limit {
			limit = len(req.UnexaminedFamilies)
		}
		for i := 0; i < limit; i++ {
			fam := req.UnexaminedFamilies[i]
			maxGain := ceiling
			if req.Headroom != nil && i < len(req.Headroom.RankedTargets) {
				maxGain = req.Headroom.RankedTargets[i].WeightedCeilingPct
			}
			res.Continuations = append(res.Continuations, Continuation{
				Family:        fam,
				Action:        fmt.Sprintf("Run targeted hypothesis screen on unexamined family %q", fam),
				EstimatedCost: "1-2 paired T1/T2 trials",
				MaxGainPct:    maxGain,
			})
		}
		if err := persistReview(ctx, db, req.CampaignID, req.TargetID, "", &res); err != nil {
			return res, err
		}
		return res, nil
	}

	res.Verdict = "EXIT_JUSTIFIED"
	res.Passed = true
	if err := persistReview(ctx, db, req.CampaignID, req.TargetID, "", &res); err != nil {
		return res, err
	}
	return res, nil
}

func persistReview(ctx context.Context, db *store.DB, campaignID, targetID, reviewer string, res *ReviewResult) error {
	if db == nil || campaignID == "" {
		return nil
	}
	fj, _ := json.Marshal(res.Findings)
	cj, _ := json.Marshal(res.Continuations)
	id, err := db.InsertReview(ctx, store.Review{
		CampaignID:        campaignID,
		Kind:              res.Kind,
		TargetID:          targetID,
		Reviewer:          reviewer,
		Verdict:           res.Verdict,
		Passed:            res.Passed,
		FindingsJSON:      string(fj),
		ContinuationsJSON: string(cj),
	})
	if err != nil {
		return fmt.Errorf("persist %s review: %w", res.Kind, err)
	}
	res.ReviewID = id
	return nil
}
