package campaign

import (
	"context"
	"fmt"
	"math"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Verdict matches TPU Agent Suite framework/hc/decisions.py five-state verdicts.
type Verdict string

const (
	VerdictWin     Verdict = "WIN"
	VerdictViable  Verdict = "VIABLE"
	VerdictNeutral Verdict = "NEUTRAL"
	VerdictLoss    Verdict = "LOSS"
	VerdictInvalid Verdict = "INVALID"
)

// CloseReason matches TPU Agent Suite automatic campaign stopping rules.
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

		// ratio > 1.0 always means improvement (faster latency when minimizing, higher throughput when maximizing).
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
		// Match perCell latency-reduction % units: 100 * (1 - geomean(sub/ref)).
		geomeanDeltaPct = (1.0 - math.Exp(-sumWLogRatio/sumW)) * 100.0
	}

	res := DecisionEval{
		WeightedGeomeanDeltaPct: &geomeanDeltaPct,
		WorstCellDeltaPct:       &worst,
		PerCellDeltasPct:        perCell,
	}

	if proto.MaxCellRegressionPct != nil && worst < -(*proto.MaxCellRegressionPct)-fpEps {
		res.Verdict = VerdictLoss
		res.Reason = fmt.Sprintf("per-cell regression guardrail breached: worst cell %.2f%% < -%.2f%%", worst, *proto.MaxCellRegressionPct)
		return res
	}
	switch {
	case geomeanDeltaPct >= proto.MinWinPct-fpEps:
		res.Verdict = VerdictWin
		res.Reason = fmt.Sprintf("weighted geomean improvement %.2f%% >= min_win_pct %.2f%% (worst cell %.2f%%)", geomeanDeltaPct, proto.MinWinPct, worst)
	case geomeanDeltaPct > proto.NoiseFloorPct+fpEps:
		res.Verdict = VerdictViable
		res.Reason = fmt.Sprintf("weighted geomean improvement %.2f%% above noise floor %.2f%% (below min_win %.2f%%)", geomeanDeltaPct, proto.NoiseFloorPct, proto.MinWinPct)
	case geomeanDeltaPct < -proto.NoiseFloorPct-fpEps:
		res.Verdict = VerdictLoss
		res.Reason = fmt.Sprintf("weighted geomean regression %.2f%% < -noise_floor %.2f%%", geomeanDeltaPct, proto.NoiseFloorPct)
	default:
		res.Verdict = VerdictNeutral
		res.Reason = fmt.Sprintf("weighted geomean delta %.2f%% within noise floor ±%.2f%%", geomeanDeltaPct, proto.NoiseFloorPct)
	}
	return res
}

// Manager coordinates sealed campaigns, rounds, and automatic stopping rules over SQLite.
type Manager struct {
	DB *store.DB
}

// NewManager wraps a store.DB.
func NewManager(db *store.DB) *Manager { return &Manager{DB: db} }

// OpenCampaign creates the protocol, campaign, and optionally seals scripts under sealRoot.
func (m *Manager) OpenCampaign(
	ctx context.Context,
	id, name string,
	proto store.Protocol,
	cells []store.ProtocolCell,
	sealRoot string,
	sealRelPaths []string,
) (store.Campaign, []store.SealedEntry, error) {
	pid, err := m.DB.CreateProtocol(ctx, proto, cells)
	if err != nil {
		return store.Campaign{}, nil, err
	}
	c := store.Campaign{
		ID:         id,
		Name:       name,
		ProtocolID: &pid,
		State:      "active",
	}
	if err := m.DB.CreateCampaign(ctx, c); err != nil {
		return store.Campaign{}, nil, err
	}
	var sealed []store.SealedEntry
	if sealRoot != "" && len(sealRelPaths) > 0 {
		sealed, err = m.DB.RecordSealedManifest(ctx, id, sealRoot, sealRelPaths)
		if err != nil {
			return store.Campaign{}, nil, err
		}
	}
	got, err := m.DB.GetCampaign(ctx, id)
	return got, sealed, err
}

// VerifySealed checks that no pinned protocol script or artifact has been tampered with.
func (m *Manager) VerifySealed(ctx context.Context, campaignID, sealRoot string) ([]string, error) {
	return m.DB.VerifySealedManifests(ctx, campaignID, sealRoot)
}

// OpenRound opens a new sequential round inside an active campaign.
func (m *Manager) OpenRound(ctx context.Context, campaignID, championNodeID string) (store.Round, error) {
	c, err := m.DB.GetCampaign(ctx, campaignID)
	if err != nil {
		return store.Round{}, err
	}
	if c.State != "active" {
		return store.Round{}, fmt.Errorf("campaign %q is %s (must be active)", campaignID, c.State)
	}
	return m.DB.OpenRound(ctx, campaignID, championNodeID)
}

// CloseRoundResult reports round closure and whether an automatic stopping rule fired.
type CloseRoundResult struct {
	Round       store.Round  `json:"round"`
	BarrenCount int          `json:"barren_count"`
	Closed      bool         `json:"campaign_closed"`
	CloseReason *CloseReason `json:"close_reason,omitempty"`
}

// CloseRound closes the currently open round, updates barren streak, and evaluates
// TargetMet -> Plateau -> MaxRounds stopping rules.
func (m *Manager) CloseRound(
	ctx context.Context,
	campaignID string,
	promotedWin bool,
	newChampionID string,
	overallImprovementPct float64,
	summary string,
) (CloseRoundResult, error) {
	c, err := m.DB.GetCampaign(ctx, campaignID)
	if err != nil {
		return CloseRoundResult{}, err
	}
	rnd, ok, err := m.DB.GetOpenRound(ctx, campaignID)
	if err != nil {
		return CloseRoundResult{}, err
	}
	if !ok {
		return CloseRoundResult{}, fmt.Errorf("campaign %q has no open round", campaignID)
	}
	if err := m.DB.CloseRound(ctx, rnd.ID, summary); err != nil {
		return CloseRoundResult{}, err
	}
	rnd.State = "closed"
	rnd.Summary = summary

	barren := c.BarrenRounds
	var champPtr *string
	if promotedWin {
		barren = 0
		if newChampionID != "" {
			champPtr = &newChampionID
		}
	} else {
		barren++
	}

	var reason *CloseReason
	if c.ProtocolID != nil {
		proto, _, err := m.DB.GetProtocol(ctx, *c.ProtocolID)
		if err != nil {
			return CloseRoundResult{}, err
		}
		switch {
		case proto.TargetImprovementPct != nil && overallImprovementPct >= *proto.TargetImprovementPct-fpEps:
			r := CloseTargetMet
			reason = &r
		case proto.MaxBarrenRounds != nil && barren >= *proto.MaxBarrenRounds:
			r := ClosePlateau
			reason = &r
		case proto.MaxRounds != nil && rnd.RoundNumber >= *proto.MaxRounds:
			r := CloseMaxRounds
			reason = &r
		}
	}

	nextState := "active"
	var closeStr *string
	if reason != nil {
		nextState = "closed"
		s := string(*reason)
		closeStr = &s
	}
	if err := m.DB.UpdateCampaignProgress(ctx, campaignID, champPtr, barren, nextState, closeStr); err != nil {
		return CloseRoundResult{}, err
	}
	return CloseRoundResult{
		Round:       rnd,
		BarrenCount: barren,
		Closed:      reason != nil,
		CloseReason: reason,
	}, nil
}
