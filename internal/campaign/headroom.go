package campaign

import (
	"fmt"
	"math"
	"sort"
)

// OpKey identifies one canonical operator inside a model/kernel regime.
type OpKey struct {
	LayerKind string `json:"layer_kind"`
	Operator  string `json:"operator"`
}

func (k OpKey) String() string { return k.LayerKind + "::" + k.Operator }

// RooflineRow represents one leaf ("op"/"sub"), "fused" parent, or "total" floor row
// (distilled from TPU Agent Suite framework/hc/headroom.py).
type RooflineRow struct {
	LayerKind    string  `json:"layer_kind"`
	Operator     string  `json:"operator"`
	Role         string  `json:"role"` // op | sub | fused | total
	Parent       string  `json:"parent,omitempty"`
	LayerTotalMs float64 `json:"layer_total_ms"`
	Passes       int     `json:"passes,omitempty"`
}

// ProfileBlock records the measured time for one or more reconciled canonical operators.
type ProfileBlock struct {
	Ops        []OpKey `json:"ops"`
	MeasuredMs float64 `json:"measured_ms"`
}

// RelayoutBlock records redundant layout-conversion/copy overhead on an edge.
type RelayoutBlock struct {
	Edge       string  `json:"edge"`
	MeasuredMs float64 `json:"measured_ms"`
}

// RegimeInput joins roofline floors with reconciled measurements for one workload regime.
type RegimeInput struct {
	Name           string          `json:"name"`
	StepMs         float64         `json:"step_ms"`
	Weight         float64         `json:"weight"`
	RooflineRows   []RooflineRow   `json:"roofline_rows"`
	ProfileBlocks  []ProfileBlock  `json:"profile_blocks"`
	RelayoutBlocks []RelayoutBlock `json:"relayout_blocks,omitempty"`
}

// OpHeadroom reports dynamic headroom for one target operator (nil HeadroomMs when unprofiled).
type OpHeadroom struct {
	Op         OpKey    `json:"op"`
	Status     string   `json:"status"` // exact | subsumed | unprofiled
	FloorMs    *float64 `json:"floor_ms,omitempty"`
	MeasuredMs *float64 `json:"measured_ms,omitempty"`
	HeadroomMs *float64 `json:"headroom_ms,omitempty"`
	PctOfStep  *float64 `json:"pct_of_step,omitempty"`
}

// RegimeHeadroom summarizes headroom across one regime.
type RegimeHeadroom struct {
	Name          string       `json:"name"`
	StepMs        float64      `json:"step_ms"`
	Weight        float64      `json:"weight"`
	TotalHeadMs   float64      `json:"total_headroom_ms"`
	CeilingPct    float64      `json:"ceiling_pct"`
	RelayoutMs    float64      `json:"relayout_ms"`
	OpBreakdowns  []OpHeadroom `json:"op_breakdowns"`
}

// RankedTarget ranks operators across all weighted regimes by recoverable end-to-end ceiling %.
type RankedTarget struct {
	Op                  OpKey   `json:"op"`
	WeightedCeilingPct  float64 `json:"weighted_ceiling_pct"`
	Status              string  `json:"status"`
}

// HeadroomReport is the full dynamic Roofline headroom ledger used by scheduler & Stop reviewer.
type HeadroomReport struct {
	E2ECeilingPct float64          `json:"e2e_ceiling_pct"`
	Regimes       []RegimeHeadroom `json:"regimes"`
	RankedTargets []RankedTarget   `json:"ranked_targets"`
}

type expandedRoofline struct {
	leafFloors map[OpKey]float64
	expansion  map[OpKey][]OpKey
}

func buildRegimeRoofline(name string, rows []RooflineRow) (expandedRoofline, error) {
	leafFloors := make(map[OpKey]float64)
	fusedChildren := make(map[OpKey][]OpKey)
	expansion := make(map[OpKey][]OpKey)
	var fusedOrder []OpKey

	for i, row := range rows {
		if row.Role == "total" {
			continue
		}
		if row.Role != "op" && row.Role != "sub" && row.Role != "fused" {
			return expandedRoofline{}, fmt.Errorf("regime %q row %d: invalid role %q", name, i, row.Role)
		}
		if row.LayerKind == "" || row.Operator == "" {
			return expandedRoofline{}, fmt.Errorf("regime %q row %d: layer_kind and operator required", name, i)
		}
		if math.IsNaN(row.LayerTotalMs) || math.IsInf(row.LayerTotalMs, 0) || row.LayerTotalMs < 0 {
			return expandedRoofline{}, fmt.Errorf("regime %q row %d: invalid layer_total_ms %v", name, i, row.LayerTotalMs)
		}
		passes := row.Passes
		if passes <= 0 {
			passes = 1
		}
		key := OpKey{LayerKind: row.LayerKind, Operator: row.Operator}
		if row.Role == "fused" {
			fusedOrder = append(fusedOrder, key)
			continue
		}
		if _, dup := leafFloors[key]; dup {
			return expandedRoofline{}, fmt.Errorf("regime %q duplicate operator %s", name, key)
		}
		leafFloors[key] = row.LayerTotalMs / float64(passes)
		expansion[key] = []OpKey{key}
		if row.Role == "sub" {
			if row.Parent == "" {
				return expandedRoofline{}, fmt.Errorf("regime %q sub row %s missing parent", name, key)
			}
			pk := OpKey{LayerKind: row.LayerKind, Operator: row.Parent}
			fusedChildren[pk] = append(fusedChildren[pk], key)
		}
	}

	for _, fk := range fusedOrder {
		if _, clash := expansion[fk]; clash {
			return expandedRoofline{}, fmt.Errorf("regime %q fused operator %s collides with leaf", name, fk)
		}
		kids := fusedChildren[fk]
		if len(kids) == 0 {
			return expandedRoofline{}, fmt.Errorf("regime %q fused operator %s has no 'sub' children", name, fk)
		}
		expansion[fk] = kids
	}
	return expandedRoofline{leafFloors: leafFloors, expansion: expansion}, nil
}

// ComputeHeadroom reconciles roofline floors with measured profile blocks and classifies each
// target operator as exact, subsumed, or unprofiled (leaving unprofiled metrics nil).
func ComputeHeadroom(regimes []RegimeInput, targetOps []OpKey) (HeadroomReport, error) {
	if len(regimes) == 0 {
		return HeadroomReport{}, fmt.Errorf("at least one regime is required")
	}
	rep := HeadroomReport{}
	sumW := 0.0
	weightedCeiling := 0.0
	opWeighted := make(map[OpKey]float64)
	opStatus := make(map[OpKey]string)

	for _, reg := range regimes {
		if reg.StepMs <= 0 {
			return HeadroomReport{}, fmt.Errorf("regime %q step_ms must be > 0", reg.Name)
		}
		w := reg.Weight
		if w <= 0 {
			w = 1.0
		}
		sumW += w

		rf, err := buildRegimeRoofline(reg.Name, reg.RooflineRows)
		if err != nil {
			return HeadroomReport{}, err
		}

		// Expand each profile block into its covered leaf set.
		type blockInfo struct {
			leaves     map[OpKey]bool
			measuredMs float64
			floorMs    float64
		}
		blocks := make([]blockInfo, 0, len(reg.ProfileBlocks))
		for _, pb := range reg.ProfileBlocks {
			leaves := make(map[OpKey]bool)
			for _, op := range pb.Ops {
				if kids, ok := rf.expansion[op]; ok {
					for _, k := range kids {
						leaves[k] = true
					}
				} else {
					leaves[op] = true
				}
			}
			fl := 0.0
			for lk := range leaves {
				fl += rf.leafFloors[lk]
			}
			blocks = append(blocks, blockInfo{leaves: leaves, measuredMs: pb.MeasuredMs, floorMs: fl})
		}

		rh := RegimeHeadroom{Name: reg.Name, StepMs: reg.StepMs, Weight: w}
		for _, rb := range reg.RelayoutBlocks {
			if rb.MeasuredMs > 0 {
				rh.RelayoutMs += rb.MeasuredMs
			}
		}

		targets := targetOps
		if len(targets) == 0 {
			for k := range rf.expansion {
				targets = append(targets, k)
			}
			sort.Slice(targets, func(i, j int) bool { return targets[i].String() < targets[j].String() })
		}

		regTotalHead := rh.RelayoutMs
		for _, op := range targets {
			kids, hasFloor := rf.expansion[op]
			if !hasFloor {
				kids = []OpKey{op}
			}
			targetLeaves := make(map[OpKey]bool, len(kids))
			for _, k := range kids {
				targetLeaves[k] = true
			}

			exactIdx := -1
			subsumedIdx := -1
			for bi, b := range blocks {
				if len(b.leaves) == len(targetLeaves) && containsAll(b.leaves, targetLeaves) {
					exactIdx = bi
					break
				}
				if subsumedIdx < 0 && containsAll(b.leaves, targetLeaves) {
					subsumedIdx = bi
				}
			}

			oh := OpHeadroom{Op: op, Status: "unprofiled"}
			switch {
			case exactIdx >= 0:
				b := blocks[exactIdx]
				oh.Status = "exact"
				fl := b.floorMs
				meas := b.measuredMs
				head := math.Max(0, meas-fl)
				pct := (head / reg.StepMs) * 100.0
				oh.FloorMs = &fl
				oh.MeasuredMs = &meas
				oh.HeadroomMs = &head
				oh.PctOfStep = &pct
				regTotalHead += head
				opWeighted[op] += w * pct
				opStatus[op] = "exact"
			case subsumedIdx >= 0:
				b := blocks[subsumedIdx]
				oh.Status = "subsumed"
				fl := b.floorMs
				meas := b.measuredMs
				head := math.Max(0, meas-fl)
				pct := (head / reg.StepMs) * 100.0
				oh.FloorMs = &fl
				oh.MeasuredMs = &meas
				oh.HeadroomMs = &head
				oh.PctOfStep = &pct
				if opStatus[op] != "exact" {
					opStatus[op] = "subsumed"
				}
			default:
				if opStatus[op] == "" {
					opStatus[op] = "unprofiled"
				}
			}
			rh.OpBreakdowns = append(rh.OpBreakdowns, oh)
		}

		rh.TotalHeadMs = regTotalHead
		rh.CeilingPct = math.Min(100.0, (regTotalHead/reg.StepMs)*100.0)
		weightedCeiling += w * rh.CeilingPct
		rep.Regimes = append(rep.Regimes, rh)
	}

	if sumW > 0 {
		rep.E2ECeilingPct = weightedCeiling / sumW
	}
	for op, wp := range opWeighted {
		rep.RankedTargets = append(rep.RankedTargets, RankedTarget{
			Op:                 op,
			WeightedCeilingPct: wp / sumW,
			Status:             opStatus[op],
		})
	}
	sort.Slice(rep.RankedTargets, func(i, j int) bool {
		if rep.RankedTargets[i].WeightedCeilingPct != rep.RankedTargets[j].WeightedCeilingPct {
			return rep.RankedTargets[i].WeightedCeilingPct > rep.RankedTargets[j].WeightedCeilingPct
		}
		return rep.RankedTargets[i].Op.String() < rep.RankedTargets[j].Op.String()
	})
	return rep, nil
}

func containsAll(superset, subset map[OpKey]bool) bool {
	for k := range subset {
		if !superset[k] {
			return false
		}
	}
	return true
}
