package bench

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// AmdahlAllocation assigns campaign submission quota to one ranked operator.
type AmdahlAllocation struct {
	Name                   string  `json:"name"`
	DurationUs             float64 `json:"duration_us"`
	SharePct               float64 `json:"share_pct"`
	MaxE2ESpeedup          float64 `json:"max_e2e_speedup"`
	RecommendedSubmissions int     `json:"recommended_submissions"`
	SourceFile             string  `json:"source_file,omitempty"`
	SourceLine             *int    `json:"source_line,omitempty"`
	SourceSymbol           string  `json:"source_symbol,omitempty"`
}

// AmdahlCampaignPlan is a multi-operator optimization budget plan derived from Amdahl ranking
// (AutoKernel arXiv:2603.21331).
type AmdahlCampaignPlan struct {
	TotalBudget int                `json:"total_budget"`
	TopK        int                `json:"top_k"`
	Targets     []AmdahlAllocation `json:"targets"`
}

// AllocateAmdahlBudget distributes totalBudget submissions across the top-K patchable
// Amdahl-ranked operators proportionally to their recoverable end-to-end latency share
// (floor >= 2 when feasible). Non-patchable operators receive zero budget.
func AllocateAmdahlBudget(rep verify.AmdahlRankReport, totalBudget, topK int) AmdahlCampaignPlan {
	if topK <= 0 {
		topK = 5
	}
	var patchable []verify.AmdahlOpRanked
	for _, op := range rep.Ranked {
		if !op.Patchable || op.SpeedupCapUsed <= 1.0 {
			continue
		}
		patchable = append(patchable, op)
	}
	if len(patchable) < topK {
		topK = len(patchable)
	}
	plan := AmdahlCampaignPlan{
		TotalBudget: totalBudget,
		TopK:        topK,
	}
	if totalBudget <= 0 || topK == 0 {
		return plan
	}
	selected := append([]verify.AmdahlOpRanked{}, patchable[:topK]...)
	sort.Slice(selected, func(i, j int) bool {
		if selected[i].CappedCeiling != selected[j].CappedCeiling {
			return selected[i].CappedCeiling > selected[j].CappedCeiling
		}
		return selected[i].SharePct > selected[j].SharePct
	})
	weights := make([]float64, len(selected))
	weightSum := 0.0
	for i, op := range selected {
		w := op.SharePct
		if w <= 0 {
			w = op.DurationUs
		}
		if w <= 0 {
			w = 1.0
		}
		w *= 1 - 1/op.SpeedupCapUsed // only this part of the time can go away
		weights[i] = w
		weightSum += w
	}
	allocs := make([]int, len(selected))
	minEach := 0
	if totalBudget >= 2*len(selected) {
		minEach = 2
	} else if totalBudget >= len(selected) {
		minEach = 1
	}
	rem := totalBudget - minEach*len(selected)
	used := minEach * len(selected)
	type fracItem struct {
		idx  int
		frac float64
	}
	fracs := make([]fracItem, len(selected))
	for i := range selected {
		allocs[i] = minEach
		if rem > 0 && weightSum > 0 {
			exact := float64(rem) * weights[i] / weightSum
			whole := int(exact)
			allocs[i] += whole
			used += whole
			fracs[i] = fracItem{idx: i, frac: exact - float64(whole)}
		}
	}
	sort.Slice(fracs, func(i, j int) bool {
		if fracs[i].frac != fracs[j].frac {
			return fracs[i].frac > fracs[j].frac
		}
		return fracs[i].idx < fracs[j].idx
	})
	for i := 0; used < totalBudget && i < len(fracs); i++ {
		allocs[fracs[i].idx]++
		used++
	}
	plan.Targets = make([]AmdahlAllocation, 0, len(selected))
	for i, op := range selected {
		plan.Targets = append(plan.Targets, AmdahlAllocation{
			Name:                   op.Name,
			DurationUs:             op.DurationUs,
			SharePct:               op.SharePct,
			MaxE2ESpeedup:          op.CappedCeiling,
			RecommendedSubmissions: allocs[i],
			SourceFile:             op.SourceFile,
			SourceLine:             op.SourceLine,
			SourceSymbol:           op.SourceSymbol,
		})
	}
	return plan
}

// AmdahlOpDelta compares per-pass latency of one operator between baseline and candidate traces.
type AmdahlOpDelta struct {
	Name        string  `json:"name"`
	BaselineUs  float64 `json:"baseline_us"`
	CandidateUs float64 `json:"candidate_us"`
	DeltaUs     float64 `json:"delta_us"`
	Speedup     float64 `json:"speedup,omitempty"`
	GainPct     float64 `json:"gain_pct"`
	Regressed   bool    `json:"regressed,omitempty"`
}

// AmdahlComparisonReport summarizes per-pass normalized end-to-end and per-operator Amdahl deltas.
type AmdahlComparisonReport struct {
	BaselinePasses       int                     `json:"baseline_passes"`
	CandidatePasses      int                     `json:"candidate_passes"`
	BaselinePerPassUs    float64                 `json:"baseline_per_pass_us"`
	CandidatePerPassUs   float64                 `json:"candidate_per_pass_us"`
	PerPassSpeedup       float64                 `json:"per_pass_speedup"`
	PerPassGainPct       float64                 `json:"per_pass_gain_pct"`
	RegressedOps         []AmdahlOpDelta         `json:"regressed_ops,omitempty"`
	OperatorDeltas       []AmdahlOpDelta         `json:"operator_deltas"`
	TotalDurationUs      float64                 `json:"total_duration_us"`
	PatchableSharePct    float64                 `json:"patchable_share_pct"`
	NonPatchableSharePct float64                 `json:"non_patchable_share_pct"`
	Ranked               []verify.AmdahlOpRanked `json:"ranked"`
	CampaignPlan         *AmdahlCampaignPlan     `json:"campaign_plan,omitempty"`
}

// NormalizeAmdahlOpsPerPass divides cumulative trace durations by passes (>=1) so traces captured
// with different repetition/warmup pass counts (e.g. 4 passes vs 2 passes) compare on equal footing.
func NormalizeAmdahlOpsPerPass(ops []verify.AmdahlOpInput, passes int) []verify.AmdahlOpInput {
	if passes <= 1 {
		out := make([]verify.AmdahlOpInput, len(ops))
		copy(out, ops)
		return out
	}
	div := float64(passes)
	out := make([]verify.AmdahlOpInput, len(ops))
	for i, op := range ops {
		cp := op
		cp.DurationUs = op.DurationUs / div
		out[i] = cp
	}
	return out
}

// CompareAmdahlRanks compares per-pass normalized baseline and candidate AmdahlRankReports and
// surfaces operators that regressed beyond noise (>5% and >=5 us slower per pass).
func CompareAmdahlRanks(baseRep, candRep verify.AmdahlRankReport, basePasses, candPasses int) AmdahlComparisonReport {
	if basePasses <= 0 {
		basePasses = 1
	}
	if candPasses <= 0 {
		candPasses = 1
	}
	baseByOp := make(map[string]float64, len(baseRep.Ranked))
	seen := make(map[string]bool, len(baseRep.Ranked)+len(candRep.Ranked))
	var names []string
	for _, op := range baseRep.Ranked {
		baseByOp[op.Name] += op.DurationUs
		if !seen[op.Name] {
			seen[op.Name] = true
			names = append(names, op.Name)
		}
	}
	candByOp := make(map[string]float64, len(candRep.Ranked))
	for _, op := range candRep.Ranked {
		candByOp[op.Name] += op.DurationUs
		if !seen[op.Name] {
			seen[op.Name] = true
			names = append(names, op.Name)
		}
	}

	deltas := make([]AmdahlOpDelta, 0, len(names))
	var regressed []AmdahlOpDelta
	for _, name := range names {
		bu := baseByOp[name]
		cu := candByOp[name]
		du := cu - bu
		var spd, gain float64
		if bu > 0 && cu > 0 {
			spd = bu / cu
			gain = memory.ReductionPctFromSpeedup(spd)
		} else if bu > 0 && cu == 0 {
			gain = 100.0
		}
		isReg := (bu > 0 && cu > bu*1.05 && du >= 5.0) || (bu == 0 && cu >= 50.0)
		row := AmdahlOpDelta{
			Name:        name,
			BaselineUs:  bu,
			CandidateUs: cu,
			DeltaUs:     du,
			Speedup:     spd,
			GainPct:     gain,
			Regressed:   isReg,
		}
		deltas = append(deltas, row)
		if isReg {
			regressed = append(regressed, row)
		}
	}
	sort.Slice(deltas, func(i, j int) bool {
		if deltas[i].DeltaUs != deltas[j].DeltaUs {
			return deltas[i].DeltaUs > deltas[j].DeltaUs
		}
		return deltas[i].Name < deltas[j].Name
	})
	sort.Slice(regressed, func(i, j int) bool {
		if regressed[i].DeltaUs != regressed[j].DeltaUs {
			return regressed[i].DeltaUs > regressed[j].DeltaUs
		}
		return regressed[i].Name < regressed[j].Name
	})

	var totalSpd, totalGain float64
	if baseRep.TotalDurationUs > 0 && candRep.TotalDurationUs > 0 {
		totalSpd = baseRep.TotalDurationUs / candRep.TotalDurationUs
		totalGain = memory.ReductionPctFromSpeedup(totalSpd)
	}
	return AmdahlComparisonReport{
		BaselinePasses:       basePasses,
		CandidatePasses:      candPasses,
		BaselinePerPassUs:    baseRep.TotalDurationUs,
		CandidatePerPassUs:   candRep.TotalDurationUs,
		PerPassSpeedup:       totalSpd,
		PerPassGainPct:       totalGain,
		RegressedOps:         regressed,
		OperatorDeltas:       deltas,
		TotalDurationUs:      candRep.TotalDurationUs,
		PatchableSharePct:    candRep.PatchableSharePct,
		NonPatchableSharePct: candRep.NonPatchableSharePct,
		Ranked:               candRep.Ranked,
	}
}

// FlashInferWorkload represents a normalized workload imported from a FlashInfer-Bench JSON trace.
type FlashInferWorkload struct {
	Definition  string         `json:"definition"`
	UUID        string         `json:"uuid"`
	Axes        map[string]any `json:"axes,omitempty"`
	InputShapes map[string]any `json:"input_shapes,omitempty"`
}

// FlashInferTraceSummary holds imported workloads compatible with kernel-agent-rsi case specs.
type FlashInferTraceSummary struct {
	SourcePath string               `json:"source_path"`
	Workloads  []FlashInferWorkload `json:"workloads"`
	CaseCount  int                  `json:"case_count"`
}

// ImportFlashInferTrace parses a FlashInfer-Bench JSON trace file (either a single JSON object
// with `workloads` or a JSONL stream of trace entries).
func ImportFlashInferTrace(path string) (FlashInferTraceSummary, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return FlashInferTraceSummary{}, err
	}
	sum := FlashInferTraceSummary{SourcePath: path}
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return sum, nil
	}

	var obj struct {
		Definition string `json:"definition"`
		Workloads  []struct {
			UUID        string         `json:"uuid"`
			Axes        map[string]any `json:"axes"`
			InputShapes map[string]any `json:"input_shapes"`
		} `json:"workloads"` // nil for a line of a JSONL trace, which has no such key
	}
	if err := json.Unmarshal([]byte(trimmed), &obj); err == nil && obj.Workloads != nil {
		for _, w := range obj.Workloads {
			sum.Workloads = append(sum.Workloads, FlashInferWorkload{
				Definition:  obj.Definition,
				UUID:        w.UUID,
				Axes:        w.Axes,
				InputShapes: w.InputShapes,
			})
		}
		sum.CaseCount = len(sum.Workloads)
		return sum, nil
	}

	// Fallback: JSONL lines of {definition, uuid, axes}.
	for i, line := range strings.Split(trimmed, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var item FlashInferWorkload
		if err := json.Unmarshal([]byte(line), &item); err != nil {
			return FlashInferTraceSummary{}, fmt.Errorf("%s:%d: %w", path, i+1, err)
		}
		if item.UUID == "" && item.Definition == "" {
			return FlashInferTraceSummary{}, fmt.Errorf("%s:%d: a workload needs a uuid or a definition", path, i+1)
		}
		sum.Workloads = append(sum.Workloads, item)
	}
	sum.CaseCount = len(sum.Workloads)
	return sum, nil
}

// LoadAmdahlOps reads operator timings from JSON ([]AmdahlOpInput) or CSV (name,duration_us[,speedup_cap,launch_floor_us]).
func LoadAmdahlOps(path string) ([]verify.AmdahlOpInput, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	trimmed := strings.TrimSpace(string(raw))
	if strings.HasPrefix(trimmed, "[") {
		var ops []verify.AmdahlOpInput
		if err := json.Unmarshal([]byte(trimmed), &ops); err != nil {
			return nil, err
		}
		return ops, nil
	}
	if strings.HasPrefix(trimmed, "{") && strings.Contains(trimmed, `"traceEvents"`) {
		traceDir := filepath.Dir(path)
		roots := []string{traceDir}
		if wd, werr := os.Getwd(); werr == nil && wd != "" && filepath.Clean(wd) != filepath.Clean(traceDir) {
			roots = append(roots, wd)
		}
		return profiler.ExtractAmdahlOpsFromTimeline(raw, roots, "")
	}
	r := csv.NewReader(strings.NewReader(trimmed))
	rows, err := r.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(rows) < 2 {
		return nil, fmt.Errorf("expected header + data rows in CSV %q", path)
	}
	var ops []verify.AmdahlOpInput
	for _, row := range rows[1:] {
		if len(row) < 2 {
			continue
		}
		op := verify.AmdahlOpInput{Name: strings.TrimSpace(row[0])}
		for i, column := range []string{"duration_us", "speedup_cap", "launch_floor_us"} {
			if i+1 >= len(row) || i > 0 && strings.TrimSpace(row[i+1]) == "" {
				continue // the last two are optional
			}
			v, err := strconv.ParseFloat(strings.TrimSpace(row[i+1]), 64)
			if err != nil {
				return nil, fmt.Errorf("%s: invalid %s %q of %s: %w", path, column, row[i+1], op.Name, err)
			}
			switch column {
			case "duration_us":
				op.DurationUs = v
			case "speedup_cap":
				op.SpeedupCap = &v
			case "launch_floor_us":
				op.LaunchFloorUs = &v
			}
		}
		ops = append(ops, op)
	}
	return ops, nil
}
