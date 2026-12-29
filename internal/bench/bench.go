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
		} `json:"workloads"`
	}
	if err := json.Unmarshal([]byte(trimmed), &obj); err == nil && len(obj.Workloads) > 0 {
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
	for _, line := range strings.Split(trimmed, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var item FlashInferWorkload
		if jerr := json.Unmarshal([]byte(line), &item); jerr == nil && (item.UUID != "" || item.Definition != "") {
			sum.Workloads = append(sum.Workloads, item)
		}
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
		dur, err := strconv.ParseFloat(strings.TrimSpace(row[1]), 64)
		if err != nil {
			return nil, fmt.Errorf("invalid duration_us %q: %w", row[1], err)
		}
		op := verify.AmdahlOpInput{Name: strings.TrimSpace(row[0]), DurationUs: dur}
		if len(row) >= 3 && strings.TrimSpace(row[2]) != "" {
			if capVal, cerr := strconv.ParseFloat(strings.TrimSpace(row[2]), 64); cerr == nil {
				op.SpeedupCap = &capVal
			}
		}
		if len(row) >= 4 && strings.TrimSpace(row[3]) != "" {
			if lf, lerr := strconv.ParseFloat(strings.TrimSpace(row[3]), 64); lerr == nil {
				op.LaunchFloorUs = &lf
			}
		}
		ops = append(ops, op)
	}
	return ops, nil
}
