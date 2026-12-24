package bench

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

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

// AblationArm summarizes one arm of a fixed-budget tool-ablation experiment.
type AblationArm struct {
	Name   string              `json:"name"`
	Points []search.CostPoint  `json:"points"`
	Pareto search.ParetoReport `json:"pareto"`
}

// BuildAblationReport compares multiple arms on equal-budget Speedup-Cost Pareto metrics.
func BuildAblationReport(arms []AblationArm) (string, []AblationArm) {
	out := make([]AblationArm, len(arms))
	var sb strings.Builder
	sb.WriteString("# Tool-Ablation Pareto Comparison\n\n")
	sb.WriteString("| Arm | Trials | Valid Rate | Best Speedup | Total Cost ($) | Pareto Lift |\n")
	sb.WriteString("|---|---:|---:|---:|---:|---:|\n")
	for i, arm := range arms {
		p := search.ComputePareto(arm.Points)
		arm.Pareto = p
		out[i] = arm
		sb.WriteString(fmt.Sprintf("| %s | %d | %.1f%% | %.3fx | %.4f | %.4f |\n",
			arm.Name, p.TotalPoints, p.ValidRate*100.0, p.BestSpeedup, p.TotalCostUSD, p.ParetoLift))
	}
	return sb.String(), out
}
