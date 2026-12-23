package adapter

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// NoWorkloadData is what an agent reads when the adapter cannot describe its inputs.
const NoWorkloadData = "无数据"

// WorkloadReport describes the real inputs of the cases under test.
type WorkloadReport struct {
	Available bool           `json:"available"`
	Note      string         `json:"note,omitempty"`
	Cases     []WorkloadCase `json:"cases,omitempty"`
}

// WorkloadCase holds the inputs of one case.
type WorkloadCase struct {
	Case    int              `json:"case"`
	Axes    map[string]any   `json:"axes,omitempty"`
	Scalars map[string]any   `json:"scalars,omitempty"`
	Tensors []WorkloadTensor `json:"tensors"`
}

// WorkloadTensor holds the facts of one input tensor. Nil means the adapter did not report the value.
type WorkloadTensor struct {
	Name                string             `json:"name"`
	Shape               []int64            `json:"shape"`
	DType               string             `json:"dtype"`
	Stride              []int64            `json:"stride,omitempty"`
	NumEl               int64              `json:"numel"`
	ValidFraction       *float64           `json:"valid_fraction,omitempty"`
	ValidRule           string             `json:"valid_rule,omitempty"`
	RowLength           map[string]float64 `json:"row_length,omitempty"`
	ConsecutiveFraction *float64           `json:"consecutive_fraction,omitempty"`
	Min                 *float64           `json:"min,omitempty"`
	Max                 *float64           `json:"max,omitempty"`
	// SyntheticValues marks values drawn at random by the harness, whose distribution says nothing about
	// the served workload.
	SyntheticValues bool `json:"synthetic_values,omitempty"`
}

// InspectWorkloads runs the adapter's optional inspect_workloads_cmd. An adapter without one yields
// Available=false and the note NoWorkloadData; a command that fails is an ErrInfra error.
func (r *Runner) InspectWorkloads(ctx context.Context, cases []int, timeout time.Duration) (WorkloadReport, error) {
	specPath, _, spec, ok := r.bridgeSpec()
	if !ok || len(spec.InspectCmd) == 0 {
		return WorkloadReport{Note: NoWorkloadData}, nil
	}
	dir, err := filepath.Abs(filepath.Dir(specPath))
	if err != nil {
		return WorkloadReport{}, err
	}
	ids := make([]string, len(cases))
	for i, c := range cases {
		ids[i] = strconv.Itoa(c)
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: expandArgs(spec.InspectCmd, map[string]string{"spec_dir": dir, "cases": strings.Join(ids, ",")}),
		Env:     HeldEnv(ctx),
		Timeout: timeout,
	})
	if err != nil {
		return WorkloadReport{}, infraf("inspect_workloads_cmd: %w (stderr=%s)", err, tailDiag(res.Stderr))
	}
	var rep WorkloadReport
	if err := json.Unmarshal(bytes.TrimSpace(res.Stdout), &rep); err != nil {
		return WorkloadReport{}, infraf("inspect_workloads_cmd printed invalid JSON: %w (stdout=%s)", err, tailDiag(res.Stdout))
	}
	got := make(map[int]bool, len(rep.Cases))
	for _, c := range rep.Cases {
		got[c.Case] = true
	}
	for _, c := range cases {
		if !got[c] {
			return WorkloadReport{}, infraf("inspect_workloads_cmd left out case %d", c)
		}
	}
	rep.Available = true
	return rep, nil
}
