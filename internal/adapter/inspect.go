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

// JudgeContractOutput describes one reference output tensor observed by the evaluator.
type JudgeContractOutput struct {
	Name  string  `json:"name"`
	DType string  `json:"dtype"`
	Shape []int64 `json:"shape"`
	Case  int     `json:"case,omitempty"`
}

// JudgePrecisionProbe records single-BF16 vs dual-BF16 matmul checks measured by the evaluator.
type JudgePrecisionProbe struct {
	HasMatmul           bool   `json:"has_matmul"`
	MatmulOps           int    `json:"matmul_ops,omitempty"`
	CertifiedGateActive bool   `json:"certified_gate_active,omitempty"`
	SingleBF16          string `json:"single_bf16,omitempty"`
	SingleBF16Detail    string `json:"single_bf16_detail,omitempty"`
	DualBF16            string `json:"dual_bf16,omitempty"`
	DualBF16Detail      string `json:"dual_bf16_detail,omitempty"`
	Note                string `json:"note,omitempty"`
}

// JudgeContract holds the evaluator-measured output contract, tolerances, adversarial checks, and precision probe.
type JudgeContract struct {
	Outputs           []JudgeContractOutput `json:"outputs,omitempty"`
	Tolerances        []string              `json:"tolerances,omitempty"`
	AdversarialChecks []string              `json:"adversarial_checks,omitempty"`
	PrecisionProbe    *JudgePrecisionProbe  `json:"precision_probe,omitempty"`
}

// WorkloadReport describes the real inputs of the cases under test.
type WorkloadReport struct {
	Available     bool           `json:"available"`
	Note          string         `json:"note,omitempty"`
	SmokeCases    []int          `json:"smoke_cases,omitempty"`
	Tags          []string       `json:"tags,omitempty"`
	Cases         []WorkloadCase `json:"cases,omitempty"`
	JudgeContract *JudgeContract `json:"judge_contract,omitempty"`
}

// WorkloadCase holds the inputs of one case.
type WorkloadCase struct {
	Case    int              `json:"case"`
	Name    string           `json:"name,omitempty"`
	Route   string           `json:"route,omitempty"`
	Tags    []string         `json:"tags,omitempty"`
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
		Env:     proc.HeldSlotsEnv(ctx),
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

// ResolveProfileCmd returns the expanded profile_cmd template declared in the adapter spec
// (expanding {spec_dir} to the spec directory), or synthesizes a lightweight 1-sample warm
// bench_cmd fallback (resolving {artifact} into {cache_dir}/kernel_shared or kernel_case_{case}
// when compile_cmd is configured).
func (r *Runner) ResolveProfileCmd() []string {
	if r == nil {
		return nil
	}
	specPath, _, spec, ok := r.bridgeSpec()
	if !ok {
		return nil
	}
	dir, err := filepath.Abs(filepath.Dir(specPath))
	if err != nil {
		dir = filepath.Dir(specPath)
	}
	artifactTpl := ""
	if len(spec.CompileCmd) > 0 {
		ext := resolvedArtifactExt(spec)
		if usesVar(spec.CompileCmd, "case") {
			artifactTpl = filepath.Join("{cache_dir}", "kernel_case_{case}"+ext)
		} else {
			artifactTpl = filepath.Join("{cache_dir}", "kernel_shared"+ext)
		}
	}
	if len(spec.ProfileCmd) > 0 {
		vars := map[string]string{"spec_dir": dir}
		if artifactTpl != "" {
			vars["artifact"] = artifactTpl
		}
		return expandArgs(spec.ProfileCmd, vars)
	}
	if len(spec.BenchCmd) == 0 || usesVar(spec.BenchCmd, "ref_out") || usesVar(spec.BenchCmd, "oracle_out") {
		return nil
	}
	if artifactTpl == "" && usesVar(spec.BenchCmd, "artifact") {
		return nil
	}
	out := make([]string, len(spec.BenchCmd))
	for i, tok := range spec.BenchCmd {
		s := strings.ReplaceAll(tok, "{spec_dir}", dir)
		if artifactTpl != "" {
			s = strings.ReplaceAll(s, "{artifact}", artifactTpl)
		}
		s = strings.ReplaceAll(s, "{samples}", "1")
		s = strings.ReplaceAll(s, "{seed}", "0")
		s = strings.ReplaceAll(s, "{flush_bytes}", "0")
		s = strings.ReplaceAll(s, "{timing_mode}", "warm")
		s = strings.ReplaceAll(s, "{mode}", "public")
		s = strings.ReplaceAll(s, "{alloc_offset_bytes}", "0")
		s = strings.ReplaceAll(s, "{cases}", "{case}")
		out[i] = s
	}
	return out
}

// HasExplicitProfileCmd reports whether the adapter spec explicitly defines profile_cmd
// (as opposed to synthesizing a vendor-profiler target command from bench_cmd).
func (r *Runner) HasExplicitProfileCmd() bool {
	if r == nil {
		return false
	}
	_, _, spec, ok := r.bridgeSpec()
	return ok && len(spec.ProfileCmd) > 0
}

// ResolveIsolateEnv returns the spec's isolate_env entries (expanding {spec_dir}) so external
// vendor profilers wrapping a compiled artifact inherit required runtime library paths.
func (r *Runner) ResolveIsolateEnv() []string {
	if r == nil {
		return nil
	}
	specPath, _, spec, ok := r.bridgeSpec()
	if !ok || len(spec.IsolateEnv) == 0 {
		return nil
	}
	dir, err := filepath.Abs(filepath.Dir(specPath))
	if err != nil {
		dir = filepath.Dir(specPath)
	}
	return expandArgs(spec.IsolateEnv, map[string]string{"spec_dir": dir})
}

// ExpectedArtifactPath returns the deterministic compiled artifact path in cacheDir for caseID
// when the adapter spec defines compile_cmd, or "" when no separate compile step exists.
func (r *Runner) ExpectedArtifactPath(cacheDir string, caseID int) string {
	if r == nil || strings.TrimSpace(cacheDir) == "" {
		return ""
	}
	_, _, spec, ok := r.bridgeSpec()
	if !ok || len(spec.CompileCmd) == 0 {
		return ""
	}
	ext := resolvedArtifactExt(spec)
	if usesVar(spec.CompileCmd, "case") {
		return filepath.Join(cacheDir, "kernel_case_"+strconv.Itoa(caseID)+ext)
	}
	return filepath.Join(cacheDir, "kernel_shared"+ext)
}
