package adapter

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
)

const maxDiagBytes = 8192

func stripProfilerChatter(s string) string {
	if !strings.Contains(s, "SyncActivityProfilerHandler") && !strings.Contains(s, "USDT:") {
		return strings.TrimSpace(s)
	}
	var kept []string
	for _, ln := range strings.Split(s, "\n") {
		if strings.Contains(ln, "SyncActivityProfilerHandler.cpp:") || (strings.HasPrefix(strings.TrimSpace(ln), "USDT:") && strings.Contains(ln, "profiler_")) {
			continue
		}
		kept = append(kept, ln)
	}
	return strings.TrimSpace(strings.Join(kept, "\n"))
}

func boundDiag(b []byte) string {
	s := stripProfilerChatter(string(b))
	if len(s) > maxDiagBytes {
		const headKeep = 3584
		const sep = "\n...[truncated]...\n"
		tailKeep := maxDiagBytes - headKeep - len(sep)
		return s[:headKeep] + sep + s[len(s)-tailKeep:]
	}
	return s
}

func wrapSandbox(wrapper, cmd []string, vars map[string]string) []string {
	if len(wrapper) == 0 {
		return cmd
	}
	expanded := expandArgs(wrapper, vars)
	out := make([]string, 0, len(expanded)+len(cmd))
	out = append(out, expanded...)
	out = append(out, cmd...)
	return out
}

func expandArgs(tmpl []string, vars map[string]string) []string {
	out := make([]string, len(tmpl))
	for i, part := range tmpl {
		s := part
		for k, v := range vars {
			s = strings.ReplaceAll(s, "{"+k+"}", v)
		}
		out[i] = s
	}
	return out
}

type benchOutput struct {
	SamplesUs              []float64 `json:"samples_us"`
	GPUEventUs             *float64  `json:"gpu_event_us,omitempty"`
	WallUs                 *float64  `json:"wall_us,omitempty"`
	NRegs                  *int      `json:"n_regs,omitempty"`
	NSpills                *int      `json:"n_spills,omitempty"`
	SharedBytes            *int64    `json:"shared_bytes,omitempty"`
	HotPathAllocs          *int      `json:"hot_path_allocs,omitempty"`
	CornerChecksPassed     *bool     `json:"corner_checks_passed,omitempty"`
	CornerError            string    `json:"corner_error,omitempty"`
	HistoryCanaryPassed    *bool     `json:"history_canary_passed,omitempty"`
	RestoredReplayExact    *bool     `json:"restored_replay_exact,omitempty"`
	ContinuousStepsChecked int       `json:"continuous_steps_checked,omitempty"`
	ContinuousStepsPassed  *bool     `json:"continuous_steps_passed,omitempty"`
	StatefulError          string    `json:"stateful_error,omitempty"`
	StorageAliasFree       *bool     `json:"storage_alias_free,omitempty"`
	OutputLayoutPassed     *bool     `json:"output_layout_passed,omitempty"`
	OOMKind                string    `json:"oom_kind,omitempty"`
	PreCallFlushes         *int      `json:"pre_call_flushes,omitempty"`
	NativeSignature        *string   `json:"native_signature,omitempty"`
	ReplayFailed           bool      `json:"replay_failed,omitempty"`
	ReplayError            string    `json:"replay_error,omitempty"`
}

func formatCornerError(msg string) string {
	msg = strings.TrimSpace(msg)
	if msg == "" {
		return "corner_check: parameter corner correctness check failed"
	}
	if strings.HasPrefix(msg, "corner_check") {
		return msg
	}
	return "corner_check: " + msg
}

func applyMeasureExtras(res *MeasureResult, bo *benchOutput) {
	if bo != nil {
		if bo.GPUEventUs != nil {
			res.GPUEventUs = bo.GPUEventUs
		}
		if bo.WallUs != nil {
			res.WallUs = bo.WallUs
		}
		if bo.NRegs != nil {
			res.NRegs = bo.NRegs
		}
		if bo.NSpills != nil {
			res.NSpills = bo.NSpills
		}
		if bo.SharedBytes != nil {
			res.SharedBytes = bo.SharedBytes
		}
		if bo.HotPathAllocs != nil {
			res.HotPathAllocs = bo.HotPathAllocs
		}
		if bo.CornerChecksPassed != nil {
			res.CornerChecksPassed = bo.CornerChecksPassed
		}
		if bo.CornerError != "" {
			res.CornerError = bo.CornerError
		}
		if bo.HistoryCanaryPassed != nil {
			res.HistoryCanaryPassed = bo.HistoryCanaryPassed
		}
		if bo.RestoredReplayExact != nil {
			res.RestoredReplayExact = bo.RestoredReplayExact
		}
		if bo.ContinuousStepsChecked > 0 {
			res.ContinuousStepsChecked = bo.ContinuousStepsChecked
		}
		if bo.ContinuousStepsPassed != nil {
			res.ContinuousStepsPassed = bo.ContinuousStepsPassed
		}
		if bo.StatefulError != "" {
			res.StatefulError = bo.StatefulError
		}
		if bo.StorageAliasFree != nil {
			res.StorageAliasFree = bo.StorageAliasFree
		}
		if bo.OutputLayoutPassed != nil {
			res.OutputLayoutPassed = bo.OutputLayoutPassed
		}
		if bo.OOMKind != "" {
			res.OOMKind = bo.OOMKind
		}
	}
	if res.GPUEventUs == nil && res.MedianUs != nil {
		v := *res.MedianUs
		res.GPUEventUs = &v
	}
	if res.CornerChecksPassed != nil && !*res.CornerChecksPassed {
		res.Correct = false
		if res.ErrorStage == "" {
			res.ErrorStage = "corner_check"
		}
		if res.CheckStderr == "" {
			res.CheckStderr = formatCornerError(res.CornerError)
		}
	}
	if sf := res.StatefulIntegrityViolation(); sf != "" {
		res.Correct = false
		if res.ErrorStage == "" || res.ErrorStage == "check" {
			res.ErrorStage = "stateful_integrity"
		}
		if res.CheckStderr == "" {
			res.CheckStderr = "stateful_integrity: " + sf
		}
	}
	oomLow := strings.ToLower(strings.TrimSpace(res.OOMKind))
	if oomLow == "inputs_oom" || oomLow == "reference_oom" {
		res.Correct = false
		res.ErrorStage = infraStage
		if res.CheckStderr == "" {
			res.CheckStderr = oomLow + ": workload inputs or reference exceeded GPU memory capacity"
		}
	} else if ocStage, ocReason := res.OutputContractViolation(); ocStage != "" {
		res.Correct = false
		if res.ErrorStage == "" || res.ErrorStage == "check" {
			res.ErrorStage = ocStage
		}
		if res.CheckStderr == "" {
			res.CheckStderr = ocReason
		}
	}
}

func formatReplayError(msg string) string {
	msg = strings.TrimSpace(msg)
	if msg == "" {
		return "post_bench_replay: untimed post-benchmark replay check failed"
	}
	if strings.HasPrefix(msg, "post_bench_replay") {
		return msg
	}
	return "post_bench_replay: " + msg
}

func parseBenchOutput(raw []byte) (benchOutput, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return benchOutput{}, fmt.Errorf("bench command produced empty stdout")
	}
	// Accept JSON object {"samples_us": [...], "pre_call_flushes": N?, "native_signature": "..."?},
	// JSON array [...], or whitespace-separated floats.
	if strings.HasPrefix(trimmed, "{") {
		var obj benchOutput
		if err := json.Unmarshal([]byte(trimmed), &obj); err != nil {
			return benchOutput{}, fmt.Errorf("parse bench JSON object: %w", err)
		}
		if len(obj.SamplesUs) == 0 {
			return benchOutput{}, fmt.Errorf("bench JSON object missing samples_us")
		}
		if obj.NativeSignature != nil {
			sig := strings.TrimSpace(*obj.NativeSignature)
			if sig == "" {
				obj.NativeSignature = nil
			} else {
				obj.NativeSignature = &sig
			}
		}
		return obj, nil
	}
	if strings.HasPrefix(trimmed, "[") {
		var arr []float64
		if err := json.Unmarshal([]byte(trimmed), &arr); err != nil {
			return benchOutput{}, fmt.Errorf("parse bench JSON array: %w", err)
		}
		if len(arr) == 0 {
			return benchOutput{}, fmt.Errorf("bench JSON array is empty")
		}
		return benchOutput{SamplesUs: arr}, nil
	}
	var vals []float64
	for _, tok := range strings.Fields(trimmed) {
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil {
			return benchOutput{}, fmt.Errorf("parse bench float %q: %w", tok, err)
		}
		vals = append(vals, v)
	}
	if len(vals) == 0 {
		return benchOutput{}, fmt.Errorf("no timing samples parsed from bench stdout")
	}
	return benchOutput{SamplesUs: vals}, nil
}

// parseCheckHotPathAllocs extracts a non-null integer "hot_path_allocs" field from a check
// subprocess's JSON stdout. Missing, non-JSON, or null fields return nil so missing telemetry
// is never conflated with zero allocations.
func parseCheckHotPathAllocs(stdout []byte) *int {
	trimmed := strings.TrimSpace(string(stdout))
	if trimmed == "" {
		return nil
	}
	var payload struct {
		HotPathAllocs *int `json:"hot_path_allocs"`
	}
	if strings.HasPrefix(trimmed, "{") {
		if err := json.Unmarshal([]byte(trimmed), &payload); err == nil && payload.HotPathAllocs != nil {
			v := *payload.HotPathAllocs
			return &v
		}
	}
	// Some check harnesses print diagnostic lines before a final JSON line.
	lines := strings.Split(trimmed, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		ln := strings.TrimSpace(lines[i])
		if !strings.HasPrefix(ln, "{") {
			continue
		}
		payload.HotPathAllocs = nil
		if err := json.Unmarshal([]byte(ln), &payload); err == nil && payload.HotPathAllocs != nil {
			v := *payload.HotPathAllocs
			return &v
		}
		break
	}
	return nil
}

func usesVar(tmpl []string, name string) bool {
	for _, a := range tmpl {
		if strings.Contains(a, "{"+name+"}") {
			return true
		}
	}
	return false
}

func safeFileToken(s string) string {
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "default"
	}
	return b.String()
}

func cloneVars(vars map[string]string) map[string]string {
	out := map[string]string{}
	for k, v := range vars {
		out[k] = v
	}
	return out
}

// stderrThenStdout joins subprocess diagnostics with a newline and bounds the result.
func stderrThenStdout(stderr, stdout []byte) string {
	combined := append(append([]byte{}, stderr...), '\n')
	combined = append(combined, stdout...)
	return boundDiag(combined)
}

// stepDiag is the candidate-facing diagnostic of a finished step; timeouts say so.
func stepDiag(stderr, stdout []byte, err error) string {
	diag := stderrThenStdout(stderr, stdout)
	if errors.Is(err, context.DeadlineExceeded) {
		diag = strings.TrimSpace(diag + "\n" + err.Error())
	}
	return diag
}

// flushError: the flush step never depends on the candidate.
func (e *cmdExec) flushError(err error, stderr []byte) error {
	if e.fatal(err) {
		return err
	}
	return infraf("flush_cmd failed: %w (stderr=%s)", err, tailDiag(stderr))
}

func nonEmptyFile(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.Size() > 0
}

func errNoOracle(path string) error {
	return infraf("check passed but wrote no oracle samples to %s ({oracle_out}/{oracle_dir} referenced)", path)
}
