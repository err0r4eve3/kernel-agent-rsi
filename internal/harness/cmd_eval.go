package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// NewCommandArmEvaluator builds a real sandbox arm evaluator that executes cmdTemplate inside
// each arm's $HOME-isolated materialized directory via internal/proc.RunIsolated.
// Placeholders {arm_dir}, {label}, {task_id}, and {query} are expanded per task, and stdout JSON
// {"score": ..., "input_tokens": ..., "output_tokens": ..., "calls": ...} feeds CheckCandidateEfficiencyGate.
func NewCommandArmEvaluator(
	cmdTemplate string,
	timeout time.Duration,
) func(ctx context.Context, label, sandboxDir string, tree Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
	if timeout <= 0 {
		timeout = 10 * time.Minute
	}
	return func(ctx context.Context, label, sandboxDir string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
		if strings.TrimSpace(cmdTemplate) == "" {
			return nil, fmt.Errorf("empty command template for sandbox arm evaluator")
		}
		out := make(map[int]HarnessCaseMetric, len(tasks))
		for idx, tk := range tasks {
			repl := strings.NewReplacer(
				"{arm_dir}", sandboxDir,
				"{label}", label,
				"{task_id}", tk.ID,
				"{query}", tk.Query,
			)
			expanded := repl.Replace(cmdTemplate)
			res, err := proc.RunIsolated(ctx, proc.RunOptions{
				Command:        []string{"/bin/sh", "-c", expanded},
				Dir:            sandboxDir,
				Timeout:        timeout,
				TermGrace:      5 * time.Second,
				InheritSecrets: true,
				GuardOrphans:   true,
			})
			if err != nil && res.ExitCode != 0 {
				return nil, fmt.Errorf("eval arm %q task %q failed (exit %d): %w (%s)",
					label, tk.ID, res.ExitCode, err, strings.TrimSpace(string(res.Stderr)))
			}
			m, perr := parseEvalCommandOutput(res.Stdout)
			if perr != nil {
				return nil, fmt.Errorf("eval arm %q task %q invalid metric JSON: %w", label, tk.ID, perr)
			}
			out[idx] = m
		}
		return out, nil
	}
}

func parseEvalCommandOutput(stdout []byte) (HarnessCaseMetric, error) {
	lines := bytes.Split(bytes.TrimSpace(stdout), []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		line := bytes.TrimSpace(lines[i])
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var m HarnessCaseMetric
		if err := json.Unmarshal(line, &m); err == nil {
			if m.Calls <= 0 && (m.InputTokens > 0 || m.OutputTokens > 0) {
				m.Calls = 1
			}
			return m, nil
		}
	}
	var m HarnessCaseMetric
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &m); err != nil {
		return HarnessCaseMetric{}, err
	}
	if m.Calls <= 0 && (m.InputTokens > 0 || m.OutputTokens > 0) {
		m.Calls = 1
	}
	return m, nil
}
