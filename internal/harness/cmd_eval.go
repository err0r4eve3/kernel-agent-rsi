package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ShadowCampaignConfig configures a real weak-model micro-campaign replay evaluator
// running inside $HOME-isolated sandboxes and reading real sessions.jsonl token counts
// plus CONFIRMED speedup ratios from report.json.
type ShadowCampaignConfig struct {
	BinaryPath      string        `json:"binary_path"`
	Agent           string        `json:"agent"`
	Model           string        `json:"model"`
	KBDir           string        `json:"kb_dir,omitempty"`
	ArchSpecPath    string        `json:"arch_spec_path,omitempty"`
	LintPolicyPath  string        `json:"lint_policy_path,omitempty"`
	ProxyUpstream   string        `json:"proxy_upstream,omitempty"`
	MaxSubmissions  int           `json:"max_submissions"`
	SessionTimeout  time.Duration `json:"session_timeout,omitempty"`
	OpTimeout       time.Duration `json:"op_timeout,omitempty"`
	MaxIdleSessions int           `json:"max_idle_sessions,omitempty"`
	AgentArgs       []string      `json:"agent_args,omitempty"`
	// TaskSpecs maps task.ID (or task.Query) to adapter/optimize/baseline paths.
	TaskSpecs map[string]ShadowTaskSpec `json:"task_specs"`
}

// ShadowTaskSpec locates the sealed problem inputs for one shadow micro-campaign task.
type ShadowTaskSpec struct {
	BaselinePath string `json:"baseline_path"`
	AdapterSpec  string `json:"adapter_spec"`
	OptimizeJSON string `json:"optimize_json"`
}

var evalPlaceholders = map[string]string{
	"{arm_dir}": "KARSI_EVAL_ARM_DIR", "{label}": "KARSI_EVAL_LABEL", "{task_id}": "KARSI_EVAL_TASK_ID", "{query}": "KARSI_EVAL_QUERY",
}

// innerScriptRe matches the text before a word that an inner shell runs as its script, as in sh -c '...'. The flag -c of
// another command, such as grep, takes plain text.
var innerScriptRe = regexp.MustCompile(`(^|[\s;&|(/])(sh|bash|dash|zsh|ksh|su)(\s+[^\s;&|]+)*\s+-[a-z]*c\s*$|(^|[;&|(])\s*eval\s*$`)

// evalScript puts a variable reference in the place of each placeholder, in the form that its quotes need. A shell does
// not expand a reference in single quotes, so the quotes are closed around it. In the script of an inner shell the
// inner shell must expand it. The outer one would put the value into the script as code.
// An inline script that another program runs, such as python3 -c or ssh, has to read the KARSI_EVAL_* variables itself:
// a placeholder in it is plain text for the shell, and that program would run the value as code.
func evalScript(tmpl string) string {
	var sb strings.Builder
	var quote byte                // the quote character that is open, or 0
	inner, single := false, false // the word is the script of an inner shell; single quotes are open in that script
scan:
	for i := 0; i < len(tmpl); {
		for ph, name := range evalPlaceholders {
			if !strings.HasPrefix(tmpl[i:], ph) {
				continue
			}
			ref := "${" + name + "}"
			switch {
			case quote == '\'' && !inner:
				ref = `'"` + ref + `"'`
			case quote == '"' && inner && single:
				ref = `'\"\` + ref + `\"'`
			case quote == '"' && inner:
				ref = `\` + ref
			}
			sb.WriteString(ref)
			i += len(ph)
			continue scan
		}
		c := tmpl[i]
		if c == '\\' && quote != '\'' && i+1 < len(tmpl) {
			sb.WriteString(tmpl[i : i+2])
			i += 2
			continue
		}
		switch {
		case quote == c:
			quote = 0
		case quote == 0 && (c == '\'' || c == '"'):
			sameWord := i > 0 && !strings.ContainsRune(" \t\n", rune(tmpl[i-1]))
			quote, single = c, false
			inner = inner && sameWord || innerScriptRe.MatchString(tmpl[:i])
		case quote == '"' && c == '\'':
			single = !single
		}
		sb.WriteByte(c)
		i++
	}
	return sb.String()
}

// NewCommandArmEvaluator builds a real sandbox arm evaluator that executes cmdTemplate inside
// each arm's $HOME-isolated materialized directory via internal/proc.RunIsolated.
// Placeholders {arm_dir}, {label}, {task_id}, and {query} become references to KARSI_EVAL_* variables, so the shell
// that runs the template never reads a value as code: an agent chose the text of a query. Stdout JSON
// {"score": ..., "speedup": ..., "input_tokens": ..., "output_tokens": ..., "calls": ...} feeds CheckCandidateEfficiencyGate.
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
		script := evalScript(cmdTemplate)
		for idx, tk := range tasks {
			res, err := proc.RunIsolated(ctx, proc.RunOptions{
				Command: []string{"/bin/sh", "-c", script},
				Env: []string{
					"KARSI_EVAL_ARM_DIR=" + sandboxDir, "KARSI_EVAL_LABEL=" + label,
					"KARSI_EVAL_TASK_ID=" + tk.ID, "KARSI_EVAL_QUERY=" + tk.Query,
				},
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

// NewShadowCampaignEvaluator builds a real Stage B/C evaluator that runs kernel-agent-rsi
// micro-campaigns inside isolated subdirectories of sandboxDir and derives metrics strictly
// from sessions/sessions.jsonl token ledgers and CONFIRMED report.json outcomes.
func NewShadowCampaignEvaluator(
	cfg ShadowCampaignConfig,
) func(ctx context.Context, label, sandboxDir string, tree Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
	return func(ctx context.Context, label, sandboxDir string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
		bin := strings.TrimSpace(cfg.BinaryPath)
		if bin == "" {
			if exe, err := os.Executable(); err == nil {
				bin = exe
			} else {
				bin = "kernel-agent-rsi"
			}
		}
		agent := strings.TrimSpace(cfg.Agent)
		if agent == "" {
			agent = "claude"
		}
		maxSubs := cfg.MaxSubmissions
		if maxSubs <= 0 {
			maxSubs = 4
		}
		opTimeout := cfg.OpTimeout
		if opTimeout <= 0 {
			opTimeout = 5 * time.Minute
		}
		sessTimeout := cfg.SessionTimeout
		if sessTimeout <= 0 && opTimeout > 30*time.Second {
			sessTimeout = opTimeout - 25*time.Second
		} else if sessTimeout <= 0 {
			sessTimeout = opTimeout
		}
		maxIdle := cfg.MaxIdleSessions
		if maxIdle <= 0 {
			maxIdle = 2
		}

		out := make(map[int]HarnessCaseMetric, len(tasks))
		for idx, tk := range tasks {
			spec, ok := cfg.TaskSpecs[tk.ID]
			if !ok {
				spec, ok = cfg.TaskSpecs[tk.Query]
			}
			if !ok {
				return nil, fmt.Errorf("shadow evaluator missing TaskSpecs entry for task %q (query %q)", tk.ID, tk.Query)
			}
			shadowBase := filepath.Join(sandboxDir, fmt.Sprintf("shadow-%s-%s", sanitizeRuleSlug(label), sanitizeRuleSlug(tk.ID)))
			shadowRoot := filepath.Join(shadowBase, "karsi-root")
			shadowWS := filepath.Join(shadowBase, "ws")
			emptyKB := filepath.Join(shadowBase, "empty-kb")
			for _, d := range []string{shadowRoot, shadowWS, emptyKB} {
				if err := os.MkdirAll(d, 0o755); err != nil {
					return nil, err
				}
			}
			kbDir := emptyKB
			if label != "no_harness" && strings.TrimSpace(cfg.KBDir) != "" {
				kbDir = strings.TrimSpace(cfg.KBDir)
			}
			campID := fmt.Sprintf("sh-%s-%d", sanitizeRuleSlug(tk.ID), idx)
			// The arms must not find earlier solutions of the same task in the shared dataset.
			shadowEnv := []string{"KARSI_KB_DIR=" + kbDir, store.SharedDatasetEnv + "=none"}
			startArgs := []string{
				bin, "campaign", "start",
				"--root", shadowRoot,
				"--campaign", campID,
				"--baseline", spec.BaselinePath,
				"--adapter-spec", spec.AdapterSpec,
				"--config", spec.OptimizeJSON,
				"--kb-dir", kbDir,
				"--max-submissions", fmt.Sprintf("%d", maxSubs),
			}
			if strings.TrimSpace(cfg.ArchSpecPath) != "" {
				startArgs = append(startArgs, "--arch-spec", strings.TrimSpace(cfg.ArchSpecPath))
			}
			if strings.TrimSpace(cfg.LintPolicyPath) != "" {
				startArgs = append(startArgs, "--lint-policy", strings.TrimSpace(cfg.LintPolicyPath))
			}
			if res, err := proc.RunIsolated(ctx, proc.RunOptions{
				Command:        startArgs,
				Dir:            shadowWS,
				Env:            shadowEnv,
				Timeout:        2 * time.Minute,
				TermGrace:      5 * time.Second,
				InheritSecrets: true,
				GuardOrphans:   true,
			}); err != nil || res.ExitCode != 0 {
				return nil, fmt.Errorf("shadow campaign start failed for %s/%s (exit %d): %w (%s)",
					label, tk.ID, res.ExitCode, err, strings.TrimSpace(string(res.Stderr)))
			}

			runArgs := []string{
				bin, "campaign", "run",
				"--root", shadowRoot,
				"--campaign", campID,
				"--agent", agent,
				"--workspace", shadowWS,
				"--session-timeout", sessTimeout.String(),
				"--max-idle-sessions", fmt.Sprintf("%d", maxIdle),
			}
			if strings.TrimSpace(cfg.Model) != "" {
				runArgs = append(runArgs, "--model", strings.TrimSpace(cfg.Model))
			}
			if label != "no_harness" {
				runArgs = append(runArgs, "--harness-dir", sandboxDir)
			}
			if strings.TrimSpace(cfg.ProxyUpstream) != "" {
				runArgs = append(runArgs, "--proxy-upstream", strings.TrimSpace(cfg.ProxyUpstream))
			}
			if len(cfg.AgentArgs) > 0 {
				runArgs = append(runArgs, "--")
				runArgs = append(runArgs, cfg.AgentArgs...)
			}
			runRes, runErr := proc.RunIsolated(ctx, proc.RunOptions{
				Command:        runArgs,
				Dir:            shadowWS,
				Env:            shadowEnv,
				Timeout:        opTimeout,
				TermGrace:      10 * time.Second,
				InheritSecrets: true,
				GuardOrphans:   true,
			})
			// An agent that fails or runs out of time still counts as this arm's result. A launcher that never
			// started a session does not: scoring it as zero would decide the gate on a broken command.
			sessLog := filepath.Join(shadowRoot, campID, "sessions", "sessions.jsonl")
			if err := verifyShadowSessionStarted(sessLog, runRes.ExitCode, runErr, string(runRes.Stderr)); err != nil {
				return nil, fmt.Errorf("shadow campaign run started no agent session for %s/%s: %w", label, tk.ID, err)
			}
			reportPath := filepath.Join(shadowBase, "report.json")
			if len(bytes.TrimSpace(runRes.Stdout)) > 0 {
				if werr := os.WriteFile(reportPath, runRes.Stdout, 0o644); werr != nil {
					return nil, fmt.Errorf("write shadow run report for %s/%s: %w", label, tk.ID, werr)
				}
			}
			if !shadowReportIsClosed(runRes.Stdout) {
				finRes, ferr := proc.RunIsolated(ctx, proc.RunOptions{
					Command: []string{
						bin, "campaign", "finish",
						"--root", shadowRoot,
						"--campaign", campID,
						"--stop",
					},
					Dir:            shadowWS,
					Env:            shadowEnv,
					Timeout:        3 * time.Minute,
					TermGrace:      10 * time.Second,
					InheritSecrets: true,
					GuardOrphans:   true,
				})
				if ferr != nil || finRes.ExitCode != 0 {
					return nil, fmt.Errorf("shadow campaign finish failed for %s/%s (exit %d): %w (%s)",
						label, tk.ID, finRes.ExitCode, ferr, strings.TrimSpace(string(finRes.Stderr)))
				}
				if len(bytes.TrimSpace(finRes.Stdout)) == 0 {
					return nil, fmt.Errorf("shadow campaign finish returned empty report for %s/%s", label, tk.ID)
				}
				if werr := os.WriteFile(reportPath, finRes.Stdout, 0o644); werr != nil {
					return nil, fmt.Errorf("write shadow finish report for %s/%s: %w", label, tk.ID, werr)
				}
			}
			m, merr := ParseShadowCampaignMetric(filepath.Join(shadowRoot, campID), reportPath)
			if merr != nil {
				return nil, fmt.Errorf("shadow metric parse failed for %s/%s: %w", label, tk.ID, merr)
			}
			out[idx] = m
		}
		return out, nil
	}
}

func verifyShadowSessionStarted(path string, exitCode int, runErr error, stderr string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("(exit %d): %w (%s)", exitCode, errors.Join(runErr, err), strings.TrimSpace(stderr))
	}
	type sessLine struct {
		Status      string `json:"status"`
		ExitCode    int    `json:"exit_code"`
		Error       string `json:"error"`
		Submissions int    `json:"submissions"`
	}
	total, startFailures := 0, 0
	var lastErr string
	for _, ln := range bytes.Split(raw, []byte("\n")) {
		ln = bytes.TrimSpace(ln)
		if len(ln) == 0 {
			continue
		}
		var rec sessLine
		if json.Unmarshal(ln, &rec) != nil {
			continue
		}
		total++
		errLow := strings.ToLower(rec.Error)
		if rec.Submissions == 0 && (rec.Status == "start_error" ||
			(rec.Status == "failed" && (rec.ExitCode == -1 || strings.Contains(errLow, "executable file not found") ||
				strings.Contains(errLow, "no such file or directory") || strings.Contains(errLow, "permission denied")))) {
			startFailures++
			lastErr = rec.Error
		}
	}
	if total == 0 {
		return fmt.Errorf("sessions.jsonl is empty (exit %d): %w (%s)", exitCode, runErr, strings.TrimSpace(stderr))
	}
	if startFailures == total {
		return fmt.Errorf("all %d session(s) failed to start (exit %d): %w (%s)", total, exitCode, runErr, strings.TrimSpace(lastErr+" "+stderr))
	}
	return nil
}

func shadowReportIsClosed(stdout []byte) bool {
	trimmed := bytes.TrimSpace(stdout)
	if len(trimmed) == 0 {
		return false
	}
	var doc struct {
		State string `json:"state"`
	}
	if json.Unmarshal(trimmed, &doc) == nil {
		return strings.EqualFold(strings.TrimSpace(doc.State), "closed")
	}
	lines := bytes.Split(trimmed, []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		ln := bytes.TrimSpace(lines[i])
		if len(ln) == 0 || ln[0] != '{' {
			continue
		}
		var rec struct {
			State string `json:"state"`
		}
		if json.Unmarshal(ln, &rec) == nil {
			return strings.EqualFold(strings.TrimSpace(rec.State), "closed")
		}
	}
	return false
}

// ParseShadowCampaignMetric extracts real token counts from sessions/sessions.jsonl
// (via datarsi.LoadSessionTokenLedger) and CONFIRMED speedup/score from report.json.
func ParseShadowCampaignMetric(campaignDir, reportJSONPath string) (HarnessCaseMetric, error) {
	raw, err := os.ReadFile(reportJSONPath)
	if err != nil {
		return HarnessCaseMetric{}, fmt.Errorf("read shadow report %s: %w", reportJSONPath, err)
	}
	var rep struct {
		State    string `json:"state"`
		Champion *struct {
			Verdict           string  `json:"verdict"`
			GainVsBaselinePct float64 `json:"gain_vs_baseline_pct"`
		} `json:"champion"`
		Efficiency *struct {
			ValidTimedSubmissions int `json:"valid_timed_submissions"`
		} `json:"efficiency"`
		Budget struct {
			SubmissionsUsed int     `json:"submissions_used"`
			GPUSecondsUsed  float64 `json:"gpu_seconds_used"`
		} `json:"budget"`
	}
	if err := json.Unmarshal(raw, &rep); err != nil {
		return HarnessCaseMetric{}, fmt.Errorf("decode shadow report %s: %w", reportJSONPath, err)
	}
	if !strings.EqualFold(strings.TrimSpace(rep.State), "closed") {
		return HarnessCaseMetric{}, fmt.Errorf("shadow report %s is incomplete (state=%q, want \"closed\")", reportJSONPath, rep.State)
	}
	m := HarnessCaseMetric{
		Score:      0.0,
		Speedup:    1.0,
		Candidates: rep.Budget.SubmissionsUsed,
		GPUSeconds: rep.Budget.GPUSecondsUsed,
	}
	if rep.Champion != nil && strings.EqualFold(strings.TrimSpace(rep.Champion.Verdict), "CONFIRMED") {
		m.Score = 1.0
		if ratio, ok := memory.SpeedupFromReductionPct(rep.Champion.GainVsBaselinePct); ok && ratio > 1 {
			m.Speedup = ratio
		}
	}
	validSubs := 0
	if rep.Efficiency != nil {
		validSubs = rep.Efficiency.ValidTimedSubmissions
	}
	if ledger := datarsi.LoadSessionTokenLedger(campaignDir, validSubs); ledger != nil {
		m.UncachedInputTokens = ledger.UncachedInputTokens
		m.CacheCreationTokens = ledger.CacheCreationTokens
		m.CachedInputTokens = ledger.CacheReadTokens
		m.InputTokens = ledger.UncachedInputTokens + ledger.CacheCreationTokens + ledger.CacheReadTokens
		m.OutputTokens = ledger.OutputTokens
		m.Calls = ledger.APICalls
	}
	return m, nil
}

func parseEvalCommandOutput(stdout []byte) (HarnessCaseMetric, error) {
	var m HarnessCaseMetric
	found := false
	lines := bytes.Split(bytes.TrimSpace(stdout), []byte("\n"))
	for i := len(lines) - 1; i >= 0 && !found; i-- {
		line := bytes.TrimSpace(lines[i])
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var rec HarnessCaseMetric
		if json.Unmarshal(line, &rec) == nil {
			m, found = rec, true
		}
	}
	if !found {
		if err := json.Unmarshal(bytes.TrimSpace(stdout), &m); err != nil {
			return HarnessCaseMetric{}, err
		}
	}
	m, err := m.normalized()
	if err != nil {
		return HarnessCaseMetric{}, err
	}
	if m.Calls <= 0 && (m.InputTokens > 0 || m.OutputTokens > 0) {
		m.Calls = 1
	}
	return m, nil
}
