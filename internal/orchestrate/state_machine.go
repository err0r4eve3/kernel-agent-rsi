package orchestrate

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
)

// StateConfig configures deterministic role escalation across dual models OR
// dual thinking intensities on the same model.
type StateConfig struct {
	StrongRole    string // default "strong_proposer"
	FastRole      string // default "fast_worker"
	RepairRole    string // default "repairer"
	MaxRepairs    int    // default 2 (total attempts = 1 + MaxRepairs)
	CrossEscalate bool   // on final repair, alternate role to break single-model tunnel vision
}

func (c StateConfig) withDefaults() StateConfig {
	if c.StrongRole == "" {
		c.StrongRole = "strong_proposer"
	}
	if c.FastRole == "" {
		c.FastRole = "fast_worker"
	}
	if c.RepairRole == "" {
		c.RepairRole = "repairer"
	}
	if c.MaxRepairs < 0 {
		c.MaxRepairs = 0
	}
	if c.MaxRepairs == 0 {
		c.MaxRepairs = 2
	}
	return c
}

// EvalFn runs downstream compile/check/screen verification on a lint-passing candidate.
type EvalFn func(ctx context.Context, candidateSource string) (passed bool, diagTrace string, err error)

// AttemptTrace records one proposal+lint+eval step inside the deterministic state machine.
type AttemptTrace struct {
	Attempt      int                  `json:"attempt"`
	Role         string               `json:"role"`
	Model        string               `json:"model"`
	ThinkingMode gateway.ThinkingMode `json:"thinking_mode"`
	LoopOK       bool                 `json:"loop_ok"`
	IsNoopRevert bool                 `json:"is_noop_revert,omitempty"`
	EvalPassed   bool                 `json:"eval_passed"`
	DiagTrace    string               `json:"diag_trace,omitempty"`
	TurnsUsed    int                  `json:"turns_used"`
	ToolCalls    int                  `json:"tool_calls"`
}

// StepInput holds the context for one hypothesis card or optimization iteration.
type StepInput struct {
	ParentSource   string
	BrokenSource   string
	IsRepair       bool
	FilePath       string
	Brief          string
	FocusSymbol    string
	HypothesisCard string
	MaxSourceBytes int
	SystemPrompt   string
	MaxTokens      int
}

// StepResult is the final decision of RunStep.
type StepResult struct {
	Accepted        bool                   `json:"accepted"`
	FinalSource     string                 `json:"-"`
	FinalHash       string                 `json:"final_hash,omitempty"`
	FinalFamily     string                 `json:"final_family,omitempty"`
	FinalHypothesis string                 `json:"final_hypothesis,omitempty"`
	Attempts        []AttemptTrace         `json:"attempts"`
	TotalLLMCalls   int                    `json:"total_llm_calls"`
	AutofixCount    int                    `json:"autofix_count,omitempty"`
	Calls           []gateway.ChatResponse `json:"-"`
	StopReason      string                 `json:"stop_reason"`
}

// Orchestrator drives deterministic propose -> repair -> cross-escalate -> stop transitions.
type Orchestrator struct {
	Loop  LoopConfig
	State StateConfig
	Seen  map[string]bool
}

func (o *Orchestrator) roleForAttempt(attempt int, isRepair bool, cfg StateConfig) string {
	if attempt == 0 && !isRepair {
		return cfg.StrongRole
	}
	repairRole := cfg.RepairRole
	if o.Loop.Client != nil {
		if _, ok := o.Loop.Client.Roles[repairRole]; !ok {
			repairRole = cfg.FastRole
		}
	}
	if attempt == 0 || attempt == 1 || !cfg.CrossEscalate {
		return repairRole
	}
	// Cross-escalate on final repair: alternate away from the previous repair role.
	if repairRole != cfg.StrongRole {
		return cfg.StrongRole
	}
	return cfg.FastRole
}

func (o *Orchestrator) sameEndpoint(roleA, roleB string) bool {
	if o.Loop.Client == nil || roleA == roleB {
		return true
	}
	pa, okA := o.Loop.Client.Roles[roleA]
	pb, okB := o.Loop.Client.Roles[roleB]
	if !okA || !okB {
		return true
	}
	return strings.TrimRight(pa.BaseURL, "/") == strings.TrimRight(pb.BaseURL, "/") && pa.Model == pb.Model
}

// RunStep executes one deterministic optimization/repair step:
//   - Attempt 0: StrongRole (or RepairRole when IsRepair is true)
//   - Attempt 1: RepairRole / FastRole (fast model or off/low thinking intensity)
//   - Attempt 2+: alternate role when CrossEscalate is true
//
// Stops immediately on eval pass, canonical no-op revert, or unrecoverable LLM endpoint error.
func (o *Orchestrator) RunStep(ctx context.Context, in StepInput, eval EvalFn) (StepResult, error) {
	cfg := o.State.withDefaults()
	if o.Seen == nil {
		o.Seen = make(map[string]bool)
	}
	var out StepResult
	brokenSrc := in.BrokenSource
	lastDiag := ""
	var lastCallErr error
	hadNonCallErr := false

	for attempt := 0; attempt <= cfg.MaxRepairs; attempt++ {
		role := o.roleForAttempt(attempt, in.IsRepair, cfg)
		var prompt strings.Builder
		if strings.TrimSpace(in.HypothesisCard) != "" {
			prompt.WriteString(strings.TrimSpace(in.HypothesisCard))
			prompt.WriteString("\n\n")
		}
		if strings.TrimSpace(in.Brief) != "" {
			prompt.WriteString(strings.TrimSpace(in.Brief))
			prompt.WriteString("\n\n")
		}
		prompt.WriteString("## Parent Source\n```cuda\n")
		prompt.WriteString(in.ParentSource)
		prompt.WriteString("\n```\n")
		if brokenSrc != "" && brokenSrc != in.ParentSource && (brokenSrc != in.BrokenSource || !strings.Contains(in.Brief, "## Broken Candidate")) {
			prompt.WriteString("\n## Broken Candidate Source\n```\n")
			prompt.WriteString(brokenSrc)
			prompt.WriteString("\n```\n")
		}
		if lastDiag != "" && (brokenSrc != "" || hadNonCallErr) {
			prompt.WriteString("\n## Previous Attempt Failed\n")
			prompt.WriteString(lastDiag)
			prompt.WriteString("\n")
		}

		lr, err := RunProposalLoop(ctx, o.Loop, LoopRequest{
			Role:           role,
			SystemPrompt:   in.SystemPrompt,
			UserPrompt:     prompt.String(),
			ParentSource:   in.ParentSource,
			BrokenSource:   brokenSrc,
			FilePath:       in.FilePath,
			FocusSymbol:    in.FocusSymbol,
			MaxSourceBytes: in.MaxSourceBytes,
			SeenHashes:     o.Seen,
			MaxTokens:      in.MaxTokens,
		})
		out.TotalLLMCalls += len(lr.Calls)
		out.AutofixCount += len(lr.LintResult.AutofixActions)
		out.Calls = append(out.Calls, lr.Calls...)
		tr := AttemptTrace{
			Attempt:      attempt,
			Role:         role,
			Model:        lr.ModelUsed,
			ThinkingMode: lr.ThinkingMode,
			LoopOK:       lr.OK,
			IsNoopRevert: lr.IsNoopRevert,
			TurnsUsed:    lr.TurnsUsed,
			ToolCalls:    lr.ToolCallsUsed,
		}
		if err != nil {
			tr.DiagTrace = err.Error()
			out.Attempts = append(out.Attempts, tr)
			if cerr := ctx.Err(); cerr != nil {
				out.StopReason = "canceled"
				return out, cerr
			}
			lastCallErr = err
			lastDiag = err.Error()
			// Only retry another attempt if the next role routes to a different endpoint/model.
			// Single-endpoint gateway calls already performed MaxRetries internally.
			if attempt >= cfg.MaxRepairs || o.sameEndpoint(role, o.roleForAttempt(attempt+1, in.IsRepair, cfg)) {
				out.StopReason = "llm_error"
				return out, fmt.Errorf("orchestrate llm call failed: %w", lastCallErr)
			}
			continue
		}
		hadNonCallErr = true
		if lr.IsNoopRevert {
			tr.DiagTrace = lr.FailureReason
			out.Attempts = append(out.Attempts, tr)
			out.StopReason = "noop_revert"
			return out, nil
		}
		if !lr.OK {
			tr.DiagTrace = lr.FailureReason
			out.Attempts = append(out.Attempts, tr)
			lastDiag = fmt.Sprintf("lint_and_check_patch failed: %s (errors=%d)", lr.FailureReason, lr.LintResult.ErrorCount)
			continue
		}

		if eval == nil {
			tr.EvalPassed = true
			out.Attempts = append(out.Attempts, tr)
			out.Accepted = true
			out.FinalSource = lr.PatchedSource
			out.FinalHash = lr.CanonicalHash
			out.FinalFamily = lr.Family
			out.FinalHypothesis = lr.Hypothesis
			out.StopReason = "lint_passed"
			return out, nil
		}

		passed, diag, eerr := eval(ctx, lr.PatchedSource)
		if eerr != nil {
			diag = strings.TrimSpace(diag + "\n" + eerr.Error())
		}
		tr.EvalPassed = passed
		tr.DiagTrace = diag
		out.Attempts = append(out.Attempts, tr)
		if passed {
			out.Accepted = true
			out.FinalSource = lr.PatchedSource
			out.FinalHash = lr.CanonicalHash
			out.FinalFamily = lr.Family
			out.FinalHypothesis = lr.Hypothesis
			out.StopReason = "eval_passed"
			return out, nil
		}
		// Only record failed eval hashes inside the repair loop so accepted candidates are not
		// pre-marked as duplicates before the outer search archive evaluates them.
		o.Seen[lr.CanonicalHash] = true
		brokenSrc = lr.PatchedSource
		lastDiag = diag
	}
	if !hadNonCallErr && lastCallErr != nil {
		out.StopReason = "llm_error"
		return out, fmt.Errorf("orchestrate llm call failed: %w", lastCallErr)
	}
	out.StopReason = "max_repairs_exhausted"
	return out, nil
}
