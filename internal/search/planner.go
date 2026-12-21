package search

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// PlanStep is one ordered, single-hypothesis optimization step emitted by a Planner
// (modeled after Antigravity's plan-execute dual-model/dual-effort architecture).
type PlanStep struct {
	StepID      string     `json:"step_id"`
	Hypothesis  string     `json:"hypothesis"`
	Family      string     `json:"family,omitempty"`
	Instruction string     `json:"instruction"`
	TargetCases []int      `json:"target_cases,omitempty"`
	ParamSpace  *TuneSpace `json:"param_space,omitempty"`
	StopIf      string     `json:"stop_if,omitempty"`
}

// ExecutionPlan holds a short horizon of concrete steps plus Planner token/latency metrics.
type ExecutionPlan struct {
	Goal               string     `json:"goal"`
	Bottleneck         string     `json:"bottleneck,omitempty"`
	Steps              []PlanStep `json:"steps"`
	ReplanHints        []string   `json:"replan_hints,omitempty"`
	Thinking           string     `json:"thinking,omitempty"`
	InputTokens        int        `json:"input_tokens,omitempty"`
	CachedPromptTokens int        `json:"cached_prompt_tokens,omitempty"`
	OutputTokens       int        `json:"output_tokens,omitempty"`
	TTFTMs             int64      `json:"ttft_ms,omitempty"`
	TotalMs            int64      `json:"total_ms,omitempty"`
	TokensPerSec       float64    `json:"tokens_per_sec,omitempty"`
}

// Planner produces a multi-step optimization plan for a faster/lower-effort Executor.
// Separating planning (e.g. GLM-5.3 medium or DeepSeek-Flash high) from execution
// (low reasoning effort surgical edits) amortizes slow thinking across multiple GPU evals.
type Planner interface {
	Plan(ctx context.Context, req ProposalRequest, horizon int, reviewReason string, history []string) (ExecutionPlan, error)
}

// ParseExecutionPlan resiliently parses an ExecutionPlan JSON object from LLM output,
// stripping <think>...</think> blocks and scanning fenced/balanced JSON from last to first.
func ParseExecutionPlan(raw string) (ExecutionPlan, error) {
	thinking, clean := extractThink(raw)
	cands := extractAllJSONObjects(clean)
	var lastErr error
	for i := len(cands) - 1; i >= 0; i-- {
		repaired := trailingCommaRe.ReplaceAllString(cands[i], "$1")
		var plan ExecutionPlan
		if err := json.Unmarshal([]byte(repaired), &plan); err != nil {
			lastErr = err
			continue
		}
		var valid []PlanStep
		for idx, st := range plan.Steps {
			if strings.TrimSpace(st.Instruction) == "" && strings.TrimSpace(st.Hypothesis) == "" {
				continue
			}
			if strings.TrimSpace(st.StepID) == "" {
				st.StepID = fmt.Sprintf("s%d", idx+1)
			}
			if strings.TrimSpace(st.Instruction) == "" {
				st.Instruction = st.Hypothesis
			}
			valid = append(valid, st)
		}
		if len(valid) > 0 {
			plan.Steps = valid
			if plan.Thinking == "" {
				plan.Thinking = thinking
			}
			return plan, nil
		}
	}
	if lastErr != nil {
		return ExecutionPlan{}, fmt.Errorf("invalid plan JSON: %w", lastErr)
	}
	return ExecutionPlan{}, fmt.Errorf("could not parse execution plan JSON")
}

// FormatStepInstruction renders one PlanStep as a compact tail directive for the Executor.
func FormatStepInstruction(st PlanStep) string {
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Step %s", st.StepID))
	if st.Family != "" {
		sb.WriteString(fmt.Sprintf(" (family: %s)", st.Family))
	}
	sb.WriteString(": ")
	sb.WriteString(strings.TrimSpace(st.Instruction))
	if st.Hypothesis != "" && !strings.Contains(st.Instruction, st.Hypothesis) {
		sb.WriteString(" | hypothesis: " + strings.TrimSpace(st.Hypothesis))
	}
	if len(st.TargetCases) > 0 {
		sb.WriteString(fmt.Sprintf(" | target_cases: %v", st.TargetCases))
	}
	if st.StopIf != "" {
		sb.WriteString(" | stop_if: " + strings.TrimSpace(st.StopIf))
	}
	return sb.String()
}

// Plan uses the exact same APC-stable system + ParentSource prefix as Propose so that
// dual-effort setups targeting the same model/server reuse KV prefix cache across turns.
func (p *OpenAICompatProposer) Plan(ctx context.Context, req ProposalRequest, horizon int, reviewReason string, history []string) (ExecutionPlan, error) {
	if horizon <= 0 {
		horizon = 3
	}
	base, apiKey, model, err := p.resolveEndpoint()
	if err != nil {
		return ExecutionPlan{}, err
	}
	sys := buildSystemPrompt(req.StaticPrefix)
	var sb strings.Builder
	sb.WriteString(buildStableUserPrefix(req))
	sb.WriteString(fmt.Sprintf("\n\n## Planning Turn (emit JSON execution plan with %d distinct, ordered, single-hypothesis steps)\n", horizon))
	sb.WriteString("Do NOT emit code patches. Return ONLY JSON: `{\"goal\":\"...\",\"bottleneck\":\"...\",\"steps\":[{\"step_id\":\"s1\",\"hypothesis\":\"...\",\"family\":\"...\",\"instruction\":\"concrete minimal edit instruction\",\"target_cases\":[...],\"param_space\":{\"params\":{\"K\":[\"v1\",\"v2\"]},\"strategy\":\"coordinate\",\"max_trials\":4},\"stop_if\":\"...\"}],\"replan_hints\":[\"...\"]}`.\n")
	sb.WriteString("Prefer structural algorithmic changes first, then zero-LLM param_space sweeps. Keep each instruction concise and immediately executable.")
	if strings.TrimSpace(reviewReason) != "" {
		sb.WriteString("\n- replan_reason: " + strings.TrimSpace(reviewReason))
	}
	if len(history) > 0 {
		sb.WriteString("\n- recent_outcomes:")
		start := 0
		if len(history) > 6 {
			start = len(history) - 6
		}
		for _, h := range history[start:] {
			sb.WriteString("\n  - " + strings.TrimSpace(h))
		}
	}

	temp := 0.3
	if p.Temperature != nil {
		temp = *p.Temperature
	}
	payload := p.buildBasePayload(base, model, sys, sb.String(), temp, false)
	body, err := json.Marshal(payload)
	if err != nil {
		return ExecutionPlan{}, err
	}
	raw, err := p.executeWithRetry(ctx, base, apiKey, body)
	if err != nil {
		return ExecutionPlan{}, err
	}
	plan, perr := ParseExecutionPlan(raw.content)
	if perr != nil {
		return ExecutionPlan{}, fmt.Errorf("planner content invalid: %w", perr)
	}
	if len(plan.Steps) > horizon {
		plan.Steps = plan.Steps[:horizon]
	}
	if raw.reasoning != "" {
		if plan.Thinking != "" {
			plan.Thinking = raw.reasoning + "\n---\n" + plan.Thinking
		} else {
			plan.Thinking = raw.reasoning
		}
	}
	plan.InputTokens = raw.promptTok
	plan.CachedPromptTokens = raw.cachedTok
	plan.OutputTokens = raw.compTok
	plan.TTFTMs = raw.ttftMs
	plan.TotalMs = raw.totalMs
	plan.TokensPerSec = raw.tps
	return plan, nil
}

// MockPlanner executes scripted plans for deterministic unit testing.
type MockPlanner struct {
	Fn func(req ProposalRequest, horizon int, reviewReason string, history []string) ExecutionPlan
}

func (m *MockPlanner) Plan(_ context.Context, req ProposalRequest, horizon int, reviewReason string, history []string) (ExecutionPlan, error) {
	if m.Fn != nil {
		return m.Fn(req, horizon, reviewReason, history), nil
	}
	return ExecutionPlan{
		Goal:       "mock optimization plan",
		Bottleneck: "memory",
		Steps: []PlanStep{
			{StepID: "s1", Hypothesis: "mock step", Family: "tiling", Instruction: "apply minimal edit"},
		},
	}, nil
}
