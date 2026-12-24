package search

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
)

// PlanStep is one ordered, single-hypothesis optimization step emitted by a Planner
// (modeled after Antigravity's plan-execute dual-model/dual-effort architecture).
type PlanStep struct {
	StepID              string     `json:"step_id"`
	Hypothesis          string     `json:"hypothesis"`
	Family              string     `json:"family,omitempty"`
	Instruction         string     `json:"instruction"`
	TargetCases         []int      `json:"target_cases,omitempty"`
	ParamSpace          *TuneSpace `json:"param_space,omitempty"`
	ZeroLLM             bool       `json:"zero_llm,omitempty"`
	StopIf              string     `json:"stop_if,omitempty"`
	StagingTTL          int        `json:"staging_ttl,omitempty"`
	ExpectResourceDelta string     `json:"expect_resource_delta,omitempty"`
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
	ReasoningTokens    int        `json:"reasoning_tokens,omitempty"`
	FinishReason       string     `json:"finish_reason,omitempty"`
	RetriedNoThinking  bool       `json:"retried_without_thinking,omitempty"`
	LengthTruncations  int        `json:"length_truncations,omitempty"`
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
		var plan ExecutionPlan
		if err := decodeLLMJSON(cands[i], &plan); err != nil {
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
	// Graceful fallback: if a model emits {"proposals":[...]} or a single proposal object
	// instead of {"steps":[...]}, convert it into a 1+ step ExecutionPlan instead of wasting the turn.
	if prop, perr := ParseLLMProposal(raw); perr == nil && prop.HasAction() {
		var steps []PlanStep
		if len(prop.Batch) > 0 {
			for idx, b := range prop.Batch {
				steps = append(steps, PlanStep{
					StepID:      fmt.Sprintf("s%d", idx+1),
					Hypothesis:  b.Hypothesis,
					Family:      b.Family,
					Instruction: b.Hypothesis,
					TargetCases: b.TargetCases,
					ParamSpace:  b.TuneSpace,
					ZeroLLM:     b.TuneSpace != nil && len(b.TuneSpace.Params) > 0 && len(b.Edits) == 0,
				})
			}
		} else {
			steps = append(steps, PlanStep{
				StepID:      "s1",
				Hypothesis:  prop.Hypothesis,
				Family:      prop.Family,
				Instruction: prop.Hypothesis,
				TargetCases: prop.TargetCases,
				ParamSpace:  prop.TuneSpace,
				ZeroLLM:     prop.TuneSpace != nil && len(prop.TuneSpace.Params) > 0 && len(prop.Edits) == 0,
			})
		}
		if len(steps) > 0 {
			return ExecutionPlan{Goal: "fallback from proposal JSON", Steps: steps, Thinking: thinking}, nil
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
	if st.StagingTTL > 0 {
		sb.WriteString(fmt.Sprintf(" | staging_ttl: %d", st.StagingTTL))
		if strings.TrimSpace(st.ExpectResourceDelta) != "" {
			sb.WriteString(" | expect_resource_delta: " + strings.TrimSpace(st.ExpectResourceDelta))
		}
	}
	return sb.String()
}

// Plan uses the exact same APC-stable system + ParentSource prefix as Propose so that
// dual-effort setups targeting the same model/server reuse KV prefix cache across turns.
func (p *OpenAICompatProposer) Plan(ctx context.Context, req ProposalRequest, horizon int, reviewReason string, history []string) (ExecutionPlan, error) {
	if horizon <= 0 {
		horizon = 3
	}
	var msgs []ChatMessage
	if len(req.Messages) > 0 {
		msgs = req.Messages
	} else {
		sys := buildSystemPrompt(req.StaticPrefix)
		var sb strings.Builder
		sb.WriteString(buildStableUserPrefix(req))
		sb.WriteString(fmt.Sprintf("\n\n## Planning Turn (emit JSON execution plan with %d distinct, ordered, single-hypothesis steps)\n", horizon))
		sb.WriteString("Do NOT emit code patches. Return ONLY JSON: `{\"goal\":\"...\",\"bottleneck\":\"...\",\"steps\":[{\"step_id\":\"s1\",\"hypothesis\":\"...\",\"family\":\"...\",\"instruction\":\"concrete minimal edit instruction\",\"target_cases\":[...],\"zero_llm\":false,\"param_space\":{\"params\":{\"K\":[\"v1\",\"v2\"]},\"strategy\":\"coordinate\",\"max_trials\":4},\"stop_if\":\"...\",\"staging_ttl\":0,\"expect_resource_delta\":\"\"}],\"replan_hints\":[\"...\"]}`.\n")
		sb.WriteString("Prefer structural algorithmic changes first, then zero-LLM param_space sweeps (set zero_llm=true). For multi-step structural refactors (e.g. lowering LDS layout before adding R=2 reuse or direct fragment load), set `staging_ttl` to 1-2 (and optional `expect_resource_delta`: lds_down|spill_down|regs_down|any_down) so a correct intermediate state survives until the follow-up step lands. Keep each instruction concise and immediately executable.")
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
		msgs = []ChatMessage{
			{Role: "system", Content: sys},
			{Role: "user", Content: sb.String()},
		}
	}

	base, model := p.resolveEndpoint()
	_ = base
	_ = model
	fbBudget := p.ThinkingBudget
	if fbBudget < 4096 {
		fbBudget = 4096
	}
	var schema map[string]any
	if p.GuidedJSON {
		schema = gateway.DefaultPlanSchema()
	}
	raw, err := p.chatThroughGatewayWithSchema(ctx, msgs, false, fbBudget, schema)
	if err != nil {
		return ExecutionPlan{}, err
	}
	plan, perr := ParseExecutionPlan(raw.content)
	if perr != nil && schema != nil && strings.TrimSpace(raw.content) != "" {
		schema = nil
		if raw2, err2 := p.retryUnconstrained(ctx, msgs, false, fbBudget, raw); err2 == nil {
			raw = raw2
			plan, perr = ParseExecutionPlan(raw.content)
		}
	}
	if perr != nil && (raw.finishReason == "length" || raw.abortedReasoning) {
		if raw2, err2 := p.chatThroughGatewayWithSchema(ctx, msgs, true, fbBudget, schema); err2 == nil {
			raw2.addUsage(raw)
			raw = raw2
			plan, perr = ParseExecutionPlan(raw.content)
		}
	}
	// Always populate token/latency metrics even when parsing fails so telemetry never hides failed calls.
	plan.InputTokens = raw.promptTok
	plan.CachedPromptTokens = raw.cachedTok
	plan.OutputTokens = raw.compTok
	plan.ReasoningTokens = raw.reasoningTok
	plan.FinishReason = raw.finishReason
	plan.RetriedNoThinking = raw.retriedNoThink
	plan.LengthTruncations = raw.lengthTruncations
	plan.TTFTMs = raw.ttftMs
	plan.TotalMs = raw.totalMs
	plan.TokensPerSec = raw.tps
	if perr != nil {
		return plan, fmt.Errorf("planner: %w: %w", ErrUnusableReply, perr)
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
