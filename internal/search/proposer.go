package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// ProposalRequest is the low-entropy structured input sent to any Proposer (karsi-propose/v1).
type ProposalRequest struct {
	Schema              string        `json:"schema"`
	Iteration           int           `json:"iteration"`
	RepairAttempt       int           `json:"repair_attempt"`
	ParentID            string        `json:"parent_id"`
	ParentSource        string        `json:"parent_source"`
	DiagnosticTrace     string        `json:"diagnostic_trace,omitempty"`
	ClosedFamilies      string        `json:"closed_families,omitempty"`
	KBContext           string        `json:"kb_context,omitempty"`
	MemoryContext       string        `json:"memory_context,omitempty"`
	ProfileSummary      string        `json:"profile_summary,omitempty"`
	StaticPrefix        string        `json:"static_prefix,omitempty"`
	Brief               string        `json:"brief,omitempty"`
	BrokenSource        string        `json:"broken_source,omitempty"`
	ErrorWindow         string        `json:"error_window,omitempty"`
	MaxSourceBytes      int           `json:"max_source_bytes,omitempty"`
	TargetCases         []int         `json:"target_cases,omitempty"`
	RecommendedFamily   string        `json:"recommended_family,omitempty"`
	AllowPatch          bool          `json:"allow_patch,omitempty"`
	AllowBatch          int           `json:"allow_batch,omitempty"`
	AllowTuneSpace      bool          `json:"allow_tune_space,omitempty"`
	PlanStepInstruction string        `json:"plan_step_instruction,omitempty"`
	LastOutcome         string        `json:"last_outcome,omitempty"`
	GuardrailLine       string        `json:"guardrail_line,omitempty"`
	ActiveLessons       string        `json:"active_lessons,omitempty"`
	RecentFeedback      string        `json:"recent_feedback,omitempty"`
	Messages            []ChatMessage `json:"messages,omitempty"`
}

// ProposalResponse contains one proposed single-variable candidate edit (or a batch / tune space).
type ProposalResponse struct {
	CandidateSource    string             `json:"candidate_source,omitempty"`
	Edits              []patch.EditOp     `json:"edits,omitempty"`
	HashlineEdits      []patch.HashlineOp `json:"hashline_edits,omitempty"`
	ParamOverrides     map[string]string  `json:"param_overrides,omitempty"`
	TargetCases        []int              `json:"target_cases,omitempty"`
	TuneSpace          *TuneSpace         `json:"tune_space,omitempty"`
	Batch              []ProposalResponse `json:"proposals,omitempty"`
	Family             string             `json:"family,omitempty"`
	Hypothesis         string             `json:"hypothesis,omitempty"`
	EvidenceRefs       []string           `json:"evidence_refs,omitempty"`
	FeatureX           int                `json:"feature_x,omitempty"`
	FeatureY           int                `json:"feature_y,omitempty"`
	Thinking           string             `json:"thinking,omitempty"`
	InputTokens        int                `json:"input_tokens,omitempty"`
	CachedPromptTokens int                `json:"cached_prompt_tokens,omitempty"`
	OutputTokens       int                `json:"output_tokens,omitempty"`
	ReasoningTokens    int                `json:"reasoning_tokens,omitempty"`
	FinishReason       string             `json:"finish_reason,omitempty"`
	RetriedNoThinking  bool               `json:"retried_without_thinking,omitempty"`
	LengthTruncations  int                `json:"length_truncations,omitempty"`
	CostUSD            float64            `json:"cost_usd,omitempty"`
	TTFTMs             int64              `json:"ttft_ms,omitempty"`
	TotalMs            int64              `json:"total_ms,omitempty"`
	TokensPerSec       float64            `json:"tokens_per_sec,omitempty"`
	LLMCallCount       int                `json:"llm_call_count,omitempty"`
	FailedLLMCallCount int                `json:"failed_llm_call_count,omitempty"`
	AutofixCount       int                `json:"autofix_count,omitempty"`
	precheckedDraft    bool
}

// HasAction returns true if the proposal carries source, surgical edits, param overrides, a tune space, or a batch.
func (r ProposalResponse) HasAction() bool {
	return strings.TrimSpace(r.CandidateSource) != "" ||
		len(r.Edits) > 0 ||
		len(r.HashlineEdits) > 0 ||
		len(r.ParamOverrides) > 0 ||
		(r.TuneSpace != nil && len(r.TuneSpace.Params) > 0) ||
		len(r.Batch) > 0
}

// Proposer decouples candidate synthesis (external command, LLM API, or mock) from the evaluator.
type Proposer interface {
	Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error)
}

// CmdProposer invokes an external executable over stdin/stdout JSON (karsi-propose/v1)
// in its own POSIX process group.
type CmdProposer struct {
	Cmd     []string
	Timeout time.Duration
}

func (p *CmdProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	if len(p.Cmd) == 0 {
		return ProposalResponse{}, fmt.Errorf("CmdProposer command is empty")
	}
	req.Schema = "karsi-propose/v1"
	payload, err := json.Marshal(req)
	if err != nil {
		return ProposalResponse{}, err
	}
	timeout := p.Timeout
	if timeout <= 0 {
		if d, derr := time.ParseDuration(os.Getenv("KARSI_PROPOSER_TIMEOUT")); derr == nil && d > 0 {
			timeout = d
		} else {
			timeout = 60 * time.Second
		}
	}
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	out, err := runCmdPGID(cctx, p.Cmd, payload)
	if err != nil {
		return ProposalResponse{}, err
	}
	resp, err := ParseLLMProposal(string(out))
	if err != nil {
		err = fmt.Errorf("%w: %w", ErrUnusableReply, err)
		return ProposalResponse{}, fmt.Errorf("invalid proposer output: %w", err)
	}
	if !resp.HasAction() {
		return ProposalResponse{}, fmt.Errorf("proposer returned empty action")
	}
	return resp, nil
}

var (
	thinkTagRe   = regexp.MustCompile(`(?s)<think>(.*?)</think>`)
	fencedJSONRe = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")
)

func extractThink(raw string) (thinking, clean string) {
	matches := thinkTagRe.FindAllStringSubmatch(raw, -1)
	if len(matches) == 0 {
		return "", strings.TrimSpace(raw)
	}
	var parts []string
	for _, m := range matches {
		if len(m) > 1 && strings.TrimSpace(m[1]) != "" {
			parts = append(parts, strings.TrimSpace(m[1]))
		}
	}
	clean = strings.TrimSpace(thinkTagRe.ReplaceAllString(raw, ""))
	return strings.Join(parts, "\n---\n"), clean
}

func extractAllJSONObjects(s string) []string {
	var cands []string
	for _, m := range fencedJSONRe.FindAllStringSubmatch(s, -1) {
		if len(m) > 1 && strings.TrimSpace(m[1]) != "" {
			cands = append(cands, m[1])
		}
	}
	inStr := false
	esc := false
	depth := 0
	start := -1
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr {
			if esc {
				esc = false
				continue
			}
			if c == '\\' {
				esc = true
				continue
			}
			if c == '"' {
				inStr = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			continue
		}
		if c == '{' {
			if depth == 0 {
				start = i
			}
			depth++
		} else if c == '}' && depth > 0 {
			depth--
			if depth == 0 && start >= 0 {
				cands = append(cands, s[start:i+1])
				start = -1
			}
		}
	}
	return cands
}

// ParseLLMProposal resiliently parses LLM output into ProposalResponse:
//   - strips/captures <think>...</think>
//   - scans all fenced and balanced JSON objects from LAST to FIRST (skipping prose like `{BLOCK_M}`)
//   - repairs trailing commas and supports `{"proposals": [...]}`
//   - falls back to git-style SEARCH/REPLACE blocks
func ParseLLMProposal(raw string) (ProposalResponse, error) {
	thinking, clean := extractThink(raw)
	cands := extractAllJSONObjects(clean)
	var lastJSONErr error
	for i := len(cands) - 1; i >= 0; i-- {
		var out ProposalResponse
		if err := decodeLLMJSON(cands[i], &out); err != nil {
			lastJSONErr = err
			continue
		}
		if out.HasAction() {
			if out.Thinking == "" {
				out.Thinking = thinking
			}
			return out, nil
		}
	}
	if edits, eerr := patch.ParseSearchReplaceBlocks(clean); eerr == nil {
		return ProposalResponse{Edits: edits, Thinking: thinking, Hypothesis: "search-replace blocks"}, nil
	}
	if strings.Contains(clean, "\"proposals\"") {
		if idx := strings.Index(clean, "["); idx >= 0 {
			inner := extractAllJSONObjects(clean[idx:])
			for _, obj := range inner {
				var item ProposalResponse
				if err := decodeLLMJSON(obj, &item); err == nil && item.HasAction() {
					if item.Thinking == "" {
						item.Thinking = thinking
					}
					return item, nil
				}
			}
		}
	}
	if lastJSONErr != nil {
		return ProposalResponse{}, fmt.Errorf("invalid proposal JSON: %w", lastJSONErr)
	}
	return ProposalResponse{}, fmt.Errorf("could not parse JSON proposal or SEARCH/REPLACE blocks")
}

// OpenAICompatProposer delegates all outbound OpenAI-compatible HTTP/SSE traffic
// to the canonical L2 internal/gateway.LLMClient (zero direct net/http in L3).
type OpenAICompatProposer struct {
	BaseURL                 string
	Model                   string
	APIKeyEnv               string            // defaults to KARSI_LLM_API_KEY
	AllowNoAPIKey           bool              // auto-enabled for localhost / 127.0.0.1 / [::1]
	Stream                  bool              // SSE streaming with sliding ChunkTimeout
	ChunkTimeout            time.Duration     // per-chunk sliding deadline (default 120s)
	Timeout                 time.Duration     // overall request ceiling
	MaxRetries              int               // transient 429/502/503/504/EOF retries (default 2)
	MaxTokens               int               // optional max_tokens cap
	Temperature             *float64          // optional temperature (default 0.3)
	ExtraHeaders            map[string]string // optional custom headers (values never logged)
	ResponseFormatJSON      bool              // request response_format: {"type":"json_object"}
	GuidedJSON              bool              // enable json_schema -> guided_json -> json_object auto-strip cascade
	EnableHashlineEdits     bool              // advertise compact hashline_edits in system prompt
	DisableThinking         bool              // disable reasoning tokens on ALL turns (prevents mid-session KV cache bust)
	DisableThinkingOnRepair bool              // disable reasoning tokens on repair turns for fast recovery
	ReasoningEffort         string            // optional reasoning_effort ("low"|"medium"|"high") on proposal/plan turns
	ThinkingDialect         string            // "auto"|"thinking_obj"|"vllm_kwargs"|"reasoning_effort"|"none"
	MaxReasoningChars       int               // abort runaway reasoning streams when > 0 and no content yet
	ThinkingBudget          int               // optional max_tokens on proposal turns when MaxTokens == 0
	RepairThinkingBudget    int               // optional max_tokens on repair turns
	ExtraBody               map[string]any    // optional extra request body fields

	// Optional shared gateway client injected by upper layers.
	GatewayClient *gateway.LLMClient
	TracePath     string // optional JSONL file for raw LLM requests and replies

	gwMu   sync.Mutex
	gwCaps *gateway.CapabilityCache
}

func (p *OpenAICompatProposer) resolveEndpoint() (base, model string) {
	base = strings.TrimRight(p.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	model = p.Model
	if model == "" {
		model = "gpt-4.1-mini"
	}
	return base, model
}

func (p *OpenAICompatProposer) thinkingDialect() gateway.ThinkingDialect {
	switch strings.ToLower(strings.TrimSpace(p.ThinkingDialect)) {
	case "thinking_obj":
		return gateway.DialectThinkingObj
	case "vllm_kwargs":
		return gateway.DialectVLLMKwargs
	case "reasoning_effort":
		return gateway.DialectReasoningEffort
	case "none":
		return gateway.DialectNone
	default:
		return gateway.DialectAuto
	}
}

func (p *OpenAICompatProposer) thinkingModeFor(isRepair bool) gateway.ThinkingMode {
	if p.DisableThinking || (isRepair && p.DisableThinkingOnRepair) {
		return gateway.ThinkingOff
	}
	switch strings.ToLower(strings.TrimSpace(p.ReasoningEffort)) {
	case "low":
		return gateway.ThinkingLow
	case "medium":
		return gateway.ThinkingMedium
	case "high":
		return gateway.ThinkingHigh
	default:
		return gateway.ThinkingDefault
	}
}

func (p *OpenAICompatProposer) gatewayFor(base, model string, isRepair bool, schema map[string]any) (*gateway.LLMClient, string) {
	keyEnv := p.APIKeyEnv
	if keyEnv == "" {
		keyEnv = "KARSI_LLM_API_KEY"
	}
	temp := 0.3
	if p.Temperature != nil {
		temp = *p.Temperature
	}
	role := "propose"
	if isRepair {
		role = "repair"
	}
	maxTok := p.MaxTokens
	if isRepair && p.RepairThinkingBudget > 0 {
		maxTok = p.RepairThinkingBudget
	} else if !isRepair && p.ThinkingBudget > 0 && p.MaxTokens == 0 {
		maxTok = p.ThinkingBudget
	}
	profile := gateway.RoleProfile{
		Name:               role,
		BaseURL:            base,
		Model:              model,
		APIKeyEnv:          keyEnv,
		AllowNoAPIKey:      p.AllowNoAPIKey,
		ThinkingDialect:    p.thinkingDialect(),
		ThinkingMode:       p.thinkingModeFor(isRepair),
		MaxTokens:          maxTok,
		Temperature:        &temp,
		ThinkingCharCap:    p.MaxReasoningChars,
		Concurrency:        4,
		Stream:             p.Stream,
		ChunkTimeout:       p.ChunkTimeout,
		Timeout:            p.Timeout,
		MaxRetries:         p.MaxRetries,
		ResponseFormatJSON: p.ResponseFormatJSON,
		ResponseSchema:     schema,
		GuidedJSON:         p.GuidedJSON,
		ExtraHeaders:       p.ExtraHeaders,
		ExtraBody:          p.ExtraBody,
	}

	p.gwMu.Lock()
	defer p.gwMu.Unlock()
	if p.GatewayClient != nil {
		p.GatewayClient.Roles[role] = profile
		return p.GatewayClient, role
	}
	if p.gwCaps == nil {
		p.gwCaps = gateway.NewCapabilityCache()
	}
	client := gateway.NewLLMClient(map[string]gateway.RoleProfile{role: profile})
	client.Caps = p.gwCaps
	client.TracePath = p.TracePath
	return client, role
}

func toGatewayMessages(msgs []ChatMessage) []gateway.Message {
	out := make([]gateway.Message, len(msgs))
	for i, m := range msgs {
		out[i] = gateway.Message{Role: m.Role, Content: m.Content}
	}
	return out
}

type rawLLMResult struct {
	content           string
	reasoning         string
	finishReason      string
	abortedReasoning  bool
	retriedNoThink    bool
	lengthTruncations int
	promptTok         int
	cachedTok         int
	compTok           int
	reasoningTok      int
	ttftMs            int64
	totalMs           int64
	tps               float64
}

func (p *OpenAICompatProposer) chatThroughGatewayWithSchema(ctx context.Context, msgs []ChatMessage, isRepair bool, fallbackMaxTokens int, schema map[string]any) (rawLLMResult, error) {
	base, model := p.resolveEndpoint()
	client, role := p.gatewayFor(base, model, isRepair, schema)
	resp, err := client.Chat(ctx, gateway.ChatRequest{
		Role:              role,
		Messages:          toGatewayMessages(msgs),
		FallbackMaxTokens: fallbackMaxTokens,
		ResponseSchema:    schema,
	})
	if err != nil {
		return rawLLMResult{}, err
	}
	lt := resp.LengthTruncations
	if lt == 0 && resp.FinishReason == "length" {
		lt = 1
	}
	return rawLLMResult{
		content:           resp.Content,
		reasoning:         resp.Reasoning,
		finishReason:      resp.FinishReason,
		abortedReasoning:  resp.AbortedReason != "",
		retriedNoThink:    resp.RetriedWithoutThinking,
		lengthTruncations: lt,
		promptTok:         resp.Usage.PromptTokens,
		cachedTok:         resp.Usage.CachedTokens,
		compTok:           resp.Usage.CompletionTokens,
		reasoningTok:      resp.Usage.ReasoningTokens,
		ttftMs:            resp.TTFTMs,
		totalMs:           resp.TotalMs,
		tps:               resp.TokensPerSec,
	}, nil
}

// retryUnconstrained repeats a call without a response schema after the constrained reply was
// unusable, and stops sending schemas to this model. Some backends accept json_schema with HTTP 200
// but corrupt the keys, so the HTTP 400 capability cascade never notices.
func (p *OpenAICompatProposer) retryUnconstrained(ctx context.Context, msgs []ChatMessage, isRepair bool, fallbackMaxTokens int, first rawLLMResult) (rawLLMResult, error) {
	base, model := p.resolveEndpoint()
	client, _ := p.gatewayFor(base, model, isRepair, nil)
	for _, param := range []string{"response_format_schema", "guided_json"} {
		client.Caps.MarkUnsupported(base, model, param)
	}
	next, err := p.chatThroughGatewayWithSchema(ctx, msgs, isRepair, fallbackMaxTokens, nil)
	if err != nil {
		return first, err
	}
	next.addUsage(first)
	return next, nil
}

// addUsage charges an earlier attempt of the same turn to this result.
func (r *rawLLMResult) addUsage(prev rawLLMResult) {
	r.promptTok += prev.promptTok
	r.cachedTok += prev.cachedTok
	r.compTok += prev.compTok
	r.reasoningTok += prev.reasoningTok
	r.retriedNoThink = r.retriedNoThink || prev.retriedNoThink
	r.lengthTruncations += prev.lengthTruncations
	r.totalMs += prev.totalMs
	if r.totalMs > 0 && r.compTok > 0 {
		r.tps = math.Round((float64(r.compTok)/(float64(r.totalMs)/1000.0))*100) / 100
	}
}

// buildSystemPrompt is byte-identical across Planner, Executor, and Repair turns for APC cache hits.
func buildSystemPrompt(staticPrefix string) string {
	sys := "You are an expert GPU kernel optimization engineer. Return ONLY valid JSON with keys: hypothesis, family, target_cases, hashline_edits ([{op, start_line, start_hash, end_line, end_hash, content}]) or edits ([{search, replace}]), param_overrides ({K:V}), or optional tune_space ({params, strategy, max_trials}) / proposals ([...]). Prefer hashline_edits when LINE#HASH anchors are shown. Keep each change minimal and single-variable. Never emit full-file candidate_source. Keep reasoning brief and focused. Never weaken correctness checks."
	if strings.TrimSpace(staticPrefix) != "" {
		sys += "\n\n" + strings.TrimSpace(staticPrefix)
	}
	return sys
}

// buildStableUserPrefix keeps ParentSource + Brief at the front of the user message
// so Planner, Executor, and Repair turns all share the same KV cache prefix.
func buildStableUserPrefix(req ProposalRequest) string {
	var sb strings.Builder
	srcText := patch.FormatFocusedSource(req.ParentSource, req.MaxSourceBytes, nil)
	sb.WriteString("## Parent Source (apply minimal edits against this)\n```\n")
	sb.WriteString(srcText)
	sb.WriteString("\n```\n\n")
	sb.WriteString(req.Brief)
	return sb.String()
}

func (p *OpenAICompatProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	var msgs []ChatMessage
	if len(req.Messages) > 0 {
		msgs = req.Messages
	} else {
		sys := buildSystemPrompt(req.StaticPrefix)
		userMsg := ""
		if req.Brief != "" {
			var sb strings.Builder
			sb.WriteString(buildStableUserPrefix(req))
			if strings.TrimSpace(req.PlanStepInstruction) != "" {
				sb.WriteString("\n\n## Assigned Plan Step (execute ONLY this step via minimal edits or param_overrides/tune_space)\n")
				sb.WriteString(strings.TrimSpace(req.PlanStepInstruction))
			}
			if req.ErrorWindow != "" {
				sb.WriteString("\n\n## Error Window (broken candidate)\n```\n")
				sb.WriteString(req.ErrorWindow)
				sb.WriteString("\n```\n")
			}
			if req.DiagnosticTrace != "" {
				sb.WriteString("\n\n## Repair Diagnostic (fix these exact errors with minimal edit)\n```\n")
				sb.WriteString(req.DiagnosticTrace)
				sb.WriteString("\n```\n")
			}
			userMsg = sb.String()
		} else {
			ub, _ := json.Marshal(req)
			userMsg = string(ub)
		}
		msgs = []ChatMessage{
			{Role: "system", Content: sys},
			{Role: "user", Content: userMsg},
		}
	}

	isRepair := req.RepairAttempt > 0
	var schema map[string]any
	if p.GuidedJSON {
		schema = gateway.DefaultProposalSchema()
	}
	raw, err := p.chatThroughGatewayWithSchema(ctx, msgs, isRepair, 0, schema)
	if err != nil {
		return ProposalResponse{}, err
	}
	out, perr := ParseLLMProposal(raw.content)
	if perr != nil && schema != nil && strings.TrimSpace(raw.content) != "" {
		schema = nil
		if raw2, err2 := p.retryUnconstrained(ctx, msgs, isRepair, 0, raw); err2 == nil {
			raw = raw2
			out, perr = ParseLLMProposal(raw.content)
		}
	}
	if perr != nil && (raw.finishReason == "length" || raw.abortedReasoning) {
		if raw2, err2 := p.chatThroughGatewayWithSchema(ctx, msgs, true, p.MaxTokens, schema); err2 == nil {
			raw2.addUsage(raw)
			raw = raw2
			out, perr = ParseLLMProposal(raw.content)
		}
	}
	out.InputTokens = raw.promptTok
	out.CachedPromptTokens = raw.cachedTok
	out.OutputTokens = raw.compTok
	out.ReasoningTokens = raw.reasoningTok
	out.FinishReason = raw.finishReason
	out.RetriedNoThinking = raw.retriedNoThink
	out.LengthTruncations = raw.lengthTruncations
	out.TTFTMs = raw.ttftMs
	out.TotalMs = raw.totalMs
	out.TokensPerSec = raw.tps
	if perr != nil {
		return out, fmt.Errorf("%w: %w", ErrUnusableReply, perr)
	}
	if raw.reasoning != "" {
		if out.Thinking != "" {
			out.Thinking = raw.reasoning + "\n---\n" + out.Thinking
		} else {
			out.Thinking = raw.reasoning
		}
	}
	return out, nil
}

// ErrUnusableReply marks a complete LLM reply that holds no usable proposal. The endpoint works, so
// these errors do not count toward the limit that stops a run with a dead LLM.
var ErrUnusableReply = errors.New("LLM content invalid")

// ExitUnusableReply is the exit status by which a karsi-propose/v1 command reports ErrUnusableReply.
const ExitUnusableReply = 65

// MockProposer executes deterministic scripted proposals for zero-GPU CI and demo runs.
type MockProposer struct {
	Fn func(req ProposalRequest) ProposalResponse
}

func (m *MockProposer) Propose(_ context.Context, req ProposalRequest) (ProposalResponse, error) {
	if m.Fn != nil {
		return m.Fn(req), nil
	}
	return ProposalResponse{
		CandidateSource: req.ParentSource,
		Family:          "noop",
		Hypothesis:      "default mock proposal",
	}, nil
}
