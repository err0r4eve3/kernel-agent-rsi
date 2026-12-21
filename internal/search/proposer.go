package search

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// ProposalRequest is the low-entropy structured input sent to any Proposer (karsi-propose/v1).
type ProposalRequest struct {
	Schema            string `json:"schema"`
	Iteration         int    `json:"iteration"`
	RepairAttempt     int    `json:"repair_attempt"`
	ParentID          string `json:"parent_id"`
	ParentSource      string `json:"parent_source"`
	DiagnosticTrace   string `json:"diagnostic_trace,omitempty"`
	ClosedFamilies    string `json:"closed_families,omitempty"`
	KBContext         string `json:"kb_context,omitempty"`
	MemoryContext     string `json:"memory_context,omitempty"`
	ProfileSummary    string `json:"profile_summary,omitempty"`
	StaticPrefix      string `json:"static_prefix,omitempty"`
	Brief             string `json:"brief,omitempty"`
	BrokenSource      string `json:"broken_source,omitempty"`
	ErrorWindow       string `json:"error_window,omitempty"`
	MaxSourceBytes    int    `json:"max_source_bytes,omitempty"`
	TargetCases       []int  `json:"target_cases,omitempty"`
	RecommendedFamily string `json:"recommended_family,omitempty"`
	AllowPatch          bool   `json:"allow_patch,omitempty"`
	AllowBatch          int           `json:"allow_batch,omitempty"`
	AllowTuneSpace      bool          `json:"allow_tune_space,omitempty"`
	PlanStepInstruction string        `json:"plan_step_instruction,omitempty"`
	Messages            []ChatMessage `json:"messages,omitempty"`
}

// ProposalResponse contains one proposed single-variable candidate edit (or a batch / tune space).
type ProposalResponse struct {
	CandidateSource string             `json:"candidate_source,omitempty"`
	Edits           []patch.EditOp     `json:"edits,omitempty"`
	ParamOverrides  map[string]string  `json:"param_overrides,omitempty"`
	TargetCases     []int              `json:"target_cases,omitempty"`
	TuneSpace       *TuneSpace         `json:"tune_space,omitempty"`
	Batch           []ProposalResponse `json:"proposals,omitempty"`
	Family          string             `json:"family,omitempty"`
	Hypothesis      string             `json:"hypothesis,omitempty"`
	FeatureX        int                `json:"feature_x,omitempty"`
	FeatureY        int                `json:"feature_y,omitempty"`
	Thinking           string  `json:"thinking,omitempty"`
	InputTokens        int     `json:"input_tokens,omitempty"`
	CachedPromptTokens int     `json:"cached_prompt_tokens,omitempty"`
	OutputTokens       int     `json:"output_tokens,omitempty"`
	CostUSD         float64            `json:"cost_usd,omitempty"`
	TTFTMs          int64              `json:"ttft_ms,omitempty"`
	TotalMs         int64              `json:"total_ms,omitempty"`
	TokensPerSec    float64            `json:"tokens_per_sec,omitempty"`
}

// HasAction returns true if the proposal carries source, surgical edits, param overrides, a tune space, or a batch.
func (r ProposalResponse) HasAction() bool {
	return strings.TrimSpace(r.CandidateSource) != "" ||
		len(r.Edits) > 0 ||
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
		// Slow self-hosted models (and wrappers such as karsi-relay) need minutes per proposal.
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
		return ProposalResponse{}, fmt.Errorf("invalid proposer output: %w", err)
	}
	if !resp.HasAction() {
		return ProposalResponse{}, fmt.Errorf("proposer returned empty action")
	}
	return resp, nil
}

var (
	thinkTagRe      = regexp.MustCompile(`(?s)<think>(.*?)</think>`)
	fencedJSONRe    = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")
	trailingCommaRe = regexp.MustCompile(`,(\s*[}\]])`)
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
	// Collect fenced JSON blocks first.
	for _, m := range fencedJSONRe.FindAllStringSubmatch(s, -1) {
		if len(m) > 1 && strings.TrimSpace(m[1]) != "" {
			cands = append(cands, m[1])
		}
	}
	// Collect all balanced top-level {...} spans.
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
		repaired := trailingCommaRe.ReplaceAllString(cands[i], "$1")
		var out ProposalResponse
		if err := json.Unmarshal([]byte(repaired), &out); err != nil {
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
	// Truncated batch recovery: if output cut off mid-batch near max_tokens, rescue any
	// complete inner proposal object carrying an action instead of discarding the entire turn.
	if strings.Contains(clean, "\"proposals\"") {
		if idx := strings.Index(clean, "["); idx >= 0 {
			inner := extractAllJSONObjects(clean[idx:])
			for _, obj := range inner {
				repaired := trailingCommaRe.ReplaceAllString(obj, "$1")
				var item ProposalResponse
				if err := json.Unmarshal([]byte(repaired), &item); err == nil && item.HasAction() {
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

// OpenAICompatProposer calls any OpenAI-compatible /v1/chat/completions endpoint using stdlib net/http.
// Hardened for very slow self-hosted models (e.g. local vLLM/SGLang OpenAI-compatible endpoints):
//   - SSE streaming with sliding per-chunk read deadline (never hits fixed read timeout while tokens arrive)
//   - Separates delta.reasoning_content / <think> blocks from clean JSON output
//   - Optional key-free mode for localhost/self-hosted endpoints
//   - Never logs or persists resolved API keys
type OpenAICompatProposer struct {
	BaseURL                 string
	Model                   string
	APIKeyEnv               string            // defaults to KARSI_LLM_API_KEY
	AllowNoAPIKey           bool              // auto-enabled for localhost / 127.0.0.1 / [::1]
	Stream                  bool              // SSE streaming with sliding ChunkTimeout
	ChunkTimeout            time.Duration     // per-chunk sliding deadline (default 120s)
	Timeout                 time.Duration     // overall request ceiling (0 = no fixed cap in stream mode when ChunkTimeout is set)
	MaxRetries              int               // transient 429/502/503/504/EOF retries (default 2)
	MaxTokens               int               // optional max_tokens cap
	Temperature             *float64          // optional temperature (default 0.3)
	ExtraHeaders            map[string]string // optional custom headers (values never logged)
	ResponseFormatJSON      bool              // request response_format: {"type":"json_object"}
	DisableThinking         bool              // disable reasoning tokens on ALL turns (prevents mid-session KV cache bust)
	DisableThinkingOnRepair bool              // disable reasoning tokens on repair turns for fast recovery
	ReasoningEffort         string            // optional reasoning_effort ("low"|"medium"|"high") on proposal/plan turns
	ThinkingDialect         string            // "auto"|"thinking_obj"|"vllm_kwargs"|"reasoning_effort"|"none"
	MaxReasoningChars       int               // abort runaway reasoning streams when > 0 and no content yet
	ThinkingBudget          int               // optional max_tokens on proposal turns when MaxTokens == 0
	RepairThinkingBudget    int               // optional max_tokens on repair turns
	ExtraBody               map[string]any    // optional extra request body fields (never clobbers model/messages/stream)

	clientOnce     sync.Once
	httpClient     *http.Client
	stripMu        sync.Mutex
	strippedFields map[string]bool
}

func (p *OpenAICompatProposer) getClient() *http.Client {
	p.clientOnce.Do(func() {
		p.httpClient = &http.Client{
			Transport: &http.Transport{
				Proxy:           http.ProxyFromEnvironment,
				MaxIdleConns:    16,
				IdleConnTimeout: 90 * time.Second,
			},
		}
	})
	return p.httpClient
}

// isSelfHostedEndpoint reports intranet-style endpoints: loopback, RFC 1918 / ULA /
// link-local IPs, single-label hostnames, and common internal DNS suffixes.
func isSelfHostedEndpoint(base string) bool {
	u, err := url.Parse(base)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	if host == "" {
		return false
	}
	if ip := net.ParseIP(host); ip != nil {
		return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast()
	}
	if host == "localhost" || !strings.Contains(host, ".") {
		return true
	}
	for _, suf := range []string{".localhost", ".local", ".lan", ".internal", ".intranet", ".corp", ".home.arpa", ".svc", ".cluster.local"} {
		if strings.HasSuffix(host, suf) {
			return true
		}
	}
	return false
}

func isLocalEndpoint(base string) bool {
	low := strings.ToLower(base)
	return strings.Contains(low, "://127.0.0.1") ||
		strings.Contains(low, "://localhost") ||
		strings.Contains(low, "://[::1]")
}

type rawLLMResult struct {
	content          string
	reasoning        string
	finishReason     string
	abortedReasoning bool
	promptTok        int
	cachedTok        int
	compTok          int
	ttftMs           int64
	totalMs          int64
	tps              float64
}

func (p *OpenAICompatProposer) isStripped(field string) bool {
	p.stripMu.Lock()
	defer p.stripMu.Unlock()
	return p.strippedFields != nil && p.strippedFields[field]
}

func (p *OpenAICompatProposer) markStripped(field string) bool {
	p.stripMu.Lock()
	defer p.stripMu.Unlock()
	if p.strippedFields == nil {
		p.strippedFields = make(map[string]bool)
	}
	if p.strippedFields[field] {
		return false
	}
	p.strippedFields[field] = true
	return true
}

func detectUnsupportedField(errBody string) string {
	low := strings.ToLower(errBody)
	for _, field := range []string{"stream_options", "chat_template_kwargs", "reasoning_effort", "thinking", "response_format"} {
		if strings.Contains(low, field) &&
			(strings.Contains(low, "unknown") ||
				strings.Contains(low, "unsupported") ||
				strings.Contains(low, "unrecognized") ||
				strings.Contains(low, "not allowed") ||
				strings.Contains(low, "invalid") ||
				strings.Contains(low, "extra")) {
			return field
		}
	}
	return ""
}

func (p *OpenAICompatProposer) applyThinkingControls(payload map[string]any, base, model string, disable bool, effort string) {
	dialect := strings.ToLower(strings.TrimSpace(p.ThinkingDialect))
	if dialect == "" {
		dialect = "auto"
	}
	if dialect == "none" {
		return
	}
	if dialect == "auto" {
		mlow := strings.ToLower(model)
		if strings.Contains(mlow, "deepseek") {
			dialect = "thinking_obj"
		} else if isSelfHostedEndpoint(base) {
			dialect = "vllm_kwargs"
		} else {
			dialect = "reasoning_effort"
		}
	}
	switch dialect {
	case "thinking_obj":
		if disable && !p.isStripped("thinking") {
			payload["thinking"] = map[string]any{"type": "disabled"}
		} else if !disable && effort != "" && !p.isStripped("reasoning_effort") {
			if _, exists := payload["reasoning_effort"]; !exists {
				payload["reasoning_effort"] = effort
			}
		}
	case "vllm_kwargs":
		if disable {
			if !p.isStripped("chat_template_kwargs") {
				kwargs := map[string]any{}
				if existing, ok := payload["chat_template_kwargs"].(map[string]any); ok {
					for k, v := range existing {
						kwargs[k] = v
					}
				}
				kwargs["enable_thinking"] = false
				payload["chat_template_kwargs"] = kwargs
			}
			if !p.isStripped("reasoning_effort") {
				payload["reasoning_effort"] = "low"
			}
		} else if effort != "" && !p.isStripped("reasoning_effort") {
			if _, exists := payload["reasoning_effort"]; !exists {
				payload["reasoning_effort"] = effort
			}
		}
	case "reasoning_effort":
		if disable && !p.isStripped("reasoning_effort") {
			payload["reasoning_effort"] = "low"
		} else if !disable && effort != "" && !p.isStripped("reasoning_effort") {
			if _, exists := payload["reasoning_effort"]; !exists {
				payload["reasoning_effort"] = effort
			}
		}
	}
}

func (p *OpenAICompatProposer) resolveEndpoint() (base, apiKey, model string, err error) {
	base = strings.TrimRight(p.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	keyEnv := p.APIKeyEnv
	if keyEnv == "" {
		keyEnv = "KARSI_LLM_API_KEY"
	}
	apiKey = os.Getenv(keyEnv)
	if apiKey == "" && !p.AllowNoAPIKey && !isLocalEndpoint(base) {
		return "", "", "", fmt.Errorf("%s environment variable is required (or set AllowNoAPIKey for self-hosted endpoints)", keyEnv)
	}
	model = p.Model
	if model == "" {
		model = "gpt-4.1-mini"
	}
	return base, apiKey, model, nil
}

// buildSystemPrompt is byte-identical across Planner, Executor, and Repair turns for APC cache hits.
func buildSystemPrompt(staticPrefix string) string {
	sys := "You are an expert GPU kernel optimization engineer. Return ONLY valid JSON with keys: hypothesis, family, target_cases, edits ([{search, replace}]), param_overrides ({K:V}), or optional tune_space ({params, strategy, max_trials}) / proposals ([...]). Keep each change minimal and single-variable. Never emit full-file candidate_source. Keep reasoning brief and focused. Never weaken correctness checks."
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

func (p *OpenAICompatProposer) buildBasePayload(base, model, sys, userMsg string, temp float64, isRepair bool) map[string]any {
	return p.buildPayloadMessages(base, model, []ChatMessage{
		{Role: "system", Content: sys},
		{Role: "user", Content: userMsg},
	}, temp, isRepair, false)
}

func (p *OpenAICompatProposer) buildPayloadMessages(base, model string, msgs []ChatMessage, temp float64, isRepair, forceNoThink bool) map[string]any {
	payload := map[string]any{}
	for k, v := range p.ExtraBody {
		if k == "model" || k == "messages" || k == "stream" || p.isStripped(k) {
			continue
		}
		payload[k] = v
	}
	payload["model"] = model
	wireMsgs := make([]map[string]string, len(msgs))
	for i, m := range msgs {
		wireMsgs[i] = map[string]string{"role": m.Role, "content": m.Content}
	}
	payload["messages"] = wireMsgs
	payload["temperature"] = temp
	if p.ResponseFormatJSON && !p.isStripped("response_format") {
		payload["response_format"] = map[string]string{"type": "json_object"}
	}
	if p.MaxTokens > 0 {
		payload["max_tokens"] = p.MaxTokens
	}
	if forceNoThink || p.DisableThinking {
		p.applyThinkingControls(payload, base, model, true, "")
		delete(payload, "reasoning_effort")
		if isRepair && p.RepairThinkingBudget > 0 {
			payload["max_tokens"] = p.RepairThinkingBudget
		} else if p.ThinkingBudget > 0 && p.MaxTokens == 0 {
			payload["max_tokens"] = p.ThinkingBudget
		}
	} else if isRepair {
		if p.DisableThinkingOnRepair {
			p.applyThinkingControls(payload, base, model, true, "")
		} else if p.ReasoningEffort != "" {
			p.applyThinkingControls(payload, base, model, false, p.ReasoningEffort)
		}
		if p.RepairThinkingBudget > 0 {
			payload["max_tokens"] = p.RepairThinkingBudget
		}
	} else {
		p.applyThinkingControls(payload, base, model, false, p.ReasoningEffort)
		if p.ThinkingBudget > 0 && p.MaxTokens == 0 {
			payload["max_tokens"] = p.ThinkingBudget
		}
	}
	if p.Stream {
		payload["stream"] = true
		if !p.isStripped("stream_options") {
			payload["stream_options"] = map[string]any{"include_usage": true}
		}
	}
	return payload
}

func (p *OpenAICompatProposer) executePayloadWithRetry(ctx context.Context, base, apiKey string, payload map[string]any) (rawLLMResult, error) {
	maxRetries := p.MaxRetries
	if maxRetries < 0 {
		maxRetries = 0
	}
	if maxRetries == 0 && p.MaxRetries == 0 {
		maxRetries = 2
	}
	chunkTimeout := p.ChunkTimeout
	if chunkTimeout <= 0 {
		chunkTimeout = 120 * time.Second
	}
	var lastErr error
	stripRetries := 0
	for attempt := 0; attempt <= maxRetries; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(250*(1<<(attempt-1)))*time.Millisecond + time.Duration(rand.Intn(150))*time.Millisecond
			select {
			case <-ctx.Done():
				return rawLLMResult{}, ctx.Err()
			case <-time.After(backoff):
			}
		}
		body, err := json.Marshal(payload)
		if err != nil {
			return rawLLMResult{}, err
		}
		raw, retryable, stripField, callErr := p.doOnceRaw(ctx, base, apiKey, body, chunkTimeout)
		if callErr == nil {
			return raw, nil
		}
		if stripField != "" && stripRetries < 4 {
			delete(payload, stripField)
			stripRetries++
			attempt--
			continue
		}
		lastErr = callErr
		if !retryable || ctx.Err() != nil {
			return rawLLMResult{}, lastErr
		}
	}
	return rawLLMResult{}, lastErr
}

func (p *OpenAICompatProposer) executeWithRetry(ctx context.Context, base, apiKey string, body []byte) (rawLLMResult, error) {
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err == nil {
		return p.executePayloadWithRetry(ctx, base, apiKey, payload)
	}
	chunkTimeout := p.ChunkTimeout
	if chunkTimeout <= 0 {
		chunkTimeout = 120 * time.Second
	}
	raw, _, _, err := p.doOnceRaw(ctx, base, apiKey, body, chunkTimeout)
	return raw, err
}

func (p *OpenAICompatProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	base, apiKey, model, err := p.resolveEndpoint()
	if err != nil {
		return ProposalResponse{}, err
	}
	var msgs []ChatMessage
	if len(req.Messages) > 0 {
		msgs = req.Messages
	} else {
		sys := buildSystemPrompt(req.StaticPrefix)
		userMsg := ""
		if req.Brief != "" {
			var sb strings.Builder
			sb.WriteString(buildStableUserPrefix(req))
			// Strictly append dynamic execution/repair context at the tail to preserve KV prefix cache.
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

	temp := 0.3
	if p.Temperature != nil {
		temp = *p.Temperature
	}
	isRepair := req.RepairAttempt > 0
	payload := p.buildPayloadMessages(base, model, msgs, temp, isRepair, false)
	raw, err := p.executePayloadWithRetry(ctx, base, apiKey, payload)
	if err != nil {
		return ProposalResponse{}, err
	}
	out, perr := ParseLLMProposal(raw.content)
	// Automatic 1-retry fallback with thinking disabled when reasoning exhausted max_tokens or was aborted.
	if perr != nil && (raw.finishReason == "length" || raw.abortedReasoning) {
		fbPayload := p.buildPayloadMessages(base, model, msgs, temp, isRepair, true)
		if raw2, err2 := p.executePayloadWithRetry(ctx, base, apiKey, fbPayload); err2 == nil {
			raw2.promptTok += raw.promptTok
			raw2.cachedTok += raw.cachedTok
			raw2.compTok += raw.compTok
			raw2.totalMs += raw.totalMs
			raw = raw2
			if raw.totalMs > 0 && raw.compTok > 0 {
				raw.tps = math.Round((float64(raw.compTok)/(float64(raw.totalMs)/1000.0))*100) / 100
			}
			out, perr = ParseLLMProposal(raw.content)
		}
	}
	// Always populate token/latency metrics even when parsing fails so telemetry never hides failed calls.
	out.InputTokens = raw.promptTok
	out.CachedPromptTokens = raw.cachedTok
	out.OutputTokens = raw.compTok
	out.TTFTMs = raw.ttftMs
	out.TotalMs = raw.totalMs
	out.TokensPerSec = raw.tps
	if perr != nil {
		return out, fmt.Errorf("LLM content invalid: %w", perr)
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

func (p *OpenAICompatProposer) doOnceRaw(ctx context.Context, base, apiKey string, body []byte, chunkTimeout time.Duration) (rawLLMResult, bool, string, error) {
	reqCtx := ctx
	var cancel context.CancelFunc
	if p.Timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, p.Timeout)
	} else if !p.Stream {
		reqCtx, cancel = context.WithTimeout(ctx, 180*time.Second)
	} else {
		reqCtx, cancel = context.WithCancel(ctx)
	}
	defer cancel()

	// Sliding idle timer for SSE streaming so slow token generation never times out prematurely.
	idleTimer := time.AfterFunc(chunkTimeout, func() { cancel() })
	defer idleTimer.Stop()
	resetIdle := func() {
		idleTimer.Reset(chunkTimeout)
	}

	hreq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, base+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return rawLLMResult{}, false, "", err
	}
	if apiKey != "" {
		hreq.Header.Set("Authorization", "Bearer "+apiKey)
	}
	hreq.Header.Set("Content-Type", "application/json")
	if p.Stream {
		hreq.Header.Set("Accept", "text/event-stream")
	}
	for k, v := range p.ExtraHeaders {
		hreq.Header.Set(k, v)
	}

	start := time.Now()
	hresp, err := p.getClient().Do(hreq)
	if err != nil {
		retryable := ctx.Err() == nil
		return rawLLMResult{}, retryable, "", err
	}
	defer hresp.Body.Close()

	if hresp.StatusCode == 429 || hresp.StatusCode == 502 || hresp.StatusCode == 503 || hresp.StatusCode == 504 {
		return rawLLMResult{}, true, "", fmt.Errorf("LLM endpoint HTTP %d", hresp.StatusCode)
	}
	if hresp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(hresp.Body, 512))
		detail := strings.TrimSpace(string(errBody))
		if hresp.StatusCode == 400 {
			if field := detectUnsupportedField(detail); field != "" && p.markStripped(field) {
				return rawLLMResult{}, true, field, fmt.Errorf("LLM endpoint HTTP 400 unsupported %s: %s", field, detail)
			}
		}
		if detail != "" {
			return rawLLMResult{}, false, "", fmt.Errorf("LLM endpoint HTTP %d: %s", hresp.StatusCode, detail)
		}
		return rawLLMResult{}, false, "", fmt.Errorf("LLM endpoint HTTP %d", hresp.StatusCode)
	}

	ct := strings.ToLower(hresp.Header.Get("Content-Type"))
	var content, reasoning, finishReason string
	var abortedReasoning bool
	var promptTok, cachedTok, compTok int
	var ttftMs int64

	if p.Stream && strings.Contains(ct, "text/event-stream") {
		var cBuf, rBuf strings.Builder
		var scanErr error
		// Read line-by-line via io.Reader loop supporting arbitrarily large SSE lines.
		buf := make([]byte, 0, 64*1024)
		tmp := make([]byte, 8192)
		processLine := func(line string) bool {
			line = strings.TrimSpace(line)
			if !strings.HasPrefix(line, "data:") {
				return false
			}
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if data == "" || data == "[DONE]" {
				return data == "[DONE]"
			}
			var chunk struct {
				Choices []struct {
					FinishReason string `json:"finish_reason"`
					Delta        struct {
						Content          string `json:"content"`
						ReasoningContent string `json:"reasoning_content"`
					} `json:"delta"`
					Message struct {
						Content          string `json:"content"`
						ReasoningContent string `json:"reasoning_content"`
					} `json:"message"`
				} `json:"choices"`
				Usage struct {
					PromptTokens        int `json:"prompt_tokens"`
					CompletionTokens    int `json:"completion_tokens"`
					CachedTokens        int `json:"cached_tokens"`
					PromptTokensDetails struct {
						CachedTokens int `json:"cached_tokens"`
					} `json:"prompt_tokens_details"`
				} `json:"usage"`
			}
			if jerr := json.Unmarshal([]byte(data), &chunk); jerr != nil {
				return false
			}
			if chunk.Usage.PromptTokens > 0 {
				promptTok = chunk.Usage.PromptTokens
			}
			if chunk.Usage.CachedTokens > 0 {
				cachedTok = chunk.Usage.CachedTokens
			} else if chunk.Usage.PromptTokensDetails.CachedTokens > 0 {
				cachedTok = chunk.Usage.PromptTokensDetails.CachedTokens
			}
			if chunk.Usage.CompletionTokens > 0 {
				compTok = chunk.Usage.CompletionTokens
			}
			for _, ch := range chunk.Choices {
				if ch.FinishReason != "" {
					finishReason = ch.FinishReason
				}
				piece := ch.Delta.Content
				if piece == "" {
					piece = ch.Message.Content
				}
				rpiece := ch.Delta.ReasoningContent
				if rpiece == "" {
					rpiece = ch.Message.ReasoningContent
				}
				if (piece != "" || rpiece != "") && ttftMs == 0 {
					ttftMs = time.Since(start).Milliseconds()
				}
				if piece != "" {
					cBuf.WriteString(piece)
				}
				if rpiece != "" {
					rBuf.WriteString(rpiece)
				}
			}
			if p.MaxReasoningChars > 0 && rBuf.Len() >= p.MaxReasoningChars && cBuf.Len() == 0 {
				abortedReasoning = true
				cancel()
				return true
			}
			return false
		}
		doneStream := false
		for !doneStream {
			n, rerr := hresp.Body.Read(tmp)
			if n > 0 {
				resetIdle()
				buf = append(buf, tmp[:n]...)
				for {
					idx := bytes.IndexByte(buf, '\n')
					if idx < 0 {
						break
					}
					line := string(buf[:idx])
					buf = buf[idx+1:]
					if processLine(line) {
						doneStream = true
						break
					}
				}
			}
			if rerr != nil {
				if rerr == io.EOF {
					if len(buf) > 0 {
						processLine(string(buf))
					}
					break
				}
				scanErr = rerr
				break
			}
		}
		if scanErr != nil && cBuf.Len() == 0 && !abortedReasoning {
			return rawLLMResult{}, true, "", fmt.Errorf("SSE stream read error: %w", scanErr)
		}
		content = cBuf.String()
		reasoning = rBuf.String()
	} else {
		raw, rerr := io.ReadAll(hresp.Body)
		if rerr != nil {
			return rawLLMResult{}, true, "", rerr
		}
		var parsed struct {
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Message      struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"message"`
			} `json:"choices"`
			Usage struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				CachedTokens        int `json:"cached_tokens"`
				PromptTokensDetails struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil || len(parsed.Choices) == 0 {
			return rawLLMResult{}, false, "", fmt.Errorf("failed to parse LLM response")
		}
		content = parsed.Choices[0].Message.Content
		reasoning = parsed.Choices[0].Message.ReasoningContent
		finishReason = parsed.Choices[0].FinishReason
		promptTok = parsed.Usage.PromptTokens
		if parsed.Usage.CachedTokens > 0 {
			cachedTok = parsed.Usage.CachedTokens
		} else if parsed.Usage.PromptTokensDetails.CachedTokens > 0 {
			cachedTok = parsed.Usage.PromptTokensDetails.CachedTokens
		}
		compTok = parsed.Usage.CompletionTokens
		ttftMs = time.Since(start).Milliseconds()
	}

	totalMs := time.Since(start).Milliseconds()
	if compTok == 0 {
		// Rough fallback estimate (~4 chars/tok) when self-hosted SSE omits usage chunk.
		compTok = (len(content) + len(reasoning) + 3) / 4
	}
	var tps float64
	if totalMs > 0 && compTok > 0 {
		tps = float64(compTok) / (float64(totalMs) / 1000.0)
	}

	return rawLLMResult{
		content:          content,
		reasoning:        reasoning,
		finishReason:     finishReason,
		abortedReasoning: abortedReasoning,
		promptTok:        promptTok,
		cachedTok:        cachedTok,
		compTok:          compTok,
		ttftMs:           ttftMs,
		totalMs:          totalMs,
		tps:              math.Round(tps*100) / 100,
	}, false, "", nil
}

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
