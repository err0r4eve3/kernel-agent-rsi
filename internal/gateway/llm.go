package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
)

// ThinkingDialect selects how a backend accepts thinking/reasoning control fields.
type ThinkingDialect string

const (
	DialectAuto            ThinkingDialect = "auto"
	DialectThinkingObj     ThinkingDialect = "thinking_obj"     // thinking: {"type": "disabled"|"enabled"} (DeepSeek / Anthropic-style gateways)
	DialectVLLMKwargs      ThinkingDialect = "vllm_kwargs"      // chat_template_kwargs: {"enable_thinking": false|true} (vLLM/SGLang)
	DialectReasoningEffort ThinkingDialect = "reasoning_effort" // reasoning_effort: "low"|"medium"|"high" (OpenAI/GLM)
	DialectNone            ThinkingDialect = "none"
)

// ThinkingMode represents the desired reasoning intensity for a role call.
type ThinkingMode string

const (
	ThinkingDefault ThinkingMode = ""
	ThinkingOff     ThinkingMode = "off"
	ThinkingLow     ThinkingMode = "low"
	ThinkingMedium  ThinkingMode = "medium"
	ThinkingHigh    ThinkingMode = "high"
)

// RoleProfile declares one logical LLM role routed through the unified L2 gateway.
// Roles may point to different models (e.g. glm-5.3 + deepseek-v4.1-flash) OR to the
// same model with different ThinkingMode intensities (e.g. high vs off).
type RoleProfile struct {
	Name               string            `json:"name"`
	BaseURL            string            `json:"base_url"`
	Model              string            `json:"model"`
	APIKeyEnv          string            `json:"api_key_env,omitempty"`
	APIKeyValue        string            `json:"-"` // never serialized or logged
	AllowNoAPIKey      bool              `json:"allow_no_api_key,omitempty"`
	ThinkingDialect    ThinkingDialect   `json:"thinking_dialect,omitempty"`
	ThinkingMode       ThinkingMode      `json:"thinking_mode,omitempty"`
	MaxTokens          int               `json:"max_tokens,omitempty"`
	Temperature        *float64          `json:"temperature,omitempty"`
	ThinkingCharCap    int               `json:"thinking_char_cap,omitempty"` // abort runaway reasoning > cap
	RepetitionWindow   int               `json:"repetition_window,omitempty"` // sliding repetition check width
	Concurrency        int               `json:"concurrency,omitempty"`       // per-(baseURL, model) semaphore limit, default 1
	Stream             bool              `json:"stream,omitempty"`            // SSE streaming with sliding ChunkTimeout
	ChunkTimeout       time.Duration     `json:"chunk_timeout,omitempty"`     // sliding idle timeout per chunk
	Timeout            time.Duration     `json:"timeout,omitempty"`           // hard ceiling per request
	MaxRetries         int               `json:"max_retries,omitempty"`       // transient 429/502/503/504/network retries (default 2)
	ResponseFormatJSON bool              `json:"response_format_json,omitempty"`
	ResponseSchema     map[string]any    `json:"response_schema,omitempty"`
	GuidedJSON         bool              `json:"guided_json,omitempty"`       // fallback to vLLM/SGLang guided_json when json_schema rejected
	SessionHeader      string            `json:"session_header,omitempty"`    // e.g. x-opencode-session
	StickySessionID    string            `json:"sticky_session_id,omitempty"` // preserves APC prefix cache
	CacheSalt          string            `json:"cache_salt,omitempty"`        // optional vLLM prefix-cache isolation salt
	ExtraHeaders       map[string]string `json:"extra_headers,omitempty"`     // values never logged
	ExtraBody          map[string]any    `json:"extra_body,omitempty"`
	FallbackRole       string            `json:"fallback_role,omitempty"`
}

// newDualIntensityProfiles configures a single model at two thinking intensities
// (strong_proposer = high, fast_worker / repairer = off) sharing the same endpoint & APC cache.
func newDualIntensityProfiles(baseURL, model string, dialect ThinkingDialect, apiKeyEnv string) map[string]RoleProfile {
	if dialect == "" {
		dialect = DialectAuto
	}
	return map[string]RoleProfile{
		"strong_proposer": {
			Name:            "strong_proposer",
			BaseURL:         baseURL,
			Model:           model,
			APIKeyEnv:       apiKeyEnv,
			ThinkingDialect: dialect,
			ThinkingMode:    ThinkingHigh,
			MaxTokens:       8192,
			Concurrency:     1,
			Stream:          true,
			ChunkTimeout:    120 * time.Second,
		},
		"fast_worker": {
			Name:            "fast_worker",
			BaseURL:         baseURL,
			Model:           model,
			APIKeyEnv:       apiKeyEnv,
			ThinkingDialect: dialect,
			ThinkingMode:    ThinkingOff,
			MaxTokens:       1536,
			Concurrency:     1,
			Stream:          true,
			ChunkTimeout:    120 * time.Second,
		},
		"repairer": {
			Name:            "repairer",
			BaseURL:         baseURL,
			Model:           model,
			APIKeyEnv:       apiKeyEnv,
			ThinkingDialect: dialect,
			ThinkingMode:    ThinkingOff,
			MaxTokens:       1536,
			Concurrency:     1,
			Stream:          true,
			ChunkTimeout:    120 * time.Second,
		},
	}
}

// newDualModelProfiles configures two heterogeneous models behind the unified gateway
// (strong_proposer = strongModel high, fast_worker / repairer = fastModel off).
func newDualModelProfiles(baseURL, strongModel, fastModel string, strongDialect, fastDialect ThinkingDialect, apiKeyEnv string) map[string]RoleProfile {
	if strongDialect == "" {
		strongDialect = DialectAuto
	}
	if fastDialect == "" {
		fastDialect = DialectAuto
	}
	return map[string]RoleProfile{
		"strong_proposer": {
			Name:            "strong_proposer",
			BaseURL:         baseURL,
			Model:           strongModel,
			APIKeyEnv:       apiKeyEnv,
			ThinkingDialect: strongDialect,
			ThinkingMode:    ThinkingHigh,
			MaxTokens:       8192,
			Concurrency:     1,
			Stream:          true,
			ChunkTimeout:    120 * time.Second,
			FallbackRole:    "fast_worker",
		},
		"fast_worker": {
			Name:            "fast_worker",
			BaseURL:         baseURL,
			Model:           fastModel,
			APIKeyEnv:       apiKeyEnv,
			ThinkingDialect: fastDialect,
			ThinkingMode:    ThinkingOff,
			MaxTokens:       1536,
			Concurrency:     1,
			Stream:          true,
			ChunkTimeout:    120 * time.Second,
		},
		"repairer": {
			Name:            "repairer",
			BaseURL:         baseURL,
			Model:           fastModel,
			APIKeyEnv:       apiKeyEnv,
			ThinkingDialect: fastDialect,
			ThinkingMode:    ThinkingOff,
			MaxTokens:       1536,
			Concurrency:     1,
			Stream:          true,
			ChunkTimeout:    120 * time.Second,
		},
	}
}

// Message is a normalized OpenAI-compatible chat message with reasoning and tool call support.
type Message struct {
	Role             string     `json:"role"`
	Content          string     `json:"content"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

// ToolCall describes one function tool invocation emitted by an LLM.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function ToolCallFunc `json:"function"`
}

// ToolCallFunc holds the function name and raw JSON arguments string.
type ToolCallFunc struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// LLMUsage records token counts including APC prefix cache hits and reasoning tokens.
type LLMUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CachedTokens     int `json:"cached_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	ReasoningTokens  int `json:"reasoning_tokens"`
}

func (u *LLMUsage) add(o LLMUsage) {
	u.PromptTokens += o.PromptTokens
	u.CachedTokens += o.CachedTokens
	u.CompletionTokens += o.CompletionTokens
	u.ReasoningTokens += o.ReasoningTokens
}

// ChatRequest is the unified L2 request sent to any logical role.
type ChatRequest struct {
	Role                   string           `json:"role"`
	Messages               []Message        `json:"messages"`
	Tools                  []map[string]any `json:"tools,omitempty"`
	ToolChoice             any              `json:"tool_choice,omitempty"`
	MaxTokens              int              `json:"max_tokens,omitempty"`
	FallbackMaxTokens      int              `json:"fallback_max_tokens,omitempty"`
	Temperature            *float64         `json:"temperature,omitempty"`
	ThinkingOverride       ThinkingMode     `json:"thinking_override,omitempty"`
	ResponseFormatJSON     *bool            `json:"response_format_json,omitempty"`
	ResponseSchema         map[string]any   `json:"response_schema,omitempty"`
	GuidedJSON             *bool            `json:"guided_json,omitempty"`
	StructuralTag          map[string]any   `json:"structural_tag,omitempty"` // optional vLLM XGrammar tool-mask tag
	Stream                 *bool            `json:"stream,omitempty"`
	ToolFreeFallbackSource string           `json:"tool_free_fallback_source,omitempty"` // enables single tool-free SEARCH/REPLACE repair on malformed tool JSON
}

// ChatResponse is the normalized L2 response with watchdog and stripping telemetry.
type ChatResponse struct {
	Role                   string       `json:"role"`
	Model                  string       `json:"model"`
	ThinkingMode           ThinkingMode `json:"thinking_mode"`
	Content                string       `json:"content"`
	Reasoning              string       `json:"reasoning,omitempty"`
	ToolCalls              []ToolCall   `json:"tool_calls,omitempty"`
	FinishReason           string       `json:"finish_reason,omitempty"`
	AbortedReason          string       `json:"aborted_reason,omitempty"`
	ConstrainedMode        string       `json:"constrained_mode,omitempty"` // json_schema | guided_json | json_object | none
	StrippedParams         []string     `json:"stripped_params,omitempty"`
	Usage                  LLMUsage     `json:"usage"`
	TTFTMs                 int64        `json:"ttft_ms"`
	TotalMs                int64        `json:"total_ms"`
	TokensPerSec           float64      `json:"tokens_per_sec"`
	RetriedWithoutThinking bool         `json:"retried_without_thinking,omitempty"`
	LengthTruncations      int          `json:"length_truncations,omitempty"`
	UsedFallback           bool         `json:"used_fallback,omitempty"`
	ToolJSONRepaired       bool         `json:"tool_json_repaired,omitempty"`
	RepairedSource         string       `json:"repaired_source,omitempty"`
	RepairedMethod         string       `json:"repaired_method,omitempty"`
	RepairedHypothesis     string       `json:"repaired_hypothesis,omitempty"`
}

// CallTelemetry is a redacted summary of one completed gateway call.
type CallTelemetry struct {
	Timestamp              string       `json:"timestamp"`
	Role                   string       `json:"role"`
	Model                  string       `json:"model"`
	ThinkingMode           ThinkingMode `json:"thinking_mode"`
	Status                 int          `json:"status"`
	TTFTMs                 int64        `json:"ttft_ms"`
	TotalMs                int64        `json:"total_ms"`
	TokensPerSec           float64      `json:"tokens_per_sec"`
	Usage                  LLMUsage     `json:"usage"`
	AbortedReason          string       `json:"aborted_reason,omitempty"`
	ConstrainedMode        string       `json:"constrained_mode,omitempty"` // json_schema | guided_json | json_object | none
	StrippedParams         []string     `json:"stripped_params,omitempty"`
	RetriedWithoutThinking bool         `json:"retried_without_thinking,omitempty"`
	Error                  string       `json:"error,omitempty"`
}

// CapabilityCache remembers optional request parameters rejected (HTTP 400) by each (baseURL, model).
type CapabilityCache struct {
	mu          sync.RWMutex
	unsupported map[string]map[string]bool
}

// NewCapabilityCache constructs an empty thread-safe capability cache.
func NewCapabilityCache() *CapabilityCache {
	return &CapabilityCache{unsupported: make(map[string]map[string]bool)}
}

func capKey(baseURL, model string) string {
	return strings.TrimRight(strings.ToLower(baseURL), "/") + "|" + strings.ToLower(model)
}

// MarkUnsupported records that a backend rejected param with HTTP 400.
func (c *CapabilityCache) MarkUnsupported(baseURL, model, param string) {
	if c == nil || param == "" {
		return
	}
	k := capKey(baseURL, model)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.unsupported[k] == nil {
		c.unsupported[k] = make(map[string]bool)
	}
	c.unsupported[k][param] = true
}

// IsUnsupported reports whether param is cached as unsupported for (baseURL, model).
func (c *CapabilityCache) IsUnsupported(baseURL, model, param string) bool {
	if c == nil || param == "" {
		return false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.unsupported[capKey(baseURL, model)][param]
}

// LLMClient is the unified LiteLLM-compatible L2 client with capability stripping,
// thinking-loop watchdog, length-starvation recovery, per-model concurrency caps,
// and redacted telemetry.
type LLMClient struct {
	Roles      map[string]RoleProfile
	Caps       *CapabilityCache
	HTTPClient *http.Client
	TracePath  string // optional JSONL file that receives every request and raw reply

	mu      sync.Mutex
	sems    map[string]chan struct{}
	history []CallTelemetry
	maxHist int
	sleep   func(context.Context, time.Duration) error // test seam; nil waits on a timer
}

// NewLLMClient creates an LLMClient with the given role profiles.
func NewLLMClient(roles map[string]RoleProfile) *LLMClient {
	cp := make(map[string]RoleProfile, len(roles))
	for k, v := range roles {
		if v.Name == "" {
			v.Name = k
		}
		cp[k] = v
	}
	return &LLMClient{
		Roles:      cp,
		Caps:       NewCapabilityCache(),
		HTTPClient: &http.Client{Transport: &http.Transport{Proxy: http.ProxyFromEnvironment, MaxIdleConns: 16, IdleConnTimeout: 90 * time.Second}},
		sems:       make(map[string]chan struct{}),
		maxHist:    64,
	}
}

// RecentCalls returns up to the last n redacted call telemetry records.
func (c *LLMClient) RecentCalls(n int) []CallTelemetry {
	c.mu.Lock()
	defer c.mu.Unlock()
	if n <= 0 || n >= len(c.history) {
		out := make([]CallTelemetry, len(c.history))
		copy(out, c.history)
		return out
	}
	out := make([]CallTelemetry, n)
	copy(out, c.history[len(c.history)-n:])
	return out
}

func (c *LLMClient) recordTelemetry(t CallTelemetry) {
	t.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.maxHist <= 0 {
		c.maxHist = 64
	}
	c.history = append(c.history, t)
	if len(c.history) > c.maxHist {
		c.history = c.history[len(c.history)-c.maxHist:]
	}
}

func (c *LLMClient) acquire(ctx context.Context, p RoleProfile) (func(), error) {
	limit := p.Concurrency
	if limit <= 0 {
		limit = 1
	}
	key := capKey(p.BaseURL, p.Model)
	c.mu.Lock()
	if c.sems == nil {
		c.sems = make(map[string]chan struct{})
	}
	sem, ok := c.sems[key]
	if !ok {
		sem = make(chan struct{}, limit)
		c.sems[key] = sem
	}
	c.mu.Unlock()
	select {
	case sem <- struct{}{}:
		return func() { <-sem }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// warmPrefix issues a single non-streaming MaxTokens=1 request through the unified L2 gateway
// so the backend can prefill and cache a static operator prefix during idle windows.
func (c *LLMClient) warmPrefix(ctx context.Context, role string, messages []Message, tools []map[string]any) error {
	if c == nil {
		return fmt.Errorf("gateway client is nil")
	}
	streamOff := false
	_, err := c.Chat(ctx, ChatRequest{
		Role:      role,
		Messages:  messages,
		Tools:     tools,
		MaxTokens: 1,
		Stream:    &streamOff,
	})
	return err
}

// Chat executes one role-routed request with adaptive 400 param stripping, watchdog abort,
// thinking-starvation recovery, and optional fallback role.
func (c *LLMClient) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	profile, ok := c.Roles[req.Role]
	if !ok {
		return ChatResponse{}, fmt.Errorf("unknown LLM role %q", req.Role)
	}
	resp, err := c.chatWithProfile(ctx, profile, req, false)
	if err != nil && profile.FallbackRole != "" && profile.FallbackRole != req.Role && ctx.Err() == nil {
		if fb, exists := c.Roles[profile.FallbackRole]; exists {
			fbResp, fbErr := c.chatWithProfile(ctx, fb, req, true)
			if fbErr == nil {
				fbResp.Usage.add(resp.Usage)
				fbResp.LengthTruncations += resp.LengthTruncations
				fbResp.UsedFallback = true
				return fbResp, nil
			}
		}
	}
	return resp, err
}

func (c *LLMClient) chatWithProfile(ctx context.Context, profile RoleProfile, req ChatRequest, isFallback bool) (ChatResponse, error) {
	mode := profile.ThinkingMode
	if req.ThinkingOverride != "" {
		mode = req.ThinkingOverride
	}
	resp, err := c.executeOnceWithStrip(ctx, profile, req, mode)
	if err != nil {
		if len(req.Tools) > 0 && req.ToolFreeFallbackSource != "" {
			var ce *callError
			status := 0
			if errors.As(err, &ce) && ce.malformedToolArgs {
				status = ce.status
			}
			if (ce != nil && ce.malformedToolArgs) || isMalformedToolArgsError(status, err.Error()) {
				return c.repairMalformedToolCall(ctx, profile, req, mode, resp)
			}
		}
		return resp, err
	}
	if resp.FinishReason == "length" {
		resp.LengthTruncations++
	}
	// Thinking-starvation / runaway-loop recovery: retry once with ThinkingOff.
	starved := resp.FinishReason == "length" && strings.TrimSpace(resp.Content) == "" && len(resp.ToolCalls) == 0
	aborted := resp.AbortedReason != ""
	if (starved || aborted) && mode != ThinkingOff && profile.ThinkingDialect != DialectNone {
		retryReq := req
		if req.FallbackMaxTokens > 0 {
			retryReq.MaxTokens = req.FallbackMaxTokens
		}
		retryResp, rerr := c.executeOnceWithStrip(ctx, profile, retryReq, ThinkingOff)
		if rerr == nil {
			if retryResp.FinishReason == "length" {
				retryResp.LengthTruncations++
			}
			retryResp.LengthTruncations += resp.LengthTruncations
			retryResp.RetriedWithoutThinking = true
			retryResp.StrippedParams = append(resp.StrippedParams, retryResp.StrippedParams...)
			retryResp.Usage.add(resp.Usage)
			retryResp.TotalMs += resp.TotalMs
			if retryResp.TotalMs > 0 && retryResp.Usage.CompletionTokens > 0 {
				retryResp.TokensPerSec = math.Round((float64(retryResp.Usage.CompletionTokens)/(float64(retryResp.TotalMs)/1000.0))*100) / 100
			}
			return retryResp, nil
		}
		resp.Usage.add(retryResp.Usage)
		if retryResp.FinishReason == "length" {
			resp.LengthTruncations++
		}
		if ctx.Err() != nil {
			return ChatResponse{Role: resp.Role, Model: resp.Model, ThinkingMode: resp.ThinkingMode, Usage: resp.Usage, LengthTruncations: resp.LengthTruncations}, ctx.Err()
		}
		if resp.AbortedReason == "" {
			resp.AbortedReason = "length_starved"
		}
	}
	if isFallback {
		resp.UsedFallback = true
	}
	return resp, nil
}

// IsSelfHostedEndpoint reports intranet-style endpoints: loopback, RFC 1918 / ULA /
// link-local IPs, single-label hostnames, and common internal DNS suffixes.
func IsSelfHostedEndpoint(base string) bool {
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

func isLoopbackURL(base string) bool {
	low := strings.ToLower(base)
	return strings.Contains(low, "://127.0.0.1") ||
		strings.Contains(low, "://localhost") ||
		strings.Contains(low, "://[::1]")
}

func (c *LLMClient) resolveKey(p RoleProfile) (string, error) {
	if p.APIKeyValue != "" {
		return p.APIKeyValue, nil
	}
	if p.APIKeyEnv != "" {
		if v := os.Getenv(p.APIKeyEnv); v != "" {
			return v, nil
		}
	}
	if p.AllowNoAPIKey || isLoopbackURL(p.BaseURL) {
		return "", nil
	}
	if p.APIKeyEnv != "" {
		return "", fmt.Errorf("missing API key in env %s for role %q", p.APIKeyEnv, p.Name)
	}
	return "", nil
}

func applyThinkingDialect(payload map[string]any, baseURL, model string, caps *CapabilityCache, dialect ThinkingDialect, mode ThinkingMode) {
	if dialect == DialectNone || mode == ThinkingDefault {
		return
	}
	if dialect == "" {
		dialect = DialectAuto
	}
	switch dialect {
	case DialectThinkingObj:
		if !caps.IsUnsupported(baseURL, model, "thinking") {
			t := "enabled"
			if mode == ThinkingOff {
				t = "disabled"
			}
			payload["thinking"] = map[string]string{"type": t}
		}
		if (mode == ThinkingLow || mode == ThinkingMedium || mode == ThinkingHigh) && !caps.IsUnsupported(baseURL, model, "reasoning_effort") {
			payload["reasoning_effort"] = string(mode)
		}
	case DialectVLLMKwargs:
		if !caps.IsUnsupported(baseURL, model, "chat_template_kwargs") {
			en := mode != ThinkingOff
			payload["chat_template_kwargs"] = map[string]any{"enable_thinking": en}
		}
	case DialectReasoningEffort:
		if !caps.IsUnsupported(baseURL, model, "reasoning_effort") {
			eff := string(mode)
			if mode == ThinkingOff {
				eff = "low"
			}
			payload["reasoning_effort"] = eff
		}
	case DialectAuto:
		// Prefer thinking_obj for DeepSeek, vllm_kwargs for intranet self-hosted endpoints,
		// and reasoning_effort for hosted OpenAI/GLM gateways.
		lowModel := strings.ToLower(model)
		if strings.Contains(lowModel, "deepseek") && !caps.IsUnsupported(baseURL, model, "thinking") {
			t := "enabled"
			if mode == ThinkingOff {
				t = "disabled"
			}
			payload["thinking"] = map[string]string{"type": t}
			return
		}
		if IsSelfHostedEndpoint(baseURL) && !caps.IsUnsupported(baseURL, model, "chat_template_kwargs") {
			if mode == ThinkingOff {
				payload["chat_template_kwargs"] = map[string]any{"enable_thinking": false}
				if !caps.IsUnsupported(baseURL, model, "reasoning_effort") {
					payload["reasoning_effort"] = "low"
				}
				return
			}
		}
		if !caps.IsUnsupported(baseURL, model, "reasoning_effort") {
			eff := string(mode)
			if mode == ThinkingOff {
				eff = "low"
			}
			payload["reasoning_effort"] = eff
		} else if !caps.IsUnsupported(baseURL, model, "chat_template_kwargs") {
			payload["chat_template_kwargs"] = map[string]any{"enable_thinking": mode != ThinkingOff}
		} else if !caps.IsUnsupported(baseURL, model, "thinking") {
			t := "enabled"
			if mode == ThinkingOff {
				t = "disabled"
			}
			payload["thinking"] = map[string]string{"type": t}
		}
	}
}

func (c *LLMClient) buildPayload(profile RoleProfile, req ChatRequest, mode ThinkingMode, stream bool) map[string]any {
	payload := make(map[string]any)
	for k, v := range profile.ExtraBody {
		if k == "model" || k == "messages" || k == "stream" {
			continue
		}
		payload[k] = v
	}
	payload["model"] = profile.Model
	payload["messages"] = req.Messages
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = profile.MaxTokens
	}
	if maxTok > 0 {
		payload["max_tokens"] = maxTok
	}
	temp := profile.Temperature
	if req.Temperature != nil {
		temp = req.Temperature
	}
	if temp != nil {
		payload["temperature"] = *temp
	}
	wantJSON := profile.ResponseFormatJSON
	if req.ResponseFormatJSON != nil {
		wantJSON = *req.ResponseFormatJSON
	}
	schema := profile.ResponseSchema
	if len(req.ResponseSchema) > 0 {
		schema = req.ResponseSchema
	}
	wantGuided := profile.GuidedJSON
	if req.GuidedJSON != nil {
		wantGuided = *req.GuidedJSON
	}
	if len(schema) > 0 && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "response_format_schema") {
		payload["response_format"] = map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "karsi_response",
				"strict": true,
				"schema": schema,
			},
		}
	} else if len(schema) > 0 && wantGuided && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "guided_json") {
		payload["guided_json"] = schema
	} else if wantJSON && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "response_format") {
		payload["response_format"] = map[string]string{"type": "json_object"}
	}
	if profile.CacheSalt != "" && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "cache_salt") {
		payload["cache_salt"] = profile.CacheSalt
	}
	if len(req.StructuralTag) > 0 && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "structured_outputs") {
		payload["structured_outputs"] = map[string]any{"structural_tag": req.StructuralTag}
	}
	if len(req.Tools) > 0 && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "tools") {
		payload["tools"] = req.Tools
		if req.ToolChoice != nil && !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "tool_choice") {
			payload["tool_choice"] = req.ToolChoice
		}
	}
	applyThinkingDialect(payload, profile.BaseURL, profile.Model, c.Caps, profile.ThinkingDialect, mode)
	if stream {
		payload["stream"] = true
		if !c.Caps.IsUnsupported(profile.BaseURL, profile.Model, "stream_options") {
			payload["stream_options"] = map[string]any{"include_usage": true}
		}
	}
	return payload
}

var optionalStripOrder = []string{
	"stream_options",
	"cache_salt",
	"structured_outputs",
	"thinking",
	"chat_template_kwargs",
	"reasoning_effort",
	"guided_json",
	"response_format",
	"tool_choice",
	"tools",
}

func payloadConstrainedMode(payload map[string]any) string {
	if rf, ok := payload["response_format"]; ok {
		if m, ok := rf.(map[string]any); ok {
			if t, ok := m["type"].(string); ok && t == "json_schema" {
				return "json_schema"
			}
		}
		return "json_object"
	}
	if _, ok := payload["guided_json"]; ok {
		return "guided_json"
	}
	return "none"
}

func detectRejectedParam(errBody string, payload map[string]any) string {
	low := strings.ToLower(errBody)
	if rf, ok := payload["response_format"].(map[string]any); ok {
		if t, _ := rf["type"].(string); t == "json_schema" {
			if strings.Contains(low, "json_schema") || strings.Contains(low, "response_format") || strings.Contains(low, "schema") ||
				strings.Contains(low, "unsupported") || strings.Contains(low, "invalid") || strings.Contains(low, "unknown") {
				return "response_format_schema"
			}
		}
	}
	if _, ok := payload["guided_json"]; ok {
		if strings.Contains(low, "guided_json") || strings.Contains(low, "extra") || strings.Contains(low, "unsupported") || strings.Contains(low, "unknown") {
			return "guided_json"
		}
	}
	if _, ok := payload["structured_outputs"]; ok && (strings.Contains(low, "structured_outputs") || strings.Contains(low, "structural_tag")) {
		return "structured_outputs"
	}
	if _, ok := payload["cache_salt"]; ok && strings.Contains(low, "cache_salt") {
		return "cache_salt"
	}
	for _, p := range optionalStripOrder {
		if _, present := payload[p]; present && strings.Contains(low, p) {
			return p
		}
	}
	// If error is generic unknown/unsupported param, strip highest-priority optional present field.
	if strings.Contains(low, "unsupported") || strings.Contains(low, "unknown") || strings.Contains(low, "unrecognized") || strings.Contains(low, "extra inputs") || strings.Contains(low, "not permitted") {
		for _, p := range optionalStripOrder {
			if _, present := payload[p]; present {
				return p
			}
		}
	}
	return ""
}

func (c *LLMClient) executeOnceWithStrip(ctx context.Context, profile RoleProfile, req ChatRequest, mode ThinkingMode) (ChatResponse, error) {
	release, err := c.acquire(ctx, profile)
	if err != nil {
		return ChatResponse{}, err
	}
	defer release()

	apiKey, err := c.resolveKey(profile)
	if err != nil {
		return ChatResponse{}, err
	}
	stream := profile.Stream
	if req.Stream != nil {
		stream = *req.Stream
	}
	base := strings.TrimRight(profile.BaseURL, "/")
	if base == "" {
		return ChatResponse{}, fmt.Errorf("empty BaseURL for role %q", profile.Name)
	}

	maxRetries := profile.MaxRetries
	if maxRetries < 0 {
		maxRetries = 0
	} else if maxRetries == 0 {
		maxRetries = 2
	}
	var stripped []string
	var spent LLMUsage // tokens consumed by attempts that did not produce a complete response
	transientAttempt := 0
	for attempt := 0; attempt < 6+maxRetries; attempt++ {
		payload := c.buildPayload(profile, req, mode, stream)
		body, merr := json.Marshal(payload)
		if merr != nil {
			return ChatResponse{}, merr
		}
		resp, status, errBody, callErr := c.doHTTP(ctx, profile, base, apiKey, body, stream, mode)
		trace := TraceRecord{
			Role: profile.Name, Model: profile.Model, Status: status, Request: body,
			Content: resp.Content, Reasoning: resp.Reasoning, FinishReason: resp.FinishReason,
			AbortedReason: resp.AbortedReason, Usage: resp.Usage, TotalMs: resp.TotalMs,
		}
		if callErr != nil {
			trace.Error = callErr.Error()
		}
		appendTrace(c.TracePath, trace)
		if callErr == nil {
			resp.Usage.add(spent)
			resp.StrippedParams = stripped
			resp.ConstrainedMode = payloadConstrainedMode(payload)
			c.recordTelemetry(CallTelemetry{
				Role:           resp.Role,
				Model:          resp.Model,
				ThinkingMode:   resp.ThinkingMode,
				Status:         status,
				TTFTMs:         resp.TTFTMs,
				TotalMs:        resp.TotalMs,
				TokensPerSec:   resp.TokensPerSec,
				Usage:          resp.Usage,
				AbortedReason:  resp.AbortedReason,
				StrippedParams: stripped,
			})
			return resp, nil
		}
		spent.add(resp.Usage)
		failed := ChatResponse{Role: profile.Name, Model: profile.Model, ThinkingMode: mode, Usage: spent}
		if status == http.StatusBadRequest {
			if len(req.Tools) > 0 && req.ToolFreeFallbackSource != "" && isMalformedToolArgsError(status, errBody) {
				c.recordTelemetry(CallTelemetry{
					Role:           profile.Name,
					Model:          profile.Model,
					ThinkingMode:   mode,
					Status:         status,
					StrippedParams: stripped,
					Usage:          spent,
					Error:          callErr.Error(),
				})
				return failed, callErr
			}
			badParam := detectRejectedParam(errBody, payload)
			if badParam != "" {
				c.Caps.MarkUnsupported(profile.BaseURL, profile.Model, badParam)
				stripped = append(stripped, badParam)
				if badParam == "tools" {
					c.Caps.MarkUnsupported(profile.BaseURL, profile.Model, "tool_choice")
				}
				continue
			}
		}
		var ce *callError
		if errors.As(callErr, &ce) && ce.retryable && ctx.Err() == nil && transientAttempt < maxRetries {
			delay := ce.retryAfter
			if !ce.hasRetryAfter {
				delay = time.Duration(100*(1<<min(transientAttempt, 10)))*time.Millisecond + time.Duration(rand.Intn(80))*time.Millisecond
			}
			transientAttempt++
			if err := c.wait(ctx, min(delay, maxRetryWait)); err != nil {
				return failed, err
			}
			continue
		}
		c.recordTelemetry(CallTelemetry{
			Role:           profile.Name,
			Model:          profile.Model,
			ThinkingMode:   mode,
			Status:         status,
			StrippedParams: stripped,
			Usage:          spent,
			Error:          callErr.Error(),
		})
		if ctx.Err() != nil {
			return failed, ctx.Err()
		}
		return failed, callErr
	}
	return ChatResponse{Role: profile.Name, Model: profile.Model, ThinkingMode: mode, Usage: spent},
		fmt.Errorf("exceeded HTTP retry budget for role %q", profile.Name)
}

// maxRetryWait caps both Retry-After and exponential backoff.
const maxRetryWait = 120 * time.Second

// callError is a failed attempt together with whether and when it may be retried.
type callError struct {
	err               error
	status            int
	retryable         bool
	hardQuota         bool
	malformedToolArgs bool
	retryAfter        time.Duration
	hasRetryAfter     bool
}

func (e *callError) Error() string { return e.err.Error() }
func (e *callError) Unwrap() error { return e.err }

func retryableStatus(status int) bool {
	switch status {
	case http.StatusTooManyRequests, http.StatusInternalServerError, http.StatusBadGateway,
		http.StatusServiceUnavailable, http.StatusGatewayTimeout, 529:
		return true
	}
	return false
}

// parseRetryAfter reads delta-seconds or an HTTP date, clamped to [0, maxRetryWait].
func parseRetryAfter(v string) (time.Duration, bool) {
	v = strings.TrimSpace(v)
	if secs, err := strconv.ParseInt(v, 10, 64); err == nil && secs >= 0 {
		return time.Duration(min(secs, int64(maxRetryWait/time.Second))) * time.Second, true
	}
	if at, err := http.ParseTime(v); err == nil {
		return min(max(time.Until(at), 0), maxRetryWait), true
	}
	return 0, false
}

// sameHostRedirects keeps prompts and credentials on the configured endpoint: a redirect
// to another host, or from https to http, is returned as the response instead of followed.
func sameHostRedirects(hc *http.Client) *http.Client {
	cp := *hc
	prev := cp.CheckRedirect
	cp.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		first := via[0].URL
		if !strings.EqualFold(r.URL.Host, first.Host) || (first.Scheme == "https" && r.URL.Scheme != "https") {
			return http.ErrUseLastResponse
		}
		if prev != nil {
			return prev(r, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	return &cp
}

// timerResetReader restarts the idle timer on every chunk received.
type timerResetReader struct {
	r     io.Reader
	timer *time.Timer
	d     time.Duration
}

func (t timerResetReader) Read(p []byte) (int, error) {
	n, err := t.r.Read(p)
	if n > 0 && t.timer != nil {
		t.timer.Reset(t.d)
	}
	return n, err
}

// wait blocks for d or until ctx is done.
func (c *LLMClient) wait(ctx context.Context, d time.Duration) error {
	if c.sleep != nil {
		return c.sleep(ctx, d)
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// newEndpointProbe adapts a gateway role's configuration, stripped capabilities,
// and latest call telemetry into a canonical L0 probe.Probe.
func newEndpointProbe(client *LLMClient, role string) probe.Probe {
	id := "endpoint-" + role
	return probe.NewFuncProbe(id, probe.KindEndpoint, func(_ context.Context) probe.Report {
		if client == nil {
			return probe.Report{
				ProbeID:  id,
				Kind:     probe.KindEndpoint,
				Status:   probe.StatusError,
				Coverage: probe.CoveragePartial,
				Reasons:  []string{"gateway client is nil"},
			}
		}
		profile, ok := client.Roles[role]
		if !ok {
			return probe.Report{
				ProbeID:  id,
				Kind:     probe.KindEndpoint,
				Status:   probe.StatusFail,
				Coverage: probe.CoverageComplete,
				Reasons:  []string{fmt.Sprintf("unknown LLM role %q", role)},
			}
		}
		metrics := map[string]any{
			"role":        role,
			"model":       profile.Model,
			"endpoint":    RedactURL(profile.BaseURL),
			"self_hosted": IsSelfHostedEndpoint(profile.BaseURL),
		}
		status := probe.StatusPass
		var reasons []string
		recent := client.RecentCalls(1)
		if len(recent) > 0 {
			last := recent[len(recent)-1]
			metrics["last_status"] = last.Status
			metrics["last_tokens_per_sec"] = last.TokensPerSec
			if len(last.StrippedParams) > 0 {
				metrics["stripped_params"] = last.StrippedParams
			}
			if last.Error != "" {
				status = probe.StatusWarn
				reasons = append(reasons, RedactErrorString(last.Error))
			}
		}
		return probe.Report{
			ProbeID:  id,
			Kind:     probe.KindEndpoint,
			Status:   status,
			Coverage: probe.CoverageComplete,
			Metrics:  metrics,
			Reasons:  reasons,
		}
	})
}

func (c *LLMClient) doHTTP(ctx context.Context, profile RoleProfile, base, apiKey string, body []byte, stream bool, mode ThinkingMode) (ChatResponse, int, string, error) {
	reqCtx := ctx
	var cancel context.CancelFunc
	if profile.Timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, profile.Timeout)
	} else if !stream {
		reqCtx, cancel = context.WithTimeout(ctx, 180*time.Second)
	} else {
		reqCtx, cancel = context.WithCancel(ctx)
	}
	defer cancel()

	chunkTimeout := profile.ChunkTimeout
	if chunkTimeout <= 0 {
		chunkTimeout = 120 * time.Second
	}
	// The idle timer applies to streamed calls only; non-stream calls are bounded by Timeout.
	var idleTimer *time.Timer
	var idled atomic.Bool
	if stream {
		idleTimer = time.AfterFunc(chunkTimeout, func() { idled.Store(true); cancel() })
		defer idleTimer.Stop()
	}
	transportErr := func(err error) error {
		safeErr := RedactTransportError(err)
		if idled.Load() {
			// %v, not %w: an idle timeout must not look like a caller cancellation.
			safeErr = fmt.Errorf("LLM stream idle for %s: %v", chunkTimeout, safeErr)
		}
		return &callError{err: safeErr, retryable: true}
	}

	endpoint := base + "/chat/completions"
	if u, perr := url.Parse(base); perr == nil && u.Scheme != "" && u.Host != "" {
		u.Path = singleJoiningSlash(u.Path, "/chat/completions")
		endpoint = u.String()
	}
	hreq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return ChatResponse{}, 0, "", RedactTransportError(err)
	}
	hreq.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		hreq.Header.Set("Authorization", "Bearer "+apiKey)
	}
	if stream {
		hreq.Header.Set("Accept", "text/event-stream")
	}
	if profile.SessionHeader != "" && profile.StickySessionID != "" {
		hreq.Header.Set(profile.SessionHeader, profile.StickySessionID)
	}
	for k, v := range profile.ExtraHeaders {
		hreq.Header.Set(k, v)
	}

	hc := c.HTTPClient
	if hc == nil {
		hc = http.DefaultClient
	}
	start := time.Now()
	hresp, err := sameHostRedirects(hc).Do(hreq)
	if err != nil {
		return ChatResponse{}, 0, "", transportErr(err)
	}
	defer hresp.Body.Close()

	if hresp.StatusCode >= 300 {
		rawErr, _ := io.ReadAll(io.LimitReader(hresp.Body, 4096))
		errText := strings.TrimSpace(string(rawErr))
		hardQuota := isHardQuotaExhausted(hresp.StatusCode, errText)
		retryable := retryableStatus(hresp.StatusCode) && !hardQuota
		msg := fmt.Sprintf("LLM gateway HTTP %d: %s", hresp.StatusCode, clipErr(errText, 240))
		if hardQuota {
			msg = fmt.Sprintf("LLM gateway HTTP %d (hard_quota_exhausted): %s", hresp.StatusCode, clipErr(errText, 240))
		}
		ce := &callError{
			err:               errors.New(msg),
			status:            hresp.StatusCode,
			retryable:         retryable,
			hardQuota:         hardQuota,
			malformedToolArgs: isMalformedToolArgsError(hresp.StatusCode, errText),
		}
		if retryable && (hresp.StatusCode == http.StatusTooManyRequests || hresp.StatusCode == http.StatusServiceUnavailable) {
			ce.retryAfter, ce.hasRetryAfter = parseRetryAfter(hresp.Header.Get("Retry-After"))
		}
		return ChatResponse{}, hresp.StatusCode, errText, ce
	}

	out := ChatResponse{
		Role:         profile.Name,
		Model:        profile.Model,
		ThinkingMode: mode,
	}
	ct := strings.ToLower(hresp.Header.Get("Content-Type"))
	if stream && strings.Contains(ct, "text/event-stream") {
		var cBuf, rBuf strings.Builder
		tcMap := make(map[int]*ToolCall)
		buf := make([]byte, 0, 64*1024)
		tmp := make([]byte, 8192)
		repWin := profile.RepetitionWindow
		if repWin <= 0 {
			repWin = 80
		}

		var sawDone bool
		var streamErr string
		processLine := func(line string) bool {
			line = strings.TrimSpace(line)
			if !strings.HasPrefix(line, "data:") {
				return false
			}
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if data == "" || data == "[DONE]" {
				sawDone = sawDone || data == "[DONE]"
				return data == "[DONE]"
			}
			var chunk struct {
				Error   json.RawMessage `json:"error"`
				Choices []struct {
					FinishReason string `json:"finish_reason"`
					Delta        struct {
						Content          string `json:"content"`
						ReasoningContent string `json:"reasoning_content"`
						ToolCalls        []struct {
							Index    int    `json:"index"`
							ID       string `json:"id"`
							Type     string `json:"type"`
							Function struct {
								Name      string `json:"name"`
								Arguments string `json:"arguments"`
							} `json:"function"`
						} `json:"tool_calls"`
					} `json:"delta"`
				} `json:"choices"`
				Usage struct {
					PromptTokens        int `json:"prompt_tokens"`
					CompletionTokens    int `json:"completion_tokens"`
					CachedTokens        int `json:"cached_tokens"`
					PromptTokensDetails struct {
						CachedTokens int `json:"cached_tokens"`
					} `json:"prompt_tokens_details"`
					CompletionTokensDetails struct {
						ReasoningTokens int `json:"reasoning_tokens"`
					} `json:"completion_tokens_details"`
				} `json:"usage"`
			}
			if jerr := json.Unmarshal([]byte(data), &chunk); jerr != nil {
				return false
			}
			if hasJSONError(chunk.Error) {
				streamErr = clipErr(string(chunk.Error), 240)
				return true
			}
			if chunk.Usage.PromptTokens > 0 {
				out.Usage.PromptTokens = chunk.Usage.PromptTokens
			}
			if chunk.Usage.CompletionTokens > 0 {
				out.Usage.CompletionTokens = chunk.Usage.CompletionTokens
			}
			if chunk.Usage.CachedTokens > 0 {
				out.Usage.CachedTokens = chunk.Usage.CachedTokens
			} else if chunk.Usage.PromptTokensDetails.CachedTokens > 0 {
				out.Usage.CachedTokens = chunk.Usage.PromptTokensDetails.CachedTokens
			}
			if chunk.Usage.CompletionTokensDetails.ReasoningTokens > 0 {
				out.Usage.ReasoningTokens = chunk.Usage.CompletionTokensDetails.ReasoningTokens
			}
			for _, ch := range chunk.Choices {
				if ch.FinishReason != "" {
					out.FinishReason = ch.FinishReason
				}
				if (ch.Delta.Content != "" || ch.Delta.ReasoningContent != "" || len(ch.Delta.ToolCalls) > 0) && out.TTFTMs == 0 {
					out.TTFTMs = time.Since(start).Milliseconds()
				}
				if ch.Delta.Content != "" {
					cBuf.WriteString(ch.Delta.Content)
				}
				if ch.Delta.ReasoningContent != "" {
					rBuf.WriteString(ch.Delta.ReasoningContent)
				}
				for _, tc := range ch.Delta.ToolCalls {
					ent := tcMap[tc.Index]
					if ent == nil {
						ent = &ToolCall{Type: "function"}
						tcMap[tc.Index] = ent
					}
					if tc.ID != "" {
						ent.ID = tc.ID
					}
					if tc.Type != "" {
						ent.Type = tc.Type
					}
					if tc.Function.Name != "" {
						ent.Function.Name += tc.Function.Name
					}
					if tc.Function.Arguments != "" {
						ent.Function.Arguments += tc.Function.Arguments
					}
				}
			}
			return false
		}

		var readErr error
		done := false
		for !done {
			n, rerr := hresp.Body.Read(tmp)
			if n > 0 {
				idleTimer.Reset(chunkTimeout)
				buf = append(buf, tmp[:n]...)
				for {
					idx := bytes.IndexByte(buf, '\n')
					if idx < 0 {
						break
					}
					line := string(buf[:idx])
					buf = buf[idx+1:]
					if processLine(line) {
						done = true
						break
					}
				}
				// Reasoning watchdog: char cap + sliding repetition loop detector.
				if profile.ThinkingCharCap > 0 && rBuf.Len() > profile.ThinkingCharCap {
					out.AbortedReason = "thinking_cap"
					cancel()
					break
				}
				if rBuf.Len() >= 256 && detectRepetition(rBuf.String(), repWin) {
					out.AbortedReason = "repetition_loop"
					cancel()
					break
				}
			}
			if rerr != nil {
				if rerr == io.EOF && len(buf) > 0 {
					processLine(string(buf))
				}
				if rerr != io.EOF {
					readErr = rerr
				}
				break
			}
		}
		// A deliberate abort keeps its partial output; anything else must have been completed
		// by [DONE] or a finish_reason (compatible servers may send only one of them).
		if out.AbortedReason == "" && (streamErr != "" || (!sawDone && out.FinishReason == "")) {
			spent := ChatResponse{Usage: out.Usage}
			if ctx.Err() != nil {
				return spent, hresp.StatusCode, "", ctx.Err()
			}
			var cause error
			switch {
			case streamErr != "":
				cause = fmt.Errorf("LLM stream error event: %s", streamErr)
			case readErr != nil:
				cause = fmt.Errorf("LLM stream ended before completion: %w", readErr)
			default:
				cause = errors.New("LLM stream ended before completion: connection closed without [DONE] or finish_reason")
			}
			return spent, hresp.StatusCode, "", transportErr(cause)
		}
		out.Content = cBuf.String()
		out.Reasoning = rBuf.String()
		if len(tcMap) > 0 {
			maxIdx := 0
			for k := range tcMap {
				if k > maxIdx {
					maxIdx = k
				}
			}
			for i := 0; i <= maxIdx; i++ {
				if ent, ok := tcMap[i]; ok {
					out.ToolCalls = append(out.ToolCalls, *ent)
				}
			}
		}
	} else {
		raw, rerr := io.ReadAll(timerResetReader{hresp.Body, idleTimer, chunkTimeout})
		if rerr != nil {
			if ctx.Err() != nil {
				return ChatResponse{}, hresp.StatusCode, "", ctx.Err()
			}
			return ChatResponse{}, hresp.StatusCode, "", transportErr(rerr)
		}
		var parsed struct {
			Error   json.RawMessage `json:"error"`
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Message      struct {
					Content          string     `json:"content"`
					ReasoningContent string     `json:"reasoning_content"`
					ToolCalls        []ToolCall `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
			Usage struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				CachedTokens        int `json:"cached_tokens"`
				PromptTokensDetails struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
				CompletionTokensDetails struct {
					ReasoningTokens int `json:"reasoning_tokens"`
				} `json:"completion_tokens_details"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil {
			return ChatResponse{}, hresp.StatusCode, "", fmt.Errorf("invalid LLM gateway JSON: %w", err)
		}
		if len(parsed.Choices) == 0 && hasJSONError(parsed.Error) {
			return ChatResponse{}, hresp.StatusCode, "", &callError{
				err:       fmt.Errorf("LLM gateway error: %s", clipErr(string(parsed.Error), 240)),
				retryable: true,
			}
		}
		out.TTFTMs = time.Since(start).Milliseconds()
		out.Usage.PromptTokens = parsed.Usage.PromptTokens
		out.Usage.CompletionTokens = parsed.Usage.CompletionTokens
		if parsed.Usage.CachedTokens > 0 {
			out.Usage.CachedTokens = parsed.Usage.CachedTokens
		} else {
			out.Usage.CachedTokens = parsed.Usage.PromptTokensDetails.CachedTokens
		}
		out.Usage.ReasoningTokens = parsed.Usage.CompletionTokensDetails.ReasoningTokens
		if len(parsed.Choices) > 0 {
			ch := parsed.Choices[0]
			out.FinishReason = ch.FinishReason
			out.Content = ch.Message.Content
			out.Reasoning = ch.Message.ReasoningContent
			out.ToolCalls = ch.Message.ToolCalls
		}
	}

	out.TotalMs = time.Since(start).Milliseconds()
	comp := out.Usage.CompletionTokens
	if comp == 0 {
		comp = (len(out.Content) + len(out.Reasoning) + 3) / 4
	}
	if out.TotalMs > 0 && comp > 0 {
		out.TokensPerSec = math.Round((float64(comp)/(float64(out.TotalMs)/1000.0))*100) / 100
	}
	return out, hresp.StatusCode, "", nil
}

func hasJSONError(raw json.RawMessage) bool {
	s := string(raw)
	return s != "" && s != "null" && s != `""`
}

// detectRepetition returns true when a >=32-byte substring repeats >=4 times inside
// the trailing 512 bytes of s (catching runaway reasoning loops).
func detectRepetition(s string, minWindow int) bool {
	if len(s) > 512 {
		s = s[len(s)-512:]
	}
	if minWindow < 32 {
		minWindow = 32
	}
	if len(s) < minWindow*4 {
		return false
	}
	// Sample candidate chunks from the tail.
	tail := s[len(s)-minWindow:]
	if strings.Count(s, tail) >= 4 {
		return true
	}
	if len(s) >= 64 {
		chunk := s[len(s)-48 : len(s)-16]
		if strings.Count(s, chunk) >= 4 {
			return true
		}
	}
	return false
}

func clipErr(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
