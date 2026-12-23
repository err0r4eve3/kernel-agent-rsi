// Package orchestrate implements the L3 bounded lint-tool micro-loop and
// deterministic dual-model / dual-intensity state machine on top of L1 tools
// and L2 unified LLM gateway.
//
// Lower-triangular rule: internal/orchestrate may only import stdlib, L0
// (verify, patch, codeslice), L1 (tools), and L2 (gateway). Never import
// search, relay, mcp, or cmd.
package orchestrate

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	DefaultMaxToolTurns   = 8
	MaxAllowedToolTurns   = 16
	DefaultMaxSourceBytes = 32000
)

// CanonicalSourceHash normalizes source code by stripping C/C++ comments (preserving
// string/char literals), trimming/collapsing whitespace, and dropping blank lines,
// returning its SHA-256 hex digest. Detects comment-only edits and repair-reverts.
func CanonicalSourceHash(src string) string {
	var b strings.Builder
	n := len(src)
	for i := 0; i < n; i++ {
		c := src[i]
		if c == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\n' {
				i++
			}
			b.WriteByte('\n')
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			i++
			b.WriteByte(' ')
			continue
		}
		if c == '"' || c == '\'' {
			q := c
			b.WriteByte(c)
			i++
			for i < n {
				ch := src[i]
				b.WriteByte(ch)
				if ch == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
				} else if ch == q {
					break
				}
				i++
			}
			continue
		}
		b.WriteByte(c)
	}
	var norm []string
	for _, line := range strings.Split(b.String(), "\n") {
		f := strings.Join(strings.Fields(line), " ")
		if f != "" {
			norm = append(norm, f)
		}
	}
	sum := sha256.Sum256([]byte(strings.Join(norm, "\n")))
	return hex.EncodeToString(sum[:])
}

var (
	thinkTagRe      = regexp.MustCompile(`(?s)<think>.*?</think>`)
	fencedJSONRe    = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")
	trailingCommaRe = regexp.MustCompile(`,(\s*[}\]])`)
	headerLineRe    = regexp.MustCompile(`(?i)^\s*(hypothesis|family)\s*[:：]\s*(.+)$`)
)

// ParseBareProposal accepts either:
//  1. Lightweight metadata header (`family:`, `hypothesis:`) + bare SEARCH/REPLACE blocks, OR
//  2. Last-to-first balanced JSON proposal (`{hypothesis, family, edits, param_overrides}`).
func ParseBareProposal(raw string) (hypothesis, family string, edits []patch.EditOp, overrides map[string]string, ok bool) {
	clean := strings.TrimSpace(thinkTagRe.ReplaceAllString(raw, ""))
	if clean == "" {
		return "", "", nil, nil, false
	}
	// Prefer bare SEARCH/REPLACE blocks to avoid JSON escaping failures on C++/CUDA code.
	if ops, err := patch.ParseSearchReplaceBlocks(clean); err == nil && len(ops) > 0 {
		for _, ln := range strings.Split(clean, "\n") {
			if strings.HasPrefix(strings.TrimSpace(ln), "<<<<<<<") {
				break
			}
			if m := headerLineRe.FindStringSubmatch(ln); len(m) == 3 {
				switch strings.ToLower(m[1]) {
				case "hypothesis":
					hypothesis = strings.TrimSpace(m[2])
				case "family":
					family = strings.TrimSpace(m[2])
				}
			}
		}
		return hypothesis, family, ops, nil, true
	}

	// Fallback: scan fenced and balanced JSON objects from last to first.
	var cands []string
	for _, m := range fencedJSONRe.FindAllStringSubmatch(clean, -1) {
		if len(m) > 1 && strings.TrimSpace(m[1]) != "" {
			cands = append(cands, m[1])
		}
	}
	cands = append(cands, extractBalancedJSON(clean)...)
	for i := len(cands) - 1; i >= 0; i-- {
		repaired := trailingCommaRe.ReplaceAllString(cands[i], "$1")
		var parsed struct {
			Hypothesis     string            `json:"hypothesis"`
			Family         string            `json:"family"`
			Edits          []patch.EditOp    `json:"edits"`
			ParamOverrides map[string]string `json:"param_overrides"`
		}
		if err := json.Unmarshal([]byte(repaired), &parsed); err != nil {
			continue
		}
		if len(parsed.Edits) > 0 || len(parsed.ParamOverrides) > 0 {
			return parsed.Hypothesis, parsed.Family, parsed.Edits, parsed.ParamOverrides, true
		}
	}
	return "", "", nil, nil, false
}

func extractBalancedJSON(s string) []string {
	var cands []string
	inStr, esc := false, false
	depth, start := 0, -1
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr {
			if esc {
				esc = false
			} else if c == '\\' {
				esc = true
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if c == '"' {
			inStr = true
		} else if c == '{' {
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

// LoopConfig wires the L2 gateway client and L1 deterministic tools into the bounded proposal loop.
type LoopConfig struct {
	Client          *gateway.LLMClient
	Registry        *tools.Registry
	Verifier        *verify.Client
	KB              *kb.Store
	Memory          *memory.Store
	Policy          *verify.PreflightPolicy
	ArchSpec        *verify.ArchSpec
	EvolvedRules    []harness.VerifierRule
	QuickEvalFn       func(ctx context.Context, source string, cases []int) (any, error)
	ProfileKernelFn   func(ctx context.Context, source string, cases []int, backend string) (any, error)
	AllowWholeFile    bool
	MaxEdits          int
	MaxReplaceBytes   int
	ProtectedPatterns []string
	MaxToolTurns      int  // default DefaultMaxToolTurns, capped at MaxAllowedToolTurns
	PreferTools     bool // use native OpenAI tools when backend supports them
}

// LoopRequest defines one bounded synthesis/repair micro-loop invocation.
type LoopRequest struct {
	Role           string
	SystemPrompt   string
	UserPrompt     string
	ParentSource   string
	BrokenSource   string
	FilePath       string
	FocusSymbol    string
	MaxSourceBytes int
	SeenHashes     map[string]bool
	MaxTokens      int
}

// LoopResult captures the verified candidate patch and full loop telemetry.
type LoopResult struct {
	OK             bool                   `json:"ok"`
	RoleUsed       string                 `json:"role_used"`
	ModelUsed      string                 `json:"model_used"`
	ThinkingMode   gateway.ThinkingMode   `json:"thinking_mode"`
	PatchedSource  string                 `json:"-"`
	CanonicalHash  string                 `json:"canonical_hash,omitempty"`
	Hypothesis     string                 `json:"hypothesis,omitempty"`
	Family         string                 `json:"family,omitempty"`
	Edits          []patch.EditOp         `json:"edits,omitempty"`
	ParamOverrides map[string]string      `json:"param_overrides,omitempty"`
	TurnsUsed      int                    `json:"turns_used"`
	ToolCallsUsed  int                    `json:"tool_calls_used"`
	LintResult     tools.LintPatchResult  `json:"lint_result"`
	IsNoopRevert   bool                   `json:"is_noop_revert,omitempty"`
	Calls          []gateway.ChatResponse `json:"calls,omitempty"`
	FailureReason  string                 `json:"failure_reason,omitempty"`
}

// RunProposalLoop runs a bounded proposal micro-loop backed by L1 tools.
// In static-only mode it returns on the first passing lint_and_check_patch call.
// When QuickEvalFn is wired, the agent may iterate lint -> quick_eval -> profile_kernel -> refine -> submit_candidate.
func RunProposalLoop(ctx context.Context, cfg LoopConfig, req LoopRequest) (LoopResult, error) {
	if cfg.Client == nil {
		return LoopResult{}, fmt.Errorf("LoopConfig.Client is required")
	}
	maxTurns := cfg.MaxToolTurns
	if maxTurns <= 0 {
		maxTurns = DefaultMaxToolTurns
	}
	if maxTurns > MaxAllowedToolTurns {
		maxTurns = MaxAllowedToolTurns
	}
	maxSrc := req.MaxSourceBytes
	if maxSrc <= 0 {
		maxSrc = DefaultMaxSourceBytes
	}
	filePath := req.FilePath
	if filePath == "" {
		filePath = "kernel.cu"
	}

	// Build focused source view via L0 codeslice when source exceeds budget.
	srcView := req.ParentSource
	sliced := false
	if req.FocusSymbol != "" && len(req.ParentSource) > maxSrc {
		if g, err := codeslice.BuildFromSources(".", map[string]string{filePath: req.ParentSource}); err == nil {
			sl := g.Slice(codeslice.SliceOptions{Symbol: req.FocusSymbol, MaxBytes: maxSrc})
			if sl.Markdown != "" {
				srcView = sl.Markdown
				sliced = true
			}
		}
	}

	interactiveGPU := cfg.QuickEvalFn != nil
	parentHash := CanonicalSourceHash(req.ParentSource)
	allowWhole := cfg.AllowWholeFile
	maxEdits := cfg.MaxEdits
	maxReplace := cfg.MaxReplaceBytes
	if interactiveGPU {
		allowWhole = true
		if maxEdits < 32 {
			maxEdits = 32
		}
		if maxReplace < 65536 {
			maxReplace = 65536
		}
	}
	currentDraft := ""
	bestEvalDraft := ""
	bestEvalSpeedup := -1.0
	submitted := false
	submitHyp, submitFam := "", ""

	tracker := &tools.SessionTracker{}
	reg := cfg.Registry
	if reg == nil {
		wrappedEval := cfg.QuickEvalFn
		if cfg.QuickEvalFn != nil {
			origEval := cfg.QuickEvalFn
			wrappedEval = func(ectx context.Context, src string, cases []int) (any, error) {
				out, err := origEval(ectx, src, cases)
				if err == nil && CanonicalSourceHash(src) != parentHash {
					if m, ok := out.(map[string]any); ok {
						if passed, _ := m["passed"].(bool); passed {
							sp, _ := m["geomean_speedup"].(float64)
							if bestEvalDraft == "" || sp > bestEvalSpeedup {
								bestEvalDraft = src
								bestEvalSpeedup = sp
							}
						}
					}
				}
				return out, err
			}
		}
		reg = tools.NewBuiltinRegistry(tools.BuiltinConfig{
			Verifier:          cfg.Verifier,
			KB:                cfg.KB,
			Memory:            cfg.Memory,
			Policy:            cfg.Policy,
			ArchSpec:          cfg.ArchSpec,
			EvolvedRules:      cfg.EvolvedRules,
			AllowWholeFile:    allowWhole,
			MaxEdits:          maxEdits,
			MaxReplaceBytes:   maxReplace,
			ProtectedPatterns: cfg.ProtectedPatterns,
			QuickEvalFn:       wrappedEval,
			ProfileKernelFn:   cfg.ProfileKernelFn,
			OnSubmit: func(hyp, fam string) {
				submitted = true
				submitHyp = hyp
				submitFam = fam
			},
			SourceProvider: func() tools.SourceSnapshot {
				active := req.ParentSource
				if currentDraft != "" {
					active = currentDraft
				}
				return tools.SourceSnapshot{
					ParentSource: active,
					BrokenSource: req.BrokenSource,
					FilePath:     filePath,
				}
			},
			OnPatchChecked: tracker.Record,
		})
	}

	sysPrompt := req.SystemPrompt
	if sysPrompt == "" {
		sysPrompt = "You are a GPU kernel engineer. Make minimal single-variable edits inside editable regions and never modify KARSI-PROTECTED regions."
	}
	userPrompt := req.UserPrompt
	if userPrompt == "" {
		userPrompt = fmt.Sprintf("Propose a minimal fix against the source below.\n\n```cuda\n%s\n```", srcView)
	}
	if cfg.PreferTools {
		if interactiveGPU {
			userPrompt += "\n\nUse the provided tools iteratively. Treat any suggested family/focus cases as optional hints: you may choose any better optimization direction, optimize for overall geomean speedup across all shapes, and either patch incrementally or rewrite the full kernel via `candidate_source` in `lint_and_check_patch`. Verify with `quick_eval` (lint and protected-region checks run automatically), inspect bottlenecks with `profile_kernel`, consult `kb_search`, and call `submit_candidate` when done."
		} else {
			userPrompt += "\n\nUse the `lint_and_check_patch` tool to validate your edits. If tools are unavailable, emit:\nfamily: <name>\nhypothesis: <short>\n<<<<<<< SEARCH\n<exact>\n=======\n<replacement>\n>>>>>>> REPLACE"
		}
	}

	msgs := []gateway.Message{
		{Role: "system", Content: sysPrompt},
		{Role: "user", Content: userPrompt},
	}

	var toolSpecs []map[string]any
	if cfg.PreferTools {
		if interactiveGPU {
			names := []string{"lint_and_check_patch", "read_hashlines", "quick_eval", "submit_candidate"}
			if cfg.ProfileKernelFn != nil {
				names = append(names, "profile_kernel")
			}
			if cfg.KB != nil {
				names = append(names, "kb_search")
			}
			if cfg.Memory != nil {
				names = append(names, "closed_index")
			}
			if sliced {
				names = append(names, "code_slice")
			}
			toolSpecs = reg.OpenAITools(names...)
		} else if sliced {
			toolSpecs = reg.OpenAITools("lint_and_check_patch", "code_slice")
		} else {
			toolSpecs = reg.OpenAITools("lint_and_check_patch")
		}
	}

	res := LoopResult{RoleUsed: req.Role}

	finalizeDraft := func(src string) LoopResult {
		h := CanonicalSourceHash(src)
		res.PatchedSource = src
		res.CanonicalHash = h
		if h == parentHash || (req.SeenHashes != nil && req.SeenHashes[h]) {
			res.IsNoopRevert = true
			res.FailureReason = "patch reverts to already-seen canonical source"
			return res
		}
		res.OK = true
		return res
	}

	for turn := 1; turn <= maxTurns; turn++ {
		res.TurnsUsed = turn
		chatReq := gateway.ChatRequest{
			Role:      req.Role,
			Messages:  msgs,
			MaxTokens: req.MaxTokens,
		}
		if len(toolSpecs) > 0 {
			chatReq.Tools = toolSpecs
			chatReq.ToolChoice = "auto"
		}
		resp, err := cfg.Client.Chat(ctx, chatReq)
		if err != nil {
			res.FailureReason = err.Error()
			return res, err
		}
		res.Calls = append(res.Calls, resp)
		res.ModelUsed = resp.Model
		res.ThinkingMode = resp.ThinkingMode

		// Path A: native tool_calls.
		if len(resp.ToolCalls) > 0 {
			msgs = append(msgs, gateway.Message{
				Role:             "assistant",
				Content:          resp.Content,
				ReasoningContent: resp.Reasoning,
				ToolCalls:        resp.ToolCalls,
			})
			for _, tc := range resp.ToolCalls {
				res.ToolCallsUsed++
				var args struct {
					Hypothesis      string            `json:"hypothesis"`
					Family          string            `json:"family"`
					CandidateSource string            `json:"candidate_source"`
					Edits           []patch.EditOp    `json:"edits"`
					ParamOverrides  map[string]string `json:"param_overrides"`
				}
				_ = json.Unmarshal([]byte(tc.Function.Arguments), &args)
				tr := reg.Dispatch(ctx, tc.Function.Name, json.RawMessage(tc.Function.Arguments))
				if tc.Function.Name == "lint_and_check_patch" {
					// If caller supplied a custom registry without tracker hook, run LintAndCheckPatch once to recover PatchedSource.
					calls, _, last, edits, ovr := tracker.Snapshot()
					if calls == 0 && (len(args.Edits) > 0 || strings.TrimSpace(args.CandidateSource) != "") {
						active := req.ParentSource
						if currentDraft != "" {
							active = currentDraft
						}
						last = tools.LintAndCheckPatch(cfg.Verifier, tools.LintPatchRequest{
							ParentSource:      active,
							BrokenSource:      req.BrokenSource,
							FilePath:          filePath,
							CandidateSource:   args.CandidateSource,
							Edits:             args.Edits,
							ParamOverrides:    args.ParamOverrides,
							AllowWholeFile:    allowWhole,
							MaxEdits:          maxEdits,
							MaxReplaceBytes:   maxReplace,
							ProtectedPatterns: cfg.ProtectedPatterns,
							Policy:            cfg.Policy,
							ArchSpec:          cfg.ArchSpec,
							EvolvedRules:      cfg.EvolvedRules,
						})
						edits = args.Edits
						ovr = args.ParamOverrides
					}
					res.LintResult = last
					if args.Hypothesis != "" {
						res.Hypothesis = args.Hypothesis
					}
					if args.Family != "" {
						res.Family = args.Family
					}
					res.Edits = edits
					res.ParamOverrides = ovr
					if last.OK {
						if interactiveGPU {
							currentDraft = last.PatchedSource
						} else {
							return finalizeDraft(last.PatchedSource), nil
						}
					}
				}
				if tc.Function.Name == "submit_candidate" && submitted {
					if submitHyp != "" {
						res.Hypothesis = submitHyp
					}
					if submitFam != "" {
						res.Family = submitFam
					}
					if bestEvalDraft != "" {
						return finalizeDraft(bestEvalDraft), nil
					}
					if currentDraft != "" {
						return finalizeDraft(currentDraft), nil
					}
				}
				msgs = append(msgs, gateway.Message{
					Role:       "tool",
					ToolCallID: tc.ID,
					Content:    tr.RawJSON,
				})
			}
			continue
		}

		// Path B: bare SEARCH/REPLACE or JSON text fallback.
		hyp, fam, edits, ovr, parsed := ParseBareProposal(resp.Content)
		if !parsed {
			if interactiveGPU && (bestEvalDraft != "" || currentDraft != "") {
				chosen := bestEvalDraft
				if chosen == "" {
					chosen = currentDraft
				}
				return finalizeDraft(chosen), nil
			}
			msgs = append(msgs,
				gateway.Message{Role: "assistant", Content: resp.Content},
				gateway.Message{Role: "user", Content: "Could not parse edits. Call `lint_and_check_patch` or emit a bare `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` block."},
			)
			res.FailureReason = "unparseable proposal output"
			continue
		}
		active := req.ParentSource
		if currentDraft != "" {
			active = currentDraft
		}
		lr := tools.LintAndCheckPatch(cfg.Verifier, tools.LintPatchRequest{
			ParentSource:   active,
			BrokenSource:   req.BrokenSource,
			FilePath:       filePath,
			Edits:          edits,
			ParamOverrides: ovr,
			Policy:         cfg.Policy,
			ArchSpec:       cfg.ArchSpec,
			EvolvedRules:   cfg.EvolvedRules,
		})
		res.LintResult = lr
		res.Hypothesis = hyp
		res.Family = fam
		res.Edits = edits
		res.ParamOverrides = ovr
		if lr.OK {
			if interactiveGPU {
				currentDraft = lr.PatchedSource
				msgs = append(msgs,
					gateway.Message{Role: "assistant", Content: resp.Content},
					gateway.Message{Role: "user", Content: "Edits passed lint. Now call `quick_eval` to benchmark or `submit_candidate` to finish."},
				)
				continue
			}
			return finalizeDraft(lr.PatchedSource), nil
		}
		summaryBytes, _ := json.Marshal(lr.ToolSummary())
		msgs = append(msgs,
			gateway.Message{Role: "assistant", Content: resp.Content},
			gateway.Message{Role: "user", Content: "Patch failed static verification:\n" + string(summaryBytes) + "\nFix the exact errors and resubmit minimal edits."},
		)
		res.FailureReason = "lint_and_check_patch failed"
	}
	if interactiveGPU && (bestEvalDraft != "" || currentDraft != "") {
		chosen := bestEvalDraft
		if chosen == "" {
			chosen = currentDraft
		}
		return finalizeDraft(chosen), nil
	}
	if res.FailureReason == "" {
		res.FailureReason = fmt.Sprintf("exhausted %d tool turns without passing lint", maxTurns)
	}
	return res, nil
}
