package search

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// ChatMessage is a single OpenAI-compatible role/content message in an append-only prefix session.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// PrefixSession maintains a strictly append-only conversation history anchored on an
// immutable [system, baseline_source] prefix so KV-cache-enabled inference servers
// (vLLM/SGLang APC, DeepSeek/OpenCode Go) hit >= 97% on every warm turn (t >= 1).
type PrefixSession struct {
	mu       sync.Mutex
	base     []ChatMessage // [system, baseline_source], NEVER mutated
	history  []ChatMessage // append-only pairs of (user_delta, compact_assistant)
	maxTurns int
}

// NewPrefixSession creates a new append-only session anchored on the immutable system prompt
// and focused baseline root source.
func NewPrefixSession(systemPrompt, baselineSource string, maxSourceBytes, maxTurns int) *PrefixSession {
	if maxTurns <= 0 {
		maxTurns = 24
	}
	focused := patch.FormatFocusedSource(baselineSource, maxSourceBytes, nil)
	baseUser := "## Baseline Source (root, immutable)\n```\n" + focused + "\n```"
	return &PrefixSession{
		base: []ChatMessage{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: baseUser},
		},
		maxTurns: maxTurns,
	}
}

// SnapshotForTurn returns an immutable copy of base + history + {user: deltaUser}.
func (s *PrefixSession) SnapshotForTurn(deltaUser string) []ChatMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]ChatMessage, 0, len(s.base)+len(s.history)+1)
	out = append(out, s.base...)
	out = append(out, s.history...)
	out = append(out, ChatMessage{Role: "user", Content: deltaUser})
	return out
}

// CommitTurn appends one completed (user_delta, compact_assistant) pair to history.
// When history reaches maxTurns, it drops the oldest pair to bound context length.
func (s *PrefixSession) CommitTurn(deltaUser, compactAssistant string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if strings.TrimSpace(deltaUser) == "" && strings.TrimSpace(compactAssistant) == "" {
		return
	}
	s.history = append(s.history,
		ChatMessage{Role: "user", Content: deltaUser},
		ChatMessage{Role: "assistant", Content: compactAssistant},
	)
	for s.maxTurns > 0 && len(s.history)/2 > s.maxTurns {
		s.history = append([]ChatMessage(nil), s.history[2:]...)
	}
}

// TurnCount returns the number of committed turns currently in history.
func (s *PrefixSession) TurnCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.history) / 2
}

// CompactAssistantJSON strips thinking, token stats, and whitespace into a minimal single-line JSON.
func CompactAssistantJSON(prop ProposalResponse) string {
	type compactEdit struct {
		Search  string `json:"search"`
		Replace string `json:"replace"`
	}
	type compactProp struct {
		Hypothesis     string            `json:"hypothesis,omitempty"`
		Family         string            `json:"family,omitempty"`
		TargetCases    []int             `json:"target_cases,omitempty"`
		Edits          []compactEdit     `json:"edits,omitempty"`
		ParamOverrides map[string]string `json:"param_overrides,omitempty"`
		HasTuneSpace   bool              `json:"has_tune_space,omitempty"`
		BatchCount     int               `json:"batch_count,omitempty"`
	}
	cp := compactProp{
		Hypothesis:     trimMax(prop.Hypothesis, 80),
		Family:         prop.Family,
		TargetCases:    prop.TargetCases,
		ParamOverrides: prop.ParamOverrides,
		HasTuneSpace:   prop.TuneSpace != nil && len(prop.TuneSpace.Params) > 0,
		BatchCount:     len(prop.Batch),
	}
	if len(prop.Edits) > 0 && len(prop.Edits) <= 4 {
		for _, e := range prop.Edits {
			cp.Edits = append(cp.Edits, compactEdit{
				Search:  trimMax(e.Search, 120),
				Replace: trimMax(e.Replace, 120),
			})
		}
	}
	b, err := json.Marshal(cp)
	if err != nil {
		return `{"ok":true}`
	}
	return string(b)
}

// CompactPlanJSON strips thinking, token stats, and whitespace from an ExecutionPlan.
func CompactPlanJSON(plan ExecutionPlan) string {
	type compactStep struct {
		StepID  string `json:"step_id"`
		Family  string `json:"family,omitempty"`
		ZeroLLM bool   `json:"zero_llm,omitempty"`
		Hint    string `json:"hint,omitempty"`
	}
	type compactPlan struct {
		Goal       string        `json:"goal,omitempty"`
		Bottleneck string        `json:"bottleneck,omitempty"`
		Steps      []compactStep `json:"steps"`
	}
	cp := compactPlan{
		Goal:       trimMax(plan.Goal, 80),
		Bottleneck: trimMax(plan.Bottleneck, 60),
	}
	for _, st := range plan.Steps {
		cp.Steps = append(cp.Steps, compactStep{
			StepID:  st.StepID,
			Family:  st.Family,
			ZeroLLM: st.ZeroLLM,
			Hint:    trimMax(st.Hypothesis, 60),
		})
	}
	b, err := json.Marshal(cp)
	if err != nil {
		return `{"steps":[]}`
	}
	return string(b)
}

// DeltaInput carries the minimal per-turn state update appended to a PrefixSession.
type DeltaInput struct {
	Iteration           int
	ParentID            string
	Family              string
	TargetCases         []int
	LastOutcome         string
	GuardrailLine       string
	PlanStepInstruction string
	ReplanReason        string
	PlanHorizon         int
	IsPlanTurn          bool
	RepairAttempt       int
	ErrorWindow         string
	DiagnosticTrace     string
}

// FormatCompactDelta builds an ultra-terse per-turn user message (<~60 tokens for normal turns)
// while preserving the literal "## Repair Diagnostic" header on repair turns.
func FormatCompactDelta(in DeltaInput) string {
	var sb strings.Builder
	if in.IsPlanTurn {
		h := in.PlanHorizon
		if h <= 0 {
			h = 3
		}
		sb.WriteString(fmt.Sprintf("Plan it%02d (parent=%s, horizon=%d)", in.Iteration, in.ParentID, h))
		if in.ReplanReason != "" {
			sb.WriteString(" | reason: " + trimMax(in.ReplanReason, 100))
		}
		if in.LastOutcome != "" {
			sb.WriteString("\nLast: " + trimMax(in.LastOutcome, 220))
		}
		if in.GuardrailLine != "" {
			sb.WriteString("\nGuard: " + trimMax(in.GuardrailLine, 120))
		}
		sb.WriteString("\nEmit ONLY {\"goal\":\"...\",\"bottleneck\":\"...\",\"steps\":[{\"step_id\":\"s1\",\"family\":\"...\",\"hypothesis\":\"...\",\"instruction\":\"...\",\"zero_llm\":false}]}.")
		return sb.String()
	}

	sb.WriteString(fmt.Sprintf("it%02d parent=%s", in.Iteration, in.ParentID))
	if in.Family != "" {
		sb.WriteString(" fam=" + in.Family)
	}
	if len(in.TargetCases) > 0 {
		sb.WriteString(fmt.Sprintf(" cases=%v", in.TargetCases))
	}
	if in.LastOutcome != "" {
		sb.WriteString("\nLast: " + trimMax(in.LastOutcome, 220))
	}
	if in.GuardrailLine != "" {
		sb.WriteString("\nGuard: " + trimMax(in.GuardrailLine, 120))
	}
	if strings.TrimSpace(in.PlanStepInstruction) != "" {
		sb.WriteString("\nStep: " + trimMax(in.PlanStepInstruction, 240))
	}
	if in.RepairAttempt > 0 {
		sb.WriteString(fmt.Sprintf("\nRepair #%d:", in.RepairAttempt))
		if in.ErrorWindow != "" {
			sb.WriteString("\n## Error Window\n```\n" + trimMax(in.ErrorWindow, 600) + "\n```")
		}
		if in.DiagnosticTrace != "" {
			sb.WriteString("\n## Repair Diagnostic\n```\n" + trimMax(in.DiagnosticTrace, 600) + "\n```")
		}
	} else {
		sb.WriteString("\nEmit minimal JSON only (no full-file source).")
	}
	return sb.String()
}

// CanonicalCodeHash normalizes Python/C/C++/CUDA source by stripping comments (#, //, /* */)
// while preserving string literals, trimming whitespace, and dropping blank lines, then returns
// its SHA-256 hex digest. Detects comment-only or whitespace-only no-op edits before GPU runs.
func CanonicalCodeHash(src string) string {
	var b strings.Builder
	n := len(src)
	for i := 0; i < n; i++ {
		c := src[i]
		// Triple-quoted strings in Python preserved as literals.
		if (c == '"' || c == '\'') && i+2 < n && src[i+1] == c && src[i+2] == c {
			q := c
			b.WriteByte(q)
			b.WriteByte(q)
			b.WriteByte(q)
			i += 3
			for i < n {
				ch := src[i]
				b.WriteByte(ch)
				if ch == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
				} else if ch == q && i+2 < n && src[i+1] == q && src[i+2] == q {
					b.WriteByte(q)
					b.WriteByte(q)
					i += 2
					break
				}
				i++
			}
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
		if c == '#' {
			// Skip Python line comments (unless C preprocessor directive at line start).
			trimmedSoFar := strings.TrimRight(b.String(), " \t")
			isDirective := len(trimmedSoFar) == 0 || trimmedSoFar[len(trimmedSoFar)-1] == '\n'
			if isDirective {
				rest := src[i+1:]
				if strings.HasPrefix(rest, "include") || strings.HasPrefix(rest, "define") ||
					strings.HasPrefix(rest, "ifdef") || strings.HasPrefix(rest, "ifndef") ||
					strings.HasPrefix(rest, "endif") || strings.HasPrefix(rest, "pragma") ||
					strings.HasPrefix(rest, "if ") || strings.HasPrefix(rest, "else") ||
					strings.HasPrefix(rest, "elif") || strings.HasPrefix(rest, "undef") {
					b.WriteByte(c)
					continue
				}
			}
			for i < n && src[i] != '\n' {
				i++
			}
			b.WriteByte('\n')
			continue
		}
		b.WriteByte(c)
	}
	var lines []string
	for _, ln := range strings.Split(b.String(), "\n") {
		flat := strings.Join(strings.Fields(ln), " ")
		if flat != "" {
			lines = append(lines, flat)
		}
	}
	sum := sha256.Sum256([]byte(strings.Join(lines, "\n")))
	return hex.EncodeToString(sum[:])
}

func trimMax(s string, maxChars int) string {
	s = strings.Join(strings.Fields(s), " ")
	if maxChars <= 0 || len(s) <= maxChars {
		return s
	}
	return s[:maxChars] + "..."
}
