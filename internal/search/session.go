package search

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// ChatMessage is a single OpenAI-compatible role/content message in an append-only prefix session.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// PrefixSession maintains a strictly append-only conversation history anchored on an
// immutable [system, baseline_source] prefix so KV-cache-enabled inference servers
// (vLLM/SGLang APC, DeepSeek/OpenCode Go) hit >= 97% on every warm turn (t >= 1).
// When history reaches maxTurns, block/epoch compaction summarizes older turns ONCE
// instead of sliding-window shifting on every turn (which would bust the entire KV cache).
type PrefixSession struct {
	mu             sync.Mutex
	base           []ChatMessage // [system, baseline_source], NEVER mutated
	history        []ChatMessage // append-only pairs of (user_delta, compact_assistant)
	maxTurns       int
	epoch          int
	compactions    int
	baselineSrc    string
	lastParentID   string
	lastParentSrc  string
	lastLessons    string // lessons already in history; resent after compaction
	feedbackSeq    int // newest feedback event already in history; per process, never persisted
	maxSourceBytes int
	hashlineBase   bool
	milestoneNotes []string
}

// NewPrefixSession creates a new append-only session anchored on the immutable system prompt
// and focused baseline root source.
func NewPrefixSession(systemPrompt, baselineSource string, maxSourceBytes, maxTurns int) *PrefixSession {
	return NewPrefixSessionWithOptions(systemPrompt, baselineSource, maxSourceBytes, maxTurns, false)
}

// NewPrefixSessionWithOptions creates a PrefixSession with optional hashline anchors on the baseline source.
func NewPrefixSessionWithOptions(systemPrompt, baselineSource string, maxSourceBytes, maxTurns int, hashlineBase bool) *PrefixSession {
	if maxTurns <= 0 {
		maxTurns = 32
	}
	focused := formatSessionSource(baselineSource, maxSourceBytes, hashlineBase)
	baseUser := "## Baseline Source (root, immutable)\n```\n" + focused + "\n```"
	return &PrefixSession{
		base: []ChatMessage{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: baseUser},
		},
		maxTurns:       maxTurns,
		baselineSrc:    baselineSource,
		lastParentID:   "root",
		lastParentSrc:  baselineSource,
		maxSourceBytes: maxSourceBytes,
		hashlineBase:   hashlineBase,
	}
}

// SnapshotForTurn returns an immutable copy of base + history + {user: deltaUser}.
func (s *PrefixSession) SnapshotForTurn(deltaUser string) []ChatMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.snapshotLocked(deltaUser)
}

func (s *PrefixSession) snapshotLocked(deltaUser string) []ChatMessage {
	out := make([]ChatMessage, 0, len(s.base)+len(s.history)+1)
	out = append(out, s.base...)
	out = append(out, s.history...)
	out = append(out, ChatMessage{Role: "user", Content: deltaUser})
	return out
}

// CommitTurn appends one completed (user_delta, compact_assistant) pair to history.
// When history exceeds maxTurns, it performs block/epoch compaction ONCE (preserving
// the immutable base and the just-committed pair) instead of per-turn sliding-window
// eviction that destroys KV prefix cache on every subsequent turn.
func (s *PrefixSession) CommitTurn(deltaUser, compactAssistant string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.commitLocked(deltaUser, compactAssistant)
}

func (s *PrefixSession) commitLocked(deltaUser, compactAssistant string) {
	if strings.TrimSpace(deltaUser) == "" && strings.TrimSpace(compactAssistant) == "" {
		return
	}
	s.history = append(s.history,
		ChatMessage{Role: "user", Content: deltaUser},
		ChatMessage{Role: "assistant", Content: compactAssistant},
	)
	if s.maxTurns > 0 && len(s.history)/2 > s.maxTurns && len(s.history) >= 4 {
		cutoff := len(s.history) - 2
		var parts []string
		for i := 0; i < cutoff; i += 2 {
			u := trimMax(s.history[i].Content, 48)
			a := trimMax(s.history[i+1].Content, 48)
			if u != "" || a != "" {
				parts = append(parts, u+"=>"+a)
			}
		}
		epochSum := trimMax(strings.Join(parts, " | "), 400)
		s.epoch++
		s.compactions++
		s.milestoneNotes = append(s.milestoneNotes, fmt.Sprintf("E%d:%s", s.epoch, epochSum))
		if len(s.milestoneNotes) > 4 {
			s.milestoneNotes = append([]string(nil), s.milestoneNotes[len(s.milestoneNotes)-4:]...)
		}
		newestU := s.history[cutoff]
		newestA := s.history[cutoff+1]
		s.history = []ChatMessage{
			{Role: "user", Content: fmt.Sprintf("## Epoch %d Summary\n%s", s.epoch, strings.Join(s.milestoneNotes, "\n"))},
			{Role: "assistant", Content: `{"epoch_ack":true}`},
			newestU,
			newestA,
		}
		// Compaction dropped earlier syncs and results: resend them on the next turn.
		// The parent is unknown (not root), because the retained turn may carry an older sync.
		s.lastParentID, s.lastParentSrc = "", ""
		s.feedbackSeq = 0
		s.lastLessons = ""
	}
}

// Epoch returns how many block compactions have rolled the session forward.
func (s *PrefixSession) Epoch() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.epoch
}

// Compactions returns total epoch compactions executed on this session.
func (s *PrefixSession) Compactions() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.compactions
}

type persistedPrefixSession struct {
	Base           []ChatMessage `json:"base"`
	History        []ChatMessage `json:"history"`
	MaxTurns       int           `json:"max_turns"`
	Epoch          int           `json:"epoch"`
	Compactions    int           `json:"compactions"`
	BaselineSrc    string        `json:"baseline_src,omitempty"`
	LastParentID   string        `json:"last_parent_id,omitempty"`
	LastParentSrc  string        `json:"last_parent_src,omitempty"`
	MaxSourceBytes int           `json:"max_source_bytes,omitempty"`
	HashlineBase   bool          `json:"hashline_base,omitempty"`
	MilestoneNotes []string      `json:"milestone_notes,omitempty"`
}

// Save atomically persists the PrefixSession for crash/restart resume without losing KV anchors.
func (s *PrefixSession) Save(path string) error {
	s.mu.Lock()
	doc := persistedPrefixSession{
		Base:           s.base,
		History:        s.history,
		MaxTurns:       s.maxTurns,
		Epoch:          s.epoch,
		Compactions:    s.compactions,
		BaselineSrc:    s.baselineSrc,
		LastParentID:   s.lastParentID,
		LastParentSrc:  s.lastParentSrc,
		MaxSourceBytes: s.maxSourceBytes,
		HashlineBase:   s.hashlineBase,
		MilestoneNotes: s.milestoneNotes,
	}
	s.mu.Unlock()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadPrefixSession restores a previously saved PrefixSession.
func LoadPrefixSession(path string) (*PrefixSession, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc persistedPrefixSession
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	if len(doc.Base) == 0 {
		return nil, fmt.Errorf("persisted prefix session has empty base")
	}
	return &PrefixSession{
		base:           doc.Base,
		history:        doc.History,
		maxTurns:       doc.MaxTurns,
		epoch:          doc.Epoch,
		compactions:    doc.Compactions,
		baselineSrc:    doc.BaselineSrc,
		lastParentID:   doc.LastParentID,
		lastParentSrc:  doc.LastParentSrc,
		maxSourceBytes: doc.MaxSourceBytes,
		hashlineBase:   doc.HashlineBase,
		milestoneNotes: doc.MilestoneNotes,
	}, nil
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
		HashlineCount  int               `json:"hashline_count,omitempty"`
		ParamOverrides map[string]string `json:"param_overrides,omitempty"`
		HasTuneSpace   bool              `json:"has_tune_space,omitempty"`
		BatchCount     int               `json:"batch_count,omitempty"`
	}
	cp := compactProp{
		Hypothesis:     trimMax(prop.Hypothesis, 80),
		Family:         prop.Family,
		TargetCases:    prop.TargetCases,
		HashlineCount:  len(prop.HashlineEdits),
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
	BrokenSource        string // failed candidate; empty when the edits could not be applied
	RepairBase          string // rendered by Prepare
	ParentSync          string
	Feedback            string
	ActiveLessons       string
	Rationale           string // why the search picked this parent and family
}

// FormatCompactDelta builds a terse per-turn user message. Parent sync and feedback only appear
// when they are new to the session, so an uneventful turn stays under ~60 tokens. Repair turns
// keep the literal "## Repair Diagnostic" header.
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
			sb.WriteString("\nLast: " + trimMax(in.LastOutcome, 400))
		}
		if in.GuardrailLine != "" {
			sb.WriteString("\nGuard: " + trimMax(in.GuardrailLine, 240))
		}
		if strings.TrimSpace(in.ActiveLessons) != "" {
			sb.WriteString("\nLessons: " + trimMax(in.ActiveLessons, 800))
		}
		writeEvidence(&sb, in)
		sb.WriteString("\nPlan JSON only.")
		return sb.String()
	}

	sb.WriteString(fmt.Sprintf("it%02d parent=%s", in.Iteration, in.ParentID))
	if in.Family != "" {
		sb.WriteString(" fam=" + in.Family)
	}
	if len(in.TargetCases) > 0 {
		sb.WriteString(fmt.Sprintf(" cases=%v", in.TargetCases))
	}
	if strings.TrimSpace(in.Rationale) != "" {
		sb.WriteString("\nWhy: " + trimMax(in.Rationale, 240))
	}
	if in.LastOutcome != "" {
		sb.WriteString("\nLast: " + trimMax(in.LastOutcome, 400))
	}
	if in.GuardrailLine != "" {
		sb.WriteString("\nGuard: " + trimMax(in.GuardrailLine, 240))
	}
	if strings.TrimSpace(in.ActiveLessons) != "" {
		sb.WriteString("\nLessons: " + trimMax(in.ActiveLessons, 800))
	}
	writeEvidence(&sb, in)
	if strings.TrimSpace(in.PlanStepInstruction) != "" {
		sb.WriteString("\nStep: " + trimMax(in.PlanStepInstruction, 600))
	}
	if in.RepairAttempt > 0 {
		sb.WriteString(fmt.Sprintf("\nRepair #%d:", in.RepairAttempt))
		sb.WriteString(in.RepairBase)
		if in.ErrorWindow != "" {
			sb.WriteString("\n## Error Window\n```\n" + clipBlock(in.ErrorWindow, 600) + "\n```")
		}
		if in.DiagnosticTrace != "" {
			sb.WriteString("\n## Repair Diagnostic\n```\n" + clipBlock(in.DiagnosticTrace, 600) + "\n```")
		}
		sb.WriteString("\nJSON only.")
	} else {
		sb.WriteString("\nJSON only.")
	}
	return sb.String()
}

func writeEvidence(sb *strings.Builder, in DeltaInput) {
	if strings.TrimSpace(in.ParentSync) != "" {
		sb.WriteString(in.ParentSync)
	}
	if strings.TrimSpace(in.Feedback) != "" {
		sb.WriteString("\n## Feedback (new since your last turn)\n" + in.Feedback)
	}
}

// stripSourceComments removes line and block comments while preserving string literals.
// Used by CanonicalCodeHash and hasRealDeviceKernel so comments like "# @triton.jit" are ignored.
func stripSourceComments(src string) string {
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
	return b.String()
}

// hasRealDeviceKernel reports whether src defines a real GPU kernel outside comments.
func hasRealDeviceKernel(src string) bool {
	code := stripSourceComments(src)
	return strings.Contains(code, "@triton.jit") ||
		strings.Contains(code, "@triton.autotune") ||
		strings.Contains(code, "__global__") ||
		strings.Contains(code, "@T.prim_func")
}

// isPurePyTorchControl reports whether a Python baseline contains no custom device kernel yet.
func isPurePyTorchControl(ext, src string) bool {
	if !strings.EqualFold(ext, ".py") {
		return false
	}
	code := stripSourceComments(src)
	if !strings.Contains(code, "import torch") && !strings.Contains(code, "from torch") {
		return false
	}
	return !hasRealDeviceKernel(src)
}

// CanonicalCodeHash normalizes Python/C/C++/CUDA source by stripping comments (#, //, /* */)
// while preserving string literals, trimming whitespace, and dropping blank lines, then returns
// its SHA-256 hex digest. Detects comment-only or whitespace-only no-op edits before GPU runs.
func CanonicalCodeHash(src string) string {
	stripped := stripSourceComments(src)
	var lines []string
	for _, ln := range strings.Split(stripped, "\n") {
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

// isParseFailureError reports whether err came from an unusable LLM reply payload.
func isParseFailureError(err error) bool {
	return errors.Is(err, ErrUnusableReply)
}
