// Package tools provides the unified L2 deterministic tool surface shared by
// MCP stdio servers (internal/mcp) and CLI subcommands (cmd/kernel-agent-rsi).
//
// Lower-triangular rule: internal/tools may import stdlib, L0 packages, and L1
// execution/analysis engines (scheduler, adapter, profiler, funnel, harness).
// Never import search, session, mcp, bench, or cmd.
package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"sync"
)

// ToolAnnotations carries MCP tool behavior hints so hosts can auto-approve
// read-only queries and distinguish state-mutating calls.
type ToolAnnotations struct {
	Title           string `json:"title,omitempty"`
	ReadOnlyHint    *bool  `json:"readOnlyHint,omitempty"`
	DestructiveHint *bool  `json:"destructiveHint,omitempty"`
	IdempotentHint  *bool  `json:"idempotentHint,omitempty"`
	OpenWorldHint   *bool  `json:"openWorldHint,omitempty"`
}

// ReadOnlyToolAnnotations marks a pure query or in-memory diagnostic tool with no side effects.
func ReadOnlyToolAnnotations() *ToolAnnotations {
	t, f := true, false
	return &ToolAnnotations{ReadOnlyHint: &t, DestructiveHint: &f, IdempotentHint: &t, OpenWorldHint: &f}
}

// StateToolAnnotations marks a non-destructive state-mutating tool.
func StateToolAnnotations(idempotent bool) *ToolAnnotations {
	f := false
	return &ToolAnnotations{ReadOnlyHint: &f, DestructiveHint: &f, IdempotentHint: &idempotent, OpenWorldHint: &f}
}

// HintCarrier may be implemented by a tool's return value to attach out-of-band
// Just-in-Time <hint> lines without polluting the pure JSON data track.
type HintCarrier interface {
	ToolHints() []string
}

type hintedValue struct {
	data   any
	hints  []string
	failed bool
}

// WithHints attaches out-of-band <hint> items to an arbitrary JSON-serializable payload
// (such as map[string]any); Registry.Dispatch unwraps Data before returning ToolResult.
func WithHints(data any, hints ...string) any {
	clamped := ClampHints(hints)
	if len(clamped) == 0 {
		return data
	}
	return hintedValue{data: data, hints: clamped}
}

// WithFailedStatus wraps a structured report (e.g. a failing LintReport, ScreenReport, or
// not-found KB response) so Dispatch serializes data verbatim while setting ToolResult.Failed=true.
func WithFailedStatus(data any, failed bool) any {
	if !failed {
		return data
	}
	if hv, ok := data.(hintedValue); ok {
		hv.failed = true
		return hv
	}
	return hintedValue{data: data, failed: true}
}

// MaxToolHints caps out-of-band <hint> items per tool call so guidance never becomes noise.
const MaxToolHints = 3

// ClampHints trims blank entries, deduplicates preserving order, and caps at MaxToolHints.
func ClampHints(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	out := make([]string, 0, min(len(in), MaxToolHints))
	seen := make(map[string]bool, len(in))
	for _, h := range in {
		if h == "" || seen[h] {
			continue
		}
		seen[h] = true
		out = append(out, h)
		if len(out) == MaxToolHints {
			break
		}
	}
	return out
}

// ToolDef describes one tool schema exportable to both OpenAI tools and MCP.
type ToolDef struct {
	Name        string           `json:"name"`
	Description string           `json:"description"`
	Parameters  map[string]any   `json:"parameters"`
	Annotations *ToolAnnotations `json:"annotations,omitempty"`
}

// ToolHandler executes one tool call and returns JSON-serializable structured data.
type ToolHandler func(ctx context.Context, args json.RawMessage) (any, error)

// ToolResult is the normalized result of executing a registered tool.
type ToolResult struct {
	Name    string   `json:"name"`
	OK      bool     `json:"ok"`
	Failed  bool     `json:"failed,omitempty"`
	Data    any      `json:"data,omitempty"`
	Hints   []string `json:"hints,omitempty"`
	Error   string   `json:"error,omitempty"`
	RawJSON string   `json:"raw_json"`
}

type entry struct {
	def     ToolDef
	handler ToolHandler
}

// Registry stores deterministic tool definitions and handlers with thread-safe dispatch.
type Registry struct {
	mu      sync.RWMutex
	entries map[string]entry
	order   []string
}

// NewRegistry returns an empty tool registry.
func NewRegistry() *Registry {
	return &Registry{entries: make(map[string]entry)}
}

// AgentViewer is a reply that has a shorter form for an agent, which pays for each byte in every later turn.
type AgentViewer interface{ AgentView() any }

// MarshalPlain encodes v for a reader that is no browser: <, > and & stay as they are. Escaped, each of them
// takes six characters, and kernel source is full of them.
func MarshalPlain(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// Register adds or replaces a tool definition and its handler.
func (r *Registry) Register(def ToolDef, h ToolHandler) {
	if def.Name == "" || h == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.entries[def.Name]; !exists {
		r.order = append(r.order, def.Name)
	}
	r.entries[def.Name] = entry{def: def, handler: h}
}

// Has reports whether a tool with the given name is registered.
func (r *Registry) Has(name string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	_, ok := r.entries[name]
	return ok
}

// MCPTools exports tools in Model Context Protocol `tools/list` schema format.
func (r *Registry) MCPTools() []map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]map[string]any, 0, len(r.order))
	for _, name := range r.order {
		ent := r.entries[name]
		schema := ent.def.Parameters
		if schema == nil {
			schema = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		entryMap := map[string]any{
			"name":        ent.def.Name,
			"description": ent.def.Description,
			"inputSchema": schema,
		}
		if ent.def.Annotations != nil {
			entryMap["annotations"] = ent.def.Annotations
		}
		out = append(out, entryMap)
	}
	return out
}

// Dispatch invokes a registered tool by name and serializes its compact JSON payload.
func (r *Registry) Dispatch(ctx context.Context, name string, args json.RawMessage) ToolResult {
	r.mu.RLock()
	ent, ok := r.entries[name]
	r.mu.RUnlock()
	if !ok {
		msg := fmt.Sprintf("unknown tool %q", name)
		// best-effort: a map of strings always encodes
		b, _ := MarshalPlain(map[string]any{"ok": false, "error": msg})
		return ToolResult{Name: name, OK: false, Error: msg, RawJSON: string(b)}
	}
	if len(args) == 0 {
		args = json.RawMessage(`{}`)
	}
	data, err := ent.handler(ctx, args)
	if err != nil {
		// best-effort: a map of strings always encodes
		b, _ := MarshalPlain(map[string]any{"ok": false, "error": err.Error()})
		return ToolResult{Name: name, OK: false, Error: err.Error(), RawJSON: string(b)}
	}
	var hints []string
	failed := false
	if hv, ok := data.(hintedValue); ok {
		data = hv.data
		hints = hv.hints
		failed = hv.failed
	}
	if len(hints) == 0 && !failed {
		if hc, ok := data.(HintCarrier); ok {
			hints = ClampHints(hc.ToolHints())
		}
	}
	wire := data
	if av, ok := data.(AgentViewer); ok {
		wire = av.AgentView()
	}
	raw, merr := MarshalPlain(wire)
	if merr != nil {
		// best-effort: a map of strings always encodes
		b, _ := MarshalPlain(map[string]any{"ok": false, "error": merr.Error()})
		return ToolResult{Name: name, OK: false, Error: merr.Error(), RawJSON: string(b)}
	}
	return ToolResult{Name: name, OK: true, Failed: failed, Data: data, Hints: hints, RawJSON: string(raw)}
}
