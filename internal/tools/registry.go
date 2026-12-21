// Package tools provides the unified L1 deterministic tool surface shared by
// the bounded internal proposal micro-loop and external MCP servers (e.g., Codex CLI).
//
// Lower-triangular rule: internal/tools may only import stdlib and L0 packages
// (verify, patch, codeslice, memory, kb). Never import gateway, orchestrate,
// search, relay, mcp, or cmd.
package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"sync"
)

// ToolDef describes one tool schema exportable to both OpenAI tools and MCP.
type ToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// ToolHandler executes one tool call and returns JSON-serializable structured data.
type ToolHandler func(ctx context.Context, args json.RawMessage) (any, error)

// ToolResult is the normalized result of executing a registered tool.
type ToolResult struct {
	Name    string `json:"name"`
	OK      bool   `json:"ok"`
	Data    any    `json:"data,omitempty"`
	Error   string `json:"error,omitempty"`
	RawJSON string `json:"raw_json"`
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

// Defs returns registered tool definitions in registration order.
func (r *Registry) Defs() []ToolDef {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]ToolDef, 0, len(r.order))
	for _, name := range r.order {
		out = append(out, r.entries[name].def)
	}
	return out
}

// Has reports whether a tool with the given name is registered.
func (r *Registry) Has(name string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	_, ok := r.entries[name]
	return ok
}

// Names returns all registered tool names sorted alphabetically.
func (r *Registry) Names() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := append([]string{}, r.order...)
	sort.Strings(out)
	return out
}

// OpenAITools exports tools in OpenAI chat-completions `tools` format.
// If names is empty, exports all registered tools in registration order.
func (r *Registry) OpenAITools(names ...string) []map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()
	selected := names
	if len(selected) == 0 {
		selected = r.order
	}
	out := make([]map[string]any, 0, len(selected))
	for _, name := range selected {
		ent, ok := r.entries[name]
		if !ok {
			continue
		}
		params := ent.def.Parameters
		if params == nil {
			params = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		out = append(out, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        ent.def.Name,
				"description": ent.def.Description,
				"parameters":  params,
			},
		})
	}
	return out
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
		out = append(out, map[string]any{
			"name":        ent.def.Name,
			"description": ent.def.Description,
			"inputSchema": schema,
		})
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
		b, _ := json.Marshal(map[string]any{"ok": false, "error": msg})
		return ToolResult{Name: name, OK: false, Error: msg, RawJSON: string(b)}
	}
	if len(args) == 0 {
		args = json.RawMessage(`{}`)
	}
	data, err := ent.handler(ctx, args)
	if err != nil {
		b, _ := json.Marshal(map[string]any{"ok": false, "error": err.Error()})
		return ToolResult{Name: name, OK: false, Error: err.Error(), RawJSON: string(b)}
	}
	raw, merr := json.Marshal(data)
	if merr != nil {
		b, _ := json.Marshal(map[string]any{"ok": false, "error": merr.Error()})
		return ToolResult{Name: name, OK: false, Error: merr.Error(), RawJSON: string(b)}
	}
	return ToolResult{Name: name, OK: true, Data: data, RawJSON: string(raw)}
}
