package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Server exposes low-entropy kernel-agent-rsi tools over JSON-RPC 2.0 stdio MCP.
type Server struct {
	Memory      *memory.Store
	Verifier    *verify.Client
	Adapter     *adapter.Runner
	KBDir       string
	HardwareDir string
	// Roots limits which files and directories the tools' path arguments may read or write.
	// Empty means the server's working directory at call time.
	Roots []string
	// Campaigns serves the campaign_* tools; nil leaves them out.
	Campaigns tools.CampaignOps
	// Focused offers only the tools that an agent needs inside a campaign. The others can judge a kernel
	// outside the ledger, so they are refused as well as unlisted.
	Focused bool
	// NoFinish leaves out campaign_finish, because the launcher closes the campaign when the budget is used up.
	NoFinish bool
}

// focusedTools are offered next to the campaign operations when Server.Focused is set.
// Includes read-only static verifier (lint, lint_and_check_patch) and compiler/IR diagnostics
// (diag_compiler, diag_resource_diff, diag_ptxas, diag_ir) so shell-free or container agents
// can inspect KP01-KP59 rules, compiler logs, and occupancy before submitting.
var focusedTools = []string{
	"kb_search", "kb_get", "hw_get", "hw_record",
	"profile_analyze", "diag_resource_diff", "diag_ptxas", "diag_compiler", "diag_ir",
	"lint", "lint_and_check_patch", "read_hashlines", "recall",
}

func (s *Server) offers(name string) bool {
	if s.NoFinish && (name == "campaign_finish" || name == "campaign_start") {
		return false
	}
	return !s.Focused || strings.HasPrefix(name, "campaign_") || slices.Contains(focusedTools, name)
}

func (s *Server) campaignRegistry() *tools.Registry {
	reg := tools.NewRegistry()
	if s.Campaigns != nil {
		tools.RegisterCampaignTools(reg, s.Campaigns, s.confine)
	}
	return reg
}

// resolveReadPath returns the absolute, symlink-resolved path if it lies inside an allowed root.
func (s *Server) resolveReadPath(p string) (string, error) {
	abs, err := s.resolvePath(p)
	if err != nil {
		return "", err
	}
	if _, err := os.Stat(abs); err != nil {
		return "", err
	}
	return abs, nil
}

// resolvePath is resolveReadPath for a file that may not exist yet: it resolves the symlinks of
// the part that exists and requires the whole path to lie inside an allowed root.
func (s *Server) resolvePath(p string) (string, error) {
	if strings.TrimSpace(p) == "" {
		return "", fmt.Errorf("path is required")
	}
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	roots := s.Roots
	if len(roots) == 0 {
		wd, err := os.Getwd()
		if err != nil {
			return "", err
		}
		roots = []string{wd}
	}
	real, ok := resolveExisting(abs)
	for _, r := range roots {
		ra, err := filepath.Abs(r)
		if err != nil {
			continue
		}
		if rr, err := filepath.EvalSymlinks(ra); err == nil {
			ra = rr
		}
		if rel, err := filepath.Rel(ra, real); ok && err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return real, nil
		}
	}
	return "", fmt.Errorf("path %q is outside the allowed roots %v (start mcp with --allow-root DIR to add one)", p, roots)
}

// resolveExisting resolves symlinks in the longest existing prefix of abs and appends the rest.
// It reports false for a symlink that cannot be followed, because its target is unknown.
func resolveExisting(abs string) (string, bool) {
	rest := ""
	for cur := abs; ; cur = filepath.Dir(cur) {
		if real, err := filepath.EvalSymlinks(cur); err == nil {
			return filepath.Join(real, rest), true
		}
		if _, err := os.Lstat(cur); err == nil || !os.IsNotExist(err) && !errors.Is(err, syscall.ENOTDIR) {
			return "", false
		}
		if cur == filepath.Dir(cur) {
			return "", false
		}
		rest = filepath.Join(filepath.Base(cur), rest)
	}
}

// confine replaces each non-empty path argument with its resolved path, or fails if one lies
// outside the allowed roots.
func (s *Server) confine(paths ...*string) error {
	for _, p := range paths {
		if *p == "" {
			continue
		}
		abs, err := s.resolvePath(*p)
		if err != nil {
			return err
		}
		*p = abs
	}
	return nil
}

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// scope returns what the campaign's judge works with, or zero values outside a campaign. A campaign that
// cannot be found or read is an error, because an answer under default rules would disagree with the judge.
func (s *Server) scope(campaignID string) (tools.CampaignScope, error) {
	p, ok := s.Campaigns.(tools.CampaignScopeProvider)
	if !ok || p == nil {
		return tools.CampaignScope{}, nil
	}
	sc, err := p.ActiveScope(context.Background(), campaignID)
	if errors.Is(err, tools.ErrNoCampaign) {
		root := store.DefaultRoot()
		_, _, rules, rerr := harness.ResolveVerifierRules(root, "")
		return tools.CampaignScope{EvolvedRules: rules}, rerr
	}
	return sc, err
}

func (s *Server) memoryFor(sc tools.CampaignScope) (*memory.Store, func(), error) {
	memRoot := strings.TrimSpace(sc.MemoryRoot)
	if store.IsDisabledPath(memRoot) {
		return nil, func() {}, nil
	}
	if memRoot == "" {
		return s.Memory, func() {}, nil
	}
	if s.Memory != nil && s.Memory.Root != "" {
		a1, e1 := filepath.Abs(memRoot)
		a2, e2 := filepath.Abs(s.Memory.Root)
		if e1 == nil && e2 == nil && a1 == a2 {
			return s.Memory, func() {}, nil
		}
	}
	st, err := memory.Open(memRoot, s.Verifier)
	if err != nil {
		return nil, func() {}, err
	}
	return st, func() { _ = st.Close() }, nil
}

func (s *Server) kbScope(campaign string) (kb.SearchOptions, error) {
	defaultRSIDir := store.RSIDir(store.DefaultRoot())
	if s.Memory != nil && strings.TrimSpace(s.Memory.Root) != "" {
		clean := filepath.Clean(s.Memory.Root)
		if filepath.Base(clean) == "memory" {
			defaultRSIDir = store.RSIDir(filepath.Dir(clean))
		}
	}
	sp, ok := s.Campaigns.(tools.CampaignKBScopeProvider)
	if !ok || sp == nil {
		return kb.RatchetOnlyOptions(defaultRSIDir)
	}
	scope, err := sp.ActiveKBScope(context.Background(), campaign)
	if errors.Is(err, tools.ErrNoCampaign) {
		return kb.RatchetOnlyOptions(defaultRSIDir)
	}
	return scope, err
}

func (s *Server) sharedToolRegistry() *tools.Registry {
	attempts, _ := s.Campaigns.(tools.AttemptReader)
	return tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier:           s.Verifier,
		Memory:             s.Memory,
		Adapter:            s.Adapter,
		KBDir:              s.KBDir,
		PublicHardwareDirs: []string{memory.DiscoverPublicHardwareDir(s.HardwareDir)},
		// The judge takes whole files and any number of edits. A stricter check here would refuse legal drafts.
		AllowWholeFile:    true,
		MaxEdits:          math.MaxInt,
		MaxReplaceBytes:   math.MaxInt,
		OmitHashlineEdits: !s.offers("read_hashlines"),
		SourceProvider: func() tools.SourceSnapshot {
			return tools.SourceSnapshot{}
		},
		Campaigns:       s.Campaigns,
		Attempts:        attempts,
		ResolvePath:     s.resolvePath,
		ResolveReadPath: s.resolveReadPath,
		Confine:         s.confine,
		ScopeResolver:   s.scope,
		KBScopeResolver: s.kbScope,
		MemoryOpener:    s.memoryFor,
	})
}

func (s *Server) toolShared(name string, argsRaw json.RawMessage) map[string]any {
	tr := s.sharedToolRegistry().Dispatch(context.Background(), name, argsRaw)
	if !tr.OK {
		return wrapToolResult(map[string]any{"error": tr.Error}, true)
	}
	return wrapToolResultWithHints(json.RawMessage(tr.RawJSON), tr.Failed, tr.Hints)
}

func wrapToolResult(data any, isError bool) map[string]any {
	var hints []string
	if !isError {
		if hc, ok := data.(tools.HintCarrier); ok {
			hints = hc.ToolHints()
		}
	}
	return wrapToolResultWithHints(data, isError, hints)
}

// wrapToolResultWithHints keeps content[0] pure JSON (safe for JSON.parse / jq) and emits
// Just-in-Time guidance in a physically separated content[1] <hint> block when present.
func wrapToolResultWithHints(data any, isError bool, hints []string) map[string]any {
	b, err := tools.MarshalPlain(data)
	if err != nil {
		isError = true
		// best-effort: a map of strings always encodes
		b, _ = tools.MarshalPlain(map[string]any{"error": "encode the tool result: " + err.Error()})
	}
	content := []map[string]any{{"type": "text", "text": string(b)}}
	if !isError {
		if clamped := tools.ClampHints(hints); len(clamped) > 0 {
			content = append(content, map[string]any{
				"type": "text",
				"text": "<hint>\n" + strings.Join(clamped, "\n") + "\n</hint>",
			})
		}
	}
	return map[string]any{
		"isError": isError,
		"content": content,
	}
}

func (s *Server) validateToolArgs(name string, argsRaw json.RawMessage) error {
	var obj map[string]json.RawMessage
	if trimmed := bytes.TrimSpace(argsRaw); len(trimmed) > 0 {
		if err := json.Unmarshal(trimmed, &obj); err != nil {
			return fmt.Errorf("tool %s arguments must be a JSON object: %w", name, err)
		}
	}
	for _, d := range s.toolDefs() {
		dName, _ := d["name"].(string)
		if dName != name {
			continue
		}
		schema, ok := d["inputSchema"].(map[string]any)
		if !ok {
			return nil
		}
		props, ok := schema["properties"].(map[string]any)
		if !ok {
			return nil
		}
		for k := range obj {
			if _, declared := props[k]; !declared {
				return fmt.Errorf("unknown argument %q for tool %s (not declared in inputSchema); it takes: %s",
					k, name, strings.Join(slices.Sorted(maps.Keys(props)), ", "))
			}
		}
		required, _ := schema["required"].([]string)
		var missing []string
		for _, k := range required {
			if raw, given := obj[k]; !given || string(raw) == "null" {
				missing = append(missing, k)
			}
		}
		if len(missing) > 0 {
			return fmt.Errorf("tool %s needs %s", name, strings.Join(missing, ", "))
		}
		return nil
	}
	return nil
}

type contextReadResultObserver interface {
	ObserveContextReadWithResult(ctx context.Context, tool string, rawArgs json.RawMessage, resultText string)
}

// serveTool runs a tool for a client. Every error it returns also goes to the friction ledger, including the
// ones that callTool gives before any handler runs, such as an unknown argument.
func (s *Server) serveTool(name string, argsRaw json.RawMessage) map[string]any {
	res := s.callTool(name, argsRaw)
	content, _ := res["content"].([]map[string]any)
	firstText := ""
	if len(content) > 0 {
		firstText, _ = content[0]["text"].(string)
	}
	var errBody struct {
		Error string `json:"error"`
	}
	toolRanCleanly := res["isError"] != true
	if !toolRanCleanly && name == "lint" && len(content) > 0 && json.Unmarshal([]byte(firstText), &errBody) == nil && errBody.Error == "" {
		toolRanCleanly = true
	}
	if toolRanCleanly && s.Campaigns != nil {
		if slices.Contains(focusedTools, name) {
			if robs, ok := s.Campaigns.(contextReadResultObserver); ok {
				robs.ObserveContextReadWithResult(context.Background(), name, argsRaw, firstText)
			} else if obs, ok := s.Campaigns.(tools.ContextReadObserver); ok && (name == "kb_get" || name == "recall") {
				obs.ObserveContextRead(context.Background(), name, argsRaw)
			}
		}
	}
	if res["isError"] != true || s.Campaigns == nil || name == "campaign_friction" || len(content) == 0 {
		return res
	}
	text := firstText
	var body struct {
		Error string `json:"error"`
	}
	if json.Unmarshal([]byte(text), &body) == nil {
		if body.Error == "" {
			return res // lint and screen report a bad kernel this way; the tool itself worked
		}
		text = body.Error
	}
	var target struct {
		Campaign string `json:"campaign"`
	}
	_ = json.Unmarshal(argsRaw, &target) // broken arguments may be the error itself
	if ask := s.Campaigns.ObserveToolError(context.Background(), target.Campaign, name, text); ask != "" {
		res["content"] = append(content, map[string]any{"type": "text", "text": "<hint>\n" + ask + "\n</hint>"})
	}
	return res
}

func (s *Server) callTool(name string, argsRaw json.RawMessage) map[string]any {
	if s.NoFinish && name == "campaign_finish" {
		return wrapToolResult(map[string]any{"error": "the launcher finishes this campaign when the budget is used up; go on with campaign_next, or end your session"}, true)
	}
	if s.NoFinish && name == "campaign_start" {
		return wrapToolResult(map[string]any{"error": "the launcher already started this campaign; go on with campaign_next or campaign_submit"}, true)
	}
	if !s.offers(name) {
		return wrapToolResult(map[string]any{"error": fmt.Sprintf("tool %s is off in this server; submit kernels with campaign_submit (start the server with --tools all to enable it)", name)}, true)
	}
	if err := s.validateToolArgs(name, argsRaw); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if reg := s.campaignRegistry(); reg.Has(name) {
		res := reg.Dispatch(context.Background(), name, argsRaw)
		if !res.OK {
			return wrapToolResult(map[string]any{"error": res.Error}, true)
		}
		return wrapToolResultWithHints(json.RawMessage(res.RawJSON), false, res.Hints)
	}
	switch name {
	case "lint_and_check_patch", "read_hashlines", "hw_get", "hw_record":
		return s.toolShared(name, argsRaw)
	case "recall", "kb_search", "kb_get":
		return s.toolShared(name, argsRaw)
	case "lint", "screen", "profile_analyze":
		return s.toolShared(name, argsRaw)
	case "diag_ptxas", "diag_compiler", "diag_resource_diff", "diag_ir":
		return s.toolShared(name, argsRaw)
	default:
		return wrapToolResult(map[string]any{"error": fmt.Sprintf("unknown tool: %s", name)}, true)
	}
}

// Serve runs the JSON-RPC 2.0 MCP loop until EOF on r.
func (s *Server) Serve(r io.Reader, w io.Writer) error {
	const maxLineBytes = 16 * 1024 * 1024
	br := bufio.NewReaderSize(r, 64*1024)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)

	for {
		line, tooLong, err := readBoundedLine(br, maxLineBytes)
		if tooLong {
			_ = enc.Encode(rpcResponse{
				JSONRPC: "2.0",
				Error:   &rpcError{Code: -32600, Message: fmt.Sprintf("request exceeds %d byte limit", maxLineBytes)},
			})
			if err != nil {
				return nil
			}
			continue
		}
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		if len(line) == 0 {
			if errors.Is(err, io.EOF) {
				return nil
			}
			continue
		}
		var req rpcRequest
		if jerr := json.Unmarshal(line, &req); jerr != nil {
			_ = enc.Encode(rpcResponse{
				JSONRPC: "2.0",
				Error:   &rpcError{Code: -32700, Message: "parse error: " + jerr.Error()},
			})
			if errors.Is(err, io.EOF) {
				return nil
			}
			continue
		}
		// Notifications have no ID and receive no response.
		if len(req.ID) == 0 || string(req.ID) == "null" {
			if errors.Is(err, io.EOF) {
				return nil
			}
			continue
		}

		var resp rpcResponse
		resp.JSONRPC = "2.0"
		resp.ID = req.ID

		switch req.Method {
		case "initialize":
			resp.Result = map[string]any{
				"protocolVersion": "2024-11-05",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": "kernel-agent-rsi", "version": "0.6.0"},
				"instructions":    s.instructions(),
			}
		case "ping":
			resp.Result = map[string]any{}
		case "tools/list":
			resp.Result = map[string]any{"tools": s.toolDefs()}
		case "tools/call":
			var p struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			}
			if jerr := json.Unmarshal(req.Params, &p); jerr != nil {
				resp.Error = &rpcError{Code: -32602, Message: jerr.Error()}
			} else {
				resp.Result = s.serveTool(p.Name, p.Arguments)
			}
		default:
			resp.Error = &rpcError{Code: -32601, Message: "method not found: " + req.Method}
		}

		if eerr := enc.Encode(resp); eerr != nil {
			return eerr
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
	}
}

func readBoundedLine(br *bufio.Reader, maxBytes int) ([]byte, bool, error) {
	var out []byte
	for {
		chunk, isPrefix, err := br.ReadLine()
		if len(out)+len(chunk) > maxBytes {
			// Drain remainder of the oversized line so subsequent requests stay aligned.
			for isPrefix && err == nil {
				_, isPrefix, err = br.ReadLine()
			}
			return nil, true, err
		}
		out = append(out, chunk...)
		if !isPrefix || err != nil {
			return out, false, err
		}
	}
}
