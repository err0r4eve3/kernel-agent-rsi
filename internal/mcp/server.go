package mcp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Server exposes low-entropy kernel-agent-rsi tools over JSON-RPC 2.0 stdio MCP.
type Server struct {
	Memory   *memory.Store
	Verifier *verify.Client
	Queue    *queue.Queue
	Adapter  *adapter.Runner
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

func (s *Server) toolDefs() []map[string]any {
	return []map[string]any{
		{
			"name":        "recall",
			"description": "Search L1 notes and L2 episodes with verbatim provenance excerpts.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{"type": "string"},
					"limit": map[string]any{"type": "integer", "default": 5},
				},
				"required": []string{"query"},
			},
		},
		{
			"name":        "note_write",
			"description": "Write an L1 Markdown note gated by Rust memlint (rejects broken sources or downgrades).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"slug":           map[string]any{"type": "string"},
					"content":        map[string]any{"type": "string"},
					"strict_sources": map[string]any{"type": "boolean", "default": false},
				},
				"required": []string{"slug", "content"},
			},
		},
		{
			"name":        "lint",
			"description": "Run unified Rust linter on kernel source, memory note, or 11-column TSV ledger.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"domain":  map[string]any{"type": "string", "enum": []string{"kernel", "memory", "ledger"}},
					"content": map[string]any{"type": "string"},
				},
				"required": []string{"domain", "content"},
			},
		},
		{
			"name":        "queue_status",
			"description": "Inspect single-GPU FIFO queue status.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			"name":        "archive_diff",
			"description": "Return unified diff between two archived L2 episode IDs.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id_a": map[string]any{"type": "string"},
					"id_b": map[string]any{"type": "string"},
				},
				"required": []string{"id_a", "id_b"},
			},
		},
		{
			"name":        "screen",
			"description": "Run tiered T0->T1->T2 kernel screening (returns compact summary).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"control_path":   map[string]any{"type": "string"},
					"candidate_path": map[string]any{"type": "string"},
					"cases":          map[string]any{"type": "array", "items": map[string]any{"type": "integer"}},
					"cache_file":     map[string]any{"type": "string"},
				},
				"required": []string{"control_path", "candidate_path", "cases"},
			},
		},
	}
}

func wrapToolResult(data any, isError bool) map[string]any {
	b, _ := json.Marshal(data)
	return map[string]any{
		"isError": isError,
		"content": []map[string]any{{"type": "text", "text": string(b)}},
	}
}

func (s *Server) callTool(name string, argsRaw json.RawMessage) map[string]any {
	switch name {
	case "recall":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		var args struct {
			Query string `json:"query"`
			Limit int    `json:"limit"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		hits, err := s.Memory.Recall(args.Query, args.Limit)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(map[string]any{"hits": hits}, false)

	case "note_write":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		var args struct {
			Slug          string `json:"slug"`
			Content       string `json:"content"`
			StrictSources bool   `json:"strict_sources"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Memory.WriteNote(args.Slug, args.Content, verify.MemoryLintConfig{StrictSources: args.StrictSources})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error(), "lint": rep}, true)
		}
		return wrapToolResult(map[string]any{"saved": true, "lint": rep}, false)

	case "lint":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Domain  string `json:"domain"`
			Content string `json:"content"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		var (
			rep verify.LintReport
			err error
		)
		switch args.Domain {
		case "kernel":
			rep, err = s.Verifier.LintKernel(args.Content, nil)
		case "memory":
			cfg := verify.MemoryLintConfig{}
			if s.Memory != nil {
				ids, err := s.Memory.KnownEpisodeIDs()
				if err != nil {
					return wrapToolResult(map[string]any{"error": err.Error()}, true)
				}
				if len(ids) == 0 {
					cfg.KnownEpisodeIDs = []string{"__empty_store_no_episodes__"}
				} else {
					cfg.KnownEpisodeIDs = ids
				}
			}
			rep, err = s.Verifier.LintMemory(args.Content, cfg)
		case "ledger":
			rep, err = s.Verifier.LintLedger(args.Content, 40, 64)
		default:
			return wrapToolResult(map[string]any{"error": "unknown lint domain: " + args.Domain}, true)
		}
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, !rep.Passed)

	case "queue_status":
		if s.Queue == nil {
			return wrapToolResult(map[string]any{"error": "queue not configured"}, true)
		}
		st, err := s.Queue.Status()
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(st, false)

	case "archive_diff":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		var args struct {
			IDA string `json:"id_a"`
			IDB string `json:"id_b"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		d, err := s.Memory.DiffEpisodes(args.IDA, args.IDB)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(map[string]any{"diff": d}, false)

	case "screen":
		if s.Verifier == nil || s.Adapter == nil {
			return wrapToolResult(map[string]any{"error": "verifier and adapter must be configured for screen"}, true)
		}
		var args struct {
			ControlPath     string   `json:"control_path"`
			CandidatePath   string   `json:"candidate_path"`
			Cases           []int    `json:"cases"`
			CacheFile       string   `json:"cache_file"`
			EarlyStopLambda *float64 `json:"early_stop_lambda"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		lam := 0.5
		if args.EarlyStopLambda != nil {
			lam = *args.EarlyStopLambda
		}
		rep, err := funnel.RunScreen(funnel.ScreenConfig{
			ControlPath:     args.ControlPath,
			CandidatePath:   args.CandidatePath,
			Cases:           args.Cases,
			CacheFile:       args.CacheFile,
			Adapter:         s.Adapter,
			Verifier:        s.Verifier,
			MemoryStore:     s.Memory,
			EarlyStopLambda: &lam,
		})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, !rep.Passed)

	default:
		return wrapToolResult(map[string]any{"error": fmt.Sprintf("unknown tool: %s", name)}, true)
	}
}

// Serve runs the JSON-RPC 2.0 MCP loop until EOF on r.
func (s *Server) Serve(r io.Reader, w io.Writer) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	enc := json.NewEncoder(w)

	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var req rpcRequest
		if err := json.Unmarshal(line, &req); err != nil {
			_ = enc.Encode(rpcResponse{
				JSONRPC: "2.0",
				Error:   &rpcError{Code: -32700, Message: "parse error: " + err.Error()},
			})
			continue
		}
		// Notifications have no ID and receive no response.
		if len(req.ID) == 0 || string(req.ID) == "null" {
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
				"serverInfo":      map[string]any{"name": "kernel-agent-rsi", "version": "0.2.0"},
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
			if err := json.Unmarshal(req.Params, &p); err != nil {
				resp.Error = &rpcError{Code: -32602, Message: err.Error()}
			} else {
				resp.Result = s.callTool(p.Name, p.Arguments)
			}
		default:
			resp.Error = &rpcError{Code: -32601, Message: "method not found: " + req.Method}
		}

		if err := enc.Encode(resp); err != nil {
			return err
		}
	}
	return scanner.Err()
}
