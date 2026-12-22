package mcp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Server exposes low-entropy kernel-agent-rsi tools over JSON-RPC 2.0 stdio MCP.
type Server struct {
	Memory   *memory.Store
	Verifier *verify.Client
	Queue    *queue.Queue
	Adapter  *adapter.Runner
	KBDir    string
	// Roots limits which files/directories code_outline and code_slice may read.
	// Empty means the server's working directory at call time.
	Roots []string
}

// resolveReadPath returns the absolute, symlink-resolved path if it lies inside an allowed root.
func (s *Server) resolveReadPath(p string) (string, error) {
	if strings.TrimSpace(p) == "" {
		return "", fmt.Errorf("path is required")
	}
	roots := s.Roots
	if len(roots) == 0 {
		wd, err := os.Getwd()
		if err != nil {
			return "", err
		}
		roots = []string{wd}
	}
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	real, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", err
	}
	for _, r := range roots {
		ra, err := filepath.Abs(r)
		if err != nil {
			continue
		}
		if rr, err := filepath.EvalSymlinks(ra); err == nil {
			ra = rr
		}
		if rel, err := filepath.Rel(ra, real); err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return real, nil
		}
	}
	return "", fmt.Errorf("path %q is outside the allowed roots %v", p, roots)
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

func (s *Server) sharedToolRegistry(parentSource string) *tools.Registry {
	var kbs *kb.Store
	if kbDir := kb.DiscoverDir(s.KBDir); kbDir != "" {
		if _, err := os.Stat(kbDir); err == nil {
			kbs, _ = kb.Load(kbDir)
		}
	}
	return tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier: s.Verifier,
		Memory:   s.Memory,
		KB:       kbs,
		SourceProvider: func() tools.SourceSnapshot {
			return tools.SourceSnapshot{ParentSource: parentSource}
		},
	})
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
	case "lint_and_check_patch", "read_hashlines":
		return s.toolShared(name, argsRaw)
	case "recall":
		return s.toolRecall(argsRaw)
	case "note_write":
		return s.toolNoteWrite(argsRaw)
	case "episode_append":
		return s.toolEpisodeAppend(argsRaw)
	case "code_outline":
		return s.toolCodeOutline(argsRaw)
	case "code_slice":
		return s.toolCodeSlice(argsRaw)
	case "lint":
		return s.toolLint(argsRaw)
	case "queue_status":
		return s.toolQueueStatus()
	case "archive_diff":
		return s.toolArchiveDiff(argsRaw)
	case "screen":
		return s.toolScreen(argsRaw)
	case "profile_analyze":
		return s.toolProfileAnalyze(argsRaw)
	case "closed_index":
		return s.toolClosedIndex(argsRaw)
	case "mixed_effects":
		return s.toolMixedEffects()
	case "kb_search":
		return s.toolKBSearch(argsRaw)
	case "diag_ptxas":
		return s.toolDiagPtxas(argsRaw)
	case "diag_sanitizer":
		return s.toolDiagSanitizer(argsRaw)
	case "amdahl_rank":
		return s.toolAmdahlRank(argsRaw)
	case "export_rlvr":
		return s.toolExportRLVR(argsRaw)
	case "context_pack":
		return s.toolContextPack(argsRaw)
	case "apply_patch":
		return s.toolApplyPatch(argsRaw)
	case "attention_roofline":
		return s.toolAttentionRoofline(argsRaw)
	case "diag_compiler":
		return s.toolDiagCompiler(argsRaw)
	case "diag_resource_diff":
		return s.toolDiagResourceDiff(argsRaw)
	case "diag_numerical":
		return s.toolDiagNumerical(argsRaw)
	case "router_fit":
		return s.toolRouterFit(argsRaw)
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
				"serverInfo":      map[string]any{"name": "kernel-agent-rsi", "version": "0.6.0"},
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
