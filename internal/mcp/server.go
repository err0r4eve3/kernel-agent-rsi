package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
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

func (s *Server) toolDefs() []map[string]any {
	dreamOnly := s.Memory != nil && s.Memory.DreamOnlyNotes()
	appendDesc := "Append an immutable L2 episode record (redacted and SHA-256 hashed)."
	if dreamOnly {
		appendDesc += " Store policy note_writer=dream is active: direct note_write is disabled; append facts or lessons with kind \"remember\" for offline dream consolidation."
	}
	defs := []map[string]any{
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
			"name":        "episode_append",
			"description": appendDesc,
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id":      map[string]any{"type": "string", "description": "optional episode id; auto-generated if empty"},
					"kind":    map[string]any{"type": "string", "description": "experiment | remember | incident | tool_output | benchmark"},
					"family":  map[string]any{"type": "string"},
					"verdict": map[string]any{"type": "string"},
					"summary": map[string]any{"type": "string"},
					"content": map[string]any{"type": "string"},
				},
				"required": []string{"summary"},
			},
		},
	}
	if !dreamOnly {
		defs = append(defs, map[string]any{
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
		})
	}
	return append(defs, []map[string]any{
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
			"description": "Run tiered T0->[compile-only]->T1->T2 kernel screening (returns compact summary).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"control_path":          map[string]any{"type": "string"},
					"candidate_path":        map[string]any{"type": "string"},
					"cases":                 map[string]any{"type": "array", "items": map[string]any{"type": "integer"}},
					"cache_file":            map[string]any{"type": "string"},
					"compile_only":          map[string]any{"type": "boolean"},
					"allow_identical_cases": map[string]any{"type": "array", "items": map[string]any{"type": "integer"}},
					"monitor":               map[string]any{"type": "string"},
					"timing_mode":           map[string]any{"type": "string"},
					"flush_bytes":           map[string]any{"type": "integer"},
					"family":                map[string]any{"type": "string"},
					"oracle_version":        map[string]any{"type": "string"},
				},
				"required": []string{"control_path", "candidate_path", "cases"},
			},
		},
		{
			"name":        "profile_analyze",
			"description": "Parse official profiler output (ncu/nsys/mcprofiler/rocprofv3/custom) offline into karsi-profile/v1 diagnosis.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"backend":        map[string]any{"type": "string", "enum": []string{"ncu", "nsys", "mcprofiler", "rocprofv3", "custom"}},
					"parse_file":     map[string]any{"type": "string"},
					"arch_spec_path": map[string]any{"type": "string"},
					"family":         map[string]any{"type": "string"},
					"cases":          map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				},
				"required": []string{"backend", "parse_file"},
			},
		},
		{
			"name":        "closed_index",
			"description": "Query mechanism_family x case priced coverage matrix from L2 episodes (INCONCLUSIVE never closes a family).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"case":        map[string]any{"type": "string"},
					"family":      map[string]any{"type": "string"},
					"keyword":     map[string]any{"type": "string"},
					"closed_only": map[string]any{"type": "boolean"},
					"ledger_tsv":  map[string]any{"type": "string"},
				},
			},
		},
		{
			"name":        "mixed_effects",
			"description": "Scan L2 episodes for candidates with both GAIN and REGRESSION across cases.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			"name":        "kb_search",
			"description": "Search read-only hardware constraint and Kernel Zoo reference cards.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{"type": "string"},
					"dir":   map[string]any{"type": "string"},
					"limit": map[string]any{"type": "integer", "default": 5},
				},
				"required": []string{"query"},
			},
		},
		{
			"name":        "diag_ptxas",
			"description": "Parse nvcc --ptxas-options=-v output for registers, smem, lmem, and spill bytes.",
			"inputSchema": map[string]any{
				"type":       "object",
				"properties": map[string]any{"stderr": map[string]any{"type": "string"}},
				"required":   []string{"stderr"},
			},
		},
		{
			"name":        "diag_sanitizer",
			"description": "Parse compute-sanitizer output for memory/race/init/sync hazards.",
			"inputSchema": map[string]any{
				"type":       "object",
				"properties": map[string]any{"output": map[string]any{"type": "string"}},
				"required":   []string{"output"},
			},
		},
		{
			"name":        "amdahl_rank",
			"description": "Rank model operators by Amdahl end-to-end speedup ceiling.",
			"inputSchema": map[string]any{
				"type":       "object",
				"properties": map[string]any{"ops": map[string]any{"type": "array"}},
				"required":   []string{"ops"},
			},
		},
		{
			"name":        "export_rlvr",
			"description": "Export L2 episodes (including anti-hack negatives) as redacted RLVR/GRPO JSONL.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"out_path":                 map[string]any{"type": "string"},
					"oracle_version":           map[string]any{"type": "string"},
					"drop_zero_variance_group": map[string]any{"type": "boolean"},
				},
				"required": []string{"out_path"},
			},
		},
		{
			"name":        "context_pack",
			"description": "Build a strictly byte-capped single-turn optimization brief for slow LLMs.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":           map[string]any{"type": "string"},
					"profile_summary": map[string]any{"type": "string"},
					"family":          map[string]any{"type": "string"},
					"parent_id":       map[string]any{"type": "string"},
					"target_cases":    map[string]any{"type": "array", "items": map[string]any{"type": "integer"}},
					"max_bytes":       map[string]any{"type": "integer"},
				},
			},
		},
		{
			"name":        "apply_patch",
			"description": "Apply surgical SEARCH/REPLACE edits or param_overrides atomically without mutating control source.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"control_path":    map[string]any{"type": "string"},
					"out_path":        map[string]any{"type": "string"},
					"edits":           map[string]any{"type": "array"},
					"param_overrides": map[string]any{"type": "object"},
				},
				"required": []string{"control_path", "out_path"},
			},
		},
		{
			"name":        "attention_roofline",
			"description": "Analytical FlashMLA / FlashAttention / DSA sparse attention Roofline and byte-floor check.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"workload":  map[string]any{"type": "object"},
					"arch_spec": map[string]any{"type": "object"},
				},
				"required": []string{"workload", "arch_spec"},
			},
		},
		{
			"name":        "diag_compiler",
			"description": "Parse ptxas/LLVM/HIP/MACA compiler stderr into a deduplicated <=15-line digest.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"stderr":     map[string]any{"type": "string"},
					"max_errors": map[string]any{"type": "integer", "default": 8},
				},
				"required": []string{"stderr"},
			},
		},
		{
			"name":        "diag_resource_diff",
			"description": "Diff compiler register/smem/spill usage and occupancy between control and candidate logs.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"control_stderr":    map[string]any{"type": "string"},
					"candidate_stderr":  map[string]any{"type": "string"},
					"arch_spec":         map[string]any{"type": "object"},
					"threads_per_block": map[string]any{"type": "integer"},
					"grid_ctas":         map[string]any{"type": "integer"},
				},
				"required": []string{"control_stderr", "candidate_stderr"},
			},
		},
		{
			"name":        "diag_numerical",
			"description": "Classify correctness/numerical failures from check stderr and/or sample vectors.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"check_stderr":     map[string]any{"type": "string"},
					"actual":           map[string]any{"type": "array", "items": map[string]any{"type": "number"}},
					"expected":         map[string]any{"type": "array", "items": map[string]any{"type": "number"}},
					"target_warp_size": map[string]any{"type": "integer"},
				},
			},
		},
		{
			"name":        "router_fit",
			"description": "Fit a minimal-probe shape dispatch router and optionally emit C/C++ dispatch_router.h.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"features":         map[string]any{"type": "array"},
					"latencies":        map[string]any{"type": "array"},
					"budget":           map[string]any{"type": "integer"},
					"fallback":         map[string]any{"type": "integer"},
					"strategy":         map[string]any{"type": "string"},
					"variant_ids":      map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"emit_header_path": map[string]any{"type": "string"},
				},
				"required": []string{"features", "latencies"},
			},
		},
		{
			"name":        "code_outline",
			"description": "Build a zero-dependency symbol/include outline and protected-range map for a kernel file or directory.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path": map[string]any{"type": "string"},
				},
				"required": []string{"path"},
			},
		},
		{
			"name":        "code_slice",
			"description": "Extract targeted kernel source, call paths, and caller blast radius under a strict byte budget.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path":            map[string]any{"type": "string"},
					"symbol":          map[string]any{"type": "string"},
					"query":           map[string]any{"type": "string"},
					"depth":           map[string]any{"type": "integer", "default": 1},
					"max_bytes":       map[string]any{"type": "integer", "default": 3600},
					"exclude_callers": map[string]any{"type": "boolean"},
					"exclude_callees": map[string]any{"type": "boolean"},
				},
				"required": []string{"path"},
			},
		},
	}...)
	reg := s.sharedToolRegistry("")
	for _, td := range reg.Defs() {
		if td.Name == "lint_and_check_patch" || td.Name == "read_hashlines" {
			defs = append(defs, map[string]any{
				"name":        td.Name,
				"description": td.Description,
				"inputSchema": td.Parameters,
			})
		}
	}
	return defs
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
		var meta struct {
			ParentSource string `json:"parent_source"`
			Path         string `json:"path"`
		}
		_ = json.Unmarshal(argsRaw, &meta)
		parent := meta.ParentSource
		if parent == "" && meta.Path != "" {
			resolved, err := s.resolveReadPath(meta.Path)
			if err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
			b, err := os.ReadFile(resolved)
			if err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
			parent = string(b)
		}
		reg := s.sharedToolRegistry(parent)
		tr := reg.Dispatch(context.Background(), name, argsRaw)
		if !tr.OK && tr.Error != "" {
			return wrapToolResult(map[string]any{"error": tr.Error}, true)
		}
		var parsed any
		if err := json.Unmarshal([]byte(tr.RawJSON), &parsed); err != nil {
			parsed = map[string]any{"raw": tr.RawJSON}
		}
		return wrapToolResult(parsed, !tr.OK)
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
		if s.Memory.DreamOnlyNotes() {
			return wrapToolResult(map[string]any{
				"error": "note_write is disabled by store policy (note_writer=dream); use episode_append with kind=remember and consolidate via offline dream",
			}, true)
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

	case "episode_append":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		var args struct {
			ID      string `json:"id"`
			Kind    string `json:"kind"`
			Family  string `json:"family"`
			Verdict string `json:"verdict"`
			Summary string `json:"summary"`
			Content string `json:"content"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		if args.ID == "" {
			args.ID = fmt.Sprintf("ep-%d", time.Now().UTC().UnixNano())
		}
		if args.Kind == "" {
			args.Kind = "experiment"
		}
		ep, err := s.Memory.AppendEpisode(memory.EpisodeInput{
			ID:      args.ID,
			Kind:    args.Kind,
			Family:  args.Family,
			Verdict: args.Verdict,
			Summary: args.Summary,
			Content: args.Content,
		})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(map[string]any{
			"saved":          true,
			"id":             ep.ID,
			"sha256":         ep.SHA256,
			"redacted_count": ep.RedactedCount,
		}, false)

	case "code_outline":
		var args struct {
			Path string `json:"path"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		safePath, err := s.resolveReadPath(args.Path)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		g, err := codeslice.Build(safePath)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(g.Outline(), false)

	case "code_slice":
		var args struct {
			Path           string `json:"path"`
			Symbol         string `json:"symbol"`
			Query          string `json:"query"`
			Depth          int    `json:"depth"`
			MaxBytes       int    `json:"max_bytes"`
			ExcludeCallers bool   `json:"exclude_callers"`
			ExcludeCallees bool   `json:"exclude_callees"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		safePath, err := s.resolveReadPath(args.Path)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		g, err := codeslice.Build(safePath)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep := g.Slice(codeslice.SliceOptions{
			Symbol:         args.Symbol,
			Query:          args.Query,
			Depth:          args.Depth,
			MaxBytes:       args.MaxBytes,
			ExcludeCallers: args.ExcludeCallers,
			ExcludeCallees: args.ExcludeCallees,
		})
		return wrapToolResult(rep, false)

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
			ControlPath         string   `json:"control_path"`
			CandidatePath       string   `json:"candidate_path"`
			Cases               []int    `json:"cases"`
			CacheFile           string   `json:"cache_file"`
			CompileOnly         bool     `json:"compile_only"`
			AllowIdenticalCases []int    `json:"allow_identical_cases"`
			Monitor             string   `json:"monitor"`
			TimingMode          string   `json:"timing_mode"`
			FlushBytes          int64    `json:"flush_bytes"`
			Family              string   `json:"family"`
			OracleVersion       string   `json:"oracle_version"`
			EarlyStopLambda     *float64 `json:"early_stop_lambda"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		lam := 0.5
		if args.EarlyStopLambda != nil {
			lam = *args.EarlyStopLambda
		}
		var allowIdent []any
		for _, cid := range args.AllowIdenticalCases {
			allowIdent = append(allowIdent, cid)
		}
		rep, err := funnel.RunScreen(funnel.ScreenConfig{
			ControlPath:     args.ControlPath,
			CandidatePath:   args.CandidatePath,
			Cases:           args.Cases,
			CacheFile:       args.CacheFile,
			CompileOnly:     args.CompileOnly,
			Monitor:         args.Monitor,
			TimingMode:      args.TimingMode,
			FlushBytes:      args.FlushBytes,
			Family:          args.Family,
			OracleVersion:   args.OracleVersion,
			Adapter:         s.Adapter,
			Verifier:        s.Verifier,
			MemoryStore:     s.Memory,
			EarlyStopLambda: &lam,
			VerdictOpts:     verify.VerdictOptions{AllowIdenticalCases: allowIdent},
		})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, !rep.Passed)

	case "profile_analyze":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Backend      string   `json:"backend"`
			ParseFile    string   `json:"parse_file"`
			ArchSpecPath string   `json:"arch_spec_path"`
			Family       string   `json:"family"`
			Cases        []string `json:"cases"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := profiler.Run(profiler.RunConfig{
			Backend:      args.Backend,
			ParseFile:    args.ParseFile,
			ArchSpecPath: args.ArchSpecPath,
			Family:       args.Family,
			Cases:        args.Cases,
			MemoryStore:  s.Memory,
			Verifier:     s.Verifier,
		})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "closed_index":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		var args memory.ClosedIndexOptions
		if len(argsRaw) > 0 {
			if err := json.Unmarshal(argsRaw, &args); err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
		}
		rep, err := s.Memory.ClosedIndex(args)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "mixed_effects":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		hits, err := s.Memory.FindMixedEffects()
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(map[string]any{"mixed_effects": hits}, false)

	case "kb_search":
		var args struct {
			Query string `json:"query"`
			Dir   string `json:"dir"`
			Limit int    `json:"limit"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		dir := args.Dir
		if dir == "" {
			dir = kb.DiscoverDir(s.KBDir)
		}
		st, err := kb.Load(dir)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(map[string]any{"hits": st.Search(args.Query, args.Limit)}, false)

	case "diag_ptxas":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Stderr string `json:"stderr"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.ParsePtxas(args.Stderr)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "diag_sanitizer":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Output string `json:"output"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.ParseSanitizer(args.Output)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, !rep.Passed)

	case "amdahl_rank":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Ops []verify.AmdahlOpInput `json:"ops"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.AmdahlRank(args.Ops)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "export_rlvr":
		if s.Memory == nil {
			return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
		}
		var args struct {
			OutPath               string `json:"out_path"`
			OracleVersion         string `json:"oracle_version"`
			DropZeroVarianceGroup bool   `json:"drop_zero_variance_group"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		sum, err := s.Memory.ExportRLVR(memory.RLVRExportOptions{
			OutPath:               args.OutPath,
			OracleVersion:         args.OracleVersion,
			DropZeroVarianceGroup: args.DropZeroVarianceGroup,
			IncludeSources:        true,
		})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(sum, false)

	case "context_pack":
		var args struct {
			Query          string `json:"query"`
			ProfileSummary string `json:"profile_summary"`
			Family         string `json:"family"`
			ParentID       string `json:"parent_id"`
			TargetCases    []int  `json:"target_cases"`
			MaxBytes       int    `json:"max_bytes"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		var kbs *kb.Store
		if kbDir := kb.DiscoverDir(s.KBDir); kbDir != "" {
			if _, serr := os.Stat(kbDir); serr == nil {
				kbs, _ = kb.Load(kbDir)
			}
		}
		rep, err := brief.Build(brief.Config{
			MemoryStore:    s.Memory,
			KBStore:        kbs,
			Directive:      &brief.Directive{ParentID: args.ParentID, TargetCases: args.TargetCases, Family: args.Family},
			ProfileSummary: args.ProfileSummary,
			Query:          args.Query,
			MaxBytes:       args.MaxBytes,
			AllowBatch:     2,
			AllowTuneSpace: true,
		})
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "apply_patch":
		var args struct {
			ControlPath    string            `json:"control_path"`
			OutPath        string            `json:"out_path"`
			Edits          []patch.EditOp    `json:"edits"`
			ParamOverrides map[string]string `json:"param_overrides"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		if err := patch.ApplyToFile(args.ControlPath, args.OutPath, args.Edits, args.ParamOverrides); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(map[string]any{"ok": true, "out_path": args.OutPath}, false)

	case "attention_roofline":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Workload verify.AttentionWorkloadSpec `json:"workload"`
			ArchSpec verify.ArchSpec              `json:"arch_spec"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.AttentionRoofline(args.Workload, args.ArchSpec)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "diag_compiler":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Stderr    string `json:"stderr"`
			MaxErrors int    `json:"max_errors"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.ParseCompilerDiag(args.Stderr, args.MaxErrors)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "diag_resource_diff":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			ControlStderr   string           `json:"control_stderr"`
			CandidateStderr string           `json:"candidate_stderr"`
			ArchSpec        *verify.ArchSpec `json:"arch_spec"`
			ThreadsPerBlock *uint64          `json:"threads_per_block"`
			GridCTAs        *uint64          `json:"grid_ctas"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.DiffCompilerResources(args.ControlStderr, args.CandidateStderr, args.ArchSpec, args.ThreadsPerBlock, args.GridCTAs)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "diag_numerical":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args verify.NumericalDiagRequest
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		rep, err := s.Verifier.DiagnoseNumerical(args)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)

	case "router_fit":
		if s.Verifier == nil {
			return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
		}
		var args struct {
			Features       [][]float64 `json:"features"`
			Latencies      [][]float64 `json:"latencies"`
			Budget         int         `json:"budget"`
			Fallback       int         `json:"fallback"`
			Strategy       string      `json:"strategy"`
			VariantIDs     []string    `json:"variant_ids"`
			EmitHeaderPath string      `json:"emit_header_path"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		budget := args.Budget
		if budget <= 0 && len(args.Latencies) > 0 {
			budget = len(args.Latencies) * len(args.Latencies[0])
		}
		rep, err := s.Verifier.FitRouterReport(args.Features, args.Latencies, budget, args.Fallback, args.Strategy)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		if args.EmitHeaderPath != "" {
			vids := args.VariantIDs
			if len(vids) == 0 && len(args.Latencies) > 0 {
				vids = make([]string, len(args.Latencies[0]))
				for i := range vids {
					vids[i] = fmt.Sprintf("variant_%d", i)
				}
			}
			fnames := make([]string, len(args.Features[0]))
			for i := range fnames {
				fnames[i] = fmt.Sprintf("f%d", i)
			}
			hdr := search.RenderDispatchHeader(rep, fnames, vids)
			if werr := os.WriteFile(args.EmitHeaderPath, []byte(hdr), 0o644); werr != nil {
				return wrapToolResult(map[string]any{"error": werr.Error()}, true)
			}
		}
		return wrapToolResult(rep, false)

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
