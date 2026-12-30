package mcp

import (
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// toolDefs returns the tools/list entries in their published order.
// Every tool that callTool accepts must be listed.
func (s *Server) toolDefs() []map[string]any {
	defs := memoryToolDefs()
	defs = append(defs, evaluationToolDefs()...)
	defs = append(defs, knowledgeToolDefs()...)
	defs = append(defs, diagnosisToolDefs()...)
	defs = append(defs, s.sharedToolDefs()...)
	defs = append(s.campaignRegistry().MCPTools(), defs...)
	for _, d := range defs {
		if d["annotations"] == nil {
			d["annotations"] = defaultMCPAnnotations(d["name"].(string))
		}
	}
	return slices.DeleteFunc(defs, func(d map[string]any) bool { return !s.offers(d["name"].(string)) })
}

// defaultMCPAnnotations classifies every MCP tool as read-only or state-mutating so external hosts
// can auto-approve pure queries and track rounds that modified persistent state.
func defaultMCPAnnotations(name string) *tools.ToolAnnotations {
	switch name {
	case "screen", "hw_record":
		return tools.StateToolAnnotations(false)
	default:
		return tools.ReadOnlyToolAnnotations()
	}
}

// sharedToolDefs lists the shared-registry tools delegated by MCP (single schema source).
// For source-editing tools, MCP takes the parent as path or source.
func (s *Server) sharedToolDefs() []map[string]any {
	var defs []map[string]any
	for _, def := range s.sharedToolRegistry("", "", tools.CampaignScope{}, nil).MCPTools() {
		name, _ := def["name"].(string)
		props := def["inputSchema"].(map[string]any)["properties"].(map[string]any)
		if name == "lint_and_check_patch" || name == "read_hashlines" {
			props["path"] = map[string]any{"type": "string", "description": "File to read the parent source from. Give either path or source."}
			props["source"] = map[string]any{"type": "string", "description": "Parent source text; wins over path."}
			delete(props, "file_path")
		}
		if name == "lint_and_check_patch" && !s.offers("read_hashlines") {
			delete(props, "hashline_edits") // its anchors come from read_hashlines
			def["description"] = strings.Replace(def["description"].(string), "hashline_edits, ", "", 1)
		}
		if name == "lint_and_check_patch" || name == "hw_get" || name == "hw_record" {
			props["campaign"] = campaignArg()
		}
		defs = append(defs, def)
	}
	return defs
}

func campaignArg() map[string]any {
	return map[string]any{"type": "string", "description": "Default: the active campaign."}
}

func memoryToolDefs() []map[string]any {
	return []map[string]any{
		{
			"name":        "recall",
			"description": "Search L1 notes and L2 episodes with arch/same-task/ratchet isolation, or read one item by id with line_offset/max_lines. A memory was true on its as_of date: check it against the current source before you rely on it. Cite the ref of an item that you apply in evidence_refs.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":       map[string]any{"type": "string"},
					"id":          map[string]any{"type": "string", "description": "Optional note slug/filename or episode ID for bounded line-range read."},
					"line_offset": map[string]any{"type": "integer", "default": 1},
					"max_lines":   map[string]any{"type": "integer", "default": 80},
					"limit":       map[string]any{"type": "integer", "default": 5},
					"campaign":    campaignArg(),
				},
			},
		},
	}
}

// evaluationToolDefs lists lint, screen and profile tools.
func evaluationToolDefs() []map[string]any {
	return []map[string]any{
		{
			"name":        "lint",
			"description": "Run unified Rust linter (KP01-KP59) on kernel source (path or inline content), memory note, or 11-column TSV ledger.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"domain":   map[string]any{"type": "string", "enum": []string{"kernel", "memory", "ledger"}},
					"content":  map[string]any{"type": "string", "description": "Inline source/text to lint (wins over path)."},
					"path":     map[string]any{"type": "string", "description": "Optional file path inside allowed roots to read content from."},
					"campaign": campaignArg(),
				},
				"required": []string{"domain"},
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
					"early_stop_lambda":     map[string]any{"type": "number"},
					"campaign":              campaignArg(),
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
					"backend":        map[string]any{"type": "string", "enum": []string{"auto", "ncu", "nsys", "mcprofiler", "mctracer", "rocprofv3", "custom"}},
					"parse_file":     map[string]any{"type": "string"},
					"arch_spec_path": map[string]any{"type": "string"},
					"family":         map[string]any{"type": "string"},
					"cases":          map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"campaign":       campaignArg(),
				},
				"required": []string{"parse_file"},
			},
		},
	}
}

// knowledgeToolDefs lists knowledge-base queries. Hardware/wave/stage/signal scoping is auto-injected by the server.
func knowledgeToolDefs() []map[string]any {
	return []map[string]any{
		{
			"name":        "kb_search",
			"description": "Search read-only hardware constraint and Kernel Zoo cards (active campaign arch/wave/stage/signal vetoes are auto-injected; use kb_get for full card).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":      map[string]any{"type": "string"},
					"campaign":   map[string]any{"type": "string"},
					"arch":       map[string]any{"type": "string"},
					"limit":      map[string]any{"type": "integer", "default": 3},
					"index_only": map[string]any{"type": "boolean"},
				},
				"required": []string{"query"},
			},
		},
		{
			"name":        "kb_get",
			"description": "Fetch the full untruncated KB card by ID (use after kb_search index mode so hardware/register constraints are never truncated).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id":       map[string]any{"type": "string"},
					"dir":      map[string]any{"type": "string", "description": "Optional override KB directory; omit to use the campaign's configured KB directory."},
					"campaign": campaignArg(),
				},
				"required": []string{"id"},
			},
		},
	}
}

// diagnosisToolDefs lists compiler, resource, and lowered-IR diagnosis tools.
func diagnosisToolDefs() []map[string]any {
	return []map[string]any{
		{
			"name":        "diag_ptxas",
			"description": "Parse nvcc --ptxas-options=-v output for registers, smem, lmem, and spill bytes.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"stderr":   map[string]any{"type": "string"},
					"campaign": campaignArg(),
				},
				"required": []string{"stderr"},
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
					"campaign":   campaignArg(),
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
					"arch_spec":         map[string]any{"type": "object", "description": "Hardware spec for occupancy (default: the campaign's)."},
					"threads_per_block": map[string]any{"type": "integer"},
					"grid_ctas":         map[string]any{"type": "integer"},
					"campaign":          campaignArg(),
				},
				"required": []string{"control_stderr", "candidate_stderr"},
			},
		},
		{
			"name":        "diag_ir",
			"description": "Diagnose lowered IR/assembly (PTX/LLVM/TTGIR/AMDGCN/SASS/MACA .maca_asm/RISC-V V) for F1-F5 probe opportunities, post-RA WAR/WAW false dependences, and optional contrastive ir_noop realization diff.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path":            map[string]any{"type": "string", "description": "Path to candidate lowered IR/assembly file or cache dir (inside allowed roots)."},
					"ir_text":         map[string]any{"type": "string", "description": "Inline candidate IR/assembly text (wins over path)."},
					"control_path":    map[string]any{"type": "string", "description": "Optional path to control/parent IR file for realization diff (inside allowed roots)."},
					"control_ir":      map[string]any{"type": "string", "description": "Optional inline control/parent IR text for realization diff."},
					"format":          map[string]any{"type": "string", "description": "IR format hint: auto|ptx|llvm|ttgir|amdgcn|sass|maca_asm|riscv-v."},
					"intended_family": map[string]any{"type": "string", "description": "Optional intended transformation family (e.g. interleave, pipeline, tree-reduce, remat, recolor)."},
					"campaign":        campaignArg(),
				},
			},
		},
	}
}
