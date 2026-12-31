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
// For source-editing tools, MCP takes the parent as path, virtual candidate ref, or inline source.
func (s *Server) sharedToolDefs() []map[string]any {
	var defs []map[string]any
	for _, def := range s.sharedToolRegistry("", "", tools.CampaignScope{}, nil).MCPTools() {
		name, _ := def["name"].(string)
		props := def["inputSchema"].(map[string]any)["properties"].(map[string]any)
		switch name {
		case "lint_and_check_patch", "read_hashlines":
			props["path"] = map[string]any{"type": "string", "description": "Working file path or candidate ref (\"parent\", \"best\", \"root\", or submission ID; defaults to active campaign parent when source and path are omitted)."}
			props["source"] = map[string]any{"type": "string", "description": "Inline source text; wins over path."}
			props["campaign"] = campaignArg()
			delete(props, "file_path")
			if name == "lint_and_check_patch" && !s.offers("read_hashlines") {
				delete(props, "hashline_edits") // its anchors come from read_hashlines
				def["description"] = strings.Replace(def["description"].(string), "hashline_edits, ", "", 1)
			}
		case "hw_get", "hw_record":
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
			"description": "Search L1 notes and L2 episodes with arch/same-task/ratchet isolation, or read one item by id with line_offset/max_lines. Verify recalled items against current source before relying on them, and cite applied IDs (note:<slug>, ep:<id>) in evidence_refs.",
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
			"description": "Run zero-GPU Rust linter (KP01-KP59 + evolved campaign rules) on kernel source (inline content, workspace path, or candidate ref \"root\"/\"best\"/<submission_id>), memory note, or 11-column TSV ledger.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"domain":   map[string]any{"type": "string", "enum": []string{"kernel", "memory", "ledger"}},
					"content":  map[string]any{"type": "string", "description": "Inline source/text to lint (wins over path)."},
					"path":     map[string]any{"type": "string", "description": "File path inside allowed roots or candidate ref (\"root\", \"best\", \"parent\", or submission ID)."},
					"campaign": campaignArg(),
				},
				"required": []string{"domain"},
			},
		},
		{
			"name":        "screen",
			"description": "Run tiered T0->[compile-only]->T1->T2 kernel screening outside a campaign ledger (returns compact summary).",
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
			"description": "Parse official profiler output (ncu/nsys/mcprofiler/mctracer/rocprofv3/custom) offline into karsi-profile/v1 diagnosis. For live GPU profiling inside a campaign, pass profile=true on campaign_submit.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"backend":        map[string]any{"type": "string", "enum": []string{"auto", "ncu", "nsys", "mcprofiler", "mctracer", "rocprofv3", "custom"}},
					"parse_file":     map[string]any{"type": "string", "description": "Offline profiler report path, cache dir, or candidate ref (\"root\", \"best\", \"parent\", or submission ID; defaults to active campaign parent when omitted)."},
					"arch_spec_path": map[string]any{"type": "string"},
					"family":         map[string]any{"type": "string"},
					"cases":          map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"campaign":       campaignArg(),
				},
			},
		},
	}
}

// knowledgeToolDefs lists knowledge-base queries. Hardware/wave/stage/signal scoping is auto-injected by the server.
func knowledgeToolDefs() []map[string]any {
	return []map[string]any{
		{
			"name":        "kb_search",
			"description": "Search read-only hardware constraint and Kernel Zoo cards (active campaign arch/wave/stage/signal vetoes are auto-injected; use kb_get(id) for the full card and cite kb:<id> in evidence_refs when applied).",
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
			"description": "Fetch the full untruncated KB card by ID (use after kb_search or recommended_kb_cards; cite kb:<id> in evidence_refs when applied).",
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
			"description": "Parse nvcc --ptxas-options=-v output for per-kernel registers, smem, lmem, cmem, and spill bytes from inline stderr, a log file path, or a candidate ref (\"root\", \"best\", <submission_id>).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"stderr":   map[string]any{"type": "string", "description": "Inline ptxas output (wins over path)."},
					"path":     map[string]any{"type": "string", "description": "Compiler log file path or candidate ref (\"root\", \"best\", <submission_id>)."},
					"campaign": campaignArg(),
				},
			},
		},
		{
			"name":        "diag_compiler",
			"description": "Compress ptxas/LLVM/HIP/MACA compiler logs into a deduplicated <=15-line error and resource digest from inline stderr, a log file path, or a candidate ref (\"root\", \"best\", <submission_id>).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"stderr":     map[string]any{"type": "string", "description": "Inline compiler output (wins over path)."},
					"path":       map[string]any{"type": "string", "description": "Compiler log file path or candidate ref (\"root\", \"best\", <submission_id>)."},
					"max_errors": map[string]any{"type": "integer", "default": 8},
					"campaign":   campaignArg(),
				},
			},
		},
		{
			"name":        "diag_resource_diff",
			"description": "Diff compiler register/smem/spill usage and hardware occupancy between control and candidate logs (pass inline *_stderr or *_path file/candidate refs \"root\", \"best\", <submission_id>; control defaults to \"root\" in an active campaign).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"control_stderr":    map[string]any{"type": "string", "description": "Inline control/parent compiler log (wins over control_path)."},
					"control_path":      map[string]any{"type": "string", "description": "Control log file path or candidate ref (defaults to \"root\" in an active campaign)."},
					"candidate_stderr":  map[string]any{"type": "string", "description": "Inline candidate compiler log (wins over candidate_path)."},
					"candidate_path":    map[string]any{"type": "string", "description": "Candidate log file path or candidate ref (\"best\" or <submission_id>)."},
					"arch_spec":         map[string]any{"type": "object", "description": "Hardware spec for occupancy (default: the campaign's)."},
					"threads_per_block": map[string]any{"type": "integer"},
					"grid_ctas":         map[string]any{"type": "integer"},
					"campaign":          campaignArg(),
				},
			},
		},
		{
			"name":        "diag_ir",
			"description": "Diagnose lowered IR/ISA (PTX/LLVM/TTGIR/AMDGCN/SASS/MACA .maca_asm/RISC-V V) for F1-F5 probe opportunities, post-RA WAR/WAW false dependences, and optional contrastive ir_noop diff.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path":            map[string]any{"type": "string", "description": "Candidate lowered IR/assembly file, cache dir, or candidate ref (\"root\", \"baseline\", \"best\", <submission_id>)."},
					"ir_text":         map[string]any{"type": "string", "description": "Inline candidate IR/assembly text (wins over path)."},
					"control_path":    map[string]any{"type": "string", "description": "Optional control/parent IR file, cache dir, or candidate ref (\"root\", \"baseline\", \"best\", <submission_id>)."},
					"control_ir":      map[string]any{"type": "string", "description": "Optional inline control/parent IR text for realization diff."},
					"format":          map[string]any{"type": "string", "description": "IR format hint: auto|ptx|llvm|ttgir|amdgcn|sass|maca_asm|riscv-v."},
					"intended_family": map[string]any{"type": "string", "description": "Optional intended transformation family (e.g. interleave, pipeline, tree-reduce, remat, recolor)."},
					"campaign":        campaignArg(),
				},
			},
		},
	}
}
