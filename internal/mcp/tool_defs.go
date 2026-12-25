package mcp

import (
	"slices"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// toolDefs returns the tools/list entries in their published order.
// Every tool that callTool accepts must be listed; only note_write is hidden, under dream policy.
func (s *Server) toolDefs() []map[string]any {
	defs := s.memoryWriteToolDefs()
	defs = append(defs, evaluationToolDefs()...)
	defs = append(defs, knowledgeToolDefs()...)
	defs = append(defs, diagnosisToolDefs()...)
	defs = append(defs, codeToolDefs()...)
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
	case "episode_append", "screen", "export_rlvr", "apply_patch", "hw_record":
		return tools.StateToolAnnotations(false)
	case "note_write":
		return tools.StateToolAnnotations(true)
	case "router_fit":
		// router_fit is read-only unless emit_header_path is set; mark non-readOnly conservatively.
		return tools.StateToolAnnotations(true)
	default:
		return tools.ReadOnlyToolAnnotations()
	}
}

// sharedToolDefs lists the shared-registry tools served by toolShared. MCP has no active kernel,
// so the schemas also offer path as a way to name the parent source.
func (s *Server) sharedToolDefs() []map[string]any {
	var defs []map[string]any
	for _, def := range s.sharedToolRegistry("", "").MCPTools() {
		if def["name"] != "lint_and_check_patch" && def["name"] != "read_hashlines" {
			continue
		}
		props := def["inputSchema"].(map[string]any)["properties"].(map[string]any)
		props["path"] = map[string]any{"type": "string", "description": "File to read the parent source from. Give either path or source."}
		props["source"] = map[string]any{"type": "string", "description": "Parent source text; wins over path."}
		defs = append(defs, def)
	}
	return defs
}

// memoryWriteToolDefs lists recall plus the append/note write tools allowed by store policy.
func (s *Server) memoryWriteToolDefs() []map[string]any {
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
	return defs
}

// evaluationToolDefs lists lint, queue, diff, screen and profile tools.
func evaluationToolDefs() []map[string]any {
	return []map[string]any{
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
	}
}

// knowledgeToolDefs lists coverage and knowledge-base queries.
func knowledgeToolDefs() []map[string]any {
	return []map[string]any{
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
			"description": "Search read-only hardware constraint and Kernel Zoo cards with strict arch/wave/signal veto and compact decision summaries (use kb_get for full card).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":             map[string]any{"type": "string"},
					"campaign":          map[string]any{"type": "string"},
					"dir":               map[string]any{"type": "string"},
					"limit":             map[string]any{"type": "integer", "default": 3},
					"max_snippet_runes": map[string]any{"type": "integer", "default": 360},
					"arch":              map[string]any{"type": "string"},
					"wave_mode":         map[string]any{"type": "string"},
					"stage":             map[string]any{"type": "string"},
					"dominant_bound":    map[string]any{"type": "string"},
					"active_signals":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"exclude_backends":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"prefer_backends":   map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"index_only":        map[string]any{"type": "boolean"},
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
					"id":  map[string]any{"type": "string"},
					"dir": map[string]any{"type": "string"},
				},
				"required": []string{"id"},
			},
		},
		{
			"name":        "hw_get",
			"description": "Look up hardware fingerprint profiles (public seed + local .karsi-memory/hardware/) and compact verified summary.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"profile_id":  map[string]any{"type": "string"},
					"arch":        map[string]any{"type": "string"},
					"device_name": map[string]any{"type": "string"},
					"strict":      map[string]any{"type": "boolean", "description": "When true, enforce exact arch/device match and fail loudly on zero match."},
					"max_bytes":   map[string]any{"type": "integer", "default": 1200},
				},
			},
		},
		{
			"name":        "hw_record",
			"description": "Record a measured hardware metric or qualitative finding. Verified entries require episode_id or raw_evidence.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"profile_id":   map[string]any{"type": "string"},
					"kind":         map[string]any{"type": "string", "enum": []string{"metric", "finding"}},
					"key":          map[string]any{"type": "string"},
					"value":        map[string]any{"type": "number"},
					"unit":         map[string]any{"type": "string"},
					"scope":        map[string]any{"type": "string", "enum": []string{"hardware", "toolchain"}},
					"method":       map[string]any{"type": "string"},
					"status":       map[string]any{"type": "string", "enum": []string{"verified", "tentative", "stale", "refuted"}},
					"category":     map[string]any{"type": "string"},
					"summary":      map[string]any{"type": "string"},
					"notes":        map[string]any{"type": "string"},
					"episode_id":   map[string]any{"type": "string"},
					"raw_evidence": map[string]any{"type": "string"},
				},
				"required": []string{"profile_id", "kind"},
			},
		},
	}
}

// diagnosisToolDefs lists diagnosis, export, patch and routing tools.
func diagnosisToolDefs() []map[string]any {
	return []map[string]any{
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
			"name":        "diag_ir",
			"description": "Diagnose lowered IR (PTX/LLVM/TTGIR/AMDGCN/SASS/RISC-V V) for F1-F5 probe opportunities, post-RA WAR/WAW false dependences, and optional contrastive ir_noop realization diff.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path":            map[string]any{"type": "string", "description": "Path to candidate lowered IR/assembly file (inside allowed roots)."},
					"ir_text":         map[string]any{"type": "string", "description": "Inline candidate IR/assembly text (wins over path)."},
					"control_path":    map[string]any{"type": "string", "description": "Optional path to control/parent IR file for realization diff (inside allowed roots)."},
					"control_ir":      map[string]any{"type": "string", "description": "Optional inline control/parent IR text for realization diff."},
					"format":          map[string]any{"type": "string", "description": "IR format hint: auto|ptx|llvm|ttgir|amdgcn|sass|riscv-v."},
					"intended_family": map[string]any{"type": "string", "description": "Optional intended transformation family (e.g. interleave, pipeline, tree-reduce, remat, recolor)."},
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
	}
}

// codeToolDefs lists source outline and slicing tools.
func codeToolDefs() []map[string]any {
	return []map[string]any{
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
	}
}
