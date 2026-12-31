package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// SourceSnapshot provides the active source context for tools that inspect or patch code.
type SourceSnapshot struct {
	ParentSource string
	BrokenSource string
	FilePath     string
}

// Active returns the source that the next edit applies to: the broken candidate on a repair, else the parent.
func (s SourceSnapshot) Active() string {
	if s.BrokenSource != "" {
		return s.BrokenSource
	}
	return s.ParentSource
}

// BuiltinConfig wires L0 deterministic primitives into the shared L1 tool registry.
type BuiltinConfig struct {
	Verifier             *verify.Client
	Memory               *memory.Store
	PublicHardwareDirs   []string
	Policy               *verify.PreflightPolicy
	ArchSpec             *verify.ArchSpec
	EvolvedRules         []harness.VerifierRule
	DefaultAutoFix       bool
	AllowWholeFile       bool
	SkipT0               bool
	LockKernelSignatures bool
	MaxEdits             int
	MaxReplaceBytes      int
	ProtectedPatterns    []string
	SourceProvider       func() SourceSnapshot
}

// NewBuiltinRegistry builds the unified L1 shared tool set delegated by MCP.
func NewBuiltinRegistry(cfg BuiltinConfig) *Registry {
	reg := NewRegistry()

	reg.Register(ToolDef{
		Name:        "lint_and_check_patch",
		Description: "Apply SEARCH/REPLACE edits, hashline_edits, param_overrides, or full-file candidate_source (when allowed) in memory, verify protected regions and delimiter balance, and run karsi-verify lint kernel.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"candidate_source": map[string]any{
					"type":        "string",
					"description": "Optional full rewritten kernel source, checked instead of edits.",
				},
				"edits": map[string]any{
					"type":        "array",
					"description": "Ordered search/replace operations against the active source.",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"search":       map[string]any{"type": "string"},
							"replace":      map[string]any{"type": "string"},
							"expect_count": map[string]any{"type": "integer", "description": "Expected match count (default 1)."},
						},
						"required": []string{"search", "replace"},
					},
				},
				"hashline_edits": map[string]any{
					"type":        "array",
					"description": "Content-hash-anchored edits using anchors from read_hashlines (swap/replace/del/ins_after/ins_before).",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"op":         map[string]any{"type": "string", "enum": []string{"swap", "replace", "del", "ins_after", "ins_before"}},
							"start_line": map[string]any{"type": "integer"},
							"start_hash": map[string]any{"type": "string"},
							"end_line":   map[string]any{"type": "integer"},
							"end_hash":   map[string]any{"type": "string"},
							"content":    map[string]any{"type": "string"},
						},
						"required": []string{"op", "start_line", "start_hash"},
					},
				},
				"param_overrides": map[string]any{
					"type":        "object",
					"description": "Optional knob overrides (#define, constexpr, {{KEY}}, or KARSI_PARAM markers).",
				},
				"autofix":    map[string]any{"type": "boolean", "description": "Apply zero-LLM mechanical repairs (64-lane masks, tl.constexpr, indentation, headers) before lint."},
				"diagnostic": map[string]any{"type": "string", "description": "Optional compiler/runtime error message used by autofix to target indentation or missing header fixes."},
				"source":     map[string]any{"type": "string", "description": "Optional explicit parent source (defaults to active kernel)."},
				"file_path":  map[string]any{"type": "string"},
			},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			CandidateSource string             `json:"candidate_source"`
			Edits           []patch.EditOp     `json:"edits"`
			HashlineEdits   []patch.HashlineOp `json:"hashline_edits"`
			ParamOverrides  ParamValues        `json:"param_overrides"`
			AutoFix         *bool              `json:"autofix"`
			Diagnostic      string             `json:"diagnostic"`
			Source          string             `json:"source"`
			FilePath        string             `json:"file_path"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, fmt.Errorf("invalid lint_and_check_patch arguments: %w", err)
		}
		var snap SourceSnapshot
		if cfg.SourceProvider != nil {
			snap = cfg.SourceProvider()
		}
		if strings.TrimSpace(args.Source) != "" {
			snap.ParentSource = args.Source
			snap.BrokenSource = ""
		}
		if strings.TrimSpace(args.FilePath) != "" {
			snap.FilePath = args.FilePath
		}
		autoFix := cfg.DefaultAutoFix
		if args.AutoFix != nil {
			autoFix = *args.AutoFix
		}
		res := LintAndCheckPatch(cfg.Verifier, LintPatchRequest{
			ParentSource:         snap.ParentSource,
			BrokenSource:         snap.BrokenSource,
			FilePath:             snap.FilePath,
			CandidateSource:      args.CandidateSource,
			Edits:                args.Edits,
			HashlineEdits:        args.HashlineEdits,
			ParamOverrides:       args.ParamOverrides,
			AutoFix:              autoFix,
			Diagnostic:           args.Diagnostic,
			AllowWholeFile:       cfg.AllowWholeFile,
			SkipT0:               cfg.SkipT0,
			LockKernelSignatures: cfg.LockKernelSignatures,
			MaxEdits:             cfg.MaxEdits,
			MaxReplaceBytes:      cfg.MaxReplaceBytes,
			ProtectedPatterns:    cfg.ProtectedPatterns,
			Policy:               cfg.Policy,
			ArchSpec:             cfg.ArchSpec,
			EvolvedRules:         cfg.EvolvedRules,
		})
		return res.ToolSummary(), nil
	})

	const maxReadHashlines = 120
	reg.Register(ToolDef{
		Name:        "read_hashlines",
		Description: "Return source lines prefixed with `<line>#<hash>| ` anchors for exact hashline_edits (max 120 lines per call; oversized files without explicit bounds auto-downgrade to symbol outline plus head/tail preview).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"start_line": map[string]any{"type": "integer", "default": 1},
				"end_line":   map[string]any{"type": "integer", "default": 0},
				"source":     map[string]any{"type": "string", "description": "Optional explicit source (defaults to active kernel)."},
				"file_path":  map[string]any{"type": "string"},
			},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			StartLine int    `json:"start_line"`
			EndLine   int    `json:"end_line"`
			Source    string `json:"source"`
			Path      string `json:"path"`
			FilePath  string `json:"file_path"`
		}
		if len(raw) > 0 {
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, fmt.Errorf("invalid read_hashlines arguments: %w", err)
			}
		}
		src := args.Source
		fileName := args.FilePath
		if fileName == "" {
			fileName = args.Path
		}
		if cfg.SourceProvider != nil {
			snap := cfg.SourceProvider()
			if strings.TrimSpace(src) == "" {
				src = snap.Active()
			}
			if fileName == "" {
				fileName = snap.FilePath
			}
		}
		return buildReadHashlinesResult(src, fileName, args.StartLine, args.EndLine, maxReadHashlines), nil
	})

	// 2. Shared hardware profile tools (single schema & handler source for MCP).
	reg.Register(ToolDef{
		Name:        "hw_get",
		Description: "Look up hardware fingerprint profiles (public seed + local .karsi/hardware/) and compact verified summary.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"profile_id":  map[string]any{"type": "string"},
				"arch":        map[string]any{"type": "string"},
				"device_name": map[string]any{"type": "string"},
				"strict":      map[string]any{"type": "boolean", "description": "When true, enforce exact arch/device match and fail loudly on zero match."},
				"max_bytes":   map[string]any{"type": "integer", "default": 1200},
			},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		if cfg.Memory == nil {
			return nil, fmt.Errorf("memory store not configured")
		}
		var args struct {
			ProfileID  string `json:"profile_id"`
			Arch       string `json:"arch"`
			DeviceName string `json:"device_name"`
			Strict     bool   `json:"strict"`
			MaxBytes   int    `json:"max_bytes"`
		}
		if len(raw) > 0 {
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
		}
		pubDirs := cfg.PublicHardwareDirs
		if len(pubDirs) == 0 {
			pubDirs = []string{memory.DiscoverPublicHardwareDir("")}
		}
		if args.MaxBytes <= 0 {
			args.MaxBytes = 1200
		}
		if strings.TrimSpace(args.ProfileID) != "" {
			p, ok, err := cfg.Memory.GetHardwareProfile(args.ProfileID, pubDirs...)
			if err != nil {
				return nil, err
			}
			if !ok {
				return map[string]any{"found": false, "profile_id": args.ProfileID}, nil
			}
			return map[string]any{"found": true, "profile": p, "summary": p.CompactSummary(args.MaxBytes)}, nil
		}
		if strings.TrimSpace(args.Arch) != "" || strings.TrimSpace(args.DeviceName) != "" {
			fp := memory.EnvFingerprint{
				Hardware: memory.HardwareFingerprint{
					Arch:       args.Arch,
					DeviceName: args.DeviceName,
				},
			}
			if args.Strict {
				p, err := cfg.Memory.MatchHardwareProfileExact(fp, pubDirs...)
				if err != nil {
					return nil, err
				}
				return map[string]any{"found": true, "strict": true, "profile": p, "summary": p.CompactSummary(args.MaxBytes)}, nil
			}
			p, ok, err := cfg.Memory.MatchHardwareProfile(fp, pubDirs...)
			if err != nil {
				return nil, err
			}
			if !ok {
				return map[string]any{"found": false}, nil
			}
			return map[string]any{"found": true, "profile": p, "summary": p.CompactSummary(args.MaxBytes)}, nil
		}
		profiles, err := cfg.Memory.ListHardwareProfiles(pubDirs...)
		if err != nil {
			return nil, err
		}
		return map[string]any{"profiles": profiles}, nil
	})

	reg.Register(ToolDef{
		Name:        "hw_record",
		Description: "Record a measured hardware metric or qualitative quirk/cliff finding. Verified entries require episode_id or raw_evidence (archived as an L2 benchmark episode).",
		Annotations: StateToolAnnotations(false),
		Parameters: map[string]any{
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
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		if cfg.Memory == nil {
			return nil, fmt.Errorf("memory store not configured")
		}
		var args struct {
			ProfileID   string  `json:"profile_id"`
			Kind        string  `json:"kind"`
			Key         string  `json:"key"`
			Value       float64 `json:"value"`
			Unit        string  `json:"unit"`
			Scope       string  `json:"scope"`
			Method      string  `json:"method"`
			Status      string  `json:"status"`
			Category    string  `json:"category"`
			Summary     string  `json:"summary"`
			Notes       string  `json:"notes"`
			EpisodeID   string  `json:"episode_id"`
			RawEvidence string  `json:"raw_evidence"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, err
		}
		epID := strings.TrimSpace(args.EpisodeID)
		if epID == "" && strings.TrimSpace(args.RawEvidence) != "" {
			autoID := fmt.Sprintf("hw-%d", time.Now().UTC().UnixNano())
			sum := args.Summary
			if sum == "" {
				sum = fmt.Sprintf("hardware %s %s", args.Kind, args.Key)
			}
			ep, err := cfg.Memory.AppendEpisode(memory.EpisodeInput{
				ID:      autoID,
				Kind:    "benchmark",
				Summary: sum,
				Content: args.RawEvidence,
			})
			if err != nil {
				return nil, err
			}
			epID = ep.ID
		}
		switch strings.ToLower(strings.TrimSpace(args.Kind)) {
		case "metric":
			p, err := cfg.Memory.RecordHardwareMetric(args.ProfileID, nil, memory.HardwareMetric{
				Key:       args.Key,
				Value:     args.Value,
				Unit:      args.Unit,
				Scope:     args.Scope,
				Method:    args.Method,
				Status:    args.Status,
				EpisodeID: epID,
				Notes:     args.Notes,
			})
			if err != nil {
				return nil, err
			}
			return map[string]any{"saved": true, "profile_id": p.ID, "episode_id": epID, "summary": p.CompactSummary(800)}, nil
		case "finding":
			p, err := cfg.Memory.RecordHardwareFinding(args.ProfileID, nil, memory.HardwareFinding{
				Category:  args.Category,
				Summary:   args.Summary,
				Scope:     args.Scope,
				Status:    args.Status,
				EpisodeID: epID,
				Evidence:  args.RawEvidence,
			})
			if err != nil {
				return nil, err
			}
			return map[string]any{"saved": true, "profile_id": p.ID, "episode_id": epID, "summary": p.CompactSummary(800)}, nil
		default:
			return nil, fmt.Errorf("unsupported hw_record kind %q (expected metric or finding)", args.Kind)
		}
	})

	return reg
}

func buildReadHashlinesResult(src, fileName string, reqStart, reqEnd, maxWindow int) any {
	sourceArg := "source=<same source>" // every call names its source again: the server keeps none
	if fileName != "" {
		sourceArg = fmt.Sprintf("path=%q", fileName)
	}
	totalLines := 0
	if src != "" {
		totalLines = len(strings.Split(strings.TrimSuffix(src, "\n"), "\n"))
	}
	// Oversized object auto-outline downgrade when caller omits both start_line and end_line.
	if totalLines > maxWindow && reqStart <= 0 && reqEnd <= 0 {
		if fileName == "" {
			if patch.IsPython(src) {
				fileName = "kernel.py"
			} else {
				fileName = "kernel.cu"
			}
		}
		const headPreview, tailPreview = 24, 16
		tailStart := max(headPreview+1, totalLines-tailPreview+1)
		out := map[string]any{
			"lines":                 patch.FormatHashlines(src, 1, headPreview),
			"tail_lines":            patch.FormatHashlines(src, tailStart, totalLines),
			"start_line":            1,
			"end_line":              headPreview,
			"total_lines":           totalLines,
			"truncated":             true,
			"next_start_line":       headPreview + 1,
			"downgraded_to_outline": true,
		}
		exStart, exEnd, symCount := 1, min(totalLines, maxWindow), 0
		if g, err := codeslice.BuildFromSources(".", map[string]string{fileName: src}); err == nil {
			rep := g.Outline()
			out["outline"] = rep
			symCount = rep.SymbolCount
			found := false
			for _, f := range rep.Files {
				for _, sym := range f.Symbols {
					if !sym.Protected && sym.StartLine > 0 {
						exStart = sym.StartLine
						exEnd = min(sym.EndLine, sym.StartLine+maxWindow-1)
						found = true
						break
					}
				}
				if found {
					break
				}
			}
		}
		hint := fmt.Sprintf(
			"Source has %d lines (> %d-line window), auto-downgraded to symbol outline (%d symbols) plus lines 1..%d and %d..%d preview. To read an editable symbol with hash anchors, pass explicit bounds: read_hashlines(%s, start_line=%d, end_line=%d)",
			totalLines, maxWindow, symCount, headPreview, tailStart, totalLines, sourceArg, exStart, exEnd,
		)
		return WithHints(out, hint)
	}

	start := max(1, reqStart)
	end := reqEnd
	truncated := false
	if totalLines > 0 {
		if end <= 0 || end > totalLines {
			end = totalLines
		}
		if end-start+1 > maxWindow {
			end = min(totalLines, start+maxWindow-1)
			truncated = end < totalLines
		}
	}
	out := map[string]any{
		"lines":       patch.FormatHashlines(src, start, end),
		"start_line":  start,
		"end_line":    end,
		"total_lines": totalLines,
	}
	if truncated {
		out["truncated"] = true
		out["next_start_line"] = end + 1
		hint := fmt.Sprintf(
			"Returned lines %d..%d of %d (%d lines remaining). If the target section lies further down, fetch the next slice: read_hashlines(%s, start_line=%d, end_line=%d)",
			start, end, totalLines, totalLines-end, sourceArg, end+1, min(totalLines, end+maxWindow),
		)
		return WithHints(out, hint)
	}
	return out
}
