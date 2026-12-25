package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// SourceSnapshot provides the active source context for tools that inspect or patch code.
type SourceSnapshot struct {
	ParentSource string
	BrokenSource string
	FilePath     string
	// ProtectBase is the source whose protected regions every draft must keep (default: ParentSource).
	ProtectBase string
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
	Verifier           *verify.Client
	Memory             *memory.Store
	KB                 *kb.Store
	KBScope            kb.SearchOptions // backend and arch limits that apply to every kb_search
	PublicHardwareDirs []string
	Policy             *verify.PreflightPolicy
	ArchSpec           *verify.ArchSpec
	EvolvedRules       []harness.VerifierRule
	DefaultAutoFix     bool
	AllowWholeFile     bool
	MaxEdits           int
	MaxReplaceBytes    int
	ProtectedPatterns  []string
	SourceProvider     func() SourceSnapshot
	// OnPatchChecked is invoked on every lint_and_check_patch call (e.g. to cache the verified patch).
	OnPatchChecked func(res LintPatchResult, edits []patch.EditOp, overrides map[string]string)
	// Optional GPU execution and live profiling callbacks injected by upper layers (keeps L1 decoupled).
	QuickEvalFn     func(ctx context.Context, source string, cases []int) (any, error)
	ProfileKernelFn func(ctx context.Context, source string, cases []int, backend string) (any, error)
	// OnSubmit is invoked when the agent explicitly submits its finalized candidate in a GPU tool loop.
	OnSubmit func(hypothesis, family string)
}

// SessionTracker records the latest lint_and_check_patch call in a micro-loop.
type SessionTracker struct {
	mu        sync.Mutex
	Calls     int
	HasPassed bool
	Last      LintPatchResult
	LastEdits []patch.EditOp
	LastOvr   map[string]string
}

// Record stores the latest check result safely across goroutines.
func (t *SessionTracker) Record(res LintPatchResult, edits []patch.EditOp, overrides map[string]string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.Calls++
	t.Last = res
	t.LastEdits = append([]patch.EditOp{}, edits...)
	if len(overrides) > 0 {
		t.LastOvr = make(map[string]string, len(overrides))
		for k, v := range overrides {
			t.LastOvr[k] = v
		}
	} else {
		t.LastOvr = nil
	}
	if res.OK {
		t.HasPassed = true
	}
}

// Snapshot returns a copy of the tracker state.
func (t *SessionTracker) snapshot() (calls int, passed bool, last LintPatchResult, edits []patch.EditOp, ovr map[string]string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	edits = append([]patch.EditOp{}, t.LastEdits...)
	if len(t.LastOvr) > 0 {
		ovr = make(map[string]string, len(t.LastOvr))
		for k, v := range t.LastOvr {
			ovr[k] = v
		}
	}
	return t.Calls, t.HasPassed, t.Last, edits, ovr
}

// NewBuiltinRegistry builds the unified L1 tool set used by both orchestrate and MCP.
func NewBuiltinRegistry(cfg BuiltinConfig) *Registry {
	reg := NewRegistry()

	// 1. lint_and_check_patch — single most valuable tool for weak models.
	reg.Register(ToolDef{
		Name:        "lint_and_check_patch",
		Description: "Apply SEARCH/REPLACE edits, hashline_edits, param_overrides, or full-file candidate_source (when allowed) in memory, verify protected regions and delimiter balance, and run karsi-verify lint kernel.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"candidate_source": map[string]any{
					"type":        "string",
					"description": "Optional full rewritten kernel source (allowed in interactive GPU tool-loop mode).",
				},
				"edits": map[string]any{
					"type":        "array",
					"description": "Ordered search/replace operations against the active source.",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"search":  map[string]any{"type": "string"},
							"replace": map[string]any{"type": "string"},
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
				"hypothesis": map[string]any{"type": "string"},
				"family":     map[string]any{"type": "string"},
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
			ParamOverrides  map[string]string  `json:"param_overrides"`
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
			ParentSource:      snap.ParentSource,
			BrokenSource:      snap.BrokenSource,
			ProtectBase:       snap.ProtectBase,
			FilePath:          snap.FilePath,
			CandidateSource:   args.CandidateSource,
			Edits:             args.Edits,
			HashlineEdits:     args.HashlineEdits,
			ParamOverrides:    args.ParamOverrides,
			AutoFix:           autoFix,
			Diagnostic:        args.Diagnostic,
			AllowWholeFile:    cfg.AllowWholeFile,
			MaxEdits:          cfg.MaxEdits,
			MaxReplaceBytes:   cfg.MaxReplaceBytes,
			ProtectedPatterns: cfg.ProtectedPatterns,
			Policy:            cfg.Policy,
			ArchSpec:          cfg.ArchSpec,
			EvolvedRules:      cfg.EvolvedRules,
		})
		if cfg.OnPatchChecked != nil {
			cfg.OnPatchChecked(res, args.Edits, args.ParamOverrides)
		}
		return res.ToolSummary(), nil
	})

	// 1b. read_hashlines — compact content-hash-anchored source reader for weak models.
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

	// 2. lint — raw kernel/memory/ledger lint via Rust core.
	if cfg.Verifier != nil {
		reg.Register(ToolDef{
			Name:        "lint",
			Description: "Run unified Rust linter on kernel source, memory note, or 11-column TSV ledger.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"domain":  map[string]any{"type": "string", "enum": []string{"kernel", "memory", "ledger"}},
					"content": map[string]any{"type": "string"},
				},
				"required": []string{"domain", "content"},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				Domain  string `json:"domain"`
				Content string `json:"content"`
			}
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
			switch args.Domain {
			case "kernel":
				return cfg.Verifier.LintKernel(args.Content, verify.PolicyWithArch(cfg.Policy, cfg.ArchSpec))
			case "memory":
				return cfg.Verifier.LintMemory(args.Content, verify.MemoryLintConfig{})
			case "ledger":
				return cfg.Verifier.LintLedger(args.Content, 0, 0)
			default:
				return nil, fmt.Errorf("unsupported lint domain %q", args.Domain)
			}
		})

		reg.Register(ToolDef{
			Name:        "diag_compiler",
			Description: "Compress ptxas/LLVM/HIP/MACA compiler stderr into a deduplicated <=15-line digest.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"stderr":     map[string]any{"type": "string"},
					"max_errors": map[string]any{"type": "integer", "default": 8},
				},
				"required": []string{"stderr"},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				Stderr    string `json:"stderr"`
				MaxErrors int    `json:"max_errors"`
			}
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
			if args.MaxErrors <= 0 {
				args.MaxErrors = 8
			}
			return cfg.Verifier.ParseCompilerDiag(args.Stderr, args.MaxErrors)
		})

		reg.Register(ToolDef{
			Name:        "diag_resource_diff",
			Description: "Diff compiler register/smem/spill usage and occupancy between control and candidate logs.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"control_stderr":    map[string]any{"type": "string"},
					"candidate_stderr":  map[string]any{"type": "string"},
					"threads_per_block": map[string]any{"type": "integer"},
					"grid_ctas":         map[string]any{"type": "integer"},
				},
				"required": []string{"control_stderr", "candidate_stderr"},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				ControlStderr   string  `json:"control_stderr"`
				CandidateStderr string  `json:"candidate_stderr"`
				ThreadsPerBlock *uint64 `json:"threads_per_block"`
				GridCTAs        *uint64 `json:"grid_ctas"`
			}
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
			return cfg.Verifier.DiffCompilerResources(args.ControlStderr, args.CandidateStderr, cfg.ArchSpec, args.ThreadsPerBlock, args.GridCTAs)
		})

		reg.Register(ToolDef{
			Name:        "diag_numerical",
			Description: "Classify correctness/numerical failures from check stderr and/or sample vectors.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"check_stderr":     map[string]any{"type": "string"},
					"actual":           map[string]any{"type": "array", "items": map[string]any{"type": "number"}},
					"expected":         map[string]any{"type": "array", "items": map[string]any{"type": "number"}},
					"target_warp_size": map[string]any{"type": "integer"},
				},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var req verify.NumericalDiagRequest
			if err := json.Unmarshal(raw, &req); err != nil {
				return nil, err
			}
			return cfg.Verifier.DiagnoseNumerical(req)
		})
	}

	// 3. code_outline / code_slice — targeted symbol slicing under strict byte budgets.
	reg.Register(ToolDef{
		Name:        "code_outline",
		Description: "Build a symbol/include outline and protected-range map for a kernel file, directory, or active source.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string"},
			},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			Path string `json:"path"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, err
		}
		g, err := buildGraph(args.Path, cfg.SourceProvider)
		if err != nil {
			return nil, err
		}
		return g.Outline(), nil
	})

	reg.Register(ToolDef{
		Name:        "code_slice",
		Description: "Extract targeted kernel symbols, call paths, and caller blast radius under a strict byte budget.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path":      map[string]any{"type": "string"},
				"symbol":    map[string]any{"type": "string"},
				"query":     map[string]any{"type": "string"},
				"depth":     map[string]any{"type": "integer", "default": 1},
				"max_bytes": map[string]any{"type": "integer", "default": 3600},
			},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			Path     string `json:"path"`
			Symbol   string `json:"symbol"`
			Query    string `json:"query"`
			Depth    int    `json:"depth"`
			MaxBytes int    `json:"max_bytes"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, err
		}
		g, err := buildGraph(args.Path, cfg.SourceProvider)
		if err != nil {
			return nil, err
		}
		if args.MaxBytes <= 0 {
			args.MaxBytes = codeslice.DefaultSliceMaxBytes
		}
		return g.Slice(codeslice.SliceOptions{
			Symbol:   args.Symbol,
			Query:    args.Query,
			Depth:    args.Depth,
			MaxBytes: args.MaxBytes,
		}), nil
	})

	// 4. Optional memory/KB lookup tools.
	if cfg.Memory != nil {
		reg.Register(ToolDef{
			Name:        "closed_index",
			Description: "Query mechanism_family x case priced coverage matrix from L2 episodes.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"case":        map[string]any{"type": "string"},
					"family":      map[string]any{"type": "string"},
					"closed_only": map[string]any{"type": "boolean"},
				},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var opts memory.ClosedIndexOptions
			if err := json.Unmarshal(raw, &opts); err != nil {
				return nil, err
			}
			return cfg.Memory.ClosedIndex(opts)
		})

		reg.Register(ToolDef{
			Name:        "hw_get",
			Description: "Look up hardware fingerprint profiles (public seed + local .karsi-memory/hardware/) and compact verified summary.",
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
	}
	if cfg.KB != nil {
		reg.Register(ToolDef{
			Name:        "kb_search",
			Description: "Search read-only hardware constraint and Kernel Zoo cards with strict arch/wave/signal veto and compact decision summaries (use kb_get for full card).",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":             map[string]any{"type": "string"},
					"limit":             map[string]any{"type": "integer", "default": 3},
					"max_snippet_runes": map[string]any{"type": "integer", "default": kb.CompactSearchSnippetRunes},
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
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				Query           string   `json:"query"`
				Limit           int      `json:"limit"`
				MaxSnippetRunes int      `json:"max_snippet_runes"`
				Arch            string   `json:"arch"`
				WaveMode        string   `json:"wave_mode"`
				Stage           string   `json:"stage"`
				DominantBound   string   `json:"dominant_bound"`
				ActiveSignals   []string `json:"active_signals"`
				ExcludeBackends []string `json:"exclude_backends"`
				PreferBackends  []string `json:"prefer_backends"`
				IndexOnly       bool     `json:"index_only"`
			}
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
			if args.Limit <= 0 {
				args.Limit = 3
			}
			maxRunes := args.MaxSnippetRunes
			if maxRunes <= 0 {
				maxRunes = kb.CompactSearchSnippetRunes
			}
			scope := cfg.KBScope
			if len(args.PreferBackends) == 0 {
				args.PreferBackends = scope.PreferBackends
			}
			if args.Arch == "" {
				args.Arch = scope.RequireArch
			}
			if args.WaveMode == "" {
				args.WaveMode = scope.RequireWaveMode
			}
			if args.Stage == "" {
				args.Stage = scope.Stage
			}
			if args.DominantBound == "" {
				args.DominantBound = scope.DominantBound
			}
			hits := cfg.KB.SearchWithOptions(args.Query, kb.SearchOptions{
				Limit:           args.Limit,
				MaxSnippetRunes: maxRunes,
				ExcludeBackends: append(slices.Clone(scope.ExcludeBackends), args.ExcludeBackends...),
				PreferBackends:  args.PreferBackends,
				RequireArch:     args.Arch,
				RequireWaveMode: args.WaveMode,
				Stage:           args.Stage,
				DominantBound:   args.DominantBound,
				ActiveSignals:   append(slices.Clone(scope.ActiveSignals), args.ActiveSignals...),
			})
			return kb.CompactSearchResponse(hits, args.IndexOnly), nil
		})

		reg.Register(ToolDef{
			Name:        "kb_get",
			Description: "Fetch the full untruncated KB card by ID (use after kb_search index mode so hardware/register constraints are never truncated).",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id": map[string]any{"type": "string"},
				},
				"required": []string{"id"},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				ID string `json:"id"`
			}
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
			if strings.TrimSpace(args.ID) == "" {
				return nil, fmt.Errorf("id is required")
			}
			card, ok := cfg.KB.Get(args.ID)
			if !ok {
				return map[string]any{"found": false, "error": fmt.Sprintf("kb card not found: %s", args.ID)}, nil
			}
			return map[string]any{"found": true, "card": card}, nil
		})
	}

	// 5. Optional GPU evaluation, profiling, and explicit submission tools (injected via callbacks).
	if cfg.QuickEvalFn != nil {
		reg.Register(ToolDef{
			Name:        "quick_eval",
			Description: "Compile, check correctness, and time the current draft kernel (or explicit source) across selected or all cases. Returns per-case latencies and speedups, objective_speedup (what the search selects by), and exact error stderr on failure. Evaluate all cases before you submit: a result on some cases never outranks one on all cases.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cases":  map[string]any{"type": "array", "items": map[string]any{"type": "integer"}, "description": "Optional case IDs to evaluate (omit for all cases)."},
					"source": map[string]any{"type": "string", "description": "Optional explicit kernel source (defaults to active draft/parent)."},
				},
			},
		}, func(ctx context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				Cases  []int  `json:"cases"`
				Source string `json:"source"`
			}
			if len(raw) > 0 {
				if err := json.Unmarshal(raw, &args); err != nil {
					return nil, fmt.Errorf("invalid quick_eval arguments: %w", err)
				}
			}
			var snap SourceSnapshot
			if cfg.SourceProvider != nil {
				snap = cfg.SourceProvider()
			}
			src := args.Source
			if strings.TrimSpace(src) == "" {
				src = snap.Active()
			}
			// Mandatory lint & protected-region check before running candidate code on GPU.
			lres := LintAndCheckPatch(cfg.Verifier, LintPatchRequest{
				ParentSource:      snap.ParentSource,
				ProtectBase:       snap.ProtectBase,
				FilePath:          snap.FilePath,
				CandidateSource:   src,
				AllowWholeFile:    true,
				ProtectedPatterns: cfg.ProtectedPatterns,
				Policy:            cfg.Policy,
				ArchSpec:          cfg.ArchSpec,
				EvolvedRules:      cfg.EvolvedRules,
			})
			if !lres.OK {
				return map[string]any{
					"passed":      false,
					"error_stage": "lint",
					"lint_result": lres.ToolSummary(),
				}, nil
			}
			return cfg.QuickEvalFn(ctx, src, args.Cases)
		})
	}
	if cfg.ProfileKernelFn != nil {
		reg.Register(ToolDef{
			Name:        "profile_kernel",
			Description: "Profile the current draft kernel (or explicit source) to inspect achieved bandwidth, SOL%, Triton launch metadata (warps/stages/LDS/waves_per_eu/regs), or hardware counters.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cases":   map[string]any{"type": "array", "items": map[string]any{"type": "integer"}, "description": "Optional case IDs to profile (omit for representative shapes)."},
					"backend": map[string]any{"type": "string", "description": "Optional profiler backend override (rocprofv3, ncu, nsys, mcprofiler, resident)."},
					"source":  map[string]any{"type": "string", "description": "Optional explicit kernel source (defaults to active draft/parent)."},
				},
			},
		}, func(ctx context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				Cases   []int  `json:"cases"`
				Backend string `json:"backend"`
				Source  string `json:"source"`
			}
			if len(raw) > 0 {
				if err := json.Unmarshal(raw, &args); err != nil {
					return nil, fmt.Errorf("invalid profile_kernel arguments: %w", err)
				}
			}
			src := args.Source
			if strings.TrimSpace(src) == "" && cfg.SourceProvider != nil {
				src = cfg.SourceProvider().Active()
			}
			return cfg.ProfileKernelFn(ctx, src, args.Cases, args.Backend)
		})
	}
	if cfg.QuickEvalFn != nil || cfg.ProfileKernelFn != nil {
		reg.Register(ToolDef{
			Name:        "submit_candidate",
			Description: "Finalize and submit the best validated draft from this tool micro-loop for full paired evaluation.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"hypothesis": map[string]any{"type": "string"},
					"family":     map[string]any{"type": "string"},
				},
			},
		}, func(_ context.Context, raw json.RawMessage) (any, error) {
			var args struct {
				Hypothesis string `json:"hypothesis"`
				Family     string `json:"family"`
			}
			if len(raw) > 0 {
				_ = json.Unmarshal(raw, &args)
			}
			if cfg.OnSubmit != nil {
				cfg.OnSubmit(args.Hypothesis, args.Family)
			}
			return map[string]any{"submitted": true, "hypothesis": args.Hypothesis, "family": args.Family}, nil
		})
	}

	return reg
}

func buildGraph(path string, provider func() SourceSnapshot) (*codeslice.Graph, error) {
	if strings.TrimSpace(path) != "" {
		return codeslice.Build(path)
	}
	if provider != nil {
		snap := provider()
		if snap.Active() != "" {
			name := snap.FilePath
			if name == "" {
				name = "kernel.cu"
			}
			return codeslice.BuildFromSources(".", map[string]string{name: snap.Active()})
		}
	}
	return nil, fmt.Errorf("path or active source is required")
}

func buildReadHashlinesResult(src, fileName string, reqStart, reqEnd, maxWindow int) any {
	totalLines := 0
	if src != "" {
		totalLines = len(strings.Split(strings.TrimSuffix(src, "\n"), "\n"))
	}
	// Oversized object auto-outline downgrade when caller omits both start_line and end_line.
	if totalLines > maxWindow && reqStart <= 0 && reqEnd <= 0 {
		if fileName == "" {
			fileName = "kernel.cu"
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
			"Source has %d lines (> %d-line window), auto-downgraded to symbol outline (%d symbols) plus lines 1..%d and %d..%d preview. To read an editable symbol with hash anchors, pass explicit bounds: read_hashlines(start_line=%d, end_line=%d)",
			totalLines, maxWindow, symCount, headPreview, tailStart, totalLines, exStart, exEnd,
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
			"Returned lines %d..%d of %d (%d lines remaining). If the target section lies further down, fetch the next slice: read_hashlines(start_line=%d, end_line=%d)",
			start, end, totalLines, totalLines-end, end+1, min(totalLines, end+maxWindow),
		)
		return WithHints(out, hint)
	}
	return out
}
