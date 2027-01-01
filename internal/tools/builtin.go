package tools

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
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
}

// Active returns the source that the next edit applies to: the broken candidate on a repair, else the parent.
func (s SourceSnapshot) Active() string {
	if s.BrokenSource != "" {
		return s.BrokenSource
	}
	return s.ParentSource
}

// BuiltinConfig wires L0/L1 deterministic primitives into the shared L2 tool registry.
type BuiltinConfig struct {
	Verifier             *verify.Client
	Memory               *memory.Store
	Adapter              *adapter.Runner
	KBDir                string
	PublicHardwareDirs   []string
	Policy               *verify.PreflightPolicy
	ArchSpec             *verify.ArchSpec
	EvolvedRules         []harness.VerifierRule
	AllowWholeFile       bool
	SkipT0               bool
	LockKernelSignatures bool
	OmitHashlineEdits    bool
	MaxEdits             int
	MaxReplaceBytes      int
	ProtectedPatterns    []string
	SourceProvider       func() SourceSnapshot
	Campaigns            CampaignOps
	ResolvePath          func(string) (string, error)
	ResolveReadPath      func(string) (string, error)
	Confine              func(...*string) error
	Attempts             AttemptReader // nil: recall finds notes and episodes only
	ScopeResolver        func(campaignID string) (CampaignScope, error)
	KBScopeResolver      func(campaignID string) (kb.SearchOptions, error)
	MemoryOpener         func(sc CampaignScope) (*memory.Store, func(), error)
	ScreenDefaults       func(*funnel.ScreenConfig)
}

func (cfg BuiltinConfig) artifactResolver(campaignID string) ArtifactResolver {
	return ArtifactResolver{
		Campaigns:       cfg.Campaigns,
		CampaignID:      campaignID,
		ResolvePath:     cfg.ResolvePath,
		ResolveReadPath: cfg.ResolveReadPath,
	}
}

func (cfg BuiltinConfig) resolveScope(campaignID string) (CampaignScope, error) {
	if cfg.ScopeResolver != nil {
		return cfg.ScopeResolver(campaignID)
	}
	return CampaignScope{
		ArchSpec:             cfg.ArchSpec,
		LintPolicy:           cfg.Policy,
		EvolvedRules:         cfg.EvolvedRules,
		ProtectedPatterns:    cfg.ProtectedPatterns,
		SkipT0:               cfg.SkipT0,
		LockKernelSignatures: cfg.LockKernelSignatures,
		KBDir:                cfg.KBDir,
	}, nil
}

func (cfg BuiltinConfig) resolveKBScope(campaignID string) (kb.SearchOptions, error) {
	if cfg.KBScopeResolver != nil {
		return cfg.KBScopeResolver(campaignID)
	}
	return kb.SearchOptions{}, nil
}

func (cfg BuiltinConfig) openMemory(sc CampaignScope) (*memory.Store, func(), error) {
	if cfg.MemoryOpener != nil {
		return cfg.MemoryOpener(sc)
	}
	return cfg.Memory, func() {}, nil
}

func (cfg BuiltinConfig) publicHardwareDirs(sc CampaignScope) []string {
	if sc.HardwareDir != "" {
		return []string{memory.DiscoverPublicHardwareDir(sc.HardwareDir)}
	}
	if len(cfg.PublicHardwareDirs) > 0 {
		return cfg.PublicHardwareDirs
	}
	return []string{memory.DiscoverPublicHardwareDir("")}
}

func (cfg BuiltinConfig) confinePaths(paths ...*string) error {
	if cfg.Confine != nil {
		return cfg.Confine(paths...)
	}
	return nil
}

// NewBuiltinRegistry builds the unified L2 shared tool set (all 14 non-campaign tools)
// delegated by MCP and shared with CLI subcommands.
func NewBuiltinRegistry(cfg BuiltinConfig) *Registry {
	reg := NewRegistry()

	registerWorkflowAndMemoryTools(reg, cfg)
	registerDiagTools(reg, cfg)

	lintDesc := "Zero-GPU preflight: apply SEARCH/REPLACE edits, hashline_edits, param_overrides, or full-file candidate_source in memory, verify protected regions and delimiter balance, and run karsi-verify T0 kernel lint (KP01-KP59 + campaign rules). Use before risky multi-hunk rewrites or to test autofix=true at 0 quota."
	lintProps := map[string]any{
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
		"source":     map[string]any{"type": "string", "description": "Inline source text; wins over path."},
		"file_path":  map[string]any{"type": "string"},
	}
	if cfg.ResolvePath != nil {
		lintProps["path"] = map[string]any{"type": "string", "description": "Working file path or candidate ref (\"parent\", \"best\", \"root\", or submission ID; defaults to active campaign parent when source and path are omitted)."}
		lintProps["campaign"] = map[string]any{"type": "string", "description": "Default: the active campaign."}
		delete(lintProps, "file_path")
	}
	if cfg.OmitHashlineEdits {
		delete(lintProps, "hashline_edits")
		lintDesc = strings.Replace(lintDesc, "hashline_edits, ", "", 1)
	}

	reg.Register(ToolDef{
		Name:        "lint_and_check_patch",
		Description: lintDesc,
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type":       "object",
			"properties": lintProps,
		},
	}, func(ctx context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			CandidateSource string             `json:"candidate_source"`
			Edits           []patch.EditOp     `json:"edits"`
			HashlineEdits   []patch.HashlineOp `json:"hashline_edits"`
			ParamOverrides  ParamValues        `json:"param_overrides"`
			AutoFix         bool               `json:"autofix"`
			Diagnostic      string             `json:"diagnostic"`
			Source          string             `json:"source"`
			Path            string             `json:"path"`
			FilePath        string             `json:"file_path"`
			Campaign        string             `json:"campaign"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, fmt.Errorf("invalid lint_and_check_patch arguments: %w", err)
		}
		effCfg := cfg
		var snap SourceSnapshot
		if cfg.SourceProvider != nil {
			snap = cfg.SourceProvider()
		}
		if cfg.ScopeResolver != nil {
			sc, err := cfg.resolveScope(args.Campaign)
			if err != nil {
				return nil, err
			}
			effCfg.Policy = sc.LintPolicy
			effCfg.ArchSpec = sc.ArchSpec
			effCfg.EvolvedRules = sc.EvolvedRules
			effCfg.ProtectedPatterns = sc.ProtectedPatterns
			effCfg.SkipT0 = sc.SkipT0
			effCfg.LockKernelSignatures = sc.LockKernelSignatures
			campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
			parentSrc, resolvedFile, rerr := cfg.artifactResolver(campID).ResolveSource(ctx, args.Source, args.Path, campID != "")
			if rerr != nil {
				return nil, rerr
			}
			if parentSrc != "" {
				snap.ParentSource = parentSrc
				snap.BrokenSource = ""
			}
			if resolvedFile != "" {
				snap.FilePath = resolvedFile
			}
		} else {
			if strings.TrimSpace(args.Source) != "" {
				snap.ParentSource = args.Source
				snap.BrokenSource = ""
			}
			if strings.TrimSpace(args.FilePath) != "" {
				snap.FilePath = args.FilePath
			}
		}
		res := LintAndCheckPatch(effCfg.Verifier, LintPatchRequest{
			ParentSource:         snap.ParentSource,
			BrokenSource:         snap.BrokenSource,
			FilePath:             snap.FilePath,
			CandidateSource:      args.CandidateSource,
			Edits:                args.Edits,
			HashlineEdits:        args.HashlineEdits,
			ParamOverrides:       args.ParamOverrides,
			AutoFix:              args.AutoFix,
			Diagnostic:           args.Diagnostic,
			AllowWholeFile:       effCfg.AllowWholeFile,
			SkipT0:               effCfg.SkipT0,
			LockKernelSignatures: effCfg.LockKernelSignatures,
			MaxEdits:             effCfg.MaxEdits,
			MaxReplaceBytes:      effCfg.MaxReplaceBytes,
			ProtectedPatterns:    effCfg.ProtectedPatterns,
			Policy:               effCfg.Policy,
			ArchSpec:             effCfg.ArchSpec,
			EvolvedRules:         effCfg.EvolvedRules,
		})
		return res.ToolSummary(), nil
	})

	const maxReadHashlines = 120
	hashProps := map[string]any{
		"start_line": map[string]any{"type": "integer", "default": 1},
		"end_line":   map[string]any{"type": "integer", "default": 0},
		"source":     map[string]any{"type": "string", "description": "Inline source text; wins over path."},
		"file_path":  map[string]any{"type": "string"},
	}
	if cfg.ResolvePath != nil {
		hashProps["path"] = map[string]any{"type": "string", "description": "Working file path or candidate ref (\"parent\", \"best\", \"root\", or submission ID; defaults to active campaign parent when source and path are omitted)."}
		hashProps["campaign"] = map[string]any{"type": "string", "description": "Default: the active campaign."}
		delete(hashProps, "file_path")
	}
	reg.Register(ToolDef{
		Name:        "read_hashlines",
		Description: "Return <=120 source lines prefixed with `<line>#<hash>| ` anchors for exact hashline_edits. Omitting start_line/end_line on >120-line files returns a symbol outline (names + line spans) plus head/tail preview.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type":       "object",
			"properties": hashProps,
		},
	}, func(ctx context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			StartLine int    `json:"start_line"`
			EndLine   int    `json:"end_line"`
			Source    string `json:"source"`
			Path      string `json:"path"`
			FilePath  string `json:"file_path"`
			Campaign  string `json:"campaign"`
		}
		if len(raw) > 0 {
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, fmt.Errorf("invalid read_hashlines arguments: %w", err)
			}
		}
		src := args.Source
		fileName := cmp.Or(args.FilePath, args.Path)
		if cfg.ScopeResolver != nil {
			var sc CampaignScope
			ar := cfg.artifactResolver("")
			trimmedPath := strings.TrimSpace(args.Path)
			shouldLoadScope := strings.TrimSpace(args.Campaign) != "" ||
				(args.Source == "" && (trimmedPath == "" || (!strings.ContainsAny(trimmedPath, `/\`) && !ar.LocalFileExists(trimmedPath))))
			if shouldLoadScope {
				var serr error
				sc, serr = cfg.resolveScope(args.Campaign)
				if serr != nil {
					return nil, serr
				}
			}
			campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
			resolvedSrc, resolvedFile, rerr := cfg.artifactResolver(campID).ResolveSource(ctx, args.Source, args.Path, sc.CampaignID != "")
			if rerr != nil {
				return nil, rerr
			}
			src = resolvedSrc
			if resolvedFile != "" {
				fileName = resolvedFile
			}
		} else if cfg.SourceProvider != nil {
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

	hwGetProps := map[string]any{
		"profile_id":  map[string]any{"type": "string"},
		"arch":        map[string]any{"type": "string", "description": "Default: the active campaign's arch. \"all\" lists every profile."},
		"device_name": map[string]any{"type": "string"},
		"strict":      map[string]any{"type": "boolean", "description": "When true, enforce exact arch/device match and fail loudly on zero match."},
		"max_bytes":   map[string]any{"type": "integer", "default": hwGetDefaultBytes, "description": "Limit of the whole reply. The full profile is added when it fits."},
	}
	if cfg.ScopeResolver != nil {
		hwGetProps["campaign"] = map[string]any{"type": "string", "description": "Default: the active campaign."}
	}
	reg.Register(ToolDef{
		Name:        "hw_get",
		Description: "Look up hardware fingerprint profiles (public seed + local .karsi/hardware/) and compact verified summary: measured limits, cliffs, toolchain traps.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type":       "object",
			"properties": hwGetProps,
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			ProfileID  string `json:"profile_id"`
			Arch       string `json:"arch"`
			DeviceName string `json:"device_name"`
			Strict     bool   `json:"strict"`
			MaxBytes   int    `json:"max_bytes"`
			Campaign   string `json:"campaign"`
		}
		if len(raw) > 0 {
			if err := json.Unmarshal(raw, &args); err != nil {
				return nil, err
			}
		}
		var sc CampaignScope
		if cfg.ScopeResolver != nil {
			var err error
			sc, err = cfg.resolveScope(args.Campaign)
			if err != nil {
				if args.Campaign != "" || !errors.Is(err, ErrAmbiguousCampaign) {
					return nil, err
				}
				sc = CampaignScope{}
			}
		}
		mem, closeMem, merr := cfg.openMemory(sc)
		if merr != nil {
			return nil, merr
		}
		defer closeMem()
		pubDirs := cfg.publicHardwareDirs(sc)
		if args.MaxBytes <= 0 {
			args.MaxBytes = hwGetDefaultBytes
		}
		listAll := strings.EqualFold(strings.TrimSpace(args.Arch), "all")
		if listAll {
			args.Arch = ""
		} else if args.ProfileID == "" && args.Arch == "" && args.DeviceName == "" && sc.ArchSpec != nil {
			args.Arch = sc.ArchSpec.Name
		}
		if strings.TrimSpace(args.ProfileID) != "" {
			p, ok, err := mem.GetHardwareProfile(args.ProfileID, pubDirs...)
			if err != nil {
				return nil, err
			}
			if !ok {
				return hardwareMiss(mem, map[string]any{"found": false, "profile_id": args.ProfileID}, pubDirs)
			}
			return hardwareReply(p, false, args.MaxBytes)
		}
		if strings.TrimSpace(args.Arch) != "" || strings.TrimSpace(args.DeviceName) != "" {
			fp := memory.EnvFingerprint{
				Hardware: memory.HardwareFingerprint{
					Arch:       args.Arch,
					DeviceName: args.DeviceName,
				},
			}
			if args.Strict {
				p, err := mem.MatchHardwareProfileExact(fp, pubDirs...)
				if err != nil {
					return nil, err
				}
				return hardwareReply(p, true, args.MaxBytes)
			}
			p, ok, err := mem.MatchHardwareProfile(fp, pubDirs...)
			if err != nil {
				return nil, err
			}
			if !ok {
				return hardwareMiss(mem, map[string]any{"found": false, "arch": args.Arch}, pubDirs)
			}
			return hardwareReply(p, false, args.MaxBytes)
		}
		profiles, err := mem.ListHardwareProfiles(pubDirs...)
		if err != nil {
			return nil, err
		}
		return map[string]any{"profiles": hardwareIndex(profiles)}, nil
	})

	hwRecProps := map[string]any{
		"profile_id":   map[string]any{"type": "string", "description": "Default: the profile of the active campaign's chip. A public profile keeps its entries; yours are added."},
		"arch":         map[string]any{"type": "string", "description": "Chip of a new profile (default: the active campaign's arch)."},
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
	}
	if cfg.ScopeResolver != nil {
		hwRecProps["campaign"] = map[string]any{"type": "string", "description": "Default: the active campaign."}
	}
	reg.Register(ToolDef{
		Name:        "hw_record",
		Description: "Record a measured hardware metric or qualitative quirk/cliff finding. Verified entries require episode_id or raw_evidence (archived as an L2 benchmark episode).",
		Annotations: StateToolAnnotations(false),
		Parameters: map[string]any{
			"type":       "object",
			"properties": hwRecProps,
			"required":   []string{"kind"},
		},
	}, func(_ context.Context, raw json.RawMessage) (any, error) {
		var args struct {
			ProfileID   string   `json:"profile_id"`
			Arch        string   `json:"arch"`
			Kind        string   `json:"kind"`
			Key         string   `json:"key"`
			Value       *float64 `json:"value"`
			Unit        string   `json:"unit"`
			Scope       string   `json:"scope"`
			Method      string   `json:"method"`
			Status      string   `json:"status"`
			Category    string   `json:"category"`
			Summary     string   `json:"summary"`
			Notes       string   `json:"notes"`
			EpisodeID   string   `json:"episode_id"`
			RawEvidence string   `json:"raw_evidence"`
			Campaign    string   `json:"campaign"`
		}
		if err := json.Unmarshal(raw, &args); err != nil {
			return nil, err
		}
		// A refused record must leave no evidence behind, so the checks come before the first write.
		kind := strings.ToLower(strings.TrimSpace(args.Kind))
		switch {
		case kind != "metric" && kind != "finding":
			return nil, fmt.Errorf("unsupported hw_record kind %q (expected metric or finding)", args.Kind)
		case kind == "metric" && (strings.TrimSpace(args.Key) == "" || args.Value == nil):
			return nil, errors.New("a metric needs a key and a value")
		case kind == "finding" && strings.TrimSpace(args.Summary) == "":
			return nil, errors.New("a finding needs a summary")
		}
		var sc CampaignScope
		if cfg.ScopeResolver != nil {
			var err error
			if sc, err = cfg.resolveScope(args.Campaign); err != nil {
				return nil, err
			}
		}
		mem, closeMem, merr := cfg.openMemory(sc)
		if merr != nil {
			return nil, merr
		}
		defer closeMem()
		if mem == nil {
			return nil, fmt.Errorf("memory store not configured")
		}
		pubDirs := cfg.publicHardwareDirs(sc)
		if strings.TrimSpace(args.Arch) == "" && sc.ArchSpec != nil {
			args.Arch = sc.ArchSpec.Name
		}
		profileID, fp, err := hardwareRecordTarget(mem, args.ProfileID, args.Arch, pubDirs)
		if err != nil {
			return nil, err
		}
		sum := args.Summary
		if sum == "" {
			sum = fmt.Sprintf("hardware %s %s", args.Kind, args.Key)
		}
		epID, err := mem.ArchiveHardwareEvidence(args.EpisodeID, args.RawEvidence, sum)
		if err != nil {
			return nil, err
		}
		if kind == "metric" {
			p, err := mem.RecordHardwareMetric(profileID, fp, memory.HardwareMetric{
				Key:       args.Key,
				Value:     *args.Value,
				Unit:      args.Unit,
				Scope:     args.Scope,
				Method:    args.Method,
				Status:    args.Status,
				EpisodeID: epID,
				Notes:     args.Notes,
			}, pubDirs...)
			if err != nil {
				return nil, err
			}
			return hardwareRecordReply(mem, p, epID, args.Status, pubDirs)
		}
		p, err := mem.RecordHardwareFinding(profileID, fp, memory.HardwareFinding{
			Category:  args.Category,
			Summary:   args.Summary,
			Scope:     args.Scope,
			Status:    args.Status,
			EpisodeID: epID,
			Evidence:  args.RawEvidence,
		}, pubDirs...)
		if err != nil {
			return nil, err
		}
		return hardwareRecordReply(mem, p, epID, args.Status, pubDirs)
	})

	return reg
}
