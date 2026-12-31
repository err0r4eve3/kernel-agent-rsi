package tools

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// LookupKBCardOrEpisode fetches a KB card by ID under holdout isolation, falling back to L2
// opt-* episodes in mem (when non-nil) under the same arch/holdout/ratchet constraints.
// Shared by both MCP kb_get and CLI `kb get` so `opt-*` lookups behave identically.
func LookupKBCardOrEpisode(st *kb.Store, id string, scope kb.SearchOptions, campaignID string, mem *memory.Store, forAgent bool) (any, bool, error) {
	want := strings.TrimSpace(id)
	if want == "" {
		return nil, false, errors.New("id is required")
	}
	card, ok := st.Get(want)
	if !ok {
		if strings.HasPrefix(want, "opt-") && mem != nil {
			ropts := memory.RecallOptions{
				Arch:            scope.RequireArch,
				HoldoutTask:     scope.HoldoutTask,
				AllowCampaignID: campaignID,
				ExcludedIDs:     scope.ExcludeCardIDs,
				GuardState:      scope.GuardState,
			}
			ep, eok, eerr := mem.GetEpisode(want)
			if eerr != nil {
				return nil, false, eerr
			}
			if eok {
				if _, rerr := mem.ReadItem("ep:"+want, 1, 200, ropts); rerr != nil {
					return map[string]any{"found": false, "error": rerr.Error()}, false, nil
				}
				return map[string]any{"found": true, "episode": ep}, true, nil
			}
		}
		return map[string]any{"found": false, "error": fmt.Sprintf("kb card not found: %s", id)}, false, nil
	}
	if st.HeldOut(scope.HoldoutTask)(card) {
		return map[string]any{"found": false, "error": fmt.Sprintf("kb card %s is about this campaign's own operator, and kb_holdout_same_task hides it", card.ID)}, false, nil
	}
	if forAgent {
		return map[string]any{"found": true, "card": card.ForAgent()}, true, nil
	}
	return card, true, nil
}

// attemptPrefix may stand before the submission ID in recall(id=...).
const attemptPrefix = "attempt:"

// withAttempts adds attempts after the hits from memory and keeps at most limit. Attempts get two fifths of the
// places, or more when memory leaves them free; scores of the two searches do not compare.
func withAttempts(hits, attempts []memory.RecallHit, limit int) []memory.RecallHit {
	room := min(len(attempts), max(limit-len(hits), 2*limit/5))
	return append(hits[:min(len(hits), limit-room)], attempts[:room]...)
}

func registerWorkflowAndMemoryTools(reg *Registry, cfg BuiltinConfig) {
	campaignArg := func() map[string]any {
		return map[string]any{"type": "string", "description": "Default: the active campaign."}
	}

	reg.Register(ToolDef{
		Name:        "recall",
		Description: "Search L1 notes, L2 episodes and past attempts (every submission of this run root and of the shared dataset, quick tests included) with arch/same-task/ratchet isolation, or read one item by id with line_offset/max_lines; an attempt gives its hypothesis, result and source. Verify recalled items against current source before relying on them, and cite applied IDs (note:<slug>, ep:<id>) in evidence_refs. Attempts have no ref to cite; a dataset: source is from another run root or machine, so measure it here.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query":       map[string]any{"type": "string"},
				"id":          map[string]any{"type": "string", "description": "Optional note slug/filename, episode ID or submission ID for bounded line-range read."},
				"arch":        map[string]any{"type": "string", "description": "Optional target architecture filter override."},
				"line_offset": map[string]any{"type": "integer", "default": 1},
				"max_lines":   map[string]any{"type": "integer", "default": 80},
				"limit":       map[string]any{"type": "integer", "default": 5},
				"campaign":    campaignArg(),
			},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		var args struct {
			Query      string `json:"query"`
			ID         string `json:"id"`
			Arch       string `json:"arch"`
			LineOffset int    `json:"line_offset"`
			MaxLines   int    `json:"max_lines"`
			Limit      int    `json:"limit"`
			Campaign   string `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		if strings.TrimSpace(args.ID) == "" && strings.TrimSpace(args.Query) == "" {
			return nil, errors.New("recall requires query or id")
		}
		sc, err := cfg.resolveScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		mem, closeMem, err := cfg.openMemory(sc)
		if err != nil {
			return nil, err
		}
		defer closeMem()
		if mem == nil {
			return nil, errors.New("memory store not configured")
		}
		archName := strings.TrimSpace(args.Arch)
		if archName == "" && sc.ArchSpec != nil {
			archName = sc.ArchSpec.Name
		}
		kbScope, kerr := cfg.resolveKBScope(args.Campaign)
		if kerr != nil {
			return nil, kerr
		}
		holdout := kbScope.HoldoutTask
		excluded := kbScope.ExcludeCardIDs
		guardState := kbScope.GuardState
		opts := memory.BuildRecallOptions(
			args.Limit,
			archName,
			cmp.Or(strings.TrimSpace(args.Campaign), strings.TrimSpace(sc.CampaignID)),
			holdout,
			excluded,
		)
		opts.GuardState = cmp.Or(guardState, opts.GuardState)
		attempts := AttemptQuery{Query: args.Query, Options: opts}
		var readErr error
		if cfg.Attempts != nil {
			eps, lerr := mem.ListEpisodes()
			if lerr != nil {
				return nil, lerr
			}
			attempts.Skip = make(map[string]bool, len(eps))
			for _, ep := range eps {
				attempts.Skip[ep.ID] = true
			}
			if id := strings.TrimSpace(args.ID); id != "" {
				found, aerr := cfg.Attempts.ReadAttempt(ctx, strings.TrimPrefix(id, attemptPrefix), args.LineOffset, args.MaxLines, attempts)
				if found != nil {
					return map[string]any{"item": found}, nil
				}
				readErr = aerr // the ID may still name a note or an episode
			}
		}
		item, hits, err := mem.ExecuteScopedRecall(args.ID, args.Query, args.LineOffset, args.MaxLines, opts)
		if err != nil {
			return nil, errors.Join(err, readErr)
		}
		out := make(map[string]any)
		if item == nil && cfg.Attempts != nil {
			found, aerr := cfg.Attempts.SearchAttempts(ctx, attempts)
			if aerr != nil {
				out["warning"] = "some past attempts are missing: " + aerr.Error()
			}
			hits = withAttempts(hits, found, cmp.Or(max(args.Limit, 0), memory.DefaultRecallK))
		}
		if item != nil {
			return map[string]any{"item": item}, nil
		}
		out["hits"] = hits
		return out, nil
	})

	reg.Register(ToolDef{
		Name:        "lint",
		Description: "Run zero-GPU Rust linter (KP01-KP59 + evolved campaign rules) on kernel source (inline content, workspace path, or candidate ref \"root\"/\"best\"/<submission_id>), memory note, or 11-column TSV ledger.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"domain":   map[string]any{"type": "string", "enum": []string{"kernel", "memory", "ledger"}},
				"content":  map[string]any{"type": "string", "description": "Inline source/text to lint (wins over path)."},
				"path":     map[string]any{"type": "string", "description": "File path inside allowed roots or candidate ref (\"root\", \"best\", \"parent\", or submission ID)."},
				"campaign": campaignArg(),
			},
			"required": []string{"domain"},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil {
			return nil, errors.New("verifier not configured")
		}
		var args struct {
			Domain   string `json:"domain"`
			Content  string `json:"content"`
			Path     string `json:"path"`
			Campaign string `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		content := args.Content
		if content != "" && args.Path != "" {
			if _, _, rerr := cfg.artifactResolver("").ResolveSource(ctx, content, args.Path, false); rerr != nil {
				return nil, rerr
			}
		}
		if content == "" && args.Path != "" {
			if args.Domain == "kernel" {
				sc, scErr := cfg.resolveScope(args.Campaign)
				if scErr != nil {
					return nil, scErr
				}
				resolvedText, _, rerr := cfg.artifactResolver(cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)).ResolveSource(ctx, "", args.Path, false)
				if rerr != nil {
					return nil, rerr
				}
				content = resolvedText
			} else {
				resolved, rerr := cfg.artifactResolver("").resolveReadPath(args.Path)
				if rerr != nil {
					return nil, rerr
				}
				b, rerr := os.ReadFile(resolved)
				if rerr != nil {
					return nil, rerr
				}
				content = string(b)
			}
		}
		switch args.Domain {
		case "kernel":
			sc, scErr := cfg.resolveScope(args.Campaign)
			if scErr != nil {
				return nil, scErr
			}
			campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
			if content == "" && campID != "" {
				resolvedText, _, rerr := cfg.artifactResolver(campID).ResolveSource(ctx, "", "", true)
				if rerr != nil {
					return nil, rerr
				}
				content = resolvedText
			}
			if strings.TrimSpace(content) == "" {
				return nil, errors.New("content or path is required")
			}
			rep, err := harness.LintKernelWithRules(cfg.Verifier, content, sc.LintPolicy, sc.ArchSpec, sc.EvolvedRules)
			if err != nil {
				return nil, err
			}
			return WithFailedStatus(rep, !rep.Passed), nil
		case "memory", "ledger":
			if strings.TrimSpace(content) == "" {
				return nil, errors.New("content or path is required")
			}
			if args.Domain == "ledger" {
				rep, err := cfg.Verifier.LintLedger(content, 40, 64)
				if err != nil {
					return nil, err
				}
				return WithFailedStatus(rep, !rep.Passed), nil
			}
			mcfg := verify.MemoryLintConfig{}
			sc, scErr := cfg.resolveScope(args.Campaign)
			if scErr != nil {
				return nil, scErr
			}
			mem, closeMem, merr := cfg.openMemory(sc)
			if merr != nil {
				return nil, merr
			}
			defer closeMem()
			if mem != nil {
				ids, err := mem.KnownEpisodeIDs()
				if err != nil {
					return nil, err
				}
				mcfg.CheckKnownEpisodes = true
				mcfg.KnownEpisodeIDs = ids
			}
			rep, err := cfg.Verifier.LintMemory(content, mcfg)
			if err != nil {
				return nil, err
			}
			return WithFailedStatus(rep, !rep.Passed), nil
		default:
			return nil, errors.New("unknown lint domain: " + args.Domain)
		}
	})

	reg.Register(ToolDef{
		Name:        "screen",
		Description: "Run tiered T0->[compile-only]->T1->T2 kernel screening outside a campaign ledger (returns compact summary).",
		Annotations: StateToolAnnotations(false),
		Parameters: map[string]any{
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
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil || cfg.Adapter == nil {
			return nil, errors.New("verifier and adapter must be configured for screen")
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
			Campaign            string   `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		if err := cfg.confinePaths(&args.ControlPath, &args.CandidatePath, &args.CacheFile); err != nil {
			return nil, err
		}
		var allowIdent []any
		for _, cid := range args.AllowIdenticalCases {
			allowIdent = append(allowIdent, cid)
		}
		sc, err := cfg.resolveScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		mem, closeMem, merr := cfg.openMemory(sc)
		if merr != nil {
			return nil, merr
		}
		defer closeMem()
		fcfg := funnel.NewScreenConfig(ctx, args.ControlPath, args.CandidatePath, args.Cases)
		sc.ApplyToScreenConfig(&fcfg)
		fcfg.CacheFile = args.CacheFile
		fcfg.CompileOnly = args.CompileOnly
		if args.Monitor != "" {
			fcfg.Monitor = args.Monitor
		}
		if args.TimingMode != "" {
			fcfg.TimingMode = args.TimingMode
		}
		if args.FlushBytes > 0 {
			fcfg.FlushBytes = args.FlushBytes
		}
		fcfg.Family = args.Family
		fcfg.OracleVersion = args.OracleVersion
		fcfg.Adapter = cfg.Adapter
		fcfg.Verifier = cfg.Verifier
		fcfg.MemoryStore = mem
		if args.EarlyStopLambda != nil {
			lam := *args.EarlyStopLambda
			fcfg.EarlyStopLambda = &lam
		} else if !sc.DisableEarlyStop {
			lam := 0.5
			fcfg.EarlyStopLambda = &lam
		}
		fcfg.VerdictOpts = verify.VerdictOptions{AllowIdenticalCases: allowIdent}
		if cfg.ScreenDefaults != nil {
			cfg.ScreenDefaults(&fcfg)
		}
		var sched *scheduler.Scheduler
		var preflightIDs []string
		if sc.CampaignDBPath != "" && fcfg.CampaignID != "" {
			db, derr := store.Open(sc.CampaignDBPath)
			if derr != nil {
				return nil, derr
			}
			defer db.Close()
			popts := sc.ProbeOptions(fcfg.DeviceIndex)
			popts.ControlPath = fcfg.ControlPath
			if fcfg.Monitor != "" {
				popts.Monitor = fcfg.Monitor
			}
			sched, preflightIDs = scheduler.NewCampaignJobScheduler(db, popts)
		}
		rep, err := funnel.RunScreenWithScheduler(fcfg, sched, preflightIDs...)
		if err != nil {
			return nil, err
		}
		return WithFailedStatus(rep, !rep.Passed), nil
	})

	offlineProfilerBackends := append(slices.Clone(ProfilerBackends[:len(ProfilerBackends)-1]), "custom")
	reg.Register(ToolDef{
		Name:        "profile_analyze",
		Description: "Parse official profiler output (ncu/nsys/mcprofiler/mctracer/rocprofv3/custom) offline into karsi-profile/v1 diagnosis. For live GPU profiling inside a campaign, pass profile=true on campaign_submit.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"backend":        map[string]any{"type": "string", "enum": offlineProfilerBackends},
				"parse_file":     map[string]any{"type": "string", "description": "Offline profiler report path, cache dir, or candidate ref (\"root\", \"best\", \"parent\", or submission ID; defaults to active campaign parent when omitted)."},
				"arch_spec_path": map[string]any{"type": "string"},
				"family":         map[string]any{"type": "string"},
				"cases":          map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				"campaign":       campaignArg(),
			},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil {
			return nil, errors.New("verifier not configured")
		}
		var args struct {
			Backend      string   `json:"backend"`
			ParseFile    string   `json:"parse_file"`
			ArchSpecPath string   `json:"arch_spec_path"`
			Family       string   `json:"family"`
			Cases        []string `json:"cases"`
			Campaign     string   `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		if err := cfg.confinePaths(&args.ArchSpecPath); err != nil {
			return nil, err
		}
		sc, err := cfg.resolveScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
		resolvedParse, rerr := cfg.artifactResolver(campID).ResolveProfileTarget(ctx, args.ParseFile, true)
		if rerr != nil {
			return nil, rerr
		}
		var arch *verify.ArchSpec
		if args.ArchSpecPath == "" {
			arch = sc.ArchSpec
		}
		mem, closeMem, merr := cfg.openMemory(sc)
		if merr != nil {
			return nil, merr
		}
		defer closeMem()
		effBackend := strings.ToLower(strings.TrimSpace(args.Backend))
		if effBackend == "" || effBackend == "auto" {
			effBackend = InferOfflineProfileBackend(resolvedParse)
		}
		return profiler.Run(profiler.RunConfig{
			Ctx:          ctx,
			ArchSpec:     arch,
			Backend:      effBackend,
			ParseFile:    resolvedParse,
			ArchSpecPath: args.ArchSpecPath,
			Command:      nil,
			Family:       args.Family,
			Cases:        args.Cases,
			DeviceIndex:  sc.DeviceIndex,
			MemoryStore:  mem,
			Verifier:     cfg.Verifier,
		})
	})

	reg.Register(ToolDef{
		Name:        "kb_search",
		Description: "Search read-only hardware constraint and Kernel Zoo cards (active campaign arch/wave/stage/signal vetoes are auto-injected; use kb_get(id) for the full card and cite kb:<id> in evidence_refs when applied).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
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
	}, func(_ context.Context, argsRaw json.RawMessage) (any, error) {
		var args struct {
			Query     string `json:"query"`
			Campaign  string `json:"campaign"`
			Arch      string `json:"arch"`
			Limit     int    `json:"limit"`
			IndexOnly bool   `json:"index_only"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		scope, err := cfg.resolveKBScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		st, err := kb.Load(kb.DiscoverDir(cmp.Or(scope.KBDir, cfg.KBDir)))
		if err != nil {
			return nil, err
		}
		limit := args.Limit
		if limit <= 0 {
			limit = 3
		}
		arch := args.Arch
		if arch == "" {
			arch = scope.RequireArch
		}
		hits := st.SearchWithOptions(args.Query, kb.SearchOptions{
			Limit:              limit,
			MaxSnippetRunes:    kb.CompactSearchSnippetRunes,
			ExcludeBackends:    scope.ExcludeBackends,
			PreferBackends:     scope.PreferBackends,
			RequireArch:        arch,
			RequireWaveMode:    scope.RequireWaveMode,
			Stage:              scope.Stage,
			DominantBound:      scope.DominantBound,
			ActiveSignals:      scope.ActiveSignals,
			ExcludeCardIDs:     scope.ExcludeCardIDs,
			HoldoutTask:        scope.HoldoutTask,
			RatchetMultipliers: scope.RatchetMultipliers,
			GuardState:         scope.GuardState,
		})
		return kb.CompactSearchResponse(hits, args.IndexOnly), nil
	})

	reg.Register(ToolDef{
		Name:        "kb_get",
		Description: "Fetch the full untruncated KB card by ID (use after kb_search or recommended_kb_cards; cite kb:<id> in evidence_refs when applied).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id":       map[string]any{"type": "string"},
				"dir":      map[string]any{"type": "string", "description": "Optional override KB directory; omit to use the campaign's configured KB directory."},
				"campaign": campaignArg(),
			},
			"required": []string{"id"},
		},
	}, func(_ context.Context, argsRaw json.RawMessage) (any, error) {
		var args struct {
			ID       string `json:"id"`
			Dir      string `json:"dir"`
			Campaign string `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		sc, scErr := cfg.resolveScope(args.Campaign)
		defaultDir := kb.DiscoverDir(cmp.Or(sc.KBDir, cfg.KBDir))
		var dir string
		if args.Dir != "" {
			serverDefaultDir := kb.DiscoverDir(cfg.KBDir)
			dir = defaultDir
			if args.Dir == serverDefaultDir {
				dir = serverDefaultDir
			} else if args.Dir != defaultDir {
				dirArg := args.Dir
				if err := cfg.confinePaths(&dirArg); err != nil {
					if !strings.ContainsAny(args.Dir, "/\\") && args.Dir != "." && args.Dir != ".." && defaultDir != "" {
						dir = defaultDir
					} else {
						return nil, err
					}
				} else if _, statErr := os.Stat(dirArg); errors.Is(statErr, os.ErrNotExist) && defaultDir != "" {
					dir = defaultDir
				} else {
					dir = dirArg
				}
			}
		} else {
			if scErr != nil {
				return nil, scErr
			}
			dir = defaultDir
		}
		st, err := kb.Load(dir)
		if err != nil {
			return nil, err
		}
		scope, err := cfg.resolveKBScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		var mem *memory.Store
		closeMem := func() {}
		if strings.HasPrefix(strings.TrimSpace(args.ID), "opt-") {
			if sc.MemoryRoot == "" && args.Dir != "" {
				if resolved, serr := cfg.resolveScope(args.Campaign); serr == nil {
					sc = resolved
				}
			}
			if opened, closer, merr := cfg.openMemory(sc); merr == nil {
				mem, closeMem = opened, closer
			}
		}
		defer closeMem()
		payload, found, err := LookupKBCardOrEpisode(st, args.ID, scope, sc.CampaignID, mem, true)
		if err != nil {
			return nil, err
		}
		return WithFailedStatus(payload, !found), nil
	})
}

// InferOfflineProfileBackend selects the deterministic offline parser backend for a report path.
func InferOfflineProfileBackend(path string) string {
	low := strings.ToLower(path)
	switch {
	case strings.Contains(low, "rocprof"):
		return profiler.BackendRocprofV3
	case strings.Contains(low, "nsys"):
		return profiler.BackendNSys
	case strings.Contains(low, "mctracer"):
		return profiler.BackendMcTracer
	case strings.Contains(low, "mcprof") || strings.HasSuffix(low, ".json"):
		return profiler.BackendMcProfiler
	default:
		return profiler.BackendNCU
	}
}
