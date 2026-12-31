package mcp

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *Server) toolShared(name string, argsRaw json.RawMessage) map[string]any {
	var meta struct {
		Source   string `json:"source"`
		Path     string `json:"path"`
		Campaign string `json:"campaign"`
	}
	_ = json.Unmarshal(argsRaw, &meta)
	var sc tools.CampaignScope
	switch name {
	case "lint_and_check_patch", "hw_record":
		var err error
		if sc, err = s.scope(meta.Campaign); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
	case "read_hashlines":
		if s.shouldLoadReadHashlinesScope(meta.Campaign, meta.Source, meta.Path) {
			var err error
			if sc, err = s.scope(meta.Campaign); err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
		}
	case "hw_get":
		var err error
		sc, err = s.scope(meta.Campaign)
		if err != nil {
			// Keep campaign-less hw_get usable when several campaigns are active (public specs need no campaign).
			if meta.Campaign != "" || !errors.Is(err, tools.ErrAmbiguousCampaign) {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
			sc = tools.CampaignScope{}
		}
	}
	parent, filePath, rerr := s.resolveSharedSource(name, cmp.Or(meta.Campaign, sc.CampaignID), meta.Source, meta.Path, sc.CampaignID != "")
	if rerr != nil {
		return wrapToolResult(map[string]any{"error": rerr.Error()}, true)
	}
	mem, closeMem, err := s.memoryFor(sc)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	defer closeMem()
	reg := s.sharedToolRegistry(parent, filePath, sc, mem)
	tr := reg.Dispatch(context.Background(), name, argsRaw)
	if !tr.OK && tr.Error != "" {
		return wrapToolResult(map[string]any{"error": tr.Error}, true)
	}
	var parsed any
	if err := json.Unmarshal([]byte(tr.RawJSON), &parsed); err != nil {
		parsed = map[string]any{"raw": tr.RawJSON}
	}
	return wrapToolResultWithHints(parsed, !tr.OK, tr.Hints)
}

func (s *Server) toolScreen(argsRaw json.RawMessage) map[string]any {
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
		Campaign            string   `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if err := s.confine(&args.ControlPath, &args.CandidatePath, &args.CacheFile); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	var allowIdent []any
	for _, cid := range args.AllowIdenticalCases {
		allowIdent = append(allowIdent, cid)
	}
	sc, err := s.scope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	mem, closeMem, merr := s.memoryFor(sc)
	if merr != nil {
		return wrapToolResult(map[string]any{"error": merr.Error()}, true)
	}
	defer closeMem()
	cfg := funnel.NewScreenConfig(context.Background(), args.ControlPath, args.CandidatePath, args.Cases)
	cfg.ArchSpec = sc.ArchSpec
	cfg.CaseSpecs = sc.CaseSpecs
	cfg.CaseWeights = sc.CaseWeights
	cfg.ObjectiveMode = sc.ObjectiveMode
	cfg.Seed = sc.Seed
	cfg.TimingMode = sc.TimingMode
	cfg.FlushBytes = sc.FlushBytes
	cfg.Monitor = sc.Monitor
	cfg.SkipT0 = sc.SkipT0
	cfg.ResidentT2 = sc.ResidentT2
	cfg.PairedProcs = sc.PairedProcs
	cfg.PairedSamples = sc.PairedSamples
	cfg.AdaptiveT2 = sc.AdaptiveT2
	cfg.PromotionRule = sc.PromotionRule
	cfg.GuardrailPct = sc.GuardrailPct
	cfg.GuardrailMaxPairs = sc.GuardrailMaxPairs
	cfg.T1PruneMaxRegressionPct = sc.T1PruneMaxRegressionPct
	cfg.T1PruneAuditRate = sc.T1PruneAuditRate
	cfg.OracleConfig = sc.OracleConfig
	cfg.DeviceIndex = sc.DeviceIndex
	cfg.Policy = sc.LintPolicy
	cfg.EvolvedRules = sc.EvolvedRules
	cfg.CacheFile = args.CacheFile
	cfg.CompileOnly = args.CompileOnly
	if args.Monitor != "" {
		cfg.Monitor = args.Monitor
	}
	if args.TimingMode != "" {
		cfg.TimingMode = args.TimingMode
	}
	if args.FlushBytes > 0 {
		cfg.FlushBytes = args.FlushBytes
	}
	cfg.Family = args.Family
	cfg.OracleVersion = args.OracleVersion
	cfg.Adapter = s.Adapter
	cfg.Verifier = s.Verifier
	cfg.MemoryStore = mem
	if args.EarlyStopLambda != nil {
		lam := *args.EarlyStopLambda
		cfg.EarlyStopLambda = &lam
	} else if !sc.DisableEarlyStop {
		lam := 0.5
		cfg.EarlyStopLambda = &lam
	}
	cfg.VerdictOpts = verify.VerdictOptions{AllowIdenticalCases: allowIdent}
	rep, err := funnel.RunScreen(cfg)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, !rep.Passed)
}

func (s *Server) toolProfileAnalyze(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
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
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	sc, err := s.scope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	resolvedParse, rerr := s.resolveProfileFileInput(cmp.Or(args.Campaign, sc.CampaignID), args.ParseFile)
	if rerr != nil {
		return wrapToolResult(map[string]any{"error": rerr.Error()}, true)
	}
	args.ParseFile = resolvedParse
	if err := s.confine(&args.ArchSpecPath); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	var arch *verify.ArchSpec
	if args.ArchSpecPath == "" {
		arch = sc.ArchSpec
	}
	mem, closeMem, merr := s.memoryFor(sc)
	if merr != nil {
		return wrapToolResult(map[string]any{"error": merr.Error()}, true)
	}
	defer closeMem()
	rep, err := profiler.Run(profiler.RunConfig{
		ArchSpec:     arch,
		Backend:      args.Backend,
		ParseFile:    args.ParseFile,
		ArchSpecPath: args.ArchSpecPath,
		Family:       args.Family,
		Cases:        args.Cases,
		MemoryStore:  mem,
		Verifier:     s.Verifier,
	})
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolKBSearch(argsRaw json.RawMessage) map[string]any {
	var args struct {
		Query     string `json:"query"`
		Campaign  string `json:"campaign"`
		Arch      string `json:"arch"`
		Limit     int    `json:"limit"`
		IndexOnly bool   `json:"index_only"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	scope, err := s.kbScope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	st, err := kb.Load(kb.DiscoverDir(cmp.Or(scope.KBDir, s.KBDir)))
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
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
	return wrapToolResult(kb.CompactSearchResponse(hits, args.IndexOnly), false)
}

// kbScope returns what the active campaign may read from the knowledge base; without a campaign,
// global ratchet exclusions still apply so evicted entries stay hidden.
func (s *Server) kbScope(campaign string) (kb.SearchOptions, error) {
	defaultRSIDir := store.RSIDir(store.DefaultRoot())
	if s.Memory != nil && strings.TrimSpace(s.Memory.Root) != "" {
		clean := filepath.Clean(s.Memory.Root)
		if filepath.Base(clean) == "memory" {
			defaultRSIDir = store.RSIDir(filepath.Dir(clean))
		}
	}
	sp, ok := s.Campaigns.(tools.CampaignKBScopeProvider)
	if !ok || sp == nil {
		return kb.RatchetOnlyOptions(defaultRSIDir), nil
	}
	scope, err := sp.ActiveKBScope(context.Background(), campaign)
	if errors.Is(err, tools.ErrNoCampaign) {
		return kb.RatchetOnlyOptions(defaultRSIDir), nil
	}
	return scope, err
}

func (s *Server) toolKBGet(argsRaw json.RawMessage) map[string]any {
	var args struct {
		ID       string `json:"id"`
		Dir      string `json:"dir"`
		Campaign string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	var dir string
	var sc tools.CampaignScope
	sc, scErr := s.scope(args.Campaign)
	defaultDir := kb.DiscoverDir(cmp.Or(sc.KBDir, s.KBDir))
	if args.Dir != "" {
		serverDefaultDir := kb.DiscoverDir(s.KBDir)
		dir = defaultDir
		if args.Dir == serverDefaultDir {
			dir = serverDefaultDir
		} else if args.Dir != defaultDir {
			if err := s.confine(&args.Dir); err != nil {
				// Bare non-path shorthands like dir="in" / "builtin" / "default" fall back to configured KB.
				if !strings.ContainsAny(args.Dir, "/\\") && args.Dir != "." && args.Dir != ".." && defaultDir != "" {
					dir = defaultDir
				} else {
					return wrapToolResult(map[string]any{"error": err.Error()}, true)
				}
			} else if _, statErr := os.Stat(args.Dir); errors.Is(statErr, os.ErrNotExist) && defaultDir != "" {
				// Relative/in-root typos like dir="in" fall back to the configured KB dir instead of wasting turns.
				dir = defaultDir
			} else {
				dir = args.Dir
			}
		}
	} else {
		if scErr != nil {
			return wrapToolResult(map[string]any{"error": scErr.Error()}, true)
		}
		dir = defaultDir
	}
	id := strings.TrimSpace(args.ID)
	if id == "" {
		return wrapToolResult(map[string]any{"error": "id is required"}, true)
	}
	st, err := kb.Load(dir)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	card, ok := st.Get(id)
	if !ok {
		if strings.HasPrefix(id, "opt-") {
			if sc.MemoryRoot == "" && args.Dir != "" {
				if resolved, serr := s.scope(args.Campaign); serr == nil {
					sc = resolved
				}
			}
			scope, serr := s.kbScope(args.Campaign)
			if serr != nil {
				return wrapToolResult(map[string]any{"error": serr.Error()}, true)
			}
			if mem, closeMem, merr := s.memoryFor(sc); merr == nil && mem != nil {
				defer closeMem()
				ropts := memory.RecallOptions{
					Arch:            scope.RequireArch,
					HoldoutTask:     scope.HoldoutTask,
					AllowCampaignID: sc.CampaignID,
					ExcludedIDs:     scope.ExcludeCardIDs,
					GuardState:      scope.GuardState,
				}
				ep, eok, eerr := mem.GetEpisode(id)
				if eerr != nil {
					return wrapToolResult(map[string]any{"error": eerr.Error()}, true)
				}
				if eok {
					if _, rerr := mem.ReadItem("ep:"+id, 1, 200, ropts); rerr != nil {
						return wrapToolResult(map[string]any{"found": false, "error": rerr.Error()}, true)
					}
					return wrapToolResult(map[string]any{"found": true, "episode": ep}, false)
				}
			}
		}
		return wrapToolResult(map[string]any{"found": false, "error": fmt.Sprintf("kb card not found: %s", args.ID)}, true)
	}
	scope, err := s.kbScope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if st.HeldOut(scope.HoldoutTask)(card) {
		return wrapToolResult(map[string]any{"found": false, "error": fmt.Sprintf("kb card %s is about this campaign's own operator, and kb_holdout_same_task hides it", card.ID)}, true)
	}
	return wrapToolResult(map[string]any{"found": true, "card": card.ForAgent()}, false)
}
