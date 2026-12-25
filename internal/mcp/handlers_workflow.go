package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *Server) toolShared(name string, argsRaw json.RawMessage) map[string]any {
	var meta struct {
		Source       string `json:"source"`
		ParentSource string `json:"parent_source"`
		Path         string `json:"path"`
		FilePath     string `json:"file_path"`
	}
	_ = json.Unmarshal(argsRaw, &meta)
	parent := meta.Source
	if parent == "" {
		parent = meta.ParentSource
	}
	filePath := meta.FilePath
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
		if filePath == "" {
			filePath = resolved
		}
	}
	reg := s.sharedToolRegistry(parent, filePath)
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

func (s *Server) toolCodeOutline(argsRaw json.RawMessage) map[string]any {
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
}

func (s *Server) toolCodeSlice(argsRaw json.RawMessage) map[string]any {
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
}

func (s *Server) toolQueueStatus() map[string]any {
	if s.Queue == nil {
		return wrapToolResult(map[string]any{"error": "queue not configured"}, true)
	}
	st, err := s.Queue.Status()
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(st, false)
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
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if err := s.confine(&args.ControlPath, &args.CandidatePath, &args.CacheFile); err != nil {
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
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if args.ParseFile == "" {
		return wrapToolResult(map[string]any{"error": "parse_file is required"}, true)
	}
	if err := s.confine(&args.ParseFile, &args.ArchSpecPath); err != nil {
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
}

func (s *Server) toolKBSearch(argsRaw json.RawMessage) map[string]any {
	var args struct {
		Query           string   `json:"query"`
		Campaign        string   `json:"campaign"`
		Dir             string   `json:"dir"`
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
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	dir := kb.DiscoverDir(s.KBDir)
	if args.Dir != "" && args.Dir != dir {
		if err := s.confine(&args.Dir); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		dir = args.Dir
	}
	st, err := kb.Load(dir)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	var scope kb.SearchOptions
	if sp, ok := s.Campaigns.(tools.CampaignKBScopeProvider); ok && sp != nil {
		scope = sp.ActiveKBScope(context.Background(), args.Campaign)
	}
	limit := args.Limit
	if limit <= 0 {
		limit = 3
	}
	maxRunes := args.MaxSnippetRunes
	if maxRunes <= 0 {
		maxRunes = kb.CompactSearchSnippetRunes
	}
	arch := args.Arch
	if arch == "" {
		arch = scope.RequireArch
	}
	wave := args.WaveMode
	if wave == "" {
		wave = scope.RequireWaveMode
	}
	stage := args.Stage
	if stage == "" {
		stage = scope.Stage
	}
	domBound := args.DominantBound
	if domBound == "" {
		domBound = scope.DominantBound
	}
	pref := args.PreferBackends
	if len(pref) == 0 {
		pref = scope.PreferBackends
	}
	excl := append(slices.Clone(scope.ExcludeBackends), args.ExcludeBackends...)
	sigs := append(slices.Clone(scope.ActiveSignals), args.ActiveSignals...)
	hits := st.SearchWithOptions(args.Query, kb.SearchOptions{
		Limit:              limit,
		MaxSnippetRunes:    maxRunes,
		ExcludeBackends:    excl,
		PreferBackends:     pref,
		RequireArch:        arch,
		RequireWaveMode:    wave,
		Stage:              stage,
		DominantBound:      domBound,
		ActiveSignals:      sigs,
		ExcludeCardIDs:     scope.ExcludeCardIDs,
		RatchetMultipliers: scope.RatchetMultipliers,
	})
	return wrapToolResult(kb.CompactSearchResponse(hits, args.IndexOnly), false)
}

func (s *Server) toolKBGet(argsRaw json.RawMessage) map[string]any {
	var args struct {
		ID  string `json:"id"`
		Dir string `json:"dir"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	dir := kb.DiscoverDir(s.KBDir)
	if args.Dir != "" && args.Dir != dir {
		if err := s.confine(&args.Dir); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		dir = args.Dir
	}
	if strings.TrimSpace(args.ID) == "" {
		return wrapToolResult(map[string]any{"error": "id is required"}, true)
	}
	st, err := kb.Load(dir)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	card, ok := st.Get(args.ID)
	if !ok {
		return wrapToolResult(map[string]any{"found": false, "error": fmt.Sprintf("kb card not found: %s", args.ID)}, true)
	}
	return wrapToolResult(map[string]any{"found": true, "card": card}, false)
}

func (s *Server) toolContextPack(argsRaw json.RawMessage) map[string]any {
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
}

func (s *Server) toolApplyPatch(argsRaw json.RawMessage) map[string]any {
	var args struct {
		ControlPath    string            `json:"control_path"`
		OutPath        string            `json:"out_path"`
		Edits          []patch.EditOp    `json:"edits"`
		ParamOverrides map[string]string `json:"param_overrides"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if args.ControlPath == "" || args.OutPath == "" {
		return wrapToolResult(map[string]any{"error": "control_path and out_path are required"}, true)
	}
	ctrl, out := args.ControlPath, args.OutPath
	if err := s.confine(&ctrl, &out); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if err := patch.ApplyToFile(ctrl, out, args.Edits, args.ParamOverrides); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(map[string]any{"ok": true, "out_path": args.OutPath}, false)
}
