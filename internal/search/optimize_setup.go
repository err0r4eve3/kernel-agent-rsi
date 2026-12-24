package search

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const purePyTorchBootstrapHint = "\n\n## Kernel Bootstrap\n- Baseline is pure PyTorch eager (no custom GPU kernel yet): replace Model.forward with a fused @triton.jit kernel early (preserving class Model signature and return format), then tune tiling, split-KV/parallelism, memory coalescing, and num_warps."

// newRunState applies defaults, loads or creates the search state, and wires the judge. It needs no
// proposer: campaigns driven by an external agent stop here.
func newRunState(ctx context.Context, cfg OptimizeConfig) (*optimizeRun, error) {
	runStart := time.Now()
	if err := funnel.CheckPromotionRule(cfg.PromotionRule); err != nil {
		return nil, err
	}
	applyOptimizeDefaults(&cfg)
	r := &optimizeRun{
		cfg:             cfg,
		runStart:        runStart,
		baselineUs:      make(map[int]float64),
		headroomUs:      make(map[int]float64),
		triedCrossovers: make(map[string]bool),
		seenCanonical:   make(map[string]bool),
		seenSweeps:      make(map[string]bool),
	}
	if err := r.initPaths(); err != nil {
		return nil, err
	}
	if err := r.initArchive(); err != nil {
		return nil, err
	}
	if r.cfg.T1Resident != nil {
		r.cfg.T1Resident.DeviceIndex = r.defaultDev
	}
	if r.cfg.VerifierRulesDir != "" {
		if rules, rerr := harness.LoadVerifierRules(r.cfg.VerifierRulesDir); rerr == nil {
			r.evolvedRules = rules
		}
	}
	r.initEpisodePrefix()
	r.initProbes()
	if err := r.initCampaign(ctx); err != nil {
		return nil, err
	}
	r.applyAdaptiveFlushBytes()
	r.noveltyGate = evo.NoveltyGate{K: 4, MaxSimilarity: cfg.NoveltyMaxSim}
	if len(r.ctrlRaw) > 0 {
		r.seenCanonical[CanonicalCodeHash(string(r.ctrlRaw))] = true
		r.noveltyArchive = append(r.noveltyArchive, string(r.ctrlRaw))
	}
	return r, nil
}

// newOptimizeRun prepares a run in which a proposer writes the candidates.
func newOptimizeRun(ctx context.Context, cfg OptimizeConfig) (*optimizeRun, error) {
	r, err := newRunState(ctx, cfg)
	if err != nil {
		return nil, err
	}
	r.initToolLoop()
	isAgentMode := strings.EqualFold(strings.TrimSpace(r.cfg.OrchestratorMode), "agent")
	if r.cfg.Proposer == nil && !(isAgentMode && r.cfg.OrchestrateClient != nil) {
		return nil, fmt.Errorf("OptimizeConfig.Proposer is required")
	}
	r.resolveHardwareProfile(ctx)
	r.computeHeadroom()
	r.seedBaselineTimings(ctx)
	r.profileBaseline(ctx)
	r.initLongHorizon(ctx)
	r.addIRDiagnosis()
	r.applyProposerOptions()
	kbQuery := deriveControlKBQuery(r.cfg.ControlPath, string(r.ctrlRaw), r.cfg.ProfileSummary)
	exclBackends, prefBackends, reqArch, reqWave := deriveKBScope(r.cfg.ArchSpec, r.ext)
	r.staticPrefix = brief.BuildImmutablePrefixWithOptions(r.cfg.KBStore, brief.ImmutablePrefixOptions{
		ArchSpecSummary:        archSummary(r.cfg.ArchSpec),
		HardwareProfileSummary: r.hardwareSummary,
		BaselineProfile:        r.cfg.ProfileSummary,
		KBQuery:                kbQuery,
		EvaluationLines:        r.evaluationLines(),
		CaseLines:              r.caseLines(ctx),
		HistoryLines:           r.historyLines(kbQuery),
		HeadroomLines:          r.headroomLines,
		ExcludeBackends:        exclBackends,
		PreferBackends:         prefBackends,
		RequireArch:            reqArch,
		RequireWaveMode:        reqWave,
		UseKBIndexCatalog:      r.cfg.UseToolMicroLoop || isAgentMode,
		MaxBytes:               12288,
		MaxKBHits:              4,
		MaxSnippetRunes:        1400,
		ToolLoopMode:           r.cfg.UseToolMicroLoop || isAgentMode,
	})
	if isPurePyTorchControl(r.ext, string(r.ctrlRaw)) {
		r.staticPrefix += purePyTorchBootstrapHint
	}
	if r.cfg.EnablePrefixWarmup && r.cfg.OrchestrateClient != nil && r.staticPrefix != "" {
		_ = r.cfg.OrchestrateClient.WarmPrefix(ctx, "strong_proposer", []gateway.Message{
			{Role: "system", Content: buildToolLoopSystemPrompt(r.staticPrefix)},
		}, nil)
	}
	r.initMode()
	r.initSessions()
	return r, nil
}

func applyOptimizeDefaults(cfg *OptimizeConfig) {
	if cfg.Budget <= 0 {
		cfg.Budget = 3
	}
	if cfg.ShortBudget && cfg.Strategy == "" {
		cfg.Strategy = StrategySingleTree
	}
	if cfg.MaxRepairAttempts <= 0 {
		if cfg.ShortBudget {
			cfg.MaxRepairAttempts = 1
		} else {
			cfg.MaxRepairAttempts = 3
		}
	}
	if cfg.MaxBriefBytes <= 0 {
		cfg.MaxBriefBytes = brief.DefaultMaxBytes
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 1
	}
	if cfg.PlanHorizon <= 0 {
		cfg.PlanHorizon = 3
	}
	if cfg.ReplanOnGainPct <= 0 {
		cfg.ReplanOnGainPct = 10.0
	}
	if cfg.ReplanAfterFailures <= 0 {
		cfg.ReplanAfterFailures = 2
	}
}

// initPaths prepares the output directories and reads the control source.
func (r *optimizeRun) initPaths() error {
	var err error
	if r.cfg.OutputDir == "" {
		r.outDir, err = os.MkdirTemp("", "karsi-opt-*")
	} else {
		// The state file records candidate paths, and a resumed run may start in another directory.
		r.outDir, err = filepath.Abs(r.cfg.OutputDir)
	}
	if err != nil {
		return err
	}
	_ = os.MkdirAll(r.outDir, 0o755)
	r.sharedCache = filepath.Join(r.outDir, "shared-caches")
	_ = os.MkdirAll(r.sharedCache, 0o755)
	r.cacheFile = r.cfg.CacheFile
	if r.cacheFile == "" {
		r.cacheFile = filepath.Join(r.outDir, "t1-cache.json")
	}
	r.ctrlRaw, err = os.ReadFile(r.cfg.ControlPath)
	if err != nil {
		return err
	}
	r.ext = filepath.Ext(r.cfg.ControlPath)
	if r.ext == "" {
		r.ext = ".txt"
	}
	if len(r.cfg.DeviceIndices) > 0 {
		r.defaultDev = r.cfg.DeviceIndices[0]
	}
	return nil
}

func (r *optimizeRun) sourceCacheDir(srcPath string) string {
	if sha, serr := adapter.SHA256File(srcPath); serr == nil && len(sha) >= 16 {
		return filepath.Join(r.sharedCache, "cache-"+sha[:16])
	}
	return r.sharedCache
}

// initArchive resumes the archive and bandit from StateFile, or starts from the control.
func (r *optimizeRun) initArchive() error {
	r.archPath = r.cfg.StateFile
	if r.archPath != "" {
		r.banditPath = r.archPath + ".bandit.json"
		if err := r.resumeState(); err != nil {
			return err
		}
	}
	if r.arch == nil {
		r.arch = NewArchive(r.cfg.Strategy, r.cfg.BeamWidth, r.cfg.NumIslands, r.cfg.MigrationInterval)
		r.arch.Record(Candidate{
			ID:         "root",
			Family:     "baseline",
			SourcePath: r.cfg.ControlPath,
			Verdict:    "CONTROL_ONLY",
			SpeedupPct: 0.0,
			Island:     0,
			Valid:      true,
		}, string(r.ctrlRaw))
	}
	r.arch.ControlHash = hashContent(string(r.ctrlRaw))
	r.arch.RunSeq++
	if r.arch.RunSeq > 1 {
		r.idPrefix = fmt.Sprintf("s%d-", r.arch.RunSeq)
	}
	if r.bandit == nil {
		r.bandit = NewBandit()
	}
	r.bandit.ShortBudget = r.cfg.ShortBudget
	r.sum = OptimizeSummary{Strategy: r.arch.Strategy, RecordingPath: r.recordFile()}
	return nil
}

// resumeState loads the archive and bandit. A missing file means a new search; a file that exists but
// cannot be used is an error, because starting over would overwrite the recorded candidates.
func (r *optimizeRun) resumeState() error {
	loaded, err := LoadArchive(r.archPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("state file %s is unreadable (move it away to start a new search): %w", r.archPath, err)
	}
	root := loaded.byID["root"]
	if root == nil {
		return fmt.Errorf("state file %s has no root candidate; move it away to start a new search", r.archPath)
	}
	want := loaded.ControlHash
	if want == "" {
		want = root.SourceHash // state files written before control_hash existed
	}
	if got := hashContent(string(r.ctrlRaw)); want != "" && want != got {
		return fmt.Errorf("state file %s was recorded for another control source (sha256 %.12s, %s has %.12s): "+
			"restore the old control or use a new state file", r.archPath, want, r.cfg.ControlPath, got)
	}
	root.SourcePath = r.cfg.ControlPath
	loaded.RunSeq = maxInt(loaded.RunSeq, 1)
	dropped, missing := loaded.dropStaleSources(func(src string) { r.seenCanonical[CanonicalCodeHash(src)] = true })
	if len(missing) > 0 {
		return fmt.Errorf("state file %s refers to %d candidate source files that cannot be read (first: %s): "+
			"restore them, start in the directory of the earlier run, or use a new state file", r.archPath, len(missing), missing[0])
	}
	if dropped > 0 {
		r.recordFailureDigest(fmt.Sprintf("%d earlier candidates were dropped on resume: their source files changed", dropped))
	}
	r.arch = loaded
	r.bandit, err = LoadBandit(r.banditPath)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("bandit state %s is unreadable (move it away to reset it): %w", r.banditPath, err)
	}
	return nil
}

// initProbes assembles the canonical probe registry and unified resource scheduler.
func (r *optimizeRun) initProbes() {
	r.probeReg = r.cfg.Probes
	if r.probeReg == nil {
		r.probeReg = probe.NewRegistry()
	}
	if r.cfg.Store != nil {
		r.probeReg.WithStore(r.cfg.Store)
	}
	if r.cfg.HostGuard != nil && (r.cfg.HostGuard.MinFreeMemMB > 0 || r.cfg.HostGuard.MaxRunnableProcs > 0) {
		r.probeReg.Register(probe.HostProbe{Config: probe.HostConfig{
			ID:               "host",
			MinFreeMemMB:     r.cfg.HostGuard.MinFreeMemMB,
			MaxRunnableProcs: r.cfg.HostGuard.MaxRunnableProcs,
		}})
		r.preflightIDs = append(r.preflightIDs, "host")
	}
	if r.cfg.Monitor != "" && r.cfg.Monitor != "noop" {
		if gp, gerr := probe.NewGPUProbe(probe.GPUConfig{
			ID:          fmt.Sprintf("gpu-%d", r.defaultDev),
			Backend:     r.cfg.Monitor,
			DeviceIndex: r.defaultDev,
		}); gerr == nil {
			r.probeReg.Register(gp)
		}
	}
	if r.cfg.OrchestrateClient != nil {
		r.probeReg.Register(gateway.NewEndpointProbe(r.cfg.OrchestrateClient, "strong_proposer"))
	}
	r.sched = r.cfg.Scheduler
	if r.sched == nil {
		r.sched = scheduler.New(r.probeReg, nil, r.cfg.OrchestrateClient, r.cfg.Store)
	}
}

// initCampaign registers the campaign and refuses to run when its sealed files were changed.
func (r *optimizeRun) initCampaign(ctx context.Context) error {
	r.campaignID = r.cfg.CampaignID
	if r.campaignID == "" {
		r.campaignID = "default"
	}
	if r.cfg.Store != nil {
		if eerr := r.cfg.Store.EnsureCampaign(ctx, r.campaignID, r.campaignID); eerr != nil {
			return fmt.Errorf("ensure campaign %q: %w", r.campaignID, eerr)
		}
		campMgr := campaign.NewManager(r.cfg.Store)
		if r.cfg.SealRoot != "" {
			if _, serr := campMgr.VerifySealed(ctx, r.campaignID, r.cfg.SealRoot); serr != nil {
				return fmt.Errorf("campaign sealed manifest check failed: %w", serr)
			}
		}
	}
	return nil
}

// initToolLoop wires the optional L3 dual-model tool micro-loop orchestrator when caller supplies OrchestrateClient.
// Leave Loop.Registry nil so orchestrate.RunProposalLoop constructs a per-step registry with
// live SourceProvider, OnPatchChecked, and GPU quick_eval/profile_kernel callbacks bound to the active run.
func (r *optimizeRun) initToolLoop() {
	if r.cfg.UseToolMicroLoop && r.cfg.OrchestrateClient != nil && r.cfg.Proposer == nil {
		exclBackends, prefBackends, reqArch, reqWave := deriveKBScope(r.cfg.ArchSpec, r.ext)
		var pubHWDirs []string
		if pub := memory.DiscoverPublicHardwareDir(r.cfg.HardwareDir); pub != "" {
			pubHWDirs = []string{pub}
		}
		toolOrch := orchestrate.Orchestrator{
			Loop: orchestrate.LoopConfig{
				Client:             r.cfg.OrchestrateClient,
				Verifier:           r.cfg.Verifier,
				KB:                 r.cfg.KBStore,
				KBScope:            kb.SearchOptions{ExcludeBackends: exclBackends, PreferBackends: prefBackends, RequireArch: reqArch, RequireWaveMode: reqWave},
				PublicHardwareDirs: pubHWDirs,
				Memory:             r.cfg.MemoryStore,
				Policy:             r.cfg.LintPolicy,
				ArchSpec:           r.cfg.ArchSpec,
				EvolvedRules:       r.evolvedRules,
				ProtectedPatterns:  r.cfg.ProtectedPatterns,
				MaxToolTurns:       r.cfg.MaxToolTurns,
				PreferTools:        true,
				QuickEvalFn:        r.toolQuickEval,
				ProfileKernelFn:    r.toolProfileKernel,
			},
		}
		r.cfg.Proposer = &orchestrateProposer{
			orch: toolOrch,
			ext:  r.ext,
			seenSnapshot: func() map[string]bool {
				r.mu.Lock()
				defer r.mu.Unlock()
				return maps.Clone(r.seenCanonical)
			},
			recordTrial: func(text string) {
				r.mu.Lock()
				defer r.mu.Unlock()
				r.feedback.push(feedbackTrial, text)
			},
		}
	}
}

func (r *optimizeRun) writeToolDraft(src string) (string, error) {
	dir := filepath.Join(r.outDir, "tool-drafts")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	h := hashContent(src)
	if len(h) > 12 {
		h = h[:12]
	}
	p := filepath.Join(dir, "draft-"+h+r.ext)
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		return "", err
	}
	return p, nil
}

func (r *optimizeRun) seedBaselineTimings(ctx context.Context) {
	isAgent := strings.EqualFold(strings.TrimSpace(r.cfg.OrchestratorMode), "agent")
	if (!r.cfg.UseToolMicroLoop && !isAgent) || len(r.cfg.Cases) == 0 || (r.cfg.T1Resident == nil && r.cfg.Adapter == nil) {
		return
	}
	lctx, unlock, err := adapter.LockDevice(ctx, r.defaultDev)
	if err != nil {
		return
	}
	defer unlock()
	if m, merr := r.measureCases(lctx, r.cfg.ControlPath, r.cfg.Cases); merr == nil {
		r.storeBaseline(m)
	}
}

func (r *optimizeRun) toolQuickEval(ctx context.Context, src string, cases []int) (any, error) {
	if r.cfg.T1Resident == nil && r.cfg.Adapter == nil {
		return map[string]any{"passed": false, "error": "no GPU adapter configured"}, nil
	}
	if len(cases) == 0 {
		cases = r.cfg.Cases
	}
	if rejected := r.rejectDraft(src); rejected != nil {
		return rejected, nil
	}
	lctx, unlock, lerr := adapter.LockDevice(ctx, r.defaultDev)
	if lerr != nil {
		return nil, lerr
	}
	defer unlock()
	p, err := r.writeToolDraft(src)
	if err != nil {
		return nil, err
	}
	rep, err := r.measureDraft(lctx, p, src, cases)
	if err != nil {
		return map[string]any{"passed": false, "all_cases": false, "error": clipMiddle(err.Error(), 2000)}, nil
	}
	return rep, nil
}

// rejectDraft applies the lint and locked-region rules to a draft before it runs on the GPU. Nil means
// that the draft may run.
func (r *optimizeRun) rejectDraft(src string) map[string]any {
	if !r.cfg.SkipT0 && r.cfg.Verifier != nil {
		if lres := tools.LintAndCheckPatch(r.cfg.Verifier, tools.LintPatchRequest{
			ParentSource:      string(r.ctrlRaw),
			FilePath:          "candidate" + r.ext,
			CandidateSource:   src,
			AllowWholeFile:    true,
			ProtectedPatterns: r.cfg.ProtectedPatterns,
			Policy:            r.cfg.LintPolicy,
			ArchSpec:          r.cfg.ArchSpec,
			EvolvedRules:      r.evolvedRules,
		}); !lres.OK {
			return map[string]any{
				"passed":      false,
				"error_stage": "lint",
				"lint_result": lres.ToolSummary(),
			}
		}
	}
	if r.cfg.LockKernelSignatures {
		if lvs := patch.ValidateLockedRegions(string(r.ctrlRaw), src, patch.LockPolicy{LockSignatures: true}); len(lvs) > 0 {
			return map[string]any{
				"passed":      false,
				"error_stage": "lock",
				"error":       lvs[0].Rule + ": " + lvs[0].Message,
			}
		}
	}
	return nil
}

// measureDraft times a draft and compares it with the baseline and, when ctx names one, its parent.
// The caller holds the GPU lock.
func (r *optimizeRun) measureDraft(lctx context.Context, p, src string, cases []int) (map[string]any, error) {
	m, err := r.measureCases(lctx, p, cases)
	if err != nil {
		return nil, err
	}
	r.storeSourceTimings(src, m)
	rootBase, rootCached := r.baselineForWithCacheHit(lctx, m.route, cases)
	var parentID string
	var parentBase map[int]float64
	if pInfo, ok := lctx.Value(quickEvalParentKey{}).(quickEvalParent); ok {
		parentID, parentBase = r.parentBaselineFor(lctx, m.route, pInfo.id, pInfo.src, cases)
	}
	rep := r.quickEvalReport(p, cases, m, rootBase, parentID, parentBase)
	// Guard against cross-process bimodal drift false positives (e.g. cached slow-state root vs fast-state draft):
	// when quick on a non-resident route tentatively claims PASS_FASTER (or promotion-eligible PASS_SLOWER_ON_TAIL)
	// against an earlier cached root baseline, re-measure ControlPath back-to-back inside the same GPU lock.
	if rootCached && m.route != routeResident && quickNeedsPairedRootRecheck(rep) {
		if freshRoot, ferr := r.measureVia(lctx, m.route, r.cfg.ControlPath, cases, false); ferr == nil && hasMeasuredCorrectCases(freshRoot, cases) {
			r.storeBaseline(freshRoot)
			rootBase, _ = r.baselineForWithCacheHit(lctx, m.route, cases)
			rep = r.quickEvalReport(p, cases, m, rootBase, parentID, parentBase)
			rep["paired_control_rechecked"] = true
		}
	}
	return rep, nil
}

// runProfile profiles one source. When there is no output, reason tells why.
func (r *optimizeRun) runProfile(ctx context.Context, srcPath string, cases []int, backendOverride string) (usedBackend, text, reason string) {
	eff := strings.ToLower(strings.TrimSpace(backendOverride))
	if eff == "" {
		eff = strings.ToLower(strings.TrimSpace(r.cfg.ProfilerBackend))
	}
	if len(cases) == 0 {
		cases = selectProfileCases(r.cfg.Cases, nil)
	}
	cacheDir := r.sourceCacheDir(srcPath)
	lctx, unlock, err := adapter.LockDevice(ctx, r.defaultDev)
	if err != nil {
		return "none", "", "GPU lock: " + err.Error()
	}
	defer unlock()

	var reasons []string
	resident := func() string {
		if r.cfg.T1Resident == nil {
			reasons = append(reasons, "no resident worker is configured (--resident-cmd)")
			return ""
		}
		p, perr := r.cfg.T1Resident.Profile(lctx, srcPath, cases, r.cfg.Seed, r.sharedCache)
		if perr != nil {
			reasons = append(reasons, "resident worker: "+trimMax(perr.Error(), 400))
			return ""
		}
		return p
	}
	profileCmd := func(tmpl []string) string {
		if len(tmpl) == 0 {
			reasons = append(reasons, "no profile_cmd is configured")
			return ""
		}
		p := runProfileCases(lctx, tmpl, srcPath, cases, cacheDir, r.defaultDev)
		if p == "" {
			reasons = append(reasons, "profile_cmd failed or printed nothing")
		}
		return p
	}
	finish := func() (string, string, string) { return "none", "", strings.Join(reasons, "; ") }

	if eff == "resident" {
		if p := resident(); p != "" {
			return "resident", p, ""
		}
		return finish()
	}
	if eff != "" && eff != "auto" {
		switch {
		case len(r.cfg.ProfileCmd) == 0:
			reasons = append(reasons, "backend "+eff+" needs profile_cmd: it is the command that runs the candidate")
		case strings.Contains(strings.Join(r.cfg.ProfileCmd, " "), "{backend}"):
			tmpl := make([]string, len(r.cfg.ProfileCmd))
			for i, a := range r.cfg.ProfileCmd {
				tmpl[i] = strings.ReplaceAll(a, "{backend}", eff)
			}
			if p := profileCmd(tmpl); p != "" {
				return eff, p, ""
			}
		default:
			if r.cfg.Verifier != nil {
				p, perr := r.runBackendProfiler(lctx, eff, srcPath, cases, cacheDir)
				if p != "" {
					return eff, p, ""
				}
				if perr != nil {
					reasons = append(reasons, trimMax(perr.Error(), 400))
				}
			}
			if p := profileCmd(r.cfg.ProfileCmd); p != "" {
				return "profile_cmd", p, ""
			}
		}
		if p := resident(); p != "" {
			return "resident", p, ""
		}
		return finish()
	}
	if p := resident(); p != "" {
		return "resident", p, ""
	}
	if p := profileCmd(r.cfg.ProfileCmd); p != "" {
		return "profile_cmd", p, ""
	}
	return finish()
}

func (r *optimizeRun) toolProfileKernel(ctx context.Context, src string, cases []int, backend string) (any, error) {
	if len(cases) == 0 {
		cases = selectProfileCases(r.cfg.Cases, nil)
	}
	p, err := r.writeToolDraft(src)
	if err != nil {
		return nil, err
	}
	used, text, reason := r.runProfile(ctx, p, cases, backend)
	if text == "" {
		return map[string]any{"backend": used, "cases": cases, "profile": "no profiler output available", "reason": reason}, nil
	}
	out := map[string]any{"backend": used, "cases": cases, "profile": text}
	if len(text) > 1200 {
		profPath := p + ".profile.txt"
		if os.WriteFile(profPath, []byte(text), 0o644) == nil {
			out["full_profile_path"] = profPath
		}
		out["profile"] = clipMiddle(text, 1200)
	}
	return out, nil
}

// resolveHardwareProfile loads an explicit or auto-matched hardware profile (from MemoryStore
// and public hardware/profiles/), merges verified metrics into ArchSpec, and caches a compact
// summary for APC-stable ImmutablePrefix injection. Real SMI probing is skipped under noop/mock
// monitors so zero-GPU tests never shell out unnecessarily.
func (r *optimizeRun) resolveHardwareProfile(ctx context.Context) {
	if r.cfg.MemoryStore == nil && strings.TrimSpace(r.cfg.HardwareDir) == "" && strings.TrimSpace(r.cfg.HardwareProfileID) == "" {
		return
	}
	pubDir := memory.DiscoverPublicHardwareDir(r.cfg.HardwareDir)
	var prof memory.HardwareProfile
	var found bool
	if strings.TrimSpace(r.cfg.HardwareProfileID) != "" {
		prof, found, _ = r.cfg.MemoryStore.GetHardwareProfile(r.cfg.HardwareProfileID, pubDir)
	} else {
		mon := strings.ToLower(strings.TrimSpace(r.cfg.Monitor))
		var fp memory.EnvFingerprint
		if mon == "nvidia-smi" || mon == "rocm-smi" || mon == "mx-smi" {
			if snap, err := probe.CollectEnvSnapshot(ctx, probe.EnvProbeConfig{
				Backend:     mon,
				DeviceIndex: r.defaultDev,
			}); err == nil {
				fp = memory.EnvFingerprint{
					Hardware: memory.HardwareFingerprint{
						Backend:     snap.Backend,
						Vendor:      snap.Vendor,
						DeviceName:  snap.DeviceName,
						Arch:        snap.Arch,
						DeviceCount: snap.DeviceCount,
						VRAMBytes:   snap.VRAMBytes,
						HostOS:      snap.HostOS,
						IsWSL:       snap.IsWSL,
					},
					Toolchain: memory.ToolchainFingerprint{
						DriverVersion:   snap.DriverVersion,
						RuntimeVersion:  snap.RuntimeVersion,
						Compiler:        snap.Compiler,
						CompilerVersion: snap.CompilerVersion,
						OffloadArch:     snap.OffloadArch,
						KeyEnv:          snap.KeyEnv,
					},
				}
			}
		} else if r.cfg.ArchSpec != nil && strings.TrimSpace(r.cfg.ArchSpec.Name) != "" {
			fp.Hardware.DeviceName = r.cfg.ArchSpec.Name
		}
		if fp.Hardware.DeviceName != "" || fp.Hardware.Arch != "" {
			prof, found, _ = r.cfg.MemoryStore.MatchHardwareProfile(fp, pubDir)
		}
	}
	if !found {
		return
	}
	r.cfg.ArchSpec = prof.MergeArchSpec(r.cfg.ArchSpec)
	r.hardwareSummary = prof.CompactSummary(1000)
	r.applyAdaptiveFlushBytes()
}

func (r *optimizeRun) applyAdaptiveFlushBytes() {
	if r.cfg.FlushBytes > 0 {
		return
	}
	tm := strings.ToLower(strings.TrimSpace(r.cfg.TimingMode))
	if tm != "" && tm != "cold" {
		return
	}
	if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.L2CacheBytes != nil && *r.cfg.ArchSpec.L2CacheBytes > 0 {
		r.cfg.FlushBytes = funnel.RecommendedFlushBytes(r.cfg.ArchSpec)
	}
}

// computeHeadroom precomputes the analytical FlashMLA/DSA headroom when workloads + ArchSpec are provided.
func (r *optimizeRun) computeHeadroom() {
	if r.cfg.ArchSpec != nil && len(r.cfg.CaseWorkloads) > 0 && r.cfg.Verifier != nil {
		for i, wl := range r.cfg.CaseWorkloads {
			if i >= len(r.cfg.Cases) {
				break
			}
			cid := r.cfg.Cases[i]
			if arep, aerr := r.cfg.Verifier.AttentionRoofline(wl, *r.cfg.ArchSpec); aerr == nil {
				r.headroomUs[cid] = arep.HeadroomUs
				line := fmt.Sprintf("case %d (%s): headroom=%.1fus (%.0f%%)", cid, arep.Regime, arep.HeadroomUs, arep.HeadroomPct)
				if arep.WaveEfficiency != nil {
					line += fmt.Sprintf(", wave_eff=%.2f", *arep.WaveEfficiency)
				}
				if arep.SuggestedNumSplits != nil && *arep.SuggestedNumSplits > 1 {
					line += fmt.Sprintf(", suggested_splits=%d", *arep.SuggestedNumSplits)
				}
				r.headroomLines = append(r.headroomLines, line)
			}
		}
	}
}

// profileBaseline profiles the baseline once before iteration 0 when no static ProfileSummary is supplied.
func (r *optimizeRun) profileBaseline(ctx context.Context) {
	if r.cfg.ProfileSummary == "" && (len(r.cfg.ProfileCmd) > 0 || r.cfg.T1Resident != nil) && len(r.cfg.Cases) > 0 {
		var prof string
		r.probeReg.Register(probe.NewFuncProbe("baseline-profile", probe.KindProfiler, func(pctx context.Context) probe.Report {
			profCases := selectProfileCases(r.cfg.Cases, nil)
			_, prof, _ = r.runProfile(pctx, r.cfg.ControlPath, profCases, "")
			st := probe.StatusPass
			if prof == "" {
				st = probe.StatusWarn
			}
			return probe.Report{Status: st, Metrics: map[string]any{"bytes": len(prof), "cases": len(profCases)}}
		}))
		_, _ = r.probeReg.RunOne(ctx, "baseline-profile")
		if prof != "" {
			r.cfg.ProfileSummary = "baseline (root):\nprofile: " + prof
			r.sum.Telemetry.ProfileRuns++
		}
	}
}

// deriveKBScope infers backend filters and strict arch/wave boundaries from ArchSpec and file ext.
func deriveKBScope(arch *verify.ArchSpec, ext string) (exclude, prefer []string, requireArch, requireWave string) {
	name := ""
	if arch != nil {
		name = strings.ToLower(arch.Name)
	}
	isMACA := strings.Contains(name, "maca") || strings.Contains(name, "c600") || strings.Contains(name, "c500") || strings.Contains(name, "xcore")
	isRDNA3 := strings.Contains(name, "gfx1100") || strings.Contains(name, "rdna3") || strings.Contains(name, "rx7900") || strings.Contains(name, "w7900")
	isCDNA := strings.Contains(name, "gfx942") || strings.Contains(name, "gfx950") || strings.Contains(name, "cdna") || strings.Contains(name, "mi300") || strings.Contains(name, "mi355")
	isROCm := strings.Contains(name, "rocm") || strings.Contains(name, "gfx") || strings.Contains(name, "rdna") || isRDNA3 || isCDNA
	isCUDA := strings.Contains(name, "cuda") || strings.Contains(name, "sm_") || strings.Contains(name, "h100") || strings.Contains(name, "b200") || strings.Contains(name, "a100")
	switch {
	case isMACA:
		exclude = []string{"cuda", "rocm", "rdna3"}
		prefer = []string{"maca", "generic"}
		requireArch = "maca"
		requireWave = "wave64"
	case isRDNA3:
		exclude = []string{"maca", "cuda", "cdna"}
		prefer = []string{"triton", "rocm", "generic"}
		requireArch = "gfx1100"
		requireWave = "wave32"
	case isCDNA:
		exclude = []string{"maca", "cuda", "rdna3"}
		prefer = []string{"triton", "rocm", "generic"}
		if strings.Contains(name, "gfx950") {
			requireArch = "gfx950"
		} else {
			requireArch = "gfx942"
		}
		requireWave = "wave64"
	case isROCm:
		exclude = []string{"maca", "cuda"}
		prefer = []string{"triton", "rocm", "generic"}
	case isCUDA:
		exclude = []string{"maca", "rocm", "cdna", "rdna3"}
		prefer = []string{"triton", "cuda", "generic"}
		requireWave = "wave32"
	case strings.ToLower(ext) == ".py":
		exclude = []string{"maca"}
		prefer = []string{"triton", "generic"}
	}
	return exclude, prefer, requireArch, requireWave
}

// deriveControlKBQuery extracts operator and backend keywords from the control path,
// control source, and baseline profile so BuildImmutablePrefixWithQuery selects matching KB cards.
func deriveControlKBQuery(controlPath, ctrlSrc, baselineProfile string) string {
	rawBase := strings.TrimSuffix(filepath.Base(controlPath), filepath.Ext(controlPath))
	base := strings.NewReplacer("_", " ", "-", " ", ".", " ").Replace(rawBase)
	lower := strings.ToLower(rawBase + " " + base + " " + ctrlSrc)
	keywords := []string{
		"mla", "kv_lora_rank", "qk_rope", "attention", "split_kv",
		"rms_norm", "rmsnorm", "residual", "fused_add",
		"silu", "swiglu", "silu_and_mul",
		"rope", "qkv", "fused_qkv",
		"moe", "topk", "gating", "softmax", "expert_groups",
		"conv1d", "causal", "depthwise", "initial_state",
		"triton", "rocm", "rdna3", "gfx1100", "cuda", "maca",
	}
	var parts []string
	if strings.TrimSpace(base) != "" {
		parts = append(parts, base)
	}
	for _, kw := range keywords {
		if strings.Contains(lower, kw) {
			parts = append(parts, kw)
		}
	}
	if strings.TrimSpace(baselineProfile) != "" {
		bp := strings.Join(strings.Fields(baselineProfile), " ")
		if len(bp) > 160 {
			bp = bp[:160]
		}
		parts = append(parts, bp)
	}
	return strings.Join(parts, " ")
}

// archSummary renders the hardware limits that belong in the static prompt prefix.
func archSummary(arch *verify.ArchSpec) string {
	if arch == nil {
		return ""
	}
	var parts []string
	if name := strings.TrimSpace(arch.Name); name != "" {
		parts = append(parts, name)
	}
	if arch.NumCUs != nil && *arch.NumCUs > 0 {
		parts = append(parts, fmt.Sprintf("num_cus=%d", *arch.NumCUs))
	}
	if arch.WarpSize != nil && *arch.WarpSize > 0 {
		parts = append(parts, fmt.Sprintf("warp=%d", *arch.WarpSize))
	}
	if arch.MaxThreadsPerCU != nil && *arch.MaxThreadsPerCU > 0 {
		parts = append(parts, fmt.Sprintf("max_threads_per_cu=%d", *arch.MaxThreadsPerCU))
	}
	if arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0 {
		parts = append(parts, fmt.Sprintf("smem_per_cu=%dB", *arch.MaxSharedMemPerCUBytes))
	}
	if arch.MaxRegsPerCU != nil && *arch.MaxRegsPerCU > 0 {
		parts = append(parts, fmt.Sprintf("regs_per_cu=%d", *arch.MaxRegsPerCU))
	}
	if arch.MaxBlocksPerCU != nil && *arch.MaxBlocksPerCU > 0 {
		parts = append(parts, fmt.Sprintf("max_blocks_per_cu=%d", *arch.MaxBlocksPerCU))
	}
	if arch.PeakGFLOPS != nil && *arch.PeakGFLOPS > 0 {
		parts = append(parts, fmt.Sprintf("peak=%.0f GFLOPS", *arch.PeakGFLOPS))
	}
	if arch.CopyBandwidthGBPS != nil && *arch.CopyBandwidthGBPS > 0 {
		parts = append(parts, fmt.Sprintf("dram_bandwidth=%.0f GB/s", *arch.CopyBandwidthGBPS))
	}
	if arch.LaunchFloorUs != nil && *arch.LaunchFloorUs > 0 {
		parts = append(parts, fmt.Sprintf("launch_floor=%.1fus", *arch.LaunchFloorUs))
	}
	return strings.Join(parts, ", ")
}

// initLongHorizon wires the v4 long-horizon evolution + SQLite experience store + Bandit warm-start.
func (r *optimizeRun) initLongHorizon(ctx context.Context) {
	if r.cfg.EnableLongHorizon || r.cfg.Store != nil {
		lhArchTag := ""
		if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.Name != "" {
			lhArchTag = strings.TrimSpace(r.cfg.ArchSpec.Name)
		}
		r.lh = newLongHorizonEngine(ctx, r.cfg.Store, r.campaignID, lhArchTag, r.cfg.NumIslands)
		r.lh.waveWidth = r.cfg.WaveWidth
		r.lh.baselineUs = r.baselineUs
		r.lh.deferGains = r.confirmsChampion()
		if r.lh.waveWidth == 0 && r.cfg.ArchSpec != nil && r.cfg.ArchSpec.WarpSize != nil {
			r.lh.waveWidth = int(*r.cfg.ArchSpec.WarpSize)
		}
		if r.bandit.Steps == 0 && (r.cfg.MemoryStore != nil || r.cfg.Store != nil) {
			r.sum.Telemetry.BanditWarmPriorsLoaded = WarmStartBandit(ctx, r.bandit, r.cfg.MemoryStore, r.cfg.Store)
		}
	}
}

// addIRDiagnosis appends the optional counter-free diagnosis of the lowered IR to the profile summary.
func (r *optimizeRun) addIRDiagnosis() {
	if r.cfg.IRFilePath != "" && r.cfg.Verifier != nil {
		if irBytes, err := os.ReadFile(r.cfg.IRFilePath); err == nil {
			if irRep, derr := r.cfg.Verifier.DiagnoseIR(string(irBytes), "auto"); derr == nil && irRep.Summary != "" {
				if r.cfg.ProfileSummary != "" {
					r.cfg.ProfileSummary += "\n"
				}
				r.cfg.ProfileSummary += irRep.Summary
			}
		}
	}
}

// applyProposerOptions seeds the Masked-UCB hardware saturation and switches on the requested output formats.
func (r *optimizeRun) applyProposerOptions() {
	if r.cfg.RooflineRho > 0 {
		r.bandit.SetHardwareSaturation(r.cfg.RooflineRho, 0.0, 0.75)
	}
	tracePath := filepath.Join(r.outDir, "llm-trace.jsonl")
	for _, client := range []any{r.cfg.Proposer, r.cfg.Planner} {
		if op, ok := client.(*OpenAICompatProposer); ok && op.TracePath == "" {
			op.TracePath = tracePath
		}
	}
	if r.cfg.EnableGuidedJSON {
		if op, ok := r.cfg.Proposer.(*OpenAICompatProposer); ok {
			op.GuidedJSON = true
		}
		if pp, ok := r.cfg.Planner.(*OpenAICompatProposer); ok {
			pp.GuidedJSON = true
		}
	}
	if r.cfg.EnableHashlineEdits {
		if op, ok := r.cfg.Proposer.(*OpenAICompatProposer); ok {
			op.EnableHashlineEdits = true
		}
	}
}

// initMode picks the effective orchestrator mode.
func (r *optimizeRun) initMode() {
	r.orchMode = strings.ToLower(strings.TrimSpace(r.cfg.OrchestratorMode))
	singleGPUToolLoop := r.cfg.UseToolMicroLoop && len(r.cfg.DeviceIndices) <= 1
	if r.orchMode == "" || r.orchMode == "auto" {
		switch {
		case r.cfg.Planner != nil:
			r.orchMode = "plan-execute"
		case r.cfg.PrefetchDepth >= 1 && r.cfg.Budget > 1 && !singleGPUToolLoop:
			r.orchMode = "pipelined"
		default:
			r.orchMode = "sequential"
		}
	} else if r.orchMode == "pipelined" && singleGPUToolLoop {
		// An interactive GPU tool loop benchmarks drafts on the same single GPU during Propose;
		// overlapping Propose(N+1) with evalProposal(N) locks N+1 onto a stale pre-N parent
		// (forcing iter=1 back to root) and contends on the single device lock.
		r.orchMode = "sequential"
	}
	r.sum.Telemetry.OrchestratorMode = r.orchMode
}

// initSessions enables the append-only PrefixSession automatically for OpenAICompatProposer (unless explicitly disabled).
func (r *optimizeRun) initSessions() {
	if r.cfg.StateFile != "" {
		r.sessionPath = r.cfg.StateFile + ".session.json"
	}
	if r.usesPrefixSession() {
		sysPrompt := buildSystemPrompt(r.staticPrefix)
		if r.sessionPath != "" {
			if loaded, lerr := LoadPrefixSession(r.sessionPath); lerr == nil && loaded.baselineSrc == string(r.ctrlRaw) {
				r.execSession = loaded
			}
		}
		if r.execSession == nil {
			r.execSession = NewPrefixSessionWithOptions(sysPrompt, string(r.ctrlRaw), r.cfg.MaxSourcePromptBytes, r.cfg.MaxSessionTurns, r.cfg.EnableHashlineEdits)
		}
		if canSharePrefixSession(r.cfg.Planner, r.cfg.Proposer) {
			r.planSession = r.execSession
		} else if r.cfg.Planner != nil {
			r.planSession = NewPrefixSessionWithOptions(sysPrompt, string(r.ctrlRaw), r.cfg.MaxSourcePromptBytes, r.cfg.MaxSessionTurns, r.cfg.EnableHashlineEdits)
		}
		r.sum.Telemetry.PrefixSessionActive = true
	}
}

// canSharePrefixSession returns true ONLY when Planner and Executor hit the same model,
// endpoint, and thinking configuration (our empirical probe showed toggling thinking
// on the same session busts the KV cache to 0%).
func canSharePrefixSession(planner Planner, executor Proposer) bool {
	if planner == nil || executor == nil {
		return false
	}
	pp, okP := planner.(*OpenAICompatProposer)
	ep, okE := executor.(*OpenAICompatProposer)
	if !okP || !okE {
		return false
	}
	return strings.TrimRight(pp.BaseURL, "/") == strings.TrimRight(ep.BaseURL, "/") &&
		pp.Model == ep.Model &&
		strings.ToLower(strings.TrimSpace(pp.ThinkingDialect)) == strings.ToLower(strings.TrimSpace(ep.ThinkingDialect)) &&
		strings.ToLower(strings.TrimSpace(pp.ReasoningEffort)) == strings.ToLower(strings.TrimSpace(ep.ReasoningEffort)) &&
		pp.DisableThinking == ep.DisableThinking &&
		pp.DisableThinkingOnRepair == ep.DisableThinkingOnRepair
}
