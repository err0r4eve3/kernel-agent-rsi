package search

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// newRunState applies defaults, loads or creates the search state, and wires the deterministic judge.
func newRunState(ctx context.Context, cfg OptimizeConfig) (*optimizeRun, error) {
	runStart := time.Now()
	if err := funnel.CheckPromotionRule(cfg.PromotionRule); err != nil {
		return nil, err
	}
	applyOptimizeDefaults(&cfg)
	r := &optimizeRun{
		cfg:        cfg,
		runStart:   runStart,
		baselineUs: make(map[int]float64),
		headroomUs: make(map[int]float64),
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
		rules, rerr := harness.LoadVerifierRules(r.cfg.VerifierRulesDir)
		if rerr == nil {
			r.evolvedRules = rules
		} else if !errors.Is(rerr, os.ErrNotExist) && r.cfg.Store != nil {
			_, _, _ = r.cfg.Store.RecordFriction(ctx, store.Friction{
				CampaignID: r.cfg.CampaignID,
				Source:     store.FrictionEngine,
				Kind:       "tool-failure",
				Signature:  "verifier_rules:load_failed",
				Tool:       "verifier_rules",
				Text:       fmt.Sprintf("failed to load verifier_rules.json from %s: %v", r.cfg.VerifierRulesDir, rerr),
			})
		}
	}
	r.opContract = r.cfg.resolveOperatorContract().WithInterpreter(r.cfg.Adapter.Python())
	r.initEpisodePrefix()
	r.initProbes()
	if err := r.initCampaign(ctx); err != nil {
		return nil, err
	}
	r.applyAdaptiveFlushBytes()
	return r, nil
}

func applyOptimizeDefaults(cfg *OptimizeConfig) {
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
}

// initPaths prepares the output directories and reads the control source.
func (r *optimizeRun) initPaths() error {
	var err error
	if r.cfg.OutputDir == "" {
		r.outDir, err = os.MkdirTemp("", "karsi-opt-*")
	} else {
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
	r.cfg.LintPolicy = verify.PolicyWithControlContext(r.cfg.LintPolicy, r.cfg.ControlPath, r.ctrlRaw)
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

// initArchive resumes the archive and bandit from StateFile, or starts from the control.
func (r *optimizeRun) initArchive() error {
	r.archPath = r.cfg.StateFile
	if r.archPath != "" {
		r.banditPath = banditStatePath(r.archPath)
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
	if r.bandit == nil {
		r.bandit = NewBandit()
	}
	r.bandit.ShortBudget = r.cfg.ShortBudget
	if r.cfg.RooflineRho > 0 {
		r.bandit.setHardwareSaturation(r.cfg.RooflineRho, 0.0, 0.75)
	}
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
		want = root.SourceHash
	}
	if got := hashContent(string(r.ctrlRaw)); want != "" && want != got {
		return fmt.Errorf("state file %s was recorded for another control source (sha256 %.12s, %s has %.12s): "+
			"restore the old control or use a new state file", r.archPath, want, r.cfg.ControlPath, got)
	}
	root.SourcePath = r.cfg.ControlPath
	loaded.RunSeq = max(loaded.RunSeq, 1)
	dropped, missing := loaded.dropStaleSources()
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
	if r.cfg.CampaignID != "" {
		r.probeReg.WithCampaign(r.cfg.CampaignID, "")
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
		var excludePGIDFn func() int
		if r.cfg.T1Resident != nil {
			res := r.cfg.T1Resident
			excludePGIDFn = res.PGID
		}
		if gp, gerr := probe.NewGPUProbe(probe.GPUConfig{
			ID:            fmt.Sprintf("gpu-%d", r.defaultDev),
			Backend:       r.cfg.Monitor,
			DeviceIndex:   r.defaultDev,
			ExcludePGIDFn: excludePGIDFn,
		}); gerr == nil {
			r.probeReg.Register(gp)
			if !slices.Contains(r.preflightIDs, gp.ID()) {
				r.preflightIDs = append(r.preflightIDs, gp.ID())
			}
		}
	}
	// Always register a zero-overhead control readiness probe when no explicit preflight probe is active,
	// so every scheduled GPU/Profile job produces an attributable probe_events row instead of "skipped".
	if len(r.preflightIDs) == 0 {
		ctrlPath := r.cfg.ControlPath
		r.probeReg.Register(probe.NewFuncProbe("control-readiness", probe.KindEnvironment, func(context.Context) probe.Report {
			if ctrlPath != "" {
				if st, err := os.Stat(ctrlPath); err != nil || st.Size() == 0 {
					return probe.Report{Status: probe.StatusWarn, Reasons: []string{"control source unavailable during preflight"}}
				}
			}
			return probe.Report{Status: probe.StatusPass, Metrics: map[string]any{"device_index": r.defaultDev}}
		}))
		r.preflightIDs = append(r.preflightIDs, "control-readiness")
	}
	r.sched = r.cfg.Scheduler
	if r.sched == nil {
		r.sched = scheduler.New(r.probeReg, r.cfg.Store)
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
		if r.cfg.SealRoot != "" {
			if _, serr := r.cfg.Store.VerifySealedManifests(ctx, r.campaignID, r.cfg.SealRoot); serr != nil {
				return fmt.Errorf("campaign sealed manifest check failed: %w", serr)
			}
		}
	}
	return nil
}

// rejectDraft applies the lint and locked-region rules to a draft before it runs on the GPU.
func (r *optimizeRun) rejectDraft(src string) map[string]any {
	return r.rejectDraftWithOptions(src, false)
}

// rejectAblationDraft applies T0 lint and locked-region checks to an ablation draft, allowing
// intentionally unlaunched @triton.jit kernels when a stage launch is stubbed out.
func (r *optimizeRun) rejectAblationDraft(src string) map[string]any {
	return r.rejectDraftWithOptions(src, true)
}

func (r *optimizeRun) rejectDraftWithWarnings(src string, allowUnlaunchedTriton bool) (map[string]any, []string) {
	var t0Warnings []string
	if !r.cfg.SkipT0 && r.cfg.Verifier != nil {
		lres := tools.LintAndCheckPatch(r.cfg.Verifier, tools.LintPatchRequest{
			ParentSource:      string(r.ctrlRaw),
			FilePath:          "candidate" + r.ext,
			CandidateSource:   src,
			AllowWholeFile:    true,
			ProtectedPatterns: r.cfg.ProtectedPatterns,
			Policy:            r.cfg.LintPolicy,
			ArchSpec:          r.cfg.ArchSpec,
			EvolvedRules:      r.evolvedRules,
		})
		if !lres.OK {
			if allowUnlaunchedTriton && lres.WSOK && lres.ProtectedOK && lres.DelimiterOK && onlyUnlaunchedTritonErrors(lres.Errors) {
				// Ablations intentionally bypass launching a stage's @triton.jit kernel.
			} else {
				return map[string]any{
					"passed":      false,
					"error_stage": "lint",
					"lint_result": lres.ToolSummary(),
				}, nil
			}
		}
		t0Warnings = summarizeLintWarningDiags(lres.Warnings, 5)
	}
	if r.cfg.LockKernelSignatures {
		if lvs := patch.ValidateLockedRegions(string(r.ctrlRaw), src, patch.LockPolicy{LockSignatures: true}); len(lvs) > 0 {
			return map[string]any{
				"passed":      false,
				"error_stage": "lock",
				"error":       lvs[0].Rule + ": " + lvs[0].Message,
			}, nil
		}
	}
	return nil, t0Warnings
}

func (r *optimizeRun) rejectDraftWithOptions(src string, allowUnlaunchedTriton bool) map[string]any {
	rej, _ := r.rejectDraftWithWarnings(src, allowUnlaunchedTriton)
	return rej
}

func onlyUnlaunchedTritonErrors(errs []verify.LintDiagnostic) bool {
	if len(errs) == 0 {
		return false
	}
	for _, d := range errs {
		if d.RuleID != "KP21" || !strings.Contains(d.Message, "triton-unlaunched-kernel") {
			return false
		}
	}
	return true
}

// measureDraft times a draft and compares it with the baseline and, when ctx names one, its parent.
// Warm-first ordering measures uncached root/parent baselines before the candidate so cold GPU boost
// ramp never penalizes a candidate against a hot parent, and canonical-equivalent parents return 1.0x.
// The caller holds the GPU lock.
func (r *optimizeRun) measureDraft(lctx context.Context, p, src string, cases []int) (map[string]any, error) {
	if r.opContract != nil {
		mrep, merr := harness.RunMicroCounterexamples(lctx, r.opContract, r.cfg.ControlPath, p, r.sharedCache)
		if merr != nil {
			recordEngineRSIFailure(context.WithoutCancel(lctx), r.ledgerDB, r.campaignID, "contract:micro_eval_error", merr)
		} else if !mrep.Passed {
			return microFailureQuickMap(mrep), nil
		}
	}
	equivKey := func(s string) string {
		if strings.EqualFold(r.ext, ".py") {
			return patch.CanonicalTritonEquivHash(s)
		}
		return patch.CanonicalCodeHash(s)
	}
	prefRoute, hasPref := r.preferredMeasureRoute()
	var rootBase map[int]float64
	rootCached := false
	if hasPref {
		rootBase, rootCached = r.baselineForWithCacheHit(lctx, prefRoute, cases)
	}
	pInfo, hasParent := lctx.Value(quickEvalParentKey{}).(quickEvalParent)
	sameAsParent := hasParent && pInfo.id != "" && pInfo.id != "root" && strings.TrimSpace(pInfo.src) != "" && equivKey(src) == equivKey(pInfo.src)
	var parentID string
	var parentBase map[int]float64
	if hasPref && hasParent && !sameAsParent {
		parentID, parentBase = r.parentBaselineFor(lctx, prefRoute, pInfo.id, pInfo.src, cases)
	}

	m, err := r.measureCases(lctx, p, cases)
	if err != nil {
		return nil, err
	}
	r.storeSourceTimings(src, m)
	if !hasPref || m.route != prefRoute {
		rootBase, rootCached = r.baselineForWithCacheHit(lctx, m.route, cases)
		if hasParent && !sameAsParent {
			parentID, parentBase = r.parentBaselineFor(lctx, m.route, pInfo.id, pInfo.src, cases)
		}
	}
	if sameAsParent {
		parentID = pInfo.id
		parentBase = make(map[int]float64, len(m.results))
		for cid, mr := range m.results {
			if !mr.Correct {
				continue
			}
			if mr.GPUEventUs != nil && *mr.GPUEventUs > 0 {
				parentBase[cid] = *mr.GPUEventUs
			} else if mr.MedianUs != nil && *mr.MedianUs > 0 {
				parentBase[cid] = *mr.MedianUs
			}
		}
	}
	rep := r.quickEvalReport(p, cases, m, rootBase, parentID, parentBase)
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

func (r *optimizeRun) effectiveProfileCmd() []string {
	if len(r.cfg.ProfileCmd) > 0 {
		return r.cfg.ProfileCmd
	}
	if r.cfg.Adapter != nil {
		return r.cfg.Adapter.ResolveProfileCmd()
	}
	return nil
}

func (r *optimizeRun) isSyntheticAdapter() bool {
	return r.cfg.Adapter != nil && slices.Contains(r.cfg.Adapter.BridgeCmd, "adapter-synthetic")
}

func (r *optimizeRun) canProfile() bool {
	return len(r.effectiveProfileCmd()) > 0 || r.cfg.T1Resident != nil || strings.TrimSpace(r.cfg.ProfilerBackend) != ""
}

// selectHotspotCases orders up to three representative cases (two when len(cases) < 6, plus a
// median-latency bucket case when len(cases) >= 6) with the primary bottleneck case FIRST
// (highest excess latency over roofline floor, highest headroom, or slowest measured latency) so
// single-case vendor PMU profilers always inspect the true bottleneck shape first.
func (r *optimizeRun) selectHotspotCases(caseLats map[int]float64) []int {
	cases := r.cfg.Cases
	if len(cases) == 0 {
		return nil
	}
	if len(cases) == 1 {
		return []int{cases[0]}
	}
	lats := caseLats
	if len(lats) == 0 {
		lats = r.baselineUs
	}
	floors := r.solFloorsUs()
	bestCid := -1
	bestScore := -1.0
	fastestCid := cases[0]
	fastestLat := -1.0
	for _, cid := range cases {
		lat := lats[cid]
		if lat > 0 && (fastestLat < 0 || lat < fastestLat) {
			fastestLat = lat
			fastestCid = cid
		}
		score := lat
		if fl := floors[cid]; lat > 0 && fl > 0 && lat > fl {
			score = lat - fl
		} else if hr := r.headroomUs[cid]; score <= 0 && hr > 0 {
			score = hr
		}
		if score > bestScore {
			bestScore = score
			bestCid = cid
		}
	}
	if bestCid < 0 || bestScore <= 0 {
		pair := selectProfileCases(cases, lats)
		if len(pair) == 2 {
			return []int{pair[1], pair[0]}
		}
		return pair
	}
	if fastestCid != bestCid {
		if len(cases) >= 6 {
			// Add one median-latency representative bucket case so multi-shape dispatch regimes
			// (small/decode, medium, large/bottleneck) are profiled without exploding pass count.
			ordered := slices.Clone(cases)
			slices.SortFunc(ordered, func(a, b int) int {
				la, lb := lats[a], lats[b]
				if la > 0 && lb > 0 && la != lb {
					if la < lb {
						return -1
					}
					return 1
				}
				return a - b
			})
			midCid := ordered[len(ordered)/2]
			if midCid != bestCid && midCid != fastestCid {
				return []int{bestCid, fastestCid, midCid}
			}
		}
		return []int{bestCid, fastestCid}
	}
	if cases[0] != bestCid {
		return []int{bestCid, cases[0]}
	}
	return []int{bestCid, cases[len(cases)-1]}
}

// runProfile profiles one source via the unified scheduler (ResourceProfile) so lock paths and receipts stay unified.
func (r *optimizeRun) runProfile(ctx context.Context, srcPath string, cases []int, backendOverride string) (usedBackend, text, reason string) {
	ctx, _ = store.WithCampaignSpan(ctx, r.campaignID, nonEmpty(r.activeSubID, "root"))
	eff := strings.ToLower(strings.TrimSpace(backendOverride))
	if eff == "" {
		eff = strings.ToLower(strings.TrimSpace(r.cfg.ProfilerBackend))
	}
	if len(cases) == 0 {
		cases = r.selectHotspotCases(nil)
	}
	cacheDir := r.sourceCacheDir(srcPath)
	runLocked := func(sctx context.Context) error {
		var profWaitMs atomic.Int64
		trackCtx := proc.WithLockWaitTracker(sctx, &profWaitMs)
		lctx, unlock, err := adapter.LockDevice(trackCtx, r.defaultDev)
		if spans := proc.CompletedLockWaitSpans(trackCtx); len(spans) > 0 && r.ledgerDB != nil && r.campaignID != "" {
			prefix := fmt.Sprintf("prof-lock-%s-%d", r.campaignID, time.Now().UTC().UnixNano())
			if rerr := r.ledgerDB.RecordGPULockWaitSpans(context.WithoutCancel(sctx), r.campaignID, prefix, "", spans); rerr != nil {
				recordEngineRSIFailure(context.WithoutCancel(sctx), r.ledgerDB, r.campaignID, "profile:lock_wait_span_failed", rerr)
			}
		}
		if err != nil {
			usedBackend, text, reason = "none", "", "GPU lock: "+err.Error()
			return err
		}
		defer unlock()
		tProf := time.Now()
		usedBackend, text, reason = r.runProfileLocked(lctx, srcPath, cases, eff, cacheDir)
		netProfMs := time.Since(tProf).Milliseconds()
		if netProfMs > 0 && r.ledgerDB != nil && r.campaignID != "" && eff != "none" &&
			(usedBackend != "none" || lctx.Err() != nil || len(r.effectiveProfileCmd()) > 0 || r.cfg.T1Resident != nil || !r.isSyntheticAdapter()) {
			jid := fmt.Sprintf("prof-gpu-%s-%d", r.campaignID, time.Now().UTC().UnixNano())
			if rerr := r.ledgerDB.RecordProfileGPUMillis(context.WithoutCancel(sctx), r.campaignID, jid, netProfMs); rerr != nil {
				recordEngineRSIFailure(context.WithoutCancel(sctx), r.ledgerDB, r.campaignID, "profile:gpu_meter_failed", rerr)
			}
		}
		return nil
	}
	if r.sched != nil {
		r.gpuJobSeq++
		jobID := fmt.Sprintf("%s-profile-%d", nonEmpty(r.activeSubID, nonEmpty(r.campaignID, "opt")), r.gpuJobSeq)
		_, _ = r.sched.Submit(ctx, scheduler.WorkItem{
			ID:         jobID,
			CampaignID: r.campaignID,
			Kind:       scheduler.ResourceProfile,
			Slot:       fmt.Sprintf("slot-%d", r.defaultDev),
			Preflight:  r.preflightIDs,
			Execute:    runLocked,
		})
		return usedBackend, text, reason
	}
	_ = runLocked(ctx)
	return usedBackend, text, reason
}

func (r *optimizeRun) runProfileLocked(lctx context.Context, srcPath string, cases []int, eff, cacheDir string) (usedBackend, text, reason string) {
	var extraEnv []string
	if r.cfg.Adapter != nil {
		extraEnv = r.cfg.Adapter.ResolveIsolateEnv()
	}

	var readinessOverride *probe.ProfilerReadiness
	// Keep synthetic unit-test adapters hermetic unless an explicit profiler backend was requested.
	if r.isSyntheticAdapter() && (eff == "" || eff == "auto") {
		empty := probe.ProfilerReadiness{Tier: "none"}
		readinessOverride = &empty
	}
	activeReadiness := probe.ProfilerReadiness{}
	if readinessOverride != nil {
		activeReadiness = *readinessOverride
	} else {
		activeReadiness = probe.DetectProfilerReadiness("", nil)
	}
	platformHint := strings.TrimSpace(campaignArchName(r.cfg) + " " + r.cfg.Monitor)
	hasVendorProfiler := profiler.HasMatchingVendorProfiler(activeReadiness, platformHint, eff)

	tmpl := r.effectiveProfileCmd()
	explicitProfCmd := len(r.cfg.ProfileCmd) > 0 ||
		(r.cfg.Adapter == nil && len(tmpl) > 0) ||
		(r.cfg.Adapter != nil && r.cfg.Adapter.HasExplicitProfileCmd())

	if r.cfg.Adapter != nil && r.cfg.Adapter.CanPrecompile() && (explicitProfCmd || hasVendorProfiler) &&
		len(cases) > 0 && strings.TrimSpace(cacheDir) != "" {
		var missingCases []int
		for _, cid := range cases {
			art := r.cfg.Adapter.ExpectedArtifactPath(cacheDir, cid)
			if art == "" {
				continue
			}
			if _, serr := os.Stat(art); serr != nil {
				missingCases = append(missingCases, cid)
			}
		}
		if len(missingCases) > 0 {
			if perr := r.cfg.Adapter.Precompile(adapter.MultiMeasureRequest{
				Ctx:         lctx,
				SourcePath:  srcPath,
				Cases:       missingCases,
				Mode:        "public",
				Seed:        r.cfg.EffectiveSeed(),
				CacheRoot:   r.sharedCache,
				DeviceIndex: r.defaultDev,
			}); perr != nil {
				return "none", "", "precompile for profile failed: " + trimMax(perr.Error(), 400)
			}
		}
	}

	if eff != "" && eff != "auto" && eff != "resident" && explicitProfCmd && len(tmpl) > 0 && strings.Contains(strings.Join(tmpl, " "), "{backend}") {
		expanded := make([]string, len(tmpl))
		for i, a := range tmpl {
			expanded[i] = strings.ReplaceAll(a, "{backend}", eff)
		}
		if p := runProfileCases(lctx, expanded, srcPath, cases, cacheDir, r.defaultDev, extraEnv...); p != "" {
			return eff, p, ""
		}
		return "none", "", "profile_cmd failed or printed nothing"
	}

	var primaryCmd []string
	var primaryCases []string
	if len(tmpl) > 0 && len(cases) > 0 && (explicitProfCmd || hasVendorProfiler) {
		primaryCmd = expandProfileCmd(tmpl, srcPath, cases[0], cacheDir, r.defaultDev)
		primaryCases = []string{strconv.Itoa(cases[0])}
	}

	adapterFn := func() (string, string, string) {
		var reasons []string
		if r.cfg.T1Resident != nil {
			p, perr := r.cfg.T1Resident.Profile(lctx, srcPath, cases, r.cfg.EffectiveSeed(), r.sharedCache)
			if perr == nil && strings.TrimSpace(p) != "" {
				return "resident", p, ""
			}
			if perr != nil {
				reasons = append(reasons, "resident worker: "+trimMax(perr.Error(), 400))
			}
		} else {
			reasons = append(reasons, "no resident worker is configured (resident_cmd in the campaign config)")
		}
		if explicitProfCmd && len(tmpl) > 0 {
			if p := runProfileCases(lctx, tmpl, srcPath, cases, cacheDir, r.defaultDev, extraEnv...); strings.TrimSpace(p) != "" {
				return "profile_cmd", p, ""
			}
			reasons = append(reasons, "profile_cmd failed or printed nothing")
		} else {
			reasons = append(reasons, "no profile_cmd is configured")
		}
		return "none", "", strings.Join(reasons, "; ")
	}

	profEnv := append([]string{}, extraEnv...)
	profEnv = append(profEnv, adapter.HeldEnv(lctx)...)
	res := profiler.RunCascade(profiler.CascadeConfig{
		Base: profiler.RunConfig{
			Ctx:         lctx,
			Env:         profEnv,
			Command:     primaryCmd,
			Verifier:    r.cfg.Verifier,
			ArchSpec:    r.cfg.ArchSpec,
			Cases:       primaryCases,
			MemoryStore: r.cfg.MemoryStore,
		},
		ExplicitBackend:  eff,
		PlatformHint:     platformHint,
		CacheDir:         cacheDir,
		Readiness:        &activeReadiness,
		ProbeRegistry:    r.probeReg,
		SearchRoots:      r.profileSearchRoots(srcPath),
		AdapterProfileFn: adapterFn,
	})
	if strings.TrimSpace(res.Summary) == "" {
		return "none", "", res.Reason
	}
	return res.BackendUsed, res.Summary, ""
}

func (r *optimizeRun) profileSearchRoots(srcPath string) []string {
	var roots []string
	for _, p := range []string{srcPath, r.cfg.originControlPath, r.cfg.ControlPath} {
		if strings.TrimSpace(p) != "" {
			roots = append(roots, p)
		}
	}
	return roots
}

// resolveHardwareProfile loads an explicit or auto-matched hardware profile (from MemoryStore
// and public hardware/profiles/) and merges verified metrics into ArchSpec.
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
	if r.cfg.LintPolicy == nil && !r.cfg.SkipT0 {
		if pol, _, perr := memory.LoadHardwareLintPolicy(pubDir, prof.Fingerprint.Hardware.Backend); perr == nil && pol != nil {
			r.cfg.LintPolicy = pol
		}
	}
	r.hardwareSummary = prof.CompactSummary(1000)
	r.sum.HardwareSummary = r.hardwareSummary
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

func (r *optimizeRun) profileBaseline(ctx context.Context) {
	if r.cfg.ProfileSummary == "" && r.canProfile() && len(r.cfg.Cases) > 0 {
		var prof, usedBackend string
		r.probeReg.Register(probe.NewFuncProbe("baseline-profile", probe.KindProfiler, func(pctx context.Context) probe.Report {
			profCases := r.selectHotspotCases(r.baselineUs)
			usedBackend, prof, _ = r.runProfile(pctx, r.cfg.ControlPath, profCases, "")
			st := probe.StatusPass
			if prof == "" {
				st = probe.StatusWarn
			}
			return probe.Report{Status: st, Metrics: map[string]any{"bytes": len(prof), "cases": len(profCases), "backend": usedBackend}}
		}))
		_, _ = r.probeReg.RunOne(ctx, "baseline-profile")
		if prof != "" {
			header := "baseline (root)"
			if usedBackend != "" && usedBackend != "none" {
				header += " [" + usedBackend + "]"
			}
			r.cfg.ProfileSummary = header + ":\nprofile: " + prof
			r.sum.Telemetry.ProfileRuns++
		}
	}
}

func (r *optimizeRun) initLongHorizon(ctx context.Context) {
	if r.cfg.EnableLongHorizon || r.cfg.Store != nil {
		lhArchTag := ""
		if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.Name != "" {
			lhArchTag = strings.TrimSpace(r.cfg.ArchSpec.Name)
		}
		r.lh = newLongHorizonEngine(ctx, r.cfg.Store, r.campaignID, lhArchTag, r.cfg.NumIslands)
		r.lh.waveWidth = r.cfg.WaveWidth
		r.lh.holdoutTask = holdoutTask(r.cfg)
		r.lh.baselineUs = r.baselineUs
		if r.cfg.StateFile != "" {
			r.lh.rsiDir = store.RSIDir(filepath.Dir(filepath.Dir(r.cfg.StateFile)))
		} else if r.cfg.Store != nil && r.cfg.Store.Path() != "" {
			r.lh.rsiDir = store.RSIDir(filepath.Dir(r.cfg.Store.Path()))
		}
		r.lh.replay(r.arch)
		if r.cfg.Store != nil {
			// Refresh activeHint after rsiDir and waveWidth are configured so ratchet-evicted
			// experience entries and wave-width vetoes apply to the very first campaign_next.
			r.lh.activeHint = r.lh.RecallForMode(ctx, "", "q2")
		}
		if r.lh.waveWidth == 0 && r.cfg.ArchSpec != nil && r.cfg.ArchSpec.WarpSize != nil {
			r.lh.waveWidth = int(*r.cfg.ArchSpec.WarpSize)
		}
		if r.bandit.Steps == 0 && (r.cfg.MemoryStore != nil || r.cfg.Store != nil) {
			r.sum.Telemetry.BanditWarmPriorsLoaded = WarmStartBandit(ctx, r.bandit, r.cfg.MemoryStore, r.cfg.Store)
		}
	}
}

func (r *optimizeRun) addIRDiagnosis() {
	if r.cfg.IRFilePath != "" && r.cfg.Verifier != nil {
		if irBytes, err := os.ReadFile(r.cfg.IRFilePath); err == nil {
			if irRep, derr := r.cfg.Verifier.DiagnoseIR(string(irBytes), "auto"); derr == nil && irRep.Summary != "" {
				if strings.Contains(r.cfg.ProfileSummary, irRep.Summary) {
					return
				}
				if r.cfg.ProfileSummary != "" {
					r.cfg.ProfileSummary += "\n"
				}
				r.cfg.ProfileSummary += irRep.Summary
			}
		}
	}
}
