package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// confirmSeedOffset shifts the adapter seed so the confirmation run uses fresh inputs
// disjoint from search-phase Set A, Set B, and post-benchmark replay inputs.
const confirmSeedOffset = adapter.ConfirmSeedOffset

// maxConfirmAttempts bounds how many runner-ups are re-tested when the champion fails.
const maxConfirmAttempts = 3

// confirmPairs is the number of pairs that a re-test plans per case.
func confirmPairs(pairedProcs int) int { return max(pairedProcs, 4) * 2 }

// confirmsChampion reports whether this run re-tests its best candidate before reporting it.
func (r *optimizeRun) confirmsChampion() bool {
	return !r.cfg.SkipChampionConfirm && r.cfg.Adapter != nil && r.cfg.Verifier != nil
}

// confirmChampion re-screens the best candidate with fresh inputs and twice the paired
// processes. A champion that fails is demoted (Valid=false) and the next best is tried.
// Selecting the maximum of N noisy estimates biases the winner upward; only a confirmed
// champion is reported as an improvement. A non-nil error means that the re-test could not run,
// which says nothing about the candidate.
func (r *optimizeRun) confirmChampion(ctx context.Context) error {
	if !r.confirmsChampion() {
		return nil
	}
	procs := confirmPairs(r.cfg.PairedProcs)
	seed := r.cfg.Seed
	if seed == 0 {
		seed = 20260101
	}
	seed += confirmSeedOffset
	pruneTried := make(map[string]bool)
	staleSkipped := make(map[string]bool)
	for attempt := 0; attempt < maxConfirmAttempts; attempt++ {
		best, isFallback := r.arch.confirmTarget()
		if best == nil {
			return nil
		}
		if best.StaleSource != "" {
			r.mu.Lock()
			best.Valid = false
			best.Staged = false
			best.StagingRemaining = 0
			best.Verdict = ""
			best.CaseVerdicts = nil
			r.arch.rebuildDerived()
			r.arch.RebuildPerCaseBest()
			r.mu.Unlock()
			if !staleSkipped[best.ID] {
				staleSkipped[best.ID] = true
				attempt--
			}
			continue
		}
		if best.SourceHash != "" {
			diskBytes, rerr := os.ReadFile(best.SourcePath)
			if rerr != nil || hashContent(string(diskBytes)) != best.SourceHash {
				r.mu.Lock()
				best.StaleSource = "source file changed or unreadable before champion confirmation"
				best.Valid = false
				best.Staged = false
				best.StagingRemaining = 0
				best.Verdict = ""
				best.CaseVerdicts = nil
				r.arch.rebuildDerived()
				r.arch.RebuildPerCaseBest()
				r.mu.Unlock()
				if !staleSkipped[best.ID] {
					staleSkipped[best.ID] = true
					attempt--
				}
				continue
			}
		}
		if best.Confirmed != nil { // by an earlier run on the same state file; a failed one is not valid
			r.sum.Telemetry.ChampionConfirmed = true
			return nil
		}
		if r.cfg.EnableDropout && !isFallback && !pruneTried[best.ID] {
			pruneTried[best.ID] = true
			if pruned, ok := r.runOptimizationDropout(ctx, best); ok && pruned != nil {
				best = pruned
				attempt-- // if the pruned variant fails, its unpruned original is still due a re-test
			}
		}
		if r.cfg.T1Resident != nil {
			_ = r.cfg.T1Resident.Close()
		}
		r.sum.Telemetry.ChampionConfirmRuns++
		cfg := r.screenConfig(best.ID, best.SourcePath, best.Family)
		cfg.EpisodeID = "confirm-" + best.ID
		cfg.CacheFile = filepath.Join(r.outDir, "confirm-t1-cache.json")
		cfg.OutputDir = filepath.Join(r.outDir, "confirm-"+best.ID)
		cfg.SkipT0 = true // already passed T0 in the loop
		cfg.PairedProcs = procs
		cfg.Seed = seed
		// The re-test runs in fresh isolated processes with fresh seed+1000003 (never reusing the search-phase
		// resident worker or adaptive early-stop), preserving stage_t2.go's strict confirmation isolation contract.
		cfg.MemoryStore = nil
		cfg.T1Resident = nil
		cfg.ResidentT2 = false
		cfg.T1PruneMaxRegressionPct = 0
		cfg.T1PruneAuditRate = 0
		cfg.AdaptiveT2 = false
		cfg.EarlyStopLambda = nil
		cfg.ResultCacheFile = ""
		cfg.Confirmation = true
		rep, err := r.screen(ctx, cfg)
		if stopsRun(ctx, err) {
			return fmt.Errorf("champion re-test of %s: %w", best.ID, err)
		}
		confirmed := err == nil && rep.Passed && rep.Aggregate != nil
		best.Confirmed = &confirmed
		if rep.Aggregate != nil {
			g := rep.Aggregate.GainPct
			best.ConfirmGainPct = &g
		}
		if confirmed {
			best.Valid = true
			best.ConfirmEvidence = rep.RetestEvidence
			if isFallback {
				best.Verdict = "GAIN"
				best.SpeedupPct = *best.ConfirmGainPct
				r.mu.Lock()
				r.arch.rebuildDerived()
				r.mu.Unlock()
			}
			execPairs := procs
			if rep.PromotionStats.T2ProcsExecuted >= 2 {
				execPairs = rep.PromotionStats.T2ProcsExecuted / 2
			}
			best.ConfirmReason = fmt.Sprintf("fresh re-test (seed+%d, %d paired procs) passed", confirmSeedOffset, execPairs)
			r.sum.Telemetry.ChampionConfirmed = true
			spRatio := 1.0
			if ratio, ok := memory.SpeedupFromReductionPct(*best.ConfirmGainPct); ok {
				spRatio = round3(ratio)
			}
			cg := round3(*best.ConfirmGainPct)
			r.appendAttribution(ctx, AttributionRecord{
				Kind:          "confirm",
				StepID:        "confirm-" + best.ID,
				ParentID:      best.ParentID,
				MechanismTag:  best.Family,
				Verdict:       "CONFIRMED_GAIN",
				Valid:         true,
				GainVsRootPct: cg,
				SpeedupVsRoot: spRatio,
			})
			r.recordRetestEpisode(best, rep, cfg.OutputDir, true)
			return nil
		}
		best.ConfirmReason = confirmFailure(rep, err)
		if err == nil { // a re-test that did not run refutes nothing
			r.recordRetestEpisode(best, rep, cfg.OutputDir, false)
		}
		if !isFallback {
			r.demote(ctx, best)
		} else {
			r.mu.Lock()
			r.arch.rebuildDerived()
			r.mu.Unlock()
		}
		r.arch.RebuildPerCaseBest()
	}
	return nil
}

// confirmTarget returns the candidate that the next re-test is about, or nil when nothing beat the
// baseline. isFallback marks one that was not accepted in the loop.
func (a *Archive) confirmTarget() (best *Candidate, isFallback bool) {
	if best = a.Best(); best != nil && best.ID != "root" && best.SpeedupPct > 0 {
		return best, false
	}
	best = a.BestFallbackForConfirm()
	return best, best != nil
}

func confirmFailure(rep funnel.ScreenReport, err error) string {
	switch {
	case err != nil:
		return "confirmation error: " + err.Error()
	case rep.Reason != "":
		msg := "confirmation failed: " + rep.Reason
		if diag := compactRecentField(rep.DiagnosticTrace, 280, "..."); diag != "" && !strings.Contains(msg, diag) {
			msg += " (" + diag + ")"
		}
		return msg
	case rep.Aggregate != nil:
		return "confirmation failed: worst verdict " + rep.Aggregate.WorstVerdict
	default:
		return "confirmation failed: worst verdict UNKNOWN"
	}
}

// demote removes a candidate that failed the re-test from every place that offers it as a parent.
func (r *optimizeRun) demote(ctx context.Context, c *Candidate) {
	r.mu.Lock()
	defer r.mu.Unlock()
	c.Valid = false
	r.arch.rebuildDerived()
	src, _ := os.ReadFile(c.SourcePath)
	node, codeLen := *c, len(src)
	r.learn(ctx, func(ctx context.Context) { r.storeNodeLocked(ctx, node, codeLen) })
}

// recordRetestEpisode records the outcome of a fresh-seed confirmation re-test. The ledger is append-only,
// so the new episode names the one that it replaces, and memory.EffectiveEpisodes resolves the pair.
// Only a passing confirmation sets confirmed="true" so mid-campaign provisional gains never enter Verified Gains.
func (r *optimizeRun) recordRetestEpisode(c *Candidate, rep funnel.ScreenReport, outDir string, confirmed bool) {
	if r.cfg.MemoryStore == nil || c.EpisodeID == "" {
		return
	}
	orig, ok, err := r.cfg.MemoryStore.GetEpisode(c.EpisodeID)
	if err != nil || !ok {
		return
	}
	src, err := os.ReadFile(c.SourcePath)
	if err != nil {
		return
	}
	paired, _ := os.ReadFile(filepath.Join(outDir, "paired.json")) // absent when the re-test ended before T2
	verdict := funnel.EpisodeVerdict(rep)
	summary := fmt.Sprintf("re-test of %s with fresh inputs: stage=%s verdict=%s", c.ID, rep.StageReached, verdict)
	if rep.Aggregate != nil {
		summary += fmt.Sprintf(" latency=%+.1f%%", -rep.Aggregate.GainPct)
	}
	meta := map[string]string{memory.SupersedesKey: orig.ID}
	for _, k := range []string{
		memory.MetaArch,
		memory.MetaSubmissionID,
		memory.MetaBottleneck,
		memory.MetaTask,
		memory.MetaCampaignID,
		memory.MetaNRegs,
		memory.MetaNSpills,
		memory.MetaSharedBytes,
		memory.MetaHeldFixed,
	} {
		if v := orig.Metadata[k]; v != "" {
			meta[k] = v
		}
	}
	if meta[memory.MetaCampaignID] == "" && r.campaignID != "" {
		meta[memory.MetaCampaignID] = r.campaignID
	}
	if meta[memory.MetaTask] == "" {
		if tk := nonEmpty(r.cfg.taskName, memory.CanonicalTaskName(r.cfg.ControlPath)); tk != "" {
			meta[memory.MetaTask] = tk
		}
	}
	if rep.NRegs != nil && *rep.NRegs > 0 {
		meta[memory.MetaNRegs] = strconv.Itoa(*rep.NRegs)
	}
	if rep.NSpills != nil && *rep.NSpills > 0 {
		meta[memory.MetaNSpills] = strconv.Itoa(*rep.NSpills)
	}
	if rep.SharedBytes != nil && *rep.SharedBytes > 0 {
		meta[memory.MetaSharedBytes] = strconv.FormatInt(*rep.SharedBytes, 10)
	}
	if confirmed && verdict == "GAIN" {
		meta[memory.MetaConfirmed] = "true"
	} else {
		meta[memory.MetaConfirmed] = "false"
	}
	_, _ = r.cfg.MemoryStore.AppendEpisode(memory.EpisodeInput{
		ID:            orig.ID + "-retest",
		Kind:          orig.Kind,
		Parent:        orig.Parent,
		Cases:         orig.Cases,
		Family:        orig.Family,
		Verdict:       verdict,
		OracleVersion: orig.OracleVersion,
		Summary:       summary + " (" + c.ConfirmReason + ")",
		Content:       orig.Content,
		ControlSrc:    string(r.ctrlRaw),
		CandidateSrc:  string(src),
		Trace:         rep.DiagnosticTrace,
		PairedJSON:    paired,
		Metadata:      meta,
	})
}

// selectProfileCases picks up to two representative cases so profiling never sees only the
// smallest shape: baseline gets [first, last]; measured candidates get [first, slowest] (or
// [first, last] when first is already the slowest).
func selectProfileCases(cases []int, caseLats map[int]float64) []int {
	if len(cases) == 0 {
		return nil
	}
	if len(cases) == 1 {
		return []int{cases[0]}
	}
	first := cases[0]
	last := cases[len(cases)-1]
	if len(caseLats) == 0 {
		return []int{first, last}
	}
	slowest := -1
	slowestLat := -1.0
	for _, cid := range cases {
		if lat, ok := caseLats[cid]; ok && lat > slowestLat {
			slowestLat = lat
			slowest = cid
		}
	}
	if slowest < 0 || slowest == first {
		return []int{first, last}
	}
	return []int{first, slowest}
}

// runProfileCases runs runProfileCmd on each selected representative case and joins the outputs.
func runProfileCases(ctx context.Context, tmpl []string, source string, cases []int, cacheDir string, device int, extraEnv ...string) string {
	if len(tmpl) == 0 || len(cases) == 0 {
		return ""
	}
	var parts []string
	for _, cid := range cases {
		s := runProfileCmd(ctx, tmpl, source, cid, cacheDir, device, extraEnv...)
		if s == "" {
			continue
		}
		parts = append(parts, s)
	}
	joined := strings.Join(parts, "\n")
	if len(joined) > 4000 {
		joined = joined[:4000] + " ...[truncated]"
	}
	return joined
}

// expandProfileCmd fills the {source}, {case}, {cache_dir}, {artifact} and {device_index} placeholders.
func expandProfileCmd(tmpl []string, source string, caseID int, cacheDir string, device ...int) []string {
	devStr := "0"
	if len(device) > 0 {
		devStr = strconv.Itoa(device[0])
	}
	args := make([]string, len(tmpl))
	for i, a := range tmpl {
		a = strings.ReplaceAll(a, "{source}", source)
		a = strings.ReplaceAll(a, "{case}", strconv.Itoa(caseID))
		a = strings.ReplaceAll(a, "{device_index}", devStr)
		if cacheDir != "" {
			if strings.Contains(a, "{artifact}") {
				a = strings.ReplaceAll(a, "{artifact}", resolveProfileArtifactPath(cacheDir, caseID))
			}
			a = strings.ReplaceAll(a, "{cache_dir}", cacheDir)
		}
		args[i] = a
	}
	return args
}

func resolveProfileArtifactPath(cacheDir string, caseID int) string {
	for _, cand := range []string{
		fmt.Sprintf("kernel_case_%d", caseID),
		"kernel_shared",
	} {
		matches, _ := filepath.Glob(filepath.Join(cacheDir, cand+"*"))
		if len(matches) > 0 {
			return matches[0]
		}
	}
	return filepath.Join(cacheDir, "kernel_shared")
}

// runProfileCmd runs the optional per-candidate profiler and returns a bounded summary. It holds the
// GPU, because a profiler would disturb the measurements of another run on the same device.
func runProfileCmd(ctx context.Context, tmpl []string, source string, caseID int, cacheDir string, device int, extraEnv ...string) string {
	if len(tmpl) == 0 {
		return ""
	}
	args := expandProfileCmd(tmpl, source, caseID, cacheDir, device)
	ctx, unlock, err := adapter.LockDevice(ctx, device)
	if err != nil {
		return ""
	}
	defer unlock()
	env := append([]string{}, extraEnv...)
	env = append(env, adapter.HeldEnv(ctx)...)
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command:      args,
		Env:          env,
		Timeout:      300 * time.Second,
		GuardOrphans: true,
	})
	if err != nil {
		return ""
	}
	s := strings.TrimSpace(string(res.Stdout))
	if len(s) > 2000 {
		s = s[:2000] + " ...[truncated]"
	}
	return s
}
