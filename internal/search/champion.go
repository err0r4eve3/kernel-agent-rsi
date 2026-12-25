package search

import (
	"context"
	"fmt"
	"math"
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

// confirmsChampion reports whether this run re-tests its best candidate before reporting it.
func (r *optimizeRun) confirmsChampion() bool {
	return !r.cfg.SkipChampionConfirm && r.cfg.Adapter != nil && r.cfg.Verifier != nil
}

// best returns the candidate to report: a confirmed one or the root when the re-test is on.
func (r *optimizeRun) best() *Candidate {
	if r.confirmsChampion() {
		return r.arch.BestConfirmed()
	}
	return r.arch.Best()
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
	procs := maxInt(r.cfg.PairedProcs, 4) * 2
	seed := r.cfg.Seed
	if seed == 0 {
		seed = 20260101
	}
	seed += confirmSeedOffset
	pruneTried := make(map[string]bool)
	for attempt := 0; attempt < maxConfirmAttempts; attempt++ {
		best, isFallback := r.arch.confirmTarget()
		if best == nil {
			return nil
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
			if best.ConfirmGainPct != nil && *best.ConfirmGainPct < 100 {
				spRatio = round3(100.0 / (100.0 - *best.ConfirmGainPct))
			}
			cg := 0.0
			if best.ConfirmGainPct != nil {
				cg = round3(*best.ConfirmGainPct)
			}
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
			r.storeConfirmedGain(ctx, best)
			return nil
		}
		best.ConfirmReason = confirmFailure(rep, err)
		if err == nil { // a re-test that did not run refutes nothing
			r.recordFailedRetest(best, rep, cfg.OutputDir)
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
	r.storeNodeLocked(ctx, *c, len(src))
}

// recordFailedRetest corrects the memory after a failed re-test. The ledger is append-only, so the new
// episode names the one that it replaces, and memory.EffectiveEpisodes resolves the pair.
func (r *optimizeRun) recordFailedRetest(c *Candidate, rep funnel.ScreenReport, outDir string) {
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
	_, _ = r.cfg.MemoryStore.AppendEpisode(memory.EpisodeInput{
		ID:            orig.ID + "-retest",
		Kind:          orig.Kind,
		Parent:        orig.Parent,
		Cases:         orig.Cases,
		Family:        orig.Family,
		Verdict:       verdict,
		OracleVersion: orig.OracleVersion,
		Summary:       summary + " (" + c.ConfirmReason + ")",
		ControlSrc:    string(r.ctrlRaw),
		CandidateSrc:  string(src),
		Trace:         rep.DiagnosticTrace,
		PairedJSON:    paired,
		Metadata:      map[string]string{memory.SupersedesKey: orig.ID},
	})
}

// storeConfirmedGain writes the long-term experience of a gain once the re-test has passed. The
// re-tested gain is relative to the root, so it is shared among the steps of the lineage in proportion
// to their in-loop log speedups: each family gets its own part, and the parts multiply to the re-test.
func (r *optimizeRun) storeConfirmedGain(ctx context.Context, c *Candidate) {
	if r.lh == nil {
		return
	}
	// An ancestor that was refuted or never accepted (a staged parent) is skipped: its change counts as part of the next step. An ancestor that an
	// earlier run confirmed has been credited, so the lineage starts there.
	lineage := []*Candidate{c}
	seen := map[string]bool{c.ID: true}
	base := r.arch.byID["root"]
	for p := r.arch.byID[c.ParentID]; p != nil && p.ID != "root" && !seen[p.ID]; p = r.arch.byID[p.ParentID] {
		seen[p.ID] = true
		if p.Confirmed != nil && *p.Confirmed {
			base = p
			break
		}
		if p.Confirmed == nil && p.Valid {
			lineage = append(lineage, p)
		}
	}
	total := logSpeedup(c.confirmedGainPct())
	prev := 0.0
	if base != nil && base.ID != "root" {
		total -= logSpeedup(base.confirmedGainPct())
		prev = logSpeedup(base.SpeedupPct)
	}
	steps := make([]float64, len(lineage))
	sum := 0.0
	for i := len(lineage) - 1; i >= 0; i-- {
		cur := logSpeedup(lineage[i].SpeedupPct)
		steps[i] = math.Max(0, cur-prev)
		sum += steps[i]
		prev = cur
	}
	if total <= 0 || sum <= 0 {
		return
	}
	parent := base
	for i := len(lineage) - 1; i >= 0; i-- {
		node := lineage[i]
		if steps[i] > 0 {
			src, ok := r.measuredSource(node)
			parentSrc, pok := r.measuredSource(parent)
			if ok && pok {
				gain := *node
				gain.SpeedupPct = 100 * (1 - math.Exp(-total*steps[i]/sum))
				r.learn(ctx, func(ctx context.Context) { r.lh.storeGain(ctx, gain, parentSrc, src, &r.sum) })
			}
		}
		parent = node
	}
}

// logSpeedup turns a latency reduction in % into a log speedup, which adds up along a lineage. A
// candidate that is slower than the root counts as 0, like in computeParentDeltaPct.
func logSpeedup(gainPct float64) float64 {
	return -math.Log1p(-math.Min(math.Max(gainPct, 0), 99.9) / 100)
}

// measuredSource reads the source that was measured, or fails when the file no longer holds it.
func (r *optimizeRun) measuredSource(c *Candidate) (string, bool) {
	if c == nil || c.ID == "root" {
		return string(r.ctrlRaw), true
	}
	if c.StaleSource != "" {
		return "", false
	}
	b, err := os.ReadFile(c.SourcePath)
	return string(b), err == nil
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
func runProfileCases(ctx context.Context, tmpl []string, source string, cases []int, cacheDir string, device int) string {
	if len(tmpl) == 0 || len(cases) == 0 {
		return ""
	}
	var parts []string
	for _, cid := range cases {
		s := runProfileCmd(ctx, tmpl, source, cid, cacheDir, device)
		if s == "" {
			continue
		}
		if len(s) > 2000 {
			s = s[:2000] + " ...[truncated]"
		}
		parts = append(parts, s)
	}
	joined := strings.Join(parts, "\n")
	if len(joined) > 4000 {
		joined = joined[:4000] + " ...[truncated]"
	}
	return joined
}

// expandProfileCmd fills the {source}, {case} and {cache_dir} placeholders.
func expandProfileCmd(tmpl []string, source string, caseID int, cacheDir string) []string {
	args := make([]string, len(tmpl))
	for i, a := range tmpl {
		a = strings.ReplaceAll(a, "{source}", source)
		a = strings.ReplaceAll(a, "{case}", strconv.Itoa(caseID))
		if cacheDir != "" {
			a = strings.ReplaceAll(a, "{cache_dir}", cacheDir)
		}
		args[i] = a
	}
	return args
}

// runProfileCmd runs the optional per-candidate profiler and returns a bounded summary. It holds the
// GPU, because a profiler would disturb the measurements of another run on the same device.
func runProfileCmd(ctx context.Context, tmpl []string, source string, caseID int, cacheDir string, device int) string {
	if len(tmpl) == 0 {
		return ""
	}
	args := expandProfileCmd(tmpl, source, caseID, cacheDir)
	ctx, unlock, err := adapter.LockDevice(ctx, device)
	if err != nil {
		return ""
	}
	defer unlock()
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command:      args,
		Env:          adapter.HeldEnv(ctx),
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
