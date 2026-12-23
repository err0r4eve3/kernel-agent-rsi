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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// confirmSeedOffset shifts the adapter seed so the confirmation run uses fresh inputs.
const confirmSeedOffset = 7919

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
		best := r.arch.Best()
		isFallback := false
		if best == nil || best.ID == "root" || best.SpeedupPct <= 0 {
			if fb := r.arch.BestFallbackForConfirm(); fb != nil {
				best = fb
				isFallback = true
			} else {
				return nil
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
		r.sum.Telemetry.ChampionConfirmRuns++
		cfg := r.screenConfig(best.ID, best.SourcePath, best.Family)
		cfg.EpisodeID = "confirm-" + best.ID
		cfg.CacheFile = filepath.Join(r.outDir, "confirm-t1-cache.json")
		cfg.OutputDir = filepath.Join(r.outDir, "confirm-"+best.ID)
		cfg.SkipT0 = true // already passed T0 in the loop
		cfg.PairedProcs = procs
		cfg.Seed = seed
		// The re-test is a plain full measurement: no memory episode and no shortcuts.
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
			best.ConfirmReason = fmt.Sprintf("fresh re-test (seed+%d, %d paired procs) passed", confirmSeedOffset, procs)
			r.sum.Telemetry.ChampionConfirmed = true
			r.storeConfirmedGain(ctx, best)
			return nil
		}
		best.ConfirmReason = confirmFailure(rep, err)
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

func confirmFailure(rep funnel.ScreenReport, err error) string {
	switch {
	case err != nil:
		return "confirmation error: " + err.Error()
	case rep.Reason != "":
		return "confirmation failed: " + rep.Reason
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

// storeConfirmedGain writes the long-term experience of a gain once the re-test has passed.
func (r *optimizeRun) storeConfirmedGain(ctx context.Context, c *Candidate) {
	if r.lh == nil {
		return
	}
	src, err := os.ReadFile(c.SourcePath)
	if err != nil {
		return
	}
	parentSrc := r.ctrlRaw
	if p := r.arch.byID[c.ParentID]; p != nil && p.ID != "root" {
		if parentSrc, err = os.ReadFile(p.SourcePath); err != nil {
			return
		}
	}
	gain := *c
	gain.SpeedupPct = *c.ConfirmGainPct // the in-loop value is biased upward
	r.lh.storeGain(ctx, gain, string(parentSrc), string(src), &r.sum)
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
