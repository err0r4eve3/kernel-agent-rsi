package search

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
)

// confirmSeedOffset shifts the adapter seed so the confirmation run uses fresh inputs.
const confirmSeedOffset = 7919

// maxConfirmAttempts bounds how many runner-ups are re-tested when the champion fails.
const maxConfirmAttempts = 3

func joinNonEmpty(parts ...string) string {
	var out []string
	for _, p := range parts {
		if strings.TrimSpace(p) != "" {
			out = append(out, strings.TrimSpace(p))
		}
	}
	return strings.Join(out, "\n")
}

// confirmChampion re-screens the best candidate with fresh inputs and twice the paired
// processes. A champion that fails is demoted (Valid=false) and the next best is tried.
// Selecting the maximum of N noisy estimates biases the winner upward; only a confirmed
// champion is reported as an improvement.
func confirmChampion(ctx context.Context, cfg *OptimizeConfig, arch *Archive, sum *OptimizeSummary, outDir, sharedCache string, dev int) {
	if cfg.SkipChampionConfirm || cfg.Adapter == nil || cfg.Verifier == nil {
		return
	}
	procs := cfg.PairedProcs
	if procs < 4 {
		procs = 4
	}
	procs *= 2
	seed := cfg.Seed
	if seed == 0 {
		seed = 20260101
	}
	for attempt := 0; attempt < maxConfirmAttempts; attempt++ {
		if ctx.Err() != nil {
			return
		}
		best := arch.Best()
		if best == nil || best.ID == "root" || best.SpeedupPct <= 0 {
			return
		}
		sum.Telemetry.ChampionConfirmRuns++
		rep, err := funnel.RunScreen(funnel.ScreenConfig{
			ControlPath:   cfg.ControlPath,
			CandidatePath: best.SourcePath,
			Cases:         cfg.Cases,
			Adapter:       cfg.Adapter,
			Verifier:      cfg.Verifier,
			ArchSpec:      cfg.ArchSpec,
			EpisodeID:     "confirm-" + best.ID,
			Family:        best.Family,
			CacheFile:       filepath.Join(outDir, "confirm-t1-cache.json"),
			OutputDir:       filepath.Join(outDir, "confirm-"+best.ID),
			SharedCacheRoot: sharedCache,
			SkipT0:          true, // already passed T0 in the loop
			Policy:          cfg.LintPolicy,
			TimingMode:    cfg.TimingMode,
			FlushBytes:    cfg.FlushBytes,
			PairedProcs:   procs,
			PairedSamples: cfg.PairedSamples,
			Monitor:       cfg.Monitor,
			DeviceIndex:   dev,
			Seed:          seed + confirmSeedOffset,
			CaseWeights:   cfg.CaseWeights,
		})
		if err == nil && rep.Passed && rep.Aggregate != nil {
			t := true
			g := rep.Aggregate.GainPct
			best.Confirmed = &t
			best.ConfirmGainPct = &g
			best.ConfirmReason = fmt.Sprintf("fresh re-test (seed+%d, %d paired procs) passed", confirmSeedOffset, procs)
			sum.Telemetry.ChampionConfirmed = true
			return
		}
		f := false
		best.Confirmed = &f
		best.Valid = false
		switch {
		case err != nil:
			best.ConfirmReason = "confirmation error: " + err.Error()
		case rep.Reason != "":
			best.ConfirmReason = "confirmation failed: " + rep.Reason
		default:
			worst := "UNKNOWN"
			if rep.Aggregate != nil {
				worst = rep.Aggregate.WorstVerdict
			}
			best.ConfirmReason = "confirmation failed: worst verdict " + worst
		}
		if rep.Aggregate != nil {
			g := rep.Aggregate.GainPct
			best.ConfirmGainPct = &g
		}
	}
}

// runProfileCmd runs the optional per-candidate profiler and returns a bounded summary.
func runProfileCmd(ctx context.Context, tmpl []string, source string, caseID int, cacheDir string) string {
	if len(tmpl) == 0 {
		return ""
	}
	args := make([]string, len(tmpl))
	for i, a := range tmpl {
		a = strings.ReplaceAll(a, "{source}", source)
		a = strings.ReplaceAll(a, "{case}", strconv.Itoa(caseID))
		if cacheDir != "" {
			a = strings.ReplaceAll(a, "{cache_dir}", cacheDir)
		}
		args[i] = a
	}
	cctx, cancel := context.WithTimeout(ctx, 300*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cctx, args[0], args[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return ""
	}
	s := strings.TrimSpace(out.String())
	if len(s) > 1200 {
		s = s[:1200] + " ...[truncated]"
	}
	return s
}
