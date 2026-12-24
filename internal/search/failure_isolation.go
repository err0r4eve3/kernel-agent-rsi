package search

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const defaultScreenSeed = 20260101 // the funnel's default for Seed 0

// isolateFailure shrinks an edit that computes wrong results to the smallest part that still does,
// and adds that part to the repair diagnostic. It uses only correctness checks, no timing and no LLM.
// Every problem on the way ends it silently: the ordinary diagnostic is already complete.
func (r *optimizeRun) isolateFailure(ctx context.Context, c *candidateEval) {
	budget := r.cfg.DdminMaxTests
	if budget < 3 || c.rep.ErrorStage != "check" || c.rep.T1FailedCase == nil || r.cfg.Adapter == nil ||
		(!c.submitted && c.attempt >= r.cfg.MaxRepairAttempts) || r.repairWallBudgetReached() {
		return
	}
	hunks := patch.SplitHunks(c.snap.parentSource, c.src)
	n := hunks.Len()
	if n < 2 {
		return
	}
	dir := filepath.Join(r.outDir, "isolate-"+c.id)
	if os.MkdirAll(dir, 0o755) != nil {
		return
	}
	start := time.Now()
	_ = r.withDevice(ctx, func(lctx context.Context) error {
		defer func() {
			r.totalEvalMs += time.Since(start).Milliseconds()
		}()
		check := func(keep []int) (checkOutcome, error) {
			if r.repairWallBudgetReached() {
				return checkUnresolved, errWallBudgetReached
			}
			r.sum.Telemetry.IsolationChecks++
			path := unusedPath(filepath.Join(dir, "subset"), r.ext)
			return r.checkSource(lctx, path, hunks.Apply(keep), *c.rep.T1FailedCase)
		}
		all := make([]int, n)
		for i := range all {
			all[i] = i
		}
		// A failure that does not repeat cannot be isolated.
		if got, err := check(all); err != nil || got != checkFailed {
			return nil
		}
		minimal, complete, err := patch.MinimizeFailure(n, budget-2, func(keep []int) (bool, error) {
			got, err := check(keep)
			return got == checkFailed, err
		})
		if err != nil || len(minimal) == n {
			return nil
		}
		rest := slices.DeleteFunc(all, func(i int) bool { return slices.Contains(minimal, i) })
		restResult := ""
		if got, err := check(rest); err == nil && got == checkPassed {
			restResult = fmt.Sprintf(" The other %d change(s) together give correct results: keep them.", len(rest))
		}
		scope := "smallest part"
		if !complete {
			scope = "reduced part"
		}
		r.sum.Telemetry.IsolatedFailures++
		note := fmt.Sprintf("fault isolation: %d of %d changes already give the wrong result.%s The %s that fails:\n%s",
			len(minimal), n, restResult, scope, hunks.Render(minimal, 800))
		c.diagTrace = note + "\n" + c.diagTrace
		r.recordFailureDigest(c.id + " " + note)
		return nil
	})
}

type checkOutcome int

const (
	checkUnresolved checkOutcome = iota // does not lint or compile, or fails for another reason
	checkPassed
	checkFailed
)

// checkSource runs the correctness check of one source: on caseID, or on all cases when the adapter
// checks them in one process. The caller holds the device.
func (r *optimizeRun) checkSource(ctx context.Context, path, src string, caseID int) (checkOutcome, error) {
	if !r.cfg.SkipT0 {
		if rep, err := r.cfg.Verifier.LintKernel(src, verify.PolicyWithArch(r.cfg.LintPolicy, r.cfg.ArchSpec)); err != nil || !rep.Passed {
			return checkUnresolved, err
		}
	}
	if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
		return checkUnresolved, err
	}
	seed := r.cfg.Seed
	if seed == 0 {
		seed = defaultScreenSeed
	}
	var results map[int]adapter.MeasureResult
	var err error
	if r.cfg.Adapter.SupportsMultiCase {
		// One process checks all cases, and a batch check may blame a case that is not at fault.
		results, err = r.cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
			Ctx: ctx, SourcePath: path, Cases: r.cfg.Cases, Mode: "public", Seed: seed,
			DeviceIndex: r.defaultDev, CacheRoot: r.sharedCache,
		})
	} else {
		var res adapter.MeasureResult
		res, err = r.cfg.Adapter.Preflight(adapter.MeasureRequest{
			Ctx: ctx, SourcePath: path, Case: caseID, Mode: "public", Seed: seed + caseID,
			DeviceIndex: r.defaultDev, CacheRoot: r.sharedCache,
		})
		results = map[int]adapter.MeasureResult{caseID: res}
	}
	if err != nil {
		if ctx.Err() != nil || errors.Is(err, adapter.ErrInfra) {
			return checkUnresolved, err
		}
		return checkUnresolved, nil // for example a compile error without structured output
	}
	outcome := checkPassed
	for _, res := range results {
		switch {
		case res.Correct && res.OracleOutPath != "":
			if oa, oerr := funnel.AuditOracleSample(r.cfg.Verifier, res.OracleOutPath, funnel.ScreenConfig{}.OracleConfig); oerr != nil || !oa.Passed {
				outcome = checkUnresolved // the stricter oracle rejects it, so it is not known to be good
			}
		case res.Correct:
		case res.ErrorStage == "" || res.ErrorStage == "check":
			return checkFailed, nil
		default:
			outcome = checkUnresolved
		}
	}
	if len(results) == 0 {
		outcome = checkUnresolved
	}
	return outcome, nil
}
