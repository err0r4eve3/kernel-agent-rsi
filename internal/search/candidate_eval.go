package search

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// attemptResult says how deterministic evaluation proceeds after one gate.
type attemptResult int

const (
	attemptProceed attemptResult = iota
	attemptRepair
	attemptDone
)

type evalOutcome struct {
	staged  bool
	summary string
	err     error
}

// candidateEval tracks one submitted candidate source through deterministic gates, funnel, and recording.
type candidateEval struct {
	snap       loopSnapshot
	stagingTTL int
	expectRes  string
	tag        string
	fam        string
	outcome    *evalOutcome

	autofixCount int
	prop         ProposalResponse
	diagTrace    string
	brokenSrc    string
	isolated     bool // isolateFailure has spent its checks on this candidate

	id               string
	path             string
	src              string
	evalStart        time.Time
	wallSec          float64
	rep              funnel.ScreenReport
	gainPct          float64
	parentSpeedupPct float64
	parentDeltaPct   float64
	improvedParent   bool
	verdict          string
	caseLats         map[int]float64
	caseVerds        map[int]string
	caseBases        map[int]float64
	featX            int
	featY            int
}

// judgeCandidate runs every deterministic evaluation step: source gates, funnel, verdict, and ledger records.
func (r *optimizeRun) judgeCandidate(ctx context.Context, c *candidateEval) attemptResult {
	for _, gate := range []func(*candidateEval) attemptResult{r.materialize, r.checkEditRules} {
		if res := gate(c); res != attemptProceed {
			return res
		}
	}
	if r.sched == nil {
		if err := r.preflightCandidate(ctx); err != nil {
			c.outcome.err = err
			return attemptDone
		}
	}
	c.evalStart = time.Now()
	if res := r.screenCandidate(ctx, c); res != attemptProceed {
		return res
	}
	if c.rep.StageReached != "T0" {
		r.loadBaselineProfile(ctx, true)
	}
	r.scoreCandidate(ctx, c)
	r.recordCandidate(ctx, c)
	if c.outcome.err != nil {
		return attemptDone
	}
	r.learn(ctx, func(context.Context) { r.maybeDream() })
	res := r.diagnoseFailure(c)
	if res == attemptRepair {
		r.isolateFailure(ctx, c)
	}
	return res
}

func (r *optimizeRun) materialize(c *candidateEval) attemptResult {
	src, autoRepCnt, merr := materializeProposal(c.snap.parentSource, c.brokenSrc, c.prop)
	if autoRepCnt > 0 {
		c.autofixCount += autoRepCnt
		r.mu.Lock()
		r.sum.Telemetry.AutoRepairsApplied += autoRepCnt
		r.mu.Unlock()
	}
	if merr != nil {
		c.diagTrace = merr.Error()
		r.recordFailureDigest(c.diagTrace)
		return attemptRepair
	}
	c.src = src
	return attemptProceed
}

func (r *optimizeRun) sameCode(a, b string) bool {
	return a == b || (!r.cfg.SkipT0 && patch.CanonicalCodeHash(a) == patch.CanonicalCodeHash(b))
}

func (r *optimizeRun) checkEditRules(c *candidateEval) attemptResult {
	if gErr := checkSearchPatchGuard(c.snap.parentSource, c.src, c.prop, r.cfg); gErr != "" {
		r.mu.Lock()
		r.sum.Telemetry.PatchGuardRejects++
		r.mu.Unlock()
		c.brokenSrc = c.src
		c.diagTrace = "patch guard rejected candidate: " + gErr
		r.recordFailureDigest("guard: " + gErr)
		c.outcome.summary = "patch guard reject"
		return attemptRepair
	}
	if r.ext != ".json" && r.ext != ".md" && r.ext != ".txt" {
		if berr := patch.CheckDelimiterBalance(c.src); berr != nil {
			c.brokenSrc = c.src
			c.diagTrace = berr.Error()
			r.recordFailureDigest("syntax: " + c.diagTrace)
			return attemptRepair
		}
	}
	if lvs := patch.ValidateLockedRegions(c.snap.parentSource, c.src, patch.LockPolicy{LockSignatures: r.cfg.LockKernelSignatures}); len(lvs) > 0 {
		r.mu.Lock()
		r.sum.Telemetry.LockRejects++
		r.mu.Unlock()
		c.brokenSrc = c.src
		msgs := make([]string, 0, len(lvs))
		for _, lv := range lvs {
			msgs = append(msgs, lv.Rule+": "+lv.Message)
		}
		c.diagTrace = "locked region violation: " + strings.Join(msgs, "; ")
		r.recordFailureDigest(c.diagTrace)
		c.outcome.summary = "lock reject: " + lvs[0].Rule
		return attemptRepair
	}
	if !r.cfg.SkipT0 && !r.cfg.DisableAntiTrivialGate {
		if tr := CheckTrivialDiff(c.snap.parentSource, c.src); tr.Trivial {
			r.mu.Lock()
			r.sum.Telemetry.TrivialNoopRejects++
			r.mu.Unlock()
			c.diagTrace = fmt.Sprintf("trivial no-op rejected (%s): %s; alter memory access, tiling, control flow, or GPU primitives", tr.Reason, tr.Detail)
			r.recordFailureDigest(c.diagTrace)
			c.outcome.summary = "trivial reject: " + tr.Reason
			if r.cfg.MaxRepairAttempts == 0 {
				return attemptDone
			}
			return attemptRepair
		}
	}
	return attemptProceed
}

// preflightCandidate runs the host and device probes before a candidate is timed.
func (r *optimizeRun) preflightCandidate(ctx context.Context) error {
	if len(r.preflightIDs) > 0 {
		err := retryInfra(ctx, func() error {
			_, err := r.probeReg.Preflight(ctx, r.preflightIDs...)
			return hostGuardFault(err)
		})
		if err != nil {
			return err
		}
	}
	return nil
}
