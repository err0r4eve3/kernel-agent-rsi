package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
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
	bestGainPct float64
	hadValid    bool
	hadDup      bool
	staged      bool
	summary     string
	err         error
}

// candidateEval tracks one submitted candidate source through deterministic gates, funnel, and recording.
type candidateEval struct {
	snap       loopSnapshot
	stepInstr  string
	stagingTTL int
	expectRes  string
	tag        string
	fam        string
	outcome    *evalOutcome

	attempt      int
	autofixCount int
	prop         ProposalResponse
	diagTrace    string
	brokenSrc    string
	errorLines   []int

	sweepOnly        bool
	submitted        bool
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
	for _, gate := range []func(*candidateEval) attemptResult{r.materialize, r.checkEditRules, r.checkNovelty} {
		if res := gate(c); res != attemptProceed {
			return res
		}
	}
	if err := r.writeCandidate(ctx, c); err != nil {
		c.outcome.err = err
		return attemptDone
	}
	tuned, res := r.tuneCandidate(ctx, c)
	if res != attemptProceed {
		return res
	}
	c.evalStart = time.Now()
	if tuned != nil {
		c.rep = *tuned
	} else if res := r.screenCandidate(ctx, c); res != attemptProceed {
		return res
	}
	r.scoreCandidate(ctx, c)
	r.recordCandidate(ctx, c)
	r.maybeDream()
	res = r.diagnoseFailure(c)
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
	c.sweepOnly = c.prop.TuneSpace != nil && len(c.prop.TuneSpace.Params) > 0 && r.sameCode(src, c.snap.parentSource)
	if c.sweepOnly && c.snap.parentID == "root" && isPurePyTorchControl(r.ext, c.snap.parentSource) {
		c.diagTrace = "parent is still pure PyTorch root; parameter sweep has no kernel knobs — emit edits to add a fused @triton.jit kernel first"
		r.recordFailureDigest(c.snap.parentID + ": " + c.diagTrace)
		return attemptRepair
	}
	return attemptProceed
}

func (r *optimizeRun) sameCode(a, b string) bool {
	return a == b || (!r.cfg.SkipT0 && CanonicalCodeHash(a) == CanonicalCodeHash(b))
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
			c.errorLines = parseLineFromErr(berr.Error())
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
	if !c.sweepOnly && !r.cfg.SkipT0 && !r.cfg.DisableAntiTrivialGate {
		if tr := CheckTrivialDiff(c.snap.parentSource, c.src); tr.Trivial {
			r.mu.Lock()
			r.sum.Telemetry.TrivialNoopRejects++
			r.mu.Unlock()
			c.diagTrace = fmt.Sprintf("trivial no-op rejected (%s): %s; alter memory access, tiling, control flow, or GPU primitives", tr.Reason, tr.Detail)
			r.recordFailureDigest(c.diagTrace)
			c.outcome.summary = "trivial reject: " + tr.Reason
			if c.attempt == 0 && r.cfg.MaxRepairAttempts == 0 {
				return attemptDone
			}
			return attemptRepair
		}
	}
	return attemptProceed
}

func (r *optimizeRun) checkNovelty(c *candidateEval) attemptResult {
	if c.submitted {
		return attemptProceed
	}
	if c.sweepOnly {
		return r.checkSweepNovelty(c)
	}
	canonHash := CanonicalCodeHash(c.src)
	r.mu.Lock()
	dup := r.arch.Seen(c.src) || (!r.cfg.SkipT0 && r.seenCanonical[canonHash])
	r.mu.Unlock()
	if dup {
		r.sum.Duplicates++
		c.outcome.hadDup = true
		if c.attempt == 0 {
			c.outcome.summary = "duplicate source skipped"
			r.recordFailureDigest(c.tag + " (" + c.fam + "): duplicate of an already evaluated source, skipped; propose a different change")
			return attemptDone
		}
		c.diagTrace = "repair produced an unchanged or already-seen source; emit a distinct edit that changes generated code"
		r.recordFailureDigest(c.diagTrace)
		return attemptRepair
	}
	r.mu.Lock()
	r.seenCanonical[canonHash] = true
	r.mu.Unlock()

	if r.arch.Strategy == StrategyEvo && !r.cfg.SkipT0 {
		r.mu.Lock()
		novel, maxSim, _ := r.noveltyGate.Check(c.src, r.noveltyArchive)
		if novel {
			r.noveltyArchive = append(r.noveltyArchive, c.src)
		}
		r.mu.Unlock()
		if !novel {
			r.sum.Duplicates++
			c.diagTrace = fmt.Sprintf("novelty gate rejected candidate (jaccard similarity=%.2f)", maxSim)
			r.recordFailureDigest(c.diagTrace)
			c.outcome.summary = "novelty reject"
			return attemptRepair
		}
	}
	return attemptProceed
}

func (r *optimizeRun) checkSweepNovelty(c *candidateEval) attemptResult {
	space, _ := json.Marshal(c.prop.TuneSpace)
	key := hashContent(c.src) + string(space)
	if r.seenSweeps[key] {
		r.sum.Duplicates++
		c.outcome.hadDup = true
		c.outcome.summary = "duplicate sweep skipped"
		r.recordFailureDigest(c.tag + " (" + c.fam + "): this parameter sweep already ran on this parent; change the parameters or their values")
		return attemptDone
	}
	r.seenSweeps[key] = true
	return attemptProceed
}

func (r *optimizeRun) writeCandidate(ctx context.Context, c *candidateEval) error {
	if len(r.preflightIDs) > 0 {
		err := retryInfra(ctx, func() error {
			_, err := r.probeReg.Preflight(ctx, r.preflightIDs...)
			return hostGuardFault(err)
		})
		if err != nil {
			return err
		}
	}
	if c.submitted {
		return nil
	}
	c.id = fmt.Sprintf("%s-r%d", c.tag, c.attempt)
	c.path = unusedPath(filepath.Join(r.outDir, c.id), r.ext)
	return os.WriteFile(c.path, []byte(c.src), 0o644)
}
