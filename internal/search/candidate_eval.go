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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// attemptResult says how the bounded repair loop continues after one step.
type attemptResult int

const (
	attemptProceed attemptResult = iota // go on with the next step of this attempt
	attemptRepair                       // give up this source and ask for a repair
	attemptDone                         // stop working on this proposal
)

type evalOutcome struct {
	bestGainPct float64
	hadValid    bool
	hadDup      bool
	staged      bool
	summary     string
	err         error
}

// evalRequest is one proposal plus the plan context it must be judged in.
type evalRequest struct {
	snap       loopSnapshot
	prop       ProposalResponse
	stepInstr  string
	stagingTTL int
	expectRes  string
}

// candidateEval tracks one proposal through its repair attempts.
type candidateEval struct {
	snap       loopSnapshot
	stepInstr  string
	stagingTTL int
	expectRes  string
	tag        string // candidate ID without the repair suffix
	fam        string
	outcome    *evalOutcome

	// Carried from a failed attempt into the next repair request.
	attempt      int
	autofixCount int
	prop         ProposalResponse
	diagTrace    string
	brokenSrc    string
	errorLines   []int

	// Result of the current attempt.
	sweepOnly        bool // the proposal only sweeps parameters of the unchanged parent
	submitted        bool // id and path come from a campaign submission, whose stored copy is evaluated in place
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

// evalProposal evaluates a proposal (or each item of its batch) with bounded repairs.
func (r *optimizeRun) evalProposal(ctx context.Context, req evalRequest) evalOutcome {
	var outcome evalOutcome
	items := []ProposalResponse{req.prop}
	if len(req.prop.Batch) > 0 {
		items = req.prop.Batch
	}
	for bIdx, item := range items {
		c := &candidateEval{
			snap:         req.snap,
			stepInstr:    req.stepInstr,
			stagingTTL:   req.stagingTTL,
			expectRes:    req.expectRes,
			tag:          fmt.Sprintf("%sit%02d", r.idPrefix, req.snap.iter),
			fam:          item.Family,
			outcome:      &outcome,
			autofixCount: item.AutofixCount,
			prop:         item,
		}
		if len(req.prop.Batch) > 0 {
			c.tag = fmt.Sprintf("%sit%02d-b%d", r.idPrefix, req.snap.iter, bIdx)
		}
		if c.fam == "" {
			c.fam = req.snap.rec.Family
		}
		for ; c.attempt <= r.cfg.MaxRepairAttempts; c.attempt++ {
			if c.attempt > 0 && r.repairWallBudgetReached() {
				outcome.err = errWallBudgetReached
				return outcome
			}
			res := r.runAttempt(ctx, c)
			if outcome.err == nil {
				outcome.err = ctx.Err()
			}
			if outcome.err != nil {
				return outcome
			}
			if res == attemptDone {
				break
			}
		}
	}
	return outcome
}

// runAttempt takes one candidate source from proposal to recorded verdict.
func (r *optimizeRun) runAttempt(ctx context.Context, c *candidateEval) attemptResult {
	if c.attempt > 0 && !r.requestRepair(ctx, c) {
		return attemptDone
	}
	return r.judgeCandidate(ctx, c)
}

// judgeCandidate runs every step that needs no model: the source gates, the funnel, the verdict, and
// the records. attemptRepair means that c.diagTrace says what to fix.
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
	if err := r.tryCrossover(ctx, c); err != nil {
		c.outcome.err = err
		return attemptDone
	}
	r.maybeDream()
	res = r.diagnoseFailure(c)
	if res == attemptRepair {
		r.isolateFailure(ctx, c)
	}
	return res
}

// requestRepair asks the proposer to fix the previous attempt; false means the call failed.
func (r *optimizeRun) requestRepair(ctx context.Context, c *candidateEval) bool {
	if c.brokenSrc != "" {
		targetWarp := 0
		if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.WarpSize != nil {
			targetWarp = int(*r.cfg.ArchSpec.WarpSize)
		} else if r.cfg.LintPolicy != nil && r.cfg.LintPolicy.TargetWarpSize != nil {
			targetWarp = int(*r.cfg.LintPolicy.TargetWarpSize)
		}
		af := patch.AutoFix(c.brokenSrc, patch.AutofixOptions{
			FilePath:       "candidate" + r.ext,
			Diagnostic:     c.diagTrace,
			TargetWarpSize: targetWarp,
		})
		if af.Changed && af.Source != c.brokenSrc &&
			tools.CheckProtectedDiff(c.snap.parentSource, af.Source, r.cfg.ProtectedPatterns) == "" &&
			len(patch.ValidateLockedRegions(c.snap.parentSource, af.Source, patch.LockPolicy{LockSignatures: r.cfg.LockKernelSignatures})) == 0 {
			r.sum.RepairTries++
			r.mu.Lock()
			r.sum.Telemetry.AutoRepairsApplied += len(af.Actions)
			r.mu.Unlock()
			c.autofixCount += len(af.Actions)
			c.prop = ProposalResponse{
				CandidateSource: af.Source,
				Family:          c.fam,
				Hypothesis:      c.prop.Hypothesis,
				EvidenceRefs:    c.prop.EvidenceRefs,
				TargetCases:     c.prop.TargetCases,
				AutofixCount:    c.autofixCount,
				precheckedDraft: true,
			}
			return true
		}
	}
	if r.cfg.Proposer == nil {
		return false
	}
	r.sum.RepairTries++
	errWin := patch.ExtractErrorWindow(c.brokenSrc, c.errorLines, 8)
	rReq, rTurn := r.buildTurn(r.execSession, turnSpec{
		iter:         c.snap.iter,
		snap:         c.snap,
		cases:        c.prop.TargetCases,
		family:       c.fam,
		stepInstr:    c.stepInstr,
		repair:       c.attempt,
		brokenSource: c.brokenSrc,
		errorWindow:  errWin,
		diagnostic:   c.diagTrace,
	})
	repaired, rerr := r.cfg.Proposer.Propose(ctx, rReq)
	r.recordLLMCallCounts(repaired, rerr, false)
	r.recordPromptTokens(repaired)
	if rerr != nil {
		r.mu.Lock()
		if isParseFailureError(rerr) {
			r.sum.Telemetry.ParseFailures++
		}
		r.mu.Unlock()
		c.outcome.err = r.noteLLMResult(ctx, rerr)
		r.recordFailureDigest("repair proposer error: " + rerr.Error())
		c.outcome.summary = "repair error"
		return false
	}
	r.llmFailures = 0
	if r.execSession != nil {
		r.execSession.CommitPrepared(rTurn, CompactAssistantJSON(repaired))
	}
	c.autofixCount += repaired.AutofixCount
	c.prop = repaired
	return true
}

// materialize applies the proposed edits to the parent.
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

// sameCode compares two sources. Real kernels are compared without comments; with SkipT0 the
// comments count, because synthetic adapters are configured through them.
func (r *optimizeRun) sameCode(a, b string) bool {
	return a == b || (!r.cfg.SkipT0 && CanonicalCodeHash(a) == CanonicalCodeHash(b))
}

// checkEditRules rejects sources that break an edit policy, before any compile or GPU time.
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
	// Deterministic evolve-block / locked-region / entry-signature guard (0 ms, pre-compile).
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
	// Deterministic anti-trivial diff gate (comment/whitespace/rename no-op). A pure sweep leaves the
	// source unchanged on purpose.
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

// checkNovelty skips sources that were already evaluated or are near copies of one.
func (r *optimizeRun) checkNovelty(c *candidateEval) attemptResult {
	if c.submitted { // evalScore has asked the ledger, which knows the results that count
		return attemptProceed
	}
	if c.sweepOnly {
		return r.checkSweepNovelty(c)
	}
	// Check duplicate sources on BOTH initial and repair turns.
	// Use comment-stripping CanonicalCodeHash when T0 lint is active (real kernel mode);
	// when SkipT0 is set, fall back to exact arch.Seen so comment-configured synthetic adapters still work.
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

// checkSweepNovelty skips a parameter sweep that already ran on the same parent.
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
