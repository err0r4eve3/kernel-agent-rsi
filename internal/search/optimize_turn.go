package search

import (
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

type loopSnapshot struct {
	iter         int
	parentID     string
	parentSource string
	briefText    string
	rec          ActionRecommendation
	stagedID     string // set when the parent is a staged candidate
}

// reserveSnapshotLocked builds the snapshot of a turn that will be evaluated, and takes its staging
// turn and its mixed-effect episode out of the pool. Requests that evaluate nothing (planning) use
// buildSnapshotLocked alone.
func (r *optimizeRun) reserveSnapshotLocked(iter int) loopSnapshot {
	snap := r.buildSnapshotLocked(iter)
	if snap.stagedID != "" {
		r.arch.PopActiveStaged()
	}
	r.bandit.MarkMixedAttempted(snap.rec.MixedEpisodeID)
	return snap
}

// releaseSnapshot returns what reserveSnapshotLocked took when the turn ends without an evaluation.
func (r *optimizeRun) releaseSnapshot(snap loopSnapshot) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if snap.stagedID != "" {
		r.arch.ReleaseStaged(snap.stagedID)
	}
	if snap.rec.MixedEpisodeID != "" {
		delete(r.bandit.AttemptedMixed, snap.rec.MixedEpisodeID)
	}
}

// turnSpec names what differs between LLM turns; everything else comes from the snapshot.
type turnSpec struct {
	iter         int
	snap         loopSnapshot
	cases        []int
	family       string
	stepInstr    string
	plan         bool
	replanReason string
	repair       int
	brokenSource string
	errorWindow  string
	diagnostic   string
}

// buildSnapshotLocked picks the next parent and family and freezes what the model will be told.
// It does not change the archive or the bandit.
func (r *optimizeRun) buildSnapshotLocked(iter int) loopSnapshot {
	var mixed []memory.MixedEffectHit
	if r.cfg.MemoryStore != nil {
		if m, err := r.cfg.MemoryStore.FindMixedEffects(); err == nil {
			mixed = m
		}
	}
	recommend := func(closed *memory.ClosedIndexReport) ActionRecommendation {
		return r.bandit.RecommendNext(r.arch, r.cfg.Cases, closed, mixed, r.headroomUs, r.cfg.AvailableFamilies)
	}
	rec := recommend(nil)
	parentID := rec.ParentID
	var parentNode *Candidate
	stagedID := ""
	if staged := r.arch.PeekActiveStaged(); staged != nil {
		parentNode = staged
		stagedID = staged.ID
	} else if esc := r.lh.SelectEscapeParent(r.arch); esc != nil {
		parentNode = esc
	} else {
		parentNode = r.arch.byID[parentID]
		if parentNode == nil {
			parentNode = r.arch.SelectParent(iter)
		}
	}
	parentBytes := r.ctrlRaw
	parentID = "root"
	if parentNode != nil && parentNode.ID != "root" {
		if b, rerr := os.ReadFile(parentNode.SourcePath); rerr == nil {
			parentBytes = b
			parentID = parentNode.ID
		}
	}
	// A family is closed only by failures measured on this parent, so the parent comes first.
	if r.cfg.MemoryStore != nil {
		if closed, err := r.cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{
			ClosedOnly: true, ParentSHA256: hashContent(string(parentBytes)),
		}); err == nil {
			rec = recommend(&closed)
		}
	}
	ps := r.arch.PortfolioSummary(r.baselineUs)
	var pv *brief.PortfolioView
	if ps.PortfolioTotalUs > 0 {
		pv = &brief.PortfolioView{
			BaselineTotalUs:   ps.BaselineTotalUs,
			BestSingleTotalUs: ps.BestSingleTotalUs,
			PortfolioTotalUs:  ps.PortfolioTotalUs,
			PortfolioSpeedup:  ps.PortfolioSpeedup,
			LaggingCases:      ps.LaggingCases,
			PerCaseBestUs:     ps.PerCaseBestUs,
		}
		line := fmt.Sprintf("baseline %.2fus, best single %.2fus, per-case best %.2fus; lagging cases %v", ps.BaselineTotalUs, ps.BestSingleTotalUs, ps.PortfolioTotalUs, ps.LaggingCases)
		if line != r.lastPortfolioLine {
			r.lastPortfolioLine = line
			r.feedback.push(feedbackState, line)
		}
	}
	diagQ := brief.SelectDiagnosticQuestion(brief.QuestionContext{
		PlateauTurns:          r.lh.PlateauTurns(),
		HasRegisterOrOccFloor: strings.Contains(strings.ToLower(r.lastResourceDiffSummary), "spill") || strings.Contains(strings.ToLower(r.lastResourceDiffSummary), "occ:"),
		HasTailRegression:     ps.PortfolioTotalUs > 0 && len(ps.LaggingCases) > 0 && ps.PortfolioSpeedup > 1.0,
		HasAnomalySpeedup:     strings.Contains(r.lastOutcomeLine, "ANOMALY"),
	})
	bRep, _ := brief.Build(brief.Config{
		MemoryStore:          r.cfg.MemoryStore,
		KBStore:              r.cfg.KBStore,
		Portfolio:            pv,
		Directive:            &brief.Directive{ParentID: parentID, TargetCases: rec.TargetCases, Family: rec.Family, Rationale: rec.Rationale},
		ProfileSummary:       r.lastCandidateEvidence,
		ResourceDiffSummary:  r.lastResourceDiffSummary,
		NumericalDiagSummary: r.lastNumericalDiagSummary,
		DiagnosticQuestion:   diagQ,
		HeadroomLines:        r.headroomLines,
		FailureDigests:       append([]string{}, r.failureDigests...),
		Query:                rec.Family + " " + r.cfg.ProfileSummary,
		MaxBytes:             r.cfg.MaxBriefBytes,
		AllowBatch:           r.cfg.BatchSize,
		AllowTuneSpace:       true,
		SkipKB:               true,
		SkipBaselineProfile:  true,
		ToolLoopMode:         r.cfg.UseToolMicroLoop,
	})
	return loopSnapshot{
		iter:         iter,
		parentID:     parentID,
		parentSource: string(parentBytes),
		briefText:    bRep.Markdown,
		rec:          rec,
		stagedID:     stagedID,
	}
}

func (r *optimizeRun) compressDiag(rawTrace string) (string, []int) {
	if r.cfg.Verifier == nil || rawTrace == "" {
		return rawTrace, nil
	}
	// Without a recognized compiler error the digest is only the first lines, which in a Python traceback
	// is the call stack and not the exception.
	if diag, derr := r.cfg.Verifier.ParseCompilerDiag(rawTrace, 8); derr == nil && diag.CompressedDigest != "" && len(diag.Errors) > 0 {
		var lines []int
		for _, e := range diag.Errors {
			if e.Line > 0 {
				lines = append(lines, e.Line)
			}
		}
		return diag.CompressedDigest, lines
	}
	return clipMiddle(rawTrace, 2000), nil
}

func (r *optimizeRun) recordFailureDigest(msg string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	// v0.10: keep enough of the diagnostic for the model to act on (was 3 x 200 bytes).
	msg = clipMiddle(msg, 600)
	r.failureDigests = append([]string{msg}, r.failureDigests...)
	if len(r.failureDigests) > 5 {
		r.failureDigests = r.failureDigests[:5]
	}
	r.feedback.push(feedbackFailure, msg)
}

// buildTurn is the only place that assembles an LLM request. Every orchestrator mode, the
// Planner, and repairs go through it, so none of them can silently drop parent or feedback.
func (r *optimizeRun) buildTurn(session *PrefixSession, ts turnSpec) (ProposalRequest, *PreparedTurn) {
	snap := ts.snap
	cases, fam := ts.cases, ts.family
	if len(cases) == 0 && ts.repair == 0 {
		cases = snap.rec.TargetCases
	}
	if fam == "" {
		fam = snap.rec.Family
	}
	req := ProposalRequest{
		Iteration:           ts.iter,
		RepairAttempt:       ts.repair,
		ParentID:            snap.parentID,
		ParentSource:        snap.parentSource,
		BrokenSource:        ts.brokenSource,
		ErrorWindow:         ts.errorWindow,
		DiagnosticTrace:     ts.diagnostic,
		StaticPrefix:        r.staticPrefix,
		Brief:               snap.briefText,
		MaxSourceBytes:      r.cfg.MaxSourcePromptBytes,
		TargetCases:         cases,
		RecommendedFamily:   fam,
		AllowPatch:          !ts.plan,
		PlanStepInstruction: ts.stepInstr,
	}
	if !ts.plan && ts.repair == 0 {
		req.AllowBatch = r.cfg.BatchSize
		req.AllowTuneSpace = true
	}
	r.mu.Lock()
	lastOutcome := r.lastOutcomeLine
	guardrailLine := r.lastGuardrailLine
	activeLessons := r.lh.ActiveHint()
	events := r.feedback.snapshot()
	r.mu.Unlock()
	req.LastOutcome = lastOutcome
	req.GuardrailLine = guardrailLine
	req.ActiveLessons = activeLessons
	if ts.repair == 0 {
		req.RecentFeedback, _ = renderFeedback(events, 0)
	}
	if session == nil {
		return req, nil
	}
	in := DeltaInput{
		Iteration:           ts.iter,
		ParentID:            snap.parentID,
		Family:              fam,
		TargetCases:         cases,
		LastOutcome:         lastOutcome,
		GuardrailLine:       guardrailLine,
		ActiveLessons:       activeLessons,
		PlanStepInstruction: ts.stepInstr,
		ReplanReason:        ts.replanReason,
		PlanHorizon:         r.cfg.PlanHorizon,
		IsPlanTurn:          ts.plan,
		RepairAttempt:       ts.repair,
		ErrorWindow:         ts.errorWindow,
		DiagnosticTrace:     ts.diagnostic,
		BrokenSource:        ts.brokenSource,
	}
	if ts.repair == 0 && fam == snap.rec.Family {
		in.Rationale = snap.rec.Rationale
	}
	turn := session.Prepare(in, snap.parentSource, events)
	req.Messages = turn.Messages
	return req, turn
}
