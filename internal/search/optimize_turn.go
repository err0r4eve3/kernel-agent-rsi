package search

import (
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

type loopSnapshot struct {
	iter         int
	parentID     string
	parentSource string
	briefText    string
	rec          ActionRecommendation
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
// It consumes one staging turn when a staged parent is active.
func (r *optimizeRun) buildSnapshotLocked(iter int) loopSnapshot {
	var closed *memory.ClosedIndexReport
	var mixed []memory.MixedEffectHit
	if r.cfg.MemoryStore != nil {
		if c, err := r.cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{ClosedOnly: true}); err == nil {
			closed = &c
		}
		if m, err := r.cfg.MemoryStore.FindMixedEffects(); err == nil {
			mixed = m
		}
	}
	rec := r.bandit.RecommendNext(r.arch, r.cfg.Cases, closed, mixed, r.headroomUs, r.cfg.AvailableFamilies)
	if rec.MixedEpisodeID != "" {
		r.bandit.MarkMixedAttempted(rec.MixedEpisodeID)
	}
	parentID := rec.ParentID
	var parentNode *Candidate
	if staged := r.arch.PopActiveStaged(); staged != nil {
		parentNode = staged
		parentID = staged.ID
	} else if esc := r.lh.SelectEscapeParent(r.arch); esc != nil {
		parentNode = esc
		parentID = esc.ID
	} else {
		parentNode = r.arch.byID[parentID]
		if parentNode == nil {
			parentNode = r.arch.SelectParent(iter)
		}
	}
	parentBytes := r.ctrlRaw
	if parentNode != nil {
		if b, rerr := os.ReadFile(parentNode.SourcePath); rerr == nil {
			parentBytes = b
		}
		parentID = parentNode.ID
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
	bRep, _ := brief.Build(brief.Config{
		MemoryStore:          r.cfg.MemoryStore,
		KBStore:              r.cfg.KBStore,
		Portfolio:            pv,
		Directive:            &brief.Directive{ParentID: parentID, TargetCases: rec.TargetCases, Family: rec.Family, Rationale: rec.Rationale},
		ProfileSummary:       r.lastCandidateEvidence,
		ResourceDiffSummary:  r.lastResourceDiffSummary,
		NumericalDiagSummary: r.lastNumericalDiagSummary,
		HeadroomLines:        r.headroomLines,
		FailureDigests:       append([]string{}, r.failureDigests...),
		Query:                rec.Family + " " + r.cfg.ProfileSummary,
		MaxBytes:             r.cfg.MaxBriefBytes,
		AllowBatch:           r.cfg.BatchSize,
		AllowTuneSpace:       true,
		SkipKB:               true,
		SkipBaselineProfile:  true,
	})
	return loopSnapshot{
		iter:         iter,
		parentID:     parentID,
		parentSource: string(parentBytes),
		briefText:    bRep.Markdown,
		rec:          rec,
	}
}

func (r *optimizeRun) compressDiag(rawTrace string) (string, []int) {
	if r.cfg.Verifier == nil || rawTrace == "" {
		return rawTrace, nil
	}
	if diag, derr := r.cfg.Verifier.ParseCompilerDiag(rawTrace, 8); derr == nil && diag.CompressedDigest != "" {
		var lines []int
		for _, e := range diag.Errors {
			if e.Line > 0 {
				lines = append(lines, e.Line)
			}
		}
		return diag.CompressedDigest, lines
	}
	return rawTrace, nil
}

func (r *optimizeRun) recordFailureDigest(msg string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	// v0.10: keep enough of the diagnostic for the model to act on (was 3 x 200 bytes).
	if len(msg) > 600 {
		msg = msg[:600]
	}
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
	if session == nil {
		return req, nil
	}
	r.mu.Lock()
	in := DeltaInput{
		Iteration:           ts.iter,
		ParentID:            snap.parentID,
		Family:              fam,
		TargetCases:         cases,
		LastOutcome:         r.lastOutcomeLine,
		GuardrailLine:       r.lastGuardrailLine,
		ActiveLessons:       r.lh.ActiveHint(),
		PlanStepInstruction: ts.stepInstr,
		ReplanReason:        ts.replanReason,
		PlanHorizon:         r.cfg.PlanHorizon,
		IsPlanTurn:          ts.plan,
		RepairAttempt:       ts.repair,
		ErrorWindow:         ts.errorWindow,
		DiagnosticTrace:     ts.diagnostic,
	}
	events := r.feedback.snapshot()
	r.mu.Unlock()
	turn := session.Prepare(in, snap.parentSource, events)
	req.Messages = turn.Messages
	return req, turn
}
