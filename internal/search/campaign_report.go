package search

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type CampaignReport struct {
	Campaign    string              `json:"campaign"`
	State       string              `json:"state"` // active until the re-test is done, then closed
	Conclusion  string              `json:"conclusion"`
	Champion    *ConfirmOutcome     `json:"champion,omitempty"`
	LastConfirm *ConfirmOutcome     `json:"last_confirm,omitempty"`
	Pending     []string            `json:"pending,omitempty"`
	Counts      map[string]int      `json:"submissions_by_purpose_and_verdict,omitempty"`
	Efficiency  *CampaignEfficiency `json:"efficiency,omitempty"`
	Budget      CampaignBudget      `json:"budget"`
	NextStep    string              `json:"next_step,omitempty"`
	// SameTaskKBCards are knowledge cards about this very operator that the agent could read.
	SameTaskKBCards   []string                `json:"same_task_kb_cards,omitempty"`
	KBHoldoutSameTask bool                    `json:"kb_holdout_same_task,omitempty"`
	Autonomy          *AutonomousCloseReceipt `json:"autonomy,omitempty"`
}

// Finish re-tests the best candidate and closes the campaign. It is safe to call it any number of times.
func (s *CampaignService) Finish(ctx context.Context, a tools.CampaignFinishArgs) (any, error) {
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	c, err := o.DB.GetCampaign(ctx, o.ID)
	if err != nil {
		return nil, err
	}
	if c.State != "active" {
		if err := s.resumeLearning(ctx, o); err != nil {
			return nil, err
		}
		rep, rerr := o.report(ctx, c)
		if rerr != nil {
			return rep, rerr
		}
		isAbandonedOrEmpty := c.CloseReason != nil && (strings.HasPrefix(*c.CloseReason, "abandoned") || *c.CloseReason == "empty_no_submissions")
		if !isAbandonedOrEmpty {
			if cached, ok := loadCachedAutonomousClose(o.Dir); ok {
				rep.Autonomy = cached
			} else if autoRec, aerr := s.SettleAutonomousClose(ctx, o.ID); aerr == nil {
				rep.Autonomy = &autoRec
			} else {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "autonomy:settle_reread_failed", aerr)
			}
		}
		return rep, nil
	}
	if err := stopCampaignBeforeFinish(ctx, o, a.Abandon, a.Stop); err != nil {
		return nil, err
	}
	if a.Abandon {
		abandonReason := "abandoned without a re-test"
		if serr := o.VerifySealed(ctx); serr != nil {
			abandonReason = "abandoned without a re-test (seal_tampered)"
			recordEngineRSIFailure(ctx, o.DB, o.ID, "seal:tampered_on_abandon", serr)
		}
		return s.close(ctx, o, abandonReason)
	}
	if err := o.VerifySealed(ctx); err != nil {
		return nil, fmt.Errorf("the campaign cannot be confirmed, because its judge changed: %w; restore the files, or pass abandon=true", err)
	}
	deadline := time.Now().Add(s.wait(a.WaitSeconds))
	autoPromoteTried := false
	autoSynthTried := false
	for tried := ""; ; {
		confirm, waiting, err := o.awaitConfirm(ctx, time.Until(deadline))
		if err != nil {
			return nil, err
		}
		if len(waiting) > 0 {
			out, err := o.report(ctx, c)
			out.Pending = waiting
			if confirm {
				out.NextStep = "The re-test is running. Call campaign_finish again."
			} else {
				out.NextStep = "Submissions are still being evaluated. Call campaign_finish again, or pass stop=true to cancel them."
			}
			return out, err
		}
		if !autoPromoteTried {
			autoPromoteTried = true
			if s.tryPreFinishBestQuickPromote(ctx, o, a.WaitSeconds != nil, time.Until(deadline)) {
				continue
			}
		}
		if !autoSynthTried {
			autoSynthTried = true
			if s.tryPreFinishAutoSynthesize(ctx, o, a.WaitSeconds != nil, time.Until(deadline)) {
				continue
			}
		}
		target, err := s.confirmTarget(ctx, o)
		if err != nil {
			return nil, err
		}
		if target == nil || target.Confirmed != nil {
			closeReason := "finished"
			subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
			if err != nil {
				return nil, err
			}
			if len(subs) == 0 {
				closeReason = "empty_no_submissions"
				o.DB.NoteFriction(ctx, store.Friction{
					CampaignID: o.ID,
					Source:     store.FrictionEngine,
					Kind:       "wasted-effort",
					Signature:  "campaign:empty_no_submissions",
					Tool:       "campaign_finish",
					Text:       "Campaign closed with zero candidate submissions.",
				})
			}
			return s.close(ctx, o, closeReason)
		}
		if target.ID == tried {
			return nil, fmt.Errorf("the re-test of %s ended without a verdict%s; call campaign_finish again to repeat it", tried, o.lastConfirmReason(ctx))
		}
		tried = target.ID
		parentSHA := target.SourceHash
		if parentSHA == "" && target.SourcePath != "" {
			if tb, rerr := os.ReadFile(target.SourcePath); rerr == nil {
				parentSHA = hashContent(string(tb))
			}
		}
		sub, _, err := o.Submit(ctx, campaign.SubmitRequest{
			Path: target.SourcePath, Purpose: store.PurposeConfirm,
			ParentID: target.ID, ParentSHA: parentSHA,
			Family: target.Family, ExemptReason: "confirm_retest",
		})
		if err != nil {
			return nil, err
		}
		if sub, err = o.Wait(ctx, sub.ID, time.Until(deadline)); err != nil {
			return nil, err
		}
		if sub.State == store.SubmissionInfra || sub.State == store.SubmissionVoid {
			out, err := o.report(ctx, c)
			out.Conclusion = "The re-test could not run: " + sub.Reason
			out.NextStep = "Fix the environment and call campaign_finish again."
			return out, err
		}
	}
}

// awaitConfirm waits for open submissions. confirm says that the re-test is among them.
func (o *openCampaign) awaitConfirm(ctx context.Context, wait time.Duration) (confirm bool, waiting []string, err error) {
	if err := o.Pump(ctx); err != nil {
		return false, nil, err
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false, nil, err
	}
	deadline := time.Now().Add(wait)
	for _, sub := range subs {
		if sub.Terminal() {
			continue
		}
		if sub, err = o.Wait(ctx, sub.ID, time.Until(deadline)); err != nil {
			return false, nil, err
		}
		if !sub.Terminal() {
			waiting = append(waiting, sub.ID)
			confirm = confirm || sub.Purpose == store.PurposeConfirm
		}
	}
	return confirm, waiting, nil
}

// lastConfirmReason tells why the newest re-test gave no verdict.
func (o *openCampaign) lastConfirmReason(ctx context.Context) string {
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return ""
	}
	for _, sub := range slices.Backward(subs) {
		if sub.Purpose == store.PurposeConfirm {
			return fmt.Sprintf(" (%s %s: %s)", sub.ID, sub.State, clipMiddle(nonEmpty(sub.Reason, sub.ResultJSON), 600))
		}
	}
	return ""
}

func (s *CampaignService) confirmTarget(ctx context.Context, o *openCampaign) (*Candidate, error) {
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return nil, err
	}
	defer closeAll()
	target, _ := r.arch.confirmTarget()
	return target, nil
}

func (s *CampaignService) close(ctx context.Context, o *openCampaign, reason string) (any, error) {
	settleCtx := context.WithoutCancel(ctx)
	o.observeAll(settleCtx) // an agent may never have read some results
	subs, err := o.DB.ListSubmissions(settleCtx, o.ID, store.SubmissionDone)
	if err != nil {
		return nil, err
	}
	for _, sub := range subs {
		s.settleSubmissionAttribution(settleCtx, o, sub)
	}
	if _, err := o.DB.CloseStaleSchedulerJobs(settleCtx, o.ID, "campaign closed: "+reason); err != nil {
		recordEngineRSIFailure(settleCtx, o.DB, o.ID, "scheduler:close_stale_failed", err)
	}
	rep, err := o.rawReport(settleCtx, store.Campaign{State: "closed", CloseReason: &reason})
	if err != nil {
		return nil, err
	}
	claimGateOK, claimExtras, err := s.recordCloseReviews(settleCtx, o, rep, reason)
	if err != nil {
		return nil, err
	}
	if err := o.applyClaimReview(settleCtx, &rep, true); err != nil {
		return nil, err
	}
	if rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED" && !claimGateOK {
		rep.Champion.Verdict = "NOT_SUPPORTED"
		rep.Conclusion = fmt.Sprintf("%s passed its re-test, but the closing review did not confirm the claim.", rep.Champion.Champion)
	}
	var champion *string
	if rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED" {
		champion = &rep.Champion.Champion
	}
	// Freeze closing wall time before writing report.json using the exact same lock-wait
	// union accounting as GetCampaignUsage so the sealed report.json and subsequent DB reads match 1-for-1.
	closedAt := time.Now().UTC().Format(time.RFC3339Nano)
	if frozenPre, berr := o.budgetAt(settleCtx, closedAt); berr == nil {
		rep.Budget = frozenPre
	} else if startTime, perr := time.Parse(time.RFC3339Nano, o.contract.StartedAt); perr == nil {
		if endTime, eerr := time.Parse(time.RFC3339Nano, closedAt); eerr == nil {
			rep.Budget.WallSecondsUsed = max(int64(0), endTime.Sub(startTime).Milliseconds()/1000)
			if rep.Budget.MaxWallSeconds != nil && rep.Budget.WallSecondsUsed >= *rep.Budget.MaxWallSeconds {
				rep.Budget.Exhausted = true
			}
		}
	}
	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return nil, err
	}
	repPath := filepath.Join(o.Dir, "report.json")
	if err := proc.WriteFileAtomic(repPath, append(b, '\n'), 0o644); err != nil {
		return nil, err
	}
	sealExtras := []string{repPath}
	if _, serr := os.Stat(filepath.Join(o.Dir, "workloads.json")); serr == nil {
		sealExtras = append(sealExtras, filepath.Join(o.Dir, "workloads.json"))
	}
	sealExtras = append(sealExtras, claimExtras...)
	if matches, _ := filepath.Glob(filepath.Join(o.Dir, "eval", "*", "paired.json")); len(matches) > 0 {
		sealExtras = append(sealExtras, matches...)
	}
	// Seal closing report and evidence BEFORE marking campaign closed or staging Dream,
	// so any seal error leaves campaigns.state='active' and champion_node_id=NULL.
	if err := o.SealFiles(settleCtx, sealExtras...); err != nil {
		return nil, fmt.Errorf("seal closing report: %w", err)
	}
	if err := o.DB.UpdateCampaignProgress(settleCtx, o.ID, champion, 0, "closed", &reason, closedAt); err != nil {
		return nil, err
	}
	if frozenBudget, berr := o.budget(settleCtx); berr != nil {
		return nil, berr
	} else {
		rep.Budget = frozenBudget
	}
	s.learnFromClosed(settleCtx, o, champion != nil)
	_ = os.RemoveAll(filepath.Join(o.Dir, "eval", "shared-caches"))
	if !strings.HasPrefix(reason, "abandoned") && reason != "empty_no_submissions" {
		if autoRec, aerr := s.SettleAutonomousClose(settleCtx, o.ID); aerr == nil {
			rep.Autonomy = &autoRec
		} else {
			recordEngineRSIFailure(settleCtx, o.DB, o.ID, "autonomy:settle_close_failed", aerr)
		}
	}
	return rep, nil
}

func filterVisibleExperienceRefs(rendered string, refs []string) []string {
	if len(refs) == 0 {
		return nil
	}
	out := make([]string, 0, len(refs))
	for _, ref := range refs {
		if strings.HasPrefix(ref, "exp:") {
			idx := strings.Index(rendered, "[EXPERIENCE "+ref+"]")
			if idx < 0 {
				continue
			}
			rest := rendered[idx:]
			if strings.Contains(rest, "...[") {
				nl := strings.IndexByte(rest, '\n')
				clip := strings.Index(rest, "...[")
				if nl < 0 || clip < nl {
					continue
				}
			}
		}
		out = append(out, ref)
	}
	return out
}

func frozenConfirmExpectations(o *openCampaign) (expectedCases []int, weights map[int]float64, plannedPairs int) {
	var spec CampaignSpec
	if o != nil && strings.TrimSpace(o.contract.ConfigJSON) != "" {
		_ = json.Unmarshal([]byte(o.contract.ConfigJSON), &spec)
	}
	opt := spec.Optimize
	if o != nil {
		if len(opt.Cases) == 0 {
			opt.Cases = o.spec.Optimize.Cases
		}
		if len(opt.CaseWeights) == 0 {
			opt.CaseWeights = o.spec.Optimize.CaseWeights
		}
		if opt.PairedProcs <= 0 {
			opt.PairedProcs = o.spec.Optimize.PairedProcs
		}
	}
	seen := make(map[int]bool, len(opt.Cases))
	for _, cid := range opt.Cases {
		if !seen[cid] {
			seen[cid] = true
			expectedCases = append(expectedCases, cid)
		}
	}
	if len(expectedCases) == 0 && o != nil && o.Dir != "" {
		if wb, err := os.ReadFile(filepath.Join(o.Dir, "workloads.json")); err == nil {
			var wl adapter.WorkloadReport
			if json.Unmarshal(wb, &wl) == nil {
				for _, wc := range wl.Cases {
					if !seen[wc.Case] {
						seen[wc.Case] = true
						expectedCases = append(expectedCases, wc.Case)
					}
				}
			}
		}
	}
	slices.Sort(expectedCases)
	weights = opt.CaseWeights
	return expectedCases, weights, confirmPairs(opt.PairedProcs)
}

// checkConfirmEvidence compares the raw samples of a champion with what its re-test was decided on, and judges
// them again. It returns the pairs per case. A *funnel.RetestMismatch refutes the claim.
func checkConfirmEvidence(champ *ConfirmOutcome, baselineSHA, pairedPath string, plannedPairs int) (int, error) {
	ev := champ.Evidence
	if ev == nil {
		return 0, &funnel.RetestMismatch{Reason: "the re-test recorded no evidence digest"}
	}
	raw, err := os.ReadFile(pairedPath)
	if err != nil {
		return 0, &funnel.RetestMismatch{Reason: err.Error()}
	}
	switch {
	case ev.ControlSHA256 != baselineSHA:
		return 0, &funnel.RetestMismatch{Reason: fmt.Sprintf("the re-test measured baseline %.12s, not %.12s", ev.ControlSHA256, baselineSHA)}
	case ev.CandidateSHA256 != champ.SourceSHA:
		return 0, &funnel.RetestMismatch{Reason: fmt.Sprintf("the re-test measured source %.12s, not the champion's %.12s", ev.CandidateSHA256, champ.SourceSHA)}
	case ev.PlannedPairs < plannedPairs:
		return 0, &funnel.RetestMismatch{Reason: fmt.Sprintf("the re-test planned %d pairs, the campaign requires %d", ev.PlannedPairs, plannedPairs)}
	}
	vc, err := verify.NewClient("")
	if err != nil {
		return 0, err
	}
	defer vc.Close()
	return ev.Verify(vc, raw)
}

func buildClaimArtifactsWithPlan(pairedPath, outDir string, expectedCases []int, weights map[int]float64, minReplicates int) (refPath, subPath string, proto store.Protocol, cells []store.ProtocolCell, err error) {
	if minReplicates < 3 {
		minReplicates = 3
	}
	raw, err := os.ReadFile(pairedPath)
	if err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	var doc struct {
		Rows []struct {
			Case    int         `json:"case"`
			PairsUs [][]float64 `json:"pairs_us"`
		} `json:"rows"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	if len(doc.Rows) == 0 {
		return "", "", store.Protocol{}, nil, errors.New("paired.json has no rows")
	}
	expectedSet := make(map[int]bool, len(expectedCases))
	for _, cid := range expectedCases {
		expectedSet[cid] = true
	}
	refArt := campaign.ArtifactMeasurement{Cells: map[string][]float64{}}
	subArt := campaign.ArtifactMeasurement{Cells: map[string][]float64{}}
	seenCases := make(map[int]bool, len(doc.Rows))
	caseOrder := make([]int, 0, len(doc.Rows))
	for _, row := range doc.Rows {
		if seenCases[row.Case] {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json contains duplicate case %d", row.Case)
		}
		seenCases[row.Case] = true
		if len(expectedSet) > 0 && !expectedSet[row.Case] {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json contains unexpected case %d", row.Case)
		}
		if len(row.PairsUs) == 0 {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d has no pairs_us samples", row.Case)
		}
		refs := make([]float64, 0, len(row.PairsUs))
		subs := make([]float64, 0, len(row.PairsUs))
		for i, pair := range row.PairsUs {
			if len(pair) != 2 {
				return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d pair %d must have exactly 2 values", row.Case, i)
			}
			if math.IsNaN(pair[0]) || math.IsInf(pair[0], 0) || pair[0] <= 0 ||
				math.IsNaN(pair[1]) || math.IsInf(pair[1], 0) || pair[1] <= 0 {
				return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d pair %d contains invalid latency %v", row.Case, i, pair)
			}
			refs = append(refs, pair[0])
			subs = append(subs, pair[1])
		}
		if len(refs) < minReplicates {
			return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json case %d has %d replicates (< required %d)", row.Case, len(refs), minReplicates)
		}
		key := strconv.Itoa(row.Case)
		refArt.Cells[key] = refs
		subArt.Cells[key] = subs
		caseOrder = append(caseOrder, row.Case)
	}
	if len(expectedCases) > 0 {
		for _, cid := range expectedCases {
			if !seenCases[cid] {
				return "", "", store.Protocol{}, nil, fmt.Errorf("paired.json missing required case %d", cid)
			}
		}
		caseOrder = expectedCases
	} else {
		slices.Sort(caseOrder)
	}
	for _, cid := range caseOrder {
		w := funnel.CaseWeight(weights, cid)
		cells = append(cells, store.ProtocolCell{CellIndex: cid, Label: fmt.Sprintf("case-%d", cid), Weight: w})
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	refPath = filepath.Join(outDir, "claim_reference.json")
	subPath = filepath.Join(outDir, "claim_subject.json")
	rb, err := json.MarshalIndent(refArt, "", "  ")
	if err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	sb, err := json.MarshalIndent(subArt, "", "  ")
	if err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	if err := proc.WriteFileAtomic(refPath, append(rb, '\n'), 0o644); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	if err := proc.WriteFileAtomic(subPath, append(sb, '\n'), 0o644); err != nil {
		return "", "", store.Protocol{}, nil, err
	}
	proto = store.Protocol{
		Direction:     "minimize",
		MinReplicates: minReplicates,
		MinWinPct:     0.01,
		NoiseFloorPct: 0.0,
	}
	return refPath, subPath, proto, cells, nil
}

func (s *CampaignService) recordCloseReviews(ctx context.Context, o *openCampaign, rep CampaignReport, closeReason string) (bool, []string, error) {
	if o == nil || o.DB == nil {
		return false, nil, errors.New("cannot record close reviews: ledger database is nil")
	}
	remBudget := 0
	if rep.Budget.MaxSubmissions != nil {
		remBudget = int(max(0, *rep.Budget.MaxSubmissions-rep.Budget.SubmissionsUsed))
	}
	termClass := "Plateau"
	switch {
	case strings.HasPrefix(closeReason, "abandoned") || closeReason == "empty_no_submissions":
		termClass = string(campaign.CloseMaxRounds)
	case rep.Champion != nil && rep.Champion.Verdict == "CONFIRMED":
		termClass = string(campaign.CloseTargetMet)
	case rep.Budget.Exhausted || (rep.Budget.MaxSubmissions != nil && remBudget == 0):
		termClass = "BudgetExhausted"
	}
	if _, err := campaign.ReviewStop(ctx, o.DB, campaign.StopReviewRequest{
		CampaignID:       o.ID,
		TargetID:         o.ID,
		TerminationClass: termClass,
		BudgetRemaining:  remBudget,
	}); err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "review:stop_failed", err)
		return false, nil, fmt.Errorf("record stop review: %w", err)
	}
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
		return true, nil, nil
	}
	insertReject := func(finding, tracedTo string) error {
		fb, _ := json.Marshal([]campaign.Finding{{Severity: "CRITICAL", Finding: finding, TracedTo: tracedTo}})
		if _, err := o.DB.InsertReview(ctx, store.Review{
			CampaignID:   o.ID,
			Kind:         "claim",
			Reviewer:     store.ReviewerCloseGate,
			TargetID:     rep.Champion.Champion,
			Verdict:      "NOT_SUPPORTED",
			Passed:       false,
			FindingsJSON: string(fb),
		}); err != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "review:claim_insert_failed", err)
			return fmt.Errorf("persist close-gate rejection: %w", err)
		}
		return nil
	}
	if sealErr := o.VerifySealed(ctx); sealErr != nil {
		if err := insertReject("seal check failed: "+sealErr.Error(), "close_claim_gate"); err != nil {
			return false, nil, err
		}
		return false, nil, nil
	}
	confirmDir := filepath.Join(o.Dir, "eval", "confirm-"+rep.Champion.Champion)
	pairedPath := filepath.Join(confirmDir, "paired.json")
	expectedCases, weights, plannedPairs := frozenConfirmExpectations(o)
	minReplicates, everr := checkConfirmEvidence(rep.Champion, o.contract.BaselineSHA256, pairedPath, plannedPairs)
	if bad := (*funnel.RetestMismatch)(nil); errors.As(everr, &bad) {
		return false, nil, insertReject("the raw samples do not support the re-test: "+bad.Reason, pairedPath)
	} else if everr != nil {
		return false, nil, fmt.Errorf("check the re-test evidence: %w", everr)
	}
	refArtPath, subArtPath, proto, cells, berr := buildClaimArtifactsWithPlan(pairedPath, confirmDir, expectedCases, weights, minReplicates)
	if berr != nil {
		if err := insertReject("confirm raw artifact missing or invalid: "+berr.Error(), pairedPath); err != nil {
			return false, nil, err
		}
		return false, nil, nil
	}
	extraFiles := []string{refArtPath, subArtPath}
	if err := o.SealFiles(ctx, append([]string{pairedPath}, extraFiles...)...); err != nil {
		if ierr := insertReject("seal claim artifacts failed: "+err.Error(), "close_claim_gate"); ierr != nil {
			return false, nil, ierr
		}
		return false, nil, nil
	}
	res, err := campaign.ReviewClaim(ctx, o.DB, campaign.ClaimReviewRequest{
		CampaignID:        o.ID,
		Reviewer:          store.ReviewerCloseGate,
		TargetID:          rep.Champion.Champion,
		Claim:             rep.Conclusion,
		ClaimedDeltaPct:   rep.Champion.GainPct,
		ClaimTolerancePct: 0.5,
		SubjectArtifact:   subArtPath,
		ReferenceArtifact: refArtPath,
		SealRoot:          "/",
		Protocol:          proto,
		Cells:             cells,
		UseMedian:         true,
		ObjectiveMode:     objectiveName(cmp.Or(strings.TrimSpace(o.spec.Optimize.ObjectiveMode), "geomean")), // as in campaignRunConfig
	})
	if err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "review:claim_failed", err)
		return false, extraFiles, fmt.Errorf("record claim review: %w", err)
	}
	if res.ReviewID <= 0 || !res.Passed || res.Verdict != "CONFIRMED" {
		return false, extraFiles, nil
	}
	return true, extraFiles, nil
}

// rawReport builds the campaign result from the ledger without applying close-gate claim withdrawal.
func (o *openCampaign) rawReport(ctx context.Context, c store.Campaign) (CampaignReport, error) {
	out := CampaignReport{Campaign: o.ID, State: c.State, Counts: make(map[string]int), Conclusion: "No verified improvement over the baseline."}
	var err error
	if out.Budget, err = o.budget(ctx); err != nil {
		return out, err
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return out, err
	}
	out.Efficiency = ComputeCampaignEfficiency(o.Dir, subs)
	if out.KBHoldoutSameTask = o.spec.Optimize.KBHoldoutSameTask; !out.KBHoldoutSameTask {
		if kbs, kerr := kb.Load(kb.DiscoverDir(o.spec.KBDir)); kerr == nil {
			out.SameTaskKBCards = kbs.SameTaskCards(kb.TaskName(o.spec.Optimize.ControlPath))
		}
	}
	for _, sub := range subs {
		verdict := resultVerdict(sub)
		if sub.State != store.SubmissionDone || verdict == "" {
			verdict = sub.State
		}
		out.Counts[sub.Purpose+" "+verdict]++
	}
	out.LastConfirm, err = latestCompletedConfirm(subs)
	if err != nil {
		return out, err
	}
	if conf := out.LastConfirm; conf != nil && conf.Champion != "" && conf.Verdict == "CONFIRMED" {
		champion := *conf
		out.Champion = &champion
	}
	switch {
	case out.Champion != nil:
		ratio, ok := memory.SpeedupFromReductionPct(out.Champion.GainPct)
		if ok {
			out.Conclusion = fmt.Sprintf("%s takes %.2f%% less time than the baseline (%.2fx) in a fresh re-test; the search measured %.2f%%.",
				out.Champion.Champion, out.Champion.GainPct, ratio, out.Champion.InLoopPct)
		} else {
			out.Conclusion = fmt.Sprintf("%s takes %.2f%% less time than the baseline in a fresh re-test; the search measured %.2f%%.",
				out.Champion.Champion, out.Champion.GainPct, out.Champion.InLoopPct)
		}
		if drift := datarsi.SpeedupOverstatementPct(out.Champion.InLoopPct, out.Champion.GainPct); drift >= 10 {
			out.Conclusion += fmt.Sprintf(" The search overstated the speedup by %.0f%%; quote the re-test.", drift)
		}
	case c.State == "active":
		out.Conclusion = "Not re-tested yet."
	case c.CloseReason != nil && strings.HasPrefix(*c.CloseReason, "abandoned"):
		out.Conclusion = "Abandoned: no candidate was re-tested."
	}
	return out, nil
}

// report builds the result of the campaign from the ledger alone.
func (o *openCampaign) report(ctx context.Context, c store.Campaign) (CampaignReport, error) {
	out, err := o.rawReport(ctx, c)
	if err != nil {
		return out, err
	}
	if err := o.applyClaimReview(ctx, &out, c.State == "closed"); err != nil {
		return out, err
	}
	if c.State == "closed" && out.Champion != nil && out.Champion.Verdict == "CONFIRMED" && (c.ChampionNodeID == nil || *c.ChampionNodeID != out.Champion.Champion) {
		out.Champion.Verdict = "NOT_SUPPORTED"
		out.Conclusion = "The stored champion does not match the reviewed re-test."
	}
	return out, nil
}

// applyClaimReview withdraws a confirmed champion whose claim the close gate did not positively
// confirm (when requirePositive is true) or explicitly rejected from the raw samples.
// LastConfirm keeps the original outcome of the re-test.
func (o *openCampaign) applyClaimReview(ctx context.Context, rep *CampaignReport, requirePositive bool) error {
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
		return nil
	}
	latest, err := o.DB.LatestCloseGateClaim(ctx, o.ID, "")
	if err != nil {
		return err
	}
	if latest == nil || latest.TargetID != rep.Champion.Champion {
		if requirePositive {
			rep.Champion.Verdict = "NOT_SUPPORTED"
			rep.Conclusion = fmt.Sprintf("%s passed its re-test, but no matching closing review record was persisted.", rep.Champion.Champion)
		}
		return nil
	}
	if latest.Confirms(rep.Champion.Champion) {
		return nil
	}
	var findings []campaign.Finding
	_ = json.Unmarshal([]byte(latest.FindingsJSON), &findings)
	why := "see review list"
	if len(findings) > 0 {
		why = findings[0].Finding
	}
	if latest.Verdict != "" && latest.Verdict != "CONFIRMED" {
		rep.Champion.Verdict = latest.Verdict
	} else {
		rep.Champion.Verdict = "NOT_SUPPORTED"
	}
	rep.Conclusion = fmt.Sprintf("%s passed its re-test, but the closing review does not support the claim: %s", rep.Champion.Champion, why)
	return nil
}
