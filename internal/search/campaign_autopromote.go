package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func submissionWaitingForGPUSlot(ctx context.Context, db *store.DB, campaignID, subID string) bool {
	if db == nil || strings.TrimSpace(campaignID) == "" || strings.TrimSpace(subID) == "" {
		return false
	}
	state, err := db.SubmissionJobState(ctx, campaignID, subID)
	return err == nil && strings.EqualFold(strings.TrimSpace(state), "QUEUED")
}

func formatLiveSubmissionNextStep(s store.Submission, phase string, elapsedSec float64) string {
	if phase == "waiting_gpu" {
		return fmt.Sprintf("Still %s (phase=waiting_gpu, elapsed=%.1fs — queued behind exclusive GPU slot; your kernel has not hung). Call campaign_result with submission=%s to wait for the result — no need to inspect OS processes.", s.State, elapsedSec, s.ID)
	}
	return fmt.Sprintf("Still %s (phase=%s, elapsed=%.1fs; gpu_ms updates when timing completes). Call campaign_result with submission=%s to wait for the result — no need to inspect OS processes.", s.State, phase, elapsedSec, s.ID)
}

type pendingAutoPromoteRequest struct {
	SubmitArgs            tools.CampaignSubmitArgs `json:"submit_args"`
	WorkspacePath         string                   `json:"workspace_path,omitempty"`
	SkipWorkspaceRegister bool                     `json:"skip_workspace_register,omitempty"`
	EconomyHint           string                   `json:"economy_hint,omitempty"`
	FusedEdits            int                      `json:"fused_edits,omitempty"`
	FusedAppliedFrom      string                   `json:"fused_applied_from,omitempty"`
}

type replyDecorations struct {
	created     *bool
	fusedEdits  int
	fusedFrom   string
	autofix     []patch.AutofixAction
	economyHint string
	candPath    string
}

func pendingAutoPromotePath(campaignDir, subID string) string {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(subID) == "" {
		return ""
	}
	return filepath.Join(campaignDir, "profiles", "autopromote-"+subID+".txt")
}

func writePendingAutoPromoteRequest(campaignDir, subID string, req pendingAutoPromoteRequest) error {
	p := pendingAutoPromotePath(campaignDir, subID)
	if p == "" {
		return nil
	}
	return proc.WriteJSON(p, req, 0o644)
}

func claimPendingAutoPromoteRequest(campaignDir, subID string) (pendingAutoPromoteRequest, bool) {
	p := pendingAutoPromotePath(campaignDir, subID)
	if p == "" {
		return pendingAutoPromoteRequest{}, false
	}
	claimed := fmt.Sprintf("%s.claimed-%d", p, time.Now().UTC().UnixNano())
	if err := os.Rename(p, claimed); err != nil {
		return pendingAutoPromoteRequest{}, false
	}
	defer func() { _ = os.Remove(claimed) }()
	b, err := os.ReadFile(claimed)
	if err != nil {
		return pendingAutoPromoteRequest{}, false
	}
	var req pendingAutoPromoteRequest
	if json.Unmarshal(b, &req) != nil {
		return pendingAutoPromoteRequest{}, false
	}
	return req, true
}

func (s *CampaignService) tryConsumeAutoPromote(ctx context.Context, o *openCampaign, sub store.Submission, waitSeconds *int) (*SubmissionReply, string, bool) {
	if o == nil || !sub.Terminal() || sub.Purpose != campaign.PurposeQuick {
		return nil, "", false
	}
	req, ok := claimPendingAutoPromoteRequest(o.Dir, sub.ID)
	if !ok {
		return nil, "", false
	}
	if sub.State != store.SubmissionDone || !quickEligibleForAutoPromote(sub) {
		return nil, "", false
	}
	s.settleSubmissionAttribution(ctx, o, sub)
	scoreArgs := req.SubmitArgs
	scoreArgs.Campaign = o.ID
	scoreArgs.Path = o.SourcePath(sub.SourceSHA256, sub.SourceExt)
	scoreArgs.Parent = nonEmpty(scoreArgs.Parent, sub.ParentID)
	scoreArgs.Purpose = campaign.PurposeScore
	scoreArgs.Cases = nil
	scoreArgs.AutoPromote = false
	scoreArgs.Edits = nil
	scoreArgs.Patch = ""
	scoreArgs.Friction = ""
	if waitSeconds != nil {
		scoreArgs.WaitSeconds = waitSeconds
	} else if scoreArgs.WaitSeconds == nil {
		maxSec := int(s.wait(nil) / time.Second)
		scoreArgs.WaitSeconds = &maxSec
	}
	promoted, perr := s.submitWithOpts(ctx, scoreArgs, submitInternalOpts{
		exemptReason:          store.ExemptAutoPromoteQuick,
		workspacePath:         req.WorkspacePath,
		skipWorkspaceRegister: req.SkipWorkspaceRegister,
		expectedSourceSHA:     sub.SourceSHA256,
	})
	if perr != nil {
		if !errors.Is(perr, store.ErrBudgetExhausted) {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "submit:auto_promote_failed", perr)
		}
		return nil, perr.Error(), false
	}
	prep, ok := promoted.(SubmissionReply)
	if !ok {
		return nil, "", false
	}
	prep.AutoPromotedFrom = sub.ID
	prep.FusedEdits = req.FusedEdits
	prep.FusedAppliedFrom = req.FusedAppliedFrom
	if req.EconomyHint != "" {
		prep.PatchEconomy = req.EconomyHint
		prep.hints = tools.ClampHints(append([]string{req.EconomyHint}, prep.hints...))
	}
	return &prep, "", true
}

func formatAutofixHint(actions []patch.AutofixAction) string {
	if len(actions) == 0 {
		return ""
	}
	parts := make([]string, 0, len(actions))
	for _, a := range actions {
		parts = append(parts, fmt.Sprintf("L%d: %s -> %s", a.Line, strings.TrimSpace(a.Before), strings.TrimSpace(a.After)))
	}
	return "T0 autofix applied and written back to your file: " + strings.Join(parts, "; ")
}

func (s *CampaignService) replyWithAutoPromote(ctx context.Context, o *openCampaign, sub store.Submission, waitSeconds *int, dec replyDecorations) (SubmissionReply, error) {
	if prep, autoPromoteErr, promoted := s.tryConsumeAutoPromote(ctx, o, sub, waitSeconds); promoted {
		if len(dec.autofix) > 0 && len(prep.Autofix) == 0 {
			prep.Autofix = dec.autofix
			prep.hints = tools.ClampHints(append([]string{formatAutofixHint(dec.autofix)}, prep.hints...))
		}
		return *prep, nil
	} else {
		out, err := o.reply(ctx, sub)
		out.Created = dec.created
		out.FusedEdits = dec.fusedEdits
		out.FusedAppliedFrom = dec.fusedFrom
		if len(dec.autofix) > 0 {
			out.Autofix = dec.autofix
			out.hints = tools.ClampHints(append([]string{formatAutofixHint(dec.autofix)}, out.hints...))
		}
		if autoPromoteErr != "" {
			out.AutoPromoteError = autoPromoteErr
			msg := "auto_promote skipped/failed: " + autoPromoteErr
			out.NextStep = msg + ". " + out.NextStep
			out.hints = tools.ClampHints(append([]string{msg}, out.hints...))
		}
		if dec.economyHint != "" {
			out.PatchEconomy = dec.economyHint
			out.hints = tools.ClampHints(append([]string{dec.economyHint}, out.hints...))
		}
		s.finalizeSubmissionReply(ctx, o, sub, dec.candPath, &out)
		return out, err
	}
}

func quickEligibleForAutoPromote(s store.Submission) bool {
	var res struct {
		Verdict        string  `json:"verdict"`
		AllCases       bool    `json:"all_cases"`
		ParentSpeedup  float64 `json:"parent_speedup"`
		GeomeanSpeedup float64 `json:"geomean_speedup"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &res) != nil {
		return false
	}
	if res.Verdict == "PASS_FASTER" {
		return true
	}
	return res.Verdict == "PASS_SLOWER_ON_TAIL" && res.AllCases && (res.ParentSpeedup >= 1.02 || (res.ParentSpeedup == 0 && res.GeomeanSpeedup >= 1.05))
}

// resolveCampaignParent accepts "root"/"baseline", scored archive candidates, and completed quick submissions
// that passed correctness (returning their scored archive ancestor for delta measurement alongside the quick
// snapshot itself as the edit/restore/sweep base). Uncompiled, wrong, ablation, or in-flight submissions are refused.
func resolveCampaignParent(ctx context.Context, o *openCampaign, arch *Archive, rawParent string) (scoredID, scoredPath, editBaseID, editBasePath string, err error) {
	target := strings.TrimSpace(rawParent)
	if pid, ppath, ferr := findParent(arch, o.baseline, target); ferr == nil {
		return pid, ppath, pid, ppath, nil
	} else {
		err = ferr
	}
	if o == nil || o.DB == nil || target == "" {
		return "", "", "", "", err
	}
	sub, serr := o.DB.GetSubmission(ctx, target)
	if serr != nil || sub.CampaignID != o.ID {
		return "", "", "", "", err
	}
	anc := nonEmpty(sub.ParentID, "root")
	if !sub.Terminal() {
		return "", "", "", "", fmt.Errorf("parent %q is still %s; wait for it with campaign_result(submission=%q) or use %q", target, sub.State, sub.ID, anc)
	}
	if sub.Purpose == campaign.PurposeAblate {
		return "", "", "", "", fmt.Errorf("parent %q is an ablation draft (correctness unchecked), so nothing can be measured against it; use %q", target, anc)
	}
	if !submissionPassedCorrectness(sub) {
		verdict, stage, _ := parseSubmissionDiag(sub)
		return "", "", "", "", fmt.Errorf("parent %q does not compile or gives wrong results (%s), so nothing can be measured against it; use its own parent %q", target, nonEmpty(verdict, nonEmpty(stage, sub.State)), anc)
	}
	qPath := o.SourcePath(sub.SourceSHA256, nonEmpty(sub.SourceExt, filepath.Ext(o.baseline)))
	if _, stErr := os.Stat(qPath); stErr != nil {
		return "", "", "", "", err
	}
	pid, ppath, perr := findParent(arch, o.baseline, anc)
	if perr != nil {
		return "", "", "", "", perr
	}
	return pid, ppath, sub.ID, qPath, nil
}

func submissionPassedCorrectness(s store.Submission) bool {
	if s.ZeroGPUT0 || s.State != store.SubmissionDone {
		return false
	}
	verdict, stage, _ := parseSubmissionDiag(s)
	if verify.StoppedEarly(stage) || verify.IsDisqualified(verdict, stage) || verify.SkippedCorrectness(verdict, stage) {
		return false
	}
	var qdoc struct {
		Passed             *bool `json:"passed"`
		CornerChecksPassed *bool `json:"corner_checks_passed"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &qdoc) == nil {
		if qdoc.Passed != nil && !*qdoc.Passed {
			return false
		}
		if qdoc.CornerChecksPassed != nil && !*qdoc.CornerChecksPassed {
			return false
		}
	}
	return true
}

func sameRequestedCases(prevCasesJSON string, reqCases []int) bool {
	var prev []int
	_ = json.Unmarshal([]byte(prevCasesJSON), &prev)
	norm := func(in []int) []int {
		if len(in) == 0 {
			return nil
		}
		cp := append([]int(nil), in...)
		slices.Sort(cp)
		return slices.Compact(cp)
	}
	return slices.Equal(norm(prev), norm(reqCases))
}

func pendingProfileRequestPath(campaignDir, subID string) string {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(subID) == "" {
		return ""
	}
	return filepath.Join(campaignDir, "profiles", "pending-"+subID+".txt")
}

func writePendingProfileRequest(campaignDir, subID string, cases []int, backend string) error {
	p := pendingProfileRequestPath(campaignDir, subID)
	if p == "" {
		return nil
	}
	var cs []string
	for _, c := range cases {
		cs = append(cs, strconv.Itoa(c))
	}
	return proc.WriteFileAtomic(p, []byte(strings.TrimSpace(backend)+"\n"+strings.Join(cs, ",")+"\n"), 0o644)
}

func consumePendingProfileRequest(campaignDir, subID string) (ok bool, cases []int, backend string) {
	p := pendingProfileRequestPath(campaignDir, subID)
	if p == "" {
		return false, nil, ""
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return false, nil, ""
	}
	_ = os.Remove(p)
	lines := strings.Split(string(b), "\n")
	if len(lines) > 0 {
		backend = strings.TrimSpace(lines[0])
	}
	if len(lines) > 1 {
		for _, tok := range strings.Split(strings.TrimSpace(lines[1]), ",") {
			if cid, perr := strconv.Atoi(strings.TrimSpace(tok)); perr == nil {
				cases = append(cases, cid)
			}
		}
	}
	return true, cases, backend
}
