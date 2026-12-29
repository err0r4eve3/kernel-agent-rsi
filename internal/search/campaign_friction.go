package search

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// slowFailure is how long an evaluation may run before a failure counts as wasted time.
const slowFailure = 15 * time.Second

// submissionFrictions names what in the workflow went wrong with s. subs is the ledger in order; only what
// came before s counts, so the answer does not depend on when it is asked.
func submissionFrictions(subs []store.Submission, s store.Submission) []store.Friction {
	if !s.Terminal() {
		return nil
	}
	verdict, stage, diag := parseSubmissionDiag(s)
	var quick struct { // quick reports its causes in a list
		Errors []string `json:"errors"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &quick)
	diag = strings.TrimSpace(diag + " " + strings.Join(quick.Errors, "; "))
	var out []store.Friction
	add := func(kind, signature, text string) {
		out = append(out, store.Friction{CampaignID: s.CampaignID, Source: store.FrictionEngine, Kind: kind, Signature: signature,
			Tool: "campaign_submit", Text: text, Submissions: []string{s.ID},
			Evidence: strings.TrimSpace(fmt.Sprintf("%s %s %s %s", s.ID, s.Purpose, verdict, clipMiddle(diag, 600)))})
	}
	if s.State == store.SubmissionInfra {
		add("tool-failure", store.FrictionSignature("infra", s.Reason), "The evaluation environment failed: "+clipMiddle(s.Reason, 300))
		return out
	}
	if s.State != store.SubmissionDone || s.Purpose == store.PurposeConfirm {
		return nil
	}
	switch {
	case verdict == "NOISY" || verdict == "CHECK_MEASUREMENT":
		msg := fmt.Sprintf("The timing was too unstable for a verdict (%s).", verdict)
		if diag != "" {
			msg = fmt.Sprintf("The timing was too unstable for a verdict (%s): %s", verdict, clipMiddle(diag, 200))
		}
		add("tool-failure", "noisy-timing", msg)
	case failedVerdict(verdict):
		if took := ranFor(s); took >= slowFailure {
			add("wasted-effort", "slow-failure:"+strings.ToLower(verdict),
				fmt.Sprintf("%s came only after %.0f s of evaluation%s.", verdict, took.Seconds(), atStage(stage)))
		}
	}
	before := subs[:0:0]
	for _, p := range subs {
		if p.Seq < s.Seq && p.Purpose != store.PurposeConfirm {
			before = append(before, p)
		}
	}
	if s.ZeroGPUT0 && len(before) > 0 && before[len(before)-1].ZeroGPUT0 {
		add("hook-false-positive", "t0-repeat", "Two submissions in a row were rejected by the static rules (T0).")
	}
	if s.Purpose == campaign.PurposeScore && verdict != "GAIN" && verdict != "NOISY" && verdict != "CHECK_MEASUREMENT" && verdict != "EVALUATION_ERROR" {
		for _, p := range before {
			if p.Purpose == campaign.PurposeQuick && p.SourceSHA256 == s.SourceSHA256 && resultVerdict(p) == "PASS_FASTER" {
				add("tool-failure", "quick-score-flip", fmt.Sprintf("quick said PASS_FASTER (%s), but score said %s for the same source.", p.ID, verdict))
				break
			}
		}
	}
	// StuckDetector: flag non-T0 identical-source resubmission with same (purpose, parent, cases), or A-B-A-B source
	// oscillation within the same evaluation scope (ignoring intervening T0 instant rejects so a lint typo does not
	// hide an oscillation loop). Retrying an explicitly Retryable/infra/void submission is legal and not a stuck loop.
	if !s.ZeroGPUT0 && s.SourceSHA256 != "" {
		var nonT0 []store.Submission
		for _, p := range before {
			if !p.ZeroGPUT0 {
				nonT0 = append(nonT0, p)
			}
		}
		if len(nonT0) > 0 {
			prev := nonT0[len(nonT0)-1]
			if prev.SourceSHA256 == s.SourceSHA256 &&
				sameSubmissionEvalScope(prev.Purpose, prev.ParentID, prev.ParentSHA256, prev.CasesJSON, s.Purpose, s.ParentID, s.ParentSHA256, s.CasesJSON) &&
				!prev.Retryable && prev.State != store.SubmissionInfra && prev.State != store.SubmissionVoid {
				add("wasted-effort", "stuck-loop:duplicate-source", fmt.Sprintf("Resubmitted identical source %s with the same purpose (%s) back-to-back.", prev.ID, s.Purpose))
			} else if len(nonT0) >= 3 {
				b1, b2, b3 := nonT0[len(nonT0)-3], nonT0[len(nonT0)-2], nonT0[len(nonT0)-1]
				if isABABOscillation(b1, b2, b3, s.Purpose, s.SourceSHA256, s.ParentID, s.ParentSHA256, s.CasesJSON) &&
					!b2.Retryable && b2.State != store.SubmissionInfra && b2.State != store.SubmissionVoid {
					add("wasted-effort", "stuck-loop:abab-oscillation", fmt.Sprintf("Source oscillated A-B-A-B across %s, %s, %s and %s without net progress.", b1.ID, b2.ID, b3.ID, s.ID))
				}
			}
		}
	}
	return out
}

func normSubmissionCases(casesJSON string) string {
	s := strings.TrimSpace(casesJSON)
	if s == "" {
		return "[]"
	}
	return s
}

func sameSubmissionEvalScope(aPurpose, aParentID, aParentSHA, aCasesJSON, bPurpose, bParentID, bParentSHA, bCasesJSON string) bool {
	if aPurpose != bPurpose {
		return false
	}
	if normSubmissionCases(aCasesJSON) != normSubmissionCases(bCasesJSON) {
		return false
	}
	if aParentSHA != "" && bParentSHA != "" {
		return aParentSHA == bParentSHA
	}
	aID, bID := strings.TrimSpace(aParentID), strings.TrimSpace(bParentID)
	if aID == "" {
		aID = "root"
	}
	if bID == "" {
		bID = "root"
	}
	return aID == bID
}

func isABABOscillation(b1, b2, b3 store.Submission, candPurpose, candSHA, candParentID, candParentSHA, candCasesJSON string) bool {
	if b1.SourceSHA256 == "" || b2.SourceSHA256 == "" || b1.SourceSHA256 == b2.SourceSHA256 {
		return false
	}
	if b1.Purpose != candPurpose || b2.Purpose != candPurpose || b3.Purpose != candPurpose {
		return false
	}
	if b3.SourceSHA256 != b1.SourceSHA256 || normSubmissionCases(b1.CasesJSON) != normSubmissionCases(b3.CasesJSON) {
		return false
	}
	return candSHA == b2.SourceSHA256 &&
		sameSubmissionEvalScope(b2.Purpose, b2.ParentID, b2.ParentSHA256, b2.CasesJSON, candPurpose, candParentID, candParentSHA, candCasesJSON)
}

// failedVerdict covers both vocabularies: quick says FAIL_COMPILE and FAIL_CHECK where score says COMPILE_ERROR
// and INCORRECT_ORACLE.
func failedVerdict(v string) bool {
	return strings.HasPrefix(v, "FAIL_") || strings.HasPrefix(v, "INCORRECT") || strings.HasSuffix(v, "_ERROR") ||
		strings.HasSuffix(v, "_FAILED") || v == "TIMEOUT"
}

func atStage(stage string) string {
	if stage == "" {
		return ""
	}
	return " at stage " + stage
}

func ranFor(s store.Submission) time.Duration {
	start, err1 := time.Parse(time.RFC3339Nano, s.StartedAt)
	end, err2 := time.Parse(time.RFC3339Nano, s.FinishedAt)
	if errors.Join(err1, err2) != nil {
		return 0
	}
	return end.Sub(start)
}

// observeSubmission records the frictions of a finished submission. It returns the question for the first new one.
func (o *openCampaign) observeSubmission(ctx context.Context, s store.Submission) string {
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		fmt.Fprintf(os.Stderr, "campaign %s: frictions were not checked: %v\n", o.ID, err)
		return ""
	}
	return o.observeSubmissionWithSubs(ctx, subs, s)
}

func (o *openCampaign) observeSubmissionWithSubs(ctx context.Context, subs []store.Submission, s store.Submission) string {
	ask := ""
	for _, f := range submissionFrictions(subs, s) {
		rec, counted, err := o.DB.RecordFriction(ctx, f)
		if err != nil {
			fmt.Fprintf(os.Stderr, "campaign %s: a friction was not kept: %v\n", o.ID, err)
			continue
		}
		if ask == "" && counted && isPowerOfTwo(rec.Hits) {
			ask = askForCause(rec)
		}
	}
	return ask
}

func (o *openCampaign) observeAll(ctx context.Context) {
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return
	}
	for _, s := range subs {
		o.observeSubmissionWithSubs(ctx, subs, s)
	}
}

// A repeated problem is asked about at 1, 2, 4, 8 ... hits, so that the question stays rare.
func isPowerOfTwo(n int64) bool { return n > 0 && n&(n-1) == 0 }

func askForCause(f store.Friction) string {
	return fmt.Sprintf("Workflow friction %d (seen %d times): %s If the workflow caused it and not your kernel, report the root cause once, then go on: campaign_friction(kind=%q, about=%d, text=<root cause>, evidence=<log line or file:line>). Skip this when your kernel is at fault.",
		f.ID, f.Hits, clipMiddle(strings.ReplaceAll(f.Text, "\n", " "), 240), f.Kind, f.ID)
}

// agentFriction builds the ledger row of an agent's report using Never-Reject kind normalization.
func agentFriction(campaignID string, a tools.CampaignFrictionArgs) store.Friction {
	normKind, rawKind := store.NormalizeFrictionKind(a.Kind)
	sig := store.FrictionSignature(normKind, a.Text)
	pkey := store.DerivePatternKey(normKind, "", sig, a.Text, a.Pattern)
	if strings.TrimSpace(a.Pattern) != "" {
		sig = normKind + ":" + pkey
	}
	f := store.Friction{
		CampaignID: campaignID,
		Source:     store.FrictionAgent,
		Kind:       normKind,
		RawKind:    rawKind,
		PatternKey: pkey,
		Text:       a.Text,
		Evidence:   a.Evidence,
		WhatITried: a.Tried,
		Workaround: a.Workaround,
		AboutID:    a.About,
		Signature:  sig,
	}
	if a.Submission != "" {
		f.Submissions = []string{a.Submission}
	}
	return f
}

// FrictionReply is the reply of Friction. Assist carries immediate verified workaround guidance when a
// resolved friction in the ledger shares the same pattern_key or signature (PatchworkMCP Agent Assist).
type FrictionReply struct {
	Friction store.Friction `json:"friction"`
	Assist   string         `json:"assist,omitempty"`
	NextStep string         `json:"next_step"`
}

// ToolHints surfaces Agent Assist guidance in the physically separated MCP <hint> block when present.
func (r FrictionReply) ToolHints() []string {
	if strings.TrimSpace(r.Assist) == "" {
		return nil
	}
	return []string{"[Agent Assist] Known resolution for " + r.Friction.PatternKey + ": " + r.Assist}
}

// Friction stores a report of the agent. It works in every state of a campaign and without one, because an
// agent that cannot start a campaign has the most to report.
func (s *CampaignService) Friction(ctx context.Context, a tools.CampaignFrictionArgs) (any, error) {
	if strings.TrimSpace(a.Evidence) == "" {
		return nil, errors.New("evidence is required: a log line, file:line, command output or timing")
	}
	db, err := s.openDB()
	if err != nil {
		return nil, err
	}
	defer db.Close()
	id, err := frictionCampaign(ctx, db, cmp.Or(a.Campaign, s.Campaign))
	if err != nil {
		return nil, err
	}
	if a.Campaign != "" && id == "" {
		return nil, fmt.Errorf("campaign %q does not exist", a.Campaign)
	}
	if a.Submission != "" {
		sub, err := db.GetSubmission(ctx, a.Submission)
		if err != nil || sub.CampaignID != id {
			return nil, fmt.Errorf("submission %q does not exist in campaign %q", a.Submission, id)
		}
	}
	row := agentFriction(id, a)
	assist := db.FindFrictionAssist(ctx, row.PatternKey, row.Signature)
	f, _, err := db.RecordFriction(ctx, row)
	if err != nil {
		return nil, err
	}
	return FrictionReply{Friction: f, Assist: assist, NextStep: "Thank you. Do not wait for a reply: continue the campaign."}, nil
}

// frictionCampaign finds the campaign a friction belongs to. It returns "" when there is none, or no single one.
func frictionCampaign(ctx context.Context, db *store.DB, id string) (string, error) {
	if id != "" {
		ids, err := db.ListCampaignIDs(ctx)
		if err != nil || !slices.Contains(ids, id) {
			return "", err
		}
		return id, nil
	}
	active, err := db.ActiveCampaigns(ctx)
	if err != nil || len(active) != 1 {
		return "", err
	}
	return active[0], nil
}

func isIgnoredClientSyntaxOrPolicyError(message string) bool {
	return strings.Contains(message, "arguments must be a JSON object") ||
		strings.Contains(message, "cannot unmarshal ") ||
		strings.Contains(message, " is off in this server") ||
		strings.Contains(message, "the launcher finishes this campaign") ||
		strings.Contains(message, "is outside the allowed roots")
}

// ObserveToolError implements tools.CampaignOps.
func (s *CampaignService) ObserveToolError(ctx context.Context, campaignID, tool, message string) string {
	if strings.Contains(message, store.ErrBudgetExhausted.Error()) || isIgnoredClientSyntaxOrPolicyError(message) {
		return ""
	}
	// Only a failed start may create the ledger. Other tools also run where nobody wants a campaign.
	if _, err := os.Stat(store.CampaignsDBPath(s.Root)); err != nil && tool != "campaign_start" {
		return ""
	}
	ask, err := s.recordToolError(ctx, campaignID, tool, message)
	if err != nil {
		fmt.Fprintf(os.Stderr, "tool %s: its error was not kept as a friction: %v\n", tool, err)
	}
	return ask
}

func (s *CampaignService) recordToolError(ctx context.Context, campaignID, tool, message string) (string, error) {
	db, err := s.openDB()
	if err != nil {
		return "", err
	}
	defer db.Close()
	id, err := frictionCampaign(ctx, db, cmp.Or(campaignID, s.Campaign))
	if err != nil {
		return "", err
	}
	message = clipMiddle(message, 600)
	where, _ := json.Marshal(map[string]string{"tool": tool, "campaign": campaignID})
	f, _, err := db.RecordFriction(ctx, store.Friction{CampaignID: id, Source: store.FrictionEngine, Kind: "tool-failure",
		Signature: store.FrictionSignature("tool:"+tool, message), Tool: tool, Text: tool + " failed: " + message, Evidence: string(where)})
	// The first error explains itself and is often a typo. A repeat means that its text did not help.
	if err != nil || f.Hits < 2 || !isPowerOfTwo(f.Hits) {
		return "", err
	}
	return askForCause(f), nil
}
