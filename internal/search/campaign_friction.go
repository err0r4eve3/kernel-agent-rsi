package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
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
		add("tool-failure", "noisy-timing", fmt.Sprintf("The timing was too unstable for a verdict (%s).", verdict))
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
	if s.Purpose == campaign.PurposeScore && verdict != "GAIN" && verdict != "NOISY" && verdict != "CHECK_MEASUREMENT" {
		for _, p := range before {
			if p.Purpose == campaign.PurposeQuick && p.SourceSHA256 == s.SourceSHA256 && resultVerdict(p) == "PASS_FASTER" {
				add("tool-failure", "quick-score-flip", fmt.Sprintf("quick said PASS_FASTER (%s), but score said %s for the same source.", p.ID, verdict))
				break
			}
		}
	}
	return out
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
		o.observeSubmission(ctx, s)
	}
}

// A repeated problem is asked about at 1, 2, 4, 8 ... hits, so that the question stays rare.
func isPowerOfTwo(n int64) bool { return n > 0 && n&(n-1) == 0 }

func askForCause(f store.Friction) string {
	return fmt.Sprintf("Workflow friction %d (seen %d times): %s If the workflow caused it and not your kernel, report the root cause once, then go on: campaign_friction(kind=%q, about=%d, text=<root cause>, evidence=<log line or file:line>). Skip this when your kernel is at fault.",
		f.ID, f.Hits, clipMiddle(strings.ReplaceAll(f.Text, "\n", " "), 240), f.Kind, f.ID)
}

// agentFriction builds the ledger row of an agent's report.
func agentFriction(campaignID string, a tools.CampaignFrictionArgs) store.Friction {
	f := store.Friction{CampaignID: campaignID, Source: store.FrictionAgent, Kind: a.Kind, Text: a.Text, Evidence: a.Evidence,
		AboutID: a.About, Signature: store.FrictionSignature(a.Kind, a.Text)}
	if a.Submission != "" {
		f.Submissions = []string{a.Submission}
	}
	return f
}

// FrictionReply is the reply of Friction.
type FrictionReply struct {
	Friction store.Friction `json:"friction"`
	NextStep string         `json:"next_step"`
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
	id, err := frictionCampaign(ctx, db, a.Campaign)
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
	f, _, err := db.RecordFriction(ctx, agentFriction(id, a))
	if err != nil {
		return nil, err
	}
	return FrictionReply{Friction: f, NextStep: "Recorded. Go on with the campaign."}, nil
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

// ObserveToolError implements tools.CampaignOps.
func (s *CampaignService) ObserveToolError(ctx context.Context, campaignID, tool, message string) string {
	if strings.Contains(message, store.ErrBudgetExhausted.Error()) {
		return "" // the planned end of a campaign
	}
	// Only a failed start may create the ledger. Other tools also run where nobody wants a campaign.
	if _, err := os.Stat(filepath.Join(s.Root, "campaigns.db")); err != nil && tool != "campaign_start" {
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
	id, err := frictionCampaign(ctx, db, campaignID)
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
