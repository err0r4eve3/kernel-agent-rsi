package search

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var _ tools.AttemptReader = (*CampaignService)(nil)

const (
	attemptLayer        = "attempt"
	attemptSnippetBytes = 420
	attemptErrorBytes   = 1500
)

// attempt is a judged submission of any campaign in the run root.
type attempt struct {
	store.Submission
	arch, task string
	view       SubmissionView
	verdict    string
	diagnostic string // what the compiler or the check said
	confirmed  bool
}

// attempts lists the submissions that q permits, oldest first. onlyID limits it to one submission.
func (s *CampaignService) attempts(ctx context.Context, db *store.DB, onlyID string, q tools.AttemptQuery) ([]attempt, error) {
	subs, err := db.ListSubmissions(ctx, "", "")
	if err != nil {
		return nil, err
	}
	held, err := db.HeldOutCampaigns(ctx, q.Options.HoldoutTask)
	if err != nil {
		return nil, err
	}
	confirmed := make(map[string]bool) // campaign and source
	for _, sub := range subs {
		if resultVerdict(sub) == "CONFIRMED" {
			confirmed[sub.CampaignID+"\x00"+sub.SourceSHA256] = true
		}
	}
	type setting struct {
		arch, task string
		ok         bool
	}
	settings := make(map[string]setting)
	settingOf := func(campaignID string) (setting, error) {
		if st, ok := settings[campaignID]; ok {
			return st, nil
		}
		contract, err := db.GetCampaignContract(ctx, campaignID)
		if errors.Is(err, sql.ErrNoRows) {
			settings[campaignID] = setting{} // no settings, so its arch and operator are unknown
			return setting{}, nil
		}
		if err != nil {
			return setting{}, fmt.Errorf("settings of campaign %q: %w", campaignID, err)
		}
		var spec CampaignSpec
		st := setting{}
		// The settings of a very old campaign may not decode. Its arch is then unknown, so nobody gets its attempts.
		if json.Unmarshal([]byte(contract.ConfigJSON), &spec) == nil {
			st = setting{arch: campaignArchName(spec.Optimize), task: verify.CanonicalTaskName(spec.Optimize.ControlPath), ok: true}
		}
		settings[campaignID] = st
		return st, nil
	}
	var out []attempt
	for _, sub := range subs {
		if onlyID != "" && sub.ID != onlyID || sub.State != store.SubmissionDone || q.Skip[sub.ID] {
			continue
		}
		if ex := q.Options.ExcludedIDs; ex[sub.ID] || ex["ep:"+sub.ID] || ex["exp:"+sub.ID] {
			continue
		}
		if held[sub.CampaignID] && sub.CampaignID != q.Options.AllowCampaignID {
			continue
		}
		st, err := settingOf(sub.CampaignID)
		if err != nil {
			return nil, err
		}
		if !st.ok || q.Options.Arch != "" && st.arch != "" && !verify.SameArch(st.arch, q.Options.Arch) {
			continue
		}
		var res struct {
			Verdict    string   `json:"verdict"`
			ErrorStage string   `json:"error_stage"`
			Diagnostic string   `json:"diagnostic"`
			Errors     []string `json:"errors"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &res) != nil {
			continue // it was never judged
		}
		verdict := cmp.Or(res.Verdict, verify.CanonicalVerdict(res.Verdict, res.ErrorStage))
		if verdict == "" || verdict == "INFRA_ERROR" {
			continue
		}
		out = append(out, attempt{Submission: sub, arch: st.arch, task: st.task, view: summarizeSubmission(sub),
			verdict: verdict, diagnostic: verify.ClipHead(cmp.Or(res.Diagnostic, strings.Join(res.Errors, "; ")), attemptErrorBytes), confirmed: confirmed[sub.CampaignID+"\x00"+sub.SourceSHA256]})
	}
	return out, nil
}

func (a attempt) title() string {
	return fmt.Sprintf("%s %s: %s", a.Purpose, cmp.Or(a.Family, "attempt"), a.outcome())
}

// outcome names the verdict. A speedup that no re-test confirmed says so, because a quick test is noisy.
func (a attempt) outcome() string {
	switch verify.CanonicalVerdict(a.verdict, "") {
	case "GAIN", "PASS_FASTER":
		if !a.confirmed {
			return a.verdict + " (unconfirmed)"
		}
	}
	return a.verdict
}

// outcomeWords says the verdict in the words that a query uses.
func (a attempt) outcomeWords() string {
	switch v := verify.CanonicalVerdict(a.verdict, ""); {
	case verify.IsSlowerVerdict(v):
		return "slower, no gain"
	case v == "INCORRECT":
		return "wrong results, incorrect"
	case v == "COMPILE_ERROR":
		return "does not compile"
	case v == "REJECTED_T0":
		return "rejected by the static check"
	case v == "GAIN", v == "PASS_FASTER", v == "CONFIRMED":
		return "faster, speedup"
	}
	return ""
}

// text is what a search matches and what a hit shows first.
func (a attempt) text() string {
	var parts []string
	add := func(label, s string) {
		if s = strings.Join(strings.Fields(s), " "); s != "" && s != "{}" {
			parts = append(parts, label+s)
		}
	}
	add("hypothesis: ", a.Hypothesis)
	add("reason: ", a.view.Reason)
	add("diagnostic: ", a.diagnostic)
	add("result: ", string(a.view.Result))
	return strings.Join(parts, " | ")
}

func (s *CampaignService) withLedgers(fn func(*store.DB) error) error {
	if s == nil || s.Root == "" {
		return nil
	}
	path := store.CampaignsDBPath(s.Root)
	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		return nil // no campaign ran here
	}
	db, err := store.OpenReadOnly(path)
	if err != nil {
		return err
	}
	defer db.Close()
	return fn(db)
}

// SearchAttempts finds submissions by hypothesis, mechanism, reason, verdict, operator and campaign.
func (s *CampaignService) SearchAttempts(ctx context.Context, q tools.AttemptQuery) ([]memory.RecallHit, error) {
	var hits []memory.RecallHit
	err := s.withLedgers(func(db *store.DB) error {
		list, err := s.attempts(ctx, db, "", q)
		if err != nil {
			return err
		}
		docs := make([]memory.Document, 0, len(list))
		byID := make(map[string]attempt, len(list))
		for _, a := range list {
			byID[a.ID] = a
			docs = append(docs, memory.Document{Layer: attemptLayer, ID: a.ID, Title: a.title(),
				Text: strings.Join([]string{a.text(), a.outcomeWords(), a.task, a.CampaignID}, " | ")})
		}
		hits = memory.RankDocuments(q.Query, docs, cmp.Or(max(q.Options.Limit, 0), memory.DefaultRecallK))
		for i := range hits {
			a := byID[hits[i].ID]
			hits[i].Snippet = verify.ClipHead(a.text(), attemptSnippetBytes)
			hits[i].AsOf, _, _ = strings.Cut(a.CreatedAt, "T")
			hits[i].Sources = []string{"campaign:" + a.CampaignID}
		}
		return nil
	})
	return hits, err
}

// ReadAttempt gives the facts of one submission and then its source.
func (s *CampaignService) ReadAttempt(ctx context.Context, id string, lineOffset, maxLines int, q tools.AttemptQuery) (*memory.MemoryReadResult, error) {
	var out *memory.MemoryReadResult
	err := s.withLedgers(func(db *store.DB) error {
		list, err := s.attempts(ctx, db, id, q)
		if err != nil || len(list) == 0 {
			return err
		}
		a := list[0]
		var b strings.Builder
		for _, f := range [][2]string{{"campaign", a.CampaignID}, {"operator", a.task}, {"arch", a.arch}, {"purpose", a.Purpose},
			{"family", a.Family}, {"parent", a.ParentID}, {"verdict", a.outcome()}, {"hypothesis", a.Hypothesis},
			{"reason", a.Reason}, {"diagnostic", a.diagnostic}, {"result", string(a.view.Result)}} {
			if v := strings.Join(strings.Fields(f[1]), " "); v != "" {
				fmt.Fprintf(&b, "%s: %s\n", f[0], v)
			}
		}
		src, ok, err := db.GetCampaignSource(ctx, a.CampaignID, a.SourceSHA256)
		if err != nil {
			return err
		}
		if ok && src.Content != "" {
			fmt.Fprintf(&b, "source (%s):\n%s", cmp.Or(strings.TrimPrefix(a.SourceExt, "."), "text"), src.Content)
		}
		item := memory.ReadText(attemptLayer, a.ID, a.title(), b.String(), lineOffset, maxLines)
		item.AsOf, _, _ = strings.Cut(a.CreatedAt, "T")
		item.Sources = []string{"campaign:" + a.CampaignID}
		out = &item
		return nil
	})
	return out, err
}
