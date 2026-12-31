package search

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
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

// attempt is a judged submission of any campaign in the run root or the shared dataset.
type attempt struct {
	store.Submission
	arch, task string
	view       SubmissionView
	verdict    string
	diagnostic string // what the compiler or the check said
	retest     string // CONFIRMED, NOT_CONFIRMED, or "" when nobody re-tested the source

	datasetDir string // "" when the attempt is in the ledger
	blob, diff string // where the dataset keeps the source
}

// attempts lists the attempts that q permits, those of the ledger first. onlyID limits it to one attempt.
// A broken dataset gives an error next to the attempts of the ledger.
func (s *CampaignService) attempts(ctx context.Context, onlyID string, q tools.AttemptQuery) ([]attempt, error) {
	if s == nil {
		return nil, nil
	}
	var list []attempt
	inLedger := make(map[string]bool)
	if err := s.withLedgers(func(db *store.DB) (err error) {
		list, err = s.ledgerAttempts(ctx, db, onlyID, q, inLedger)
		return err
	}); err != nil {
		return nil, err // without the ledger, nothing tells which dataset rows are copies of hidden submissions
	}
	shared, err := s.datasetAttempts(onlyID, q, inLedger)
	return append(list, shared...), err
}

// ledgerAttempts lists the submissions that q permits, oldest first, and adds every submission ID to seen.
func (s *CampaignService) ledgerAttempts(ctx context.Context, db *store.DB, onlyID string, q tools.AttemptQuery, seen map[string]bool) ([]attempt, error) {
	subs, err := db.ListSubmissions(ctx, "", "")
	if err != nil {
		return nil, err
	}
	held, err := db.HeldOutCampaigns(ctx, q.Options.HoldoutTask)
	if err != nil {
		return nil, err
	}
	retests := make(map[string]string) // by campaign and source
	for _, sub := range subs {
		seen[sub.ID] = true
		if v := resultVerdict(sub); isRetestVerdict(v) {
			retests[sub.CampaignID+"\x00"+sub.SourceSHA256] = v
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
			verdict: verdict, diagnostic: clipMiddle(cmp.Or(res.Diagnostic, strings.Join(res.Errors, "; ")), attemptErrorBytes), retest: retests[sub.CampaignID+"\x00"+sub.SourceSHA256]})
	}
	return out, nil
}

func (a attempt) title() string {
	return fmt.Sprintf("%s %s: %s", a.Purpose, cmp.Or(a.Family, "attempt"), a.outcome())
}

// isRetestVerdict reports whether the verdict says how a re-test of a speedup ended.
func isRetestVerdict(v string) bool { return v == "CONFIRMED" || v == "NOT_CONFIRMED" }

// outcome names the verdict. A speedup that no re-test confirmed says so, because a quick test is noisy.
func (a attempt) outcome() string {
	switch verify.CanonicalVerdict(a.verdict, "") {
	case "GAIN", "PASS_FASTER":
		switch a.retest {
		case "":
			return a.verdict + " (unconfirmed)"
		case "NOT_CONFIRMED":
			return a.verdict + " (a re-test did not confirm it)"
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
	case v == "NOT_CONFIRMED", a.retest == "NOT_CONFIRMED" && (v == "GAIN" || v == "PASS_FASTER"):
		return "no reliable gain, not confirmed"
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
	if a.datasetDir != "" {
		add("dataset: ", a.task+" on "+a.arch)
	}
	add("hypothesis: ", a.Hypothesis)
	add("failure: ", a.view.Failure)
	add("reason: ", a.view.Reason)
	add("diagnostic: ", a.diagnostic)
	add("result: ", string(a.view.Result))
	return strings.Join(parts, " | ")
}

// origin says where the attempt comes from, for the sources of a hit.
func (a attempt) origin() string {
	if a.datasetDir != "" {
		return "dataset:" + a.CampaignID
	}
	return "campaign:" + a.CampaignID
}

func (s *CampaignService) withLedgers(fn func(*store.DB) error) error {
	if s.Root == "" {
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

// SearchAttempts finds submissions by hypothesis, mechanism, reason, verdict, operator and campaign. With an
// error it still gives the hits of the sources that it could read.
func (s *CampaignService) SearchAttempts(ctx context.Context, q tools.AttemptQuery) ([]memory.RecallHit, error) {
	list, err := s.attempts(ctx, "", q)
	docs := make([]memory.Document, 0, len(list))
	byID := make(map[string]attempt, len(list))
	for _, a := range list {
		byID[a.ID] = a
		docs = append(docs, memory.Document{Layer: attemptLayer, ID: a.ID, Title: a.title(),
			Text: strings.Join([]string{a.text(), a.outcomeWords(), a.task, a.CampaignID}, " | ")})
	}
	hits := memory.RankDocuments(q.Query, docs, cmp.Or(max(q.Options.Limit, 0), memory.DefaultRecallK))
	for i := range hits {
		a := byID[hits[i].ID]
		hits[i].Snippet = verify.ClipHead(a.text(), attemptSnippetBytes)
		hits[i].AsOf, _, _ = strings.Cut(a.CreatedAt, "T")
		hits[i].Sources = []string{a.origin()}
	}
	return hits, err
}

// pastAttemptsRoute is the first-screen line that says how much other campaigns tried on this chip and how to search
// it, or "" when there is nothing. An agent does not ask for a history that nobody mentions. A broken dataset gives
// an error next to the line of what is readable.
func (s *CampaignService) pastAttemptsRoute(ctx context.Context, campaignID, sameTask string, opt memory.RecallOptions) (string, error) {
	if opt.Arch == "" {
		return "", nil
	}
	list, err := s.attempts(ctx, "", tools.AttemptQuery{Options: opt})
	total, faster := 0, 0
	byTask := make(map[string]int)
	last := make(map[string]attempt) // the last test of each source says most
	for _, a := range list {
		if a.CampaignID != campaignID && a.arch != "" && (a.Purpose == campaign.PurposeQuick || a.Purpose == campaign.PurposeScore) {
			last[a.CampaignID+"\x00"+cmp.Or(a.SourceSHA256, a.ID)] = a
		}
	}
	for _, a := range last {
		total++
		if v := verify.CanonicalVerdict(a.verdict, ""); (v == "GAIN" || v == "PASS_FASTER") && a.retest != "NOT_CONFIRMED" {
			faster++
		}
		if a.task != "" {
			byTask[a.task]++
		}
	}
	if total == 0 {
		return "", err
	}
	rank := func(task string) int {
		if task == sameTask {
			return total + 1 // the operator of this campaign comes first
		}
		return byTask[task]
	}
	names := slices.SortedFunc(maps.Keys(byTask), func(a, b string) int {
		return cmp.Or(cmp.Compare(rank(b), rank(a)), cmp.Compare(a, b))
	})
	var ops []string
	for _, name := range names[:min(4, len(names))] {
		ops = append(ops, fmt.Sprintf("%s x%d", name, byTask[name]))
	}
	return fmt.Sprintf("[attempts] other campaigns tested %d candidates on %s, %d of them faster (%s); before you spend a submission on a mechanism, see how it did: recall(query=\"<mechanism>\")",
		total, opt.Arch, faster, strings.Join(ops, ", ")), err
}

// ReadAttempt gives the facts of one submission and then its source.
func (s *CampaignService) ReadAttempt(ctx context.Context, id string, lineOffset, maxLines int, q tools.AttemptQuery) (*memory.MemoryReadResult, error) {
	list, err := s.attempts(ctx, id, q)
	if len(list) == 0 {
		return nil, err
	}
	a := list[0] // what the caller asked for is here, so a broken second dataset does not matter
	var machine string
	if a.datasetDir != "" {
		if machine, err = datasetMachine(a.datasetDir, a.CampaignID); err != nil {
			return nil, err
		}
	}
	source, err := s.attemptSource(ctx, a)
	if err != nil {
		return nil, err
	}
	var b strings.Builder
	for _, f := range [][2]string{{"campaign", a.CampaignID}, {"operator", a.task}, {"arch", a.arch}, {"machine", machine}, {"purpose", a.Purpose},
		{"family", a.Family}, {"parent", a.ParentID}, {"verdict", a.outcome()}, {"hypothesis", a.Hypothesis},
		{"failure", a.view.Failure}, {"reason", a.Reason}, {"diagnostic", a.diagnostic}, {"result", string(a.view.Result)}} {
		if v := strings.Join(strings.Fields(f[1]), " "); v != "" {
			fmt.Fprintf(&b, "%s: %s\n", f[0], v)
		}
	}
	b.WriteString(source)
	item := memory.ReadText(attemptLayer, a.ID, a.title(), b.String(), lineOffset, maxLines)
	item.AsOf, _, _ = strings.Cut(a.CreatedAt, "T")
	item.Sources = []string{a.origin()}
	return &item, nil
}

// attemptSource gives the source under a heading. A dataset row without its source gives the diff to the parent.
func (s *CampaignService) attemptSource(ctx context.Context, a attempt) (string, error) {
	var content string
	switch {
	case a.datasetDir == "":
		if err := s.withLedgers(func(db *store.DB) error {
			src, _, err := db.GetCampaignSource(ctx, a.CampaignID, a.SourceSHA256)
			content = src.Content
			return err
		}); err != nil {
			return "", err
		}
	case a.blob != "":
		raw, err := datarsi.ReadCorpusBlob(a.datasetDir, datarsi.VisibilityPublic, a.blob, a.SourceSHA256)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("dataset: source of %s: %w", a.ID, err)
		}
		content = string(raw)
	}
	switch {
	case content != "":
		return fmt.Sprintf("source (%s):\n%s", cmp.Or(strings.TrimPrefix(a.SourceExt, "."), "text"), content), nil
	case a.diff != "":
		return "diff to the parent:\n" + a.diff, nil
	}
	return "", nil
}
