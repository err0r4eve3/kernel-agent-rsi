package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func TestSubmissionFrictions(t *testing.T) {
	const start, fast, slow = "2026-12-24T10:00:00Z", "2026-12-24T10:00:03Z", "2026-12-24T10:00:16Z"
	sub := func(seq int64, purpose, sha, verdict, end string) store.Submission {
		return store.Submission{ID: "s" + string(rune('0'+seq)), CampaignID: "c", Seq: seq, Purpose: purpose, SourceSHA256: sha, State: store.SubmissionDone,
			ResultJSON: `{"verdict":"` + verdict + `"}`, StartedAt: start, FinishedAt: end}
	}
	t0 := func(seq int64) store.Submission {
		s := sub(seq, "quick", "x", "REJECTED_T0", fast)
		s.ZeroGPUT0 = true
		return s
	}
	infra := sub(1, "score", "a", "", fast)
	infra.State, infra.Reason = store.SubmissionInfra, "GPU lock: timeout"
	running := sub(1, "score", "a", "INCORRECT", slow)
	running.State = store.SubmissionRunning
	subScoped := func(seq int64, purpose, sha, parentSHA, casesJSON string) store.Submission {
		s := sub(seq, purpose, sha, "PASS_SLOWER", fast)
		s.ParentSHA256 = parentSHA
		s.CasesJSON = casesJSON
		return s
	}
	for name, c := range map[string]struct {
		subs []store.Submission // the last one is judged
		want string
	}{
		"gain":                {[]store.Submission{sub(1, "score", "a", "GAIN", slow)}, ""},
		"plain loss":          {[]store.Submission{sub(1, "score", "a", "REGRESSION_VS_PARENT", slow)}, ""},
		"noisy":               {[]store.Submission{sub(1, "score", "a", "NOISY", fast)}, "noisy-timing"},
		"fast failure":        {[]store.Submission{sub(1, "quick", "a", "INCORRECT", fast)}, ""},
		"slow failure":        {[]store.Submission{sub(1, "quick", "a", "INCORRECT", slow)}, "slow-failure:incorrect"},
		"slow compile":        {[]store.Submission{sub(1, "quick", "a", "FAIL_COMPILE", slow)}, "slow-failure:fail_compile"},
		"slow oracle":         {[]store.Submission{sub(1, "score", "a", "INCORRECT_ORACLE", slow)}, "slow-failure:incorrect_oracle"},
		"slow but passed":     {[]store.Submission{sub(1, "quick", "a", "PASS_SLOWER_THAN_PARENT", slow)}, ""},
		"one T0":              {[]store.Submission{t0(1)}, ""},
		"two T0":              {[]store.Submission{t0(1), t0(2)}, "t0-repeat"},
		"T0 with a gap":       {[]store.Submission{t0(1), sub(2, "quick", "a", "PASS_SLOWER", fast), t0(3)}, ""},
		"flip":                {[]store.Submission{sub(1, "quick", "a", "PASS_FASTER", fast), sub(2, "score", "a", "REGRESSION", fast)}, "quick-score-flip"},
		"other source":        {[]store.Submission{sub(1, "quick", "a", "PASS_FASTER", fast), sub(2, "score", "b", "REGRESSION", fast)}, ""},
		"flip into a gain":    {[]store.Submission{sub(1, "quick", "a", "PASS_FASTER", fast), sub(2, "score", "a", "GAIN", fast)}, ""},
		"environment":         {[]store.Submission{infra}, "infra:gpu lock: timeout"},
		"not finished":        {[]store.Submission{running}, ""},
		"confirm is silent":   {[]store.Submission{sub(1, "confirm", "a", "NOT_CONFIRMED", slow)}, ""},
		"duplicate source":    {[]store.Submission{sub(1, "quick", "shaA", "PASS_SLOWER", fast), sub(2, "quick", "shaA", "PASS_SLOWER", fast)}, "stuck-loop:duplicate-source"},
		"different cases":     {[]store.Submission{subScoped(1, "quick", "shaA", "p0", "[1]"), subScoped(2, "quick", "shaA", "p0", "[2]")}, ""},
		"different parent":    {[]store.Submission{subScoped(1, "quick", "shaA", "p1", "[1]"), subScoped(2, "quick", "shaA", "p2", "[1]")}, ""},
		"abab oscillation":    {[]store.Submission{sub(1, "quick", "shaA", "PASS_SLOWER", fast), sub(2, "quick", "shaB", "PASS_SLOWER", fast), sub(3, "quick", "shaA", "PASS_SLOWER", fast), sub(4, "quick", "shaB", "PASS_SLOWER", fast)}, "stuck-loop:abab-oscillation"},
		"abab across t0":      {[]store.Submission{sub(1, "quick", "shaA", "PASS_SLOWER", fast), sub(2, "quick", "shaB", "PASS_SLOWER", fast), t0(3), sub(4, "quick", "shaA", "PASS_SLOWER", fast), sub(5, "quick", "shaB", "PASS_SLOWER", fast)}, "stuck-loop:abab-oscillation"},
		"quick ab score ab":   {[]store.Submission{sub(1, "quick", "shaA", "PASS_FASTER", fast), sub(2, "quick", "shaB", "PASS_FASTER", fast), sub(3, "score", "shaA", "GAIN", fast), sub(4, "score", "shaB", "GAIN", fast)}, ""},
		"abab different case": {[]store.Submission{subScoped(1, "quick", "shaA", "p0", "[1]"), subScoped(2, "quick", "shaB", "p0", "[1]"), subScoped(3, "quick", "shaA", "p0", "[2]"), subScoped(4, "quick", "shaB", "p0", "[2]")}, ""},
	} {
		var got []string
		for _, f := range submissionFrictions(c.subs, c.subs[len(c.subs)-1]) {
			got = append(got, f.Signature)
		}
		if strings.Join(got, ",") != c.want {
			t.Errorf("%s: got %q, want %q", name, got, c.want)
		}
	}
	// A later submission must not change what an earlier one is blamed for.
	if fs := submissionFrictions([]store.Submission{t0(1), t0(2)}, t0(1)); len(fs) != 0 {
		t.Errorf("the first rejection counts the second: %v", fs)
	}
}

func TestObserveToolErrorNeverGetsInTheWay(t *testing.T) {
	ctx := context.Background()
	s := &CampaignService{Root: filepath.Join(t.TempDir(), "campaigns")}
	if ask := s.ObserveToolError(ctx, "", "kb_search", "boom"); ask != "" {
		t.Errorf("asked without a ledger: %q", ask)
	}
	if _, err := os.Stat(s.Root); err == nil {
		t.Error("an unrelated tool error created a campaign directory")
	}
	// A start that fails has no campaign yet, but its cause must not get lost.
	for i, want := range []bool{false, true, false, true} {
		if ask := s.ObserveToolError(ctx, "", "campaign_start", "adapter: invalid character 'v'"); (ask != "") != want {
			t.Errorf("error %d: ask %q, want one: %v", i+1, ask, want)
		}
	}
	if ask := s.ObserveToolError(ctx, "", "campaign_submit", store.ErrBudgetExhausted.Error()+": 3 of 3"); ask != "" {
		t.Errorf("a spent budget is no friction: %q", ask)
	}
	if _, err := s.Friction(ctx, tools.CampaignFrictionArgs{Kind: "other", Text: "x"}); err == nil {
		t.Error("accepted a report without evidence")
	}
	if _, err := s.Friction(ctx, tools.CampaignFrictionArgs{Campaign: "nope", Kind: "other", Text: "x", Evidence: "y"}); err == nil {
		t.Error("accepted an unknown campaign")
	}
	if _, err := s.Friction(ctx, tools.CampaignFrictionArgs{Kind: "tool-failure", Text: "spec path is wrong", Evidence: "install.sh:198", About: 1}); err != nil {
		t.Error(err)
	}
	// A broken ledger must not hide the original error.
	bad := &CampaignService{Root: t.TempDir()}
	if err := os.WriteFile(filepath.Join(bad.Root, "campaigns.db"), []byte("not a database, and long enough to be read as one"), 0o644); err != nil {
		t.Fatal(err)
	}
	if ask := bad.ObserveToolError(ctx, "", "campaign_next", "boom"); ask != "" {
		t.Errorf("asked with a broken ledger: %q", ask)
	}
}

func TestFrictionNeverRejectAgentAssistAnd4xxFilter(t *testing.T) {
	ctx := context.Background()
	s := &CampaignService{Root: filepath.Join(t.TempDir(), "campaigns")}
	// 1. Unknown kind enum never fails validation; it falls back to "other" and preserves raw_kind.
	rawOut, err := s.Friction(ctx, tools.CampaignFrictionArgs{
		Kind:       "brand_new_category",
		Pattern:    "eval.slow-loader",
		Text:       "weight loader runs before syntax check",
		Evidence:   "eval.py:14",
		Tried:      "campaign_submit(purpose=quick)",
		Workaround: "ran py_compile locally first",
	})
	if err != nil {
		t.Fatalf("Friction rejected unknown kind: %v", err)
	}
	rep := rawOut.(FrictionReply)
	if rep.Friction.Kind != "other" || rep.Friction.RawKind != "brand_new_category" || rep.Friction.PatternKey != "eval.slow-loader" {
		t.Fatalf("unexpected normalized friction: %+v", rep.Friction)
	}
	if rep.Friction.WhatITried == "" || rep.Friction.Workaround == "" {
		t.Fatalf("missing symptom fields: %+v", rep.Friction)
	}

	// Resolve it, then report the same pattern again -> immediate Agent Assist reply + ToolHints.
	db, err := s.openDB()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.ResolveFriction(ctx, rep.Friction.ID, "import kernel module before loading checkpoint"); err != nil {
		t.Fatal(err)
	}
	db.Close()

	rawOut2, err := s.Friction(ctx, tools.CampaignFrictionArgs{
		Kind:     "report_bug",
		Pattern:  "eval.slow-loader",
		Text:     "loader still slow on syntax failure",
		Evidence: "eval.py:14",
	})
	if err != nil {
		t.Fatal(err)
	}
	rep2 := rawOut2.(FrictionReply)
	if rep2.Friction.Kind != "tool-failure" || !strings.Contains(rep2.Assist, "import kernel module") || len(rep2.ToolHints()) != 1 {
		t.Fatalf("expected Agent Assist hint, got %+v hints=%v", rep2, rep2.ToolHints())
	}

	// 2. Malformed JSON, type unmarshal 4xx, disabled tools, and root-escape refusals never write rows or ask hints.
	s4xx := &CampaignService{Root: filepath.Join(t.TempDir(), "clean4xx")}
	for range 3 {
		for _, msg := range []string{
			"tool campaign_submit arguments must be a JSON object: invalid character '}'",
			"invalid arguments: json: cannot unmarshal string into Go struct field CampaignSubmitArgs.cases of type []int",
			"tool screen is off in this server; submit kernels with campaign_submit",
			"the launcher finishes this campaign when the budget is used up",
			`path "/etc/passwd" is outside the allowed roots`,
		} {
			if ask := s4xx.ObserveToolError(ctx, "", "campaign_start", msg); ask != "" {
				t.Errorf("expected ignored 4xx/policy error for %q, got ask=%q", msg, ask)
			}
		}
	}
	if _, err := os.Stat(filepath.Join(s4xx.Root, "campaigns.db")); err == nil {
		db4, err := s4xx.openDB()
		if err == nil {
			rows, _ := db4.ListFrictions(ctx, "")
			db4.Close()
			if len(rows) != 0 {
				t.Errorf("expected 0 friction rows from ignored 4xx/policy errors, got %+v", rows)
			}
		}
	}
}
