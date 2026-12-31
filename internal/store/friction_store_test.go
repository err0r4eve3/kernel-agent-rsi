package store

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFrictionSignatureJoinsRepeats(t *testing.T) {
	t.Parallel()
	a := FrictionSignature("campaign_submit", `parent "c1-s0004" is not a scored candidate; see /tmp/a/b.cu line 12`)
	b := FrictionSignature("campaign_submit", `parent "c1-s0019" is not a scored candidate; see /srv/x/k.cu line 7`)
	if a != b {
		t.Errorf("repeats differ:\n%s\n%s", a, b)
	}
	if x, y := FrictionSignature("t", "use root or one of [c1-s0001]"), FrictionSignature("t", "use root or one of [c1-s0001 c1-s0004]"); x != y {
		t.Errorf("a longer list changes the signature:\n%s\n%s", x, y)
	}
	if c := FrictionSignature("campaign_submit", "unknown argument"); a == c {
		t.Errorf("different problems share %q", a)
	}
}

func TestRecordFrictionCountsReopensAndResolves(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	rec := func(sub string) (Friction, bool) {
		t.Helper()
		f := Friction{CampaignID: "c1", Source: FrictionEngine, Kind: "wasted-effort", Signature: "slow", Text: "slow failure"}
		if sub != "" {
			f.Submissions = []string{sub}
		}
		out, counted, err := db.RecordFriction(ctx, f)
		if err != nil {
			t.Fatal(err)
		}
		return out, counted
	}
	first, counted := rec("s1")
	if !counted || first.Hits != 1 || first.Status != "open" {
		t.Fatalf("first: %+v counted=%v", first, counted)
	}
	if again, counted := rec("s1"); counted || again.Hits != 1 {
		t.Errorf("reading one submission twice counted: %+v", again)
	}
	if _, err := db.ResolveFriction(ctx, first.ID, "  "); err == nil {
		t.Error("resolved without a resolution")
	}
	if f, err := db.ResolveFriction(ctx, first.ID, "TestX"); err != nil || f.Status != "resolved" || f.ResolvedAt == "" {
		t.Fatalf("resolve: %+v %v", f, err)
	}
	back, counted := rec("s2")
	if !counted || back.Hits != 2 || back.Status != "open" || back.ResolvedAt != "" || back.Resolution != "TestX" {
		t.Errorf("a recurrence must reopen and keep the failed fix: %+v", back)
	}
	for _, bad := range []Friction{
		{Source: "user", Kind: "other", Signature: "x", Text: "x"},
		{Source: FrictionAgent, Kind: "nonsense", Signature: "x", Text: "x"},
		{Source: FrictionAgent, Kind: "other", Signature: "x", Text: " "},
		{CampaignID: "c2", Source: FrictionAgent, Kind: "other", Signature: "x", Text: "x", AboutID: first.ID},
	} {
		if _, _, err := db.RecordFriction(ctx, bad); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	// An error before any campaign exists has no campaign.
	if _, _, err := db.RecordFriction(ctx, Friction{Source: FrictionEngine, Kind: "tool-failure", Signature: "n", Text: "no active campaign"}); err != nil {
		t.Error(err)
	}
	if all, err := db.ListFrictions(ctx, ""); err != nil || len(all) != 2 {
		t.Errorf("all: %v %v", all, err)
	}
	if one, err := db.ListFrictions(ctx, "c1"); err != nil || len(one) != 1 || len(one[0].Submissions) != 2 {
		t.Errorf("c1: %v %v", one, err)
	}
}

func TestRecordFrictionRemembersEverySubmission(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var last Friction
	for range 2 { // the end of a campaign reads all submissions again
		for i := range 60 {
			if last, _, err = db.RecordFriction(ctx, Friction{CampaignID: "c", Source: FrictionEngine, Kind: "other", Signature: "x", Text: "x",
				Submissions: []string{fmt.Sprint("s", i)}}); err != nil {
				t.Fatal(err)
			}
		}
	}
	if last.Hits != 60 {
		t.Errorf("60 submissions counted %d times", last.Hits)
	}
}

func TestListFrictionsOnOldLedger(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	p := filepath.Join(t.TempDir(), "old.db")
	db, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`DROP TABLE campaign_frictions; PRAGMA user_version = 7;`); err != nil {
		t.Fatal(err)
	}
	db.Close()
	ro, err := OpenReadOnly(p)
	if err != nil {
		t.Fatal(err)
	}
	if fs, err := ro.ListFrictions(ctx, ""); err != nil || len(fs) != 0 {
		t.Errorf("old ledger: %v %v", fs, err)
	}
	ro.Close()
	if db, err = Open(p); err != nil { // a live ledger migrates
		t.Fatal(err)
	}
	defer db.Close()
	if _, _, err := db.RecordFriction(ctx, Friction{Source: FrictionEngine, Kind: "other", Signature: "x", Text: "x"}); err != nil {
		t.Error(err)
	}
}

// Ledgers of schema 5 and 6 lack columns that later versions select.
func TestOldLedgersListTheirSubmissionsReadOnly(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for _, drop := range [][]string{{"quota_exempt"}, {"quota_exempt", "zero_gpu_t0"}} {
		p := filepath.Join(t.TempDir(), "old.db")
		db, err := Open(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := db.CreateCampaign(ctx, Campaign{ID: "c"}); err != nil {
			t.Fatal(err)
		}
		if err := db.CreateCampaignContract(ctx, CampaignContract{CampaignID: "c", BaselineSHA256: "b"}); err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ReserveSubmission(ctx, Submission{CampaignID: "c", DedupKey: "k", SourceSHA256: "s", Purpose: "quick"}); err != nil {
			t.Fatal(err)
		}
		for _, c := range drop {
			if _, err := db.Raw().Exec("ALTER TABLE campaign_submissions DROP COLUMN " + c); err != nil {
				t.Fatal(err)
			}
		}
		db.Close()
		ro, err := OpenReadOnly(p)
		if err != nil {
			t.Fatal(err)
		}
		if subs, err := ro.ListSubmissions(ctx, "c", ""); err != nil || len(subs) != 1 {
			t.Errorf("without %v: %v %v", drop, subs, err)
		}
		ro.Close()
	}
}

func TestNormalizeKindPatternAssistAndSchema8ReadOnly(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	if k, raw := NormalizeFrictionKind("tool_bug"); k != "tool-failure" || raw != "" {
		t.Errorf("tool_bug: got %q %q", k, raw)
	}
	if k, raw := NormalizeFrictionKind("custom_complaint"); k != "other" || raw != "custom_complaint" {
		t.Errorf("unknown kind must fall back to other and preserve raw: %q %q", k, raw)
	}
	pk := DerivePatternKey("tool-failure", "campaign_submit", "", "loader failed in /tmp/foo.py line 42", "eval.slow_loader.py:42")
	if pk != "eval.slow-loader" {
		t.Errorf("DerivePatternKey = %q, want eval.slow-loader", pk)
	}

	p := filepath.Join(t.TempDir(), "v9.db")
	db, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	f, _, err := db.RecordFriction(ctx, Friction{
		CampaignID: "c1", Source: FrictionAgent, Kind: "other", RawKind: "custom_complaint",
		PatternKey: "eval.slow-loader", Signature: "other:eval.slow-loader",
		Text: "weights loaded before syntax check", Evidence: "adapter.py:19",
		WhatITried: "campaign_submit(purpose=quick)", Workaround: "ran local syntax check first",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.ResolveFriction(ctx, f.ID, "move import check before weight load"); err != nil {
		t.Fatal(err)
	}
	if assist := db.FindFrictionAssist(ctx, "eval.slow-loader", ""); assist != "move import check before weight load" {
		t.Errorf("FindFrictionAssist = %q", assist)
	}
	// If the resolved friction recurs and reopens, its failed resolution must no longer be offered as assist.
	if _, _, err := db.RecordFriction(ctx, Friction{
		CampaignID: "c1", Source: FrictionAgent, Kind: "other", PatternKey: "eval.slow-loader",
		Signature: "other:eval.slow-loader", Text: "recurred after fix", Evidence: "adapter.py:25",
	}); err != nil {
		t.Fatal(err)
	}
	if assist := db.FindFrictionAssist(ctx, "eval.slow-loader", ""); assist != "" {
		t.Errorf("reopened friction must not offer stale resolution as assist, got %q", assist)
	}
	// Simulate a Schema 8 ledger lacking v9 columns; OpenReadOnly must still list frictions cleanly.
	for _, col := range []string{"raw_kind", "pattern_key", "what_i_tried", "workaround"} {
		if _, err := db.Raw().Exec("ALTER TABLE campaign_frictions DROP COLUMN " + col); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()
	ro, err := OpenReadOnly(p)
	if err != nil {
		t.Fatal(err)
	}
	defer ro.Close()
	rows, err := ro.ListFrictions(ctx, "c1")
	if err != nil || len(rows) != 1 || rows[0].PatternKey == "" {
		t.Fatalf("schema 8 read-only ListFrictions: err=%v rows=%+v", err, rows)
	}
}

func TestNoteFrictionOutlivesItsWorkAndReportsARefusal(t *testing.T) {
	db, err := Open(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	db.NoteFriction(ctx, Friction{CampaignID: "c1", Kind: "tool-failure", Signature: "a:b", Text: "the disk is full"})
	fs, err := db.ListFrictions(context.Background(), "c1")
	if err != nil || len(fs) != 1 || fs[0].Source != FrictionEngine {
		t.Fatalf("frictions = %+v, %v", fs, err)
	}

	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = w
	db.NoteFriction(context.Background(), Friction{CampaignID: "c1", Kind: "no-such-kind", Signature: "x:y", Text: "t"})
	os.Stderr = old
	_ = w.Close()
	out, err := io.ReadAll(r)
	if err != nil || !strings.Contains(string(out), "x:y") {
		t.Fatalf("a refused friction said %q, %v", out, err)
	}
}
