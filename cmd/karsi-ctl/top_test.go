package main

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCmdTopTUIAndTableAndJSON(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	ctx := context.Background()
	if err := db.EnsureCampaign(ctx, "rope-r3", "RoPE R3"); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(8)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "rope-r3",
		BaselineSHA256: "b001",
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T08:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	res, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "rope-s1", CampaignID: "rope-r3", DedupKey: "d1", Purpose: "score", SourceSHA256: "s001",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok, err := db.ClaimNextSubmission(ctx, "rope-r3", "w1"); err != nil || !ok {
		t.Fatalf("claim: ok=%v err=%v", ok, err)
	}
	if _, err := db.FinishSubmission(ctx, res.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  12400,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"geomean_speedup":3.250,"gain_vs_baseline_pct":69.23,"cases":[{"case":1,"verdict":"GAIN","baseline_us":325,"candidate_us":100}]}`,
	}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	// 1. Boxed TUI mode (non-TTY single shot)
	var tuiBuf bytes.Buffer
	if err := runTop(ctx, TopOptions{
		DBInput:   dir,
		Width:     104,
		NoColor:   true,
		Out:       &tuiBuf,
		IsTTYFunc: func() bool { return false },
	}); err != nil {
		t.Fatalf("runTop TUI: %v", err)
	}
	tuiOut := tuiBuf.String()
	for _, want := range []string{"KARSI TOP", "rope-r3", "3.250x", "[RUN ]", "* CHAMP"} {
		if !strings.Contains(tuiOut, want) {
			t.Fatalf("TUI output missing %q:\n%s", want, tuiOut)
		}
	}

	// 2. Compact Table mode
	var tblBuf bytes.Buffer
	if err := runTop(ctx, TopOptions{
		DBInput:   dbPath,
		Table:     true,
		NoColor:   true,
		Out:       &tblBuf,
		IsTTYFunc: func() bool { return true },
	}); err != nil {
		t.Fatalf("runTop Table: %v", err)
	}
	tblOut := tblBuf.String()
	for _, want := range []string{"CAMPAIGN", "rope-r3", "3.250x", "1/8"} {
		if !strings.Contains(tblOut, want) {
			t.Fatalf("table output missing %q:\n%s", want, tblOut)
		}
	}

	// 3. JSON mode + CLI dispatch ("top" and "board" alias)
	var jsonBuf bytes.Buffer
	if err := runTop(ctx, TopOptions{
		DBInput: dbPath,
		AsJSON:  true,
		Out:     &jsonBuf,
	}); err != nil {
		t.Fatalf("runTop JSON: %v", err)
	}
	var suite datarsi.BoardSuite
	if err := json.Unmarshal(jsonBuf.Bytes(), &suite); err != nil {
		t.Fatalf("unmarshal JSON: %v", err)
	}
	if suite.Rollup.TotalCampaigns != 1 || suite.Campaigns[0].InLoopSpeedup != 3.25 {
		t.Fatalf("unexpected JSON suite: %+v", suite)
	}

	if err := run([]string{"board", "--db", dbPath, "--table", "--no-color"}); err != nil {
		t.Fatalf("run board alias: %v", err)
	}
}
