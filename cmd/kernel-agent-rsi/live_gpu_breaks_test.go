package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// On a GPU where quick evaluation takes longer than Submit's synchronous wait, auto_promote=true must survive
// into campaign_result and promote the winner once without re-running on a second read.
func TestAsyncAutoPromoteSurvivesWaitTimeout(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	c := f.mcp()
	work := f.write("k.c", kernelSource(60, "int slow_bench = 1;"))
	var initial search.SubmissionReply
	if msg := c.call("campaign_submit", map[string]any{
		"path":         work,
		"parent":       "root",
		"purpose":      "quick",
		"family":       "tiling",
		"auto_promote": true,
		"wait_seconds": 0,
	}, &initial); msg != "" {
		t.Fatal(msg)
	}
	if initial.State == "done" {
		t.Fatalf("expected wait_seconds=0 quick submit to return non-terminal, got %+v", initial)
	}
	var promoted search.SubmissionReply
	if msg := c.call("campaign_result", map[string]any{
		"submission":   initial.ID,
		"wait_seconds": 60,
	}, &promoted); msg != "" {
		t.Fatal(msg)
	}
	if promoted.AutoPromotedFrom != initial.ID || promoted.Purpose != "score" || promoted.State != "done" {
		t.Fatalf("expected campaign_result to auto-promote %s to done score, got %+v", initial.ID, promoted)
	}
	var score search.ScoreOutcome
	if err := json.Unmarshal(promoted.Result, &score); err != nil || !score.Accepted || score.Verdict != "GAIN" {
		t.Fatalf("expected accepted GAIN score outcome, got %+v (%v)", score, err)
	}
	subsUsed := promoted.Budget.SubmissionsUsed
	var reread search.SubmissionReply
	if msg := c.call("campaign_result", map[string]any{
		"submission":   initial.ID,
		"wait_seconds": 60,
	}, &reread); msg != "" {
		t.Fatal(msg)
	}
	if reread.ID != initial.ID || reread.AutoPromotedFrom != "" || reread.Budget.SubmissionsUsed != subsUsed {
		t.Fatalf("expected second campaign_result on %s to return quick record without re-promoting, got %+v", initial.ID, reread)
	}
}

// A passing quick draft is not broken code: an agent may chain inline edits on it, restore it, sweep it, or score it.
func TestPassingQuickDraftWorksAsParentWithEditsRestoreAndSweep(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	c := f.mcp()
	work := f.write("k.c", kernelSource(100, ""))
	var q1 search.SubmissionReply
	if msg := c.call("campaign_submit", map[string]any{
		"path":         work,
		"parent":       "root",
		"purpose":      "quick",
		"family":       "tiling",
		"wait_seconds": 60,
		"edits":        latencyEdit("100", "80"),
	}, &q1); msg != "" {
		t.Fatal(msg)
	}
	var q2 search.SubmissionReply
	if msg := c.call("campaign_submit", map[string]any{
		"path":         work,
		"parent":       q1.ID,
		"purpose":      "quick",
		"family":       "tiling",
		"wait_seconds": 60,
		"edits":        latencyEdit("80", "65"),
	}, &q2); msg != "" {
		t.Fatalf("chaining edits on passing quick parent %s failed: %s", q1.ID, msg)
	}
	if text, failed := fullReply(c, "campaign_restore_parent", map[string]any{"path": work, "parent": q1.ID}); failed {
		t.Fatalf("restore passing quick parent %s failed: %s", q1.ID, text)
	}
	if b, err := os.ReadFile(work); err != nil || !strings.Contains(string(b), "latency_us = 80") {
		t.Fatalf("workspace was not restored to %s: %s (%v)", q1.ID, string(b), err)
	}
	if text, failed := fullReply(c, "campaign_sweep", map[string]any{
		"parent":       q1.ID,
		"mode":         "knobs",
		"params":       map[string]any{"latency_us": []int{55, 75}},
		"wait_seconds": 60,
	}); failed {
		t.Fatalf("sweep on passing quick parent %s failed: %s", q1.ID, text)
	}
	var scored search.SubmissionReply
	if msg := c.call("campaign_submit", map[string]any{
		"path":         work,
		"parent":       q1.ID,
		"purpose":      "score",
		"family":       "tiling",
		"wait_seconds": 60,
	}, &scored); msg != "" {
		t.Fatalf("scoring passing quick parent %s failed: %s", q1.ID, msg)
	}
	var out search.ScoreOutcome
	if err := json.Unmarshal(scored.Result, &out); err != nil || !out.Accepted || out.Verdict != "GAIN" {
		t.Fatalf("expected GAIN when promoting %s, got %+v (%v)", q1.ID, out, err)
	}
}
