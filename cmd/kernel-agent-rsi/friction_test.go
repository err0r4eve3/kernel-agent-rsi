package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// An agent under the launcher hits errors, is asked for the cause and reports it, all over the real MCP server.
func TestFrictionThroughTheLauncherToolSet(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "5")
	c := f.mcp("--no-finish")
	raw := func(name string, args any) (isError bool, text []string) {
		var res struct {
			IsError bool `json:"isError"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		c.request("tools/call", map[string]any{"name": name, "arguments": args}, &res)
		for _, b := range res.Content {
			text = append(text, b.Text)
		}
		return res.IsError, text
	}
	bad := map[string]any{"path": f.write("k.c", kernelSource(80, "")), "parent": "root", "wrong": 1}
	if isErr, text := raw("campaign_submit", bad); !isErr || len(text) != 1 {
		t.Fatalf("first error: %v", text)
	}
	isErr, text := raw("campaign_submit", bad)
	if !isErr || len(text) != 2 || !json.Valid([]byte(text[0])) || !strings.Contains(text[1], "campaign_friction(") || !strings.Contains(text[1], "about=1") {
		t.Fatalf("a repeated error must ask for the cause: %v", text)
	}
	if isErr, _ := raw("campaign_friction", map[string]any{"kind": "other", "text": "no proof", "evidence": " "}); !isErr {
		t.Error("accepted a report without evidence")
	}
	var rep search.FrictionReply
	if msg := c.call("campaign_friction", map[string]any{"kind": "ambiguous-instruction", "text": "the schema hides the field", "evidence": "tools/list", "about": 1}, &rep); msg != "" {
		t.Fatal(msg)
	}
	var sub search.SubmissionReply
	for range 2 { // a client that sends the same call again must not count the report twice
		if msg := c.call("campaign_submit", map[string]any{"path": f.write("bad.c", "SYNTAX_ERROR\n"), "parent": "root", "purpose": "quick", "wait_seconds": 25, "friction": "the loader is slow"}, &sub); msg != "" {
			t.Fatal(msg)
		}
	}
	if sub.Budget.SubmissionsUsed > 1 {
		t.Errorf("frictions were charged: %+v", sub.Budget)
	}
	var list struct {
		Frictions []store.Friction `json:"frictions"`
	}
	f.run(&list, "friction", "--list")
	if len(list.Frictions) != 3 {
		t.Fatalf("want the tool error and two reports, got %+v", list.Frictions)
	}
	if e := list.Frictions[0]; e.Hits != 2 || e.CampaignID != "c1" || e.Source != store.FrictionEngine {
		t.Errorf("tool error: %+v", e)
	}
	if a := list.Frictions[1]; a.AboutID != 1 || a.Source != store.FrictionAgent {
		t.Errorf("report: %+v", a)
	}
	if r := list.Frictions[2]; r.Hits != 1 || len(r.Submissions) != 1 {
		t.Errorf("report with a submission: %+v", r)
	}
	if err := f.try(&rep, "friction", "--resolve", "1"); err == nil {
		t.Error("closed a friction without a resolution")
	}
	var closed store.Friction
	f.run(&closed, "friction", "--resolve", "1", "--resolution", "TestX")
	if closed.Status != "resolved" {
		t.Errorf("resolve: %+v", closed)
	}
}

func TestFriction4xxFilterNeverRejectAndAgentAssistOverRealMCP(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "5")
	c := f.mcp("--no-finish")
	raw := func(name string, args any) (isError bool, text []string) {
		var res struct {
			IsError bool `json:"isError"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		c.request("tools/call", map[string]any{"name": name, "arguments": args}, &res)
		for _, b := range res.Content {
			text = append(text, b.Text)
		}
		return res.IsError, text
	}

	// 1. Repeated 4xx client type mismatch and disabled-tool policy errors must neither persist nor emit <hint>.
	kpath := f.write("k.c", kernelSource(80, ""))
	for range 2 {
		if isErr, text := raw("campaign_submit", map[string]any{"path": kpath, "parent": 123}); !isErr || len(text) != 1 {
			t.Fatalf("expected 4xx type mismatch to stay hint-free, got isErr=%v text=%v", isErr, text)
		}
		if isErr, text := raw("campaign_finish", map[string]any{}); !isErr || len(text) != 1 {
			t.Fatalf("expected disabled tool refusal to stay hint-free, got isErr=%v text=%v", isErr, text)
		}
	}
	var list struct {
		Frictions []store.Friction `json:"frictions"`
	}
	f.run(&list, "friction", "--list")
	if len(list.Frictions) != 0 {
		t.Fatalf("expected zero persisted frictions after 4xx/policy refusals, got %+v", list.Frictions)
	}

	// 2. Never-Reject unknown/alias kind + symptom contract fields persist cleanly.
	var rep search.FrictionReply
	if msg := c.call("campaign_friction", map[string]any{
		"kind":       "tool_bug",
		"text":       "adapter startup stalls on cold cache",
		"evidence":   "adapter.log:42",
		"pattern":    "adapter.cold-cache-stall",
		"tried":      "retried twice with default flags",
		"workaround": "prewarm cache dir before submit",
	}, &rep); msg != "" {
		t.Fatal(msg)
	}
	if rep.Friction.Kind != "tool-failure" || rep.Friction.PatternKey != "adapter.cold-cache-stall" || rep.Friction.WhatITried == "" || rep.Friction.Workaround == "" {
		t.Fatalf("unexpected persisted symptom contract: %+v", rep.Friction)
	}
	var repNovel search.FrictionReply
	if msg := c.call("campaign_friction", map[string]any{
		"kind":     "weird_custom_kind",
		"text":     "completely unmapped category still accepted",
		"evidence": "run.log:9",
	}, &repNovel); msg != "" {
		t.Fatal(msg)
	}
	if repNovel.Friction.Kind != "other" || repNovel.Friction.RawKind != "weird_custom_kind" {
		t.Fatalf("expected novel kind to fall back to other with raw_kind preserved, got %+v", repNovel.Friction)
	}

	// 3. Once resolved, hitting the same pattern over real MCP returns immediate Agent Assist in both JSON and <hint>.
	var closed store.Friction
	f.run(&closed, "friction", "--resolve", "1", "--resolution", "pass --prewarm-cache to adapter")
	isErr, blocks := raw("campaign_friction", map[string]any{
		"kind":     "tool-failure",
		"text":     "cold cache stalled again",
		"evidence": "adapter.log:88",
		"pattern":  "adapter.cold-cache-stall",
	})
	if isErr || len(blocks) < 2 {
		t.Fatalf("expected JSON + Agent Assist <hint>, got isErr=%v blocks=%v", isErr, blocks)
	}
	var rep2 search.FrictionReply
	if err := json.Unmarshal([]byte(blocks[0]), &rep2); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(rep2.Assist, "pass --prewarm-cache to adapter") || !strings.Contains(blocks[1], "[Agent Assist]") {
		t.Fatalf("missing Agent Assist guidance: reply=%+v hint=%q", rep2, blocks[1])
	}
}
