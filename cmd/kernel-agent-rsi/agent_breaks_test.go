package main

import (
	"crypto/sha256"
	"encoding/json"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// fullReply gives everything that an agent reads after a call: the JSON and the hint block.
func fullReply(c *mcpClient, name string, args map[string]any) (text string, failed bool) {
	c.t.Helper()
	var res struct {
		IsError bool `json:"isError"`
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	c.request("tools/call", map[string]any{"name": name, "arguments": args}, &res)
	var parts []string
	for _, p := range res.Content {
		parts = append(parts, p.Text)
	}
	return strings.Join(parts, "\n"), res.IsError
}

func latencyEdit(from, to string) []map[string]any {
	return []map[string]any{{"search": "latency_us = " + from, "replace": "latency_us = " + to}}
}

func snapshotFiles(t *testing.T, dir string) map[string][32]byte {
	t.Helper()
	out := map[string][32]byte{}
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		b, err := os.ReadFile(p)
		out[p] = sha256.Sum256(b)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// A changed snapshot ends the campaign for good, so no call that an agent can make may write to one. The
// campaign still scores and closes after all the refused calls.
func TestRefusedWritesLeaveTheSealedSourcesAlone(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	c := f.mcp()
	work := f.write("k.c", kernelSource(100, ""))
	if text, failed := fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": "root", "purpose": "score", "family": "tiling", "wait_seconds": 60, "edits": latencyEdit("100", "80")}); failed {
		t.Fatal(text)
	}
	sources := filepath.Join(f.root, "c1", "sources")
	before := snapshotFiles(t, sources)
	targets := []string{filepath.Join(f.dir, "base.c")}
	for p := range before {
		targets = append(targets, p)
	}
	for _, p := range targets {
		content, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		us := "80"
		if strings.Contains(string(content), "= 100;") {
			us = "100"
		}
		for name, args := range map[string]map[string]any{
			"campaign_submit":         {"path": p, "parent": "root", "purpose": "quick", "wait_seconds": 60, "edits": latencyEdit(us, "70")},
			"campaign_sweep":          {"path": work, "parent": "root", "mode": "knobs", "params": map[string]any{"latency_us": []int{60, 70}}, "out_path": p, "wait_seconds": 60},
			"campaign_restore_parent": {"path": p, "parent": "root"},
		} {
			text, failed := fullReply(c, name, args)
			if !failed || !strings.Contains(text, "refusing to overwrite") {
				t.Errorf("%s accepted %s: %.300s", name, p, text)
			}
		}
		if after, err := os.ReadFile(p); err != nil || string(after) != string(content) {
			t.Fatalf("a refused call changed %s", p)
		}
	}
	if !maps.Equal(before, snapshotFiles(t, sources)) {
		t.Fatal("the sealed sources changed")
	}
	if text, failed := fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": "root", "purpose": "score", "family": "tiling", "wait_seconds": 60, "edits": latencyEdit("80", "60")}); failed {
		t.Fatalf("the campaign no longer scores: %s", text)
	}
	var rep search.CampaignReport
	f.run(&rep, "finish")
	if rep.Champion == nil {
		t.Errorf("no champion: %+v", rep)
	}
}

// An agent copies the call out of a hint. The path in it has to be the file that the agent may edit, and a
// profile that cannot be taken must say so once and stop being advised.
func TestHintsNameCallsThatWork(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	c := f.mcp()
	work := f.write("k.c", kernelSource(100, ""))
	from := "100"
	for _, us := range []string{"131", "142", "153", "164"} {
		text, failed := fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": "root", "purpose": "quick", "family": "tiling", "wait_seconds": 60, "edits": latencyEdit(from, us)})
		if failed {
			t.Fatal(text)
		}
		from = us
		for part := range strings.SplitSeq(text, "path=") {
			arg, _, _ := strings.Cut(part, ",")
			if part != text && strings.Contains(arg, "/sources/") {
				t.Errorf("a hint suggests a call on a sealed snapshot: path=%s", arg)
			}
		}
	}
	text, failed := fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": "root", "purpose": "quick", "wait_seconds": 60, "profile": true})
	if failed || !strings.Contains(text, "not available: ") {
		t.Errorf("the reply does not say why there is no profile: %.600s", text)
	}
	if strings.Contains(text, "profile=true)") {
		t.Errorf("the reply advises the profile that it could not take: %s", text)
	}
}

// A misspelled name says nothing about the strategy. The broken source is no parent either.
func TestABuildSlipTeachesNothingAndIsNoParent(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	c := f.mcp()
	work := f.write("k.c", kernelSource(90, "int SYNTAX_ERROR = 1;"))
	text, failed := fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": "root", "purpose": "score", "family": "fusion", "wait_seconds": 60})
	if failed || !strings.Contains(text, "COMPILE_ERROR") {
		t.Fatalf("want a compile error: %s", text)
	}
	var rep search.SubmissionReply
	if err := json.NewDecoder(strings.NewReader(text)).Decode(&rep); err != nil {
		t.Fatal(err)
	}
	next, _ := fullReply(c, "campaign_next", map[string]any{})
	if strings.Contains(next, "[AVOID fusion") || strings.Contains(next, "] fusion (compile") {
		t.Errorf("one typo closed the family: %s", next)
	}
	f.write("k.c", kernelSource(80, ""))
	text, failed = fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": rep.ID, "purpose": "quick", "wait_seconds": 60})
	if !failed {
		t.Errorf("a source that does not compile became a parent: %.300s", text)
	}
	if _, offered, _ := strings.Cut(text, "known"); strings.Contains(offered, rep.ID) {
		t.Errorf("the error offers the broken source as a parent: %s", text)
	}
}

func TestAFasterKernelGetsNoFailureDiagnosis(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	c := f.mcp()
	for _, us := range []int{130, 140, 60} {
		work := f.write("k.c", kernelSource(us, ""))
		text, failed := fullReply(c, "campaign_submit", map[string]any{"path": work, "parent": "root", "purpose": "quick", "family": "tiling", "wait_seconds": 60})
		if failed {
			t.Fatal(text)
		}
		if us == 60 && (!strings.Contains(text, "PASS_FASTER") || strings.Contains(text, "failed to beat")) {
			t.Errorf("a faster kernel is diagnosed as a failure: %s", text)
		}
	}
}

// Zeros for logs that nobody passed look like a measured result.
func TestAToolNamesItsMissingArguments(t *testing.T) {
	t.Parallel()
	c := newCampaignFixture(t).mcp()
	var listed struct {
		Tools []struct {
			Name        string `json:"name"`
			InputSchema struct {
				Required []string `json:"required"`
			} `json:"inputSchema"`
		} `json:"tools"`
	}
	c.request("tools/list", map[string]any{}, &listed)
	checked := 0
	for _, tool := range listed.Tools {
		if len(tool.InputSchema.Required) == 0 {
			continue
		}
		text, failed := fullReply(c, tool.Name, map[string]any{})
		for _, arg := range tool.InputSchema.Required {
			checked++
			if !failed || !strings.Contains(text, arg) {
				t.Errorf("%s without %s: %.200s", tool.Name, arg, text)
			}
		}
	}
	if checked < 10 {
		t.Errorf("only %d required arguments are published", checked)
	}
	if text, _ := fullReply(c, "kb_get", map[string]any{"card": "x"}); !strings.Contains(text, "id") || !strings.Contains(text, "campaign") {
		t.Errorf("the error does not list the arguments that the tool takes: %s", text)
	}
}
