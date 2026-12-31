package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// An agent finds what earlier agents of the same run root tried, also when it was only a quick test.
func TestRecallFindsQuickAttemptsOfEarlierCampaigns(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	settings := func(arch, extra string) {
		f.write("config.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"arch_spec":{"name":"`+arch+`","warp_size":32}`+extra+`}`)
	}
	start := func(id, baseline string) search.CampaignNextView {
		var next search.CampaignNextView
		f.run(&next, "start", "--campaign", id, "--baseline", f.write(baseline, kernelSource(100, "")), "--adapter-spec", f.spec, "--config", f.cfg)
		return next
	}
	quick := func(src, family, hypothesis string) string {
		var rep search.SubmissionReply
		f.run(&rep, "submit", "--path", f.write("cand.c", src), "--purpose", "quick", "--parent", "root", "--family", family, "--hypothesis", hypothesis, "--wait")
		return rep.ID
	}
	recall := func(c *mcpClient, args map[string]any) string { return callText(t, c, "recall", args) }

	settings("gfx1100", "")
	start("one", "ring_shift.c")
	slow := quick(kernelSource(130, "a += 1;"), "prefetch", "a deeper prefetch queue hides the load latency")
	quick(kernelSource(50, "/* wrong_result */ a += 3;"), "fusion", "fusing both loops saves one pass")
	fast := quick(kernelSource(80, "a += 5;"), "tiling", "square tiles reuse each cache line")
	c := f.serve()
	if got := recall(c, map[string]any{"query": "prefetch queue"}); !strings.Contains(got, slow) || !strings.Contains(got, "PASS_SLOWER") || !strings.Contains(got, "deeper prefetch queue hides") {
		t.Fatalf("the running campaign's own slow attempt is missing: %s", got)
	}
	if got := recall(c, map[string]any{"query": "square tiles"}); !strings.Contains(got, fast) || !strings.Contains(got, "unconfirmed") {
		t.Errorf("a quick win must say that no re-test confirmed it: %s", got)
	}
	var rep search.CampaignReport
	f.run(&rep, "finish", "--abandon")

	cli := f.command("memory", "recall", "--query", "prefetch queue")
	cli.Env = append(cli.Env, "KARSI_ROOT="+f.root)
	if out, err := cli.CombinedOutput(); err != nil || !strings.Contains(string(out), slow) {
		t.Errorf("the CLI finds no attempt of a closed campaign: %v %s", err, out)
	}

	if next := start("two", "ring_shift.c"); !strings.Contains(next.PriorExperience, `tried="fusing both loops saves one pass"`) {
		t.Errorf("an [AVOID] line does not say what was tried: %s", next.PriorExperience)
	}
	c = f.serve()
	got := recall(c, map[string]any{"query": "which attempts gave wrong results"})
	if !strings.Contains(got, "fusing both loops") || !strings.Contains(got, "mismatch at index 3") {
		t.Errorf("the next campaign does not find the wrong attempt and its diagnostic: %s", got)
	}
	var hits struct {
		Hits []struct{ Layer, Ref string }
	}
	if err := json.Unmarshal([]byte(got), &hits); err != nil || len(hits.Hits) == 0 || hits.Hits[0].Layer != "attempt" || hits.Hits[0].Ref != "" {
		t.Errorf("an attempt is no evidence that a submission can cite: %v %s", err, got)
	}
	for _, id := range []string{slow, "attempt:" + slow} {
		if got := recall(c, map[string]any{"id": id}); !strings.Contains(got, "latency_us = 130") || !strings.Contains(got, "operator: ring_shift") {
			t.Errorf("recall(id=%s) does not give the source: %s", id, got)
		}
	}
	f.run(&rep, "finish", "--abandon")

	hidden := func(campaign, why string) {
		t.Helper()
		c := f.serve()
		if got := recall(c, map[string]any{"query": "prefetch queue"}); strings.Contains(got, slow) {
			t.Errorf("%s: %s: recall shows %s", campaign, why, got)
		}
		if got := recall(c, map[string]any{"id": slow}); !strings.HasPrefix(got, "ERROR") {
			t.Errorf("%s: %s: recall by ID shows %s", campaign, why, got)
		}
		f.run(&rep, "finish", "--abandon")
	}
	settings("sm_89", "")
	start("three", "ring_shift.c")
	hidden("three", "another arch")
	settings("gfx1100", `,"kb_holdout_same_task":true`)
	start("four", "ring_shift.c")
	hidden("four", "the same operator is held out")
	start("five", "other_op.c")
	if got := recall(f.serve(), map[string]any{"query": "prefetch queue"}); !strings.Contains(got, slow) {
		t.Errorf("a holdout for another operator hides the attempt: %s", got)
	}
}

// hw_get without arguments answers for the campaign's chip, and the first screen states its measured limits.
func TestHardwareFactsComeFromTheCampaignChip(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	hwDir, err := filepath.Abs("../../hardware/profiles")
	if err != nil {
		t.Fatal(err)
	}
	f.write("config.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"hardware_dir":"`+hwDir+`","arch_spec":{"name":"xcore1020","warp_size":64}}`)
	next := f.start()
	if facts := strings.Join(next.HardwareFacts, " "); !strings.Contains(facts, "CUs/SMs=56") || !strings.Contains(facts, "dram_bw=1354 GB/s") {
		t.Errorf("hardware_facts lack the measured limits of the N260: %v", next.HardwareFacts)
	}
	got := callText(t, f.serve(), "hw_get", map[string]any{})
	if !strings.Contains(got, "n260-xcore1020") || !strings.Contains(got, "1426.63") || len(got) > 1200 {
		t.Errorf("hw_get() gave %d bytes: %s", len(got), got)
	}
}
