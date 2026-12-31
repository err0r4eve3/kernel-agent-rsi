package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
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

// A fresh run root finds what campaigns of other run roots and machines tried, under the same isolation.
func TestRecallFindsAttemptsOfTheSharedDataset(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	settings := func(arch, extra string) {
		f.write("config.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"arch_spec":{"name":"`+arch+`","warp_size":32}`+extra+`}`)
	}
	start := func(id string) {
		var next search.CampaignNextView
		f.run(&next, "start", "--campaign", id, "--baseline", f.write("ring_shift.c", kernelSource(100, "")), "--adapter-spec", f.spec, "--config", f.cfg)
	}
	quick := func(src, hypothesis string) string {
		var rep search.SubmissionReply
		f.run(&rep, "submit", "--path", f.write("cand.c", src), "--purpose", "quick", "--parent", "root", "--family", "prefetch", "--hypothesis", hypothesis, "--wait")
		return rep.ID
	}
	var rep search.CampaignReport
	settings("gfx1100", "")
	start("elsewhere")
	slow := quick(kernelSource(130, "a += 1;"), "a deeper prefetch queue hides the load latency")
	f.run(&rep, "finish", "--abandon")

	f.env = []string{store.SharedDatasetEnv + "=" + filepath.Join(f.root, "dataset")}
	f.root = filepath.Join(f.dir, "fresh")
	recall := func(args map[string]any) string {
		t.Helper()
		return callText(t, f.serve(), "recall", args)
	}
	query := map[string]any{"query": "prefetch queue"}
	start("one")
	if got := recall(query); !strings.Contains(got, slow) || !strings.Contains(got, "PASS_SLOWER") || !strings.Contains(got, "dataset:elsewhere") {
		t.Fatalf("a fresh run root does not find the attempt: %s", got)
	}
	if got := recall(map[string]any{"id": slow}); !strings.Contains(got, "latency_us = 130") || !strings.Contains(got, "arch: gfx1100") {
		t.Errorf("recall by ID does not give the source: %s", got)
	}
	own := quick(kernelSource(140, "a += 2;"), "a second prefetch queue per lane")
	f.run(&rep, "finish", "--abandon")

	// The run root has a dataset of its own now. It must neither hide the shared one nor repeat the ledger.
	start("two")
	got := recall(query)
	if !strings.Contains(got, slow) {
		t.Errorf("the run root's own dataset hides the shared one: %s", got)
	}
	if strings.Count(got, `"`+own+`"`) != 1 || strings.Contains(got, "dataset:one") {
		t.Errorf("an attempt of the ledger must appear once: %s", got)
	}
	f.run(&rep, "finish", "--abandon")

	for _, c := range []struct{ id, arch, extra string }{
		{"other-arch", "sm_89", ""},
		{"held-out", "gfx1100", `,"kb_holdout_same_task":true`},
	} {
		settings(c.arch, c.extra)
		start(c.id)
		for _, id := range []string{slow, own} { // own is in the ledger too: its copy must not bring it back
			if got := recall(query); strings.Contains(got, id) {
				t.Errorf("%s: recall shows %s: %s", c.id, id, got)
			}
			if got := recall(map[string]any{"id": id}); !strings.HasPrefix(got, "ERROR") {
				t.Errorf("%s: recall by ID shows %s: %s", c.id, id, got)
			}
		}
		f.run(&rep, "finish", "--abandon")
	}

	// A damaged dataset costs neither the ledger's attempts nor a read by ID, and the reply says what is missing.
	steps := filepath.Join(strings.TrimPrefix(f.env[0], store.SharedDatasetEnv+"="), "public", "steps.jsonl")
	if err := os.WriteFile(steps, []byte("{broken\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	settings("gfx1100", "")
	start("after-damage")
	if got := recall(query); !strings.Contains(got, own) || !strings.Contains(got, "some past attempts are missing") {
		t.Errorf("recall with a damaged dataset: %s", got)
	}
	if got := recall(map[string]any{"id": own}); !strings.Contains(got, "latency_us = 140") {
		t.Errorf("recall by ID with a damaged dataset: %s", got)
	}
}

// Two campaigns in two run roots fail to compile on the same option: the first in the compile step, the second in the
// probes of an operator contract, which run before it. The next campaign, in a third root, reads that on its first
// screen, and T0 refuses the option before a compiler runs.
func TestOptionsThatFailedToCompileReachTheNextCampaign(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	kernel := func(latency int, option string) string {
		return fmt.Sprintf("latency_us = %d\n\n\ndef run(kernel, x):\n    kernel[(1,)](x%s)\n    return x\n", latency, option)
	}
	start := func(id, extra string) string {
		f.write("config.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"arch_spec":{"name":"gfx1100","warp_size":64}`+extra+`}`)
		var next search.CampaignNextView
		f.run(&next, "start", "--campaign", id, "--baseline", f.write("ring_shift.py", kernel(100, "")), "--adapter-spec", f.spec, "--config", f.cfg)
		return strings.Join(next.T0Redlines, "\n")
	}
	submit := func(src, purpose string) search.SubmissionReply {
		var rep search.SubmissionReply
		f.run(&rep, "submit", "--path", f.write("cand.py", src), "--purpose", purpose, "--parent", "root", "--family", "launch", "--hypothesis", "fewer registers let more waves run", "--wait")
		return rep
	}
	quick := func(src string) string { return string(submit(src, "quick").Result) }
	var rep search.CampaignReport
	var datasets []string
	for _, id := range []string{"one", "two"} {
		f.root = filepath.Join(f.dir, id)
		if id == "two" {
			probe := "grep -v '^#' \"$2\" | grep -q ', maxnreg=' || exit 0\necho \"probe: candidate did not build: KeyError: 'Keyword argument maxnreg was specified but unrecognised'\" >&2\nexit 70\n"
			if _, err := harness.SaveOperatorContract(store.ContractPath(f.root, "ring_shift"), harness.OperatorContract{
				Schema: harness.OperatorContractSchemaV1, Task: "ring_shift", RunnerCmd: []string{"/bin/sh", "{script}", "{control}", "{candidate}"},
				Preconditions: []harness.PreconditionSpec{{ID: "P1", Statement: "The last row wraps around."}},
				MicroCases:    []harness.MicroCounterexampleSpec{{Name: "probe", PreconditionID: "P1", ScriptBody: probe}},
			}); err != nil {
				t.Fatal(err)
			}
		}
		if lines := start(id, ""); strings.Contains(lines, "maxnreg") {
			t.Fatalf("%s knows the option already: %s", id, lines)
		}
		got := submit(kernel(80, ", maxnreg=64"), "quick")
		if res := string(got.Result); !strings.Contains(res, `"verdict": "FAIL_COMPILE"`) || !strings.Contains(res, "remove maxnreg from the kernel launch") ||
			strings.Contains(res, "T1_MICRO") != (id == "two") {
			t.Fatalf("%s: the option must fail to compile: %s", id, res)
		}
		if strings.Contains(got.NextStep, "violated invariant") {
			t.Errorf("%s: no precondition explains a kernel that never ran: %s", id, got.NextStep)
		}
		if res := string(submit(kernel(70, ", maxnreg=64"), "score").Result); !strings.Contains(res, `"COMPILE_ERROR"`) {
			t.Errorf("%s: a score must name the same failure: %s", id, res)
		}
		f.run(&rep, "finish", "--abandon")
		datasets = append(datasets, filepath.Join(f.root, "dataset"))
	}

	f.env = []string{store.SharedDatasetEnv + "=" + strings.Join(datasets, string(os.PathListSeparator))}
	f.root = filepath.Join(f.dir, "three")
	const rule = "ER-API-ROCM-ARG-MAXNREG"
	if lines := start("no-corpora", ""); !strings.Contains(lines, "["+rule+"] Avoid this: ") {
		t.Errorf("without good kernels to check it with, the rule only warns: %s", lines)
	}
	f.run(&rep, "finish", "--abandon")

	// The program runs in the folder of another project, so these kernels are those of its installation.
	inst := filepath.Join(f.dir, "installation")
	testdata, err := filepath.Abs("../../testdata")
	if err != nil {
		t.Fatal(err)
	}
	program, err := os.ReadFile(f.bin)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(inst, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(testdata, filepath.Join(inst, "testdata")); err != nil {
		t.Fatal(err)
	}
	f.bin = filepath.Join(inst, "bin", "kernel-agent-rsi")
	if err := os.WriteFile(f.bin, program, 0o755); err != nil {
		t.Fatal(err)
	}
	if lines := start("three", ""); !strings.Contains(lines, "["+rule+"] T0 rejects this: `maxnreg=` failed to compile on rocm in 2 campaign(s)") {
		t.Errorf("the first screen does not name the option: %s", lines)
	}
	if got := quick(kernel(80, ", maxnreg=64")); !strings.Contains(got, `"error_stage": "lint"`) || !strings.Contains(got, rule) {
		t.Errorf("T0 lets the option pass: %s", got)
	}
	if got := quick("# kernel(x, maxnreg=64) does not compile\n" + kernel(80, "")); strings.Contains(got, rule) || !strings.Contains(got, "PASS") {
		t.Errorf("a comment is no use of the option: %s", got)
	}
	f.run(&rep, "finish", "--abandon")

	for id, extra := range map[string]string{"held-out": `,"kb_holdout_same_task":true`, "no-rules": `,"verifier_rules_dir":"none"`} {
		if lines := start(id, extra); strings.Contains(lines, "maxnreg") {
			t.Errorf("%s: the first screen names the option: %s", id, lines)
		}
		if got := quick(kernel(80, ", maxnreg=64")); strings.Contains(got, rule) || !strings.Contains(got, "COMPILE") {
			t.Errorf("%s: %s", id, got)
		}
		f.run(&rep, "finish", "--abandon")
	}
}
