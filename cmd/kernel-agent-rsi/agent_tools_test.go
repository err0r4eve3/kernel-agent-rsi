package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// scopedCampaign starts campaign c1 with its own memory, knowledge base, hardware spec, lint policy and
// protected patterns, next to a second active campaign without them. A tool that looks at the default
// directories or at the wrong campaign then gives a visibly different answer.
func scopedCampaign(t *testing.T) *campaignFixture {
	t.Helper()
	f := newCampaignFixture(t)
	raw, err := os.ReadFile("../../hardware/profiles/nvidia-l4-sm89.json")
	if err != nil {
		t.Fatal(err)
	}
	var profile struct {
		ArchSpec json.RawMessage `json:"arch_spec"`
	}
	if err := json.Unmarshal(raw, &profile); err != nil {
		t.Fatal(err)
	}
	plain := f.cfg
	f.run(new(search.CampaignNextView), "start", "--campaign", "c2", "--baseline", f.write("base2.c", kernelSource(100, "")), "--adapter-spec", f.spec, "--config", plain)
	if err := os.MkdirAll(filepath.Join(f.dir, "mykb"), 0o755); err != nil {
		t.Fatal(err)
	}
	f.write("mykb/only-here.md", "---\nid: only-here\ntitle: Only here\ntags: [base, tiling]\narch: [sm_89]\nbackend: generic\n---\n# Only here\nbase tiling kernel fusion.\n")
	f.cfg = f.write("scoped.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false,
		"memory_root":"mymem","arch_spec":`+string(profile.ArchSpec)+`,"lint_policy":{"language":"c","target_warp_size":64},"protected_patterns":["SECRET_KNOB"]}`)
	f.start("--kb-dir", "mykb")
	return f
}

func callText(t *testing.T, c *mcpClient, name string, args any) string {
	t.Helper()
	var out json.RawMessage
	if failed := c.call(name, args, &out); failed != "" {
		return "ERROR " + failed
	}
	return string(out)
}

func TestAgentToolsWorkOnTheCampaignTheyServe(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)
	// The server opens its memory before any submission exists, as it does in an agent session.
	c := f.serve("--tools", "all", "c1")
	if got := callText(t, c, "recall", map[string]any{"query": "tiling_smem"}); got != `{"hits":[]}` {
		t.Errorf("recall without a match: %s, want an empty list", got)
	}

	if got := callText(t, c, "kb_get", map[string]any{"id": "only-here"}); !strings.Contains(got, "tiling kernel fusion") {
		t.Errorf("kb_get does not read the campaign's knowledge base: %s", got)
	}
	if got := callText(t, c, "kb_search", map[string]any{"query": "tiling"}); !strings.Contains(got, "only-here") {
		t.Errorf("kb_search does not read the campaign's knowledge base: %s", got)
	}

	log := func(regs string) string {
		return "ptxas info    : Compiling entry function 'k' for 'sm_89'\nptxas info    : Used " + regs + " registers, 0 bytes smem, 320 bytes cmem[0]\n"
	}
	diff := callText(t, c, "diag_resource_diff", map[string]any{"control_stderr": log("20"), "candidate_stderr": log("200"), "threads_per_block": 256})
	if !strings.Contains(diff, "occupancy") || regexp.MustCompile(`"[a-z_]*occupancy[a-z_]*pct": ?(null|0[,}])`).MatchString(diff) {
		t.Errorf("diag_resource_diff has no occupancy for a campaign with an arch spec: %s", diff)
	}

	shuffle := map[string]any{"domain": "kernel", "content": "float f(float v){ return __shfl_down_sync(0xffffffffu, v, 16); }"}
	own := callText(t, c, "lint", shuffle)
	other := callText(t, f.serve("--tools", "all", "c2"), "lint", shuffle)
	if strings.HasPrefix(own, "ERROR") || strings.HasPrefix(other, "ERROR") {
		t.Fatalf("lint returned tool error instead of policy verdict: own=%s other=%s", own, other)
	}
	var ownLint, otherLint struct {
		Passed       bool `json:"passed"`
		ErrorCount   int  `json:"error_count"`
		WarningCount int  `json:"warning_count"`
		Diagnostics  []struct {
			RuleID string `json:"rule_id"`
		} `json:"diagnostics"`
	}
	if err := json.Unmarshal([]byte(own), &ownLint); err != nil {
		t.Fatalf("decode own lint JSON: %v (%s)", err, own)
	}
	if err := json.Unmarshal([]byte(other), &otherLint); err != nil {
		t.Fatalf("decode other lint JSON: %v (%s)", err, other)
	}
	if own == other || ownLint.WarningCount+ownLint.ErrorCount == 0 || len(ownLint.Diagnostics) == 0 || otherLint.WarningCount+otherLint.ErrorCount != 0 || len(otherLint.Diagnostics) != 0 {
		t.Errorf("lint ignores the campaign's lint policy (want c1 warp64 diagnostics, c2 clean): own=%s other=%s", own, other)
	}

	k := f.write("k.c", strings.Replace(kernelSource(100, ""), "int kernel_run", "#define BLOCK 64\nint kernel_run", 1))
	for name, args := range map[string]map[string]any{
		"number":  {"path": k, "param_overrides": map[string]any{"BLOCK": 256}},
		"rewrite": {"path": k, "candidate_source": strings.Replace(kernelSource(5, ""), "int kernel_run", "#define BLOCK 64\nint kernel_run", 1)},
	} {
		if got := callText(t, c, "lint_and_check_patch", args); strings.HasPrefix(got, "ERROR") {
			t.Errorf("lint_and_check_patch refuses a %s that campaign_submit accepts: %s", name, got)
		}
	}
	secret := map[string]any{"path": k, "edits": []map[string]any{{"search": "#define BLOCK 64", "replace": "#define BLOCK 64\n#define SECRET_KNOB 1"}}}
	if got := callText(t, c, "lint_and_check_patch", secret); !strings.Contains(got, "SECRET_KNOB") {
		t.Errorf("lint_and_check_patch ignores the campaign's protected patterns: %s", got)
	}
	if got := callText(t, c, "hw_get", map[string]any{"arch": "zzz", "strict": true}); !strings.HasPrefix(got, "ERROR") || strings.Contains(got, `\\\"`) {
		t.Errorf("hw_get strict miss must return a single-encoded error, got: %s", got)
	}

	var rep search.SubmissionReply
	submit := map[string]any{"path": k, "parent": "root", "purpose": "score", "family": "tiling_smem", "wait_seconds": 60,
		"edits": []map[string]any{{"search": "latency_us = 100", "replace": "latency_us = 80"}}}
	if failed := c.call("campaign_submit", submit, &rep); failed != "" || rep.State != "done" {
		t.Fatalf("submit: %s %+v", failed, rep)
	}
	// Another process, the campaign worker, writes the episode, a moment after it reports the result.
	for _, q := range []string{"tiling_smem", rep.ID} {
		got := ""
		for end := time.Now().Add(10 * time.Second); time.Now().Before(end); time.Sleep(50 * time.Millisecond) {
			if got = callText(t, c, "recall", map[string]any{"query": q}); got != `{"hits":[]}` {
				break
			}
		}
		if !strings.Contains(got, "tiling_smem") {
			t.Errorf("recall %q does not find this campaign's own submission: %s", q, got)
		}
	}

	var frictions json.RawMessage
	if err := f.try(&frictions, "friction", "--list", "--campaign", "c1"); err != nil {
		t.Fatalf("friction --list --campaign c1 failed: %v", err)
	}
	if strings.Contains(string(frictions), "SECRET_KNOB") {
		t.Errorf("a negative verdict of a lint tool counts as a broken tool: %s", frictions)
	}
}

func TestAgentToolsRefuseACampaignTheyCannotRead(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)
	k := f.write("k.c", kernelSource(100, ""))
	log := "ptxas info    : Compiling entry function 'k' for 'sm_89'\nptxas info    : Used 20 registers, 0 bytes smem, 320 bytes cmem[0]\n"
	calls := map[string]map[string]any{
		"lint":                 {"domain": "kernel", "content": "int x;"},
		"lint_and_check_patch": {"path": k, "candidate_source": kernelSource(5, "")},
		"diag_resource_diff":   {"control_stderr": log, "candidate_stderr": log},
		"profile_analyze":      {"backend": "msprof", "parse_file": f.write("p.json", "{}")},
		"kb_search":            {"query": "tiling"},
		"screen":               {"control_path": k, "candidate_path": k, "cases": []int{1}},
	}
	bound, unbound := f.serve("--tools", "all", "c1"), f.serve("--tools", "all", "--kb-dir", "mykb")
	for name, args := range calls {
		if got := callText(t, unbound, name, args); !strings.Contains(got, "several campaigns are active") {
			t.Errorf("%s answers without knowing which campaign is meant: %s", name, got)
		}
		args["campaign"] = "typo"
		if got := callText(t, bound, name, args); !strings.HasPrefix(got, "ERROR") || !strings.Contains(got, "typo") {
			t.Errorf("%s answers for a campaign that does not exist: %s", name, got)
		}
	}
	if got := callText(t, unbound, "hw_get", map[string]any{"arch": "sm_89"}); strings.Contains(got, "several campaigns") {
		t.Errorf("hw_get needs no campaign: %s", got)
	}

	empty := newCampaignFixture(t)
	if got := callText(t, empty.serve("--tools", "all"), "lint", map[string]any{"domain": "kernel", "content": "int x;"}); strings.HasPrefix(got, "ERROR") && strings.Contains(got, "campaign") {
		t.Errorf("lint does not work outside a campaign: %s", got)
	}
}

func TestSpentBudgetUnderTheLauncherNamesNoForbiddenTool(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "1")
	c := f.serve("--no-finish")
	k := f.write("k.c", kernelSource(100, ""))
	submit := func(us string) string {
		return callText(t, c, "campaign_submit", map[string]any{"path": k, "parent": "root", "purpose": "score", "family": "x", "wait_seconds": 60,
			"edits": []map[string]any{{"search": "latency_us = 100", "replace": "latency_us = " + us}}})
	}
	first := submit("80")
	if strings.HasPrefix(first, "ERROR") {
		t.Fatalf("expected first submission within budget=1 to succeed, got: %s", first)
	}
	var firstRep search.SubmissionReply
	if err := json.Unmarshal([]byte(first), &firstRep); err != nil || firstRep.State != "done" {
		t.Fatalf("expected first submission to finish with state=done, err=%v got=%s", err, first)
	}
	second := submit("70")
	if !strings.HasPrefix(second, "ERROR") || !strings.Contains(strings.ToLower(second), "budget") {
		t.Fatalf("expected second submission beyond max-submissions=1 to fail with budget exhaustion, got: %s", second)
	}
	next := callText(t, c, "campaign_next", map[string]any{})
	if strings.HasPrefix(next, "ERROR") {
		t.Fatalf("expected campaign_next after budget exhaustion to succeed, got: %s", next)
	}
	for _, got := range []string{first, second, next} {
		if strings.Contains(got, "campaign_finish") {
			t.Errorf("the agent is told to call campaign_finish, which this server refuses: %s", got)
		}
	}
}

func TestCampaignSubmitRefusesAnUnknownProfiler(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	err := f.try(new(search.SubmissionReply), "submit", "--path", f.write("k.c", kernelSource(80, "")), "--parent", "root", "--purpose", "quick", "--profile", "--profiler-backend", "foo")
	if err == nil || !strings.Contains(err.Error(), "foo") {
		t.Errorf("an unknown profiler backend was accepted: %v", err)
	}
}

var (
	cliCommand = regexp.MustCompile("(?:^|[^\\w/-])((?:" + strings.Join([]string{
		"memory", "rsi", "bench", "campaign", "hw", "diag", "queue", "kb", "lint", "profile", "screen", "sweep", "doctor", "init", "mcp",
	}, "|") + ")(?: +[a-z][a-z0-9-]*)?)((?: +[^`|;&\\n]*)?)")
	quotedSubcommand = regexp.MustCompile("`(?:kernel-agent-rsi )?(memory|rsi|bench|campaign|hw|diag|queue|kb) ([a-z][a-z0-9-]+)[` ]")
	cliFlag          = regexp.MustCompile(`(?:^|\s)--([a-z][\w-]*)`)
	helpFlag         = regexp.MustCompile(`(?m)^\s+-{1,2}([a-z][\w-]*)`)
	ownBinary        = regexp.MustCompile(`kernel-agent-rsi["` + "`" + `]? +(.*)`)
)

// helpFlags returns the flags that the real command prints, and nil when the command does not exist.
func helpFlags(bin, dir string, cmd []string) []string {
	c := exec.Command(bin, append(slices.Clone(cmd), "--help")...)
	c.Dir = dir
	out, _ := c.CombinedOutput()
	if bytes.Contains(bytes.ToLower(out), []byte("unknown")) {
		return nil
	}
	flags := []string{"help"}
	for _, m := range helpFlag.FindAllSubmatch(out, -1) {
		flags = append(flags, string(m[1]))
	}
	return flags
}

// checkCommands reports each flag in text that the command in front of it does not have.
func checkCommands(t *testing.T, bin, dir, where, text string, cache map[string][]string) int {
	t.Helper()
	n := 0
	text = regexp.MustCompile(`\\\n\s*`).ReplaceAllString(text, " ")
	for _, m := range quotedSubcommand.FindAllStringSubmatch(text, -1) {
		key := m[1] + " " + m[2]
		if _, ok := cache[key]; !ok {
			cache[key] = helpFlags(bin, dir, []string{m[1], m[2]})
		}
		if cache[key] == nil {
			t.Errorf("%s: the command `%s` does not exist", where, key)
		}
	}
	for _, line := range strings.Split(text, "\n") {
		own := ownBinary.FindStringSubmatch(line)
		if own == nil || strings.Contains(line, "claude mcp add") {
			continue
		}
		m := cliCommand.FindStringSubmatch(own[1])
		if m == nil || !strings.HasPrefix(own[1], m[1]) {
			continue
		}
		cmd := strings.Fields(m[1])
		args, _, _ := strings.Cut(m[2], " -- ") // what follows belongs to another program
		used := cliFlag.FindAllStringSubmatch(args, -1)
		if len(used) == 0 {
			continue
		}
		n++
		key := strings.Join(cmd, " ")
		if _, ok := cache[key]; !ok {
			cache[key] = helpFlags(bin, dir, cmd)
		}
		for _, u := range used {
			if !slices.Contains(cache[key], u[1]) {
				t.Errorf("%s: `%s` has no flag --%s", where, key, u[1])
			}
		}
	}
	return n
}

// TestDocumentedCommandsExist runs --help of every command that the docs, skills, knowledge cards, examples
// and the program's own messages tell a reader to run.
func TestDocumentedCommandsExist(t *testing.T) {
	t.Parallel()
	bin, dir, root := testCLIBin(t), t.TempDir(), "../.."
	cache, n := map[string][]string{}, 0
	for _, top := range []string{"README.md", "README.zh-CN.md", "CLAUDE.md", "docs", "skills", "kb", "examples", "scripts", "cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(root, top), func(p string, d os.DirEntry, err error) error {
			ext := filepath.Ext(p)
			if err != nil || d.IsDir() || !slices.Contains([]string{".md", ".sh", ".json", ".go"}, ext) ||
				strings.HasSuffix(p, "_test.go") || filepath.Base(p) == "decisions.md" { // the log of decisions keeps old commands
				return err
			}
			b, err := os.ReadFile(p)
			if err == nil {
				n += checkCommands(t, bin, dir, strings.TrimPrefix(p, root+"/"), string(b), cache)
			}
			return err
		})
		if err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
	}
	if n < 20 {
		t.Errorf("found only %d commands; the search pattern no longer fits the docs", n)
	}
}

// TestShadowCampaignCommandsExist records the commands of the shadow evaluator and compares their flags
// with the real CLI, which otherwise first meets them in a long GPU run.
func TestShadowCampaignCommandsExist(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	fake := filepath.Join(dir, "fake")
	script := `#!/bin/sh
echo "kernel-agent-rsi $*" >> "` + dir + `/calls"
if [ "$2" = run ]; then mkdir -p "$4/$6/sessions"; echo '{}' > "$4/$6/sessions/sessions.jsonl"; echo '{"state":"open"}'; else echo '{"state":"closed"}'; fi
`
	if err := os.WriteFile(fake, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	eval := harness.NewShadowCampaignEvaluator(harness.ShadowCampaignConfig{BinaryPath: fake, KBDir: "kb", Model: "m", ArchSpecPath: "a.json",
		LintPolicyPath: "l.json", ProxyUpstream: "http://localhost", TaskSpecs: map[string]harness.ShadowTaskSpec{"t": {BaselinePath: "b.c", AdapterSpec: "s.json", OptimizeJSON: "o.json"}}})
	if _, err := eval(context.Background(), "candidate", dir, harness.Tree{}, []harness.HarnessEvalTask{{ID: "t"}}); err != nil {
		t.Fatal(err)
	}
	calls, err := os.ReadFile(filepath.Join(dir, "calls"))
	if err != nil {
		t.Fatal(err)
	}
	if n := checkCommands(t, testCLIBin(t), dir, "shadow evaluator", string(calls), map[string][]string{}); n != 3 {
		t.Errorf("checked %d commands, want start, run and finish:\n%s", n, calls)
	}
}

func TestAgentToolsUnboundDynamicScopeAndNoCrossTalk(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)
	unbound := f.serve("--tools", "campaign")

	// Unbound focused server offers hw_record.
	var toolsResp struct {
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	unbound.request("tools/list", nil, &toolsResp)
	hasHWRecord := false
	for _, tl := range toolsResp.Tools {
		if tl.Name == "hw_record" {
			hasHWRecord = true
			break
		}
	}
	if !hasHWRecord {
		t.Fatalf("focused MCP server must expose hw_record")
	}

	// Ambiguous calls without campaign must fail and must NOT write into c2.
	ambigCalls := map[string]map[string]any{
		"recall":    {"query": "tiling"},
		"kb_get":    {"id": "only-here"},
		"kb_search": {"query": "tiling"},
		"hw_record": {"profile_id": "test-prof", "kind": "finding", "summary": "cliff"},
		"diag_ir":   {"ir_text": "fma.rn.f32 %f1, %f2, %f3, %f4;"},
	}
	for name, args := range ambigCalls {
		got := callText(t, unbound, name, args)
		if !strings.Contains(got, "several campaigns are active") {
			t.Errorf("%s without campaign did not reject ambiguity: %s", name, got)
		}
	}
	if _, err := os.Stat(filepath.Join(f.root, "c2", "diag_ir_events.jsonl")); err == nil {
		t.Fatalf("ambiguous diag_ir polluted c2/diag_ir_events.jsonl")
	}
	if _, err := os.Stat(filepath.Join(f.root, "c2", "active_context_refs.json")); err == nil {
		t.Fatalf("ambiguous calls polluted c2/active_context_refs.json")
	}

	// Explicit campaign="c1" routes kb_get, kb_search, recall, hw_record, and diag_ir strictly to c1.
	if got := callText(t, unbound, "kb_get", map[string]any{"campaign": "c1", "id": "only-here"}); !strings.Contains(got, "tiling kernel fusion") {
		t.Errorf("dynamic kb_get failed for c1: %s", got)
	}
	if got := callText(t, unbound, "kb_search", map[string]any{"campaign": "c1", "query": "tiling"}); !strings.Contains(got, "only-here") {
		t.Errorf("dynamic kb_search failed for c1: %s", got)
	}
	if got := callText(t, unbound, "recall", map[string]any{"campaign": "c1", "query": "missing"}); got != `{"hits":[]}` {
		t.Errorf("dynamic recall failed for c1: %s", got)
	}
	if got := callText(t, unbound, "diag_ir", map[string]any{"campaign": "c1", "ir_text": "fma.rn.f32 %f1, %f2, %f3, %f4;", "format": "ptx"}); strings.HasPrefix(got, "ERROR") {
		t.Errorf("dynamic diag_ir failed for c1: %s", got)
	}
	if got := callText(t, unbound, "hw_record", map[string]any{"campaign": "c1", "profile_id": "c1-custom", "kind": "finding", "summary": "smem cliff at 48KB", "status": "tentative"}); strings.HasPrefix(got, "ERROR") {
		t.Errorf("dynamic hw_record failed for c1: %s", got)
	}
	if got := callText(t, unbound, "hw_get", map[string]any{"campaign": "c1", "profile_id": "c1-custom"}); !strings.Contains(got, "smem cliff at 48KB") {
		t.Errorf("dynamic hw_get did not read finding written to c1 memory: %s", got)
	}
	if _, err := os.Stat(filepath.Join(f.root, "c1", "diag_ir_events.jsonl")); err != nil {
		t.Fatalf("expected c1/diag_ir_events.jsonl to be written: %v", err)
	}
	if _, err := os.Stat(filepath.Join(f.root, "c2", "diag_ir_events.jsonl")); err == nil {
		t.Fatalf("scoped diag_ir for c1 polluted c2/diag_ir_events.jsonl")
	}
	refsBytes, err := os.ReadFile(filepath.Join(f.root, "c1", "active_context_refs.json"))
	if err != nil {
		t.Fatalf("expected c1/active_context_refs.json: %v", err)
	}
	for _, want := range []string{"kb:only-here", "diag_ir:ptx", "hw_record:c1-custom", "hw_get:c1-custom"} {
		if !strings.Contains(string(refsBytes), want) {
			t.Errorf("c1 active_context_refs.json missing %q: %s", want, refsBytes)
		}
	}
	if _, err := os.Stat(filepath.Join(f.root, "c2", "active_context_refs.json")); err == nil {
		t.Fatalf("scoped tool calls for c1 polluted c2/active_context_refs.json")
	}
}

func TestCLIFallbackHooksScopeRatchetRulesAndTrace(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	kbDir := filepath.Join(f.dir, "mykb")
	if err := os.MkdirAll(kbDir, 0o755); err != nil {
		t.Fatal(err)
	}
	f.write("mykb/keep-card.md", "---\nid: keep-card\ntitle: Keep Card\ntags: [tiling]\narch: [sm_89]\nbackend: generic\n---\n# Keep Card\ntiling keep card.\n")
	f.write("mykb/drop-card.md", "---\nid: drop-card\ntitle: Drop Card\ntags: [tiling]\narch: [sm_89]\nbackend: generic\n---\n# Drop Card\ntiling drop card.\n")
	rsiDir := filepath.Join(f.root, "rsi")
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rsiDir, "ratchet_evicted.json"), []byte(`[{"id":"drop-card","trials":4,"passes":0}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rsiDir, "verifier_rules.json"), []byte(`[{"id":"ban_custom_hack","pattern":"FORBIDDEN_HACK_TOKEN","severity":"error","description":"banned hack token"}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	rawProf, err := os.ReadFile("../../hardware/profiles/nvidia-l4-sm89.json")
	if err != nil {
		t.Fatal(err)
	}
	var prof struct {
		ArchSpec json.RawMessage `json:"arch_spec"`
	}
	if err := json.Unmarshal(rawProf, &prof); err != nil {
		t.Fatal(err)
	}
	f.cfg = f.write("cli.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false,"memory_root":"mymem","arch_spec":`+string(prof.ArchSpec)+`}`)
	f.start("--kb-dir", "mykb")

	runCLI := func(args ...string) (string, error) {
		cmd := exec.Command(testCLIBin(t), args...)
		cmd.Dir = f.dir
		cmd.Env = append(os.Environ(), "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN_ROOT="+f.root)
		if f.verify != "" {
			cmd.Env = append(cmd.Env, "KARSI_VERIFY_BIN="+f.verify)
		}
		out, err := cmd.CombinedOutput()
		return string(out), err
	}

	// 1. kb search applies campaign kb_dir and ratchet_evicted.json, recording refs.
	out, err := runCLI("kb", "search", "tiling")
	if err != nil {
		t.Fatalf("cli kb search failed: %v\n%s", err, out)
	}
	if !strings.Contains(out, "keep-card") || strings.Contains(out, "drop-card") {
		t.Fatalf("cli kb search did not apply ratchet filter: %s", out)
	}

	// 2. lint kernel enforces evolved verifier_rules.json from active campaign scope, and --help prints usage instead of opening "--help".
	if helpOut, helpErr := runCLI("lint", "kernel", "--help"); helpErr != nil || !strings.Contains(helpOut, "usage: lint") {
		t.Fatalf("cli lint kernel --help should print usage and exit 0: err=%v out=%s", helpErr, helpOut)
	}
	badKernel := f.write("bad.cu", "int main() { /* FORBIDDEN_HACK_TOKEN */ return 0; }\n")
	lintOut, lintErr := runCLI("lint", "kernel", badKernel)
	if lintErr == nil || !strings.Contains(lintOut, "ban_custom_hack") {
		t.Fatalf("cli lint kernel did not enforce evolved verifier rule: err=%v out=%s", lintErr, lintOut)
	}

	// 3. diag ir appends to active campaign diag_ir_events.jsonl.
	irFile := f.write("cand.ptx", "fma.rn.f32 %f1, %f2, %f3, %f4;\n")
	irOut, irErr := runCLI("diag", "ir", "--file", irFile, "--format", "ptx")
	if irErr != nil {
		t.Fatalf("cli diag ir failed: %v\n%s", irErr, irOut)
	}
	if _, serr := os.Stat(filepath.Join(f.root, "c1", "diag_ir_events.jsonl")); serr != nil {
		t.Fatalf("expected cli diag ir to write c1/diag_ir_events.jsonl: %v", serr)
	}
	refsBytes, rerr := os.ReadFile(filepath.Join(f.root, "c1", "active_context_refs.json"))
	if rerr != nil {
		t.Fatalf("expected c1/active_context_refs.json: %v", rerr)
	}
	if !strings.Contains(string(refsBytes), `"kb_hit:keep-card"`) || strings.Contains(string(refsBytes), `"kb:keep-card"`) || !strings.Contains(string(refsBytes), "diag_ir:cand.ptx") {
		t.Fatalf("expected CLI attribution refs in active_context_refs.json, got: %s", refsBytes)
	}
}

func TestCompilerDiagToolsBelongToACampaign(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)
	all := f.serve("--tools", "all")
	for name, stderr := range map[string]string{"diag_ptxas": "ptxas info : Used 12 registers, 0 bytes cmem[0]", "diag_compiler": "a.cu(1): error: x"} {
		if got := callText(t, all, name, map[string]any{"stderr": stderr}); !strings.Contains(got, "several campaigns are active") {
			t.Errorf("%s dropped its attribution in silence: %s", name, got)
		}
		if got := callText(t, all, name, map[string]any{"stderr": stderr, "campaign": "c1"}); strings.HasPrefix(got, "ERROR") {
			t.Errorf("%s: %s", name, got)
		}
		refs, err := os.ReadFile(filepath.Join(f.root, "c1", "active_context_refs.json"))
		if err != nil || !strings.Contains(string(refs), "diag:"+name) {
			t.Errorf("%s left no trace in c1: %s err=%v", name, refs, err)
		}
	}
}

func TestCLIRefusesAnUnknownCampaignAndScreensWithEvolvedRules(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)
	run := func(campaign string, args ...string) (string, error) {
		cmd := f.command(args...)
		cmd.Env = append(cmd.Env, "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN="+campaign)
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	ctrl, good := f.write("a.c", kernelSource(100, "")), f.write("good.c", kernelSource(80, ""))
	if out, err := run("typo", "lint", "kernel", good); err == nil || !strings.Contains(out, "KARSI_CAMPAIGN=typo") {
		t.Errorf("an unknown campaign was ignored: err=%v %s", err, out)
	}
	if out, err := run("", "lint", "kernel", good); err != nil {
		t.Errorf("lint must work without a named campaign: %v %s", err, out)
	}

	if err := os.MkdirAll(filepath.Join(f.root, "rsi"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(f.root, "rsi", "verifier_rules.json"), []byte(`[{"id":"ban_custom_hack","pattern":"FORBIDDEN_HACK_TOKEN","severity":"error","description":"banned"}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	bad := f.write("bad.c", kernelSource(80, "int FORBIDDEN_HACK_TOKEN = 0;"))
	screen := func(cand string) string {
		out, err := run("", "screen", "--compile-only", "--control", ctrl, "--candidate", cand, "--cases", "1", "--adapter-spec", f.spec, "--output-dir", filepath.Join(f.dir, "out"))
		if err != nil {
			t.Fatalf("screen: %v %s", err, out)
		}
		return out
	}
	if out := screen(bad); !strings.Contains(out, "ban_custom_hack") || !strings.Contains(out, `"passed": false`) {
		t.Errorf("screen let a banned source through: %s", out)
	}
	if out := screen(good); !strings.Contains(out, `"stage_reached": "COMPILE_ONLY"`) {
		t.Errorf("screen rejected a good source: %s", out)
	}
	space := f.write("space.json", `{"params":{"latency_us":["70"]}}`)
	out, err := run("", "autotune", "--template", bad, "--tune-space", space, "--control", ctrl, "--cases", "1", "--adapter-spec", f.spec, "--output-dir", filepath.Join(f.dir, "tune"))
	if err != nil || !strings.Contains(out, "REJECTED_T0") {
		t.Errorf("autotune let a banned source through: err=%v %s", err, out)
	}
}

func TestDisabledMemoryRootIsNotADirectory(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.cfg = f.write("off.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false,"memory_root":"disabled"}`)
	f.start()
	got := callText(t, f.serve("--tools", "campaign"), "hw_record", map[string]any{"campaign": "c1", "profile_id": "p1", "kind": "finding", "summary": "cliff", "status": "tentative"})
	if !strings.HasPrefix(got, "ERROR ") || !strings.Contains(got, "memory store not configured") {
		t.Fatalf("expected disabled hw_record error, got %s", got)
	}
	for _, forbidden := range []string{filepath.Join(f.dir, "disabled"), filepath.Join(f.root, "memory", "hardware", "p1.json")} {
		if _, err := os.Stat(forbidden); err == nil {
			t.Fatalf("disabled memory_root must not create or write %s", forbidden)
		}
	}
	cmd := f.command("hw", "record", "--id", "p1", "--finding", "cliff", "--status", "tentative")
	cmd.Env = append(cmd.Env, "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN=c1")
	if out, err := cmd.CombinedOutput(); err == nil || !strings.Contains(string(out), "disabled") {
		t.Fatalf("CLI hw record with disabled memory_root should fail closed, err=%v out=%s", err, out)
	}
	if _, err := os.Stat(filepath.Join(f.root, "memory", "hardware", "p1.json")); err == nil {
		t.Fatalf("CLI hw record polluted default memory dir")
	}
}
