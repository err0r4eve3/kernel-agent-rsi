package main

import (
	"bufio"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// harnessScript stands in for a compiler, a checker and a timer. A kernel states its own latency, so the
// tests exercise the real CLI, queue, ledger and funnel without a GPU.
const harnessScript = `#!/bin/sh
src="$2"
case "$1" in
compile) echo "$src" >> "$(dirname "$0")/compiles.log"
  if grep -q SYNTAX_ERROR "$src"; then echo "k.c:1:1: error: expected ';'" >&2; exit 1; fi
  if grep -q TOO_MANY_REGISTERS "$src"; then echo "k.c:1:1: error: ran out of registers" >&2; exit 1; fi
  if grep -v "^#" "$src" | grep -q ", maxnreg="; then echo "KeyError: 'Keyword argument maxnreg was specified but unrecognised'" >&2; exit 1; fi
  cp "$src" "$3" ;;
check) if grep -q wrong_result "$src"; then echo "mismatch at index 3: got 1 want 2" >&2; exit 1; fi ;;
bench) if grep -q slow_bench "$src"; then sleep 1; elif [ -e "$(dirname "$0")/hold_bench" ]; then sleep 0.25; fi
  sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.1, \1.2, \1.1]/p' "$src" ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"kv","shape":[508,576],"dtype":"float16","stride":[576,1],"numel":292608,"valid_fraction":0.5,"row_length":{"max":508}}]},{"case":2,"tensors":[{"name":"kv","shape":[1],"dtype":"int32","numel":1}]}]}' ;;
esac
`

func kernelSource(latency int, extra string) string {
	return fmt.Sprintf("static const int latency_us = %d;\nint kernel_run(int a) {\n    %s\n    return a + latency_us;\n}\n", latency, extra)
}

type campaignFixture struct {
	t                         *testing.T
	bin, dir, root, spec, cfg string
	verify                    string
	env                       []string // more variables for every command
}

func newCampaignFixture(t *testing.T) *campaignFixture {
	t.Helper()
	// Workers write into the directory after the client returns, so it cannot be a t.TempDir.
	dir, err := os.MkdirTemp("", "karsi-campaign-*")
	if err != nil {
		t.Fatal(err)
	}
	f := &campaignFixture{t: t, dir: dir, bin: testCLIBin(t), root: filepath.Join(dir, "campaigns")}
	t.Cleanup(func() {
		_ = exec.Command(f.bin, "campaign", "finish", "--root", f.root, "--abandon").Run()
		_ = os.RemoveAll(dir)
	})
	// The CLI runs outside the repository, where it cannot find the verifier by itself.
	if os.Getenv("KARSI_VERIFY_BIN") == "" {
		if f.verify, err = filepath.Abs("../../target/release/karsi-verify"); err != nil {
			t.Fatal(err)
		}
	}
	_ = f.write("harness.sh", harnessScript)
	spec, err := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd:       []string{"{spec_dir}/harness.sh", "compile", "{source}", "{artifact}"},
		CheckCmd:         []string{"{spec_dir}/harness.sh", "check", "{source}"},
		BenchCmd:         []string{"{spec_dir}/harness.sh", "bench", "{source}"},
		InspectCmd:       []string{"{spec_dir}/harness.sh", "inspect", "{cases}"},
		StructuredErrors: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	f.spec = f.write("spec.json", string(spec))
	f.cfg = f.write("config.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false}`)
	return f
}

func (f *campaignFixture) write(name, content string) string {
	f.t.Helper()
	p := filepath.Join(f.dir, name)
	if err := os.WriteFile(p, []byte(content), 0o755); err != nil {
		f.t.Fatal(err)
	}
	return p
}

func (f *campaignFixture) command(args ...string) *exec.Cmd {
	cmd := exec.Command(f.bin, args...)
	cmd.Dir = f.dir
	for _, kv := range os.Environ() { // no LLM setting reaches the campaign
		if !strings.Contains(kv, "API_KEY") && !strings.HasPrefix(kv, "KARSI_LLM") && !strings.HasPrefix(kv, "KARSI_MEMORY") && !strings.HasPrefix(kv, store.SharedDatasetEnv) {
			cmd.Env = append(cmd.Env, kv)
		}
	}
	if f.verify != "" {
		cmd.Env = append(cmd.Env, "KARSI_VERIFY_BIN="+f.verify)
	}
	// A real campaign on this machine must not hold up the tests.
	cmd.Env = append(append(cmd.Env, "KARSI_GPU_LOCK_DIR="+filepath.Join(f.dir, "gpu-locks")), f.env...)
	return cmd
}

func (f *campaignFixture) try(out any, sub string, args ...string) error {
	f.t.Helper()
	cmd := f.command(append([]string{"campaign", sub, "--root", f.root}, args...)...)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	b, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("%w: %s", err, stderr.String())
	}
	if err := json.Unmarshal(b, out); err != nil {
		f.t.Fatalf("campaign %s printed invalid JSON: %v\n%s", sub, err, b)
	}
	return nil
}

func (f *campaignFixture) run(out any, sub string, args ...string) {
	f.t.Helper()
	if err := f.try(out, sub, args...); err != nil {
		f.t.Fatalf("campaign %s %v: %v", sub, args, err)
	}
}

func (f *campaignFixture) start(args ...string) search.CampaignNextView {
	f.t.Helper()
	var next search.CampaignNextView
	f.run(&next, "start", append([]string{"--campaign", "c1", "--baseline", f.write("base.c", kernelSource(100, "")), "--adapter-spec", f.spec, "--config", f.cfg}, args...)...)
	return next
}

// judged submits a source, waits for it and decodes its result into out.
func (f *campaignFixture) judged(out any, src, purpose, parent, family string) search.SubmissionReply {
	f.t.Helper()
	var rep search.SubmissionReply
	f.run(&rep, "submit", "--path", f.write("cand.c", src), "--purpose", purpose, "--parent", parent, "--family", family, "--wait")
	if rep.State != "done" {
		f.t.Fatalf("submission %s: state=%s reason=%s", rep.ID, rep.State, rep.Reason)
	}
	if err := json.Unmarshal(rep.Result, out); err != nil {
		f.t.Fatal(err)
	}
	return rep
}

func TestCampaignWithoutAnyLLM(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	next := f.start()
	if next.Parent.ID != "root" || next.Direction.Family == "" || len(next.Cases) != 2 {
		t.Fatalf("first direction: %+v", next)
	}
	if len(next.Workloads) != 2 || !strings.Contains(next.Workloads[0], "valid=50.0%") || !strings.Contains(next.Workloads[0], "stride[576 1]") || !strings.Contains(next.Workloads[0], `"max":508`) {
		t.Fatalf("workload statistics: %v", next.Workloads)
	}

	var quick map[string]any
	tried := f.judged(&quick, kernelSource(80, "a += 1;"), "quick", "root", "tiling")
	if quick["verdict"] != "PASS_FASTER" || !strings.Contains(tried.NextStep, "purpose=score") {
		t.Fatalf("quick: %v, next step %q", quick, tried.NextStep)
	}

	var won search.ScoreOutcome
	first := f.judged(&won, kernelSource(80, "a += 1;"), "score", "root", "tiling")
	if !won.Accepted || won.GainPct < 19 || won.GainPct > 21 || len(won.Cases) != 2 {
		t.Fatalf("score: %+v", won)
	}
	f.run(&next, "next")
	if next.Parent.ID != first.ID || next.Champion == nil || next.Champion.ID != first.ID {
		t.Fatalf("the next parent must be the new best %s: %+v", first.ID, next)
	}

	// Faster than the baseline, slower than the parent: both facts come back.
	f.judged(&quick, kernelSource(90, "a += 2;"), "quick", first.ID, "tiling")
	if quick["verdict"] != "PASS_SLOWER_THAN_PARENT" {
		t.Fatalf("quick against the parent: %v", quick)
	}

	// Only a comment differs: refused, and refused again when the same file comes back.
	for range 2 {
		var twin search.SubmissionReply
		f.run(&twin, "submit", "--path", f.write("twin.c", kernelSource(80, "a += 1; // again")), "--parent", "root", "--wait")
		if twin.State != "void" || !strings.Contains(twin.Reason, first.ID) {
			t.Fatalf("a copy was measured: %+v", twin)
		}
	}

	// A wrong kernel returns its diagnostic, and closes the family for this parent only.
	var wrong search.ScoreOutcome
	f.judged(&wrong, kernelSource(50, "/* wrong_result */ a += 3;"), "score", "root", "fusion")
	if wrong.Accepted || wrong.Verdict != "INCORRECT" || !strings.Contains(wrong.Diagnostic, "mismatch at index 3") {
		t.Fatalf("wrong kernel: %+v", wrong)
	}
	f.run(&next, "next")
	if len(next.FailedDirections) != 1 || next.FailedDirections[0].Family != "fusion" || next.FailedDirections[0].Status != "REFUTED_ON_OTHER_PARENT" {
		t.Fatalf("a failure on root must stay a hint on another parent: %+v", next.FailedDirections)
	}
	var broken search.ScoreOutcome
	f.judged(&broken, kernelSource(50, "SYNTAX_ERROR"), "score", "root", "fusion")
	if broken.Verdict != "COMPILE_ERROR" || !strings.Contains(broken.Diagnostic, "expected ';'") {
		t.Fatalf("broken kernel: %+v", broken)
	}

	// An ablation is timed although its result is wrong, and never becomes a candidate.
	var abl search.AblationOutcome
	ablated := f.judged(&abl, kernelSource(10, "/* wrong_result */ a += 4;"), "ablate", first.ID, "")
	if abl.Verdict != "ABLATION_TIMED" || abl.SavedPct < 85 || abl.SavedPct > 90 {
		t.Fatalf("ablation: %+v", abl)
	}
	var none search.SubmissionReply
	if err := f.try(&none, "submit", "--path", f.write("x.c", kernelSource(70, "")), "--parent", ablated.ID); err == nil {
		t.Fatal("an ablation was accepted as a parent")
	}
	f.run(&next, "next")
	if next.Champion.ID != first.ID {
		t.Fatalf("the ablation changed the best candidate: %+v", next.Champion)
	}

	var rep search.CampaignReport
	f.run(&rep, "finish")
	if rep.State != "closed" || rep.Champion == nil || rep.Champion.Champion != first.ID || rep.Champion.GainPct < 19 {
		t.Fatalf("report: %+v", rep)
	}
	var again search.CampaignReport
	f.run(&again, "finish", "--campaign", "c1")
	if again.Champion == nil || again.Champion.Champion != first.ID || again.Conclusion != rep.Conclusion {
		t.Fatalf("the report of a closed campaign changed: %+v", again)
	}
	if err := f.try(&none, "submit", "--campaign", "c1", "--path", f.write("x.c", kernelSource(70, "")), "--parent", "root"); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("a closed campaign accepted a submission: %v", err)
	}
}

type mcpClient struct {
	t   *testing.T
	cmd *exec.Cmd
	in  io.WriteCloser
	out *bufio.Reader
	id  int
}

func (f *campaignFixture) mcp(args ...string) *mcpClient {
	f.t.Helper()
	return f.serve(append([]string{"--root", filepath.Join(f.dir, "mem")}, args...)...)
}

// serve starts the MCP server without a memory directory, so that it takes the campaign's own.
func (f *campaignFixture) serve(args ...string) *mcpClient {
	f.t.Helper()
	cmd := f.command(append([]string{"mcp", "--campaign-root", f.root}, args...)...)
	in, err := cmd.StdinPipe()
	if err != nil {
		f.t.Fatal(err)
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		f.t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		f.t.Fatal(err)
	}
	f.t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })
	return &mcpClient{t: f.t, cmd: cmd, in: in, out: bufio.NewReader(out)}
}

func (c *mcpClient) request(method string, params, result any) {
	c.t.Helper()
	c.id++
	b, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": c.id, "method": method, "params": params})
	if err != nil {
		c.t.Fatal(err)
	}
	if _, err := c.in.Write(append(b, '\n')); err != nil {
		c.t.Fatal(err)
	}
	line, err := c.out.ReadBytes('\n')
	if err != nil {
		c.t.Fatal(err)
	}
	var resp struct {
		Result json.RawMessage `json:"result"`
	}
	if err := json.Unmarshal(line, &resp); err != nil {
		c.t.Fatal(err)
	}
	if err := json.Unmarshal(resp.Result, result); err != nil {
		c.t.Fatalf("%s: %v in %s", method, err, line)
	}
}

func (c *mcpClient) call(name string, args, out any) (failed string) {
	c.t.Helper()
	var res struct {
		IsError bool `json:"isError"`
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	c.request("tools/call", map[string]any{"name": name, "arguments": args}, &res)
	if res.IsError {
		return res.Content[0].Text
	}
	if err := json.Unmarshal([]byte(res.Content[0].Text), out); err != nil {
		c.t.Fatal(err)
	}
	return ""
}

func TestEvaluationSurvivesTheAgentSession(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	cand := f.write("cand.c", kernelSource(80, "int slow_bench = 1;"))
	c := f.mcp()
	var listed struct {
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	c.request("tools/list", map[string]any{}, &listed)
	var names []string
	for _, d := range listed.Tools {
		names = append(names, d.Name)
	}
	joined := " " + strings.Join(names, " ") + " "
	if len(names) != 21 || names[0] != "campaign_start" || strings.Contains(joined, " screen ") {
		t.Fatalf("default tools: %v", names)
	}
	for _, want := range []string{"campaign_restore_parent", "read_hashlines", "hw_record", "recall", "diag_resource_diff", "diag_ptxas", "diag_compiler", "diag_ir", "lint_and_check_patch", "lint"} {
		if !strings.Contains(joined, " "+want+" ") {
			t.Fatalf("default tools missing %s: %v", want, names)
		}
	}
	if msg := c.call("screen", map[string]any{"candidate_path": cand}, nil); !strings.Contains(msg, "campaign_submit") {
		t.Fatalf("screen bypasses the campaign: %q", msg)
	}
	if msg := c.call("campaign_submit", map[string]any{"path": cand, "parent_id": "root"}, nil); !strings.Contains(msg, "parent_id") {
		t.Fatalf("an unknown argument was dropped in silence: %q", msg)
	}
	var sub, dup search.SubmissionReply
	if msg := c.call("campaign_submit", map[string]any{"path": cand, "parent": "root"}, &sub); msg != "" {
		t.Fatal(msg)
	}
	if sub.State != "queued" && sub.State != "running" {
		t.Fatalf("submit must return at once: %+v", sub)
	}
	for deadline := time.Now().Add(30 * time.Second); sub.State == "queued"; {
		if time.Now().After(deadline) {
			t.Fatalf("the worker never started: %+v", sub)
		}
		if msg := c.call("campaign_result", map[string]any{"submission": sub.ID, "wait_seconds": 0}, &sub); msg != "" {
			t.Fatal(msg)
		}
		time.Sleep(15 * time.Millisecond)
	}
	if sub.State != "running" {
		t.Fatalf("the evaluation ended before the kill, so the test proves nothing: %+v", sub)
	}
	if err := c.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	_ = c.cmd.Wait()

	f.run(&sub, "result", "--submission", sub.ID, "--wait-seconds", "90")
	var score search.ScoreOutcome
	if err := json.Unmarshal(sub.Result, &score); err != nil || sub.State != "done" || !score.Accepted {
		t.Fatalf("after the session died: %+v %+v %v", sub, score, err)
	}
	if msg := f.mcp().call("campaign_submit", map[string]any{"path": cand, "parent": "root"}, &dup); msg != "" {
		t.Fatal(msg)
	}
	if dup.ID != sub.ID || dup.Created == nil || *dup.Created || dup.Budget.SubmissionsUsed != 1 {
		t.Fatalf("the same source was evaluated twice: %+v", dup)
	}
}

func TestCampaignRefusesAChangedJudge(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()
	var sub search.SubmissionReply
	f.run(&sub, "submit", "--path", f.write("cand.c", kernelSource(20, "int slow_bench = 1;")), "--parent", "root")
	f.write("harness.sh", harnessScript+"# edited while the evaluation runs\n")
	f.run(&sub, "result", "--submission", sub.ID, "--wait-seconds", "90")
	if sub.State != "void" || !strings.Contains(sub.Reason, "harness.sh") {
		t.Fatalf("a result from a changed judge counts: %+v", sub)
	}
	var next search.CampaignNextView
	f.run(&next, "next")
	if next.Champion != nil || next.Parent.ID != "root" {
		t.Fatalf("the voided candidate is still in the search: %+v", next)
	}
	episodes := func() string {
		b, err := os.ReadFile(filepath.Join(f.root, "memory", "episodes", "episodes.jsonl"))
		if err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
		return string(b)
	}
	if strings.Contains(episodes(), sub.ID) {
		t.Fatal("the voided result is in the shared memory")
	}
	if err := f.try(&sub, "submit", "--path", f.write("other.c", kernelSource(70, "")), "--parent", "root"); err == nil || !strings.Contains(err.Error(), "harness.sh") {
		t.Fatalf("submit with a changed judge: %v", err)
	}
	if err := f.try(&next, "finish"); err == nil || !strings.Contains(err.Error(), "harness.sh") {
		t.Fatalf("finish with a changed judge: %v", err)
	}
	// The judge comes back: the campaign goes on, and the same source may be submitted again.
	f.write("harness.sh", harnessScript)
	var won search.ScoreOutcome
	rep := f.judged(&won, kernelSource(20, "int slow_bench = 1;"), "score", "root", "tiling")
	if !won.Accepted {
		t.Fatalf("resubmission after the judge was restored: %+v %+v", rep, won)
	}
	if !strings.Contains(episodes(), rep.ID) {
		t.Fatal("the accepted result is missing from the shared memory")
	}

	// The judge changes during the final re-test. That re-test must not decide anything.
	f.write("hold_bench", "1")
	finished := make(chan string)
	go func() {
		out, _ := f.command("campaign", "finish", "--root", f.root).CombinedOutput()
		finished <- string(out)
	}()
	for deadline := time.Now().Add(30 * time.Second); len(next.Pending) == 0; time.Sleep(15 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the re-test did not start")
		}
		f.run(&next, "next")
	}
	f.write("harness.sh", harnessScript+"# edited during the re-test\n")
	if out := <-finished; !strings.Contains(out, "could not run") {
		t.Fatalf("a re-test with a changed judge counts: %s", out)
	}
	_ = os.Remove(filepath.Join(f.dir, "hold_bench"))
	f.write("harness.sh", harnessScript)
	var final search.CampaignReport
	f.run(&final, "finish")
	if final.State != "closed" || final.Champion == nil || final.Champion.Champion != rep.ID {
		t.Fatalf("the voided re-test cost the campaign its champion: %+v", final)
	}
}

func TestExhaustedBudgetStillConfirms(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "1", "--max-wall-seconds", "600", "--max-gpu-seconds", "600")
	var won search.ScoreOutcome
	rep := f.judged(&won, kernelSource(60, "a += 1;"), "score", "root", "tiling")
	if !rep.Budget.Exhausted {
		t.Fatalf("budget: %+v", rep.Budget)
	}
	var sub search.SubmissionReply
	if err := f.try(&sub, "submit", "--path", f.write("other.c", kernelSource(50, "a += 2;")), "--parent", "root"); err == nil || !strings.Contains(err.Error(), "budget exhausted") {
		t.Fatalf("submission beyond the budget: %v", err)
	}
	var out search.CampaignReport
	f.run(&out, "finish")
	if out.State != "closed" || out.Champion == nil || out.Champion.Champion != rep.ID {
		t.Fatalf("the re-test must not depend on the budget: %+v", out)
	}
	db, err := store.Open(filepath.Join(f.root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if edges, err := db.QueryExperienceEdges(t.Context(), "c1", "", "", 10); err != nil || len(edges) == 0 {
		t.Fatalf("a campaign with a time budget kept no experience: %v %v", edges, err)
	}
}

func TestCampaignStartNeedsARealAdapter(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("base.c", kernelSource(100, ""))
	var next search.CampaignNextView
	if err := f.try(&next, "start", "--baseline", base, "--cases", "1"); err == nil || !strings.Contains(err.Error(), "no evaluation adapter") {
		t.Fatalf("no adapter: %v", err)
	}
	synthetic, _ := json.Marshal([]string{f.bin, "adapter-synthetic"})
	if err := f.try(&next, "start", "--baseline", base, "--cases", "1", "--adapter-cmd", string(synthetic)); err == nil || !strings.Contains(err.Error(), "synthetic") {
		t.Fatalf("synthetic adapter: %v", err)
	}
	if err := f.try(&next, "start", "--baseline", base, "--adapter-spec", f.spec); err == nil || !strings.Contains(err.Error(), "cases") {
		t.Fatalf("no cases: %v", err)
	}
}

// fakeAgent works like a coding agent that dies: it submits one kernel per session, and the first session
// kills its own process group while the evaluation runs.
const fakeAgent = `#!/bin/sh
case "$1" in *"campaign_next"*) ;; *) echo "no prompt" >&2; exit 9 ;; esac
grep -q '"--no-finish"' "$2" || exit 8
n=$(cat runs 2>/dev/null || echo 0); n=$((n+1)); echo $n > runs
[ -n "$IDLE_AGENT" ] && { echo "nothing to say"; exit 1; }
printf 'static const int latency_us = %d;\nint kernel_run(int a) {\n    int step_tag = %d;\n    return a + latency_us + step_tag - step_tag;\n}\n' $((90 - 10 * n)) $n > k.c
"$KARSI_BIN" campaign submit --root "$KARSI_ROOT" --campaign c1 --path k.c --parent root || exit 7
echo '{"type":"turn.completed","usage":{"input_tokens":12,"output_tokens":3}}'
[ $n = 1 ] && kill -9 0
exit 0
`

func TestLauncherContinuesAfterADeadSession(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "2")
	agent := f.write("agent.sh", fakeAgent)
	ws := filepath.Join(f.dir, "ws")
	launch := func() (search.CampaignReport, string, error) {
		cmd := f.command("campaign", "run", "--root", f.root, "--agent", "custom", "--workspace", ws, "--max-idle-sessions", "2", "--", agent, "{prompt}", "{mcp_config}")
		cmd.Env = append(cmd.Env, "KARSI_BIN="+f.bin, "KARSI_ROOT="+f.root, "KARSI_RETRY_DELAY=1ms")
		var stderr strings.Builder
		cmd.Stderr = &stderr
		b, err := cmd.Output()
		var rep search.CampaignReport
		if len(b) > 0 {
			if jerr := json.Unmarshal(b, &rep); jerr != nil {
				t.Fatalf("report: %v\n%s", jerr, b)
			}
		}
		return rep, stderr.String(), err
	}
	rep, stderr, err := launch()
	if err != nil {
		t.Fatalf("launcher: %v\n%s", err, stderr)
	}
	if rep.State != "closed" || rep.Champion == nil || rep.Champion.GainPct < 28 || rep.Budget.SubmissionsUsed != 2 {
		t.Fatalf("report: %+v\n%s", rep, stderr)
	}
	b, err := os.ReadFile(filepath.Join(f.root, "c1", "sessions", "sessions.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var recs []session.Record
	for line := range strings.Lines(string(b)) {
		var r session.Record
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		recs = append(recs, r)
	}
	if len(recs) == 2 && recs[0].ToolPolicy != "on_demand" {
		t.Errorf("the journal must say which tool policy the session had: %s", b)
	}
	if len(recs) != 2 || recs[0].ExitCode == 0 || recs[0].Submissions != 1 || recs[1].ExitCode != 0 || !strings.Contains(string(recs[1].Usage), "12") {
		t.Fatalf("sessions: %s", b)
	}
}

// With less time left than a score takes, another session could only burn tokens: the launcher must finish instead.
func TestLauncherFinishesWhenNoScoreFits(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-wall-seconds", "600")
	var score search.ScoreOutcome
	f.judged(&score, kernelSource(80, "a += 1;"), "score", "root", "tiling")
	if !score.Accepted {
		t.Fatalf("setup: the score must be accepted: %+v", score)
	}
	db, err := store.Open(filepath.Join(f.root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	stamp := func(ago time.Duration) string { return time.Now().Add(-ago).UTC().Format(time.RFC3339Nano) }
	err = db.WithTx(t.Context(), func(c *sql.Conn) error {
		_, e1 := c.ExecContext(t.Context(), `UPDATE campaign_submissions SET started_at = ?, finished_at = ?`, stamp(300*time.Second), stamp(0))
		_, e2 := c.ExecContext(t.Context(), `UPDATE campaign_contracts SET started_at = ?`, stamp(400*time.Second))
		return errors.Join(e1, e2)
	})
	db.Close()
	if err != nil {
		t.Fatal(err)
	}
	ran := filepath.Join(f.dir, "agent-ran")
	agent := f.write("agent.sh", "#!/bin/sh\ntouch "+ran+"\n")
	var rep search.CampaignReport
	f.run(&rep, "run", "--agent", "custom", "--workspace", filepath.Join(f.dir, "ws"), "--", agent)
	if rep.State != "closed" || rep.Champion == nil {
		t.Fatalf("the launcher must re-test the champion and close: %+v", rep)
	}
	if _, err := os.Stat(ran); err == nil {
		t.Fatal("the launcher started a session although no score fits")
	}
}

func TestStopHookKeepsTheAgentAtWork(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "2")
	if err := os.MkdirAll(filepath.Join(f.root, "c1", "sessions"), 0o755); err != nil {
		t.Fatal(err)
	}
	blocks := func() bool {
		cmd := f.command("campaign", "hook", "--root", f.root, "--campaign", "c1")
		cmd.Stdin = strings.NewReader(`{"hook_event_name":"Stop"}`)
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		return strings.Contains(string(out), `"decision": "block"`)
	}
	var score search.ScoreOutcome
	for i, want := range []bool{true, true, false} {
		if got := blocks(); got != want {
			t.Fatalf("stop %d: blocked=%t, want %t: an agent without a submission is sent back twice and then released", i+1, got, want)
		}
	}
	f.judged(&score, kernelSource(80, "a += 1;"), "score", "root", "tiling")
	if !blocks() {
		t.Fatal("a submission must renew the patience of the hook")
	}
	f.judged(&score, kernelSource(70, "a += 2;"), "score", "root", "tiling")
	if blocks() {
		t.Fatal("an exhausted budget must let the agent stop")
	}
}

func TestLauncherStopsAnAgentThatDoesNothing(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-submissions", "2")
	agent := f.write("agent.sh", fakeAgent)
	cmd := f.command("campaign", "run", "--root", f.root, "--agent", "custom", "--workspace", filepath.Join(f.dir, "ws"), "--max-idle-sessions", "2", "--", agent, "{prompt}", "{mcp_config}")
	cmd.Env = append(cmd.Env, "IDLE_AGENT=1", "KARSI_RETRY_DELAY=1ms")
	out, err := cmd.CombinedOutput()
	if err == nil || !strings.Contains(string(out), "no submission in 2 sessions") {
		t.Fatalf("idle agent: %v\n%s", err, out)
	}
	var next search.CampaignNextView
	if f.run(&next, "next"); next.State != "active" {
		t.Fatalf("a failing agent closed the campaign: %s", next.State)
	}
	if log, _ := os.ReadFile(filepath.Join(f.root, "c1", "sessions", "002.log")); !strings.Contains(string(log), "nothing to say") {
		t.Fatalf("the agent output is missing from the log: %q", log)
	}
}

func TestCampaignKeepsTheOptionalSettings(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	rules := filepath.Join(f.dir, "rules")
	if err := os.Mkdir(rules, 0o755); err != nil {
		t.Fatal(err)
	}
	f.write("rules/verifier_rules.json", "[]")
	f.write("ir.txt", "define void @kernel() {\n  ret void\n}\n")
	// The first run of the profiler fails, the second one works.
	f.write("prof.sh", "#!/bin/sh\nd=$(dirname \"$0\"); [ -e \"$d/tried\" ] && echo hot_loop=93% && exit 0; touch \"$d/tried\"; exit 1\n")
	f.cfg = f.write("config.json", `{"cases":[1],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,
		"memory_root":"none","verifier_rules_dir":"rules","ir_file_path":"ir.txt",
		"profile_cmd":["/bin/sh","-c","{config_dir}/prof.sh {config_dir}/later.sh"]}`)
	next := f.start()
	if ir, err := os.ReadFile(next.BaselineIRPath); err != nil || !strings.Contains(string(ir), "@kernel") || !strings.HasPrefix(next.BaselineIRPath, f.root) {
		t.Fatalf("baseline IR %q must be a copy in the campaign directory: %v", next.BaselineIRPath, err)
	}
	var diff map[string]any
	if msg := f.mcp("c1").call("diag_ir", map[string]any{"path": next.BaselineIRPath, "control_path": next.BaselineIRPath}, &diff); msg != "" {
		t.Fatalf("diag_ir cannot read the baseline IR that campaign next names: %s", msg)
	}
	if len(next.UnsealedFiles) != 1 || filepath.Base(next.UnsealedFiles[0]) != "later.sh" {
		t.Fatalf("unsealed files: %v", next.UnsealedFiles)
	}
	var quick map[string]any
	f.judged(&quick, kernelSource(80, "a += 1;"), "quick", "root", "tiling")
	f.judged(&quick, kernelSource(80, "a += 2;"), "quick", "root", "tiling")
	f.run(&next, "next")
	if strings.Count(next.BaselineProfile, "hot_loop=93%") != 1 {
		t.Fatalf("baseline profile: %q", next.BaselineProfile)
	}
	if _, err := os.Stat(filepath.Join(f.dir, "none")); err == nil {
		t.Fatal("memory_root none became a directory")
	}
	var rep search.SubmissionReply
	for name, content := range map[string]string{"rules/verifier_rules.json": "[]", "prof.sh": ""} {
		old, err := os.ReadFile(filepath.Join(f.dir, name))
		if err != nil {
			t.Fatal(err)
		}
		f.write(name, content+"\n")
		if err := f.try(&rep, "submit", "--path", f.write("x.c", kernelSource(70, "")), "--parent", "root"); err == nil || !strings.Contains(err.Error(), filepath.Base(name)) {
			t.Fatalf("submit after a change of %s: %v", name, err)
		}
		f.write(name, string(old))
	}
}

func TestCodexGetsTheEvaluationEnvironment(t *testing.T) {
	t.Setenv("CUDA_VISIBLE_DEVICES", "3")
	t.Setenv("SOME_API_KEY", "x")
	l := &session.Launcher{Agent: "codex", Campaign: "c1", Service: &search.CampaignService{Root: "/r", WorkerCmd: []string{"/karsi"}}}
	cmd, err := l.Command("")
	if err != nil {
		t.Fatal(err)
	}
	line := strings.Join(cmd, " ")
	if !strings.Contains(line, ".env_vars=[") || !strings.Contains(line, `"CUDA_VISIBLE_DEVICES"`) || strings.Contains(line, "SOME_API_KEY") {
		t.Fatalf("codex command: %s", line)
	}
}

func TestCampaignServerDirectedQuickDualTrackHintsAndArchIsolatedRelatedEpisodes(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	epDir := filepath.Join(f.root, "memory", "episodes")
	if err := os.MkdirAll(epDir, 0o755); err != nil {
		t.Fatal(err)
	}
	seedLines := []string{
		`{"id":"ep-gfx1100-tile","family":"tiling","verdict":"GAIN","summary":"Shared tile padding fixed bank conflict and syntax macro guard","metadata":{"arch":"gfx1100"}}`,
		`{"id":"ep-sm89-tile","family":"tiling","verdict":"GAIN","summary":"L4 sm_89 tensor core swizzle","metadata":{"arch":"sm_89"}}`,
		`{"id":"ep-old-superseded","family":"tiling","verdict":"GAIN","summary":"Superseded broken measurement","metadata":{"arch":"gfx1100"}}`,
		`{"id":"ep-superseder","family":"tiling","verdict":"INCONCLUSIVE","summary":"Correction","metadata":{"arch":"gfx1100","supersedes":"ep-old-superseded"}}`,
	}
	if err := os.WriteFile(filepath.Join(epDir, "episodes.jsonl"), []byte(strings.Join(seedLines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	archPath := f.write("arch_gfx1100.json", `{"name":"gfx1100","warp_size":32}`)
	f.start("--arch-spec", archPath)

	c := f.mcp()
	callBlocks := func(name string, args any, out any) []string {
		t.Helper()
		var res struct {
			IsError bool `json:"isError"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		c.request("tools/call", map[string]any{"name": name, "arguments": args}, &res)
		if res.IsError {
			t.Fatalf("%s error: %s", name, res.Content[0].Text)
		}
		if strings.Contains(res.Content[0].Text, "<hint>") {
			t.Fatalf("%s polluted pure JSON data track with <hint>: %s", name, res.Content[0].Text)
		}
		if out != nil {
			if err := json.Unmarshal([]byte(res.Content[0].Text), out); err != nil {
				t.Fatalf("%s invalid JSON in content[0]: %v\n%s", name, err, res.Content[0].Text)
			}
		}
		texts := make([]string, len(res.Content))
		for i, blk := range res.Content {
			texts[i] = blk.Text
		}
		return texts
	}

	// 1. Server-directed quick submission finishes in a single call and returns a separate <hint> block.
	var quickWin search.SubmissionReply
	winBlocks := callBlocks("campaign_submit", map[string]any{
		"path":    f.write("fast.c", kernelSource(75, "a += 1;")),
		"parent":  "root",
		"purpose": "quick",
		"family":  "tiling",
	}, &quickWin)
	if quickWin.State != "done" {
		t.Fatalf("expected server-directed quick submit to complete in one call, got state=%s", quickWin.State)
	}
	if len(winBlocks) != 2 || !strings.Contains(winBlocks[1], "<hint>") || !strings.Contains(winBlocks[1], `purpose="score"`) {
		t.Fatalf("expected separate <hint> block promoting quick winner to score, got: %v", winBlocks)
	}

	// 2. Failed submission attaches arch-isolated effective related_episodes and a diagnostic <hint>.
	var brokenSub search.SubmissionReply
	failBlocks := callBlocks("campaign_submit", map[string]any{
		"path":    f.write("broken.c", kernelSource(70, "TOO_MANY_REGISTERS")),
		"parent":  "root",
		"purpose": "quick",
		"family":  "tiling",
	}, &brokenSub)
	if brokenSub.State != "done" {
		t.Fatalf("expected quick compile failure to finish synchronously, got state=%s", brokenSub.State)
	}
	if len(brokenSub.RelatedEpisodes) != 1 || brokenSub.RelatedEpisodes[0].ID != "ep-gfx1100-tile" {
		t.Fatalf("expected only arch-matched non-superseded ep-gfx1100-tile, got: %+v", brokenSub.RelatedEpisodes)
	}
	if len(failBlocks) != 2 || !strings.Contains(failBlocks[1], "kb_search") || !strings.Contains(failBlocks[1], "ep-gfx1100-tile") {
		t.Fatalf("expected failure <hint> with kb_search and related episode pointer, got: %v", failBlocks)
	}

	// 3. Watermark throttling: first campaign_next emits rubric <hint>; immediate repeat without new evidence is silent.
	var next1, next2 search.CampaignNextView
	b1 := callBlocks("campaign_next", map[string]any{}, &next1)
	if len(b1) != 2 || !strings.Contains(b1[1], "promote-verified-quick-winner") && !strings.Contains(b1[1], `purpose="score"`) {
		t.Fatalf("expected first campaign_next to emit rubric <hint>, got: %v", b1)
	}
	b2 := callBlocks("campaign_next", map[string]any{}, &next2)
	if len(b2) != 1 {
		t.Fatalf("expected consecutive campaign_next with unchanged evidence to throttle <hint>, got: %v", b2)
	}
}

func TestCampaignExportCLIRequiresConfirmed(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("base.c", kernelSource(100, ""))
	fast := f.write("fast.c", kernelSource(40, ""))

	var started search.CampaignNextView
	if err := f.try(&started, "start", "--campaign", "exp-cli", "--baseline", base, "--adapter-spec", f.spec, "--config", f.cfg); err != nil {
		t.Fatalf("start: %v", err)
	}
	outPath := filepath.Join(f.dir, "exported.c")
	if err := f.try(nil, "export", "--campaign", "exp-cli", "--out", outPath); err == nil {
		t.Fatalf("expected campaign export CLI to reject unconfirmed active campaign")
	}

	var sub search.SubmissionReply
	if err := f.try(&sub, "submit", "--campaign", "exp-cli", "--path", fast, "--parent", "root", "--purpose", "score", "--hypothesis", "60pct faster", "--evidence-refs", "kb:zoo-triton-fused-ops,pb:b1"); err != nil {
		t.Fatalf("submit --path/--hypothesis/--evidence-refs: %v", err)
	}
	if db, derr := store.Open(filepath.Join(f.root, "campaigns.db")); derr != nil {
		t.Fatalf("open campaigns.db: %v", derr)
	} else {
		row, gerr := db.GetSubmission(context.Background(), sub.ID)
		_ = db.Close()
		if gerr != nil || len(row.EvidenceRefs) != 2 || row.EvidenceRefs[0] != "kb:zoo-triton-fused-ops" || row.EvidenceRefs[1] != "pb:b1" {
			t.Fatalf("expected CLI --evidence-refs persisted in SQLite, err=%v got=%+v", gerr, row.EvidenceRefs)
		}
	}
	var waited search.SubmissionReply
	if err := f.try(&waited, "result", "--campaign", "exp-cli", "--submission", sub.ID, "--wait"); err != nil {
		t.Fatalf("result --wait alias: %v", err)
	}

	var fin search.CampaignReport
	if err := f.try(&fin, "finish", "--campaign", "exp-cli"); err != nil {
		t.Fatalf("finish: %v", err)
	}
	if fin.Champion == nil || fin.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED champion, got %+v", fin)
	}

	var exp search.CampaignExportReply
	if err := f.try(&exp, "export", "--campaign", "exp-cli", "--out", outPath); err != nil {
		t.Fatalf("export CONFIRMED campaign: %v", err)
	}
	if exp.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED export reply, got %+v", exp)
	}
	got, err := os.ReadFile(outPath)
	if err != nil || !strings.Contains(string(got), "latency_us = 40") {
		t.Fatalf("expected exported winner source on disk, err=%v got=%s", err, string(got))
	}
}

func TestLauncherSessionLockOpenErrorNotReportedAsHeld(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root bypasses directory mode 0555")
	}
	root := t.TempDir()
	sessDir := filepath.Join(root, "camp-ro", "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(sessDir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(sessDir, 0o755) })
	l := &session.Launcher{
		Service:  &search.CampaignService{Root: root},
		Campaign: "camp-ro",
	}
	err := l.RunSingleWorker(context.Background(), 1)
	if err == nil {
		t.Fatal("expected error opening lock in read-only sessions dir")
	}
	if strings.Contains(err.Error(), "another launcher already runs") {
		t.Fatalf("read-only dir misreported as held lock: %v", err)
	}
}
