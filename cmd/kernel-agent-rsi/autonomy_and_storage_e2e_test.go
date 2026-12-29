package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestStorageFiveDomainTopologyAndZeroTrackedKarsi(t *testing.T) {
	t.Parallel()
	bin := testCLIBin(t)
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	if _, serr := os.Stat(filepath.Join(repoRoot, ".git")); serr == nil {
		out, gerr := exec.Command("git", "-C", repoRoot, "ls-files", ".karsi").Output()
		if gerr != nil {
			t.Fatalf("git ls-files .karsi: %v", gerr)
		}
		if strings.TrimSpace(string(out)) != "" {
			t.Fatalf("expected zero git-tracked files under .karsi/, got:\n%s", string(out))
		}
	}

	tmp := t.TempDir()
	karsiRoot := filepath.Join(tmp, ".karsi")
	memDir := store.MemoryDir(karsiRoot)
	verifyBin, _ := filepath.Abs("../../target/release/karsi-verify")

	baseEnv := append(os.Environ(), "KARSI_ROOT="+karsiRoot, "KARSI_GPU_LOCK_DIR="+filepath.Join(tmp, "locks"))
	if verifyBin != "" {
		baseEnv = append(baseEnv, "KARSI_VERIFY_BIN="+verifyBin)
	}

	// 1. Run doctor and check structured 5-domain topology.
	docCmd := exec.Command(bin, "doctor", "--gpu", "noop")
	docCmd.Dir = repoRoot
	docCmd.Env = baseEnv
	docOut, err := docCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("doctor failed: %v\n%s", err, string(docOut))
	}
	var drep doctorReport
	if err := json.Unmarshal(docOut, &drep); err != nil {
		t.Fatalf("decode doctor report: %v\n%s", err, string(docOut))
	}
	if drep.Topology.Records.CampaignsDB != store.CampaignsDBPath(karsiRoot) ||
		drep.Topology.Contracts.ContractsDir != store.ContractsDir(karsiRoot) ||
		drep.Topology.Indexes.MemoryIndexCacheDir != store.MemoryIndexCacheDir(karsiRoot) ||
		drep.Topology.LintAndRSI.EnforcersPath != store.EnforcersPath(karsiRoot) ||
		drep.Topology.LintAndRSI.VerifierRulesPath != store.VerifierRulesPath(karsiRoot) {
		t.Fatalf("unexpected doctor topology: %+v", drep.Topology)
	}

	// 2. Write and read back L2 episode, centralized index, and enforcer registry across CLI subprocesses.
	runCLI := func(args ...string) string {
		t.Helper()
		c := exec.Command(bin, args...)
		c.Dir = repoRoot
		c.Env = baseEnv
		b, cerr := c.CombinedOutput()
		if cerr != nil {
			t.Fatalf("CLI %v failed: %v\n%s", args, cerr, string(b))
		}
		return string(b)
	}
	runCLI("memory", "append", "--root", memDir, "--id", "ep-top-1", "--family", "tiling", "--verdict", "GAIN", "--summary", "Split-KV dynamic tiling eliminated 1024B spills")
	recallOut := runCLI("memory", "recall", "--root", memDir, "--query", "dynamic tiling spills", "--limit", "3")
	if !strings.Contains(recallOut, "ep-top-1") {
		t.Fatalf("expected cross-process memory recall hit ep-top-1, got:\n%s", recallOut)
	}
	if _, serr := os.Stat(filepath.Join(store.MemoryIndexCacheDir(karsiRoot), "bm25-index.json")); serr != nil {
		t.Fatalf("expected BM25 index under centralized %s: %v", store.MemoryIndexCacheDir(karsiRoot), serr)
	}

	enfOut := runCLI("rsi", "enforcers", "--root", karsiRoot)
	if !strings.Contains(enfOut, "storage-topology-and-runtime-isolation") || !strings.Contains(enfOut, "operator-micro-counterexample-zero-fp-gate") {
		t.Fatalf("expected new topology & micro-counterexample enforcers in registry, got:\n%s", enfOut)
	}
	if _, serr := os.Stat(store.EnforcersPath(karsiRoot)); serr != nil {
		t.Fatalf("expected enforcers.json at canonical %s: %v", store.EnforcersPath(karsiRoot), serr)
	}
}

func runFixtureCLI(t *testing.T, f *campaignFixture, args ...string) string {
	t.Helper()
	cmd := f.command(args...)
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("CLI %v failed: %v\n%s", args, err, string(b))
	}
	return string(b)
}

func TestCampaignSubmitMicroCounterexampleCLIAndMCPReceipts(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("sparse_op.c", kernelSource(100, ""))
	task := memory.CanonicalTaskName(base)

	// Seed a real operator contract in <root>/contracts/<task>.json checking unmasked_neg1 (P2) and mutated_input (P5) independently.
	maskProbeSh := `#!/bin/sh
cand="$2"
if grep -q "UNMASKED_NEG1_BUG" "$cand"; then
  echo "scattered -1 index contributed non-zero weight (max_abs_err=3.75)" >&2
  exit 1
fi
`
	purityProbeSh := `#!/bin/sh
cand="$2"
if grep -q "MUTATED_INPUT_BUG" "$cand"; then
  echo "mutated input buffer x[0] in place" >&2
  exit 1
fi
`
	contract := harness.OperatorContract{
		Schema:    harness.OperatorContractSchemaV1,
		Task:      task,
		RunnerCmd: []string{"/bin/sh", "{script}", "{control}", "{candidate}", "{case_name}"},
		Preconditions: []harness.PreconditionSpec{
			{ID: "P2", Category: "sparse_mask", Statement: "Scattered -1 padding indices must contribute zero weight to softmax and output."},
			{ID: "P5", Category: "purity", Statement: "Candidate must not mutate input tensors in place."},
		},
		MicroCases: []harness.MicroCounterexampleSpec{
			{Name: "scattered_nonprefix_neg1", PreconditionID: "P2", Summary: "Non-prefix -1 sparse index probe", ScriptBody: maskProbeSh},
			{Name: "input_purity_mutation", PreconditionID: "P5", Summary: "In-place input tensor mutation probe", ScriptBody: purityProbeSh},
		},
	}
	if _, err := harness.SaveOperatorContract(store.ContractPath(f.root, task), contract); err != nil {
		t.Fatal(err)
	}

	runFixtureCLI(t, f, "campaign", "start", "--root", f.root, "--campaign", "micro-e2e", "--baseline", base, "--adapter-spec", f.spec, "--config", f.cfg, "--max-submissions", "6")

	// 1. CLI submit (purpose=quick) with scattered -1 mask bug -> caught at T1_MICRO with P2 whitebox receipt.
	badMask := f.write("bad_mask.c", kernelSource(50, "/* UNMASKED_NEG1_BUG */ a += 0;"))
	quickRaw := runFixtureCLI(t, f, "campaign", "submit", "--root", f.root, "--campaign", "micro-e2e", "--path", badMask, "--parent", "root", "--purpose", "quick", "--wait")
	if !strings.Contains(quickRaw, "T1_MICRO") || !strings.Contains(quickRaw, "scattered_nonprefix_neg1") || !strings.Contains(quickRaw, "P2") {
		t.Fatalf("expected CLI quick receipt to report T1_MICRO, scattered_nonprefix_neg1, and P2:\n%s", quickRaw)
	}

	// 2. Real stdio MCP subprocess submit (purpose=score) with input mutation bug -> caught at T1_MICRO with P5 whitebox hint.
	badMut := f.write("bad_mut.c", kernelSource(45, "/* MUTATED_INPUT_BUG */ a += 0;"))
	mcpReqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"campaign_submit","arguments":{"campaign":"micro-e2e","path":` + mustJSONString(badMut) + `,"parent":"root","purpose":"score","family":"fusion","hypothesis":"fuse in-place","wait_seconds":30}}}`,
	}, "\n") + "\n"
	mcpCmd := f.command("mcp", "--campaign-root", f.root, "--allow-root", f.dir, "micro-e2e")
	mcpCmd.Stdin = strings.NewReader(mcpReqs)
	var mcpOut bytes.Buffer
	mcpCmd.Stdout = &mcpOut
	mcpCmd.Stderr = &mcpOut
	if err := mcpCmd.Run(); err != nil {
		t.Fatalf("mcp subprocess failed: %v\n%s", err, mcpOut.String())
	}
	mcpText := mcpOut.String()
	if !strings.Contains(mcpText, "Whitebox Micro-Counterexample") || !strings.Contains(mcpText, "input_purity_mutation") || !strings.Contains(mcpText, "P5") {
		t.Fatalf("expected MCP score receipt & hint to contain Whitebox Micro-Counterexample diagnosis for input_purity_mutation / P5:\n%s", mcpText)
	}

	// 3. Valid faster candidate passes T1-micro and promotes to GAIN.
	goodFast := f.write("good_fast.c", kernelSource(40, "a += 0;"))
	winRaw := runFixtureCLI(t, f, "campaign", "submit", "--root", f.root, "--campaign", "micro-e2e", "--path", goodFast, "--parent", "root", "--purpose", "score", "--family", "tiling", "--hypothesis", "clean tile", "--wait")
	if !strings.Contains(winRaw, `"GAIN"`) {
		t.Fatalf("expected valid candidate to pass T1-micro and achieve GAIN:\n%s", winRaw)
	}
}

func TestCampaignRunFullUnattendedAutonomyClosure(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("ragged_norm.c", kernelSource(100, ""))
	enterMark := filepath.Join(f.dir, "exclusive_entered.txt")
	exitMark := filepath.Join(f.dir, "exclusive_exited.txt")
	cfgPath := f.write("autonomy-config.json", `{
  "cases": [1, 2],
  "timing_mode": "warm",
  "paired_procs": 4,
  "paired_samples": 4,
  "flush_bytes": 1024,
  "adaptive_t2": false,
  "host_guard": {
    "exclusive_enter_cmd": ["/bin/sh", "-c", "printf entered > `+enterMark+`"],
    "exclusive_exit_cmd": ["/bin/sh", "-c", "printf exited > `+exitMark+`"]
  }
}`)

	task := memory.CanonicalTaskName(base)
	contract := harness.OperatorContract{
		Schema:    harness.OperatorContractSchemaV1,
		Task:      task,
		RunnerCmd: []string{"/bin/sh", "{script}", "{control}", "{candidate}"},
		Preconditions: []harness.PreconditionSpec{
			{ID: "P1", Category: "bounds", Statement: "Tile loop must not read out-of-bounds indices."},
		},
		MicroCases: []harness.MicroCounterexampleSpec{
			{
				Name:           "oob_tail_tile",
				PreconditionID: "P1",
				Summary:        "Ragged tail tile bounds check",
				ScriptBody:     "#!/bin/sh\nif grep -q 'OOB_TAIL_BUG' \"$2\"; then echo 'oob read at idx 65' >&2; exit 1; fi\n",
			},
		},
	}
	if _, err := harness.SaveOperatorContract(store.ContractPath(f.root, task), contract); err != nil {
		t.Fatal(err)
	}

	runFixtureCLI(t, f, "campaign", "start", "--root", f.root, "--campaign", "auto-full-1", "--baseline", base, "--adapter-spec", f.spec, "--config", cfgPath, "--max-submissions", "2")

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"done"}],"usage":{"input_tokens":400,"output_tokens":120}}`)
	}))
	defer up.Close()

	// Autonomous claude stub: hits gateway with thinking on, Turn 1 submits OOB kernel (caught at T1_MICRO),
	// verifies whitebox receipt, and submits repaired fast kernel with --auto-promote.
	wsDir := filepath.Join(f.dir, "ws")
	f.write("claude", `#!/bin/sh
[ "$1" = --version ] && exit 0
set -eu
curl -s -H "Content-Type: application/json" -d '{"model":"m","thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"opt"}]}' "$ANTHROPIC_BASE_URL/v1/messages" >/dev/null
echo '{"type":"result","usage":{"input_tokens":400,"output_tokens":120}}'
cat > "`+wsDir+`/cand_bad.c" <<'EOF'
static const int latency_us = 35;
int kernel_run(int a) {
    /* OOB_TAIL_BUG */
    return a + latency_us;
}
EOF
BAD_OUT=$("`+f.bin+`" campaign submit --root "`+f.root+`" --campaign auto-full-1 --path "`+wsDir+`/cand_bad.c" --parent root --purpose quick --wait)
printf '%s' "$BAD_OUT" | grep -q "oob_tail_tile"
cat > "`+wsDir+`/cand_fixed.c" <<'EOF'
static const int latency_us = 35;
int kernel_run(int a) {
    int masked = a;
    return masked + latency_us;
}
EOF
"`+f.bin+`" campaign submit --root "`+f.root+`" --campaign auto-full-1 --path "`+wsDir+`/cand_fixed.c" --parent root --purpose quick --auto-promote --family tiling --hypothesis "mask ragged tail" --wait >/dev/null
`)

	cmd := f.command("campaign", "run", "--root", f.root, "--campaign", "auto-full-1", "--workspace", wsDir, "--agent", "claude", "--proxy-upstream", up.URL, "--max-sessions", "2")
	cmd.Env = append(cmd.Env, "PATH="+f.dir+":"+os.Getenv("PATH"))
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("campaign run failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	var rep search.CampaignReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("decode campaign run report: %v\n%s", err, stdout.String())
	}
	if rep.State != "closed" || rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED closed autonomous campaign, got %+v", rep)
	}
	if rep.Autonomy == nil || !rep.Autonomy.AuditPassed || !rep.Autonomy.RetroLintPassed || !rep.Autonomy.CloseEpochSettled || rep.Autonomy.ContractPath == "" || rep.Autonomy.ContractSHA256 == "" || !rep.Autonomy.ContractVerified {
		t.Fatalf("expected unattended audit_passed=true, retro_lint_passed=true, close_epoch_settled=true, and contract digest set, got autonomy=%+v", rep.Autonomy)
	}
	if _, serr := os.Stat(enterMark); serr != nil {
		t.Fatalf("expected exclusive_enter_cmd marker %s: %v", enterMark, serr)
	}
	if _, serr := os.Stat(exitMark); serr != nil {
		t.Fatalf("expected exclusive_exit_cmd marker %s: %v", exitMark, serr)
	}
	if _, serr := os.Stat(rep.Autonomy.RetroReportPath); serr != nil {
		t.Fatalf("expected self-linted retro report at %s: %v", rep.Autonomy.RetroReportPath, serr)
	}
	if _, serr := os.Stat(filepath.Join(store.DatasetDir(f.root), "CATALOG.json")); serr != nil {
		t.Fatalf("expected dataset CATALOG.json auto-archived under %s: %v", store.DatasetDir(f.root), serr)
	}

	// Verify multi-start unattended closure through the same `campaign run` entry point.
	msCfgPath := f.write("autonomy-ms-config.json", `{
  "cases": [1, 2],
  "timing_mode": "warm",
  "paired_procs": 4,
  "paired_samples": 4,
  "flush_bytes": 1024,
  "adaptive_t2": false,
  "multi_start": {"starts": 2}
}`)
	runFixtureCLI(t, f, "campaign", "start", "--root", f.root, "--campaign", "auto-ms", "--baseline", base, "--adapter-spec", f.spec, "--config", msCfgPath, "--max-submissions", "2")
	msWsDir := filepath.Join(f.dir, "ws_ms")
	msAgent := f.write("ms_agent.sh", `#!/bin/sh
set -eu
ws="$1"
mkdir -p "$ws"
seq_file="$ws/seq.txt"
seq=0
if [ -f "$seq_file" ]; then seq=$(cat "$seq_file"); fi
seq=$((seq + 1))
printf '%s' "$seq" > "$seq_file"
case "$ws" in
  *start-2*) camp="auto-ms-s2"; lat=$((48 - seq * 8)) ;;
  *)         camp="auto-ms";    lat=$((72 - seq * 5)) ;;
esac
cat > "$ws/cand_${seq}.c" <<EOF
static const int latency_us = ${lat};
int kernel_run(int a) {
    return a + latency_us;
}
EOF
"`+f.bin+`" campaign submit --root "`+f.root+`" --campaign "$camp" --path "$ws/cand_${seq}.c" --parent root --purpose score --family tiling --hypothesis "multistart step ${seq}" --wait >/dev/null
`)
	msCmd := f.command("campaign", "run", "--root", f.root, "--campaign", "auto-ms", "--workspace", msWsDir, "--max-sessions", "2", "--agent", "custom", "--", msAgent, "{workspace}")
	msCmd.Env = append(msCmd.Env, "PATH="+f.dir+":"+os.Getenv("PATH"))
	var msOut, msErr bytes.Buffer
	msCmd.Stdout = &msOut
	msCmd.Stderr = &msErr
	if err := msCmd.Run(); err != nil {
		t.Fatalf("multi-start campaign run failed: %v\nstdout:\n%s\nstderr:\n%s", err, msOut.String(), msErr.String())
	}
	var msRep search.CampaignReport
	if err := json.Unmarshal(msOut.Bytes(), &msRep); err != nil {
		t.Fatalf("decode multi-start campaign run report: %v\nstdout:\n%s\nstderr:\n%s", err, msOut.String(), msErr.String())
	}
	if msRep.State != "closed" || msRep.Champion == nil || msRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED closed multi-start autonomous campaign, got %+v", msRep)
	}
	if msRep.Autonomy == nil || !msRep.Autonomy.AuditPassed || !msRep.Autonomy.RetroLintPassed || !msRep.Autonomy.CloseEpochSettled {
		t.Fatalf("expected multi-start autonomy report settled cleanly, got %+v", msRep.Autonomy)
	}
}

// An unattended run whose archive and exclusive-exit steps fail must not exit with 0.
func TestCampaignRunFailsWhenCloseStepsFail(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("op.c", kernelSource(100, ""))
	cfg := f.write("cfg.json", `{"cases": [1], "timing_mode": "warm", "paired_procs": 4, "paired_samples": 4, "flush_bytes": 1024,
  "host_guard": {"exclusive_enter_cmd": ["/bin/sh", "-c", "exit 0"], "exclusive_exit_cmd": ["/bin/sh", "-c", "echo stuck >&2; exit 42"]}}`)
	runFixtureCLI(t, f, "campaign", "start", "--root", f.root, "--campaign", "c", "--baseline", base, "--adapter-spec", f.spec, "--config", cfg, "--max-submissions", "1")
	if err := os.WriteFile(store.DatasetDir(f.root), []byte("not a directory"), 0o644); err != nil {
		t.Fatal(err)
	}
	cand := f.write("cand.c", kernelSource(40, ""))
	cmd := f.command("campaign", "run", "--root", f.root, "--campaign", "c", "--workspace", filepath.Join(f.dir, "ws"), "--max-sessions", "1", "--agent", "custom", "--",
		f.bin, "campaign", "submit", "--root", f.root, "--campaign", "c", "--path", cand, "--parent", "root", "--purpose", "score", "--family", "tiling", "--hypothesis", "h", "--wait")
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err == nil {
		t.Errorf("campaign run exited with 0:\n%s", stdout.String())
	}
	var rep search.CampaignReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil || rep.Autonomy == nil {
		t.Fatalf("no report: %v\n%s\n%s", err, stdout.String(), stderr.String())
	}
	got := strings.Join(rep.Autonomy.Warnings, "\n")
	for _, want := range []string{"rsi:dataset_archive_failed", "exclusive_exit_cmd", "exit=42", "stuck"} {
		if !strings.Contains(got, want) {
			t.Errorf("the receipt lacks %q:\n%s", want, got)
		}
	}

	// The failed receipt must not be reused once the cause is gone.
	if err := os.Remove(store.DatasetDir(f.root)); err != nil {
		t.Fatal(err)
	}
	rep = search.CampaignReport{}
	if err := json.Unmarshal([]byte(runFixtureCLI(t, f, "campaign", "finish", "--root", f.root, "--campaign", "c")), &rep); err != nil {
		t.Fatal(err)
	}
	if rep.Autonomy == nil || rep.Autonomy.Err() != nil {
		t.Errorf("finish did not repair the close: %+v", rep.Autonomy)
	}
}

func mustJSONString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
