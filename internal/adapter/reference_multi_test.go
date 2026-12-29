package adapter

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMultiRunReferenceMultiCmdBatchesMissingCases(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "cand.c")
	if err := os.WriteFile(src, []byte("int k(void) { return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	invocationsLog := filepath.Join(dir, "ref_multi_calls.log")
	refMultiScript := filepath.Join(dir, "ref_multi.sh")
	script := `#!/bin/sh
set -eu
cases="$1"
mode="$2"
seed="$3"
refdir="$4"
echo "$cases" >> "` + invocationsLog + `"
OLD_IFS="$IFS"
IFS=","
for c in $cases; do
  cseed=$((seed + c))
  echo "ref-$c-$cseed" > "$refdir/ref_case_${c}_${mode}_seed_${cseed}.bin"
done
IFS="$OLD_IFS"
`
	if err := os.WriteFile(refMultiScript, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	checkMultiScript := filepath.Join(dir, "check_multi.sh")
	checkBody := `#!/bin/sh
set -eu
cases="$1"
seed="$2"
refdir="$3"
OLD_IFS="$IFS"
IFS=","
for c in $cases; do
  cseed=$((seed + c))
  test -s "$refdir/ref_case_${c}_public_seed_${cseed}.bin"
done
IFS="$OLD_IFS"
`
	if err := os.WriteFile(checkMultiScript, []byte(checkBody), 0o755); err != nil {
		t.Fatal(err)
	}
	spec := CmdAdapterSpec{
		ReferenceCmd:      []string{"/bin/sh", "-c", "exit 99"},
		ReferenceMultiCmd: []string{refMultiScript, "{cases}", "{mode}", "{seed}", "{ref_dir}"},
		CheckMultiCmd:     []string{checkMultiScript, "{cases}", "{seed}", "{ref_dir}"},
		BenchCmd:          []string{"/bin/sh", "-c", "echo '[10.0, 10.1]'"},
		StructuredErrors:  true,
	}
	specBytes, _ := json.Marshal(spec)
	specPath := filepath.Join(dir, "spec.json")
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	err := runCmdAdapterMulti(context.Background(), specPath, "preflight-multi", []string{
		"--source", src,
		"--cases", "1,2,3,4",
		"--mode", "public",
		"--seed", "20260101",
		"--cache-dir", filepath.Join(dir, "cache"),
	}, &out)
	if err != nil {
		t.Fatalf("preflight-multi with reference_multi_cmd failed: %v", err)
	}
	callsRaw, err := os.ReadFile(invocationsLog)
	if err != nil {
		t.Fatalf("expected ref_multi.sh to be invoked once: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(callsRaw)), "\n")
	if len(lines) != 1 || lines[0] != "1,2,3,4" {
		t.Fatalf("expected single batch invocation for 1,2,3,4, got: %q", string(callsRaw))
	}
}

func TestBoundDiagStripsProfilerChatterAndPreservesTracebackTail(t *testing.T) {
	t.Parallel()
	chatter := "USDT:2026-12-24 16:13:08 65188:65188 SyncActivityProfilerHandler.cpp:39] profiler_start\n" +
		"USDT:2026-12-24 16:13:08 65188:65188 SyncActivityProfilerHandler.cpp:46] profiler_stop\n"
	head := "Traceback (most recent call last):\n"
	middle := strings.Repeat("  File \"/usr/local/lib/triton/compiler.py\", line 100, in pass_step\n", 180)
	tail := "triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 262144, Hardware limit: 166912\n"

	got := boundDiag([]byte(chatter + head + middle + tail))
	if strings.Contains(got, "SyncActivityProfilerHandler") {
		t.Fatalf("expected USDT profiler chatter stripped, got: %s", got[:200])
	}
	if !strings.HasPrefix(got, "Traceback (most recent call last):") {
		t.Fatalf("expected traceback header preserved, got: %s", got[:120])
	}
	if !strings.Contains(got, "OutOfResources: out of resource: shared memory, Required: 262144") {
		t.Fatalf("expected final exception tail preserved after middle truncation, got tail: %s", got[len(got)-200:])
	}
	if len(got) > maxDiagBytes {
		t.Fatalf("expected boundDiag length <= %d, got %d", maxDiagBytes, len(got))
	}

	gotTail := tailDiag([]byte(chatter + tail))
	if strings.Contains(gotTail, "SyncActivityProfilerHandler") || !strings.Contains(gotTail, "OutOfResources") {
		t.Fatalf("unexpected tailDiag output: %q", gotTail)
	}
}
