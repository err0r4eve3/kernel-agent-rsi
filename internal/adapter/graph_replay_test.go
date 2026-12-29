package adapter

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestShouldUseGraphReplayGuardsColdMode(t *testing.T) {
	t.Parallel()
	spec := CmdAdapterSpec{
		BenchCmd:           []string{"echo", "plain"},
		BenchGraphCmd:      []string{"echo", "graph"},
		BenchGraphMultiCmd: []string{"echo", "graph-multi"},
		GraphReplayCases:   []int{1, 2},
		GraphReplayReps:    32,
	}

	if ShouldUseGraphReplay(spec, "cold", 1) {
		t.Fatalf("cold mode must strictly forbid single-case graph replay")
	}
	if ShouldUseGraphReplay(spec, "", 1) {
		t.Fatalf("empty timing mode must not enable graph replay")
	}
	if !ShouldUseGraphReplay(spec, "warm", 1) {
		t.Fatalf("warm mode with eligible case should enable graph replay")
	}
	if ShouldUseGraphReplay(spec, "warm", 9) {
		t.Fatalf("ineligible case should not use graph replay")
	}
	if ShouldUseGraphReplayMulti(spec, "cold", []int{1, 2}) {
		t.Fatalf("cold mode must strictly forbid multi-case graph replay")
	}
	if !ShouldUseGraphReplayMulti(spec, "warm", []int{1, 2}) {
		t.Fatalf("warm mode with all eligible cases should enable multi-case graph replay")
	}
	if ShouldUseGraphReplayMulti(spec, "warm", []int{1, 9}) {
		t.Fatalf("multi-case batch with ineligible case must fall back to bench_multi_cmd")
	}
}

func TestRunCmdAdapterGraphReplayWarmVsCold(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "k.cu")
	if err := os.WriteFile(src, []byte("// test kernel\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	plainScript := filepath.Join(dir, "plain.sh")
	graphScript := filepath.Join(dir, "graph.sh")
	multiPlain := filepath.Join(dir, "multi_plain.sh")
	multiGraph := filepath.Join(dir, "multi_graph.sh")

	writeExec := func(p, body string) {
		if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	writeExec(plainScript, `echo '{"samples_us":[10.0,10.2],"native_signature":"sig1"}'`)
	writeExec(graphScript, `echo '{"samples_us":[5.0,5.0],"native_signature":"sig1"}'; echo "reps=$1" >&2`)
	writeExec(multiPlain, `echo '{"cases":{"1":{"samples_us":[10.0]},"2":{"samples_us":[20.0]}}}'`)
	writeExec(multiGraph, `echo '{"cases":{"1":{"samples_us":[4.0]},"2":{"samples_us":[8.0]}}}'`)

	spec := CmdAdapterSpec{
		BenchCmd:           []string{plainScript},
		BenchGraphCmd:      []string{graphScript, "{graph_reps}"},
		BenchMultiCmd:      []string{multiPlain},
		BenchGraphMultiCmd: []string{multiGraph, "{graph_reps}"},
		GraphReplayReps:    16,
		GraphReplayCases:   []int{1, 2},
	}
	specPath := filepath.Join(dir, "spec.json")
	b, _ := json.Marshal(spec)
	if err := os.WriteFile(specPath, b, 0o644); err != nil {
		t.Fatal(err)
	}

	// Cold single-case -> must NOT use graph replay.
	var outCold bytes.Buffer
	err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure",
		"--source", src, "--case", "1", "--mode", "bench",
		"--timing-mode", "cold", "--samples", "2", "--monitor", "noop",
		"--cache-dir", filepath.Join(dir, "c1"),
	}, &outCold)
	if err != nil {
		t.Fatalf("cold measure failed: %v", err)
	}
	var mrCold MeasureResult
	if err := json.Unmarshal(outCold.Bytes(), &mrCold); err != nil {
		t.Fatal(err)
	}
	if mrCold.GraphReplay || mrCold.MedianUs == nil || *mrCold.MedianUs < 9.0 {
		t.Fatalf("cold mode unexpectedly used graph replay: %+v", mrCold)
	}

	// Warm single-case eligible -> must use graph replay with reps=16.
	var outWarm bytes.Buffer
	err = RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure",
		"--source", src, "--case", "1", "--mode", "bench",
		"--timing-mode", "warm", "--samples", "2", "--monitor", "noop",
		"--cache-dir", filepath.Join(dir, "c2"),
	}, &outWarm)
	if err != nil {
		t.Fatalf("warm measure failed: %v", err)
	}
	var mrWarm MeasureResult
	if err := json.Unmarshal(outWarm.Bytes(), &mrWarm); err != nil {
		t.Fatal(err)
	}
	if !mrWarm.GraphReplay || mrWarm.GraphReplayReps != 16 || mrWarm.MedianUs == nil || *mrWarm.MedianUs > 6.0 {
		t.Fatalf("warm mode did not use graph replay as expected: %+v", mrWarm)
	}

	// Warm multi-case -> must use bench_graph_multi_cmd.
	var outMulti bytes.Buffer
	err = RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure-multi",
		"--source", src, "--cases", "1,2", "--mode", "bench",
		"--timing-mode", "warm", "--samples", "1", "--monitor", "noop",
		"--cache-dir", filepath.Join(dir, "c3"),
	}, &outMulti)
	if err != nil {
		t.Fatalf("warm measure-multi failed: %v", err)
	}
	var multiRes struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(outMulti.Bytes(), &multiRes); err != nil {
		t.Fatal(err)
	}
	if r1 := multiRes.Results["1"]; !r1.GraphReplay || r1.GraphReplayReps != 16 || r1.MedianUs == nil || *r1.MedianUs > 5.0 {
		t.Fatalf("warm multi-case did not use graph replay: %+v", r1)
	}
}
