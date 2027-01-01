package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestFirstTurnPromptAndJudgeContractCrossProcess verifies with the real compiled CLI binary that:
//  1. A parent with no device kernel receives the full-design Turn-1 instruction and the adapter's
//     evaluator-measured judge_contract in its rendered Turn-1 prompt.
//  2. A parent that already contains a device kernel retains the minimal-edit Turn-1 instruction,
//     and omits the Judge Contract section when the adapter does not emit one.
func TestFirstTurnPromptAndJudgeContractCrossProcess(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)

	// Custom agent script that writes its received {prompt} verbatim to a file and exits 0.
	capturePyPrompt := filepath.Join(t.TempDir(), "py_prompt.txt")
	captureDevPrompt := filepath.Join(t.TempDir(), "dev_prompt.txt")
	agentScript := f.write("capture_agent.sh", "#!/bin/sh\nprintf '%s' \"$2\" > \"$1\"\n")
	if err := os.Chmod(agentScript, 0o755); err != nil {
		t.Fatal(err)
	}

	// Build an adapter spec that includes inspect_workloads_cmd emitting judge_contract.
	var baseSpec map[string]any
	specBytes, err := os.ReadFile(f.spec)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(specBytes, &baseSpec); err != nil {
		t.Fatal(err)
	}
	inspectJSON := `{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","dtype":"bfloat16","shape":[4,128],"numel":512}]}],"judge_contract":{"outputs":[{"name":"out0","dtype":"bfloat16","shape":[4,128],"case":1}],"tolerances":["bfloat16: atol=0.01, rtol=0.01 + fp64 certified interval"],"adversarial_checks":["query_A_and_B","strided_nan_gap","prime_tail_micro_view"],"precision_probe":{"has_matmul":true,"matmul_ops":2,"certified_gate_active":true,"single_bf16":"fail","single_bf16_detail":"35.0% elements outside certified interval","dual_bf16":"pass","dual_bf16_detail":"pass"}}}`
	baseSpec["inspect_workloads_cmd"] = []string{"/bin/sh", "-c", "printf '%s\\n' '" + inspectJSON + "'"}
	specWithContractBytes, _ := json.Marshal(baseSpec)
	specWithContract := f.write("spec_contract.json", string(specWithContractBytes))

	// Case 1: PyTorch-like parent without any device kernel + judge_contract.
	pyBase := f.write("ref_no_kernel.c", "/* PyTorch reference without device kernel */\nstatic const int latency_us = 100;\nint kernel_run(int a) { return a + latency_us; }\n")
	cfg1 := f.write("opt1.json", `{"control_path":`+jsonQuote(pyBase)+`,"cases":[1],"timing_mode":"warm","paired_procs":2,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"memory_root":"none","skip_t0":true,"arch_spec":{"name":"cpu-test"}}`)
	if out, err := f.command("campaign", "start", "--root", f.root, "--campaign", "camp-no-kern",
		"--adapter-spec", specWithContract, "--config", cfg1, "--max-submissions", "2").CombinedOutput(); err != nil {
		t.Fatalf("campaign start camp-no-kern: %v\n%s", err, out)
	}
	// Run custom agent for 1 session to read back the real cross-process Turn-1 prompt.
	cmd1 := f.command("campaign", "run", "--root", f.root, "--campaign", "camp-no-kern",
		"--workspace", filepath.Join(f.dir, "ws-no-kern"),
		"--agent", "custom", "--max-sessions", "1", "--max-idle-sessions", "1",
		"--", "/bin/sh", agentScript, capturePyPrompt, "{prompt}")
	cmd1.Env = append(cmd1.Env, "KARSI_RETRY_DELAY=1ms")
	runOut1, _ := cmd1.CombinedOutput()
	gotPy, err := os.ReadFile(capturePyPrompt)
	if err != nil {
		t.Fatalf("read captured prompt for camp-no-kern: %v\nrunOut:\n%s", err, runOut1)
	}
	pyText := string(gotPy)
	for _, want := range []string{
		"parent has no device kernel",
		"complete GPU device kernel",
		"Judge Contract (measured by evaluator):",
		"out0 bfloat16[4 128] (case 1)",
		"strided_nan_gap",
		"single_bf16=fail (35.0% elements outside certified interval)",
		"dual_bf16=pass",
	} {
		if !strings.Contains(pyText, want) {
			t.Fatalf("camp-no-kern cross-process prompt missing %q:\n%s", want, pyText)
		}
	}

	// Case 2: Parent with an existing device kernel marker (__global__) + legacy adapter (no judge_contract).
	devBase := f.write("ref_with_kernel.c", "#define __global__\nstatic const int latency_us = 100;\n__global__ int kernel_run(int a) { return a + latency_us; }\n")
	cfg2 := f.write("opt2.json", `{"control_path":`+jsonQuote(devBase)+`,"cases":[1],"timing_mode":"warm","paired_procs":2,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,"memory_root":"none","skip_t0":true,"arch_spec":{"name":"cpu-test"}}`)
	if out, err := f.command("campaign", "start", "--root", f.root, "--campaign", "camp-with-kern",
		"--adapter-spec", f.spec, "--config", cfg2, "--max-submissions", "2").CombinedOutput(); err != nil {
		t.Fatalf("campaign start camp-with-kern: %v\n%s", err, out)
	}
	cmd2 := f.command("campaign", "run", "--root", f.root, "--campaign", "camp-with-kern",
		"--workspace", filepath.Join(f.dir, "ws-with-kern"),
		"--agent", "custom", "--max-sessions", "1", "--max-idle-sessions", "1",
		"--", "/bin/sh", agentScript, captureDevPrompt, "{prompt}")
	cmd2.Env = append(cmd2.Env, "KARSI_RETRY_DELAY=1ms")
	runOut2, _ := cmd2.CombinedOutput()
	gotDev, err := os.ReadFile(captureDevPrompt)
	if err != nil {
		t.Fatalf("read captured prompt for camp-with-kern: %v\nrunOut:\n%s", err, runOut2)
	}
	devText := string(gotDev)
	if !strings.Contains(devText, "parent already has a device kernel") || !strings.Contains(devText, "smallest edit") {
		t.Fatalf("camp-with-kern cross-process prompt missing minimal-edit instruction:\n%s", devText)
	}
	if strings.Contains(devText, "Judge Contract (measured by evaluator):") {
		t.Fatalf("legacy adapter prompt must omit Judge Contract:\n%s", devText)
	}
}
