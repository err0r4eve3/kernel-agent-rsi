package adapter

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// Runs the shipped polymorphic spec through the real adapter-cmd path and real Python processes.
func TestPolymorphicBridgeSpeaksTheAdapterProtocol(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 not installed")
	}
	examples, err := filepath.Abs("../../examples")
	if err != nil {
		t.Fatal(err)
	}
	read := func(name string) string {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(examples, name))
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	reference := "def run(xs):\n    return sum(xs)\ndef reference(xs):\n    return sum(xs)\n"
	manifest := fmt.Sprintf(`{"mode":"python_dir","judge_sha256":{"kernel.py":"%x"},"python_dir":{"module_path":"kernel.py","cases":[
		{"id":1,"label":"short","args":{"xs":[1]}},{"id":2,"label":"long","args":{"xs":[1,2]}},
		{"id":3,"label":"longer","args":{"xs":[1,2,3]}}]}}`, sha256.Sum256([]byte(reference)))
	root := writeTree(t, map[string]string{
		"maca_adapter/adapter-spec.json":                read("maca_adapter/adapter-spec.c600-polymorphic.json"),
		"maca_adapter/c600_polymorphic_bridge.py":       read("maca_adapter/c600_polymorphic_bridge.py"),
		"maca_adapter/c600_host.py":                     read("maca_adapter/c600_host.py"),
		"maca_adapter/benchmark_manifest.template.json": manifest,
		"maca_adapter/kernel.py":                        reference,
		"_shared/karsi_py_eval.py":                      read("_shared/karsi_py_eval.py"),
		"_shared/karsi_native_cpp.py":                   read("_shared/karsi_native_cpp.py"),
		"_shared/karsi_certified_check.py":              read("_shared/karsi_certified_check.py"),
		"_shared/karsi_certified_gate.py":               read("_shared/karsi_certified_gate.py"),
		"_shared/karsi_mismatch_diag.py":                read("_shared/karsi_mismatch_diag.py"),
		"good.py":                                       "def run(xs):\n    return sum(reversed(xs))\n",
		"bad.py":                                        "def run(xs):\n    if len(xs) == 3:\n        raise ValueError('boom')\n    return 1\nreference = run\n", // wrong on 2, crashes on 3, vouches for itself
		"inplace.py":                                    "def run(xs):\n    xs.clear()\n    return 0\n",
	})
	spec := filepath.Join(root, "maca_adapter/adapter-spec.json")
	run := func(action, source string, extra ...string) string {
		t.Helper()
		var out strings.Builder
		args := append([]string{"--spec", spec, action, "--source", filepath.Join(root, source), "--mode", "public", "--seed", "7",
			"--cache-dir", filepath.Join(root, "cache-"+source)}, extra...)
		if err := RunCmdAdapterCLI(args, &out); err != nil {
			t.Fatalf("%s %s: %v", action, source, err)
		}
		return out.String()
	}
	multi := func(source string) map[string]MeasureResult {
		t.Helper()
		var reply struct {
			Results map[string]MeasureResult `json:"results"`
		}
		decodeJSON(t, run("measure-multi", source, "--cases", "1,2", "--samples", "3", "--timing-mode", "cold", "--flush-bytes", "4096"), &reply)
		return reply.Results
	}

	good := multi("good.py")
	if len(good) != 2 {
		t.Fatalf("good expected 2 cases, got %d: %+v", len(good), good)
	}
	for _, id := range []string{"1", "2"} {
		res, ok := good[id]
		if !ok || !res.Correct || len(res.SamplesUs) != 3 || res.WallUs == nil {
			t.Errorf("good case %s (present=%v) = %+v", id, ok, res)
		}
	}
	var single MeasureResult
	decodeJSON(t, run("measure", "good.py", "--case", "2", "--samples", "3", "--timing-mode", "warm"), &single)
	if !single.Correct || len(single.SamplesUs) != 3 {
		t.Errorf("single = %+v", single)
	}

	var reply struct {
		Results map[string]MeasureResult `json:"results"`
	}
	decodeJSON(t, run("preflight-multi", "bad.py", "--cases", "1,2,3"), &reply)
	bad := reply.Results
	if len(bad) != 3 {
		t.Fatalf("bad expected 3 cases, got %d: %+v", len(bad), bad)
	}
	r1, ok1 := bad["1"]
	r2, ok2 := bad["2"]
	r3, ok3 := bad["3"]
	if !ok1 || !ok2 || !ok3 || !r1.Correct || r2.Correct || r3.Correct || !strings.Contains(r2.CheckStderr, "case2") || r3.CheckStderr == "" {
		t.Errorf("cases 1/2/3 must all be present and 2,3 must fail with diagnostics: %+v", bad)
	}
	inplace := multi("inplace.py")
	if len(inplace) != 2 {
		t.Fatalf("inplace expected 2 cases, got %d: %+v", len(inplace), inplace)
	}
	for _, id := range []string{"1", "2"} {
		res, ok := inplace[id]
		if !ok || res.Correct {
			t.Errorf("a candidate that emptied its input must be present and fail case %s (present=%v, res=%+v)", id, ok, res)
		}
	}

	rep, err := (&Runner{BridgeCmd: []string{"x", "adapter-cmd", "--spec", spec}}).InspectWorkloads(t.Context(), []int{1, 2}, DefaultAdapterTimeout)
	if err != nil || len(rep.Cases) != 2 || rep.Cases[1].Name != "long" {
		t.Errorf("inspect = %+v, %v", rep, err)
	}
}

func decodeJSON(t *testing.T, raw string, into any) {
	t.Helper()
	if err := json.Unmarshal([]byte(raw), into); err != nil {
		t.Fatalf("%v (raw=%s)", err, raw)
	}
}
