package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// initCudaStub runs the scaffolded CUDA harness on the host; cudaMemset is only used to flush.
const initCudaStub = `#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int cudaStream_t; typedef int cudaEvent_t;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
template <class T> static int cudaMalloc(T **p, size_t n) { *p = (T *)malloc(n); return 0; }
static int cudaMemcpy(void *d, const void *s, size_t n, int) { memcpy(d, s, n); return 0; }
static int cudaMemset(void *d, int v, size_t n) { fputs("FLUSH\n", stderr); memset(d, v, n); return 0; }
static int cudaDeviceSynchronize() { return 0; }
static int cudaEventCreate(cudaEvent_t *) { return 0; }
static int cudaEventRecord(cudaEvent_t) { return 0; }
static int cudaEventSynchronize(cudaEvent_t) { return 0; }
static int cudaEventElapsedTime(float *ms, cudaEvent_t, cudaEvent_t) { *ms = 1; return 0; }
`

const initTorchDriver = `import runpy, sys
from unittest import mock
torch = mock.MagicMock()
torch.cuda.is_available.return_value = True
torch.cuda.Event.return_value.elapsed_time.return_value = 0.001
torch.isfinite.return_value.all.return_value.item.return_value = True
torch.randn.return_value.float.return_value.__sub__.return_value.abs.return_value.max.return_value.item.return_value = 0.0
torch.empty.return_value.fill_.side_effect = lambda _v: sys.exit("dirty fill_ L2 flush prohibited")
torch.ones.return_value.fill_.side_effect = lambda _v: sys.exit("dirty fill_ L2 flush prohibited")
torch.sum.side_effect = lambda *a, **k: sys.stderr.write("FLUSH\n")
sys.modules["torch"] = torch
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
`

// The bench command that init writes must flush exactly when the timing mode is cold.
func TestInitScaffoldFlushesOnlyWhenCold(t *testing.T) {
	t.Parallel()
	for _, backend := range []string{"triton", "cuda", "maca", "c"} {
		t.Run(backend, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			if err := cmdInit([]string{"--dir", dir, "--backend", backend}); err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(filepath.Join(dir, "adapter-spec.json"))
			if err != nil {
				t.Fatal(err)
			}
			var spec adapter.CmdAdapterSpec
			if err := json.Unmarshal(raw, &spec); err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{"{timing_mode}", "{flush_bytes}"} {
				if !slices.Contains(spec.BenchCmd, want) {
					t.Fatalf("bench_cmd lacks %s: %v", want, spec.BenchCmd)
				}
			}
			write := func(name, body string) string {
				p := filepath.Join(dir, name)
				if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
					t.Fatal(err)
				}
				return p
			}
			bin, source := filepath.Join(dir, "bench.bin"), filepath.Join(dir, "baseline.c")
			var build, prefix []string
			switch backend {
			case "triton":
				source = write("cand.py", "def run(x):\n    return x\n")
				prefix = []string{"python3", write("driver.py", initTorchDriver)}
			case "c":
				build = []string{"cc", "-O2", filepath.Join(dir, "harness.c"), source, "-lm"}
			default:
				write("cuda_runtime.h", initCudaStub)
				kernel := write("kernel.cpp", `#include <cuda_runtime.h>
void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t) {
  for (size_t i = 0; i < n; i++) out[i] = fmaf(a[i], 1.5f, b[i] * 0.75f);
}`)
				build = []string{"c++", "-O1", "-I", dir, "-x", "c++", filepath.Join(dir, "harness.cu"), kernel}
			}
			for _, tool := range [][]string{build, prefix} {
				if len(tool) > 0 {
					if _, err := exec.LookPath(tool[0]); err != nil {
						t.Skip(tool[0] + " not available")
					}
				}
			}
			if len(build) > 0 {
				if out, err := exec.Command(build[0], append(build[1:], "-o", bin)...).CombinedOutput(); err != nil {
					t.Fatalf("build: %v\n%s", err, out)
				}
			}
			for mode, want := range map[string]int{"warm": 0, "cold": 3, "": 3} {
				r := strings.NewReplacer("{artifact}", bin, "{spec_dir}", dir, "{source}", source, "{case}", "1", "{seed}", "7",
					"{samples}", "3", "{flush_bytes}", "4096", "{timing_mode}", mode)
				args := slices.Clone(spec.BenchCmd)
				if len(prefix) > 0 {
					args = append(slices.Clone(prefix), args[1:]...)
				}
				for i := range args {
					args[i] = r.Replace(args[i])
				}
				cmd := exec.Command(args[0], args[1:]...)
				var stderr strings.Builder
				cmd.Stderr = &stderr
				out, err := cmd.Output()
				if err != nil {
					t.Fatalf("mode %q: %v\n%s", mode, err, stderr.String())
				}
				if !strings.Contains(string(out), fmt.Sprintf(`"pre_call_flushes": %d`, want)) && !strings.Contains(string(out), fmt.Sprintf(`"pre_call_flushes":%d`, want)) {
					t.Errorf("mode %q: want %d reported flushes, got %s", mode, want, out)
				}
				wantReal := want
				if backend == "triton" {
					// Triton scaffold flushes before each of the 3 event-timed samples and each of the 3 synchronized wall samples.
					wantReal = 2 * want
				}
				if got := strings.Count(stderr.String(), "FLUSH"); backend != "c" && got != wantReal {
					t.Errorf("mode %q: %d real flushes, want %d", mode, got, wantReal)
				}
			}
		})
	}
}

// A wrong result must come with the numbers, or the agent cannot tell a wrong formula from a rounding error.
func TestInitScaffoldNamesTheWrongElement(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("cc"); err != nil {
		t.Skip("cc not available")
	}
	dir := t.TempDir()
	if err := cmdInit([]string{"--dir", dir, "--backend", "c"}); err != nil {
		t.Fatal(err)
	}
	src, ref := filepath.Join(dir, "wrong.c"), filepath.Join(dir, "ref.bin")
	body := "#include <stddef.h>\nvoid kernel_run(const float *a, const float *b, float *out, size_t n) { for (size_t i = 0; i < n; i++) out[i] = 7.0f; }\n"
	if err := os.WriteFile(src, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(ref, make([]byte, 1<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "k")
	if out, err := exec.Command("cc", "-O1", filepath.Join(dir, "harness.c"), src, "-lm", "-o", bin).CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	out, err := exec.Command(bin, "--mode", "check", "--case", "1", "--seed", "7", "--ref", ref).CombinedOutput()
	if err == nil || !strings.Contains(string(out), "idx=0 got=7 want=0") {
		t.Fatalf("err=%v output=%q", err, out)
	}
}
