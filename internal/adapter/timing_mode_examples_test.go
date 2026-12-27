package adapter

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// Every shipped bench command that is told the flush size must also be told the timing mode.
func TestExampleSpecsPassTimingMode(t *testing.T) {
	paths, _ := filepath.Glob("../../examples/*/*.json")
	checked := 0
	for _, p := range paths {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var spec CmdAdapterSpec
		if json.Unmarshal(raw, &spec) != nil {
			continue
		}
		for _, cmd := range [][]string{spec.BenchCmd, spec.BenchMultiCmd, spec.BenchGraphCmd, spec.BenchGraphMultiCmd} {
			if !slices.Contains(cmd, "{flush_bytes}") {
				continue
			}
			checked++
			if !slices.Contains(cmd, "{timing_mode}") {
				t.Errorf("%s: bench command does not pass {timing_mode}: %v", p, cmd)
			}
		}
	}
	if checked < 10 {
		t.Fatalf("only %d bench commands found", checked)
	}
	for _, p := range []string{"../../README.md", "../../README.zh-CN.md"} {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		found := 0
		for _, line := range strings.Split(string(raw), "\n") {
			if strings.Contains(line, `"bench_cmd"`) {
				found++
				if !strings.Contains(line, `"{timing_mode}"`) {
					t.Errorf("%s: sample bench command does not pass {timing_mode}: %s", p, line)
				}
			}
		}
		if found == 0 {
			t.Errorf("%s: no sample bench command found", p)
		}
	}
}

// cudaStub implements the CUDA runtime calls of harness.cu on the host and reports how often
// the flush buffer (the only cudaMemset) was written.
const cudaStub = `#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int cudaError_t; typedef int cudaStream_t; typedef int cudaEvent_t;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static int karsi_memsets = 0;
static void karsi_report(void) { fprintf(stderr, "memsets=%d\n", karsi_memsets); }
template <class T> static int cudaMalloc(T **p, size_t n) { *p = (T *)malloc(n); return 0; }
static int cudaMemcpy(void *d, const void *s, size_t n, int) { memcpy(d, s, n); return 0; }
static int cudaMemset(void *d, int v, size_t n) { if (!karsi_memsets++) atexit(karsi_report); memset(d, v, n); return 0; }
static int cudaDeviceSynchronize() { return 0; }
static const char *cudaGetErrorString(int) { return ""; }
static int cudaEventCreate(cudaEvent_t *) { return 0; }
static int cudaEventRecord(cudaEvent_t) { return 0; }
static int cudaEventSynchronize(cudaEvent_t) { return 0; }
static int cudaEventElapsedTime(float *ms, cudaEvent_t, cudaEvent_t) { *ms = 1; return 0; }
`

func TestExampleHarnessesFlushOnlyWhenCold(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	write("cuda_runtime.h", cudaStub)
	kernel := write("kernel.cpp", `#include <cuda_runtime.h>
void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t) {
  for (size_t i = 0; i < n; i++) out[i] = fmaf(a[i], 1.5f, b[i] * 0.75f);
}`)
	examples, err := filepath.Abs("../../examples")
	if err != nil {
		t.Fatal(err)
	}
	builds := map[string][]string{
		"c_cpu": {"cc", "-O1", filepath.Join(examples, "c_cpu_adapter/harness.c"), filepath.Join(examples, "c_cpu_adapter/control.c"), "-lm"},
		"cuda":  {"c++", "-O1", "-I", dir, "-x", "c++", filepath.Join(examples, "cuda_adapter/harness.cu"), kernel},
	}
	for name, build := range builds {
		t.Run(name, func(t *testing.T) {
			if _, err := exec.LookPath(build[0]); err != nil {
				t.Skip(build[0] + " not available")
			}
			bin := filepath.Join(dir, name+".bin")
			if out, err := exec.Command(build[0], append(build[1:], "-o", bin)...).CombinedOutput(); err != nil {
				t.Fatalf("build: %v\n%s", err, out)
			}
			for _, tc := range []struct {
				mode []string
				want int
			}{{[]string{"--timing-mode", "warm"}, 0}, {[]string{"--timing-mode", "cold"}, 3}, {nil, 3}} {
				args := append([]string{"--mode", "bench", "--case", "1", "--samples", "3", "--flush-bytes", "4096"}, tc.mode...)
				cmd := exec.Command(bin, args...)
				stderr := &limitedLog{}
				cmd.Stderr = stderr
				stdout, err := cmd.Output()
				if err != nil {
					t.Fatalf("%v: %v %s", tc.mode, err, stderr.b)
				}
				var res benchOutput
				if err := json.Unmarshal(stdout, &res); err != nil || res.PreCallFlushes == nil {
					t.Fatalf("bad bench output %s: %v", stdout, err)
				}
				if *res.PreCallFlushes != tc.want {
					t.Errorf("%v: pre_call_flushes=%d, want %d", tc.mode, *res.PreCallFlushes, tc.want)
				}
				if name == "cuda" {
					want := ""
					if tc.want > 0 {
						want = "memsets=" + strconv.Itoa(tc.want) + "\n"
					}
					if string(stderr.b) != want {
						t.Errorf("%v: flush calls %q, want %q", tc.mode, stderr.b, want)
					}
				}
			}
		})
	}
}

type limitedLog struct{ b []byte }

func (l *limitedLog) Write(p []byte) (int, error) { l.b = append(l.b, p...); return len(p), nil }
