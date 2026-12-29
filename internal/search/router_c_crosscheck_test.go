package search

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDispatchRouterC11AndCPP17Parity(t *testing.T) {
	t.Parallel()
	ccPath, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("cc not available on PATH")
	}

	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	// 3D FlashMLA shape matrix: [batch, seq_q, seq_kv] -> 3 variants.
	features := [][]float64{
		{1, 1, 1024},
		{1, 1, 16384},
		{8, 1, 4096},
		{8, 1, 32768},
		{16, 128, 4096},
		{16, 256, 16384},
		{32, 512, 32768},
		{64, 1024, 65536},
	}
	latencies := [][]float64{
		{18, 10, 26}, // decode_splitkv wins
		{42, 16, 55}, // decode_splitkv wins
		{30, 15, 38}, // decode_splitkv wins
		{90, 28, 95}, // decode_splitkv wins
		{60, 72, 24}, // prefill_mma wins
		{120, 140, 42},
		{280, 310, 88},
		{640, 700, 190},
	}
	variantIDs := []string{"baseline", "decode_splitkv", "prefill_mma"}
	fnames := []string{"batch", "seq_q", "seq_kv"}

	rrep, err := c.FitRouterReport(features, latencies, 24, 0, "interpolate")
	if err != nil {
		t.Fatalf("FitRouterReport: %v", err)
	}
	hdr := RenderDispatchHeader(rrep, fnames, variantIDs)
	tmp := t.TempDir()
	hdrPath := filepath.Join(tmp, "dispatch_router.h")
	if err := os.WriteFile(hdrPath, []byte(hdr), 0o644); err != nil {
		t.Fatal(err)
	}

	// Build 60+ test vectors: 8 training sites, 48 interior interpolated points, OOB, edge values.
	var pts [][3]float64
	var extraps []int
	for _, f := range features {
		pts = append(pts, [3]float64{f[0], f[1], f[2]})
		extraps = append(extraps, 1)
	}
	for _, b := range []float64{1, 4, 12, 32} {
		for _, sq := range []float64{1, 64, 512} {
			for _, skv := range []float64{1024, 8192, 24576, 65536} {
				pts = append(pts, [3]float64{b, sq, skv})
				extraps = append(extraps, 0)
			}
		}
	}
	// Out-of-bounds tests (extrapolate=0 must fallback to 0; extrapolate=1 interpolates).
	pts = append(pts,
		[3]float64{0, 1, 2048},
		[3]float64{128, 1, 131072},
		[3]float64{128, 2048, 131072},
		[3]float64{-1, 1, 2048},
	)
	extraps = append(extraps, 0, 0, 1, 1)

	var cInit strings.Builder
	for i, p := range pts {
		cInit.WriteString(fmt.Sprintf("  {%.12g, %.12g, %.12g}, /* %d */\n", p[0], p[1], p[2], i))
	}
	var eInit strings.Builder
	for i, e := range extraps {
		if i > 0 {
			eInit.WriteString(", ")
		}
		eInit.WriteString(strconv.Itoa(e))
	}

	cHarness := fmt.Sprintf(`#include <math.h>
#include <stdio.h>
#include <string.h>
#include %q
int main(void) {
  static const double pts[%d][3] = {
%s  };
  static const int extraps[%d] = {%s};
  for (int i = 0; i < %d; ++i) {
    int idx = karsi_select_variant(pts[i], extraps[i]);
    const char* name = karsi_select_variant_name(pts[i], extraps[i]);
    printf("%%d %%s\n", idx, name);
  }
  double nan_pt[3] = {NAN, 1.0, 1024.0};
  double inf_pt[3] = {1.0, INFINITY, 1024.0};
  double ninf_pt[3] = {1.0, 1.0, -INFINITY};
  if (karsi_select_variant(NULL, 1) != KARSI_ROUTER_FALLBACK) return 2;
  if (karsi_select_variant(nan_pt, 1) != KARSI_ROUTER_FALLBACK) return 3;
  if (karsi_select_variant(inf_pt, 1) != KARSI_ROUTER_FALLBACK) return 4;
  if (karsi_select_variant(ninf_pt, 1) != KARSI_ROUTER_FALLBACK) return 5;
  if (strcmp(karsi_select_variant_name(NULL, 0), "baseline") != 0) return 6;
  return 0;
}
`, hdrPath, len(pts), cInit.String(), len(extraps), eInit.String(), len(pts))

	cSrc := filepath.Join(tmp, "parity.c")
	cBin := filepath.Join(tmp, "parity_c11")
	if err := os.WriteFile(cSrc, []byte(cHarness), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(ccPath, "-Wall", "-Wextra", "-Werror", "-std=c11", cSrc, "-lm", "-o", cBin).CombinedOutput(); err != nil {
		t.Fatalf("C11 compile failed: %v\n%s", err, string(out))
	}
	gotOut, err := exec.Command(cBin).Output()
	if err != nil {
		t.Fatalf("C11 parity exec failed: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(gotOut)), "\n")
	if len(lines) != len(pts) {
		t.Fatalf("expected %d output lines, got %d", len(pts), len(lines))
	}

	rmapBytes, _ := json.Marshal(rrep)
	var rmap map[string]any
	_ = json.Unmarshal(rmapBytes, &rmap)

	for i, p := range pts {
		fields := strings.Fields(lines[i])
		if len(fields) != 2 {
			t.Fatalf("bad output line %d: %q", i, lines[i])
		}
		gotIdx, _ := strconv.Atoi(fields[0])
		gotName := fields[1]
		if gotName != variantIDs[gotIdx] {
			t.Fatalf("variant name mismatch at %d: idx=%d name=%q want=%q", i, gotIdx, gotName, variantIDs[gotIdx])
		}
		if math.IsNaN(p[0]) || p[0] < 0 {
			if gotIdx != 0 {
				t.Fatalf("negative/NaN input at %d should fallback to 0, got %d", i, gotIdx)
			}
			continue
		}
		wantIdx, werr := c.SelectRouter(rmap, []float64{p[0], p[1], p[2]}, extraps[i] != 0)
		if werr != nil {
			t.Fatalf("Rust SelectRouter[%d]: %v", i, werr)
		}
		if gotIdx != wantIdx {
			t.Fatalf("C11 vs Rust mismatch at %d (%v extrap=%d): C=%d Rust=%d", i, p, extraps[i], gotIdx, wantIdx)
		}
	}

	// C++17 compilation AND runtime parity check against C11/Rust output.
	t.Run("cpp17_runtime_parity", func(t *testing.T) {
		cxxPath, err := exec.LookPath("c++")
		if err != nil {
			t.Fatalf("C++ compiler (c++) not available: %v", err)
		}
		cppSrc := filepath.Join(tmp, "parity.cpp")
		if err := os.WriteFile(cppSrc, []byte(cHarness), 0o644); err != nil {
			t.Fatalf("write parity.cpp: %v", err)
		}
		cppBin := filepath.Join(tmp, "parity_cpp17")
		if out, err := exec.Command(cxxPath, "-Wall", "-Wextra", "-Werror", "-std=c++17", cppSrc, "-lm", "-o", cppBin).CombinedOutput(); err != nil {
			t.Fatalf("C++17 compile failed: %v\n%s", err, string(out))
		}
		cppOut, err := exec.Command(cppBin).Output()
		if err != nil {
			t.Fatalf("C++17 parity exec failed: %v", err)
		}
		if string(cppOut) != string(gotOut) {
			t.Fatalf("C++17 runtime output diverged from C11/Rust:\n--- C++17 ---\n%s\n--- C11 ---\n%s", string(cppOut), string(gotOut))
		}
	})
}
