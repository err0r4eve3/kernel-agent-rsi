package probe

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestDetectProfilerReadinessTiersAndVendorDiscovery(t *testing.T) {
	tmp := t.TempDir()
	pathDir := filepath.Join(tmp, "bin")
	vendorDir := filepath.Join(tmp, "opt-maca", "tools", "mcProfiler")
	if err := os.MkdirAll(pathDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(vendorDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Empty PATH and empty vendor dirs -> tier=none; adding python3 on PATH -> exact tier=compiler_static.
	rNone := detectProfilerReadinessWithVendorDirs(pathDir, nil)
	if rNone.Tier != "none" || len(rNone.StaticCompilers) != 0 || len(rNone.HardwarePMU) != 0 {
		t.Fatalf("expected tier=none with empty PATH/vendor dirs, got %+v", rNone)
	}

	writeExec := func(dir, name string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	pyPath := writeExec(pathDir, "python3")
	rStatic := detectProfilerReadinessWithVendorDirs(pathDir, nil)
	if rStatic.Tier != "compiler_static" {
		t.Fatalf("expected tier=compiler_static when only python3 is on PATH, got %+v", rStatic)
	}
	if len(rStatic.StaticCompilers) != 1 || rStatic.StaticCompilers[0] != pyPath {
		t.Fatalf("expected StaticCompilers=[%s], got %v", pyPath, rStatic.StaticCompilers)
	}

	// 2. Vendor SDK binary off PATH is auto-discovered and flagged in UnlinkedVendorBins.
	mcPath := writeExec(vendorDir, "mcProfiler")
	rVendor := detectProfilerReadinessWithVendorDirs(pathDir, []string{vendorDir})
	if rVendor.Tier != "hardware_pmu" {
		t.Fatalf("expected tier=hardware_pmu with vendor mcProfiler, got %+v", rVendor)
	}
	foundUnlinked := false
	for _, u := range rVendor.UnlinkedVendorBins {
		if u == mcPath {
			foundUnlinked = true
		}
	}
	if !foundUnlinked {
		t.Fatalf("expected %s in UnlinkedVendorBins, got %v", mcPath, rVendor.UnlinkedVendorBins)
	}
	if !strings.Contains(rVendor.Summary, "not_on_PATH=") {
		t.Fatalf("expected not_on_PATH hint in summary, got %q", rVendor.Summary)
	}

	// 3. Once vendor dir is on PATH, UnlinkedVendorBins no longer flags mcProfiler.
	rLinked := detectProfilerReadinessWithVendorDirs(pathDir+string(os.PathListSeparator)+vendorDir, []string{vendorDir})
	for _, u := range rLinked.UnlinkedVendorBins {
		if u == mcPath {
			t.Fatalf("did not expect %s in UnlinkedVendorBins when on PATH", mcPath)
		}
	}

	// 4. Platform-filtered OrderedCandidates prioritizes vendor Tier 1 -> Tier 2 and keeps full unlinked path.
	tracerDir := filepath.Join(tmp, "opt-maca", "tools", "mcTracer")
	cudaDir := filepath.Join(tmp, "cuda-bin")
	rocmDir := filepath.Join(tmp, "rocm-bin")
	for _, d := range []string{tracerDir, cudaDir, rocmDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	mtPath := writeExec(tracerDir, "mcTracer")
	ncuPath := writeExec(cudaDir, "ncu")
	nsysPath := writeExec(cudaDir, "nsys")
	rocPath := writeExec(rocmDir, "rocprofv3")

	rMulti := detectProfilerReadinessWithVendorDirs(pathDir, []string{vendorDir, tracerDir, cudaDir, rocmDir})
	macaCands := rMulti.OrderedCandidates("metax-maca-xcore1500")
	if len(macaCands) != 2 || macaCands[0].Backend != "mcprofiler" || macaCands[0].Binary != mcPath ||
		macaCands[1].Backend != "mctracer" || macaCands[1].Binary != mtPath {
		t.Fatalf("unexpected MACA candidates: %+v", macaCands)
	}
	cudaCands := rMulti.OrderedCandidates("sm_89")
	if len(cudaCands) != 2 || cudaCands[0].Binary != ncuPath || cudaCands[1].Binary != nsysPath {
		t.Fatalf("unexpected CUDA candidates: %+v", cudaCands)
	}
	rocmCands := rMulti.OrderedCandidates("gfx1100")
	if len(rocmCands) != 1 || rocmCands[0].Backend != "rocprofv3" || rocmCands[0].Binary != rocPath {
		t.Fatalf("unexpected ROCm candidates: %+v", rocmCands)
	}

	// 5. Public entrypoint also discovers extra vendor directories.
	// The host can have a real mcProfiler, which the default directories find first, so the directory adds a ncu too.
	rPublic := DetectProfilerReadiness(pathDir, []string{vendorDir, cudaDir})
	if rPublic.Tier != "hardware_pmu" || !slices.Contains(rPublic.HardwarePMU, mcPath) && !slices.Contains(rPublic.HardwarePMU, ncuPath) {
		t.Fatalf("the extra directories are not in %+v", rPublic)
	}
}
