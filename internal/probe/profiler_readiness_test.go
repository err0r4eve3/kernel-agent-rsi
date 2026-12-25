package probe

import (
	"os"
	"path/filepath"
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

	// 1. Empty PATH and empty vendor dir -> tier=none (unless default /usr/local/cuda etc. exist; isolate by checking compiler_static first).
	writeExec := func(dir, name string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	writeExec(pathDir, "python3")
	rStatic := DetectProfilerReadiness(pathDir, nil)
	if rStatic.Tier == "none" {
		t.Fatalf("expected at least compiler_static when python3 is on PATH, got %+v", rStatic)
	}

	// 2. Vendor SDK binary off PATH is auto-discovered and flagged in UnlinkedVendorBins.
	mcPath := writeExec(vendorDir, "mcProfiler")
	rVendor := DetectProfilerReadiness(pathDir, []string{vendorDir})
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
	rLinked := DetectProfilerReadiness(pathDir+string(os.PathListSeparator)+vendorDir, []string{vendorDir})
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

	rMulti := DetectProfilerReadiness(pathDir, []string{vendorDir, tracerDir, cudaDir, rocmDir})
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
	if len(rocmCands) < 1 || rocmCands[0].Backend != "rocprofv3" || rocmCands[0].Binary != rocPath {
		t.Fatalf("unexpected ROCm candidates: %+v", rocmCands)
	}
}
