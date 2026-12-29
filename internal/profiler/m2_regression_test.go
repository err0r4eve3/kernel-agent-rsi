package profiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDA200_ZeroShmemWaitDoesNotMaskMemoryOrComputePrescription(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	cacheDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(cacheDir, "phase_cycles.json"), []byte(`{"total_cycles":2000,"gvm_wait_pct":80.0,"bsm_wait_pct":0.0,"compute_issue_pct":10.0,"epilogue_pct":10.0}`), 0o644); err != nil {
		t.Fatal(err)
	}
	diag := diagnoseCycleTraceDir(vc, cacheDir)
	if strings.Contains(diag, "shmem_wait") {
		t.Fatalf("zero shmem_wait must not be emitted in phase_cycles line: %q", diag)
	}
	presc := PrependBottleneckRatioPrescription(diag, "xcore1500")
	if !strings.HasPrefix(presc, "[prescription: MEMORY_BOUND") {
		t.Fatalf("expected MEMORY_BOUND prescription when shmem_wait=0%%, got:\n%s", presc)
	}

	// Explicit zero shmem_wait=0.0% in text must also not trigger ONCHIP_WSM_L2.
	direct := PrependBottleneckRatioPrescription("gmem_wait=80.0% shmem_wait=0.0% compute=10.0%", "xcore1500")
	if !strings.HasPrefix(direct, "[prescription: MEMORY_BOUND") {
		t.Fatalf("expected MEMORY_BOUND when shmem_wait=0.0%%, got:\n%s", direct)
	}
	// Positive shmem_wait must still trigger ONCHIP_WSM_L2.
	onchip := PrependBottleneckRatioPrescription("gmem_wait=5.0% shmem_wait=45.0% compute=20.0%", "xcore1500")
	if !strings.HasPrefix(onchip, "[prescription: ONCHIP_WSM_L2") {
		t.Fatalf("expected ONCHIP_WSM_L2 when shmem_wait>0, got:\n%s", onchip)
	}
}

func TestDA218_ProfilerRanksAndSharesByTotalTimeAndCalls(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	csvBody := `Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
80.0,100000,100,1000.0,1000.0,900,1200,50.0,short_frequent_kernel
20.0,25000,1,25000.0,25000.0,25000,25000,0.0,slow_once_kernel
`
	csvPath := filepath.Join(t.TempDir(), "nsys.csv")
	if err := os.WriteFile(csvPath, []byte(csvBody), 0o644); err != nil {
		t.Fatal(err)
	}
	rep := NewProfilerProbe("nsys", RunConfig{
		Backend:   BackendNSys,
		ParseFile: csvPath,
		Verifier:  vc,
	}).Check(t.Context())

	if got, _ := rep.Metrics["primary_kernel"].(string); got != "short_frequent_kernel" {
		t.Fatalf("expected primary_kernel=short_frequent_kernel, got %v", got)
	}
	if share, _ := rep.Metrics["top_kernel_share_pct"].(float64); share < 79.9 || share > 80.1 {
		t.Fatalf("expected top_kernel_share_pct=80.0, got %v", rep.Metrics["top_kernel_share_pct"])
	}
	sum, _ := rep.Metrics["summary"].(string)
	lines := strings.Split(strings.TrimSpace(sum), "\n")
	if len(lines) < 2 || !strings.HasPrefix(lines[0], "short_frequent_kernel:") || !strings.Contains(lines[0], "hotspot=80.0%") {
		t.Fatalf("expected short_frequent_kernel ranked first with hotspot=80.0%%, got:\n%s", sum)
	}
}
