package search

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

func TestDiskRouteBaselinePersistsAcrossRunsAndIsolatesRoutes(t *testing.T) {
	dir := t.TempDir()
	ctrlPath := filepath.Join(dir, "baseline.py")
	ctrlSrc := []byte("def run(x):\n    return x\n")
	if err := os.WriteFile(ctrlPath, ctrlSrc, 0o644); err != nil {
		t.Fatal(err)
	}
	cachePath := filepath.Join(dir, "t1-cache.json")
	runner := &adapter.Runner{BridgeCmd: []string{"karsi", "adapter-synthetic"}, SupportsMultiCase: true}
	resWorker := &adapter.ResidentWorker{Cmd: []string{"python3", "fi_harness.py", "resident"}}

	makeRun := func() *optimizeRun {
		return &optimizeRun{
			cfg: OptimizeConfig{
				ControlPath: ctrlPath,
				Cases:       []int{1, 2},
				Adapter:     runner,
				T1Resident:  resWorker,
				TimingMode:  "cold",
				FlushBytes:  8 << 20,
			},
			cacheFile:  cachePath,
			ctrlRaw:    ctrlSrc,
			baselineUs: make(map[int]float64),
		}
	}

	r1 := makeRun()
	u1, u2 := 120.5, 240.0
	r1.saveDiskRouteBaseline(caseMeasurements{
		route: routeResident,
		results: map[int]adapter.MeasureResult{
			1: {Correct: true, MedianUs: &u1, GPUEventUs: &u1},
			2: {Correct: true, MedianUs: &u2, GPUEventUs: &u2},
		},
	})

	// Fresh worker optimizeRun must hit persisted resident baseline without colliding with routeMulti.
	r2 := makeRun()
	gotRes := r2.loadDiskRouteBaseline(routeResident, []int{1, 2})
	if len(gotRes) != 2 || gotRes[1] != 120.5 || gotRes[2] != 240.0 {
		t.Fatalf("expected resident disk baseline hit [120.5, 240.0], got %v", gotRes)
	}
	gotMulti := r2.loadDiskRouteBaseline(routeMulti, []int{1, 2})
	if len(gotMulti) != 0 {
		t.Fatalf("expected routeMulti not to collide with routeResident baseline, got %v", gotMulti)
	}
}
