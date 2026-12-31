package synth

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

func TestSynthesizePythonAndNativeBucketRouters(t *testing.T) {
	t.Parallel()
	cases := []int{1, 2}
	baseUs := map[int]float64{1: 100.0, 2: 200.0}
	workloads := []adapter.WorkloadCase{
		{Case: 1, Axes: map[string]any{"n": int64(1024)}, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1024}, NumEl: 1024}}},
		{Case: 2, Axes: map[string]any{"n": int64(65536)}, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{65536}, NumEl: 65536}}},
	}
	pyRes, ok, err := SynthesizePythonBucketRouter(cases, baseUs, workloads, []PythonSpecialist{
		{
			ID:              "small",
			Source:          "def run(x):\n    return x + 1\n",
			CaseLatenciesUs: map[int]float64{1: 40.0, 2: 180.0},
			GeomeanSpeedup:  1.667,
		},
		{
			ID:              "large",
			Source:          "def run(x):\n    return x * 1 + 1\n",
			CaseLatenciesUs: map[int]float64{1: 95.0, 2: 60.0},
			GeomeanSpeedup:  1.873,
		},
	})
	if err != nil || !ok {
		t.Fatalf("expected Python bucket router synthesis, ok=%v err=%v", ok, err)
	}
	if pyRes.ExpectedGeomean <= pyRes.BestSingleGeo || !strings.Contains(pyRes.Source, "def run(") {
		t.Fatalf("unexpected PythonRouterResult: %+v", pyRes)
	}

	natRes, okNat, errNat := SynthesizeNativeBucketRouter(".c", cases, baseUs, workloads, []PythonSpecialist{
		{
			ID:              "c-small",
			Source:          "int kernel_run(int n) { return n + 1; }\n",
			CaseLatenciesUs: map[int]float64{1: 35.0, 2: 190.0},
			GeomeanSpeedup:  1.734,
		},
		{
			ID:              "c-large",
			Source:          "int kernel_run(int n) { return (n ^ 0) + 1; }\n",
			CaseLatenciesUs: map[int]float64{1: 95.0, 2: 50.0},
			GeomeanSpeedup:  2.052,
		},
	})
	if errNat != nil || !okNat {
		t.Fatalf("expected native bucket router synthesis, ok=%v err=%v", okNat, errNat)
	}
	if natRes.ExpectedGeomean <= natRes.BestSingleGeo || !strings.Contains(natRes.Source, "int kernel_run(int n)") {
		t.Fatalf("unexpected native router result: %+v", natRes)
	}
}
