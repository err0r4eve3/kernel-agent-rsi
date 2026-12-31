package synth

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

func TestProveRouteNamesTheBrokenValue(t *testing.T) {
	t.Parallel()
	b := func(guard string) routeBranch { return routeBranch{guard: guard, target: "x"} }
	const domain = routeVar + " >= 0"
	for _, c := range []struct {
		name     string
		branches []routeBranch
		want     string
	}{
		{"partition", []routeBranch{b(domain + " && " + routeVar + " <= 9"), b(routeVar + " > 9")}, ""},
		{"gap", []routeBranch{b(domain + " && " + routeVar + " <= 9"), b(routeVar + " > 10")}, "no route branch takes 10"},
		{"overlap", []routeBranch{b(domain + " && " + routeVar + " <= 9"), b(routeVar + " >= 9")}, "both take 9"},
		{"dead branch", firstMatch(domain, []string{routeVar + " <= 9", routeVar + " <= 4", ""}, []string{"1", "2", "0"}), "can never run"},
	} {
		err := proveRoute(domain, c.branches)
		if (err == nil) != (c.want == "") || (err != nil && !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s: got %v, want %q", c.name, err, c.want)
		}
	}
}

func routeTensor(name string, shape ...int64) adapter.WorkloadTensor {
	return adapter.WorkloadTensor{Name: name, Shape: shape}
}

func routeSpecialists(small, large map[int]float64) []PythonSpecialist {
	return []PythonSpecialist{
		{ID: "small", Source: "def run(x, y=None):\n    return x + 1\n", CaseLatenciesUs: small},
		{ID: "large", Source: "def run(x, y=None):\n    return x * 1 + 1\n", CaseLatenciesUs: large},
	}
}

// The generated text is what runs, so a damaged text must fail although the plan is right.
func TestRouterCertificateReadsTheGeneratedSource(t *testing.T) {
	t.Parallel()
	cases := []int{1, 2}
	wl := map[int]adapter.WorkloadCase{
		1: {Case: 1, Tensors: []adapter.WorkloadTensor{routeTensor("x", 1024)}},
		2: {Case: 2, Tensors: []adapter.WorkloadTensor{routeTensor("x", 65536)}},
	}
	plan := &physicalRoutePlan{kind: routeByNumel, thresholds: []physicalThreshold{{limit: 33280, eIdx: 1}}}
	specs := routeSpecialists(nil, nil)
	slots := []string{"large", "small"}
	want := map[int]string{1: "small", 2: "large"}
	src := renderPythonRouterSource([]PythonSpecialist{specs[1], specs[0]}, plan, map[int]int{0: 0, 1: 1}, cases, wl, false)
	if _, err := certifyPythonRoute(src, plan, cases, wl, want, slots); err != nil {
		t.Fatal(err)
	}
	for _, m := range [][2]string{
		{"if numel <= 33280:", "if numel <= 512:"},
		{"if numel <= 33280:", "if numel < 33280:"},
		{"        return 1\n    return 0\n", "        return 0\n    return 1\n"},
		{"    return 0\n\ndef run", "\ndef run"},
	} {
		bad := strings.Replace(src, m[0], m[1], 1)
		if bad == src {
			t.Fatalf("the source has no %q:\n%s", m[0], src)
		}
		if _, err := certifyPythonRoute(bad, plan, cases, wl, want, slots); err == nil {
			t.Errorf("%q -> %q was accepted", m[0], m[1])
		}
	}

	entry := "int run(int n) {\n    if ((long long)(n) <= 100LL) {\n        return _karsi_sp0_run(n);\n    }\n    if ((long long)(n) <= 200LL) {\n        return _karsi_sp1_run(n);\n    }\n    return _karsi_sp0_run(n);\n}\n"
	scales := map[int]int64{1: 50, 2: 150, 3: 900}
	ids := map[int]string{1: "a", 2: "b", 3: "a"}
	if _, err := certifyNativeRoute(entry, 0, 3, []int{1, 2, 3}, scales, ids, []string{"a", "b"}); err != nil {
		t.Fatal(err)
	}
	for _, m := range [][2]string{{"200LL", "100LL"}, {"200LL", "120LL"}, {"    return _karsi_sp0_run(n);\n}", "}"}} {
		if _, err := certifyNativeRoute(strings.Replace(entry, m[0], m[1], 1), 0, 3, []int{1, 2, 3}, scales, ids, []string{"a", "b"}); err == nil {
			t.Errorf("native %q -> %q was accepted", m[0], m[1])
		}
	}
}

func TestPythonRouterCountsEveryTensorAndEmptyAxes(t *testing.T) {
	t.Parallel()
	res, ok, err := SynthesizePythonBucketRouter([]int{1, 2}, map[int]float64{1: 100, 2: 200}, []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{routeTensor("x", 1024), routeTensor("y", 0)}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{routeTensor("x", 1024), routeTensor("y", 65536)}},
	}, routeSpecialists(map[int]float64{1: 40, 2: 180}, map[int]float64{1: 95, 2: 60}))
	if err != nil || !ok {
		t.Fatalf("ok=%t err=%v", ok, err)
	}
	// run(x, y=y) passes one tensor by position and one by name. Both count, as in the plan.
	if strings.Contains(res.Source, "if numel == 0 and kwargs") || !strings.Contains(res.Source, "if kwargs:") {
		t.Fatalf("the router leaves out tensors that the caller passes by name:\n%s", res.Source)
	}

	// 128 and 256 are multiples of 128, and so is 0. The plan puts an empty axis with the unaligned cases.
	res, ok, err = SynthesizePythonBucketRouter([]int{1, 2, 3, 4, 5}, map[int]float64{1: 100, 2: 100, 3: 100, 4: 100, 5: 100}, []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{routeTensor("x", 0)}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{routeTensor("x", 128)}},
		{Case: 3, Tensors: []adapter.WorkloadTensor{routeTensor("x", 200)}},
		{Case: 4, Tensors: []adapter.WorkloadTensor{routeTensor("x", 256)}},
		{Case: 5, Tensors: []adapter.WorkloadTensor{routeTensor("x", 300)}},
	}, routeSpecialists(map[int]float64{1: 90, 2: 40, 3: 90, 4: 40, 5: 90}, map[int]float64{1: 40, 2: 90, 3: 40, 4: 90, 5: 40}))
	if err != nil || !ok || !strings.Contains(res.Source, "> 0 and t.shape[0] % 128 == 0") {
		t.Fatalf("ok=%t err=%v\n%s", ok, err, res.Source)
	}
}
