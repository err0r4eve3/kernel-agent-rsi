package bench

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

func TestDA71_VerifyBenchmarkSuiteRejectsMissingChecksumsSplitsAndRowSchemas(t *testing.T) {
	dir := t.TempDir()
	calib := []BenchCalibCase{{
		Schema: BenchSuiteSchemaV1, CaseID: "c1", Category: "oracle_anti_cheat",
		OperatorID: "op1", ExpectedVerdict: "FAIL", Description: "desc",
	}}
	tasks := []BenchCampaignTask{{
		Schema: BenchSuiteSchemaV1, TaskID: "t1", OperatorID: "op1", Tier: "core8",
		BottleneckClass: "mem", SupportedArchs: []string{"sm_89"},
		DirectionalByteFloorExpr: "x", DefaultLaunchFloorUs: 1.0,
		RecommendedWallSeconds: 60, RecommendedGPUSeconds: 30,
	}}
	evol := []BenchEvolSample{{
		Schema: BenchSuiteSchemaV1, SampleID: "e1", Split: "rlvr_confirmed", RunID: "r1",
		Seq: 1, ArchTag: "sm_89", OperatorID: "op1", OriginRegime: "autonomous_agent",
		CompletenessTier: datarsi.CompletenessFull, RunVerdict: "CONFIRMED", StepVerdict: "GAIN",
		SourceSHA256: "abc", BlobRelPath: "blobs/abc.py",
	}}
	writeValid := func(suite string) BenchmarkSuiteManifest {
		s1, err := proc.WriteJSONL(filepath.Join(suite, filepath.FromSlash(CalibCasesRelPath)), calib)
		if err != nil {
			t.Fatal(err)
		}
		s2, err := proc.WriteJSONL(filepath.Join(suite, filepath.FromSlash(CampaignTasksRel)), tasks)
		if err != nil {
			t.Fatal(err)
		}
		s3, err := proc.WriteJSONL(filepath.Join(suite, filepath.FromSlash(EvolSamplesRel)), evol)
		if err != nil {
			t.Fatal(err)
		}
		m := BenchmarkSuiteManifest{
			Schema: BenchSuiteSchemaV1, CalibCaseCount: 1, CampaignTaskCount: 1, CampaignCore8Count: 1,
			EvolSampleCount: 1,
			EvolBySplit:     map[string]int{"rlvr_confirmed": 1},
			TrackChecksums:  map[string]string{CalibCasesRelPath: s1, CampaignTasksRel: s2, EvolSamplesRel: s3},
		}
		b, _ := json.MarshalIndent(m, "", "  ")
		if err := os.WriteFile(filepath.Join(suite, BenchManifestFile), b, 0o644); err != nil {
			t.Fatal(err)
		}
		return m
	}

	okDir := filepath.Join(dir, "ok")
	baseM := writeValid(okDir)
	if _, err := VerifyBenchmarkSuite(okDir); err != nil {
		t.Fatalf("valid suite failed: %v", err)
	}

	// 1. Missing TrackChecksums entry must fail.
	missSumDir := filepath.Join(dir, "miss-sum")
	writeValid(missSumDir)
	m1 := baseM
	m1.TrackChecksums = map[string]string{CalibCasesRelPath: baseM.TrackChecksums[CalibCasesRelPath]}
	b1, _ := json.Marshal(m1)
	_ = os.WriteFile(filepath.Join(missSumDir, BenchManifestFile), b1, 0o644)
	if _, err := VerifyBenchmarkSuite(missSumDir); err == nil {
		t.Fatalf("expected VerifyBenchmarkSuite to reject omitted TrackChecksums")
	}

	// 2. Missing EvolBySplit entry must fail.
	missSplitDir := filepath.Join(dir, "miss-split")
	writeValid(missSplitDir)
	m2 := baseM
	m2.EvolBySplit = map[string]int{}
	b2, _ := json.Marshal(m2)
	_ = os.WriteFile(filepath.Join(missSplitDir, BenchManifestFile), b2, 0o644)
	if _, err := VerifyBenchmarkSuite(missSplitDir); err == nil {
		t.Fatalf("expected VerifyBenchmarkSuite to reject omitted EvolBySplit")
	}

	// 3. Invalid calib row schema must fail.
	badRowDir := filepath.Join(dir, "bad-row")
	badCalib := []BenchCalibCase{{Schema: "", CaseID: "", Category: "unknown"}}
	s1, _ := proc.WriteJSONL(filepath.Join(badRowDir, filepath.FromSlash(CalibCasesRelPath)), badCalib)
	s2, _ := proc.WriteJSONL(filepath.Join(badRowDir, filepath.FromSlash(CampaignTasksRel)), tasks)
	s3, _ := proc.WriteJSONL(filepath.Join(badRowDir, filepath.FromSlash(EvolSamplesRel)), evol)
	m3 := baseM
	m3.TrackChecksums = map[string]string{CalibCasesRelPath: s1, CampaignTasksRel: s2, EvolSamplesRel: s3}
	b3, _ := json.Marshal(m3)
	_ = os.WriteFile(filepath.Join(badRowDir, BenchManifestFile), b3, 0o644)
	if _, err := VerifyBenchmarkSuite(badRowDir); err == nil {
		t.Fatalf("expected VerifyBenchmarkSuite to reject invalid calib row schema")
	}
}

func TestDA73_And_DA74_SKBTemplateCompareAndInputSnapshots(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not available")
	}
	dir := t.TempDir()
	tmplPath := filepath.Join(dir, "skb_adapter.py")
	if err := os.WriteFile(tmplPath, []byte(skbAdapterPyTemplate), 0o644); err != nil {
		t.Fatal(err)
	}
	testPy := filepath.Join(dir, "run_checks.py")
	body := `import importlib.util, math, sys, types

class Arr(list):
    def __sub__(self, other):
        return Arr([a - b for a, b in zip(self, other)])
    def abs(self):
        return Arr([abs(x) for x in self])
    def __gt__(self, other):
        return Arr([a > b for a, b in zip(self, other)])
    def __add__(self, other):
        return Arr([a + b for a, b in zip(self, other)])
    def __radd__(self, other):
        return Arr([other + a for a in self])
    def __rmul__(self, other):
        return Arr([other * a for a in self])
    def __or__(self, other):
        return Arr([bool(a) or bool(b) for a, b in zip(self, other)])
    def __and__(self, other):
        return Arr([bool(a) and bool(b) for a, b in zip(self, other)])
    def __invert__(self):
        return Arr([not bool(x) for x in self])
    def __ne__(self, other):
        return Arr([a != b for a, b in zip(self, other)])
    def __eq__(self, other):
        return Arr([a == b for a, b in zip(self, other)])
    def any(self):
        return self
    def sum(self):
        return self
    def numel(self):
        return len(self)
    def item(self):
        return int(sum(1 for x in self if x)) if all(isinstance(x, bool) for x in self) else bool(any(self))
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return Arr([x for x, keep in zip(self, idx) if keep])
        return super().__getitem__(idx)
    def __setitem__(self, idx, val):
        if isinstance(idx, list):
            for i, keep in enumerate(idx):
                if keep:
                    super().__setitem__(i, val)
        else:
            super().__setitem__(idx, val)
    def max(self):
        return self
    def item_float(self):
        return float(max(self)) if self else 0.0

class FakeArr(Arr):
    def item(self):
        if any(isinstance(x, float) for x in self):
            return float(max(self))
        return int(sum(1 for x in self if x))
    def view(self, _):
        return self
    def numpy(self):
        return self
    def tobytes(self):
        return repr(list(self)).encode()

class FakeTensor:
    def __init__(self, vals, dtype="float32"):
        self.vals = list(vals)
        self.dtype = dtype
        self.shape = (len(self.vals),)
    def numel(self):
        return len(self.vals)
    def detach(self):
        return self
    def float(self):
        return self
    def cpu(self):
        return FakeArr(self.vals)
    def contiguous(self):
        return self
    def view(self, _):
        return self
    def numpy(self):
        return self
    def tobytes(self):
        return repr(self.vals).encode()

torch = types.ModuleType("torch")
torch.Tensor = FakeTensor
torch.bool = "bool"
torch.uint8 = "uint8"
torch.float16 = "float16"
torch.bfloat16 = "bfloat16"
torch.float32 = "float32"
torch.float64 = "float64"
torch.iinfo = lambda dt: (_ for _ in ()).throw(TypeError("not int"))
torch.isinf = lambda a: FakeArr([math.isinf(x) for x in a])
torch.isnan = lambda a: FakeArr([math.isnan(x) for x in a])
torch.sign = lambda a: FakeArr([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in a])
torch.isfinite = lambda a: FakeArr([math.isfinite(x) for x in a])
sys.modules["torch"] = torch

spec = importlib.util.spec_from_file_location("skb_mod", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# DA73: inf vs finite, inf vs -inf, ref NaN vs finite must fail; same-sign inf passes.
assert mod.compare_outputs("c", [FakeTensor([float("inf")])], [FakeTensor([float("inf")])]) is None
assert mod.compare_outputs("c", [FakeTensor([1.0])], [FakeTensor([float("inf")])]) is not None
assert mod.compare_outputs("c", [FakeTensor([float("-inf")])], [FakeTensor([float("inf")])]) is not None
assert mod.compare_outputs("c", [FakeTensor([float("inf")])], [FakeTensor([1.0])]) is not None
assert mod.compare_outputs("c", [FakeTensor([0.0])], [FakeTensor([float("nan")])]) is not None

# DA74: nested tensors in dicts and tuple/list args must be protected and snapshotted.
nested = {"x": [FakeTensor([1.0, 2.0])], "out": FakeTensor([0.0])}
prot = mod.protected_input_buffers(nested)
assert "x" in prot and "out" not in prot
snap = mod.snapshot_tensors(prot)
assert len(snap) == 1 and snap[0][0] == "x[0]"
nested["x"][0].vals[0] = 9.0
assert mod.tensor_digest(snap[0][1]) != snap[0][2]

tup = (FakeTensor([3.0]), FakeTensor([4.0]))
snap_tup = mod.snapshot_tensors(mod.protected_input_buffers(tup))
assert len(snap_tup) == 2
tup[1].vals[0] = 8.0
assert mod.tensor_digest(snap_tup[1][1]) != snap_tup[1][2]
print("OK")
`
	if err := os.WriteFile(testPy, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(python, testPy, tmplPath).CombinedOutput()
	if err != nil || !strings.Contains(string(out), "OK") {
		t.Fatalf("python check failed: err=%v\n%s", err, out)
	}
}
