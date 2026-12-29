package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeM4ResidentAndBridge(t *testing.T, dir string) (string, string) {
	t.Helper()
	// Physics model of 4 shape buckets:
	// Case 1 (shape [1, 128]): small decode shape -> BLOCK = 128 is fastest (6.0 us vs 18.0 us for BLOCK=512, control=30.0 us)
	// Case 2 (shape [16, 128]): small-medium -> BLOCK = 128 is fastest (8.0 us vs 16.0 us for BLOCK=512, control=32.0 us)
	// Case 3 (shape [512, 1024]): medium-large -> BLOCK = 512 is fastest (15.0 us vs 35.0 us for BLOCK=128, control=60.0 us)
	// Case 4 (shape [4096, 1024]): large streaming -> BLOCK = 512 is fastest (40.0 us vs 95.0 us for BLOCK=128, control=160.0 us)
	// A synthesized Python per-bucket router combining BLOCK=128 (for small shapes) and BLOCK=512 (for large shapes)
	// achieves [6.0, 8.0, 15.0, 40.0] us -> geomean 4.16x vs ~2.7x for any single kernel!
	logic := `
import re, types

CASE_SHAPES = {1: (1, 128), 2: (16, 128), 3: (512, 1024), 4: (4096, 1024)}

class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)
    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

def _latency_for_block(block: int, cid: int) -> float:
    if block == 128:
        return {1: 6.0, 2: 8.0, 3: 35.0, 4: 95.0}[cid]
    if block == 512:
        return {1: 18.0, 2: 16.0, 3: 15.0, 4: 40.0}[cid]
    return {1: 12.0, 2: 12.0, 3: 24.0, 4: 65.0}[cid]

def eval_latency_for_case(src: str, cid: int) -> float:
    ctrl = {1: 30.0, 2: 32.0, 3: 60.0, 4: 160.0}[cid]
    if "CONTROL_KERNEL" in src:
        return ctrl
    # For a synthesized router, ACTUALLY execute its select_bucket_slot(args, kwargs) on the case's tensor shape
    # and resolve the routed slot's SPEC_V<slot>_BLOCK constant. Inverted or wrong routing branches will pick
    # the wrong block and suffer the true slow latency!
    if "def select_bucket_slot(" in src and "BucketVariant0Model" in src:
        idx = src.find("BUCKET_NUMEL_THRESHOLDS")
        if idx < 0:
            idx = src.find("def select_bucket_slot(")
        end = src.find("\nclass ", idx)
        snippet = src[idx:end] if end > idx else src[idx:]
        fake_torch = types.SimpleNamespace(is_tensor=lambda x: isinstance(x, _FakeTensor))
        ns = {"torch": fake_torch}
        exec(snippet, ns)
        slot = int(ns["select_bucket_slot"]((_FakeTensor(CASE_SHAPES[cid]),), {}))
        m = re.search(rf"SPEC_V{slot}_BLOCK\s*=\s*(\d+)", src)
        if not m:
            raise RuntimeError(f"routed slot {slot} missing SPEC_V{slot}_BLOCK")
        return _latency_for_block(int(m.group(1)), cid)
    m = re.search(r"\bBLOCK\s*=\s*(\d+)", src)
    if m:
        return _latency_for_block(int(m.group(1)), cid)
    return _latency_for_block(256, cid)
`
	resPy := filepath.Join(dir, "m4_resident.py")
	resBody := "#!/usr/bin/env python3\nimport hashlib, json, sys\n" + logic + `
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = open(req["source_path"]).read()
    # Execute real Python syntax compile check on every candidate (including synthesized router!).
    try:
        compile(src, req["source_path"], "exec")
    except SyntaxError as exc:
        err = {"source_sha256": "bad", "correct": False, "compile_ok": False, "compile_stderr": str(exc), "error_stage": "compile"}
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): err for c in (req.get("cases") or [1])}}))
        sys.stdout.flush()
        continue
    sha = hashlib.sha256(src.encode()).hexdigest()
    samples = max(2, int(req.get("samples") or 2))
    flush = int(req.get("flush_bytes") or 1024)
    def mk(c):
        c = int(c)
        us = eval_latency_for_case(src, c)
        return {
            "source_sha256": sha, "native_signature": "sig-" + sha[:12],
            "correct": True, "compile_ok": True, "corner_checks_passed": True,
            "n_regs": 48, "n_spills": 0, "shared_bytes": 4096,
            "samples_us": [us]*samples, "median_us": us, "gpu_event_us": us,
            "cache_dir": req.get("cache_dir") or ("/tmp/" + sha[:8]),
            "cold_protocol": {"schema": "kernel-agent-rsi-cold/v1", "timing_mode": "cold", "samples": samples, "flush_bytes": flush, "pre_call_flushes": samples, "aggregation": "median"},
            "environment_protocol": {"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
        }
    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): mk(c) for c in req["cases"]}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": mk(req.get("case", 1))}))
    sys.stdout.flush()
`
	if err := os.WriteFile(resPy, []byte(resBody), 0o755); err != nil {
		t.Fatal(err)
	}

	bridgePy := filepath.Join(dir, "m4_bridge.py")
	bridgeBody := "#!/usr/bin/env python3\nimport hashlib, json, sys\n" + logic + `
args = sys.argv[1:]
action = args[0]
src_path = ""
cases = [1]
samples = 2
flush = 1024
i = 1
while i < len(args):
    if args[i] == "--source": src_path = args[i+1]; i += 2
    elif args[i] == "--case": cases = [int(args[i+1])]; i += 2
    elif args[i] == "--cases": cases = [int(x) for x in args[i+1].split(",") if x]; i += 2
    elif args[i] == "--samples": samples = max(2, int(args[i+1])); i += 2
    elif args[i] == "--flush-bytes": flush = int(args[i+1]); i += 2
    else: i += 1
src = open(src_path).read()
compile(src, src_path, "exec")
sha = hashlib.sha256(src.encode()).hexdigest()
def mk(c):
    us = eval_latency_for_case(src, c)
    return {
        "source_sha256": sha, "native_signature": "sig-" + sha[:12],
        "correct": True, "compile_ok": True, "corner_checks_passed": True,
        "samples_us": [us]*samples, "median_us": us, "gpu_event_us": us,
        "cache_dir": "/tmp/" + sha[:8],
        "cold_protocol": {"schema": "kernel-agent-rsi-cold/v1", "timing_mode": "cold", "samples": samples, "flush_bytes": flush, "pre_call_flushes": samples, "aggregation": "median"},
        "environment_protocol": {"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
    }
if action.endswith("-multi"):
    print(json.dumps({"results": {str(c): mk(c) for c in cases}}))
else:
    print(json.dumps(mk(cases[0])))
`
	if err := os.WriteFile(bridgePy, []byte(bridgeBody), 0o755); err != nil {
		t.Fatal(err)
	}
	return resPy, bridgePy
}

func TestM4ZeroLLMSweepAndPythonBucketRouterSynthesisPassT0AndFullShapes(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	resPy, bridgePy := writeM4ResidentAndBridge(t, dir)
	ctrlPath := filepath.Join(dir, "control.py")
	ctrlSrc := `import torch
import torch.nn as nn
import triton
import triton.language as tl

# CONTROL_KERNEL
@triton.jit
def _base_kern(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs))

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _base_kern[(1,)](x, out, N=128)
        return out
`
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	candTemplate := `import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 256

@triton.jit
def _silu_kern(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, v, mask=mask)

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, BLOCK),)
        _silu_kern[grid](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out
`
	candPath := filepath.Join(dir, "cand_tunable.py")
	if err := os.WriteFile(candPath, []byte(candTemplate), 0o644); err != nil {
		t.Fatal(err)
	}

	root := filepath.Join(dir, "campaigns")
	memRoot := filepath.Join(root, "memory")
	hwDir, _ := filepath.Abs("../../hardware")
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"cuda","vendor":"NVIDIA","device_name":"NVIDIA L4","arch":"sm_89","device_count":1}`)

	svc := &CampaignService{
		Root:     root,
		FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:      ctrlPath,
					Cases:            []int{1, 2, 3, 4},
					LintPolicy:       &verify.PreflightPolicy{Language: "triton"},
					HardwareDir:      hwDir,
					MemoryRoot:       memRoot,
					Monitor:          "mock",
					SearchResidentT2: true,
					TimingMode:       "cold",
					FlushBytes:       1024,
					PairedProcs:      3,
					PairedSamples:    2,
				},
			}, []string{resPy, bridgePy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridgePy}, SupportsMultiCase: true}
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
			cfg.T1Resident = rw
			cfg.Verifier = vc
			ms, err := memory.Open(cfg.MemoryRoot, vc)
			if err != nil {
				rw.Close()
				return cfg, nil, err
			}
			cfg.MemoryStore = ms
			return cfg, func() {
				ms.Close()
				rw.Close()
			}, nil
		},
		WorkerCmd: idleWorkerCmd,
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "l4-m4"}); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	// Write realistic workloads.json so exact shape tuples & numel buckets are synthesized!
	wl := adapter.WorkloadReport{
		Available: true,
		Cases: []adapter.WorkloadCase{
			{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1, 128}, DType: "bfloat16", NumEl: 128}}},
			{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{16, 128}, DType: "bfloat16", NumEl: 2048}}},
			{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{512, 1024}, DType: "bfloat16", NumEl: 524288}}},
			{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{4096, 1024}, DType: "bfloat16", NumEl: 4194304}}},
		},
	}
	wb, _ := json.MarshalIndent(wl, "", "  ")
	if err := os.WriteFile(filepath.Join(root, "l4-m4", "workloads.json"), wb, 0o644); err != nil {
		t.Fatal(err)
	}

	// Call campaign_sweep via tools.Registry (zero LLM gateway configured!).
	reg := tools.NewRegistry()
	tools.RegisterCampaignTools(reg, svc, nil)
	outSynthPath := filepath.Join(dir, "synthesized_winner.py")
	rawArgs, _ := json.Marshal(tools.CampaignSweepArgs{
		Campaign: "l4-m4",
		Mode:     "auto",
		Path:     candPath,
		Parent:   "root",
		OutPath:  outSynthPath,
		Promote:  true,
	})
	tres := reg.Dispatch(ctx, "campaign_sweep", rawArgs)
	if !tres.OK {
		t.Fatalf("campaign_sweep failed: %s", tres.Error)
	}
	rep := tres.Data.(CampaignSweepReply)
	if !rep.Synthesized || !rep.T0LintPassed || !rep.AllShapesCorrect || !rep.CornerChecksPassed {
		t.Fatalf("expected synthesized, T0-clean, full-shape-verified router, got %+v", rep)
	}
	// Portfolio geomean: ((30/6)*(32/8)*(60/15)*(160/40))^0.25 = (5 * 4 * 4 * 4)^0.25 = 320^0.25 = 4.229x!
	if rep.GeomeanSpeedup < 4.20 {
		t.Fatalf("expected synthesized geomean >= 4.20x (beating single BLOCK=128/256/512 ~2.7x), got %.3fx (%+v)", rep.GeomeanSpeedup, rep)
	}
	if len(rep.RoutingTable) != 4 || rep.RoutingTable[1] == rep.RoutingTable[4] {
		t.Fatalf("expected small shape 1 and large shape 4 routed to distinct specialists, got %+v", rep.RoutingTable)
	}

	// Double-check the synthesized .py file directly against karsi-verify T0 lint and anti-overfitting rules!
	synthBytes, err := os.ReadFile(outSynthPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(synthBytes), "EXACT_SHAPE_ROUTE") {
		t.Fatalf("synthesized router must not emit EXACT_SHAPE_ROUTE dictionary:\n%s", string(synthBytes))
	}
	if !strings.Contains(string(synthBytes), "BUCKET_NUMEL_THRESHOLDS") {
		t.Fatalf("expected monotonic BUCKET_NUMEL_THRESHOLDS in synthesized router:\n%s", string(synthBytes))
	}
	lrep, err := vc.LintKernel(string(synthBytes), &verify.PreflightPolicy{Language: "triton"})
	if err != nil {
		t.Fatalf("LintKernel error: %v", err)
	}
	if !lrep.Passed || lrep.ErrorCount != 0 {
		t.Fatalf("synthesized Python router failed karsi-verify T0 lint: %+v\nsource:\n%s", lrep, string(synthBytes))
	}

	// Pump the inline worker to finish the promoted T2 score submission and verify GAIN!
	if rep.PromotedSubmission == nil {
		t.Fatalf("expected PromotedSubmission when promote=true")
	}
	if err := svc.Worker(ctx, "l4-m4", "inline-m4"); err != nil {
		t.Fatal(err)
	}
	scoreDoneRaw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "l4-m4", Submission: rep.PromotedSubmission.ID})
	if err != nil {
		t.Fatal(err)
	}
	scoreDone := scoreDoneRaw.(SubmissionReply)
	if !strings.Contains(string(scoreDone.Result), `"accepted":true`) {
		t.Fatalf("expected promoted synthesized router accepted in full T2 score, got %s", string(scoreDone.Result))
	}
}

func TestSynthesizePythonBucketRouterDeduplicatesDeadNumStagesAndRejectsSawtoothNoise(t *testing.T) {
	cases := []int{1, 2, 3, 4}
	baseUs := map[int]float64{1: 40, 2: 40, 3: 40, 4: 40}
	wls := []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1, 128}, NumEl: 128}}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{128, 128}, NumEl: 16384}}},
		{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{512, 128}, NumEl: 65536}}},
		{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{4096, 128}, NumEl: 524288}}},
	}

	makeLoopFree := func(stages string) string {
		return `import torch
import torch.nn as nn
import triton
import triton.language as tl

NUM_STAGES = ` + stages + `

@triton.jit
def _moe_row_kern(x_ptr, out_ptr, E: tl.constexpr):
    offs = tl.arange(0, E)
    v = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, v)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        _moe_row_kern[(x.shape[0],)](x, out, E=128, num_warps=1, num_stages=NUM_STAGES)
        return out
`
	}

	// 1. Two loop-free @triton.jit kernels differing ONLY in dead NUM_STAGES (1 vs 3) must deduplicate (no router).
	_, ok, err := SynthesizePythonBucketRouter(cases, baseUs, wls, []PythonSpecialist{
		{ID: "s1", Source: makeLoopFree("1"), CaseLatenciesUs: map[int]float64{1: 10, 2: 12, 3: 10, 4: 12}},
		{ID: "s3", Source: makeLoopFree("3"), CaseLatenciesUs: map[int]float64{1: 12, 2: 10, 3: 12, 4: 10}},
	})
	if err != nil || ok {
		t.Fatalf("expected loop-free dead NUM_STAGES clones to deduplicate without synthesizing router, got ok=%v err=%v", ok, err)
	}

	// 2. Two distinct sources sharing the same compiled NativeSignature (.text/.hsaco) must also deduplicate.
	srcB := strings.ReplaceAll(makeLoopFree("1"), "num_warps=1", "num_warps=2")
	_, ok, err = SynthesizePythonBucketRouter(cases, baseUs, wls, []PythonSpecialist{
		{ID: "binA", Source: makeLoopFree("1"), NativeSignature: "artifact:same-hsaco", CaseLatenciesUs: map[int]float64{1: 10, 2: 20, 3: 20, 4: 20}},
		{ID: "binB", Source: srcB, NativeSignature: "artifact:same-hsaco", CaseLatenciesUs: map[int]float64{1: 20, 2: 10, 3: 10, 4: 10}},
	})
	if err != nil || ok {
		t.Fatalf("expected identical NativeSignature specialists to deduplicate, got ok=%v err=%v", ok, err)
	}

	// 3. Alternating saw-tooth measurement jitter (+0.8% / -0.8% across shapes) must not be memorized.
	_, ok, err = SynthesizePythonBucketRouter(cases, baseUs, wls, []PythonSpecialist{
		{ID: "vA", Source: makeLoopFree("1"), CaseLatenciesUs: map[int]float64{1: 9.92, 2: 10.08, 3: 9.92, 4: 10.08}},
		{ID: "vB", Source: srcB, CaseLatenciesUs: map[int]float64{1: 10.08, 2: 9.92, 3: 10.08, 4: 9.92}},
	})
	if err != nil || ok {
		t.Fatalf("expected saw-tooth jitter to be rejected without EXACT_SHAPE_ROUTE memorization, got ok=%v err=%v", ok, err)
	}
}

func TestSynthesizePythonBucketRouterAllRoutesPassKP39GraphCaptureLint(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("karsi-verify unavailable: %v", err)
	}
	defer vc.Close()

	makeModel := func(tag string) string {
		return `import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k_` + tag + `(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        _k_` + tag + `[(1,)](x, out, N=64)
        return out
`
	}
	makeRun := func(tag string) string {
		return `import torch
import triton
import triton.language as tl

@triton.jit
def _r_` + tag + `(x_ptr, y_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs) + tl.load(y_ptr + offs))

def run(x, y):
    out = torch.empty_like(x)
    _r_` + tag + `[(1,)](x, y, out, N=64)
    return out
`
	}
	unsafeRoot := `import torch
def run(x, y):
    idx = torch.nonzero(x)
    return idx + y
`

	// Route 1: single-tensor numel (class Model) + alignment split (def run, multi-tensor).
	cases := []int{1, 2, 3, 4}
	baseUs := map[int]float64{1: 100, 2: 100, 3: 100, 4: 100}
	wlsModel := []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1, 128}, NumEl: 128}}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{2, 128}, NumEl: 256}}},
		{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{64, 128}, NumEl: 8192}}},
		{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{128, 128}, NumEl: 16384}}},
	}
	resModel, ok, err := SynthesizePythonBucketRouter(cases, baseUs, wlsModel, []PythonSpecialist{
		{ID: "small", Source: makeModel("s"), CaseLatenciesUs: map[int]float64{1: 10, 2: 10, 3: 60, 4: 60}},
		{ID: "large", Source: makeModel("l"), CaseLatenciesUs: map[int]float64{1: 60, 2: 60, 3: 10, 4: 10}},
	})
	if err != nil || !ok {
		t.Fatalf("expected Model bucket router synthesis, got ok=%v err=%v", ok, err)
	}
	wlsAlign := []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{128, 64}, NumEl: 8192}, {Name: "y", Shape: []int64{128, 64}, NumEl: 8192}}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{129, 64}, NumEl: 8256}, {Name: "y", Shape: []int64{129, 64}, NumEl: 8256}}},
		{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{256, 64}, NumEl: 16384}, {Name: "y", Shape: []int64{256, 64}, NumEl: 16384}}},
		{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{257, 64}, NumEl: 16448}, {Name: "y", Shape: []int64{257, 64}, NumEl: 16448}}},
	}
	resAlign, ok, err := SynthesizePythonBucketRouter(cases, baseUs, wlsAlign, []PythonSpecialist{
		{ID: "aligned", Source: makeRun("a"), CaseLatenciesUs: map[int]float64{1: 10, 2: 60, 3: 10, 4: 60}},
		{ID: "tail", Source: makeRun("t"), CaseLatenciesUs: map[int]float64{1: 60, 2: 10, 3: 60, 4: 10}},
	})
	if err != nil || !ok {
		t.Fatalf("expected alignment run router synthesis, got ok=%v err=%v", ok, err)
	}

	// Route 3: unsafe root specialist using torch.nonzero must be excluded from router synthesis.
	resFiltered, ok, err := SynthesizePythonBucketRouter(cases, baseUs, wlsAlign, []PythonSpecialist{
		{ID: "unsafe_root", Source: unsafeRoot, CaseLatenciesUs: map[int]float64{1: 1, 2: 80, 3: 80, 4: 80}},
		{ID: "aligned", Source: makeRun("fa"), CaseLatenciesUs: map[int]float64{1: 10, 2: 60, 3: 10, 4: 60}},
		{ID: "tail", Source: makeRun("ft"), CaseLatenciesUs: map[int]float64{1: 60, 2: 10, 3: 60, 4: 10}},
	})
	if err != nil || !ok {
		t.Fatalf("expected router synthesis after filtering unsafe_root, got ok=%v err=%v", ok, err)
	}
	for _, id := range resFiltered.SelectedIDs {
		if id == "unsafe_root" {
			t.Fatalf("unsafe_root must not be selected into synthesized router, got %v", resFiltered.SelectedIDs)
		}
	}

	pol := &verify.PreflightPolicy{Language: "python"}
	for name, src := range map[string]string{
		"model_numel": resModel.Source,
		"run_align":   resAlign.Source,
		"filtered":    resFiltered.Source,
	} {
		for _, bad := range []string{".item(", ".tolist(", ".cpu(", ".numpy(", ".nonzero(", ".synchronize("} {
			if strings.Contains(src, bad) {
				t.Fatalf("synthesized router %s contains graph-unsafe call %q:\n%s", name, bad, src)
			}
		}
		lrep, lerr := vc.LintKernel(src, pol)
		if lerr != nil {
			t.Fatalf("LintKernel %s failed: %v", name, lerr)
		}
		if !lrep.Passed {
			t.Fatalf("synthesized router %s failed T0/KP39 lint: %+v\n%s", name, lrep.Diagnostics, src)
		}
	}
}

func TestCampaignSweepReportsSkippedKnobsWithoutPoisoningValidKnobs(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	resPy, bridgePy := writeM4ResidentAndBridge(t, dir)
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()

	ctrlSrc := `import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CONTROL_KERNEL
        return x
`
	ctrlPath := filepath.Join(dir, "control.py")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	candSrc := `import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 256

@triton.jit
def _kern(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask, other=0.0), mask=mask)

class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        _kern[(triton.cdiv(n, BLOCK),)](x, out, n, BLOCK=BLOCK, num_warps=4, num_stages=1)
        return out
`
	candPath := filepath.Join(dir, "cand.py")
	if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	root := filepath.Join(dir, "campaigns")
	memRoot := filepath.Join(root, "memory")
	hwDir, _ := filepath.Abs("../../hardware")
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"rocm","vendor":"AMD","device_name":"RX 7900 XTX","arch":"gfx1100","device_count":1}`)

	svc := &CampaignService{
		Root:     root,
		FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:      ctrlPath,
					Cases:            []int{1, 2, 3, 4},
					LintPolicy:       &verify.PreflightPolicy{Language: "triton"},
					HardwareDir:      hwDir,
					MemoryRoot:       memRoot,
					Monitor:          "mock",
					SearchResidentT2: true,
					TimingMode:       "cold",
					FlushBytes:       1024,
					PairedProcs:      3,
					PairedSamples:    2,
				},
			}, []string{resPy, bridgePy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridgePy}, SupportsMultiCase: true}
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
			cfg.T1Resident = rw
			cfg.Verifier = vc
			ms, err := memory.Open(cfg.MemoryRoot, vc)
			if err != nil {
				rw.Close()
				return cfg, nil, err
			}
			cfg.MemoryStore = ms
			return cfg, func() {
				ms.Close()
				rw.Close()
			}, nil
		},
		WorkerCmd: idleWorkerCmd,
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "skip-knobs"}); err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	maxT := 4
	raw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:  "skip-knobs",
		Mode:      "knobs",
		Path:      candPath,
		MaxTrials: &maxT,
		Params: map[string][]string{
			"maxnreg":    {"128", "160"},
			"num_stages": {"1", "2"},
			"BLOCK":      {"128", "512"},
		},
	})
	if err != nil {
		t.Fatalf("Sweep failed: %v", err)
	}
	rep := raw.(CampaignSweepReply)
	if !slices.Equal(rep.SkippedKnobs, []string{"maxnreg", "num_stages"}) {
		t.Fatalf("expected skipped_knobs=[maxnreg num_stages], got %+v", rep.SkippedKnobs)
	}
	if rep.TrialsEvaluated < 2 {
		t.Fatalf("expected valid BLOCK knob to still run trials, got evaluated=%d trials=%+v", rep.TrialsEvaluated, rep.Trials)
	}
	if !strings.Contains(rep.NextStep, "Skipped knob(s) [maxnreg]") || !strings.Contains(rep.NextStep, "dead num_stages") {
		t.Fatalf("expected next_step to report missing and dead num_stages knobs, got %q", rep.NextStep)
	}

	// Verify external workspace edit changing only dead num_stages on a loop-free @triton.jit parent
	// is intercepted by checkStuckBreaker at 0 quota instead of running quick+score.
	zeroWait := 0
	sub1Raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "skip-knobs",
		Path:        candPath,
		Parent:      "root",
		Purpose:     "score",
		WaitSeconds: &zeroWait,
	})
	if err != nil {
		t.Fatalf("initial Submit failed: %v", err)
	}
	sub1 := sub1Raw.(SubmissionReply)
	if err := svc.Worker(ctx, "skip-knobs", "job-"+sub1.ID); err != nil {
		t.Fatalf("Worker failed for %s: %v", sub1.ID, err)
	}
	deadStagePath := filepath.Join(dir, "cand_stage2.py")
	if err := os.WriteFile(deadStagePath, []byte(strings.Replace(candSrc, "num_stages=1", "num_stages=2", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	sub2Raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "skip-knobs",
		Path:        deadStagePath,
		Parent:      sub1.ID,
		Purpose:     "quick",
		WaitSeconds: &zeroWait,
	})
	if err != nil {
		t.Fatalf("dead num_stages Submit returned unexpected error: %v", err)
	}
	sub2 := sub2Raw.(SubmissionReply)
	if !sub2.StuckBroken || (sub2.Created != nil && *sub2.Created) || sub2.ID != sub1.ID {
		t.Fatalf("expected dead num_stages external edit intercepted by StuckBreaker reusing %s, got %+v", sub1.ID, sub2)
	}
}
