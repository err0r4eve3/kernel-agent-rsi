package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func newLongEffTestService(t *testing.T, dir string, latencyLogicPy string) (*CampaignService, string) {
	t.Helper()
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"rocm","vendor":"AMD","device_name":"RX 7900 XTX","arch":"gfx1100","device_count":1}`)
	t.Setenv("KARSI_JOB_ENV_PASSTHROUGH", "ANTIGRAVITY_CREDENTIAL_SCOPE,ANTIGRAVITY_CSRF_TOKEN")
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = vc.Close() })

	ctrlSrc := `import torch
import torch.nn as nn
# CONTROL_KERNEL
class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x
`
	ctrlPath := filepath.Join(dir, "reference.py")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	resPy := filepath.Join(dir, "eff_resident.py")
	resBody := "#!/usr/bin/env python3\nimport hashlib, json, sys\n" + latencyLogicPy + `
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    req = json.loads(line)
    src = open(req["source_path"]).read()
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
        print(json.dumps({"id": req.get("id", 0), "ok": True, "results": {str(c): mk(c) for c in req["cases"]}}))
    else:
        print(json.dumps({"id": req.get("id", 0), "ok": True, "result": mk(req.get("case", 1))}))
    sys.stdout.flush()
`
	if err := os.WriteFile(resPy, []byte(resBody), 0o755); err != nil {
		t.Fatal(err)
	}
	bridgePy := filepath.Join(dir, "eff_bridge.py")
	bridgeBody := "#!/usr/bin/env python3\nimport hashlib, json, sys\n" + latencyLogicPy + `
args = sys.argv[1:]
action = args[0] if args else "bench-multi"
src_path = ""
cases = [1, 2]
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
	cfg := OptimizeConfig{
		ControlPath:       ctrlPath,
		Cases:             []int{1, 2},
		PairedProcs:       3,
		PairedSamples:     2,
		TimingMode:        "cold",
		FlushBytes:        1024,
		Monitor:           "noop",
		ObjectiveMode:     "geomean",
		SearchResidentT2:  true,
		SkipT0:            true,
		EnableLongHorizon: true,
		ArchSpec:          &verify.ArchSpec{Name: "rx7900xtx-gfx1100"},
	}
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"rocm","vendor":"AMD","device_name":"RX 7900 XTX","arch":"gfx1100","device_count":1}`)
	t.Setenv("KARSI_JOB_ENV_PASSTHROUGH", "ANTIGRAVITY_CREDENTIAL_SCOPE,ANTIGRAVITY_CSRF_TOKEN")
	svc := &CampaignService{
		Root:     filepath.Join(dir, ".karsi"),
		FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{Optimize: cfg}, []string{ctrlPath, resPy, bridgePy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			c := spec.Optimize
			c.Verifier = vc
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
			c.T1Resident = rw
			c.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridgePy}, SupportsMultiCase: true}
			return c, func() { _ = rw.Close() }, nil
		},
		WorkerCmd: []string{"/bin/sh", "-c", "sleep 2"},
		MaxWait:   10 * time.Second,
	}
	return svc, ctrlPath
}

func TestQuickEvalWarmOrderAndIdenticalParentNeverRegresses(t *testing.T) {
	dir := t.TempDir()
	callLog := filepath.Join(dir, "calls.log")
	resPy := filepath.Join(dir, "cold_first.py")
	resBody := `#!/usr/bin/env python3
import hashlib, json, sys
log_path = ` + `"` + callLog + `"` + `
first_done = False
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    src = open(req["source_path"]).read()
    label = "cand"
    us = 38.0
    if "CONTROL_KERNEL" in src:
        label, us = "root", 200.0
    elif "PARENT_KERNEL" in src:
        label, us = "parent", 40.0
    if not first_done:
        first_done = True
        us *= 1.72  # cold RX 7900 XTX boost ramp penalty on very first GPU call
    with open(log_path, "a") as f:
        f.write(label + "\n")
    sha = hashlib.sha256(src.encode()).hexdigest()
    mk = lambda c: {
        "source_sha256": sha, "correct": True, "compile_ok": True, "corner_checks_passed": True,
        "samples_us": [us, us], "median_us": us, "gpu_event_us": us,
        "cold_protocol": {"schema": "kernel-agent-rsi-cold/v1", "timing_mode": "cold", "samples": 2, "flush_bytes": 1024, "pre_call_flushes": 2, "aggregation": "median"},
        "environment_protocol": {"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
    }
    print(json.dumps({"id": req.get("id", 0), "ok": True, "results": {str(c): mk(c) for c in req["cases"]}}))
    sys.stdout.flush()
`
	if err := os.WriteFile(resPy, []byte(resBody), 0o755); err != nil {
		t.Fatal(err)
	}
	rootSrc := "def run(x):\n    # CONTROL_KERNEL\n    return x\n"
	parentSrc := "def run(x):\n    # PARENT_KERNEL\n    return x + 1\n"
	rootPath := filepath.Join(dir, "ref.py")
	candPath := filepath.Join(dir, "cand.py")
	_ = os.WriteFile(rootPath, []byte(rootSrc), 0o644)
	_ = os.WriteFile(candPath, []byte(parentSrc), 0o644)

	rr := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
	defer rr.Close()
	r := &optimizeRun{
		ext:         ".py",
		ctrlRaw:     []byte(rootSrc),
		outDir:      dir,
		sharedCache: dir,
		baselineUs:  make(map[int]float64),
		cfg: OptimizeConfig{
			ControlPath:   rootPath,
			Cases:         []int{1},
			T1Resident:    rr,
			PairedSamples: 2,
			ObjectiveMode: "geomean",
		},
	}

	// 1. Unmodified parent source (s0016 == s0007 scenario) must never report <1.0x against itself.
	ctx := withQuickEvalParent(context.Background(), "s0007", parentSrc)
	rep, err := r.measureDraft(ctx, candPath, parentSrc, []int{1})
	if err != nil {
		t.Fatalf("measureDraft identical parent: %v", err)
	}
	logged, _ := os.ReadFile(callLog)
	calls := strings.Fields(string(logged))
	if len(calls) < 2 || calls[0] != "root" {
		t.Fatalf("expected warm-first ordering starting with root, got %v", calls)
	}
	if rep["verdict"] != "PASS_FASTER" {
		t.Fatalf("expected identical parent to yield PASS_FASTER, got %v (parent_speedup=%v)", rep["verdict"], rep["parent_speedup"])
	}
	if got, _ := rep["parent_speedup"].(float64); got != 1.0 {
		t.Fatalf("expected parent_speedup=1.0 for identical parent, got %v", got)
	}
	caseUs, _ := rep["case_us"].(string)
	if !strings.Contains(caseUs, "1:") || !strings.Contains(caseUs, "us") {
		t.Fatalf("expected inline case_us string in quick report, got %q", caseUs)
	}

	// 2. Distinct candidate must measure parent BEFORE candidate on warm clocks.
	_ = os.WriteFile(callLog, nil, 0o644)
	cand2Src := "def run(x):\n    return x + 2\n"
	_ = os.WriteFile(candPath, []byte(cand2Src), 0o644)
	rep2, err := r.measureDraft(ctx, candPath, cand2Src, []int{1})
	if err != nil {
		t.Fatalf("measureDraft distinct cand: %v", err)
	}
	logged2, _ := os.ReadFile(callLog)
	calls2 := strings.Fields(string(logged2))
	if !reflect.DeepEqual(calls2, []string{"parent", "cand"}) {
		t.Fatalf("expected parent-then-cand warm order, got %v", calls2)
	}
	if rep2["verdict"] != "PASS_FASTER" {
		t.Fatalf("expected faster candidate (38us vs 40us) to be PASS_FASTER, got %v (%v)", rep2["verdict"], rep2["parent_speedup"])
	}
}

func TestRouterSynthPrunesSubPercentNoiseThirdSpecialist(t *testing.T) {
	cases := []int{1, 2, 3, 4, 5, 6}
	baseUs := map[int]float64{
		1: 324.0, 2: 1878.0, 3: 2000.0, 4: 10820.0, 5: 7290.0, 6: 8120.0,
	}
	wls := []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "k", Shape: []int64{1, 1024, 2, 128}, NumEl: 262144}}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "k", Shape: []int64{1, 8192, 2, 128}, NumEl: 2097152}}},
		{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "k", Shape: []int64{4, 4096, 2, 128}, NumEl: 4194304}}},
		{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "k", Shape: []int64{8, 8192, 2, 128}, NumEl: 16777216}}},
		{Case: 5, Tensors: []adapter.WorkloadTensor{{Name: "k", Shape: []int64{16, 4096, 2, 128}, NumEl: 16777216}}},
		{Case: 6, Tensors: []adapter.WorkloadTensor{{Name: "k", Shape: []int64{8, 4096, 4, 128}, NumEl: 16777216}}},
	}
	mk := func(tag string) string {
		return "import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, k):\n        x = " + tag + "\n        return k\n"
	}

	// Exact measured latencies from long1800_r1: s0012 wins c1/c2 strongly; s0023 vs s0024 differ <1% on c4/c5/c6.
	res, ok, err := SynthesizePythonBucketRouter(cases, baseUs, wls, []PythonSpecialist{
		{ID: "s0012", Source: mk("12"), CaseLatenciesUs: map[int]float64{1: 27.26, 2: 31.26, 3: 49.66, 4: 94.82, 5: 120.40, 6: 123.78}},
		{ID: "s0023", Source: mk("23"), CaseLatenciesUs: map[int]float64{1: 34.82, 2: 39.00, 3: 48.74, 4: 72.96, 5: 102.22, 6: 100.66}},
		{ID: "s0024", Source: mk("24"), CaseLatenciesUs: map[int]float64{1: 30.56, 2: 35.48, 3: 46.80, 4: 75.18, 5: 101.22, 6: 100.30}},
	})
	if err != nil || !ok {
		t.Fatalf("expected 2-specialist router synthesis to succeed, got ok=%v err=%v", ok, err)
	}
	if len(res.SelectedIDs) != 2 {
		t.Fatalf("expected noise-pruned 2-specialist router [s0024 s0012], got %v (map=%v)", res.SelectedIDs, res.CaseToVariantID)
	}
	for _, id := range res.SelectedIDs {
		if id == "s0023" {
			t.Fatalf("expected noisy 3rd specialist s0023 to be pruned, got %v", res.SelectedIDs)
		}
	}
}

func TestFinishAutoPromotesBestQuickWinnerWhenNoScoreChampion(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	logic := `
def eval_latency_for_case(src: str, cid: int) -> float:
    if "fast_quick" in src: return 10.0
    if "slow_quick" in src: return 50.0
    return 100.0
`
	svc, _ := newLongEffTestService(t, dir, logic)
	maxSubs := int64(2)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "quick-rescue", MaxSubmissions: &maxSubs}); err != nil {
		t.Fatal(err)
	}
	makeCand := func(name, tag string) string {
		p := filepath.Join(dir, name)
		src := "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        # " + tag + "\n        return x\n"
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	var pSlow, pFast string
	pSlow = makeCand("slow.py", "slow_quick")
	pFast = makeCand("fast.py", "fast_quick")
	for _, p := range []string{pSlow, pFast} {
		raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "quick-rescue", Path: p, Parent: "root", Purpose: campaign.PurposeQuick, Family: "fusion",
		})
		if err != nil {
			t.Fatalf("quick submit %s: %v", p, err)
		}
		if err := svc.Worker(ctx, "quick-rescue", "job-"+raw.(SubmissionReply).ID); err != nil {
			t.Fatalf("worker %s: %v", p, err)
		}
		resRaw, _ := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "quick-rescue", Submission: raw.(SubmissionReply).ID})
		t.Logf("quick %s state=%s reason=%q result=%s", filepath.Base(p), resRaw.(SubmissionReply).State, resRaw.(SubmissionReply).Reason, string(resRaw.(SubmissionReply).Result))
	}
	svc.MaxWait = 50 * time.Millisecond
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "quick-rescue"})
	_ = svc.Worker(ctx, "quick-rescue", "job-promote")
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "quick-rescue"})
	_ = svc.Worker(ctx, "quick-rescue", "job-confirm")
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "quick-rescue"})
	if err != nil {
		t.Fatalf("Finish quick-rescue failed: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED auto-promoted quick champion, got %+v", finRep)
	}
	if finRep.Champion.GainPct < 89.0 {
		t.Fatalf("expected best quick winner (~90%% gain), got %.2f%%", finRep.Champion.GainPct)
	}
}

func TestSweepRejectsSubOneHalfPctKnobNoiseAndPromotesSynchronously(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	logic := `
def eval_latency_for_case(src: str, cid: int) -> float:
    if "BLOCK = 256" in src: return 99.5
    if "BLOCK = 512" in src: return 80.0
    return 100.0
`
	svc, _ := newLongEffTestService(t, dir, logic)
	svc.MaxWait = 30 * time.Second
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "sweep-noise"}); err != nil {
		t.Fatal(err)
	}
	noisePath := filepath.Join(dir, "noise.py")
	noiseSrc := "import torch\nimport torch.nn as nn\nBLOCK = 128\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        return x\n"
	_ = os.WriteFile(noisePath, []byte(noiseSrc), 0o644)

	waitSec := 30
	sw1Raw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "sweep-noise", Mode: "knobs", Path: noisePath,
		Params: map[string][]string{"BLOCK": {"256"}}, Promote: true, WaitSeconds: &waitSec,
	})
	if err != nil {
		t.Fatalf("noise sweep: %v", err)
	}
	sw1 := sw1Raw.(CampaignSweepReply)
	if sw1.PromotedSubmission != nil || !strings.Contains(sw1.NextStep, ">1.5%") {
		t.Fatalf("expected +0.5%% knob winner NOT to promote with >1.5%% message, got %+v", sw1)
	}

	// Verify +25% knob winner promotes synchronously and waits for terminal worker completion.
	realPath := filepath.Join(dir, "real.py")
	realSrc := "import torch\nimport torch.nn as nn\nBLOCK = 128\n# real\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        return x\n"
	_ = os.WriteFile(realPath, []byte(realSrc), 0o644)
	doneWorker := make(chan struct{})
	go func() {
		defer close(doneWorker)
		for range 250 {
			time.Sleep(20 * time.Millisecond)
			o, closeDB, oerr := svc.open(ctx, "sweep-noise")
			if oerr != nil {
				return
			}
			subs, _ := o.DB.ListSubmissions(ctx, o.ID, "")
			closeDB()
			for _, sub := range subs {
				if sub.State == store.SubmissionQueued {
					if err := svc.Worker(ctx, "sweep-noise", sub.ID+"-w1"); err != nil {
						t.Errorf("sweep worker: %v", err)
					}
					return
				}
				if sub.State == store.SubmissionRunning {
					return
				}
			}
		}
	}()
	sw2Raw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "sweep-noise", Mode: "knobs", Path: realPath,
		Params: map[string][]string{"BLOCK": {"512"}}, Promote: true, WaitSeconds: &waitSec,
	})
	<-doneWorker
	if err != nil {
		t.Fatalf("real gain sweep: %v", err)
	}
	sw2 := sw2Raw.(CampaignSweepReply)
	if sw2.PromotedSubmission == nil || sw2.PromotedSubmission.State != store.SubmissionDone {
		t.Fatalf("expected synchronous terminal PromotedSubmission, got sw2=%+v promo=%+v", sw2, sw2.PromotedSubmission)
	}
	var vr struct {
		Verdict string `json:"verdict"`
	}
	_ = json.Unmarshal(sw2.PromotedSubmission.Result, &vr)
	if !strings.Contains(sw2.NextStep, "no campaign_result call needed") || vr.Verdict != "GAIN" {
		t.Fatalf("expected completed synchronous promotion NextStep & GAIN verdict, got verdict=%q next=%q", vr.Verdict, sw2.NextStep)
	}
}
