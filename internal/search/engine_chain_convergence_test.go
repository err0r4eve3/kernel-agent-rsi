package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestEngineChainColocatedContractStartSubmitFinishAndLessonHints(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	karsiRoot := filepath.Join(tmp, ".karsi")
	opDir := filepath.Join(tmp, "op_workspace")
	if err := os.MkdirAll(opDir, 0o755); err != nil {
		t.Fatal(err)
	}

	baselinePath := filepath.Join(opDir, "fused_norm_demo.c")
	if err := os.WriteFile(baselinePath, []byte("/* baseline */\nint run(const float *x, float *y) { y[0] = x[0]; return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Place a colocated contract.json next to baselinePath (NOT pre-copied into .karsi/contracts/)
	// to verify CampaignService.Start promotes it and Submit enforces T1-micro even after ControlPath
	// is rewritten to .karsi/<campaign>/sources/<sha256>.py.
	colocatedContract := harness.OperatorContract{
		Schema: harness.OperatorContractSchemaV1,
		Task:   "fused_norm_demo",
		Preconditions: []harness.PreconditionSpec{
			{
				ID:                 "P1_NO_INPLACE_MUTATION",
				Category:           "purity",
				Statement:          "Kernel must not mutate input tensor x in place",
				StaticPattern:      `INPLACE_MUTATION_BUG`,
				StaticMustNotMatch: true,
			},
		},
	}
	if _, err := harness.SaveOperatorContract(filepath.Join(opDir, "contract.json"), colocatedContract); err != nil {
		t.Fatalf("save colocated contract: %v", err)
	}

	// Seed an L2 episode with raw content-addressed hash summary + agent hypothesis in Content
	// to verify matchRelatedEpisodes surfaces Episode.Lesson() rather than the SHA-256 filename.
	memDir := store.MemoryDir(karsiRoot)
	epDir := filepath.Join(memDir, "episodes")
	if err := os.MkdirAll(epDir, 0o755); err != nil {
		t.Fatal(err)
	}
	ep := memory.Episode{
		ID:        "ep-lesson-1",
		Timestamp: "2026-12-29T10:00:00Z",
		Kind:      "experiment",
		Family:    "vectorize",
		Verdict:   "GAIN",
		Summary:   "screen 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef.c verdict=GAIN gain=+34.2% purity guard preserved",
		Content:   "Vectorize float4 loads while keeping read-only input buffer const",
		Metadata: map[string]string{
			memory.MetaArch: "gfx1100",
			memory.MetaTask: "other_norm_op",
		},
	}
	epRaw, err := json.Marshal(ep)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(epDir, "episodes.jsonl"), append(epRaw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}

	adpLog := filepath.Join(tmp, "adapter_calls.log")
	adpScript := filepath.Join(tmp, "mini_py_adapter.py")
	adpCode := `import argparse, json, shutil
p = argparse.ArgumentParser()
p.add_argument("cmd")
p.add_argument("--source", default="")
p.add_argument("--artifact", default="")
p.add_argument("--case", type=int, default=1)
p.add_argument("--cases", default="1,2")
p.add_argument("--samples", type=int, default=4)
a = p.parse_args()
if a.cmd != "inspect":
    with open(` + strconv.Quote(adpLog) + `, "a") as lf:
        lf.write(f"{a.cmd}:{a.source}:{a.artifact}\n")
if a.cmd == "inspect":
    print(json.dumps({"available": True, "cases": [{"case": 1, "summary": "B=1"}, {"case": 2, "summary": "B=2"}]}))
elif a.cmd == "compile":
    shutil.copyfile(a.source, a.artifact)
    print(json.dumps({"ok": True}))
elif a.cmd == "check":
    print(json.dumps({"correct": True}))
elif a.cmd == "check-multi":
    cs = [int(x) for x in a.cases.split(",") if x]
    print(json.dumps({"cases": {str(c): {"correct": True} for c in cs}}))
elif a.cmd == "bench":
    src = open(a.artifact).read()
    us = 50.0 if "FAST_CANDIDATE" in src else 100.0
    arr = [us + 0.05 * (i % 2) for i in range(max(a.samples, 4))]
    print(json.dumps({"samples_us": arr, "gpu_event_us": us, "wall_us": us + 2.0}))
elif a.cmd == "bench-multi":
    src = open(a.artifact).read()
    cs = [int(x) for x in a.cases.split(",") if x]
    us = 50.0 if "FAST_CANDIDATE" in src else 100.0
    out = {}
    for c in cs:
        arr = [us + 0.05 * (i % 2) for i in range(max(a.samples, 4))]
        out[str(c)] = {"samples_us": arr, "gpu_event_us": us, "wall_us": us + 2.0, "n_regs": 32, "n_spills": 0, "shared_bytes": 1024}
    print(json.dumps({"cases": out}))
`
	if err := os.WriteFile(adpScript, []byte(adpCode), 0o644); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(tmp, "adapter-spec.json")
	specDoc := adapter.CmdAdapterSpec{
		InspectCmd:       []string{"python3", "{spec_dir}/mini_py_adapter.py", "inspect", "--cases", "{cases}"},
		CompileCmd:       []string{"python3", "{spec_dir}/mini_py_adapter.py", "compile", "--source", "{source}", "--artifact", "{artifact}"},
		CheckCmd:         []string{"python3", "{spec_dir}/mini_py_adapter.py", "check", "--artifact", "{artifact}", "--case", "{case}"},
		BenchCmd:         []string{"python3", "{spec_dir}/mini_py_adapter.py", "bench", "--artifact", "{artifact}", "--case", "{case}"},
		CheckMultiCmd:    []string{"python3", "{spec_dir}/mini_py_adapter.py", "check-multi", "--artifact", "{artifact}", "--cases", "{cases}"},
		BenchMultiCmd:    []string{"python3", "{spec_dir}/mini_py_adapter.py", "bench-multi", "--artifact", "{artifact}", "--cases", "{cases}", "--samples", "{samples}"},
		StructuredErrors: true,
		TimeoutSec:       30,
	}
	sb, _ := json.MarshalIndent(specDoc, "", "  ")
	if err := os.WriteFile(specPath, sb, 0o644); err != nil {
		t.Fatal(err)
	}
	sealedFiles, missing, err := adapter.SealedFiles(specPath)
	if err != nil || len(missing) > 0 {
		t.Fatalf("SealedFiles: files=%v missing=%v err=%v", sealedFiles, missing, err)
	}
	bridgeCmd := []string{"go", "run", "../../cmd/kernel-agent-rsi", "adapter-cmd", "--spec", specPath}
	if binAbs, berr := filepath.Abs("../../bin/kernel-agent-rsi"); berr == nil {
		if _, stErr := os.Stat(binAbs); stErr == nil {
			bridgeCmd = []string{binAbs, "adapter-cmd", "--spec", specPath}
		}
	}

	svc := &CampaignService{
		Root:      karsiRoot,
		WorkerCmd: idleWorkerCmd, // pumpQueue does the work; without this the queue runs the campaign ID as a program
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   baselinePath,
					Cases:         []int{1, 2},
					TimingMode:    "warm",
					FlushBytes:    1024,
					PairedProcs:   4,
					PairedSamples: 4,
					AdaptiveT2:    false,
					ObjectiveMode: "geomean",
					SkipT0:        false,
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
					MemoryRoot:    memDir,
				},
				AdapterSpec: specPath,
			}, append([]string{}, sealedFiles...), nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			v, verr := verify.NewClient("")
			if verr != nil {
				return cfg, nil, verr
			}
			cfg.Verifier = v
			cfg.Adapter = &adapter.Runner{BridgeCmd: bridgeCmd}
			return cfg, func() { v.Close() }, nil
		},
	}

	pumpQueue := func(campID string) {
		for {
			db, oerr := store.Open(store.CampaignsDBPath(karsiRoot))
			if oerr != nil {
				t.Fatalf("open db: %v", oerr)
			}
			subs, _ := db.ListSubmissions(ctx, campID, store.SubmissionQueued)
			_ = db.Close()
			if len(subs) == 0 {
				break
			}
			if werr := svc.Worker(ctx, campID, subs[0].ID+"-inline"); werr != nil {
				t.Fatalf("Worker(%s): %v", campID, werr)
			}
		}
	}

	maxSubs := int64(6)
	startRaw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "c-engine-chain",
		Baseline:       baselinePath,
		AdapterSpec:    specPath,
		Cases:          []int{1, 2},
		MaxSubmissions: &maxSubs,
	})
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	startView := startRaw.(CampaignNextView)

	// 1. Verify Start promoted colocated contract into .karsi/contracts/<task>.json and exposed T1-micro redline.
	promotedPath := store.ContractPath(karsiRoot, "fused_norm_demo")
	if _, serr := os.Stat(promotedPath); serr != nil {
		t.Fatalf("expected Start to promote colocated contract into %s: %v", promotedPath, serr)
	}
	foundRedline := false
	for _, rl := range startView.T0Redlines {
		if strings.Contains(rl, "[T1-micro/fused_norm_demo]") {
			foundRedline = true
			break
		}
	}
	if !foundRedline {
		t.Fatalf("expected Start T0Redlines to advertise active T1-micro contract, got %v", startView.T0Redlines)
	}

	// 2. Submit a buggy candidate violating P1_NO_INPLACE_MUTATION and verify T1_MICRO short-circuit + Episode.Lesson related summary.
	badCand := filepath.Join(opDir, "cand_bad.c")
	if err := os.WriteFile(badCand, []byte("/* INPLACE_MUTATION_BUG */\nint run(const float *x, float *y) { y[0] = x[0]; return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	zeroWait := 0
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "c-engine-chain",
		Path:        badCand,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "vectorize",
		Hypothesis:  "mutate input in place to skip alloc",
		WaitSeconds: &zeroWait,
	}); err != nil {
		t.Fatalf("Submit badCand: %v", err)
	}
	pumpQueue("c-engine-chain")
	subBadRaw, err := svc.Result(ctx, tools.CampaignResultArgs{
		Campaign: "c-engine-chain",
	})
	if err != nil {
		t.Fatalf("Result badCand: %v", err)
	}
	subBad := subBadRaw.(SubmissionReply)
	if !strings.Contains(string(subBad.Result), `"stage":"T1_MICRO"`) && !strings.Contains(string(subBad.Result), `"error_stage":"T1_MICRO"`) {
		t.Fatalf("expected T1_MICRO stage recorded in badCand result, got %s", subBad.Result)
	}
	if calls, _ := os.ReadFile(adpLog); len(strings.TrimSpace(string(calls))) != 0 {
		t.Fatalf("expected T1_MICRO short-circuit to avoid invoking adapter compile/check/bench, got calls:\n%s", string(calls))
	}
	if !strings.Contains(subBad.NextStep, "P1_NO_INPLACE_MUTATION") {
		t.Fatalf("expected whitebox T1-micro precondition ID in NextStep, got %q", subBad.NextStep)
	}
	if len(subBad.RelatedEpisodes) == 0 {
		t.Fatalf("expected RelatedEpisodes match on family=vectorize")
	}
	if strings.Contains(subBad.RelatedEpisodes[0].Summary, "0123456789abcdef") ||
		!strings.Contains(subBad.RelatedEpisodes[0].Summary, "Vectorize float4 loads") ||
		!strings.Contains(subBad.RelatedEpisodes[0].Summary, "=>") {
		t.Fatalf("expected RelatedEpisodes summary to use Episode.Lesson() without SHA-256 noise, got %q", subBad.RelatedEpisodes[0].Summary)
	}

	// 3. Submit a valid fast candidate and Finish via CampaignService.Finish directly (not campaign run),
	// verifying Finish populates Autonomy receipt and caches it across idempotent re-reads.
	goodCand := filepath.Join(opDir, "cand_good.c")
	if err := os.WriteFile(goodCand, []byte("/* FAST_CANDIDATE */\nint run(const float *x, float *y) { y[0] = x[0] * 1.0f; return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "c-engine-chain",
		Path:        goodCand,
		Parent:      "root",
		Purpose:     "score",
		Family:      "vectorize",
		Hypothesis:  "vectorized clean const loads",
		WaitSeconds: &zeroWait,
	}); err != nil {
		t.Fatalf("Submit goodCand: %v", err)
	}
	pumpQueue("c-engine-chain")

	var finRep CampaignReport
	for range 4 {
		finRaw, ferr := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-engine-chain", WaitSeconds: &zeroWait})
		if ferr != nil {
			t.Fatalf("Finish: %v", ferr)
		}
		finRep = finRaw.(CampaignReport)
		if finRep.State == "closed" {
			break
		}
		pumpQueue("c-engine-chain")
	}
	if finRep.State != "closed" || finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected closed CONFIRMED report, got state=%s champ=%+v", finRep.State, finRep.Champion)
	}
	if finRep.Autonomy == nil || !finRep.Autonomy.CloseEpochSettled || finRep.Autonomy.ContractSHA256 == "" {
		t.Fatalf("expected Finish to settle Autonomy receipt (close_epoch+contract), got %+v", finRep.Autonomy)
	}
	// Verify cached receipt file exists and idempotent Finish rereads it WITHOUT re-settling.
	receiptPath := filepath.Join(karsiRoot, "c-engine-chain", "retro", "autonomy-receipt.json")
	receiptBytes, rerr := os.ReadFile(receiptPath)
	if rerr != nil {
		t.Fatalf("expected cached autonomy-receipt.json at %s: %v", receiptPath, rerr)
	}
	var cachedDoc map[string]any
	if err := json.Unmarshal(receiptBytes, &cachedDoc); err != nil {
		t.Fatalf("unmarshal autonomy-receipt.json: %v", err)
	}
	cachedDoc["contract_path"] = "/cached/sentinel/contract.json"
	patchedReceipt, _ := json.Marshal(cachedDoc)
	if err := os.WriteFile(receiptPath, append(patchedReceipt, '\n'), 0o644); err != nil {
		t.Fatalf("stamp autonomy-receipt.json sentinel: %v", err)
	}

	finAgainRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-engine-chain"})
	if err != nil {
		t.Fatalf("idempotent Finish reread: %v", err)
	}
	finAgain := finAgainRaw.(CampaignReport)
	if finAgain.Autonomy == nil || finAgain.Autonomy.ContractSHA256 != finRep.Autonomy.ContractSHA256 {
		t.Fatalf("expected cached Autonomy receipt on idempotent Finish reread, got %+v", finAgain.Autonomy)
	}
	if finAgain.Autonomy.ContractPath != "/cached/sentinel/contract.json" {
		t.Fatalf("expected idempotent Finish reread to return cached autonomy-receipt.json without re-settling, got contract_path=%q", finAgain.Autonomy.ContractPath)
	}
}

func TestTraceLensNonPatchableHotspotHintAndSearchRoots(t *testing.T) {
	profText := "miopenIm2d2ColGPU: bottleneck=memory_bound [non_patchable=miopen_precompiled], hotspot=72.6% (410.0us)\ncustom_norm_kernel: bottleneck=latency_bound [src=/tmp/op/norm.cu:14], hotspot=27.4% (155.0us)"
	kernel, kind, ok := extractNonPatchableHotspot(profText)
	if !ok || kernel != "miopenIm2d2ColGPU" || kind != "miopen_precompiled" {
		t.Fatalf("extractNonPatchableHotspot = (%q, %q, %v), want (miopenIm2d2ColGPU, miopen_precompiled, true)", kernel, kind, ok)
	}

	dir := t.TempDir()
	view := CampaignNextView{
		Campaign:    "c-np",
		BestProfile: profText,
		Parent:      CampaignParent{ID: "root"},
	}
	hints := throttleNextHints(dir, view)
	found := false
	for _, h := range hints {
		if strings.Contains(h, "[Patchability]") && strings.Contains(h, "miopen_precompiled") {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected [Patchability] hint in throttleNextHints, got %v", hints)
	}
	// Watermark prevents duplicate spam on second read.
	hints2 := throttleNextHints(dir, view)
	for _, h := range hints2 {
		if strings.Contains(h, "[Patchability]") {
			t.Fatalf("expected [Patchability] hint watermarked on repeated read, got %v", hints2)
		}
	}

	r := &optimizeRun{
		cfg: OptimizeConfig{
			ControlPath:       "/tmp/.karsi/camp/sources/abc.cu",
			originControlPath: "/workspace/kernels/norm.cu",
		},
	}
	roots := r.profileSearchRoots("/tmp/.karsi/camp/sources/def.cu")
	if len(roots) != 3 || roots[1] != "/workspace/kernels/norm.cu" {
		t.Fatalf("unexpected profileSearchRoots: %v", roots)
	}
}
