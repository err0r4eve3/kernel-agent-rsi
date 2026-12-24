package search

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestFastRSIM4HardwareFactsZeroRemeasureSynthesisAndConfirmedExportGate(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	ctx := context.Background()
	dir := t.TempDir()
	resPy, bridgePy := writeM4ResidentAndBridge(t, dir)

	ctrlSrc := `import torch
import torch.nn as nn
import triton
import triton.language as tl

# CONTROL_KERNEL
@triton.jit
def _ctrl_kern(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _ctrl_kern[(triton.cdiv(n, 256),)](x, out, n, BLOCK=256)
        return out
`
	ctrlPath := filepath.Join(dir, "reference.py")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	makeSpecialist := func(block string) string {
		return `import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = ` + block + `

@triton.jit
def _spec_kern(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _spec_kern[(triton.cdiv(n, BLOCK),)](x, out, n, BLOCK=BLOCK)
        return out
`
	}
	spec128 := filepath.Join(dir, "spec128.py")
	spec512 := filepath.Join(dir, "spec512.py")
	_ = os.WriteFile(spec128, []byte(makeSpecialist("128")), 0o644)
	_ = os.WriteFile(spec512, []byte(makeSpecialist("512")), 0o644)

	root := filepath.Join(dir, "campaigns")
	memRoot := filepath.Join(root, "memory")
	hwDir, _ := filepath.Abs("../../hardware")
	// Test non-CUDA ROCm gfx1100 hardware matching + KP19 redline + L2/Infinity Cache hardware_facts!
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"rocm","vendor":"AMD","device_name":"RX 7900 XTX","arch":"gfx1100","device_count":1}`)

	var svc *CampaignService
	svc = &CampaignService{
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
		WorkerCmd: []string{"/bin/sh", "-c", "sleep 2"},
	}

	startRaw, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "gfx-fast"})
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	startView := startRaw.(CampaignNextView)
	if startView.Arch != "gfx1100" {
		t.Fatalf("expected arch=gfx1100, got %q", startView.Arch)
	}
	if len(startView.HardwareFacts) < 2 || !strings.Contains(strings.Join(startView.HardwareFacts, " "), "64.0 MiB") {
		t.Fatalf("expected gfx1100 64.0 MiB on-chip cache hardware_facts, got %+v", startView.HardwareFacts)
	}
	if !strings.Contains(strings.Join(startView.T0Redlines, " "), "KP19") || !strings.Contains(strings.Join(startView.T0Redlines, " "), "raw pre-exp fp32 logits") {
		t.Fatalf("expected non-CUDA KP19 & monotonic raw pre-exp fp32 logits top-k redlines, got %+v", startView.T0Redlines)
	}

	// Unconfirmed campaign must NOT be exportable!
	if _, err := svc.Export(ctx, "gfx-fast", filepath.Join(dir, "should_not_exist.py")); err == nil {
		t.Fatalf("expected Export to reject unconfirmed campaign")
	}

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
	_ = os.WriteFile(filepath.Join(root, "gfx-fast", "workloads.json"), wb, 0o644)

	// Score both complementary specialists synchronously via Worker.
	for _, p := range []string{spec128, spec512} {
		subRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "gfx-fast", Path: p, Parent: "root", Purpose: campaign.PurposeScore, Family: "tiling",
		})
		if err != nil {
			t.Fatal(err)
		}
		_ = svc.Worker(ctx, "gfx-fast", "job-"+subRaw.(SubmissionReply).ID)
	}

	// Next must now surface RegressedCases because spec512 wins overall geomean (3.13x vs 2.41x)
	// yet trails spec128 on small cases 1 and 2 (18us vs 6us, 16us vs 8us)!
	nextRaw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "gfx-fast"})
	if err != nil {
		t.Fatal(err)
	}
	nextView := nextRaw.(CampaignNextView)
	if len(nextView.RegressedCases) < 2 {
		t.Fatalf("expected >=2 RegressedCases surfaced on CampaignNextView, got %+v", nextView.RegressedCases)
	}

	// Run synthesize-only sweep: because root, spec128, and spec512 all have cached CaseLatenciesUs in archive,
	// ONLY 1 GPU trial (the synthesized bucket-router itself!) should be evaluated!
	swRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "gfx-fast",
		Mode:     "synthesize",
		Promote:  true,
	})
	if err != nil {
		t.Fatalf("Sweep synthesize failed: %v", err)
	}
	swRep := swRaw.(CampaignSweepReply)
	if !swRep.Synthesized || swRep.TrialsEvaluated != 1 {
		t.Fatalf("expected zero-remeasure synthesis to run exactly 1 GPU trial (for bucket-router only), got synthesized=%v trials=%d (%+v)",
			swRep.Synthesized, swRep.TrialsEvaluated, swRep.Trials)
	}
	if swRep.PromotedSubmission == nil {
		t.Fatalf("expected promoted score submission from Sweep")
	}
	_ = svc.Worker(ctx, "gfx-fast", "job-synth")

	// Finish & confirm the synthesized router, then verify Export succeeds strictly after CONFIRMED!
	svc.WorkerCmd = []string{"/bin/sh", "-c", "true"}
	// Run Finish asynchronously via direct worker pump: enqueue confirm via Finish with short wait, run Worker, then Finish again.
	svc.MaxWait = 1
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "gfx-fast"})
	_ = svc.Worker(ctx, "gfx-fast", "job-confirm")
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "gfx-fast"})
	if err != nil {
		t.Fatalf("Finish failed: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED champion, got %+v", finRep)
	}

	expOut := filepath.Join(dir, "exported_winner.py")
	expRep, err := svc.Export(ctx, "gfx-fast", expOut)
	if err != nil {
		t.Fatalf("Export failed on CONFIRMED campaign: %v", err)
	}
	if expRep.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED export verdict, got %+v", expRep)
	}
	exportedBytes, err := os.ReadFile(expOut)
	if err != nil || !strings.Contains(string(exportedBytes), "BUCKET_NUMEL_THRESHOLDS") || strings.Contains(string(exportedBytes), "EXACT_SHAPE_ROUTE") {
		t.Fatalf("expected exported file to contain monotonic BUCKET_NUMEL_THRESHOLDS router without EXACT_SHAPE_ROUTE")
	}

	// Second campaign with strict MaxSubmissions=2:
	// 1) External caller spoofing Family="bucket_router_synthesis" MUST be blocked by store.ErrBudgetExhausted.
	// 2) Finish MUST auto-run tryPreFinishAutoSynthesize (internal QuotaExempt) to eliminate regressed cases!
	maxSubs := int64(2)
	svc.MaxWait = 30 * 1e9
	svc.WorkerCmd = []string{"/bin/sh", "-c", "sleep 2"}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "gfx-autofinish", MaxSubmissions: &maxSubs}); err != nil {
		t.Fatalf("Start gfx-autofinish failed: %v", err)
	}
	_ = os.WriteFile(filepath.Join(root, "gfx-autofinish", "workloads.json"), wb, 0o644)
	for _, p := range []string{spec128, spec512} {
		subRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "gfx-autofinish", Path: p, Parent: "root", Purpose: campaign.PurposeScore, Family: "tiling",
		})
		if err != nil {
			t.Fatal(err)
		}
		_ = svc.Worker(ctx, "gfx-autofinish", "job-auto-"+subRaw.(SubmissionReply).ID)
	}
	spoofPath := filepath.Join(dir, "spoof.py")
	_ = os.WriteFile(spoofPath, []byte(makeSpecialist("64")), 0o644)
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "gfx-autofinish",
		Path:     spoofPath,
		Parent:   "root",
		Purpose:  campaign.PurposeScore,
		Family:   "bucket_router_synthesis",
	}); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("expected external Family=bucket_router_synthesis spoof to fail with ErrBudgetExhausted, got: %v", err)
	}

	// Now trigger Finish: tryPreFinishAutoSynthesize should queue the internal quota-exempt bucket router,
	// and pumping workers finishes both the auto-synthesized router and fresh-seed confirmation!
	svc.WorkerCmd = []string{"/bin/sh", "-c", "true"}
	svc.MaxWait = 1
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "gfx-autofinish"})
	_ = svc.Worker(ctx, "gfx-autofinish", "job-autosynth")
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "gfx-autofinish"})
	_ = svc.Worker(ctx, "gfx-autofinish", "job-autoconfirm")
	autoFinRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "gfx-autofinish"})
	if err != nil {
		t.Fatalf("Finish gfx-autofinish failed: %v", err)
	}
	autoFinRep := autoFinRaw.(CampaignReport)
	if autoFinRep.Champion == nil || autoFinRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED auto-synthesized champion, got %+v", autoFinRep)
	}
	autoExpOut := filepath.Join(dir, "auto_exported_winner.py")
	if _, err := svc.Export(ctx, "gfx-autofinish", autoExpOut); err != nil {
		t.Fatalf("Export auto-synthesized winner failed: %v", err)
	}
	autoBytes, err := os.ReadFile(autoExpOut)
	if err != nil || !strings.Contains(string(autoBytes), "BUCKET_NUMEL_THRESHOLDS") || strings.Contains(string(autoBytes), "EXACT_SHAPE_ROUTE") {
		t.Fatalf("expected auto-finished export to contain monotonic BUCKET_NUMEL_THRESHOLDS router without EXACT_SHAPE_ROUTE")
	}
}
