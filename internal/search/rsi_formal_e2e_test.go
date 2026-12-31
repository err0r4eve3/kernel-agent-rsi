package search

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestCampaignLiveFormalGuardRoutingAndOnlineCEGISContractClosure(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	dir := t.TempDir()
	dev := 2500 + int(lifecycleDevice.Add(1))
	rootDir := filepath.Join(dir, ".karsi")
	memDir := store.MemoryDir(rootDir)
	kbDir := filepath.Join(dir, "kb")
	if err := os.MkdirAll(kbDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Seed KB with 1 attention-only card and 1 norm_elem card, both on gfx1100.
	mustWrite(t, filepath.Join(kbDir, "attn-only.md"), `---
id: attn-latent-split-kv
title: Attention Split-KV latent cache tiling
arch: [gfx1100]
card_type: technique-card
status: validated
verified: 2026-12-31
when_guard: "arch == 'gfx1100' && op_class == 'attention'"
---
Split latent ckv and kpe across sequence blocks for RMSNorm rope fusion keywords.
`)
	mustWrite(t, filepath.Join(kbDir, "norm-stream.md"), `---
id: norm-rmsnorm-stream-cg
title: Streaming .cg modifier for RMSNorm and RoPE
arch: [gfx1100]
card_type: technique-card
status: validated
verified: 2026-12-31
when_guard: "arch == 'gfx1100' && op_class == 'norm_elem'"
---
Apply .cg modifier on streaming RMSNorm and RoPE loads.
`)

	vc, cli := searchVerifier(t), buildCLIForSearch(t)
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ms.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-attn-mem",
		Kind:     "experiment",
		Family:   "split_kv",
		Verdict:  "GAIN",
		Summary:  "Attention Split-KV gain",
		Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "mla_paged_decode", memory.MetaConfirmed: "true"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(memDir, "notes"), 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(memDir, "notes", "attn-only-note.md"), `---
verified: 2026-12-31
arch: gfx1100
when_guard: "arch == 'gfx1100' && op_class == 'attention'"
sources:
  - ep-attn-mem
---

# Attention Split-KV (gains=1, fails=0)

## Verified Gains (technique-card)
- [gfx1100] [ep-attn-mem] `+"`GAIN`"+`: Attention Split-KV gain
`)
	_ = ms.Close()

	// Python adapter harness testing non-contiguous inner stride in full T1 `check`,
	// while reading `# latency_us = N` for deterministic T2 timing.
	sh := filepath.Join(dir, "py_harness.sh")
	mustWrite(t, sh, `#!/bin/sh
set -e
case "$1" in
compile)
  cp "$2" "$3"
  ;;
check)
  python3 - "$2" <<'PY'
import importlib.util, sys
class Buf:
    def __init__(self, storage, offset, shape, strides):
        self._storage, self._offset, self.shape, self._strides = storage, offset, shape, strides
    def clone_preserve_strides(self):
        return Buf(list(self._storage), self._offset, self.shape, self._strides)
    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            return self._storage[self._offset + idx[0] * self._strides[0] + idx[1] * self._strides[1]]
        return self._storage[self._offset + idx * self._strides[0]]
    def __setitem__(self, idx, v):
        self._storage[self._offset + idx[0] * self._strides[0] + idx[1] * self._strides[1]] = float(v)
sp = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mod)
# Stride-2 view with NaN gap at odd physical slots!
x = Buf([2.0, float("nan"), 4.0, float("nan")], 0, (1, 2), (4, 2))
w = Buf([3.0, 5.0], 0, (2,), (1,))
out = mod.run(x, w, 0.5)
assert abs(out[0, 0] - 3.0) < 1e-4 and abs(out[0, 1] - 10.0) < 1e-4, f"wrong output: {out[0,0]}, {out[0,1]}"
PY
  ;;
bench)
  sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.0, \1.0, \1.0]/p' "$2"
  ;;
inspect)
  echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[16,32],"dtype":"float32","numel":512}]}]}'
  ;;
esac
`)
	if err := os.Chmod(sh, 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specJSON, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{sh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{sh, "check", "{source}"},
		BenchCmd:   []string{sh, "bench", "{source}"},
		InspectCmd: []string{sh, "inspect", "{cases}"},
	})
	mustWrite(t, specPath, string(specJSON))

	// Operator task is fused_rmsnorm_scale.py -> op_class == "norm_elem" (NOT "attention").
	// Starts with ZERO pre-existing operator contract!
	basePath := filepath.Join(dir, "fused_rmsnorm_scale.py")
	mustWrite(t, basePath, `# latency_us = 100
def run(x, weight, scale):
    rows, cols = x.shape
    out = x.clone_preserve_strides()
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x[i, j] * weight[j] * scale
    return out
`)

	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		WorkerCmd: idleWorkerCmd,
		Root:      rootDir,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				KBDir:       kbDir,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1},
					TimingMode:    "warm",
					PairedProcs:   3,
					PairedSamples: 2,
					SkipT0:        true,
					DeviceIndices: []int{dev},
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
					MemoryRoot:    memDir,
				},
			}, []string{sh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			memSt, merr := memory.Open(memDir, vc)
			if merr != nil {
				return cfg, func() {}, merr
			}
			cfg.MemoryStore = memSt
			cfg.KBStore = kbs
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() { _ = memSt.Close() }, nil
		},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c-formal", Baseline: basePath}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// 1. Verify Next() & ActiveKBScope() enforce formal guard predicates:
	// attention-only KB card and L1 memory note must be excluded on fused_rmsnorm_scale (op_class=norm_elem).
	nextRaw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "c-formal"})
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	nextView := nextRaw.(CampaignNextView)
	for _, line := range nextView.RecommendedKBCards {
		if strings.Contains(line, "attn-latent-split-kv") {
			t.Fatalf("expected attention-only KB card vetoed on norm_elem campaign, got %v", nextView.RecommendedKBCards)
		}
	}
	for _, rline := range nextView.MemoryRoutes {
		if strings.Contains(rline, "attn-only-note") {
			t.Fatalf("expected attention-only L1 memory route vetoed on norm_elem campaign, got %v", nextView.MemoryRoutes)
		}
	}
	kbScope, err := svc.ActiveKBScope(ctx, "c-formal")
	if err != nil {
		t.Fatalf("ActiveKBScope: %v", err)
	}
	scopeHits := kbs.SearchWithOptions("RMSNorm rope fusion", kbScope)
	for _, h := range scopeHits {
		if h.ID == "attn-latent-split-kv" {
			t.Fatalf("expected ActiveKBScope GuardState to veto attention-only card even on matching keywords, got %+v", scopeHits)
		}
	}

	// 2. Submit Candidate 1: inner-stride bug! Escapes T1-micro (no contract exists yet), fails full T1 check,
	// and Worker's online CEGIS shrinks + promotes .karsi/contracts/fused_rmsnorm_scale.json!
	cand1Path := filepath.Join(dir, "cand1_stride_escape.py")
	mustWrite(t, cand1Path, `# latency_us = 40
def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    out = type(x)(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x._storage[x._offset + i * cols + j] * weight[j] * scale
    return out
`)
	zero := 0
	raw1, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-formal", Path: cand1Path, Parent: "root", Purpose: "score", Family: "stride_opt", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit cand1: %v", err)
	}
	sub1ID := raw1.(SubmissionReply).ID
	if err := svc.Worker(ctx, "c-formal", "job-1"); err != nil {
		t.Fatalf("Worker job-1: %v", err)
	}

	contractFile := store.ContractPath(rootDir, "fused_rmsnorm_scale")
	promotedContract, err := harness.LoadOperatorContract(contractFile)
	if err != nil {
		t.Fatalf("expected online CEGIS to bootstrap and persist %s after T1 escape (sub %s): %v", contractFile, sub1ID, err)
	}
	if len(promotedContract.MicroCases) == 0 || !strings.HasPrefix(promotedContract.MicroCases[0].Name, "cegis_") {
		t.Fatalf("unexpected promoted CEGIS contract: %+v", promotedContract)
	}

	// 3. Submit Candidate 2 (another variant with the same inner-stride assumption, different latency/structure):
	// must be caught IMMEDIATELY at T1_MICRO with violated_precondition_id="P3" on cross-worker reload!
	cand2Path := filepath.Join(dir, "cand2_stride_repeat.py")
	mustWrite(t, cand2Path, `# latency_us = 25
def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    out = type(x)(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        s = scale
        for j in range(cols):
            out[i, j] = (x._storage[x._offset + i * cols + j] * s) * weight[j]
    return out
`)
	raw2, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-formal", Path: cand2Path, Parent: "root", Purpose: "score", Family: "stride_opt", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit cand2: %v", err)
	}
	sub2ID := raw2.(SubmissionReply).ID
	if err := svc.Worker(ctx, "c-formal", "job-2"); err != nil {
		t.Fatalf("Worker job-2: %v", err)
	}

	db, err := store.OpenReadOnly(store.CampaignsDBPath(rootDir))
	if err != nil {
		t.Fatal(err)
	}
	sub2, err := db.GetSubmission(ctx, sub2ID)
	_ = db.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sub2.ResultJSON, "T1_MICRO") && !strings.Contains(sub2.ResultJSON, "P3") && !strings.Contains(sub2.Reason, "P3") {
		t.Fatalf("expected cand2 intercepted by promoted CEGIS T1-micro P3 probe, got reason=%q result=%s", sub2.Reason, sub2.ResultJSON)
	}

	// 4. Submit Candidate 3 (valid stride-safe fast kernel): passes promoted CEGIS T1-micro and wins T2 GAIN!
	cand3Path := filepath.Join(dir, "cand3_valid_fast.py")
	mustWrite(t, cand3Path, `# latency_us = 20
def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    out = type(x)(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = (x[i, j] * scale) * weight[j]
    return out
`)
	raw3, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-formal", Path: cand3Path, Parent: "root", Purpose: "score", Family: "stride_safe_fast", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit cand3: %v", err)
	}
	sub3ID := raw3.(SubmissionReply).ID
	if err := svc.Worker(ctx, "c-formal", "job-3"); err != nil {
		t.Fatalf("Worker job-3: %v", err)
	}

	db2, err := store.OpenReadOnly(store.CampaignsDBPath(rootDir))
	if err != nil {
		t.Fatal(err)
	}
	sub3, err := db2.GetSubmission(ctx, sub3ID)
	_ = db2.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sub3.ResultJSON, `"accepted":true`) && !strings.Contains(sub3.ResultJSON, `"GAIN"`) {
		t.Fatalf("expected valid stride-safe cand3 accepted as GAIN (0 FP from CEGIS probe), got %s", sub3.ResultJSON)
	}
}

func TestConfirmStageFreshSeedEscapeCEGISAndGenericPathFirstScreenGuard(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	dir := t.TempDir()
	dev := 2600 + int(lifecycleDevice.Add(1))
	rootDir := filepath.Join(dir, ".karsi")
	memDir := store.MemoryDir(rootDir)
	kbDir := filepath.Join(dir, "kb")
	if err := os.MkdirAll(kbDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Attention-only card matching generic "kernel optimization" keywords.
	mustWrite(t, filepath.Join(kbDir, "attn-generic-kw.md"), `---
id: attn-generic-kw-card
title: Kernel optimization fast path for attention
arch: [gfx1100]
card_type: technique-card
status: validated
verified: 2026-12-31
when_guard: "arch == 'gfx1100' && op_class == 'attention'"
---
Kernel optimization fast path for scale weight tensor loop.
`)
	mustWrite(t, filepath.Join(kbDir, "norm-generic-kw.md"), `---
id: norm-generic-kw-card
title: Kernel optimization fast path for norm_elem
arch: [gfx1100]
card_type: technique-card
status: validated
verified: 2026-12-31
when_guard: "arch == 'gfx1100' && op_class == 'norm_elem'"
---
Kernel optimization fast path for scale weight tensor loop.
`)

	vc, cli := searchVerifier(t), buildCLIForSearch(t)

	// Adapter checks contiguous layout during search (seed < 1000000) so stride bug escapes T1/T2,
	// and checks non-contiguous NaN-gap stride view ONLY on fresh confirm seed (seed >= 1000000)!
	sh := filepath.Join(dir, "confirm_escape_harness.sh")
	mustWrite(t, sh, `#!/bin/sh
set -e
case "$1" in
compile)
  cp "$2" "$3"
  ;;
check)
  python3 - "$2" "${3:-0}" <<'PY'
import importlib.util, sys
class Buf:
    def __init__(self, storage, offset, shape, strides):
        self._storage, self._offset, self.shape, self._strides = storage, offset, shape, strides
    def clone_preserve_strides(self):
        return Buf(list(self._storage), self._offset, self.shape, self._strides)
    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            return self._storage[self._offset + idx[0] * self._strides[0] + idx[1] * self._strides[1]]
        return self._storage[self._offset + idx * self._strides[0]]
    def __setitem__(self, idx, v):
        self._storage[self._offset + idx[0] * self._strides[0] + idx[1] * self._strides[1]] = float(v)
sp = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(sp)
sp.loader.exec_module(mod)
seed = int(sys.argv[2])
if 21000000 <= seed < 25000000:
    x = Buf([2.0, float("nan"), 4.0, float("nan")], 0, (1, 2), (4, 2))
else:
    x = Buf([2.0, 4.0], 0, (1, 2), (2, 1))
w = Buf([3.0, 5.0], 0, (2,), (1,))
out = mod.run(x, w, 0.5)
assert abs(out[0, 0] - 3.0) < 1e-4 and abs(out[0, 1] - 10.0) < 1e-4, f"wrong output on seed={seed}: {out[0,0]}, {out[0,1]}"
PY
  ;;
bench)
  sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.0, \1.0, \1.0]/p' "$2"
  ;;
inspect)
  echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[16,32],"dtype":"float32","numel":512}]}]}'
  ;;
esac
`)
	if err := os.Chmod(sh, 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specJSON, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{sh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{sh, "check", "{source}", "{seed}"},
		BenchCmd:   []string{sh, "bench", "{source}"},
		InspectCmd: []string{sh, "inspect", "{cases}"},
	})
	mustWrite(t, specPath, string(specJSON))

	// Generic filename `kernel.py` under operator directory `fused_rmsnorm_scale/kernel.py`.
	basePath := filepath.Join(dir, "fused_rmsnorm_scale", "kernel.py")
	if err := os.MkdirAll(filepath.Dir(basePath), 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, basePath, `# latency_us = 100
def run(x, weight, scale):
    rows, cols = x.shape
    out = x.clone_preserve_strides()
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x[i, j] * weight[j] * scale
    return out
`)

	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		WorkerCmd: idleWorkerCmd,
		Root:      rootDir,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				KBDir:       kbDir,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					taskName:      "fused_rmsnorm_scale",
					Cases:         []int{1},
					TimingMode:    "warm",
					PairedProcs:   3,
					PairedSamples: 2,
					SkipT0:        true,
					DeviceIndices: []int{dev},
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
					MemoryRoot:    memDir,
				},
			}, []string{sh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			memSt, merr := memory.Open(memDir, vc)
			if merr != nil {
				return cfg, func() {}, merr
			}
			cfg.MemoryStore = memSt
			cfg.KBStore = kbs
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() { _ = memSt.Close() }, nil
		},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c-confirm-escape", Baseline: basePath}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// 1. Verify firstScreen Next() projects taskName="fused_rmsnorm_scale" -> op_class="norm_elem"
	// even when ControlPath is generic `kernel.py`, vetoing attn-generic-kw-card!
	nextRaw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "c-confirm-escape"})
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	nextView := nextRaw.(CampaignNextView)
	for _, line := range nextView.RecommendedKBCards {
		if strings.Contains(line, "attn-generic-kw-card") {
			t.Fatalf("expected attention-only card vetoed on generic ControlPath with taskName=fused_rmsnorm_scale, got %v", nextView.RecommendedKBCards)
		}
	}

	// 2. Submit stride-buggy kernel: passes search-phase T1/T2 (seed < 1000000) as GAIN!
	candEscapePath := filepath.Join(dir, "cand_confirm_escape.py")
	mustWrite(t, candEscapePath, `# latency_us = 30
def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    out = type(x)(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = x._storage[x._offset + i * cols + j] * weight[j] * scale
    return out
`)
	zero := 0
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-confirm-escape", Path: candEscapePath, Parent: "root", Purpose: "score", Family: "stride_opt", WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("Submit candEscape: %v", err)
	}
	if err := svc.Worker(ctx, "c-confirm-escape", "job-1"); err != nil {
		t.Fatalf("Worker score job-1: %v", err)
	}
	contractFile := store.ContractPath(rootDir, "fused_rmsnorm_scale")
	if _, err := os.Stat(contractFile); err == nil {
		t.Fatalf("expected no contract before confirm escape because search-phase check passed")
	}

	// 3. Call Finish() -> schedules confirm job (fresh seed >= 1000000) -> fails correctness on fresh seed ->
	// Worker's confirm-stage CEGIS hook shrinks and promotes .karsi/contracts/fused_rmsnorm_scale.json!
	if _, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-confirm-escape", WaitSeconds: &zero}); err != nil {
		t.Fatalf("Finish enqueue confirm: %v", err)
	}
	if err := svc.Worker(ctx, "c-confirm-escape", "job-2"); err != nil {
		t.Fatalf("Worker confirm job-2: %v", err)
	}

	promoted, err := harness.LoadOperatorContract(contractFile)
	if err != nil {
		t.Fatalf("expected confirm-stage correctness escape to promote CEGIS contract %s: %v", contractFile, err)
	}
	if len(promoted.MicroCases) == 0 || !strings.HasPrefix(promoted.MicroCases[0].Name, "cegis_") {
		t.Fatalf("unexpected confirm-promoted CEGIS contract: %+v", promoted)
	}

	// 4. Re-submit another stride-buggy kernel even on search-phase seed (< 1000000):
	// promoted CEGIS T1-micro probe now intercepts it immediately before T1/T2!
	candRepeatPath := filepath.Join(dir, "cand_after_confirm_cegis.py")
	mustWrite(t, candRepeatPath, `# latency_us = 22
def run(x, weight, scale):
    rows, cols = x.shape
    buf = [0.0] * (rows * cols)
    out = type(x)(buf, 0, (rows, cols), (cols, 1))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = (x._storage[x._offset + i * cols + j] * weight[j]) * scale
    return out
`)
	rawRepeat, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-confirm-escape", Path: candRepeatPath, Parent: "root", Purpose: "score", Family: "stride_opt", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit candRepeat: %v", err)
	}
	repSubID := rawRepeat.(SubmissionReply).ID
	if err := svc.Worker(ctx, "c-confirm-escape", "job-3"); err != nil {
		t.Fatalf("Worker job-3: %v", err)
	}
	db, err := store.OpenReadOnly(store.CampaignsDBPath(rootDir))
	if err != nil {
		t.Fatal(err)
	}
	repSub, err := db.GetSubmission(ctx, repSubID)
	_ = db.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(repSub.ResultJSON, "T1_MICRO") && !strings.Contains(repSub.ResultJSON, "P3") && !strings.Contains(repSub.Reason, "P3") {
		t.Fatalf("expected post-confirm submission intercepted at T1_MICRO P3, got reason=%q result=%s", repSub.Reason, repSub.ResultJSON)
	}
}
