package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestM3QuotaAccountingArchBindingRedlinesAndL4Migration(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	workerPy := writeM2ResidentAdapter(t, dir)
	cliBridgePy := filepath.Join(dir, "m3_bridge.py")
	bridgeBody := `#!/usr/bin/env python3
import hashlib, json, sys
args = sys.argv[1:]
action = args[0]
src = ""
cases = [1]
samples = 2
flush = 1024
i = 1
while i < len(args):
    if args[i] == "--source": src = args[i+1]; i += 2
    elif args[i] == "--case": cases = [int(args[i+1])]; i += 2
    elif args[i] == "--cases": cases = [int(x) for x in args[i+1].split(",") if x]; i += 2
    elif args[i] == "--samples": samples = max(2, int(args[i+1])); i += 2
    elif args[i] == "--flush-bytes": flush = int(args[i+1]); i += 2
    else: i += 1
txt = open(src).read()
is_ctrl = "CONTROL_KERNEL" in txt
def mk(c):
    us = {1: 20.0, 2: 40.0, 3: 100.0, 4: 1000.0}.get(c, 50.0) if is_ctrl else {1: 8.0, 2: 16.0, 3: 50.0, 4: 900.0}.get(c, 25.0)
    return {
        "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(),
        "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
        "correct": True, "compile_ok": True,
        "samples_us": [us]*samples, "median_us": us, "gpu_event_us": us,
        "cache_dir": "/tmp/ctrl" if is_ctrl else "/tmp/cand",
        "cold_protocol": {"schema": "kernel-agent-rsi-cold/v1", "timing_mode": "cold", "samples": samples, "flush_bytes": flush, "pre_call_flushes": samples, "aggregation": "median"},
        "environment_protocol": {"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
    }
if action.endswith("-multi"):
    print(json.dumps({"results": {str(c): mk(c) for c in cases}}))
else:
    print(json.dumps(mk(cases[0])))
`
	if err := os.WriteFile(cliBridgePy, []byte(bridgeBody), 0o755); err != nil {
		t.Fatal(err)
	}
	ctrlPath := filepath.Join(dir, "control.py")
	baselineSrc := "import torch\nimport triton\nimport triton.language as tl\n# CONTROL_KERNEL\n@triton.jit\ndef _k(x_ptr, N: tl.constexpr):\n    offs = tl.arange(0, N)\n    tl.store(x_ptr + offs, tl.load(x_ptr + offs))\ndef run(x):\n    _k[(1,)](x, N=64)\n    return x\n"
	if err := os.WriteFile(ctrlPath, []byte(baselineSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	root := filepath.Join(dir, "campaigns")
	memRoot := filepath.Join(root, "memory")
	hwDir, err := filepath.Abs("../../hardware")
	if err != nil {
		t.Fatal(err)
	}

	var svc *CampaignService
	svc = &CampaignService{
		Root:     root,
		FastWait: -1, // run worker inline in test so we control every step deterministically
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			var as *verify.ArchSpec
			if a.ArchSpec == "unknown-arch" {
				as = &verify.ArchSpec{Name: "unknown-arch"}
			} else if a.ArchSpec != "" {
				as = &verify.ArchSpec{Name: a.ArchSpec}
			}
			pol := &verify.PreflightPolicy{Language: "triton"}
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:      ctrlPath,
					Cases:            []int{1, 2, 3, 4},
					ArchSpec:         as,
					LintPolicy:       pol,
					HardwareDir:      hwDir,
					MemoryRoot:       memRoot,
					Monitor:          "mock",
					SearchResidentT2: true,
					TimingMode:       "cold",
					FlushBytes:       1024,
					PairedProcs:      3,
					PairedSamples:    2,
				},
			}, []string{workerPy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", cliBridgePy}, SupportsMultiCase: true}
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
			cfg.T1Resident = rw
			cfg.Verifier = vc
			ms, merr := memory.Open(cfg.MemoryRoot, vc)
			if merr != nil {
				rw.Close()
				return cfg, nil, merr
			}
			cfg.MemoryStore = ms
			return cfg, func() {
				ms.Close()
				rw.Close()
			}, nil
		},
		WorkerCmd: idleWorkerCmd,
	}

	// 1. Fail closed when GPU arch cannot be resolved or is explicitly "unknown-arch".
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{}`)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "bad-no-arch"}); err == nil || !strings.Contains(err.Error(), "unknown-arch") {
		t.Fatalf("expected Start without resolvable GPU arch to fail closed, got err=%v", err)
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "bad-explicit", ArchSpec: "unknown-arch"}); err == nil || !strings.Contains(err.Error(), "unknown-arch") {
		t.Fatalf("expected Start with ArchSpec=unknown-arch to fail closed, got err=%v", err)
	}

	// 2. Auto-derive arch="sm_89" from probe fingerprint + public nvidia-l4-sm89 profile and surface T0 redlines on first screen.
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"cuda","vendor":"NVIDIA","device_name":"NVIDIA L4","arch":"sm_89","device_count":1}`)
	maxSubs := int64(12)
	startRaw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "l4-m3",
		MaxSubmissions: &maxSubs,
	})
	if err != nil {
		t.Fatalf("Start with L4 probe fingerprint failed: %v", err)
	}
	startView := startRaw.(CampaignNextView)
	if startView.Arch != "sm_89" || startView.ObjectiveMode != "geomean" {
		t.Fatalf("expected Arch=sm_89 and ObjectiveMode=geomean, got arch=%q obj=%q", startView.Arch, startView.ObjectiveMode)
	}
	if len(startView.T0Redlines) < 3 || !strings.Contains(strings.Join(startView.T0Redlines, " "), "KP21") {
		t.Fatalf("expected first-screen T0Redlines with KP21, got %+v", startView.T0Redlines)
	}
	if len(startView.ToolHints()) == 0 || !strings.Contains(startView.ToolHints()[0], "Hard T0 redlines") {
		t.Fatalf("expected first-screen <hint> carrying T0 redlines, got %+v", startView.ToolHints())
	}

	pumpInline := func() {
		t.Helper()
		if err := svc.Worker(ctx, "l4-m3", "inline-job"); err != nil {
			t.Fatalf("inline worker failed: %v", err)
		}
	}

	// 3. Submit 6 zero-GPU T0 rejects -> 0 exploration quota charged (T0Exempted == 6); 7th T0 reject charges 1 slot.
	for i := 1; i <= 7; i++ {
		badPath := filepath.Join(dir, fmt.Sprintf("t0_bad_%d.py", i))
		badSrc := fmt.Sprintf("import ctypes\nimport torch\n# bad_%d\ndef run(x):\n    return x\n", i)
		if err := os.WriteFile(badPath, []byte(badSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "l4-m3", Path: badPath, Parent: "root", Purpose: "quick", Family: "bad_ffi",
		}); err != nil {
			t.Fatalf("T0 submit %d failed: %v", i, err)
		}
		pumpInline()
		resRaw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "l4-m3"})
		if err != nil {
			t.Fatal(err)
		}
		rep := resRaw.(SubmissionReply)
		// From the second rejection on, each adds a hit. Only hits 1, 2 and 4 ask, in the first hint and only once.
		asked := func(r SubmissionReply) bool {
			h := r.ToolHints()
			return len(h) > 0 && len(h) <= 3 && strings.Contains(h[0], "campaign_friction(")
		}
		if want := i == 2 || i == 3 || i == 5; asked(rep) != want {
			t.Fatalf("T0 reject #%d: asked for the cause = %v, want %v: %q", i, !want, want, rep.ToolHints())
		}
		if resRaw, err = svc.Result(ctx, tools.CampaignResultArgs{Campaign: "l4-m3"}); err != nil || asked(resRaw.(SubmissionReply)) {
			t.Fatalf("T0 reject #%d: a second read asked again (%v)", i, err)
		}
		if i <= 6 {
			if rep.Budget.SubmissionsUsed != 0 || rep.Budget.T0Exempted != int64(i) {
				t.Fatalf("T0 reject #%d should be exempted (want used=0 exempted=%d), got %+v", i, i, rep.Budget)
			}
		} else {
			if rep.Budget.SubmissionsUsed != 1 || rep.Budget.T0Exempted != 6 {
				t.Fatalf("7th T0 reject should consume 1 slot (want used=1 exempted=6), got %+v", rep.Budget)
			}
		}
	}

	// 4. Fill remaining 11 GPU exploration slots with quick submissions (reaching 12/12 on a valid .warmup() winner!),
	// then verify same-hash score AND confirm are BOTH free even at 12/12!
	var lastWinnerPath string
	for k := 1; k <= 11; k++ {
		candPath := filepath.Join(dir, fmt.Sprintf("cand_%02d.py", k))
		candSrc := fmt.Sprintf(`import torch
import triton
import triton.language as tl

@triton.jit
def _fast_k_%d(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    v = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, v)

def run(x):
    out = torch.empty_like(x)
    ck = _fast_k_%d.warmup(x, out, N=%d, grid=(1,))
    ck.run(1, 1, 1, 0, ck.function, ck.packed_metadata, ck.launch_metadata, None, None, x.data_ptr(), out.data_ptr())
    return out
`, k, k, 64)
		if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "l4-m3", Path: candPath, Parent: "root", Purpose: "quick", Family: "warmup_launch",
		}); err != nil {
			t.Fatalf("quick submit #%d failed: %v", k, err)
		}
		pumpInline()
		lastWinnerPath = candPath
	}

	nextRaw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "l4-m3"})
	if err != nil {
		t.Fatal(err)
	}
	nv := nextRaw.(CampaignNextView)
	if nv.Budget.SubmissionsUsed != 12 || !nv.Budget.Exhausted {
		t.Fatalf("expected 12/12 submissions used after 1 excess T0 + 11 GPU quicks, got %+v", nv.Budget)
	}

	// Brand-new unscreened source at 12/12 must be blocked by ErrBudgetExhausted.
	extraPath := filepath.Join(dir, "extra_13.py")
	_ = os.WriteFile(extraPath, []byte(strings.ReplaceAll(baselineSrc, "_k", "_k13")), 0o644)
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "l4-m3", Path: extraPath, Parent: "root", Purpose: "quick",
	}); err == nil || !strings.Contains(err.Error(), "budget exhausted") {
		t.Fatalf("expected 13th new exploration blocked by budget, got err=%v", err)
	}

	// Same-hash score on lastWinnerPath (which already passed quick) MUST succeed at 0 extra quota!
	scoreSubRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "l4-m3", Path: lastWinnerPath, Parent: "root", Purpose: "score", Family: "warmup_launch",
	})
	if err != nil {
		t.Fatalf("same-hash score promotion after quick must be free even at 12/12, got err=%v", err)
	}
	scoreSub := scoreSubRaw.(SubmissionReply)
	pumpInline()
	scoreDoneRaw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "l4-m3", Submission: scoreSub.ID})
	if err != nil {
		t.Fatal(err)
	}
	scoreDone := scoreDoneRaw.(SubmissionReply)
	if scoreDone.Budget.SubmissionsUsed != 12 || scoreDone.Budget.FreeScorePromotions != 1 {
		t.Fatalf("expected SubmissionsUsed=12 and FreeScorePromotions=1 after same-hash score, got %+v", scoreDone.Budget)
	}

	// Confirm via Finish (pumping inline worker once confirm is queued) -> also free, and writes [sm_89] playbook bullets!
	svc.MaxWait = 10 * time.Millisecond
	_, err = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "l4-m3"})
	if err != nil {
		t.Fatalf("Finish step 1 (enqueue confirm) failed: %v", err)
	}
	pumpInline()
	svc.MaxWait = 5 * time.Second
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "l4-m3"})
	if err != nil {
		t.Fatalf("Finish step 2 (close) failed: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.State != "closed" || finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED champion, got %+v", finRep)
	}
	if finRep.Budget.SubmissionsUsed != 12 {
		t.Fatalf("confirm must not increase SubmissionsUsed (want 12), got %+v", finRep.Budget)
	}

	// Verify playbook_bullets & slow_fast_pairs carry sm_89 and ZERO unknown-arch!
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var unknownCnt, sm89Cnt int
	if err := db.Raw().QueryRow(`SELECT COUNT(*) FROM playbook_bullets WHERE content LIKE '%unknown-arch%'`).Scan(&unknownCnt); err != nil {
		t.Fatalf("query unknown-arch bullets: %v", err)
	}
	if err := db.Raw().QueryRow(`SELECT COUNT(*) FROM playbook_bullets WHERE content LIKE '%[sm_89]%'`).Scan(&sm89Cnt); err != nil {
		t.Fatalf("query sm_89 bullets: %v", err)
	}
	if unknownCnt != 0 || sm89Cnt == 0 {
		t.Fatalf("expected >0 [sm_89] bullets and 0 unknown-arch bullets, got sm_89=%d unknown=%d", sm89Cnt, unknownCnt)
	}
	var unknownPairs, sm89Pairs int
	if err := db.Raw().QueryRow(`SELECT COUNT(*) FROM slow_fast_pairs WHERE arch_tag = 'unknown-arch' OR arch_tag = ''`).Scan(&unknownPairs); err != nil {
		t.Fatalf("query unknown-arch slow_fast_pairs: %v", err)
	}
	if err := db.Raw().QueryRow(`SELECT COUNT(*) FROM slow_fast_pairs WHERE arch_tag = 'sm_89'`).Scan(&sm89Pairs); err != nil {
		t.Fatalf("query sm_89 slow_fast_pairs: %v", err)
	}
	if unknownPairs != 0 || sm89Pairs == 0 {
		t.Fatalf("expected >0 sm_89 slow_fast_pairs and 0 unknown-arch pairs, got sm_89=%d unknown=%d", sm89Pairs, unknownPairs)
	}

	// 5a. Deterministic self-contained MigrateUnknownArch test (always runs, no scratch/ dependency).
	t.Run("deterministic_migrate_unknown_arch", func(t *testing.T) {
		mdb, err := store.Open(filepath.Join(t.TempDir(), "migrate_unknown.db"))
		if err != nil {
			t.Fatal(err)
		}
		defer mdb.Close()
		if err := mdb.CreateCampaign(ctx, store.Campaign{ID: "legacy-c", State: "active"}); err != nil {
			t.Fatal(err)
		}
		if err := mdb.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
			Action:  "add",
			Scope:   "global",
			Section: "lesson",
			Content: "[unknown-arch] use tile 64 for small decode",
		}}); err != nil {
			t.Fatal(err)
		}
		if pr, err := mdb.PromoteGain(ctx, store.GainPromotion{
			CampaignID: "legacy-c",
			EvidenceID: "legacy-e1",
			Strategy:   "tiling",
			PairOnly:   true,
			Pair: store.SlowFastPair{
				BottleneckTag:     "tiling",
				ArchTag:           "",
				BeforeSlice:       "BLOCK=32",
				AfterSlice:        "BLOCK=64",
				Verified:          true,
				MonotoneAllShapes: true,
			},
		}); err != nil || !pr.Promoted {
			t.Fatalf("PromoteGain legacy pair: pr=%+v err=%v", pr, err)
		}
		if _, err := mdb.Raw().ExecContext(ctx, `UPDATE slow_fast_pairs SET arch_tag = 'unknown-arch' WHERE campaign_id = 'legacy-c'`); err != nil {
			t.Fatal(err)
		}
		mrep, err := mdb.MigrateUnknownArch(ctx, "sm_89")
		if err != nil {
			t.Fatalf("MigrateUnknownArch failed: %v", err)
		}
		if mrep.PlaybookUpdated == 0 || mrep.RemainingUnknownArch != 0 {
			t.Fatalf("expected migrated bullets with 0 remaining unknown-arch, got %+v", mrep)
		}
		var remPairs, migPairs int
		if err := mdb.Raw().QueryRow(`SELECT COUNT(*) FROM slow_fast_pairs WHERE arch_tag = 'unknown-arch'`).Scan(&remPairs); err != nil {
			t.Fatal(err)
		}
		if err := mdb.Raw().QueryRow(`SELECT COUNT(*) FROM slow_fast_pairs WHERE arch_tag = 'sm_89'`).Scan(&migPairs); err != nil {
			t.Fatal(err)
		}
		if remPairs != 0 || migPairs == 0 {
			t.Fatalf("expected slow_fast_pairs migrated to sm_89 (0 unknown-arch), got sm_89=%d unknown=%d", migPairs, remPairs)
		}
	})
}
