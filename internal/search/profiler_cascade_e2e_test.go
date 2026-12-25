package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestThreePointProfilerHotspotCascadeInCampaignService(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	root := filepath.Join(tmp, ".karsi")
	work := filepath.Join(tmp, "work")
	if err := os.MkdirAll(work, 0o755); err != nil {
		t.Fatal(err)
	}

	adapterPy := filepath.Join(tmp, "mini_adapter.py")
	pyCode := `import json, os, sys
from pathlib import Path

args = sys.argv[1:]
cmd = args[0]
def get_arg(flag, default=""):
    return args[args.index(flag)+1] if flag in args else default

if cmd == "compile":
    Path(get_arg("--artifact")).write_text(Path(get_arg("--source")).read_text())
    sys.exit(0)
if cmd in ("check", "check-multi"):
    sys.exit(0)
if cmd == "bench":
    p = get_arg("--artifact") or get_arg("--source")
    src = Path(p).read_text()
    case_id = int(get_arg("--case", "1"))
    samples = max(4, int(get_arg("--samples", "4")))
    base = 40.0 if case_id == 1 else 120.0
    if "FAST_V2" in src:
        base *= 0.45
    elif "SLOW_REGRESS" in src:
        base *= 1.35
    vals = [base + 0.05 * (i % 2) for i in range(samples)]
    print(json.dumps({"samples_us": vals, "gpu_event_us": base}))
    sys.exit(0)
if cmd == "profile":
    src = Path(get_arg("--source")).read_text()
    case_id = int(get_arg("--case", "1"))
    cache_dir = get_arg("--cache-dir")
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / "kern.ptx").write_text(
            ".version 8.0\n.target sm_80\n.visible .entry hot_k() {\n"
            "  ld.global.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1];\n"
            "  st.global.v2.u32 [%rd2], {%r1,%r2};\n  ret;\n}\n"
        )
    tag = "stage2_reduce=81.0% (97.2us)" if "FAST_V2" not in src else "stage1_qk=62.0% (28.0us)"
    print(f"case {case_id}: hotspots: {tag}")
    sys.exit(0)
`
	if err := os.WriteFile(adapterPy, []byte(pyCode), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(tmp, "adapter-spec.json")
	specDoc := adapter.CmdAdapterSpec{
		CompileCmd:       []string{"python3", "{spec_dir}/mini_adapter.py", "compile", "--source", "{source}", "--artifact", "{artifact}"},
		CheckCmd:         []string{"python3", "{spec_dir}/mini_adapter.py", "check", "--artifact", "{artifact}", "--case", "{case}"},
		BenchCmd:         []string{"python3", "{spec_dir}/mini_adapter.py", "bench", "--artifact", "{artifact}", "--case", "{case}", "--samples", "{samples}"},
		ProfileCmd:       []string{"python3", "{spec_dir}/mini_adapter.py", "profile", "--source", "{source}", "--case", "{case}", "--cache-dir", "{cache_dir}"},
		StructuredErrors: true,
		TimeoutSec:       30,
	}
	specBytes, _ := json.MarshalIndent(specDoc, "", "  ")
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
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

	baselinePath := filepath.Join(work, "kernel.py")
	if err := os.WriteFile(baselinePath, []byte("def kernel(x):\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	svc := &CampaignService{
		Root:      root,
		WorkerCmd: []string{"true"},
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
					SkipT0:        true,
					ArchSpec:      &verify.ArchSpec{Name: "cpu-test"},
					MemoryRoot:    "none",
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

	pump := func(campID string) {
		for {
			db, oerr := store.Open(filepath.Join(root, "campaigns.db"))
			if oerr != nil {
				t.Fatalf("open db: %v", oerr)
			}
			subs, _ := db.ListSubmissions(ctx, campID, store.SubmissionQueued)
			_ = db.Close()
			if len(subs) == 0 {
				break
			}
			if werr := svc.Worker(ctx, campID, subs[0].ID+"-inline"); werr != nil {
				t.Fatalf("Worker: %v", werr)
			}
		}
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "prof-3pt", AdapterSpec: specPath}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Point 1: WarmBaselineProfile captures root baseline hotspot + Tier-3 lowered-IR before Session 1 Turn 1.
	svc.WarmBaselineProfile(ctx, "prof-3pt")
	rawNext, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "prof-3pt"})
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	nextView := rawNext.(CampaignNextView)
	if !strings.Contains(nextView.BaselineProfile, "hotspots: stage2_reduce=81.0%") || !strings.Contains(nextView.BaselineProfile, "static_ir[kern.ptx]:") {
		t.Fatalf("expected root BaselineProfile with hotspot + static_ir, got %q", nextView.BaselineProfile)
	}

	waitZero := 0

	// Point 3b: Async submit with wait_seconds=0 + profile=true + profile_cases=[1] must persist
	// and execute on-demand profiling when retrieved via svc.Result; then re-submitting same source
	// with profile=true and default cases refreshes to slowest case 2 at 0 extra quota.
	slowCand := filepath.Join(work, "cand_slow.py")
	if err := os.WriteFile(slowCand, []byte("def kernel(x):\n    # SLOW_REGRESS\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rawSlowSub, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:     "prof-3pt",
		Path:         slowCand,
		Parent:       "root",
		Purpose:      "quick",
		Family:       "split-kv",
		Profile:      true,
		ProfileCases: []int{1},
		WaitSeconds:  &waitZero,
	})
	if err != nil {
		t.Fatalf("Submit quick async profile=true: %v", err)
	}
	pump("prof-3pt")
	slowID := rawSlowSub.(SubmissionReply).ID
	rawSlowAsyncRes, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "prof-3pt", Submission: slowID})
	if err != nil {
		t.Fatalf("Result async profile=true: %v", err)
	}
	if !strings.Contains(rawSlowAsyncRes.(SubmissionReply).HotspotProfile, "case 1: hotspots:") {
		t.Fatalf("expected async Result to honor requested profile_cases=[1], got %q", rawSlowAsyncRes.(SubmissionReply).HotspotProfile)
	}

	// Re-submitting same source with profile=true and explicit profile_cases=[2] refreshes to slowest case 2 at 0 extra quota.
	rawSlowProf, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:     "prof-3pt",
		Path:         slowCand,
		Parent:       "root",
		Purpose:      "quick",
		Family:       "split-kv",
		Profile:      true,
		ProfileCases: []int{2},
	})
	if err != nil {
		t.Fatalf("Submit quick profile=true: %v", err)
	}
	repSlow := rawSlowProf.(SubmissionReply)
	if repSlow.Created == nil || *repSlow.Created {
		t.Fatalf("expected 0-quota reuse on existing quick candidate, got created=%v", repSlow.Created)
	}
	if !strings.Contains(repSlow.HotspotProfile, "case 2: hotspots: stage2_reduce=81.0%") {
		t.Fatalf("expected on-demand hotspot profile on case 2, got %q", repSlow.HotspotProfile)
	}

	// Point 2 (including quick + profile=true -> score + profile=true promotion): must NOT short-circuit score!
	fastCand := filepath.Join(work, "cand_fast.py")
	if err := os.WriteFile(fastCand, []byte("def kernel(x):\n    # FAST_V2\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rawFastQuick, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "prof-3pt",
		Path:        fastCand,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "fused-reduce",
		WaitSeconds: &waitZero,
	})
	if err != nil {
		t.Fatalf("Submit fast quick: %v", err)
	}
	pump("prof-3pt")
	_ = rawFastQuick
	// Promoting the same fastCand to purpose="score" with Profile: true MUST execute score (not return the old quick reply!).
	rawFastQ, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "prof-3pt",
		Path:        fastCand,
		Parent:      "root",
		Purpose:     "score",
		Family:      "fused-reduce",
		Profile:     true,
		WaitSeconds: &waitZero,
	})
	if err != nil {
		t.Fatalf("Submit score winner: %v", err)
	}
	if rawFastQ.(SubmissionReply).Purpose != "score" {
		t.Fatalf("expected purpose=score on promotion with profile=true, got %q", rawFastQ.(SubmissionReply).Purpose)
	}
	pump("prof-3pt")
	fastID := rawFastQ.(SubmissionReply).ID
	rawFastRes, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "prof-3pt", Submission: fastID})
	if err != nil {
		t.Fatalf("Result score winner: %v", err)
	}
	repFast := rawFastRes.(SubmissionReply)
	if repFast.NextState == nil || !strings.Contains(repFast.NextState.HotspotProfile, "stage1_qk=62.0%") {
		t.Fatalf("expected shifted champion hotspot in NextState, got %+v", repFast.NextState)
	}

	// Point 3a: Two consecutive barren turns without explicit profile=true auto-trigger stagnation hotspot capture.
	for i, marker := range []string{"BARREN_A", "BARREN_B"} {
		p := filepath.Join(work, marker+".py")
		if err := os.WriteFile(p, []byte("def kernel(x):\n    # SLOW_REGRESS "+marker+"\n    return x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		rawBQ, berr := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign:    "prof-3pt",
			Path:        p,
			Parent:      fastID,
			Purpose:     "quick",
			Family:      "tile-retune",
			WaitSeconds: &waitZero,
		})
		if berr != nil {
			t.Fatalf("barren submit %d: %v", i, berr)
		}
		pump("prof-3pt")
		bID := rawBQ.(SubmissionReply).ID
		rawBRes, rerr := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "prof-3pt", Submission: bID})
		if rerr != nil {
			t.Fatalf("barren result %d: %v", i, rerr)
		}
		if i == 1 {
			repB := rawBRes.(SubmissionReply)
			if !strings.Contains(repB.HotspotProfile, "stage2_reduce=81.0%") {
				t.Fatalf("expected automatic stagnation hotspot capture on 2nd barren turn, got %q", repB.HotspotProfile)
			}
		}
	}
}
