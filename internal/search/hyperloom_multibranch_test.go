package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func setupMultiBranchNativeAdapter(t *testing.T, tmp string) (specPath, scriptPath, basePath string) {
	t.Helper()
	baseSrc := "void kernel(float * __restrict__ x, int n) {\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * 1.0f;\n    }\n}\n"
	basePath = filepath.Join(tmp, "baseline.c")
	if err := os.WriteFile(basePath, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	scriptPath = filepath.Join(tmp, "mb_adapter.py")
	adpCode := `import json, sys
from pathlib import Path

cmd = sys.argv[1]
args = sys.argv[2:]
def arg(flag, default=""):
    return args[args.index(flag)+1] if flag in args else default

if cmd == "inspect":
    cases = [int(c) for c in arg("--cases", "1,2").split(",") if c]
    rows = [{"case": c, "name": f"c{c}", "route": "fast", "tensors": [{"name": "x", "shape": [c*128], "dtype": "bfloat16", "numel": c*128}]} for c in cases]
    print(json.dumps({"available": True, "smoke_cases": [cases[0]], "cases": rows}))
elif cmd == "compile":
    Path(arg("--artifact")).write_text(Path(arg("--source")).read_text())
elif cmd in ("check", "check-multi"):
    pass
elif cmd == "bench":
    src = Path(arg("--artifact")).read_text()
    c = int(arg("--case", "1"))
    us = 100.0
    if "Specialist" in src or ("WIN_LARGE" in src and "WIN_SMALL" in src):
        us = 36.0
    elif "WIN_LARGE" in src:
        us = 95.0 if c == 1 else 35.0
    elif "WIN_SMALL" in src:
        us = 40.0 if c == 1 else 98.0
    elif "SLOW_OTHER" in src:
        us = 85.0
    print(json.dumps({"samples_us": [us, us+0.1, us+0.2, us+0.1], "gpu_event_us": us+0.1, "n_regs": 64, "n_spills": 0, "shared_bytes": 4096}))
elif cmd == "bench-multi":
    src = Path(arg("--artifact")).read_text()
    cases = [int(c) for c in arg("--cases", "1,2").split(",") if c]
    samples = max(4, int(arg("--samples", "4")))
    out = {}
    for c in cases:
        us = 100.0
        if "Specialist" in src or ("WIN_LARGE" in src and "WIN_SMALL" in src):
            us = 36.0
        elif "WIN_LARGE" in src:
            us = 95.0 if c == 1 else 35.0
        elif "WIN_SMALL" in src:
            us = 40.0 if c == 1 else 98.0
        elif "SLOW_OTHER" in src:
            us = 85.0
        out[str(c)] = {"samples_us": [us + 0.1 * (i % 3) for i in range(samples)], "gpu_event_us": us + 0.1, "n_regs": 64, "n_spills": 0, "shared_bytes": 4096}
    print(json.dumps({"cases": out}))
`
	if err := os.WriteFile(scriptPath, []byte(adpCode), 0o644); err != nil {
		t.Fatal(err)
	}
	specPath = filepath.Join(tmp, "adapter-spec.json")
	specDoc := adapter.CmdAdapterSpec{
		InspectCmd:       []string{"python3", "{spec_dir}/mb_adapter.py", "inspect", "--cases", "{cases}"},
		CompileCmd:       []string{"python3", "{spec_dir}/mb_adapter.py", "compile", "--source", "{source}", "--artifact", "{artifact}"},
		CheckCmd:         []string{"python3", "{spec_dir}/mb_adapter.py", "check", "--artifact", "{artifact}", "--case", "{case}"},
		BenchCmd:         []string{"python3", "{spec_dir}/mb_adapter.py", "bench", "--artifact", "{artifact}", "--case", "{case}"},
		CheckMultiCmd:    []string{"python3", "{spec_dir}/mb_adapter.py", "check-multi", "--artifact", "{artifact}", "--cases", "{cases}"},
		BenchMultiCmd:    []string{"python3", "{spec_dir}/mb_adapter.py", "bench-multi", "--artifact", "{artifact}", "--cases", "{cases}", "--samples", "{samples}"},
		StructuredErrors: true,
		TimeoutSec:       30,
	}
	b, err := json.MarshalIndent(specDoc, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(specPath, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return specPath, scriptPath, basePath
}

func newTestMBService(t *testing.T, root, basePath, specPath, scriptPath string, cases []int, arch string, multiStarts int, workerCmd []string) *CampaignService {
	t.Helper()
	vc, cli := searchVerifier(t), buildCLIForSearch(t)
	return &CampaignService{
		Root:      root,
		WorkerCmd: workerCmd,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			cfg := DefaultCampaignOptimizeConfig()
			cfg.ControlPath = basePath
			cfg.Cases = cases
			cfg.TimingMode = "warm"
			cfg.PairedProcs = 3
			cfg.PairedSamples = 2
			cfg.SkipT0 = true
			cfg.DeviceIndices = []int{0}
			cfg.MemoryRoot = "none"
			cfg.ArchSpec = &verify.ArchSpec{Name: arch}
			if multiStarts > 1 {
				cfg.MultiStart = &MultiStartConfig{Starts: multiStarts}
			}
			return CampaignSpec{
				Optimize:    cfg,
				AdapterSpec: specPath,
			}, []string{scriptPath, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}
}

func TestMultiStartSalvagesAbandonedSiblingSpecialistAndAudits(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	root := filepath.Join(tmp, ".karsi")
	specPath, scriptPath, basePath := setupMultiBranchNativeAdapter(t, tmp)

	writeCand := func(name, tag, factor string) string {
		p := filepath.Join(tmp, name)
		src := "// " + tag + "\nvoid kernel(float * __restrict__ x, int n) {\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * " + factor + ";\n    }\n}\n"
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	slow1 := writeCand("s1.c", "SLOW_OTHER", "1.5f")
	winLarge := writeCand("s2_large.c", "WIN_LARGE", "2.0f")
	winSmall := writeCand("s3_small.c", "WIN_SMALL", "3.0f")

	svc := newTestMBService(t, root, basePath, specPath, scriptPath, []int{1, 2}, "gfx1100", 3, []string{"/bin/sh", "-c", "exit 0"})
	maxWall := int64(1200)
	maxSubs := int64(8)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "ms-hl",
		MaxWallSeconds: &maxWall,
		MaxSubmissions: &maxSubs,
	}); err != nil {
		t.Fatalf("svc.Start: %v", err)
	}
	plan, isMulti, err := svc.PrepareMultiStart(ctx, "ms-hl")
	if err != nil || !isMulti || len(plan.Campaigns) != 3 {
		t.Fatalf("PrepareMultiStart: isMulti=%v plan=%+v err=%v", isMulti, plan, err)
	}

	runOne := func(cid, path, purpose string) store.Submission {
		t.Helper()
		o, closeDB, err := svc.open(ctx, cid)
		if err != nil {
			t.Fatalf("open(%s): %v", cid, err)
		}
		defer closeDB()
		sub, _, err := o.Submit(ctx, campaign.SubmitRequest{
			Path: path, ParentID: "root", ParentSHA: o.contract.BaselineSHA256,
			Purpose: purpose, Family: "tiling",
		})
		if err != nil {
			t.Fatalf("o.Submit(%s): %v", cid, err)
		}
		cfg, closeAll, err := svc.Connect(o.spec)
		if err != nil {
			t.Fatal(err)
		}
		defer closeAll()
		cfg = campaignRunConfig(cfg, o.Ledger, o.contract.BaselineSHA256)
		if err := o.RunWorker(ctx, "job-"+sub.ID, func(ctx context.Context, sub store.Submission, p string) (campaign.Evaluation, error) {
			return evalSubmission(ctx, cfg, sub, p)
		}); err != nil {
			t.Fatalf("RunWorker(%s): %v", cid, err)
		}
		got, gerr := o.DB.GetSubmission(ctx, sub.ID)
		if gerr != nil {
			t.Fatal(gerr)
		}
		return got
	}

	// Stage 1:
	// - ms-hl (index 0): 85 us on both shapes (~1.18x)
	// - ms-hl-s2 (index 1, non-parent winner): 95 us on case 1, 35 us on case 2 (~1.73x)
	// - ms-hl-s3 (index 2, abandoned loser with complementary win on case 1): 40 us on case 1, 98 us on case 2 (~1.60x)
	for i, tc := range []struct {
		cid  string
		path string
	}{
		{plan.Campaigns[0], slow1},
		{plan.Campaigns[1], winLarge},
		{plan.Campaigns[2], winSmall},
	} {
		sub := runOne(tc.cid, tc.path, campaign.PurposeScore)
		if sub.State != store.SubmissionDone {
			t.Fatalf("stage-1 submission %d (%s): expected state=%s, got %s", i, tc.cid, store.SubmissionDone, sub.State)
		}
		var out ScoreOutcome
		if err := json.Unmarshal([]byte(sub.ResultJSON), &out); err != nil {
			t.Fatalf("stage-1 submission %d (%s): unmarshal ResultJSON: %v", i, tc.cid, err)
		}
		if out.Verdict != "GAIN" {
			t.Fatalf("stage-1 submission %d (%s): expected verdict=GAIN, got %q (raw=%s)", i, tc.cid, out.Verdict, sub.ResultJSON)
		}
	}

	settled, err := svc.SettleStage1AndExtendWinner(ctx, plan)
	if err != nil {
		t.Fatalf("SettleStage1AndExtendWinner: %v", err)
	}
	if settled.WinnerCampaign != plan.Campaigns[1] {
		t.Fatalf("expected non-parent %s to win Stage-1, got %s (standings=%+v)", plan.Campaigns[1], settled.WinnerCampaign, settled.Standings)
	}
	mirrored, ok := LoadMultiStartPlan(root, settled.WinnerCampaign)
	if !ok || mirrored.WinnerCampaign != settled.WinnerCampaign || len(mirrored.Campaigns) != 3 {
		t.Fatalf("expected mirrored multi_start_plan.json under winner %s, got ok=%v plan=%+v", settled.WinnerCampaign, ok, mirrored)
	}

	oWin, closeWinDB, err := svc.open(ctx, settled.WinnerCampaign)
	if err != nil {
		t.Fatal(err)
	}
	salvaged := svc.collectMultiStartSiblingSpecialists(ctx, oWin, []int{1, 2}, ".c")
	if len(salvaged) != 2 {
		closeWinDB()
		t.Fatalf("expected 2 sibling specialists (ms-hl + ms-hl-s3), got %d: %+v", len(salvaged), salvaged)
	}

	if okSynth := svc.tryPreFinishAutoSynthesize(ctx, oWin, false, 0); !okSynth {
		closeWinDB()
		t.Fatalf("expected tryPreFinishAutoSynthesize to synthesize sibling specialist router for %s", settled.WinnerCampaign)
	}
	cfgW, closeW, err := svc.Connect(oWin.spec)
	if err != nil {
		closeWinDB()
		t.Fatal(err)
	}
	cfgW = campaignRunConfig(cfgW, oWin.Ledger, oWin.contract.BaselineSHA256)
	if err := oWin.RunWorker(ctx, "job-synth-score", func(ctx context.Context, sub store.Submission, p string) (campaign.Evaluation, error) {
		return evalSubmission(ctx, cfgW, sub, p)
	}); err != nil {
		closeW()
		closeWinDB()
		t.Fatalf("synth score worker: %v", err)
	}
	subs, err := oWin.DB.ListSubmissions(ctx, oWin.ID, store.SubmissionDone)
	if err != nil {
		closeW()
		closeWinDB()
		t.Fatal(err)
	}
	foundSynth := false
	for _, sub := range subs {
		if sub.Family == "bucket_router_synthesis" {
			foundSynth = true
			if len(sub.ConstituentParents) < 2 {
				closeW()
				closeWinDB()
				t.Fatalf("expected >=2 ConstituentParents on synthesized router, got %+v", sub.ConstituentParents)
			}
		}
	}
	if !foundSynth {
		closeW()
		closeWinDB()
		t.Fatalf("expected bucket_router_synthesis submission in winner %s ledger", oWin.ID)
	}

	target, err := svc.confirmTarget(ctx, oWin)
	if err != nil || target == nil {
		closeW()
		closeWinDB()
		t.Fatalf("confirmTarget: target=%+v err=%v", target, err)
	}
	if _, _, err := oWin.Submit(ctx, campaign.SubmitRequest{
		Path: target.SourcePath, Purpose: store.PurposeConfirm,
		ParentID: target.ID, ParentSHA: target.SourceHash, Family: target.Family, ExemptReason: "confirm_retest",
	}); err != nil {
		closeW()
		closeWinDB()
		t.Fatal(err)
	}
	if err := oWin.RunWorker(ctx, "job-confirm", func(ctx context.Context, sub store.Submission, p string) (campaign.Evaluation, error) {
		return evalSubmission(ctx, cfgW, sub, p)
	}); err != nil {
		closeW()
		closeWinDB()
		t.Fatalf("confirm worker: %v", err)
	}
	closeW()
	if _, err := svc.close(ctx, oWin, "finished"); err != nil {
		closeWinDB()
		t.Fatalf("close winner: %v", err)
	}
	closeWinDB()

	audit, err := svc.Audit(ctx, settled.WinnerCampaign)
	if err != nil {
		t.Fatalf("Audit(%s): %v", settled.WinnerCampaign, err)
	}
	if !audit.Passed {
		b, _ := json.MarshalIndent(audit.Checks, "", "  ")
		t.Fatalf("expected Audit(%s) Passed=true, got:\n%s", settled.WinnerCampaign, b)
	}
}

func TestCollectMultiStartSiblingSpecialistsRejectsInvalidIdentityAndTampering(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	root := filepath.Join(tmp, ".karsi")
	specPath, scriptPath, basePath := setupMultiBranchNativeAdapter(t, tmp)
	altBase := filepath.Join(tmp, "alt_baseline.c")
	if err := os.WriteFile(altBase, []byte("void kernel(float *x, int n) { for (int i = 0; i < n; ++i) x[i] = 0.0f; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	startCamp := func(id, base string, cases []int, arch string) {
		t.Helper()
		svc := newTestMBService(t, root, base, specPath, scriptPath, cases, arch, 1, []string{"/bin/sh", "-c", "exit 0"})
		maxSubs := int64(6)
		if _, err := svc.Start(ctx, tools.CampaignStartArgs{
			Campaign:       id,
			MaxSubmissions: &maxSubs,
		}); err != nil {
			t.Fatalf("Start(%s): %v", id, err)
		}
	}
	startCamp("win", basePath, []int{1, 2}, "gfx1100")
	startCamp("sib-diff-base", altBase, []int{1, 2}, "gfx1100")
	startCamp("sib-diff-cases", basePath, []int{1, 3}, "gfx1100")
	startCamp("sib-diff-arch", basePath, []int{1, 2}, "sm_89")
	startCamp("sib-quick-only", basePath, []int{1, 2}, "gfx1100")
	startCamp("sib-tampered", basePath, []int{1, 2}, "gfx1100")
	startCamp("sib-flagged-tampered", basePath, []int{1, 2}, "gfx1100")

	plan := MultiStartPlan{
		ParentCampaign: "win",
		WinnerCampaign: "win",
		Campaigns:      []string{"win", "sib-diff-base", "sib-diff-cases", "sib-diff-arch", "sib-quick-only", "sib-tampered", "sib-flagged-tampered"},
	}
	if err := saveMultiStartPlanMirrors(root, plan); err != nil {
		t.Fatal(err)
	}

	candPath := filepath.Join(tmp, "cand.c")
	candSrc := "// WIN_SMALL\nvoid kernel(float * __restrict__ x, int n) { for (int i = 0; i < n; ++i) x[i] = x[i] * 2.0f; }\n"
	if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	svc := newTestMBService(t, root, basePath, specPath, scriptPath, []int{1, 2}, "gfx1100", 1, []string{"/bin/sh", "-c", "exit 0"})
	seedScore := func(cid, purpose string, tamperFile, flagTampered bool) {
		t.Helper()
		o, closeDB, err := svc.open(ctx, cid)
		if err != nil {
			t.Fatal(err)
		}
		defer closeDB()
		sub, _, err := o.Submit(ctx, campaign.SubmitRequest{
			Path: candPath, ParentID: "root", ParentSHA: o.contract.BaselineSHA256,
			Purpose: purpose, Family: "tiling",
		})
		if err != nil {
			t.Fatal(err)
		}
		resJSON := `{"verdict":"GAIN","correct":true,"all_cases":true,"cases":[{"case":1,"correct":true,"baseline_us":100,"candidate_us":40},{"case":2,"correct":true,"baseline_us":100,"candidate_us":90}]}`
		if _, err := o.DB.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, ResultJSON: resJSON,
		}); err != nil {
			t.Fatal(err)
		}
		if tamperFile {
			sp := o.SourcePath(sub.SourceSHA256, sub.SourceExt)
			if err := os.Chmod(sp, 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(sp, []byte(candSrc+"\n// tampered\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if flagTampered {
			reason := "abandoned without a re-test (seal_tampered)"
			if err := o.DB.UpdateCampaignProgress(ctx, cid, nil, 0, "closed", &reason); err != nil {
				t.Fatal(err)
			}
		}
	}

	seedScore("sib-diff-base", campaign.PurposeScore, false, false)
	seedScore("sib-diff-cases", campaign.PurposeScore, false, false)
	seedScore("sib-diff-arch", campaign.PurposeScore, false, false)
	seedScore("sib-quick-only", campaign.PurposeQuick, false, false)
	seedScore("sib-tampered", campaign.PurposeScore, true, false)
	seedScore("sib-flagged-tampered", campaign.PurposeScore, false, true)

	// Also ensure T2 anomalous verdicts (CHECK_MEASUREMENT / SUSPICIOUS_TOO_FAST / bad per-case verdict)
	// are rejected even though they carry positive candidate_us latencies and pass loose correctness checks.
	startCamp("sib-bad-verdict", basePath, []int{1, 2}, "gfx1100")
	plan.Campaigns = append(plan.Campaigns, "sib-bad-verdict")
	if err := saveMultiStartPlanMirrors(root, plan); err != nil {
		t.Fatal(err)
	}
	oBad, closeBadDB, err := svc.open(ctx, "sib-bad-verdict")
	if err != nil {
		t.Fatal(err)
	}
	for i, badJSON := range []string{
		`{"verdict":"CHECK_MEASUREMENT","stage_reached":"T2","correct":true,"all_cases":true,"cases":[{"case":1,"correct":true,"baseline_us":100,"candidate_us":20},{"case":2,"correct":true,"baseline_us":100,"candidate_us":20}]}`,
		`{"verdict":"GAIN","stage_reached":"T2","correct":true,"all_cases":true,"cases":[{"case":1,"verdict":"SUSPICIOUS_TOO_FAST","correct":true,"baseline_us":100,"candidate_us":1},{"case":2,"verdict":"GAIN","correct":true,"baseline_us":100,"candidate_us":90}]}`,
	} {
		altCand := filepath.Join(tmp, "bad_cand_"+string(rune('a'+i))+".c")
		if err := os.WriteFile(altCand, []byte("// bad\nvoid kernel(float * __restrict__ x, int n) { for (int i = 0; i < n; ++i) x[i] = x[i] * "+string(rune('4'+i))+".0f; }\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		bSub, _, berr := oBad.Submit(ctx, campaign.SubmitRequest{
			Path: altCand, ParentID: "root", ParentSHA: oBad.contract.BaselineSHA256,
			Purpose: campaign.PurposeScore, Family: "tiling",
		})
		if berr != nil {
			t.Fatal(berr)
		}
		if _, ferr := oBad.DB.FinishSubmission(ctx, bSub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, ResultJSON: badJSON,
		}); ferr != nil {
			t.Fatal(ferr)
		}
	}
	closeBadDB()

	oWin, closeWinDB, err := svc.open(ctx, "win")
	if err != nil {
		t.Fatal(err)
	}
	defer closeWinDB()
	if got := svc.collectMultiStartSiblingSpecialists(ctx, oWin, []int{1, 2}, ".c"); len(got) != 0 {
		t.Fatalf("expected 0 salvaged specialists from mismatched/quick-only/tampered siblings, got %+v", got)
	}
}

func TestWorkerInFlightIntentBroadcastAndExploreCap(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	root := filepath.Join(tmp, ".karsi")
	specPath, scriptPath, basePath := setupMultiBranchNativeAdapter(t, tmp)

	ws1 := filepath.Join(tmp, "ws1")
	ws2 := filepath.Join(tmp, "ws2")
	if err := os.MkdirAll(ws1, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(ws2, 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile := func(dir, name, tag string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("// "+tag+"\nvoid kernel(float *x, int n) {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	w1a := writeFile(ws1, "a.c", "w1-a")
	w1b := writeFile(ws1, "b.c", "w1-b")
	w1c := writeFile(ws1, "c.c", "w1-c")
	w1s := writeFile(ws1, "s.c", "w1-score")
	w2a := writeFile(ws2, "a.c", "w2-a")

	sleeper := []string{"/bin/sh", "-c", "sleep 30"}
	svcBase := newTestMBService(t, root, basePath, specPath, scriptPath, []int{1, 2}, "gfx1100", 1, sleeper)
	maxSubs := int64(10)
	if _, err := svcBase.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "mb-intent",
		MaxSubmissions: &maxSubs,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	svc1 := *svcBase
	svc1.WorkerID = "1"
	svc2 := *svcBase
	svc2.WorkerID = "2"
	zero := 0

	// Worker 1 queues 2 quick explorations.
	r1a, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1a, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-a", Hypothesis: "try block 64", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("worker1 quick #1 failed: %v", err)
	}
	rep1a := r1a.(SubmissionReply)
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1b, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-b", Hypothesis: "try block 128", WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("worker1 quick #2 failed: %v", err)
	}

	// Worker 2 calls Next() and observes Worker 1's in-flight intent + parent collision hint.
	nextRaw, err := svc2.Next(ctx, tools.CampaignNextArgs{Campaign: "mb-intent"})
	if err != nil {
		t.Fatalf("worker2 Next failed: %v", err)
	}
	nextView := nextRaw.(CampaignNextView)
	if len(nextView.InFlight) != 2 {
		t.Fatalf("expected 2 in-flight submissions in NextView, got %+v", nextView.InFlight)
	}
	if !strings.Contains(strings.Join(nextView.ToolHints(), "\n"), "[InFlight]") {
		t.Fatalf("expected [InFlight] hint on same-parent collision, got %+v", nextView.ToolHints())
	}

	// Worker 1's 3rd distinct in-flight quick is blocked at 0 quota.
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1c, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-c", Hypothesis: "try block 256", WaitSeconds: &zero,
	}); err == nil || !strings.Contains(err.Error(), "in-flight exploration") {
		t.Fatalf("expected worker1 3rd in-flight quick to be capped, got err=%v", err)
	}

	// Same source w1a with different Cases must NOT bypass the explore cap.
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1a, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-a", Hypothesis: "try subset case 1", Cases: []int{1}, WaitSeconds: &zero,
	}); err == nil || !strings.Contains(err.Error(), "in-flight exploration") {
		t.Fatalf("expected same source with different Cases to be capped, got err=%v", err)
	}

	// Idempotent re-lookup of Worker 1's existing quick #1 is still allowed.
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1a, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-a", Hypothesis: "try block 64", WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("expected idempotent re-query of %s to pass explore cap, got %v", rep1a.ID, err)
	}

	// Worker 2 idempotently reusing Worker 1's in-flight quick #1 must NOT steal SubWorker ownership.
	if _, err := svc2.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1a, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-a", Hypothesis: "reuse peer in-flight", WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("expected worker2 idempotent reuse of %s to succeed, got %v", rep1a.ID, err)
	}
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1c, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "tile-c", Hypothesis: "must stay capped after peer reuse", WaitSeconds: &zero,
	}); err == nil || !strings.Contains(err.Error(), "in-flight exploration") {
		t.Fatalf("expected worker1 3rd quick to remain capped after worker2 reused %s, got err=%v", rep1a.ID, err)
	}

	// Decision-tier score from Worker 1 bypasses the exploration cap.
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w1s, Parent: "root", Purpose: campaign.PurposeScore,
		Family: "fusion", Hypothesis: "promote winner", WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("expected score submission to bypass worker explore cap, got %v", err)
	}

	// Worker 2's own quick succeeds and receives Worker 1's [TeamIntent] delta inline.
	r2a, err := svc2.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "mb-intent", Path: w2a, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "split-k", Hypothesis: "orthogonal split-k", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("expected worker2 quick #1 to succeed, got %v", err)
	}
	rep2a := r2a.(SubmissionReply)
	if rep2a.NextState == nil || !strings.Contains(strings.Join(rep2a.NextState.TeamDelta, "\n"), "[TeamIntent]") {
		t.Fatalf("expected worker2 to receive [TeamIntent] TeamDelta, got %+v", rep2a.NextState)
	}

	o, closeDB, err := svcBase.open(ctx, "mb-intent")
	if err != nil {
		t.Fatal(err)
	}
	defer closeDB()
	_ = o.Stop(ctx, "test cleanup")
}
