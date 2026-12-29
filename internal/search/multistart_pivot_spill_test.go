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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSpillEliminationHintOnGainAndQuickReport(t *testing.T) {
	dir := t.TempDir()
	o := &openCampaign{
		Ledger: &campaign.Ledger{ID: "camp-spill", Dir: dir},
		spec: CampaignSpec{
			Optimize: OptimizeConfig{
				Cases:    []int{1},
				ArchSpec: &verify.ArchSpec{Name: "gfx1100"},
			},
		},
		baseline: filepath.Join(dir, "base.py"),
		contract: store.CampaignContract{BaselineSHA256: "bsha"},
	}

	// GAIN with n_spills=528 must still surface priority spill fix warning at top slot.
	gainSpill := store.Submission{
		ID:           "s0001",
		ParentID:     "root",
		SourceSHA256: "csha1",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		ResultJSON:   `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":82.685,"n_spills":528,"n_regs":256}`,
	}
	hints := buildSubmissionHintsWithContext(o, gainSpill, CampaignBudget{SubmissionsUsed: 1}, nil, []store.Submission{gainSpill}, false)
	if len(hints) == 0 || !strings.Contains(hints[0], "n_spills=528") || !strings.Contains(hints[0], "tl.static_range") || !strings.Contains(hints[0], "range(0, K, BLOCK_K)") {
		t.Fatalf("expected top-priority Triton spill elimination hint on GAIN with 528 spills, got: %v", hints)
	}

	// Zero spills must NOT trigger false-positive spill hint.
	zeroSpill := store.Submission{
		ID:           "s0002",
		ParentID:     "root",
		SourceSHA256: "csha2",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		ResultJSON:   `{"verdict":"GAIN","accepted":true,"n_spills":0,"profile":"n_spills=0 n_regs=192"}`,
	}
	zeroJoined := strings.Join(buildSubmissionHintsWithContext(o, zeroSpill, CampaignBudget{SubmissionsUsed: 2}, nil, []store.Submission{zeroSpill}, false), "\n")
	if strings.Contains(zeroJoined, "PRIORITY SPILL FIX") || strings.Contains(zeroJoined, "tl.static_range") {
		t.Fatalf("zero-spill submission must not emit spill hint, got: %s", zeroJoined)
	}

	// quickEvalReport surfaces spill_warning and appends it to diag_hint even when PASS_FASTER.
	spills := 528
	regs := 256
	r := &optimizeRun{cfg: OptimizeConfig{Cases: []int{1}, ArchSpec: &verify.ArchSpec{Name: "gfx1100"}}}
	qRep := r.quickEvalReport(filepath.Join(dir, "cand.py"), []int{1}, caseMeasurements{
		results: map[int]adapter.MeasureResult{
			1: {Correct: true, SamplesUs: []float64{10, 10}, NSpills: &spills, NRegs: &regs},
		},
	}, map[int]float64{1: 50}, "", nil)
	if w, _ := qRep["spill_warning"].(string); !strings.Contains(w, "n_spills=528") || !strings.Contains(w, "tl.static_range") {
		t.Fatalf("expected quickEvalReport spill_warning, got: %+v", qRep)
	}
	if dh, _ := qRep["diag_hint"].(string); !strings.Contains(dh, "n_spills=528") || !strings.Contains(dh, "tl.static_range") {
		t.Fatalf("expected quickEvalReport diag_hint to include spill fix on PASS_FASTER, got: %q", dh)
	}
	// Non-.py native kernel must not emit Triton-only loop syntax.
	qNative := r.quickEvalReport(filepath.Join(dir, "cand.cu"), []int{1}, caseMeasurements{
		results: map[int]adapter.MeasureResult{
			1: {Correct: true, SamplesUs: []float64{10, 10}, NSpills: &spills, NRegs: &regs},
		},
	}, map[int]float64{1: 50}, "", nil)
	if w, _ := qNative["spill_warning"].(string); !strings.Contains(w, "#pragma unroll") || strings.Contains(w, "range(0, K, BLOCK_K)") {
		t.Fatalf("expected native spill_warning without Triton syntax, got: %q", w)
	}

	// o.reply on quick PASS_FASTER with n_spills=528 must prepend spill fix to NextStep and pin it inside hints.
	db, err := store.Open(filepath.Join(dir, "spill.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-spill", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "camp-spill", ConfigJSON: "{}", BaselineSHA256: "bsha"}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "camp-spill", DedupKey: "k-sp", Purpose: campaign.PurposeQuick, ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "csha-sp",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"PASS_FASTER","all_cases":true,"geomean_speedup":2.5,"n_spills":528,"n_regs":256}`,
	}); err != nil {
		t.Fatal(err)
	}
	doneSub, err := db.GetSubmission(ctx, sub.ID)
	if err != nil {
		t.Fatal(err)
	}
	oReply := &openCampaign{
		Ledger:   &campaign.Ledger{ID: "camp-spill", DB: db, Dir: dir},
		spec:     CampaignSpec{Optimize: OptimizeConfig{Cases: []int{1}, MemoryRoot: "none", ArchSpec: &verify.ArchSpec{Name: "gfx1100"}}},
		baseline: filepath.Join(dir, "base.py"),
		contract: store.CampaignContract{BaselineSHA256: "bsha"},
	}
	rep, err := oReply.reply(ctx, doneSub)
	if err != nil {
		t.Fatalf("o.reply(PASS_FASTER+spill): %v", err)
	}
	if !strings.HasPrefix(rep.NextStep, "[PRIORITY SPILL FIX: n_spills=528") {
		t.Fatalf("expected spill fix prepended to PASS_FASTER NextStep, got: %q", rep.NextStep)
	}
	if len(rep.hints) < 2 || !strings.Contains(rep.hints[1], "PRIORITY SPILL FIX") {
		t.Fatalf("expected spill fix pinned at slot 1 behind quick promote, got: %v", rep.hints)
	}
}

func TestThreeConsecutiveSlowerEmitsStructuralPivotHintAndNextStep(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-slow", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "camp-slow", ConfigJSON: "{}", BaselineSHA256: "bsha",
	}); err != nil {
		t.Fatal(err)
	}
	subs := []store.Submission{
		{ID: "s0001", CampaignID: "camp-slow", DedupKey: "k1", Purpose: campaign.PurposeQuick, ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "a1"},
		{ID: "s0002", CampaignID: "camp-slow", DedupKey: "k2", Purpose: campaign.PurposeQuick, ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "a2"},
		{ID: "s0003", CampaignID: "camp-slow", DedupKey: "k3", Purpose: campaign.PurposeQuick, ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "a3"},
	}
	for _, s := range subs {
		reserved, _, err := db.ReserveSubmission(ctx, s)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, reserved.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT","accepted":false}`,
		}); err != nil {
			t.Fatal(err)
		}
	}
	allSubs, err := db.ListSubmissions(ctx, "camp-slow", "")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "camp-slow"), 0o755); err != nil {
		t.Fatal(err)
	}
	rubs := rsi.DiagnoseCampaignSubmissionsWithPolicy(allSubs, nil, 3)
	hints := strings.Join(throttleSubmitRubricHints(filepath.Join(dir, "camp-slow"), filepath.Join(dir, "cand.py"), "root", rubs), "\n")
	if !strings.Contains(hints, "campaign_restore_parent") || !strings.Contains(hints, "parallelization axis") {
		t.Fatalf("expected structural pivot hint after 3 slower submissions (subs=%+v rubs=%+v), got: %q", allSubs, rubs, hints)
	}

	o := &openCampaign{
		Ledger:   &campaign.Ledger{ID: "camp-slow", DB: db, Dir: filepath.Join(dir, "camp-slow")},
		baseline: filepath.Join(dir, "base.py"),
		contract: store.CampaignContract{BaselineSHA256: "bsha"},
		spec:     CampaignSpec{Optimize: OptimizeConfig{Cases: []int{1}, MemoryRoot: "none"}},
	}
	rep, err := o.reply(ctx, allSubs[2])
	if err != nil {
		t.Fatalf("o.reply: %v", err)
	}
	if !strings.Contains(rep.NextStep, "STALL (3 consecutive slower") || !strings.Contains(rep.NextStep, "parallelization axis") {
		t.Fatalf("expected STALL structural pivot NextStep, got: %q", rep.NextStep)
	}
}

func TestMultiStartHalvingPauseExtendAbandonAndAudit(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	dev := 2400 + int(lifecycleDevice.Add(1))
	sh := filepath.Join(dir, "harness.sh")
	mustWrite(t, sh, `#!/bin/sh
case "$1" in
compile) cp "$2" "$3" ;;
check) true ;;
bench) sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.0, \1.0, \1.0]/p' "$2" ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[256],"dtype":"float32","numel":256}]},{"case":2,"tensors":[{"name":"x","shape":[512],"dtype":"float32","numel":512}]}]}' ;;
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

	base := filepath.Join(dir, "base_op.c")
	mustWrite(t, base, "static const int latency_us = 100;\nint op(int x) { return x + latency_us; }\n")
	fast1 := filepath.Join(dir, "fast_s1.c")
	mustWrite(t, fast1, "static const int latency_us = 70;\nint op(int x) { return x + latency_us; }\n")
	fast2 := filepath.Join(dir, "fast_s2.c")
	mustWrite(t, fast2, "static const int latency_us = 40;\nint op(int x) { return x + latency_us; }\n")
	fast2b := filepath.Join(dir, "fast_s2b.c")
	mustWrite(t, fast2b, "static const int latency_us = 30;\nint op(int x) { return x + latency_us; }\n")
	fast3 := filepath.Join(dir, "fast_s3.c")
	mustWrite(t, fast3, "static const int latency_us = 85;\nint op(int x) { return x + latency_us; }\n")

	vc, cli := searchVerifier(t), buildCLIForSearch(t)
	maxSubs := int64(4)
	maxWall := int64(1200)
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: idleWorkerCmd,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			cfg := DefaultCampaignOptimizeConfig()
			cfg.ControlPath = base
			cfg.Cases = []int{1, 2}
			cfg.TimingMode = "warm"
			cfg.PairedProcs = 3
			cfg.PairedSamples = 2
			cfg.SkipT0 = true
			cfg.DeviceIndices = []int{dev}
			cfg.MemoryRoot = "none"
			cfg.ArchSpec = &verify.ArchSpec{Name: "cpu-test"}
			cfg.MultiStart = &MultiStartConfig{Starts: 3}
			return CampaignSpec{
				Optimize:    cfg,
				AdapterSpec: specPath,
			}, []string{sh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "ms-demo",
		MaxSubmissions: &maxSubs,
		MaxWallSeconds: &maxWall,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	plan, isMulti, err := svc.PrepareMultiStart(ctx, "ms-demo")
	if err != nil || !isMulti {
		t.Fatalf("PrepareMultiStart: isMulti=%v err=%v", isMulti, err)
	}
	if len(plan.Campaigns) != 3 || len(plan.Structures) != 3 {
		t.Fatalf("unexpected plan: %+v", plan)
	}
	if plan.Stage1WallSeconds != 600 || plan.Stage2WallSeconds != 600 {
		t.Fatalf("expected 600/600 wall split, got %d/%d", plan.Stage1WallSeconds, plan.Stage2WallSeconds)
	}
	if plan.Stage1MaxSubmissions == nil || *plan.Stage1MaxSubmissions != 2 {
		t.Fatalf("expected stage1 max_submissions=2, got %v", plan.Stage1MaxSubmissions)
	}

	runQueued := func(cid, path string) {
		t.Helper()
		o, closeDB, err := svc.open(ctx, cid)
		if err != nil {
			t.Fatalf("open(%s): %v", cid, err)
		}
		defer closeDB()
		sub, _, err := o.Submit(ctx, campaign.SubmitRequest{
			Path: path, ParentID: "root", ParentSHA: o.contract.BaselineSHA256,
			Purpose: campaign.PurposeScore, Family: "tiling",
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
	}

	// Stage 1: start-2 (40 us, ~2.5x) beats start-1 (70 us) and start-3 (85 us).
	runQueued(plan.Campaigns[0], fast1)
	runQueued(plan.Campaigns[1], fast2)
	runQueued(plan.Campaigns[2], fast3)

	// Settle Stage 1: start-2 wins, start-1 & start-3 abandoned, winner extended in place.
	settled, err := svc.SettleStage1AndExtendWinner(ctx, plan)
	if err != nil {
		t.Fatalf("SettleStage1AndExtendWinner: %v", err)
	}
	if settled.WinnerCampaign != plan.Campaigns[1] {
		t.Fatalf("expected winner %s, got %s (standings=%+v)", plan.Campaigns[1], settled.WinnerCampaign, settled.Standings)
	}
	if raw, ok := LoadMultiStartPlan(root, "ms-demo"); !ok || raw.WinnerCampaign != settled.WinnerCampaign {
		t.Fatalf("expected persisted winner plan, got ok=%v plan=%+v", ok, raw)
	}
	// Verify losers are actually closed/abandoned in DB and winner's MaxSubmissions was actually extended above Stage-1 limit (2).
	checkDB, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	for _, cid := range plan.Campaigns {
		camp, gerr := checkDB.GetCampaign(ctx, cid)
		if gerr != nil {
			checkDB.Close()
			t.Fatalf("GetCampaign(%s): %v", cid, gerr)
		}
		if cid == settled.WinnerCampaign {
			if camp.State != "active" {
				checkDB.Close()
				t.Fatalf("expected winner %s to remain active, got state=%q", cid, camp.State)
			}
			con, cerr := checkDB.GetCampaignContract(ctx, cid)
			if cerr != nil || con.MaxSubmissions == nil || *con.MaxSubmissions <= *plan.Stage1MaxSubmissions {
				checkDB.Close()
				t.Fatalf("expected winner %s MaxSubmissions extended above stage1 (%d), got %v err=%v", cid, *plan.Stage1MaxSubmissions, con.MaxSubmissions, cerr)
			}
		} else {
			if camp.State != "closed" {
				checkDB.Close()
				t.Fatalf("expected loser %s to be closed/abandoned after Stage-1 settle, got state=%q", cid, camp.State)
			}
			if camp.CloseReason == nil || !strings.Contains(*camp.CloseReason, "abandon") {
				checkDB.Close()
				t.Fatalf("expected loser %s CloseReason to record abandonment, got %v", cid, camp.CloseReason)
			}
		}
	}
	checkDB.Close()

	// Stage 2: winner submits TWO more candidates (bringing total scored submissions to 3 > stage1 cap 2),
	// proving Stage-2 budget extension actually took effect.
	fast2a := filepath.Join(dir, "fast2a.c")
	if err := os.WriteFile(fast2a, []byte("static const int latency_us = 35;\nint k(int x) { return x + latency_us; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runQueued(settled.WinnerCampaign, fast2a)
	runQueued(settled.WinnerCampaign, fast2b)

	// Confirm and close winner.
	oWin, closeWinDB, err := svc.open(ctx, settled.WinnerCampaign)
	if err != nil {
		t.Fatal(err)
	}
	target, err := svc.confirmTarget(ctx, oWin)
	if err != nil || target == nil {
		closeWinDB()
		t.Fatalf("confirmTarget: target=%+v err=%v", target, err)
	}
	_, _, err = oWin.Submit(ctx, campaign.SubmitRequest{
		Path: target.SourcePath, Purpose: store.PurposeConfirm,
		ParentID: target.ID, ParentSHA: target.SourceHash, Family: target.Family, ExemptReason: "confirm_retest",
	})
	if err != nil {
		closeWinDB()
		t.Fatal(err)
	}
	cfgW, closeW, err := svc.Connect(oWin.spec)
	if err != nil {
		closeWinDB()
		t.Fatal(err)
	}
	cfgW = campaignRunConfig(cfgW, oWin.Ledger, oWin.contract.BaselineSHA256)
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

	// Every single campaign (winner + 2 abandoned losers) must pass campaign audit.
	for _, cid := range plan.Campaigns {
		aud, aerr := svc.Audit(ctx, cid)
		if aerr != nil {
			t.Fatalf("Audit(%s): %v", cid, aerr)
		}
		if !aud.Passed {
			b, _ := json.MarshalIndent(aud.Checks, "", "  ")
			t.Fatalf("Audit(%s) failed:\n%s", cid, b)
		}
	}

	// Exporting via parentID ("ms-demo") must transparently export the winner's CONFIRMED kernel.
	outKernel := filepath.Join(dir, "exported_winner.c")
	exp, err := svc.Export(ctx, "ms-demo", outKernel)
	if err != nil {
		t.Fatalf("Export(parent): %v", err)
	}
	if exp.Campaign != settled.WinnerCampaign || exp.Verdict != "CONFIRMED" {
		t.Fatalf("unexpected export reply: %+v", exp)
	}
	gotBytes, err := os.ReadFile(outKernel)
	if err != nil || !strings.Contains(string(gotBytes), "latency_us = 30") {
		t.Fatalf("exported kernel content mismatch: %q err=%v", string(gotBytes), err)
	}

	// Comma-list resume after Stage 1 settlement must return persisted plan instead of failing on closed loser.
	resumed, isMultiRes, rerr := svc.PrepareMultiStart(ctx, strings.Join(plan.Campaigns, ","))
	if rerr != nil || !isMultiRes || resumed.WinnerCampaign != settled.WinnerCampaign {
		t.Fatalf("expected comma-list resume to reuse persisted winner plan, got isMulti=%v plan=%+v err=%v", isMultiRes, resumed, rerr)
	}

	// computeMultiStartStanding must report the quick winner's BestSpills when adjusted quick beats a lower score.
	qDB, err := store.Open(filepath.Join(dir, "qstand.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer qDB.Close()
	if err := qDB.CreateCampaign(ctx, store.Campaign{ID: "qs", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := qDB.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "qs", ConfigJSON: "{}", BaselineSHA256: "bsha"}); err != nil {
		t.Fatal(err)
	}
	sSub, _, _ := qDB.ReserveSubmission(ctx, store.Submission{CampaignID: "qs", DedupKey: "sc", Purpose: campaign.PurposeScore, ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "sha-sc"})
	_, _ = qDB.FinishSubmission(ctx, sSub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true,"geomean_speedup":1.2,"n_spills":12}`})
	qSub, _, _ := qDB.ReserveSubmission(ctx, store.Submission{CampaignID: "qs", DedupKey: "qk", Purpose: campaign.PurposeQuick, ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "sha-qk"})
	_, _ = qDB.FinishSubmission(ctx, qSub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER","all_cases":true,"geomean_speedup":2.5,"n_spills":0}`})
	qs, err := computeMultiStartStanding(ctx, qDB, "qs", "sA")
	if err != nil {
		t.Fatal(err)
	}
	if qs.BestID != qSub.ID || qs.BestSpills != 0 {
		t.Fatalf("expected BestID/BestSpills synced to winning quick candidate (%s, 0), got (%s, %d)", qSub.ID, qs.BestID, qs.BestSpills)
	}
}

func TestResolveSealedAuditPathDoesNotHijackSameNamedExternalDir(t *testing.T) {
	tmp := t.TempDir()
	root := filepath.Join(tmp, "roots", "ms1-cdro")
	campDir := filepath.Join(root, "ms1-cdro")
	extDir := filepath.Join(tmp, "specs_run", "ms1-cdro")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(extDir, 0o755); err != nil {
		t.Fatal(err)
	}
	extFile := filepath.Join(extDir, "adapter.json")
	if err := os.WriteFile(extFile, []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, local := resolveSealedAuditPath(root, campDir, "ms1-cdro", strings.TrimPrefix(extFile, "/"))
	if got != extFile || local {
		t.Fatalf("expected external sealed file %q (local=false), got %q (local=%v)", extFile, got, local)
	}
	localReport := filepath.Join(campDir, "report.json")
	if err := os.WriteFile(localReport, []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gotLocal, isLocal := resolveSealedAuditPath(root, campDir, "ms1-cdro", strings.TrimPrefix(localReport, "/"))
	if gotLocal != localReport || !isLocal {
		t.Fatalf("expected campaign-local report %q (local=true), got %q (local=%v)", localReport, gotLocal, isLocal)
	}
}
