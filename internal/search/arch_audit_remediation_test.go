package search

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestInspectOnceDefersOnPreflightFailure(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	const campID = "camp-preflight-defer"
	if err := db.CreateCampaign(ctx, store.Campaign{ID: campID, State: "active"}); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KARSI_MOCK_FREE_MEM_MB", "16")

	campDir := filepath.Join(tmp, campID)
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := OptimizeConfig{
		Cases:         []int{1},
		DeviceIndices: []int{99431},
		HostGuard:     &adapter.HostGuardConfig{MinFreeMemMB: 4096},
		Adapter:       &adapter.Runner{BridgeCmd: []string{"/bin/true"}},
	}

	if err := inspectOnceWithTimeout(ctx, db, campID, cfg, campDir, 200*time.Millisecond); err != nil {
		t.Fatalf("expected inspectOnce to defer non-fatally on preflight failure, got err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(campDir, "workloads.json")); !os.IsNotExist(err) {
		t.Fatalf("workloads.json must not be generated when preflight fails, stat err=%v", err)
	}
	jobs, err := db.ListSchedulerJobs(ctx, campID, 10)
	if err != nil {
		t.Fatal(err)
	}
	foundFailedPreflight := false
	for _, j := range jobs {
		if strings.Contains(j.JobID, "-inspect-") && j.State == "FAILED" && j.PreflightStatus == "fail" {
			foundFailedPreflight = true
		}
	}
	if !foundFailedPreflight {
		t.Fatalf("expected FAILED inspect receipt with preflight_status=fail, got %+v", jobs)
	}
}

func TestBrokenLockDirIsNeverChargedToCandidate(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	notADir := filepath.Join(tmp, "lock-file")
	if err := os.WriteFile(notADir, []byte("not a directory"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv(proc.GPULockDirEnv, notADir)

	root := filepath.Join(tmp, ".karsi")
	ctrl := filepath.Join(tmp, "ctrl.c")
	cand := filepath.Join(tmp, "cand.c")
	if err := os.WriteFile(ctrl, []byte("int k(int x) { return x; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte("int k(int x) { return x + 1; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	bridge := filepath.Join(tmp, "bridge.py")
	bridgeSrc := "#!/usr/bin/env python3\nimport json\nprint(json.dumps({'schema':'kernel-agent-rsi-adapter/v1','correct':True,'error_stage':'none','samples_us':[10.0,10.0,10.0],'native_signature':'sig1'}))\n"
	if err := os.WriteFile(bridge, []byte(bridgeSrc), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(tmp, "adapter.json")
	specJSON, _ := json.Marshal(map[string]any{
		"schema":     "kernel-agent-rsi-adapter-spec/v1",
		"bridge_cmd": []string{"python3", bridge},
	})
	if err := os.WriteFile(specPath, specJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	cfgPath := filepath.Join(tmp, "opt.json")
	if err := os.WriteFile(cfgPath, []byte(`{"cases":[1],"skip_t0":true,"device_indices":[99432]}`), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// Verify direct scheduler lock classification wraps both ErrInfra and ErrSetup via proc.ErrLockDir.
	_, _, lerr := adapter.LockDevice(ctx, 99432)
	if !errors.Is(lerr, adapter.ErrInfra) || !errors.Is(lerr, adapter.ErrSetup) || !errors.Is(lerr, proc.ErrLockDir) {
		t.Fatalf("LockDevice on broken lock dir = %v, want ErrInfra + ErrSetup + proc.ErrLockDir", lerr)
	}

	svc := &CampaignService{
		Root: root,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   ctrl,
					Cases:         []int{1},
					SkipT0:        true,
					DeviceIndices: []int{99432},
				},
			}, []string{ctrl, bridge}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Verifier = vc
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridge}}
			return cfg, func() {}, nil
		},
		WorkerCmd: []string{"/bin/true"},
	}
	campID := "broken-lock-camp"
	if err := os.MkdirAll(filepath.Join(root, campID), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, campID, "workloads.json"), []byte(`{"available":false}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign: campID,
		Baseline: ctrl,
	}); err != nil {
		t.Fatalf("Start with pre-existing workloads.json: %v", err)
	}
	o, closeDB, err := svc.open(ctx, campID)
	if err != nil {
		t.Fatal(err)
	}
	defer closeDB()
	cfg, closeAll, err := svc.Connect(o.spec)
	if err != nil {
		t.Fatal(err)
	}
	defer closeAll()
	cfg = campaignRunConfig(cfg, o.Ledger, o.contract.BaselineSHA256)

	sub, _, err := o.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   campID,
		ParentID:     "root",
		Purpose:      "score",
		DedupKey:     "dedup-broken-lock-1",
		SourceSHA256: strings.Repeat("b", 64),
		SourceExt:    ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	ev, evalErr := evalSubmission(ctx, cfg, sub, cand)
	if evalErr != nil {
		if !errors.Is(evalErr, adapter.ErrInfra) || !errors.Is(evalErr, adapter.ErrSetup) {
			t.Fatalf("evalSubmission error = %v, want ErrInfra + ErrSetup", evalErr)
		}
		if !stopsRun(ctx, evalErr) {
			t.Fatalf("stopsRun must return true on broken lock dir error %v", evalErr)
		}
		if _, ferr := o.DB.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:  store.SubmissionInfra,
			Reason: evalErr.Error(),
		}); ferr != nil {
			t.Fatal(ferr)
		}
	} else {
		if ev.State != store.SubmissionInfra {
			t.Fatalf("expected evalSubmission outcome state=%q on broken lock dir, got %+v", store.SubmissionInfra, ev.SubmissionOutcome)
		}
		if _, ferr := o.DB.FinishSubmission(ctx, sub.ID, ev.SubmissionOutcome); ferr != nil {
			t.Fatal(ferr)
		}
	}
	gotSub, err := o.DB.GetSubmission(ctx, sub.ID)
	if err != nil || gotSub.State != store.SubmissionInfra {
		t.Fatalf("expected submission state=%q, got %+v err=%v", store.SubmissionInfra, gotSub, err)
	}
}

func TestCampaignSubmitReturnsWhenGPUBusy(t *testing.T) {
	oldTimeout := outOfBandProfileLockTimeout
	outOfBandProfileLockTimeout = 80 * time.Millisecond
	t.Cleanup(func() { outOfBandProfileLockTimeout = oldTimeout })

	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-busy-prof", State: "active"}); err != nil {
		t.Fatal(err)
	}
	srcPath := filepath.Join(tmp, "k.cu")
	if err := os.WriteFile(srcPath, []byte("__global__ void k(){}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	const busyDev = 99433
	_, unlock, err := scheduler.LockDevice(ctx, busyDev)
	if err != nil {
		t.Fatal(err)
	}
	defer unlock()

	r := &optimizeRun{
		cfg: OptimizeConfig{
			Cases:      []int{1},
			ProfileCmd: []string{"/bin/sh", "-c", "echo should_not_run"},
		},
		outDir:     tmp,
		defaultDev: busyDev,
		sched:      scheduler.New(nil, db),
		ledgerDB:   db,
		campaignID: "camp-busy-prof",
	}
	start := time.Now()
	backend, text, reason := r.runProfile(ctx, srcPath, []int{1}, "auto")
	elapsed := time.Since(start)
	if elapsed > 2*time.Second {
		t.Fatalf("out-of-band runProfile blocked for %v while GPU was busy", elapsed)
	}
	if backend != "none" || text != "" || !strings.HasPrefix(reason, "GPU busy:") {
		t.Fatalf("expected GPU busy deferral, got backend=%q text=%q reason=%q", backend, text, reason)
	}

	jobs, err := db.ListSchedulerJobs(ctx, "camp-busy-prof", 10)
	if err != nil {
		t.Fatal(err)
	}
	var sawWait, sawFailed bool
	for _, j := range jobs {
		if j.Slot == store.GPULockWaitMeterSlot && j.DurationMs > 0 {
			sawWait = true
		}
		if strings.Contains(j.JobID, "-profile-") && j.State == "FAILED" {
			sawFailed = true
		}
	}
	if !sawWait || !sawFailed {
		t.Fatalf("expected persisted lock-wait span and FAILED profile receipt, got %+v", jobs)
	}
}

func TestAutotuneTwiceKeepsBothRuns(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.EnsureCampaign(ctx, "tune-camp", "tune-camp"); err != nil {
		t.Fatal(err)
	}
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(filepath.Join(tmp, "mem"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	ctrl := filepath.Join(tmp, "ctrl.c")
	tmpl := filepath.Join(tmp, "tmpl.c")
	if err := os.WriteFile(ctrl, []byte("int k(int x) { return x; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tmpl, []byte("int k(int x) { return x + {{DELTA}}; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	bridge := filepath.Join(tmp, "bridge.py")
	bridgeSrc := `#!/usr/bin/env python3
import hashlib, json, sys
src = open(sys.argv[sys.argv.index('--source')+1]).read()
ns = int(sys.argv[sys.argv.index('--samples')+1]) if '--samples' in sys.argv else 4
lat = 8.0 if ('+ 1' in src or '+ 2' in src) else 12.0
samples = [lat + 0.01 * (i % 2) for i in range(max(2, ns))]
sig = hashlib.sha256(src.encode()).hexdigest()
print(json.dumps({
    'correct': True,
    'compile_ok': True,
    'source_sha256': sig,
    'native_signature': sig,
    'samples_us': samples,
    'median_us': lat,
    'cold_protocol': {
        'schema': 'kernel-agent-rsi-cold/v1',
        'timing_mode': 'warm',
        'samples': len(samples),
        'flush_bytes': 0,
        'pre_call_flushes': 0,
        'aggregation': 'median'
    },
    'environment_protocol': {
        'schema': 'kernel-agent-rsi-env/v1',
        'backend': 'noop',
        'before_percent': 0,
        'after_percent': 0
    }
}))
`
	if err := os.WriteFile(bridge, []byte(bridgeSrc), 0o755); err != nil {
		t.Fatal(err)
	}
	ar := &adapter.Runner{BridgeCmd: []string{"python3", bridge}}

	runOnce := func(outSub string) TuneReport {
		rep, rerr := RunAutotune(TuneConfig{
			Ctx:           ctx,
			TemplatePath:  tmpl,
			ControlPath:   ctrl,
			Cases:         []int{1},
			Space:         TuneSpace{Params: map[string][]string{"DELTA": {"1", "2"}}, Strategy: "grid"},
			Adapter:       ar,
			Verifier:      vc,
			MemoryStore:   mem,
			Store:         db,
			CampaignID:    "tune-camp",
			SkipT0:        true,
			TimingMode:    "warm",
			PairedProcs:   4,
			PairedSample:  4,
			DeviceIndices: []int{99434},
			OutputDir:     filepath.Join(tmp, outSub),
		})
		if rerr != nil {
			t.Fatalf("RunAutotune(%s): %v", outSub, rerr)
		}
		if len(rep.Warnings) > 0 {
			t.Fatalf("RunAutotune(%s) unexpected memory warnings: %v", outSub, rep.Warnings)
		}
		return rep
	}

	rep1 := runOnce("run1")
	rep2 := runOnce("run2")
	if rep1.BestEpisodeID == "" || rep2.BestEpisodeID == "" || rep1.BestEpisodeID == rep2.BestEpisodeID {
		t.Fatalf("expected distinct persisted episode IDs across two autotune runs, got %q and %q (rep1=%+v)", rep1.BestEpisodeID, rep2.BestEpisodeID, rep1)
	}
	ids, err := mem.KnownEpisodeIDs()
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 4 {
		t.Fatalf("expected all 4 episodes across both autotune runs to be stored and queryable, got %d (%v)", len(ids), ids)
	}
	for _, tr := range append(rep1.Trials, rep2.Trials...) {
		ep, ok, gerr := mem.GetEpisode(tr.EpisodeID)
		if gerr != nil || !ok {
			t.Fatalf("GetEpisode(%q) failed: ok=%v err=%v", tr.EpisodeID, ok, gerr)
		}
		if ep.Metadata[memory.MetaConfirmed] != "false" {
			t.Fatalf("autotune episode %s must record confirmed=false, got metadata=%v", ep.ID, ep.Metadata)
		}
	}
	jobs, err := db.ListSchedulerJobs(ctx, "tune-camp", 20)
	if err != nil || len(jobs) < 4 {
		t.Fatalf("expected >=4 persisted scheduler_jobs receipts for autotune runs, got %d err=%v", len(jobs), err)
	}
}

func TestAuditFlagsCampaignWithoutRealPreflight(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	const campID = "camp-no-real-probes"
	if err := db.CreateCampaign(ctx, store.Campaign{ID: campID, State: "active"}); err != nil {
		t.Fatal(err)
	}
	baseSHA := strings.Repeat("a", 64)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:       campID,
		BaselineSHA256:   baseSHA,
		HarnessVersionID: "hv1",
		StartedAt:        time.Now().UTC().Format(time.RFC3339Nano),
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{
		CampaignID: campID,
		SHA256:     baseSHA,
		Ext:        ".c",
		Role:       "baseline",
		Content:    "int k(int x) { return x; }\n",
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID:   campID,
		ParentID:     "root",
		ParentSHA256: baseSHA,
		Purpose:      "quick",
		DedupKey:     "dedup-no-real-probes-1",
		SourceSHA256: baseSHA,
		SourceExt:    ".c",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"PASS_SLOWER"}`,
	}); err != nil {
		t.Fatal(err)
	}

	sched, pre := scheduler.NewCampaignJobScheduler(db, scheduler.CampaignProbeOptions{
		CampaignID:  campID,
		DeviceIndex: 99435,
	})
	for range 3 {
		rec, serr := sched.Submit(ctx, scheduler.WorkItem{
			CampaignID: campID,
			Kind:       scheduler.ResourceGPU,
			Slot:       scheduler.SlotForDevice(99435),
			Preflight:  pre,
			Execute:    func(context.Context) error { return nil },
		})
		if serr != nil {
			t.Fatal(serr)
		}
		if rec.PreflightStatus != "none" {
			t.Fatalf("expected placeholder-only preflight receipt status=%q, got %q", "none", rec.PreflightStatus)
		}
	}

	svc := &CampaignService{Root: root}
	checkWarning := func(phase string) {
		rep, aerr := svc.Audit(ctx, campID)
		if aerr != nil {
			t.Fatalf("%s Audit: %v", phase, aerr)
		}
		if len(rep.Warnings) == 0 || !strings.Contains(strings.Join(rep.Warnings, "\n"), "preflight_status=none") {
			t.Fatalf("%s expected audit warning flagging preflight_status=none, got warnings=%v checks=%+v", phase, rep.Warnings, rep.Checks)
		}
	}
	checkWarning("before-gc")

	// GC must preserve the unguarded preflight warning across VacuumAndPruneTelemetry.
	if _, err := db.VacuumAndPruneTelemetry(ctx, 0, false); err != nil {
		t.Fatalf("VacuumAndPruneTelemetry: %v", err)
	}
	checkWarning("after-gc")
}

// An eviction list that cannot be read must not bring evicted cards back into the hints of an agent.
func TestCorruptEvictionListGivesNoHints(t *testing.T) {
	t.Parallel()
	rsiDir := filepath.Join(t.TempDir(), "rsi")
	path := store.RatchetEvictedPath(rsiDir)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	kbs, err := kb.Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	if cards, err := firstScreenKBIndex(kbs, "gfx1100", "soft_fp8_moe.cu", "", rsiDir, ""); err == nil || len(cards) != 0 {
		t.Fatalf("first-screen cards = %v, err = %v; want no cards and an error", cards, err)
	}
	if _, err := datarsi.NewActiveContextRequest(rsiDir, "c", "global", "gfx1100", "memory", "", nil, 1024); err == nil {
		t.Fatal("the active context must report an unreadable eviction list")
	}
}
