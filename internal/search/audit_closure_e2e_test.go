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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestEndToEndCampaignLogicalChainsAreFullyAuditable(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	root := filepath.Join(tmp, ".karsi")
	work := filepath.Join(tmp, "work")
	if err := os.MkdirAll(work, 0o755); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// Seed shared verifier_rules.json so we can verify per-campaign snapshot isolation against cross-campaign mutation.
	rsiDir := store.RSIDir(root)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rsiDir, "verifier_rules.json"), []byte("[]\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	baseSrc := "void kernel(float * __restrict__ x, int n) {\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * 1.0f;\n    }\n}\n"
	basePath := filepath.Join(tmp, "baseline.c")
	if err := os.WriteFile(basePath, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	// Build a minimal real Python command adapter that runs fast deterministic checks & timings.
	adpScript := filepath.Join(tmp, "mini_py_adapter.py")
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
    src = Path(arg("--source")).read_text()
    Path(arg("--artifact")).write_text(src)
    sys.stderr.write("MTregisters=64, group_segment_fixed_size: 4096\n")
elif cmd in ("check", "check-multi"):
    src = Path(arg("--artifact")).read_text()
    if "BROKEN" in src:
        sys.stderr.write("check failed\n")
        sys.exit(1)
elif cmd == "bench":
    src = Path(arg("--artifact")).read_text()
    case_id = int(arg("--case", "1"))
    us = 100.0
    if "SYNTH_ROUTER" in src or "dispatch" in src or ("FAST_CASE1" in src and "FAST_CASE2" in src):
        us = 35.0
    elif "FAST_STEP2" in src:
        us = 40.0
    elif "FAST_CASE1" in src:
        us = 42.0 if case_id == 1 else 95.0
    elif "FAST_CASE2" in src:
        us = 95.0 if case_id == 1 else 42.0
    elif "FAST_STEP1" in src:
        us = 70.0
    print(json.dumps({"samples_us": [us, us+0.1, us+0.2, us+0.1], "gpu_event_us": us+0.1, "n_regs": 64, "n_spills": 0, "shared_bytes": 4096}))
elif cmd == "bench-multi":
    src = Path(arg("--artifact")).read_text()
    cases = [int(c) for c in arg("--cases", "1,2").split(",") if c]
    samples = max(4, int(arg("--samples", "4")))
    out = {}
    for c in cases:
        us = 100.0
        if "SYNTH_ROUTER" in src or "dispatch" in src or ("FAST_CASE1" in src and "FAST_CASE2" in src):
            us = 35.0
        elif "FAST_STEP2" in src:
            us = 40.0
        elif "FAST_CASE1" in src:
            us = 42.0 if c == 1 else 95.0
        elif "FAST_CASE2" in src:
            us = 95.0 if c == 1 else 42.0
        elif "FAST_STEP1" in src:
            us = 70.0
        s_arr = [us + 0.1 * (i % 3) for i in range(samples)]
        out[str(c)] = {"samples_us": s_arr, "gpu_event_us": us + 0.1, "n_regs": 64, "n_spills": 0, "shared_bytes": 4096}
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

	var svc *CampaignService
	svc = &CampaignService{
		Root: root,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   basePath,
					Cases:         []int{1, 2},
					TimingMode:    "warm",
					FlushBytes:    1024,
					PairedProcs:   4,
					PairedSamples: 4,
					AdaptiveT2:    false,
					ObjectiveMode: "geomean",
					ArchSpec:      &verify.ArchSpec{Name: "xcore1500"},
					MemoryRoot:    store.MemoryDir(root),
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
			var ms *memory.Store
			if cfg.MemoryRoot != "" && !store.IsDisabledPath(cfg.MemoryRoot) {
				var merr error
				ms, merr = memory.Open(cfg.MemoryRoot, v)
				if merr != nil {
					v.Close()
					return cfg, nil, merr
				}
				cfg.MemoryStore = ms
			}
			return cfg, func() {
				if ms != nil {
					_ = ms.Close()
				}
				v.Close()
			}, nil
		},
	}

	// Build a fast in-process worker runner by pumping all queued submissions synchronously via svc.Worker.
	runPendingWorker := func(campID string) {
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
				t.Fatalf("Worker(%s): %v", campID, werr)
			}
		}
	}
	svc.WorkerCmd = idleWorkerCmd

	// Case A: 0-submission campaign must close as "empty_no_submissions" (NOT "finished") and pass Audit.
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "empty-camp", AdapterSpec: specPath}); err != nil {
		t.Fatalf("Start empty-camp: %v", err)
	}
	if _, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "empty-camp"}); err != nil {
		t.Fatalf("Finish empty-camp: %v", err)
	}
	emptyAudit, err := svc.Audit(ctx, "empty-camp")
	if err != nil || !emptyAudit.Passed {
		t.Fatalf("expected empty-camp Audit to pass with empty_no_submissions, got rep=%+v err=%v", emptyAudit, err)
	}

	// Case B: Full multi-step campaign (Start -> mutate shared verifier_rules.json -> quick -> restore_parent -> score step1 -> score step2 -> finish confirm -> Audit).
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "full-chain", AdapterSpec: specPath}); err != nil {
		t.Fatalf("Start full-chain: %v", err)
	}
	// Simulate a sibling campaign closing and overwriting global <root>/rsi/verifier_rules.json!
	if err := os.WriteFile(filepath.Join(rsiDir, "verifier_rules.json"), []byte("[{\"id\":\"new-rule\"}]\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	candFile := filepath.Join(work, "cand.c")
	waitZero := 0

	// Step 0: Quick screen first (quick -> restore_parent -> score -> ablate -> sweep(synthesize) -> finish(confirm)).
	quickSrc := "void kernel(float * __restrict__ x, int n) {\n    // FAST_STEP1\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * 1.0f;\n    }\n}\n"
	if err := os.WriteFile(candFile, []byte(quickSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "full-chain", Path: candFile, Parent: "root", Purpose: campaign.PurposeQuick,
		Family: "quick_probe", Hypothesis: "quick screen smoke", WaitSeconds: &waitZero,
	}); err != nil {
		t.Fatalf("Submit quick (should survive global verifier_rules mutation!): %v", err)
	}
	runPendingWorker("full-chain")
	if _, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "full-chain", Submission: "full-chain-s0001", WaitSeconds: &waitZero}); err != nil {
		t.Fatalf("Result quick s0001: %v", err)
	}

	// Restore workspace back to root before submitting scored specialist 1.
	if err := os.WriteFile(candFile, []byte("/* dirty scratch */\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.RestoreParent(ctx, tools.CampaignRestoreArgs{Campaign: "full-chain", Path: candFile, Parent: "root"}); err != nil {
		t.Fatalf("RestoreParent root: %v", err)
	}

	// Step 1: Submit specialist 1 (FAST_CASE1: root -> s0002).
	step1Src := "void kernel(float * __restrict__ x, int n) {\n    // FAST_CASE1\n    #pragma unroll 4\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * 1.0f;\n    }\n}\n"
	if err := os.WriteFile(candFile, []byte(step1Src), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "full-chain", Path: candFile, Parent: "root", Purpose: campaign.PurposeScore,
		Family: "vec_load", Hypothesis: "case1 specialist", EvidenceRefs: []string{"kb:karsi::maca.c600.softfp8.raw-lds-consumer-dequant-trap"},
		WaitSeconds: &waitZero,
	}); err != nil {
		t.Fatalf("Submit step1: %v", err)
	}
	runPendingWorker("full-chain")
	res1Raw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "full-chain", Submission: "full-chain-s0002", WaitSeconds: &waitZero})
	if err != nil {
		t.Fatalf("Result s0002: %v", err)
	}
	if rep1 := res1Raw.(SubmissionReply); rep1.State != store.SubmissionDone {
		b, _ := json.MarshalIndent(rep1, "", "  ")
		t.Fatalf("expected s0002 to finish done, got:\n%s", b)
	}

	// Restore workspace to best (s0002) and verify workspace_events logging.
	if err := os.WriteFile(candFile, []byte("/* dirty scratch 2 */\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.RestoreParent(ctx, tools.CampaignRestoreArgs{Campaign: "full-chain", Path: candFile, Parent: "best"}); err != nil {
		t.Fatalf("RestoreParent best: %v", err)
	}

	// Step 2: Build complementary specialist 2 on s0002 (s0002 -> s0003, depth=2!).
	step2Src := "void kernel(float * __restrict__ x, int n) {\n    // FAST_CASE2\n    #pragma unroll 8\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * 1.0f + 0.0f;\n    }\n}\n"
	if err := os.WriteFile(candFile, []byte(step2Src), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "full-chain", Path: candFile, Parent: "full-chain-s0002", Purpose: campaign.PurposeScore,
		Family: "lds_swizzle", Hypothesis: "case2 specialist on s0002", WaitSeconds: &waitZero,
	}); err != nil {
		t.Fatalf("Submit step2: %v", err)
	}
	runPendingWorker("full-chain")
	if _, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "full-chain", Submission: "full-chain-s0003", WaitSeconds: &waitZero}); err != nil {
		t.Fatalf("Result s0003: %v", err)
	}

	// Step 3: Run an ablation submission on s0002 (s0002 -> s0004).
	ablateSrc := "void kernel(float * __restrict__ x, int n) {\n    // FAST_STEP2\n    for (int i = 0; i < n; ++i) {\n        x[i] = x[i] * 1.0f;\n    }\n}\n"
	if err := os.WriteFile(candFile, []byte(ablateSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "full-chain", Path: candFile, Parent: "full-chain-s0002", Purpose: campaign.PurposeAblate,
		Family: "ablate_stage", Hypothesis: "upper bound ablation", WaitSeconds: &waitZero,
	}); err != nil {
		t.Fatalf("Submit ablate: %v", err)
	}
	runPendingWorker("full-chain")
	if _, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "full-chain", Submission: "full-chain-s0004", WaitSeconds: &waitZero}); err != nil {
		t.Fatalf("Result ablate s0004: %v", err)
	}

	// Step 4: Sweep(mode="synthesize") combines complementary specialists (s0002 + s0003) with multi-parent ConstituentParents!
	sweepWait := 30
	sweepRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "full-chain", Mode: "synthesize", WaitSeconds: &sweepWait,
	})
	if err != nil {
		t.Fatalf("Sweep synthesize: %v", err)
	}
	runPendingWorker("full-chain")
	_ = sweepRaw

	// Seed a Codex session log with cached_input_tokens + prompt_tokens_details to verify single-truth token parity in Audit.
	sessDir := filepath.Join(root, "full-chain", "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	_ = os.WriteFile(filepath.Join(sessDir, "001.log"),
		[]byte(`{"type":"turn.completed","usage":{"input_tokens":5000,"cached_input_tokens":4000,"output_tokens":200}}`+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(sessDir, "sessions.jsonl"),
		[]byte(`{"session":1,"agent":"codex","status":"completed","submissions":4,"log":"001.log"}`+"\n"), 0o644)

	// Finish -> queues pre-finish auto-synth / confirm -> pump workers -> Finish closes campaign.
	var finRep CampaignReport
	for attempt := 0; attempt < 5; attempt++ {
		finRaw, ferr := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "full-chain", WaitSeconds: &waitZero})
		if ferr != nil {
			t.Fatalf("Finish attempt %d: %v", attempt, ferr)
		}
		finRep = finRaw.(CampaignReport)
		if finRep.State == "closed" {
			break
		}
		runPendingWorker("full-chain")
	}
	if finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED champion, got %+v", finRep)
	}

	// Run full 10-chain Audit!
	auditRep, err := svc.Audit(ctx, "full-chain")
	if err != nil {
		t.Fatalf("Audit: %v", err)
	}
	if !auditRep.Passed {
		b, _ := json.MarshalIndent(auditRep, "", "  ")
		t.Fatalf("expected full-chain Audit to pass all 10 checks, got:\n%s", b)
	}

	// The verdict must not depend on what other campaigns wrote, nor on a gc run.
	auditAfter := func(what string, change func(db *store.DB)) CampaignAuditReport {
		t.Helper()
		db, err := store.Open(filepath.Join(root, "campaigns.db"))
		if err != nil {
			t.Fatal(err)
		}
		change(db)
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		rep, err := svc.Audit(ctx, "full-chain")
		if err != nil {
			t.Fatalf("Audit after %s: %v", what, err)
		}
		return rep
	}
	exec := func(db *store.DB, query string) {
		t.Helper()
		if _, err := db.Raw().ExecContext(ctx, query); err != nil {
			t.Fatalf("%s: %v", query, err)
		}
	}
	if rep := auditAfter("600 probes of another campaign", func(db *store.DB) {
		exec(db, `WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 600)
			INSERT INTO probe_events (campaign_id, probe_id, kind, status, created_at) SELECT 'neighbour', 'host', 'host', 'pass', '2026-01-01T00:00:00Z' FROM n`)
	}); !rep.Passed {
		t.Fatalf("probes of another campaign changed the verdict: %+v", rep.Checks)
	}
	if rep := auditAfter("gc", func(db *store.DB) {
		gc, err := db.VacuumAndPruneTelemetry(ctx, 0, false)
		if err != nil || gc.DeletedProbeEvents < 599 || gc.DeletedSchedulerJobs == 0 {
			t.Fatalf("gc removed too little: %+v err=%v", gc, err)
		}
	}); !rep.Passed {
		t.Fatalf("gc changed the verdict: %+v", rep.Checks)
	}

	// Verify single-DB offline export resilience + multi-parent ConstituentParents + CloseTargetMet review + Dream gate execution.
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	mirrored, err := db.ListCampaignSources(ctx, "full-chain")
	allSubs, _ := db.ListSubmissions(ctx, "full-chain", "")
	revs, _ := db.ListReviews(ctx, "full-chain")
	_ = db.Close()
	if err != nil || len(mirrored) < 4 {
		t.Fatalf("expected >=4 mirrored sources in SQLite campaign_sources, got %d (err=%v)", len(mirrored), err)
	}
	hasMultiParent := false
	for _, sub := range allSubs {
		if len(sub.ConstituentParents) >= 2 {
			hasMultiParent = true
		}
	}
	if !hasMultiParent {
		t.Fatalf("expected sweep(synthesize) submission to record >=2 ConstituentParents in ledger, subs=%+v", allSubs)
	}
	if len(revs) < 2 {
		t.Fatalf("expected stop + claim reviews on CONFIRMED close, got %+v", revs)
	}
	// Verify Dream -> RunGate -> Apply actually executed on CONFIRMED close and left no un-gated staging directory:
	// either gates/<run>.json was recorded or notes/ was promoted.
	memRoot := store.MemoryDir(root)
	stagingRoot := filepath.Join(memRoot, "staging")
	gatesRoot := filepath.Join(memRoot, "gates")
	notesRoot := filepath.Join(memRoot, "notes")
	gateReports := 0
	if gents, gerr := os.ReadDir(gatesRoot); gerr == nil {
		for _, ge := range gents {
			if !ge.IsDir() && strings.HasSuffix(ge.Name(), ".json") {
				gateReports++
			}
		}
	} else if !os.IsNotExist(gerr) {
		t.Fatalf("failed to read Dream gates dir %s: %v", gatesRoot, gerr)
	}
	if ents, serr := os.ReadDir(stagingRoot); serr == nil {
		for _, ent := range ents {
			if !ent.IsDir() {
				continue
			}
			_, perRunGateErr := os.Stat(filepath.Join(gatesRoot, ent.Name()+".json"))
			_, inStagingGateErr := os.Stat(filepath.Join(stagingRoot, ent.Name(), "gate_report.json"))
			if perRunGateErr != nil && inStagingGateErr != nil {
				t.Fatalf("Dream staged %s without running RunGate (missing gate report in gates/ or staging/)", ent.Name())
			}
			gateReports++
		}
	} else if !os.IsNotExist(serr) {
		t.Fatalf("failed to read Dream staging dir %s: %v", stagingRoot, serr)
	}
	promotedNotes := 0
	if nents, nerr := os.ReadDir(notesRoot); nerr == nil {
		for _, ne := range nents {
			if !ne.IsDir() && strings.HasSuffix(ne.Name(), ".md") {
				promotedNotes++
			}
		}
	} else if !os.IsNotExist(nerr) {
		t.Fatalf("failed to read Dream notes dir %s: %v", notesRoot, nerr)
	}
	if gateReports == 0 && promotedNotes == 0 {
		t.Fatalf("expected Dream -> RunGate -> Apply to produce a gate report in %s or promoted notes in %s, got neither", gatesRoot, notesRoot)
	}

	// Negative test 1: Tamper with sealed report.json on disk -> Audit MUST detect tampering and fail!
	repFile := filepath.Join(root, "full-chain", "report.json")
	if err := os.WriteFile(repFile, []byte(`{"tampered":true}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tamperedAudit, err := svc.Audit(ctx, "full-chain")
	if err != nil {
		t.Fatalf("Audit after tamper: %v", err)
	}
	if tamperedAudit.Passed {
		t.Fatalf("expected Audit to FAIL after tampering sealed report.json, got %+v", tamperedAudit)
	}
	foundSealFail := false
	for _, chk := range tamperedAudit.Checks {
		if chk.Name == "sealed_manifests" && !chk.Passed && strings.Contains(chk.Detail, "tampered=1") {
			foundSealFail = true
		}
	}
	if !foundSealFail {
		t.Fatalf("expected sealed_manifests check to report tampered=1, got %+v", tamperedAudit.Checks)
	}
	// Negative test 2: Broken lineage / unverifiable source SHA in ledger -> Audit MUST fail submission_lineage_and_sources!
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "broken-camp", AdapterSpec: specPath}); err != nil {
		t.Fatalf("Start broken-camp: %v", err)
	}
	db2, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = db2.ReserveSubmission(ctx, store.Submission{
		CampaignID:   "broken-camp",
		DedupKey:     "broken-lineage-negative-test",
		Purpose:      campaign.PurposeScore,
		ParentID:     "ghost-parent",
		ParentSHA256: "deadbeef0000",
		SourceSHA256: "cafebabe0000",
		SourceExt:    ".c",
	})
	_ = db2.Close()
	if err != nil {
		t.Fatal(err)
	}
	brokenLineageAudit, err := svc.Audit(ctx, "broken-camp")
	if err != nil {
		t.Fatalf("Audit after lineage break: %v", err)
	}
	if brokenLineageAudit.Passed {
		t.Fatalf("expected Audit to FAIL on broken parent_sha256/source_sha256 lineage, got %+v", brokenLineageAudit)
	}
	foundLineageFail := false
	for _, chk := range brokenLineageAudit.Checks {
		if chk.Name == "source_lineage_dag" && !chk.Passed {
			foundLineageFail = true
		}
	}
	if !foundLineageFail {
		t.Fatalf("expected source_lineage_dag check to fail, got %+v", brokenLineageAudit.Checks)
	}

	// Negative test 3: receipts that are really missing, or that cannot be read, still fail the audit.
	receipts := func(rep CampaignAuditReport) AuditCheck {
		for _, chk := range rep.Checks {
			if chk.Name == "scheduler_and_probes" {
				return chk
			}
		}
		return AuditCheck{Passed: true, Detail: "check is missing"}
	}
	if chk := receipts(auditAfter("losing its probes", func(db *store.DB) {
		exec(db, `DELETE FROM probe_events WHERE campaign_id = 'full-chain'`)
	})); chk.Passed || !strings.Contains(chk.Detail, "probe_events=0") {
		t.Fatalf("missing probe receipts passed the audit: %+v", chk)
	}
	db3, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db3.Close()
	exec(db3, `ALTER TABLE probe_events RENAME TO probe_events_lost`)
	unreadable, err := svc.Audit(ctx, "full-chain")
	if err != nil {
		t.Fatal(err)
	}
	if chk := receipts(unreadable); chk.Passed || !strings.Contains(chk.Detail, "cannot read the ledger") {
		t.Fatalf("an unreadable table passed the audit: %+v", chk)
	}
}
