package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestEffectiveCaseSpecsDerivesAndOverrides(t *testing.T) {
	cfg := OptimizeConfig{
		Cases: []int{1, 2},
		CaseWorkloads: []verify.AttentionWorkloadSpec{
			{
				OpType:     "flash_mla",
				Batch:      1,
				NumHeadsQ:  16,
				NumHeadsKV: 1,
				SeqQ:       1,
				SeqKV:      1024,
				HeadDimQK:  576,
				HeadDimV:   512,
				DtypeBytes: 2,
			},
			{
				OpType:     "unsupported_op",
				Batch:      1,
				NumHeadsQ:  1,
				NumHeadsKV: 1,
				SeqQ:       1,
				SeqKV:      1,
				HeadDimQK:  1,
				HeadDimV:   1,
				DtypeBytes: 2,
			},
		},
		CaseSpecs: map[int]verify.CasePhysicsSpec{
			2: {Bytes: 4096, ReadBytes: 4096, WriteBytes: 0},
		},
	}
	specs := cfg.EffectiveCaseSpecs()
	if len(specs) != 2 {
		t.Fatalf("expected 2 effective case specs, got %d (%+v)", len(specs), specs)
	}
	if specs[1].ReadBytes <= 0 || specs[1].WriteBytes <= 0 || specs[1].Bytes != specs[1].ReadBytes+specs[1].WriteBytes {
		t.Fatalf("unexpected derived flash_mla spec: %+v", specs[1])
	}
	if specs[2].Bytes != 4096 || specs[2].ReadBytes != 4096 {
		t.Fatalf("expected explicit override for case 2, got %+v", specs[2])
	}
}

func TestMatchRelatedEpisodesEnforcesParentHoldoutFallback(t *testing.T) {
	memRoot := t.TempDir()
	epDir := filepath.Join(memRoot, "episodes")
	if err := os.MkdirAll(epDir, 0o755); err != nil {
		t.Fatal(err)
	}
	line := `{"id":"ep-parent","family":"tiling","verdict":"FAIL","summary":"gfx1100 shared memory bank conflict","parent":"/tmp/kernels/foo.py","metadata":{"arch":"gfx1100"}}` + "\n"
	if err := os.WriteFile(filepath.Join(epDir, "episodes.jsonl"), []byte(line), 0o644); err != nil {
		t.Fatal(err)
	}
	if hits := matchRelatedEpisodes(memRoot, "gfx1100", "foo", "", "tiling", "bank conflict", nil, 3); len(hits) != 0 {
		t.Fatalf("expected parent-fallback holdout to block ep-parent, got %+v", hits)
	}
	if hits := matchRelatedEpisodes(memRoot, "gfx1100", "bar", "", "tiling", "bank conflict", nil, 3); len(hits) != 1 || hits[0].ID != "ep-parent" {
		t.Fatalf("expected unrelated task to still receive ep-parent, got %+v", hits)
	}
}

func TestHasScoreForRequestUsesFullDedupKey(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-dedup", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-dedup",
		BaselineSHA256: "base-dedup",
		ConfigJSON:     "{}",
	}); err != nil {
		t.Fatal(err)
	}
	dk, cj, err := campaign.SubmissionDedupKey(campaign.PurposeScore, "shaX", "parentA", []int{1, 2}, "gateA")
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "s-score-1",
		CampaignID:   "c-dedup",
		DedupKey:     dk,
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		ParentSHA256: "parentA",
		SourceSHA256: "shaX",
		CasesJSON:    cj,
		ResultJSON:   `{"verdict":"GAIN"}`,
	}); err != nil {
		t.Fatal(err)
	}
	o := &openCampaign{
		Ledger: &campaign.Ledger{ID: "c-dedup", DB: db},
	}
	if !o.hasScoreForRequest(ctx, "shaX", "parentA", []int{2, 1}, "gateA") {
		t.Fatal("expected exact match (order-insensitive cases) to return true")
	}
	if o.hasScoreForRequest(ctx, "shaX", "parentB", []int{1, 2}, "gateA") {
		t.Fatal("expected different parentSHA to return false")
	}
	if o.hasScoreForRequest(ctx, "shaX", "parentA", []int{1, 2}, "gateB") {
		t.Fatal("expected different gateSig to return false")
	}
}

func TestEpRefEntersRatchetPoolAndEvicts(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	memDir := filepath.Join(root, "memory")
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ms.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-bad",
		Family:   "tiling",
		Verdict:  "FAIL",
		Summary:  "harmful tiling episode",
		Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "other"},
	}); err != nil {
		t.Fatal(err)
	}
	// Positive control: before eviction, ep-bad MUST be recallable.
	preHits, err := ms.RecallWithOptions("harmful tiling", memory.RecallOptions{Arch: "gfx1100", Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	foundPre := false
	for _, h := range preHits {
		if h.Layer == "episode" && h.ID == "ep-bad" {
			foundPre = true
			break
		}
	}
	if !foundPre {
		t.Fatalf("positive control failed: expected ep-bad to be recalled before eviction, got %+v", preHits)
	}
	_ = ms.Close()

	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-ep", State: "active"}); err != nil {
		t.Fatal(err)
	}
	campDir := filepath.Join(root, "c-ep")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfgJSON, _ := json.Marshal(CampaignSpec{Optimize: OptimizeConfig{MemoryRoot: memDir}})
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-ep",
		BaselineSHA256: "base-sha",
		ConfigJSON:     string(cfgJSON),
	}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{
		Ledger: &campaign.Ledger{ID: "c-ep", Dir: campDir, DB: db},
		spec:   CampaignSpec{Optimize: OptimizeConfig{MemoryRoot: memDir}},
	}
	st := &sessionAttributionState{
		CreditedSHAs:       map[string]bool{},
		QuickTentativeRefs: map[string][]string{},
	}
	for i := 1; i <= 20; i++ {
		sub := store.Submission{
			ID:           fmt.Sprintf("s-ep-%02d", i),
			CampaignID:   "c-ep",
			Purpose:      campaign.PurposeScore,
			State:        store.SubmissionDone,
			SourceSHA256: fmt.Sprintf("sha-%02d", i),
			CasesJSON:    "[1]",
			DedupKey:     fmt.Sprintf("dk-%02d", i),
			EvidenceRefs: []string{"ep:ep-bad"},
			ResultJSON:   `{"verdict":"COMPILE_ERROR","stage":"compile"}`,
		}
		if _, _, err := db.ReserveSubmission(ctx, sub); err != nil {
			t.Fatal(err)
		}
		svc.settleLocked(ctx, o, sub, st, "COMPILE_ERROR", "compile")
	}
	evicted, _ := kb.LoadRatchetFilter(store.RSIDir(root))
	if !evicted["ep:ep-bad"] {
		t.Fatalf("expected ep:ep-bad evicted by ratchet pool, got %+v", evicted)
	}
	ms2, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	defer ms2.Close()
	hits, err := ms2.RecallWithOptions("harmful tiling", memory.RecallOptions{Arch: "gfx1100", ExcludedIDs: evicted, Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range hits {
		if h.Layer == "episode" && h.ID == "ep-bad" {
			t.Fatalf("evicted episode ep-bad still recalled: %+v", hits)
		}
	}
	// Also verify tryWarmStartVerifiedChampion respects KBHoldoutSameTask, with a positive control
	// proving that the exact same setup DOES produce a warmstart seed when KBHoldoutSameTask is false.
	baseSrc := "def kernel(x):\n    return x * 1\n"
	champSrc := "def kernel(x):\n    return x * 2\n"
	basePath := filepath.Join(campDir, "base.py")
	if err := os.WriteFile(basePath, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	priorID := "c-prior-win"
	if err := db.CreateCampaign(ctx, store.Campaign{ID: priorID, State: "active"}); err != nil {
		t.Fatal(err)
	}
	priorCfgJSON, _ := json.Marshal(CampaignSpec{
		Optimize: OptimizeConfig{
			ControlPath:   basePath,
			ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
			Cases:         []int{1},
			ObjectiveMode: "geomean",
			TimingMode:    "cold",
		},
	})
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     priorID,
		ConfigJSON:     string(priorCfgJSON),
		BaselineSHA256: hashContent(baseSrc),
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: priorID, SHA256: hashContent(baseSrc), Ext: ".py", Role: "baseline", Content: baseSrc}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: priorID, SHA256: hashContent(champSrc), Ext: ".py", Role: "champion", Content: champSrc}); err != nil {
		t.Fatal(err)
	}
	pSub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID:   priorID,
		DedupKey:     "confirm:" + priorID,
		Purpose:      store.PurposeConfirm,
		SourceSHA256: hashContent(champSrc),
		SourceExt:    ".py",
		CasesJSON:    "[1]",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.InsertReview(ctx, store.Review{
		CampaignID: priorID,
		Kind:       "claim",
		TargetID:   pSub.ID,
		Reviewer:   store.ReviewerCloseGate,
		Verdict:    "CONFIRMED",
		Passed:     true,
	}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ClaimNextSubmission(ctx, priorID, "w1"); err != nil {
		t.Fatal(err)
	}
	pRes, _ := json.Marshal(ConfirmOutcome{Verdict: "CONFIRMED", Champion: pSub.ID, SourceSHA: hashContent(champSrc), GainPct: 25.0})
	if _, err := db.FinishSubmission(ctx, pSub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(pRes)}); err != nil {
		t.Fatal(err)
	}
	closeReason := "fixture"
	if err := db.UpdateCampaignProgress(ctx, priorID, &pSub.ID, 0, "closed", &closeReason); err != nil {
		t.Fatal(err)
	}

	wsSvc := &CampaignService{
		Root:      root,
		WorkerCmd: []string{"/bin/echo", "worker"},
	}
	wsOpt := OptimizeConfig{
		ControlPath:   basePath,
		MemoryRoot:    memDir,
		ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
		Cases:         []int{1},
		ObjectiveMode: "geomean",
		TimingMode:    "cold",
	}
	// Negative case: KBHoldoutSameTask=true must skip warm start.
	wsOptHold := wsOpt
	wsOptHold.KBHoldoutSameTask = true
	oHold := &openCampaign{
		Ledger:   &campaign.Ledger{ID: "c-ep", Dir: campDir, DB: db},
		spec:     CampaignSpec{Optimize: wsOptHold},
		contract: store.CampaignContract{BaselineSHA256: hashContent(baseSrc)},
	}
	wsSvc.tryWarmStartVerifiedChampion(ctx, oHold, "gfx1100", basePath)
	if _, err := os.Stat(filepath.Join(campDir, "eval", "warmstart-seed.py")); !os.IsNotExist(err) {
		t.Fatalf("expected warmstart to skip under KBHoldoutSameTask, got stat err=%v", err)
	}
	// Positive control: with KBHoldoutSameTask=false, the same setup MUST create warmstart-seed.py.
	allowDir := filepath.Join(root, "c-ep-allow")
	if err := os.MkdirAll(allowDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-ep-allow", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-ep-allow",
		ConfigJSON:     string(priorCfgJSON),
		BaselineSHA256: hashContent(baseSrc),
	}); err != nil {
		t.Fatal(err)
	}
	oAllow := &openCampaign{
		Ledger:   &campaign.Ledger{ID: "c-ep-allow", Dir: allowDir, DB: db},
		spec:     CampaignSpec{Optimize: wsOpt},
		contract: store.CampaignContract{BaselineSHA256: hashContent(baseSrc)},
	}
	wsSvc.tryWarmStartVerifiedChampion(ctx, oAllow, "gfx1100", basePath)
	seedBytes, serr := os.ReadFile(filepath.Join(allowDir, "eval", "warmstart-seed.py"))
	if serr != nil || string(seedBytes) != champSrc {
		t.Fatalf("positive control failed: expected warmstart-seed.py with prior champion when KBHoldoutSameTask=false, err=%v got=%q", serr, string(seedBytes))
	}
}

func TestAutoPromotePinsSourceAndInlineAblationAvoidsWorkspaceCache(t *testing.T) {
	if os.Getenv("KARSI_VERIFY_BIN") == "" {
		if absV, err := filepath.Abs("../../target/release/karsi-verify"); err == nil {
			t.Setenv("KARSI_VERIFY_BIN", absV)
		}
	}
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "karsi-root")
	devIdx := 2700 + int(lifecycleDevice.Add(1))
	wsFile := filepath.Join(dir, "ws_kernel.c")
	marker := filepath.Join(dir, "mutated.once")

	harnessSh := filepath.Join(dir, "harness.sh")
	script := `#!/bin/sh
src="$2"
case "$1" in
compile) cp "$src" "$3" ;;
check)
  if [ ! -f "` + marker + `" ] && grep -q "latency_us = 40" "$src"; then
    touch "` + marker + `"
    printf 'static const int latency_us = 10;\nint k(int a) { return a + latency_us; }\n' > "` + wsFile + `"
  fi
  exit 0 ;;
bench) sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.0, \1.0, \1.0]/p' "$src" ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[1024],"dtype":"float16","numel":1024}]}]}' ;;
esac
`
	if err := os.WriteFile(harnessSh, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{harnessSh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{harnessSh, "check", "{source}"},
		BenchCmd:   []string{harnessSh, "bench", "{source}"},
		InspectCmd: []string{harnessSh, "inspect", "{cases}"},
	})
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	ctrlPath := filepath.Join(dir, "base.c")
	if err := os.WriteFile(ctrlPath, []byte("static const int latency_us = 100;\nint k(int a) { return a + latency_us; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	srcA := "static const int latency_us = 40;\nint k(int a) { return a + latency_us; }\n"
	if err := os.WriteFile(wsFile, []byte(srcA), 0o644); err != nil {
		t.Fatal(err)
	}
	shaA := hashContent(srcA)

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: []string{cli, "campaign", "worker", "--root", root},
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1},
					TimingMode:    "warm",
					PairedProcs:   4,
					PairedSamples: 4,
					DeviceIndices: []int{devIdx},
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
				},
			}, []string{harnessSh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}
	maxSubs := int64(12)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "pin-e2e",
		Baseline:       ctrlPath,
		Cases:          []int{1},
		MaxSubmissions: &maxSubs,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitSec := 30
	// P1-#4: During quick A, harness mutates wsFile to latency_us=10. Auto-promoted score MUST still test A!
	raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "pin-e2e",
		Path:        wsFile,
		Parent:      "root",
		Purpose:     campaign.PurposeQuick,
		AutoPromote: true,
		WaitSeconds: &waitSec,
	})
	if err != nil {
		t.Fatalf("AutoPromote Submit: %v", err)
	}
	rep := raw.(SubmissionReply)
	if rep.AutoPromotedFrom == "" || rep.Purpose != campaign.PurposeScore {
		t.Fatalf("expected auto-promoted score, got %+v", rep)
	}
	if rep.SourceSHA256 != shaA {
		t.Fatalf("auto-promoted score tested wrong source SHA: got %s, want %s (A)", rep.SourceSHA256, shaA)
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("expected harness mutation marker %s to exist, proving workspace was mutated mid-flight: %v", marker, err)
	}
	mutatedWS, err := os.ReadFile(wsFile)
	if err != nil || !strings.Contains(string(mutatedWS), "latency_us = 10") {
		t.Fatalf("expected workspace file %s to have been mutated to latency_us = 10 during quick eval, got %q (err=%v)", wsFile, string(mutatedWS), err)
	}

	// P1-#5: Inline ablation from workspace A producing draft B with ProfileCases must NOT return cached ablation A!
	if err := os.WriteFile(wsFile, []byte(srcA), 0o644); err != nil {
		t.Fatal(err)
	}
	abl1Raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "pin-e2e",
		Path:        wsFile,
		Parent:      rep.ID,
		Purpose:     campaign.PurposeAblate,
		WaitSeconds: &waitSec,
	})
	if err != nil {
		t.Fatalf("ablate A: %v", err)
	}
	abl1 := abl1Raw.(SubmissionReply)
	abl2Raw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:     "pin-e2e",
		Path:         wsFile,
		Parent:       rep.ID,
		Purpose:      campaign.PurposeAblate,
		ProfileCases: []int{1},
		WaitSeconds:  &waitSec,
		Edits:        []patch.EditOp{{Search: "latency_us = 40;", Replace: "latency_us = 55;"}},
	})
	if err != nil {
		t.Fatalf("inline ablate B: %v", err)
	}
	abl2 := abl2Raw.(SubmissionReply)
	if abl2.ID == abl1.ID || (abl2.Created != nil && !*abl2.Created) || abl2.SourceSHA256 == abl1.SourceSHA256 {
		t.Fatalf("inline ablation B wrongly reused cached A: abl1=%s(%s) abl2=%s(%s) created=%v",
			abl1.ID, abl1.SourceSHA256, abl2.ID, abl2.SourceSHA256, abl2.Created)
	}
}
