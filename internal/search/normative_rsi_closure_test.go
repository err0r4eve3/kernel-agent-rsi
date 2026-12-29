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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestCrossCampaignEpochRSISessionAutoAttributionStuckBreakerAndRules(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "karsi-root")
	devIdx := 2500 + int(lifecycleDevice.Add(1))

	harnessSh := filepath.Join(dir, "harness.sh")
	script := `#!/bin/sh
src="$2"
case "$1" in
compile)
  if grep -q BROKEN_COMPILE "$src"; then echo "compile error: undeclared identifier" >&2; exit 1; fi
  cp "$src" "$3" ;;
check) exit 0 ;;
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

	// Create a KB directory with one gfx1100 card so Micro-KB injection and kb_get attribution run end-to-end.
	kbDir := filepath.Join(dir, "kb")
	if err := os.MkdirAll(kbDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cardContent := `---
id: gfx1100-row-tile
title: RDNA3 Wave32 Single-Row Locality
category: kernel
arch: [gfx1100]
tags: [tiling, wave32, compile]
summary: Keep 1D single-row tiles on gfx1100 to preserve DRAM page locality.
---
Use 1D single-row tiles on gfx1100.
`
	if err := os.WriteFile(filepath.Join(kbDir, "gfx1100-row-tile.md"), []byte(cardContent), 0o644); err != nil {
		t.Fatal(err)
	}
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatalf("kb.Load: %v", err)
	}

	// Seed a promoted declarative VerifierRule in <root>/rsi/verifier_rules.json (AC2).
	rsiDir := store.RSIDir(root)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	rulesJSON := `[{"id":"ER-FORBID-CUSTOM-GLUE","description":"Block custom_bad_launcher call in candidate source","pattern":"\\bcustom_bad_launcher\\s*\\(","severity":"error"}]`
	if err := os.WriteFile(harness.VerifierRulesPath(rsiDir), []byte(rulesJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	basePath := filepath.Join(dir, "base.c")
	writeC := func(name string, lat int, comment string) string {
		p := filepath.Join(dir, name)
		src := fmt.Sprintf("static const int latency_us = %d;\nint k(int a) { %s return a + latency_us; }\n", lat, comment)
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	basePath = writeC("base.c", 100, "")

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)

	activeArch := "gfx1100"
	svc := &CampaignService{
		WorkerCmd: idleWorkerCmd,
		Root:      root,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				KBDir:       kbDir,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1},
					TimingMode:    "warm",
					PairedProcs:   4,
					PairedSamples: 4,
					DeviceIndices: []int{devIdx},
					ArchSpec:      &verify.ArchSpec{Name: activeArch},
				},
			}, []string{harnessSh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			cfg.KBStore = kbs
			return cfg, func() {}, nil
		},
	}

	// --- Campaign 1 (gfx1100) ---
	maxSub := int64(8)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "camp-1",
		Baseline:       basePath,
		MaxSubmissions: &maxSub,
	}); err != nil {
		t.Fatalf("Start(camp-1): %v", err)
	}

	// Verify AC2: verifier_rules.json was sealed into sealed_manifests and blocks violating kernel at T0 (0 GPU).
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	badSealed, serr := db.VerifySealedManifests(ctx, "camp-1", "/")
	if serr != nil || len(badSealed) != 0 {
		db.Close()
		t.Fatalf("VerifySealedManifests: bad=%v err=%v", badSealed, serr)
	}
	sealedRows, lerr := db.ListSealedManifests(ctx, "camp-1")
	if lerr != nil || len(sealedRows) == 0 {
		db.Close()
		t.Fatalf("expected non-empty sealed_manifests for camp-1, got %+v err=%v", sealedRows, lerr)
	}
	foundRulesSealed := false
	for _, row := range sealedRows {
		if strings.HasSuffix(row.RelPath, "verifier_rules.json") {
			foundRulesSealed = true
			break
		}
	}
	if !foundRulesSealed {
		db.Close()
		t.Fatalf("expected verifier_rules.json in sealed_manifests, got %+v", sealedRows)
	}
	// Seed a bullet in global scope for gfx1100 so Next recalls it into session attribution without explicit EvidenceRefs.
	_ = db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{
		{Action: "add", Scope: "global", Section: "tiling", Content: "On [gfx1100] tiling, vectorize row load."},
	})
	seededGlobal, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	db.Close()
	if len(seededGlobal) != 1 {
		t.Fatalf("expected 1 seeded global bullet, got %+v", seededGlobal)
	}
	seededBulletID := seededGlobal[0].ID

	zero := 0
	ruleBadPath := writeC("rule_bad.c", 40, "/* custom_bad_launcher(a); */ custom_bad_launcher(a);")
	rawRuleSub, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-1", Path: ruleBadPath, Parent: "root", Purpose: "quick", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit(rule_bad): %v", err)
	}
	if err := svc.Worker(ctx, "camp-1", "w-rule"); err != nil {
		t.Fatalf("Worker(rule_bad): %v", err)
	}
	rawRuleRes, err := svc.Result(ctx, tools.CampaignResultArgs{
		Campaign: "camp-1", Submission: rawRuleSub.(SubmissionReply).ID, WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	ruleRep := rawRuleRes.(SubmissionReply)
	if !strings.Contains(string(ruleRep.Result), "ER-FORBID-CUSTOM-GLUE") {
		t.Fatalf("expected T0 rejection by promoted ER-FORBID-CUSTOM-GLUE rule, got %s", ruleRep.Result)
	}
	// Also verify Micro-KB card was injected on failure!
	if !strings.Contains(strings.Join(ruleRep.ToolHints(), "\n"), "gfx1100-row-tile") {
		t.Fatalf("expected bottleneck Micro-KB hint for gfx1100-row-tile, got hints=%v", ruleRep.ToolHints())
	}

	// Verify AC3: StuckBreaker intercepts duplicate non-noisy quick submission AND ABAB oscillation at 0 extra quota.
	slowA := writeC("slow_a.c", 140, "/* variant A */")
	slowB := writeC("slow_b.c", 130, "/* variant B */")
	subA1, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-1", Path: slowA, Parent: "root", Purpose: "quick", Family: "tiling", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "camp-1", "w-a1"); err != nil {
		t.Fatal(err)
	}
	resA1, _ := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "camp-1", Submission: subA1.(SubmissionReply).ID, WaitSeconds: &zero})
	usedAfterA1 := resA1.(SubmissionReply).Budget.SubmissionsUsed

	// Back-to-back duplicate quick submission -> StuckBreaker must block at 0 extra quota!
	dupA, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-1", Path: slowA, Parent: "root", Purpose: "quick", Family: "tiling", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit(dupA): %v", err)
	}
	dupRep := dupA.(SubmissionReply)
	if !dupRep.StuckBroken || dupRep.Created == nil || *dupRep.Created || dupRep.Budget.SubmissionsUsed != usedAfterA1 {
		t.Fatalf("expected StuckBreaker zero-quota duplicate intercept, got %+v (used=%d want=%d)", dupRep, dupRep.Budget.SubmissionsUsed, usedAfterA1)
	}

	// Now create A -> B -> A -> B oscillation (we already have A; submit B, then A, then B).
	var usedBeforeOsc int64
	for i, p := range []string{slowB, slowA} {
		subStep, serr := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "camp-1", Path: p, Parent: "root", Purpose: "quick", Family: "tiling", WaitSeconds: &zero,
		})
		if serr != nil {
			t.Fatal(serr)
		}
		if werr := svc.Worker(ctx, "camp-1", fmt.Sprintf("w-osc-%d", i)); werr != nil {
			t.Fatal(werr)
		}
		stepRes, rerr := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "camp-1", Submission: subStep.(SubmissionReply).ID, WaitSeconds: &zero})
		if rerr != nil {
			t.Fatal(rerr)
		}
		usedBeforeOsc = stepRes.(SubmissionReply).Budget.SubmissionsUsed
	}
	oscB, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-1", Path: slowB, Parent: "root", Purpose: "quick", Family: "tiling", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	oscRep := oscB.(SubmissionReply)
	if !oscRep.StuckBroken || oscRep.Created == nil || *oscRep.Created || !strings.Contains(oscRep.NextStep, "stuck-loop:abab-oscillation") || oscRep.Budget.SubmissionsUsed != usedBeforeOsc {
		t.Fatalf("expected StuckBreaker zero-quota ABAB oscillation intercept (used=%d want=%d), got %+v", oscRep.Budget.SubmissionsUsed, usedBeforeOsc, oscRep)
	}

	// Verify AC1: Call Next + ObserveContextRead(kb_get), then submit winning score WITHOUT explicit EvidenceRefs!
	if _, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "camp-1"}); err != nil {
		t.Fatal(err)
	}
	svc.ObserveContextRead(ctx, "kb_get", json.RawMessage(`{"id":"gfx1100-row-tile"}`))

	winPath := writeC("win.c", 25, "/* fast single-row tile */")
	winSub, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-1", Path: winPath, Parent: "root", Purpose: "score",
		Family: "single_row_1d", Hypothesis: "4x faster single-row tile", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "camp-1", "w-win"); err != nil {
		t.Fatal(err)
	}
	winResRaw, err := svc.Result(ctx, tools.CampaignResultArgs{
		Campaign: "camp-1", Submission: winSub.(SubmissionReply).ID, WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	usedBeforeDupScore := winResRaw.(SubmissionReply).Budget.SubmissionsUsed

	// Verify AC3 on non-retryable score duplicate: must ALSO trigger StuckBroken=true + EscapeParentID at 0 extra quota!
	dupScoreRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-1", Path: winPath, Parent: "root", Purpose: "score",
		Family: "single_row_1d", Hypothesis: "repeat winning score unchanged", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit(dupScore): %v", err)
	}
	dupScore := dupScoreRaw.(SubmissionReply)
	if !dupScore.StuckBroken || dupScore.Created == nil || *dupScore.Created || dupScore.EscapeParentID == "" || dupScore.Budget.SubmissionsUsed != usedBeforeDupScore {
		t.Fatalf("expected StuckBreaker zero-quota score duplicate intercept (used=%d want=%d), got %+v", dupScore.Budget.SubmissionsUsed, usedBeforeDupScore, dupScore)
	}

	// Check implicit attribution updated seededBulletID helpful_count and ratchet_pool.json!
	db, _ = store.Open(filepath.Join(root, "campaigns.db"))
	globalAfterWin, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	db.Close()
	foundBumped := false
	for _, bl := range globalAfterWin {
		if bl.ID == seededBulletID && bl.HelpfulCount >= 1 {
			foundBumped = true
		}
	}
	if !foundBumped {
		t.Fatalf("expected implicit session attribution to bump helpful_count on %s, got %+v", seededBulletID, globalAfterWin)
	}
	poolRaw, err := os.ReadFile(filepath.Join(rsiDir, "ratchet_pool.json"))
	if err != nil {
		t.Fatalf("expected ratchet_pool.json written: %v", err)
	}
	var poolItems []rsi.RatchetItem
	if err := json.Unmarshal(poolRaw, &poolItems); err != nil || len(poolItems) == 0 {
		t.Fatalf("expected non-empty ratchet_pool.json, got %s err=%v", poolRaw, err)
	}

	// Finish camp-1 (triggers fresh-seed confirm + runCloseEpochRSI)!
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-1", WaitSeconds: &zero})
	if err := svc.Worker(ctx, "camp-1", "w-confirm"); err != nil {
		t.Fatalf("Worker(confirm): %v", err)
	}
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-1", WaitSeconds: &zero})
	if err != nil {
		t.Fatalf("Finish(camp-1): %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.State != "closed" || finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED closed report for camp-1, got %+v", finRep)
	}

	// --- Campaign 2 (same arch="gfx1100"): must automatically inherit camp-1's Epoch RSI knowledge! ---
	next2Raw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "camp-2",
		Baseline:       basePath,
		MaxSubmissions: &maxSub,
	})
	if err != nil {
		t.Fatalf("Start(camp-2): %v", err)
	}
	next2 := next2Raw.(CampaignNextView)
	if !strings.Contains(next2.PriorExperience, "single_row_1d") {
		t.Fatalf("expected camp-2 on gfx1100 to inherit camp-1 CONFIRMED single_row_1d lesson in PriorExperience, got:\n%s", next2.PriorExperience)
	}
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-2", Abandon: true})

	// --- Campaign 3 (different arch="sm_89"): must NOT leak gfx1100 experience! ---
	activeArch = "sm_89"
	next3Raw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "camp-3-sm89",
		Baseline:       basePath,
		MaxSubmissions: &maxSub,
	})
	if err != nil {
		t.Fatalf("Start(camp-3-sm89): %v", err)
	}
	next3 := next3Raw.(CampaignNextView)
	if strings.Contains(next3.PriorExperience, "gfx1100") || strings.Contains(next3.PriorExperience, "single_row_1d") {
		t.Fatalf("cross-arch leak: camp-3 on sm_89 received gfx1100/single_row_1d experience:\n%s", next3.PriorExperience)
	}
}
