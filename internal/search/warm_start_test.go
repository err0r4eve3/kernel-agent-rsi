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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestFindBestPriorConfirmedChampionStrictIdentity(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	baseSrc := "def k(x):\n    return x * 2\n"
	otherBaseSrc := "def k(x):\n    return x * 3\n"
	champSrc := "def k(x):\n    return x << 1\n"

	var priorWeights map[int]float64
	seedCamp := func(id, state, arch, base, champ, closeVerdict string, gain float64) {
		if err := db.CreateCampaign(ctx, store.Campaign{ID: id, State: "active"}); err != nil {
			t.Fatal(err)
		}
		cfgJSON, _ := json.Marshal(CampaignSpec{
			Optimize: OptimizeConfig{
				ControlPath:   "/tmp/kernel.py",
				ArchSpec:      &verify.ArchSpec{Name: arch},
				Cases:         []int{1, 2},
				CaseWeights:   priorWeights,
				ObjectiveMode: "geomean",
				TimingMode:    "cold",
			},
		})
		if err := db.CreateCampaignContract(ctx, store.CampaignContract{
			CampaignID:     id,
			ConfigJSON:     string(cfgJSON),
			BaselineSHA256: hashContent(base),
		}); err != nil {
			t.Fatal(err)
		}
		if err := db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: id, SHA256: hashContent(base), Ext: ".py", Role: "baseline", Content: base}); err != nil {
			t.Fatal(err)
		}
		if err := db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: id, SHA256: hashContent(champ), Ext: ".py", Role: "champion", Content: champ}); err != nil {
			t.Fatal(err)
		}
		if closeVerdict != "" {
			if _, err := db.InsertReview(ctx, store.Review{
				CampaignID: id,
				Kind:       "claim",
				TargetID:   id + "-conf",
				Reviewer:   store.ReviewerCloseGate,
				Verdict:    closeVerdict,
				Passed:     closeVerdict == "CONFIRMED",
			}); err != nil {
				t.Fatal(err)
			}
		}
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			ID:           id + "-conf",
			CampaignID:   id,
			DedupKey:     "confirm:" + id,
			Purpose:      store.PurposeConfirm,
			SourceSHA256: hashContent(champ),
			SourceExt:    ".py",
			CasesJSON:    "[]",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, id, "w1"); err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			ResultJSON: mustJSON(ConfirmOutcome{Verdict: "CONFIRMED", Champion: id + "-conf", SourceSHA: hashContent(champ), GainPct: gain}),
		}); err != nil {
			t.Fatal(err)
		}
		if state != "active" {
			reason := "fixture"
			champID := id + "-conf"
			if err := db.UpdateCampaignProgress(ctx, id, &champID, 0, state, &reason); err != nil {
				t.Fatal(err)
			}
		}
	}

	// Unconfirmed campaign, wrong arch, and wrong baseline must all be skipped.
	seedCamp("unconf", "closed", "xcore1500", baseSrc, champSrc, "", 40.0)
	seedCamp("wrong-arch", "closed", "sm_89", baseSrc, champSrc, "CONFIRMED", 50.0)
	seedCamp("wrong-base", "closed", "xcore1500", otherBaseSrc, champSrc, "CONFIRMED", 60.0)
	seedCamp("valid-match", "closed", "xcore1500", baseSrc, champSrc, "CONFIRMED", 22.5)

	curOpt := OptimizeConfig{Cases: []int{1, 2}, ObjectiveMode: "geomean", TimingMode: "cold"}
	got := findBestPriorConfirmedChampion(ctx, db, "new-camp", "xcore1500", ".py", patch.CanonicalCodeHash(baseSrc), curOpt)
	if got == nil || got.campaignID != "valid-match" || got.gainPct != 22.5 {
		t.Fatalf("expected valid-match warm-start champion, got %+v", got)
	}
	if !strings.Contains(got.content, "<< 1") {
		t.Fatalf("unexpected warm-start source: %q", got.content)
	}
	// Empty arch, cross-arch, mismatched cases, and mismatched timing mode must all reject.
	if g := findBestPriorConfirmedChampion(ctx, db, "new-camp", "", ".py", patch.CanonicalCodeHash(baseSrc), curOpt); g != nil {
		t.Fatalf("expected empty arch to reject warm-start, got %+v", g)
	}
	if g := findBestPriorConfirmedChampion(ctx, db, "new-camp", "gfx1100", ".py", patch.CanonicalCodeHash(baseSrc), curOpt); g != nil {
		t.Fatalf("expected cross-arch to reject warm-start, got %+v", g)
	}
	diffCases := curOpt
	diffCases.Cases = []int{1, 3}
	if g := findBestPriorConfirmedChampion(ctx, db, "new-camp", "xcore1500", ".py", patch.CanonicalCodeHash(baseSrc), diffCases); g != nil {
		t.Fatalf("expected mismatched cases to reject warm-start, got %+v", g)
	}
	diffTiming := curOpt
	diffTiming.TimingMode = "warm"
	if g := findBestPriorConfirmedChampion(ctx, db, "new-camp", "xcore1500", ".py", patch.CanonicalCodeHash(baseSrc), diffTiming); g != nil {
		t.Fatalf("expected mismatched timing mode to reject warm-start, got %+v", g)
	}
	priorWeights = map[int]float64{1: 9, 2: 1}
	seedCamp("weighted", "closed", "xcore1500", baseSrc, champSrc, "CONFIRMED", 80)
	priorWeights = nil
	lookup := func(opt OptimizeConfig) string {
		got := findBestPriorConfirmedChampion(ctx, db, "new-camp", "xcore1500", ".py", patch.CanonicalCodeHash(baseSrc), opt)
		if got == nil {
			return ""
		}
		return got.campaignID
	}
	weighted := curOpt
	weighted.CaseWeights = map[int]float64{1: 9}
	if got := lookup(weighted); got != "weighted" {
		t.Fatalf("unit default weight: %q", got)
	}
	weighted.CaseWeights = map[int]float64{1: 1, 2: 9}
	if got := lookup(weighted); got != "" {
		t.Fatalf("reversed weights accepted %q", got)
	}
	weighted.Cases = []int{2, 1}
	weighted.CaseWeights = map[int]float64{1: 1, 2: 1, 3: 99}
	if got := lookup(weighted); got != "valid-match" {
		t.Fatalf("reordered equivalent objective: %q", got)
	}
	weighted.CaseFeatures = [][]float64{{1024}, {512}}
	if got := lookup(weighted); got != "" {
		t.Fatalf("different features accepted %q", got)
	}
	t.Run("inspected shapes", func(t *testing.T) {
		dir := filepath.Join(filepath.Dir(db.Path()), "new-camp")
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, "workloads.json")
		if err := os.WriteFile(path, []byte(`{"available":true,"cases":[{"case":1,"tensors":[{"shape":[512]}]}]}`), 0644); err != nil {
			t.Fatal(err)
		}
		if got := lookup(curOpt); got != "" {
			t.Fatalf("changed workload accepted %q", got)
		}
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
	})
	seedCamp("corrupt", "closed", "xcore1500", baseSrc, champSrc, "CONFIRMED", 90)
	if _, err := db.Raw().Exec("UPDATE campaign_sources SET content='unmeasured' WHERE campaign_id='corrupt' AND role='champion'"); err != nil {
		t.Fatal(err)
	}
	if got := lookup(curOpt); got != "valid-match" {
		t.Fatalf("corrupt mirror selected %q", got)
	}
	// Superseded confirm (confirm #1 CONFIRMED 99%, confirm #2 INCORRECT_ORACLE) must be ignored in favor of valid-match.
	seedCamp("superseded", "active", "xcore1500", baseSrc, champSrc, "CONFIRMED", 99.0)
	sub2, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "superseded-conf2",
		CampaignID:   "superseded",
		DedupKey:     "confirm:superseded:2",
		Purpose:      store.PurposeConfirm,
		SourceSHA256: hashContent(champSrc),
		SourceExt:    ".py",
		CasesJSON:    "[]",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ClaimNextSubmission(ctx, "superseded", "w1"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub2.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: mustJSON(ConfirmOutcome{Verdict: "INCORRECT_ORACLE", SourceSHA: hashContent(champSrc)}),
	}); err != nil {
		t.Fatal(err)
	}
	supChamp, supReason := "superseded-conf", "closed"
	if err := db.UpdateCampaignProgress(ctx, "superseded", &supChamp, 0, "closed", &supReason); err != nil {
		t.Fatal(err)
	}
	if g := findBestPriorConfirmedChampion(ctx, db, "new-camp", "xcore1500", ".py", patch.CanonicalCodeHash(baseSrc), curOpt); g == nil || g.campaignID != "valid-match" {
		t.Fatalf("expected superseded confirm campaign to be skipped in favor of valid-match, got %+v", g)
	}
}

func TestCampaignServiceWarmStartEndToEnd(t *testing.T) {
	if os.Getenv("KARSI_VERIFY_BIN") == "" {
		if absV, err := filepath.Abs("../../target/release/karsi-verify"); err == nil {
			t.Setenv("KARSI_VERIFY_BIN", absV)
		}
	}
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "karsi-root")
	devIdx := 2700 + int(lifecycleDevice.Add(1))

	harnessSh := filepath.Join(dir, "harness.sh")
	script := `#!/bin/sh
src="$2"
case "$1" in
compile) cp "$src" "$3" ;;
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

	ctrlA := filepath.Join(dir, "base_a.c")
	ctrlB := filepath.Join(dir, "base_b.c")
	ctrlC := filepath.Join(dir, "base_c.c")
	baseSrc := "static const int latency_us = 100;\nint k(int a) { return a + latency_us; }\n"
	diffBaseSrc := "static const int latency_us = 100;\nint k(int a) { return a * 2 + latency_us; }\n"
	fastSrc := "static const int latency_us = 60;\nint k(int a) { return a + latency_us; }\n"
	for _, item := range []struct {
		p, s string
	}{{ctrlA, baseSrc}, {ctrlB, baseSrc}, {ctrlC, diffBaseSrc}} {
		if err := os.WriteFile(item.p, []byte(item.s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	fastPath := filepath.Join(dir, "fast.c")
	if err := os.WriteFile(fastPath, []byte(fastSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)

	svc := &CampaignService{
		Root:           root,
		AllowSynthetic: true,
		WorkerCmd:      []string{cli, "campaign", "worker", "--root", root},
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

	maxSubs := int64(8)
	// Campaign A: start, submit winning candidate, finish (confirm + close gate).
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "ws-camp-a",
		Baseline:       ctrlA,
		MaxSubmissions: &maxSubs,
	}); err != nil {
		t.Fatalf("Start A: %v", err)
	}
	waitSec := 30
	subRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "ws-camp-a",
		Path:        fastPath,
		Parent:      "root",
		Purpose:     campaign.PurposeScore,
		Family:      "vec",
		Hypothesis:  "faster baseline",
		WaitSeconds: &waitSec,
	})
	if err != nil {
		t.Fatalf("Submit A: %v", err)
	}
	sr := subRaw.(SubmissionReply)
	if sr.State != store.SubmissionDone {
		t.Fatalf("expected A submit done, got state=%s reason=%s", sr.State, sr.Reason)
	}
	var scoreOut ScoreOutcome
	if err := json.Unmarshal(sr.Result, &scoreOut); err != nil {
		t.Fatalf("decode A score result: %v (%s)", err, sr.Result)
	}
	if !strings.HasPrefix(scoreOut.HypothesisCheck, "confirmed (") {
		t.Fatalf("expected non-empty confirmed hypothesis_check, got %q (result=%s)", scoreOut.HypothesisCheck, sr.Result)
	}
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{
		Campaign:    "ws-camp-a",
		WaitSeconds: &waitSec,
	})
	if err != nil {
		t.Fatalf("Finish A: %v", err)
	}
	_ = finRaw

	// Campaign B: same canonical baseline + arch -> automatically warm-started with confirmed champion.
	startBRaw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "ws-camp-b",
		Baseline:       ctrlB,
		MaxSubmissions: &maxSubs,
	})
	if err != nil {
		t.Fatalf("Start B: %v", err)
	}
	viewB := startBRaw.(CampaignNextView)
	if viewB.Champion == nil {
		t.Fatalf("expected Campaign B to be warm-started with Champion from A, got nil (next=%s)", viewB.NextStep)
	}
	if sp, ok := memory.SpeedupFromReductionPct(viewB.Champion.GainPct); !ok || sp <= 1.0 {
		t.Fatalf("expected warm-start champion speedup > 1.0, got gainPct=%v sp=%v ok=%v", viewB.Champion.GainPct, sp, ok)
	}

	// Campaign C: different canonical baseline -> must NOT warm-start from A.
	startCRaw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "ws-camp-c",
		Baseline:       ctrlC,
		MaxSubmissions: &maxSubs,
	})
	if err != nil {
		t.Fatalf("Start C: %v", err)
	}
	viewC := startCRaw.(CampaignNextView)
	if viewC.Champion != nil {
		t.Fatalf("expected Campaign C (different baseline) NOT to warm-start, got champion=%+v", viewC.Champion)
	}

	// Campaign D: tight GPU budget (<120s) -> must NOT warm-start.
	lowGPU := int64(30)
	startDRaw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "ws-camp-d",
		Baseline:       ctrlB,
		MaxSubmissions: &maxSubs,
		MaxGPUSeconds:  &lowGPU,
	})
	if err != nil {
		t.Fatalf("Start D: %v", err)
	}
	if viewD := startDRaw.(CampaignNextView); viewD.Champion != nil {
		t.Fatalf("expected Campaign D (low GPU budget) NOT to warm-start, got champion=%+v", viewD.Champion)
	}
}

func TestMAPElitesHoldWindowAndC600LoweringHint(t *testing.T) {
	// 1. MAP-Elites hold window keeps exploiting a freshly discovered champion while Visits <= 2.
	arch := NewArchive(StrategyMAPElites, 3, 2, 4)
	if !arch.Record(Candidate{ID: "root", Valid: true, SpeedupPct: 0, FeatureX: 0, FeatureY: 0, Island: 0}, "root") {
		t.Fatal("failed to record root")
	}
	if !arch.Record(Candidate{ID: "c-other", ParentID: "root", Valid: true, SpeedupPct: 20.0, FeatureX: 1, FeatureY: 0, Island: 1, Visits: 1}, "other") {
		t.Fatal("failed to record c-other")
	}
	if !arch.Record(Candidate{ID: "c-fresh", ParentID: "root", Valid: true, SpeedupPct: 25.0, FeatureX: 0, FeatureY: 1, Island: 0, Visits: 1}, "fresh") {
		t.Fatal("failed to record c-fresh")
	}
	picked := arch.SelectParent(1) // island 1 holds c-other, but fresh champion c-fresh has Visits <= 2
	if picked == nil || picked.ID != "c-fresh" {
		t.Fatalf("expected MAP-Elites hold window to select c-fresh, got %+v", picked)
	}
	// Once Visits > 2, island rotation resumes normally.
	arch.byID["c-fresh"].Visits = 3
	pickedAfter := arch.SelectParent(1)
	if pickedAfter == nil || pickedAfter.ID != "c-other" {
		t.Fatalf("expected MAP-Elites to rotate to c-other after Visits > 2, got %+v", pickedAfter)
	}

	// 2. C600 .py stagnation NextStep points to tilelang-and-cpp-lowering KB card.
	ctx := context.Background()
	tmp := t.TempDir()
	rootDir := filepath.Join(tmp, ".karsi")
	liveDir := harness.LiveHarnessDir(rootDir)
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "hint_policy.json"),
		[]byte(`{"max_failed_repairs":3,"micro_card_max_bytes":320,"synth_headroom_pct":1.5,"enable_stuck_breaker":true,"stagnation_pivot_turns":2}`),
		0o644); err != nil {
		t.Fatal(err)
	}
	basePath := filepath.Join(tmp, "kernel.py")
	if err := os.WriteFile(basePath, []byte("def run(x):\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sealPath := filepath.Join(tmp, "seal.py")
	if err := os.WriteFile(sealPath, []byte("# seal\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		Root:           rootDir,
		AllowSynthetic: true,
		FastWait:       -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{0, 1},
					ObjectiveMode: "geomean",
					ArchSpec:      &verify.ArchSpec{Name: "xcore1500"},
				},
			}, []string{sealPath}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{}
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c600-hint", Baseline: basePath}); err != nil {
		t.Fatal(err)
	}
	db, err := store.Open(filepath.Join(rootDir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	campDir := filepath.Join(rootDir, "c600-hint")
	c1Path := filepath.Join(tmp, "c1.py")
	c2Path := filepath.Join(tmp, "c2.py")
	_ = os.WriteFile(c1Path, []byte("def run(x):\n    return specialist_a(x)\n"), 0o644)
	_ = os.WriteFile(c2Path, []byte("def run(x):\n    return champion_b(x)\n"), 0o644)
	stArch := NewArchive(StrategyMAPElites, 3, 2, 4)
	rootC := &Candidate{ID: "root", SourcePath: basePath, Valid: true, CaseLatenciesUs: map[int]float64{0: 100, 1: 100}}
	c1 := &Candidate{ID: "c600-hint-s0001", ParentID: "root", SourcePath: c1Path, Family: "split", Valid: true, SpeedupPct: 15, CaseLatenciesUs: map[int]float64{0: 40, 1: 110}}
	c2 := &Candidate{ID: "c600-hint-s0002", ParentID: "root", SourcePath: c2Path, Family: "vec", Valid: true, SpeedupPct: 30, CaseLatenciesUs: map[int]float64{0: 80, 1: 60}}
	stArch.All = []*Candidate{rootC, c1, c2}
	stArch.byID["root"], stArch.byID[c1.ID], stArch.byID[c2.ID] = rootC, c1, c2
	if err := stArch.Save(filepath.Join(campDir, "state.json")); err != nil {
		t.Fatal(err)
	}
	seedDone := func(dedup, fam, src, res string) {
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: "c600-hint", DedupKey: dedup, Purpose: campaign.PurposeScore,
			ParentID: "root", SourceSHA256: hashContent(src), SourceExt: ".py", Family: fam,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, "c600-hint", "w1"); err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 100, ResultJSON: res}); err != nil {
			t.Fatal(err)
		}
	}
	seedDone("g1", "split", "a", `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":15}`)
	seedDone("g2", "vec", "b", `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":30}`)
	seedDone("r1", "vec", "c", `{"verdict":"REGRESSION_VS_PARENT","gain_vs_baseline_pct":10}`)
	seedDone("r2", "vec", "d", `{"verdict":"REGRESSION_VS_PARENT","gain_vs_baseline_pct":5}`)

	nRaw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "c600-hint"})
	if err != nil {
		t.Fatal(err)
	}
	nv := nRaw.(CampaignNextView)
	if !strings.Contains(nv.NextStep, "karsi::maca.c600.tilelang-and-cpp-lowering") {
		t.Fatalf("expected C600 .py stagnation NextStep to mention lowering KB card, got %q", nv.NextStep)
	}
}

func mustJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}
