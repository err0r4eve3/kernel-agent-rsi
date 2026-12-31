package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// TestSingleReadSnapshotAndStoreIsolation enforces the incomplete-identity class invariant:
// (1) SubmissionDedupKey varies with every deciding input (purpose, source, parent, cases, gate);
// (2) campaign.Submit with pre-read SourceBytes hashes and persists the exact snapshot even if the
//
//	workspace file is concurrently overwritten before submission completes;
//
// (3) AssembleActiveContext built via datarsi.NewActiveContextRequest filters all four channels
//
//	(pairs, edges, bullets, experiences) under both HoldoutTask and ratchet_pool.json exclusions,
//	while passing through unfiltered when HoldoutTask is empty and no exclusions exist.
func TestSingleReadSnapshotAndStoreIsolation(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// 1. Dedup key sensitivity across every deciding dimension.
	baseKey, _, err := campaign.SubmissionDedupKey("score", "srcA", "parentA", []int{2, 1}, "gate-v1")
	if err != nil {
		t.Fatal(err)
	}
	reorderedKey, _, err := campaign.SubmissionDedupKey("score", "srcA", "parentA", []int{1, 2}, "gate-v1")
	if err != nil {
		t.Fatal(err)
	}
	if baseKey != reorderedKey {
		t.Fatalf("expected case-order invariance: %s != %s", baseKey, reorderedKey)
	}
	for name, args := range map[string]struct {
		purpose, src, parent, gate string
		cases                      []int
	}{
		"purpose": {"quick", "srcA", "parentA", "gate-v1", []int{1, 2}},
		"source":  {"score", "srcB", "parentA", "gate-v1", []int{1, 2}},
		"parent":  {"score", "srcA", "parentB", "gate-v1", []int{1, 2}},
		"cases":   {"score", "srcA", "parentA", "gate-v1", []int{1, 3}},
		"gate":    {"score", "srcA", "parentA", "gate-v2", []int{1, 2}},
	} {
		k, _, kerr := campaign.SubmissionDedupKey(args.purpose, args.src, args.parent, args.cases, args.gate)
		if kerr != nil {
			t.Fatalf("%s: %v", name, kerr)
		}
		if k == baseKey {
			t.Fatalf("dedup key ignored %s change", name)
		}
	}

	// 2. Single-read SourceBytes snapshot immunity to concurrent file rewrite.
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	basePath := filepath.Join(dir, "base.c")
	wsPath := filepath.Join(dir, "ws.c")
	if err := os.WriteFile(basePath, []byte("int k(void) { return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	snapBytes := []byte("int k(void) { return 42; }\n")
	if err := os.WriteFile(wsPath, []byte("int k(void) { return 999; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	led, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID:           "snap-camp",
		Dir:          filepath.Join(dir, "snap-camp"),
		BaselinePath: basePath,
		ConfigJSON:   `{"optimize":{"cases":[1],"control_path":"` + basePath + `"}}`,
		SealFiles:    []string{basePath},
	})
	if err != nil {
		t.Fatal(err)
	}
	led.WorkerCmd = []string{"true"}
	sub, _, err := led.Submit(ctx, campaign.SubmitRequest{
		Path:        wsPath,
		SourceBytes: snapBytes,
		SourceExt:   ".c",
		Purpose:     campaign.PurposeQuick,
		ParentID:    "root",
		Cases:       []int{1},
	})
	if err != nil {
		t.Fatalf("led.Submit: %v", err)
	}
	wantSHA := hashContent(string(snapBytes))
	if sub.SourceSHA256 != wantSHA {
		t.Fatalf("Submit read mutated disk file: got sha %s, want snapshot sha %s", sub.SourceSHA256, wantSHA)
	}

	// 3. Three-layer isolation (pairs, edges, bullets, experiences) via datarsi.NewActiveContextRequest.
	rootDir := filepath.Join(dir, "rsi-root")
	rsiDir := store.RSIDir(rootDir)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	holdCfg := `{"optimize":{"control_path":"/tmp/workloads/flash_attn.cu"}}`
	otherCfg := `{"optimize":{"control_path":"/tmp/workloads/gemm_fp16.cu"}}`
	for _, camp := range []struct {
		id, cfg, title string
	}{
		{"camp-same-task", holdCfg, "same-task tiling"},
		{"camp-other-task", otherCfg, "other-task tiling"},
	} {
		if err := db.CreateCampaign(ctx, store.Campaign{ID: camp.id, State: "active"}); err != nil {
			t.Fatal(err)
		}
		if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: camp.id, ConfigJSON: camp.cfg, BaselineSHA256: "b"}); err != nil {
			t.Fatal(err)
		}
		winSub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: camp.id, DedupKey: "dk-win-" + camp.id, Purpose: campaign.PurposeScore, ParentID: "root", SourceSHA256: "sha-" + camp.id, SourceExt: ".cu", Family: "tiling",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, winSub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true}`,
		}); err != nil {
			t.Fatal(err)
		}
		confSub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: camp.id, DedupKey: "dk-conf-" + camp.id, Purpose: store.PurposeConfirm, ParentID: winSub.ID, SourceSHA256: "sha-" + camp.id, SourceExt: ".cu",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, confSub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, ResultJSON: `{"verdict":"CONFIRMED","champion":"` + winSub.ID + `"}`,
		}); err != nil {
			t.Fatal(err)
		}
		reason := "done"
		if err := db.UpdateCampaignProgress(ctx, camp.id, &winSub.ID, 0, "closed", &reason); err != nil {
			t.Fatal(err)
		}
		if _, err := db.InsertReview(ctx, store.Review{
			CampaignID: camp.id, Kind: "claim", TargetID: winSub.ID, Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true, FindingsJSON: "[]",
		}); err != nil {
			t.Fatal(err)
		}
		pr, err := db.PromoteGain(ctx, store.GainPromotion{
			CampaignID: camp.id,
			EvidenceID: winSub.ID,
			Strategy:   "tiling",
			Pair: store.SlowFastPair{
				CampaignID:        camp.id,
				BottleneckTag:     "memory",
				Family:            "tiling",
				ArchTag:           "sm_89",
				BeforeSlice:       "slow_" + camp.id,
				AfterSlice:        "fast_" + camp.id,
				SOLDelta:          0.12,
				SpeedupPct:        15.0,
				Verified:          true,
				MonotoneAllShapes: true,
			},
			Bullets: []store.PlaybookDelta{
				{Action: "add", Scope: "sm_89", Section: "wins", Content: "bullet_" + camp.id + " sm_89 memory tiling", CampaignID: camp.id},
			},
		})
		if err != nil || !pr.Promoted {
			t.Fatalf("PromoteGain %s: pr=%+v err=%v", camp.id, pr, err)
		}
		if _, err := db.AddExperienceEdge(ctx, store.ExperienceEdge{
			CampaignID:     camp.id,
			BottleneckTag:  "memory",
			Strategy:       "edge_" + camp.id,
			Outcome:        "loss",
			FailClass:      "compile",
			EvidenceNodeID: "n-" + camp.id,
		}); err != nil {
			t.Fatalf("AddExperienceEdge %s: %v", camp.id, err)
		}
		if err := db.PutExperience(ctx, store.ExperienceEntry{
			ID:      "exp-" + camp.id,
			TaskID:  camp.id,
			Title:   camp.title,
			Summary: "sm_89 memory tiling " + camp.id,
			Tags:    "sm_89 memory tiling",
		}); err != nil {
			t.Fatal(err)
		}
	}

	// Non-holdout mode passes through both campaigns across pairs, edges, bullets, and experience.
	unfilteredReq, err := datarsi.NewActiveContextRequest(rsiDir, "", "sm_89", "sm_89", "memory", "", nil, 4096)
	if err != nil {
		t.Fatal(err)
	}
	unfiltered, err := db.AssembleActiveContext(ctx, unfilteredReq)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"fast_camp-same-task", "fast_camp-other-task", "edge_camp-same-task", "edge_camp-other-task", "bullet_camp-same-task", "bullet_camp-other-task", "exp-camp-same-task", "exp-camp-other-task"} {
		if !strings.Contains(unfiltered.Rendered, want) {
			t.Fatalf("non-holdout AssembleActiveContext missing %q:\n%s", want, unfiltered.Rendered)
		}
	}

	// Write ratchet eviction for other-task experience and enable holdout for flash_attn.
	poolBytes, _ := json.Marshal([]map[string]any{
		{"id": "exp:exp-camp-other-task", "trials": 5, "passes": 0, "status": "evicted"},
	})
	if err := os.WriteFile(store.RatchetPoolPath(rsiDir), poolBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	filteredReq, err := datarsi.NewActiveContextRequest(rsiDir, "", "sm_89", "sm_89", "memory", "/tmp/workloads/flash_attn.cu", nil, 4096)
	if err != nil {
		t.Fatal(err)
	}
	filtered, err := db.AssembleActiveContext(ctx, filteredReq)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(filtered.Rendered, "camp-same-task") {
		t.Fatalf("holdout leaked same-task campaign into rendered context:\n%s", filtered.Rendered)
	}
	if strings.Contains(filtered.Rendered, "exp-camp-other-task") {
		t.Fatalf("ratchet_pool eviction leaked exp-camp-other-task into rendered context:\n%s", filtered.Rendered)
	}
	for _, want := range []string{"fast_camp-other-task", "edge_camp-other-task", "bullet_camp-other-task"} {
		if !strings.Contains(filtered.Rendered, want) {
			t.Fatalf("holdout over-filtered cross-task entry %q:\n%s", want, filtered.Rendered)
		}
	}

	// 4. Recurring open structural frictions surface end-to-end through CampaignService.Next into ActiveFrictions and [ActiveFriction] hint.
	fRoot := t.TempDir()
	fDB, err := store.Open(store.CampaignsDBPath(fRoot))
	if err != nil {
		t.Fatal(err)
	}
	defer fDB.Close()
	fCtrlSrc := "int k(void){return 0;}\n"
	fCtrlSHA := hashContent(fCtrlSrc)
	fCtrl := filepath.Join(fRoot, "ref.c")
	if err := os.WriteFile(fCtrl, []byte(fCtrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	fCamp := "friction-camp"
	fSrcDir := filepath.Join(fRoot, fCamp, "sources")
	if err := os.MkdirAll(fSrcDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fSrcDir, fCtrlSHA+".c"), []byte(fCtrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := fDB.CreateCampaign(ctx, store.Campaign{ID: fCamp, State: "active"}); err != nil {
		t.Fatal(err)
	}
	fCfgJSON, _ := json.Marshal(CampaignSpec{
		Optimize: OptimizeConfig{
			ControlPath: fCtrl,
			Cases:       []int{1},
			MemoryRoot:  "none",
		},
	})
	if err := fDB.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     fCamp,
		ConfigJSON:     string(fCfgJSON),
		BaselineSHA256: fCtrlSHA,
	}); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if _, _, err := fDB.RecordFriction(ctx, store.Friction{
			CampaignID: fCamp,
			Source:     store.FrictionAgent,
			Kind:       "tool-failure",
			PatternKey: "eval.oom-loop",
			Signature:  "eval.oom-loop",
			Text:       "repeated OOM under large batch",
			Workaround: "halve tile size",
		}); err != nil {
			t.Fatalf("RecordFriction: %v", err)
		}
	}
	frList, err := fDB.ListActiveRecurringFrictions(ctx, fCamp, 2)
	if err != nil || len(frList) == 0 || frList[0].Hits < 2 {
		t.Fatalf("expected open recurring friction (hits>=2), got %+v err=%v", frList, err)
	}
	fSvc := &CampaignService{
		Root: fRoot,
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			return cs.Optimize, func() {}, nil
		},
	}
	nextRaw, err := fSvc.Next(ctx, tools.CampaignNextArgs{Campaign: fCamp})
	if err != nil {
		t.Fatalf("CampaignService.Next: %v", err)
	}
	view, ok := nextRaw.(CampaignNextView)
	if !ok {
		t.Fatalf("expected CampaignNextView, got %T", nextRaw)
	}
	if len(view.ActiveFrictions) == 0 || !strings.Contains(strings.Join(view.ActiveFrictions, "\n"), "eval.oom-loop") {
		t.Fatalf("expected real Next() to populate ActiveFrictions with eval.oom-loop, got %+v", view.ActiveFrictions)
	}
	if !strings.Contains(strings.Join(view.ToolHints(), "\n"), "[ActiveFriction]") {
		t.Fatalf("expected real Next() ToolHints to contain [ActiveFriction], got %+v", view.ToolHints())
	}
	hints := throttleNextHints(t.TempDir(), view)
	if !strings.Contains(strings.Join(hints, "\n"), "[ActiveFriction]") {
		t.Fatalf("expected [ActiveFriction] hint from ActiveFrictions, got %v", hints)
	}
}
