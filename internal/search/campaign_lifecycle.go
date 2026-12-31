package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// sealCampaignFile pins the digest of one file, so that the audit sees a later change to it.
func sealCampaignFile(ctx context.Context, db *store.DB, campaignID, path string) error {
	abs, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	_, err = db.RecordSealedManifest(ctx, campaignID, "/", []string{strings.TrimPrefix(abs, "/")})
	return err
}

// recordPrunedSource stores a pruned kernel that a re-test wrote, binds it to the submission it came from, and
// seals its file. Each step is tried even when an earlier one fails.
func recordPrunedSource(ctx context.Context, db *store.DB, campaignID, prunedFrom, kept, sha, content string) error {
	ctx = context.WithoutCancel(ctx)
	return errors.Join(
		db.PutCampaignSource(ctx, store.CampaignSource{
			CampaignID: campaignID, SHA256: sha, Ext: filepath.Ext(kept), Role: "confirm_pruned", Content: content,
		}),
		db.SetSubmissionPrunedSource(ctx, prunedFrom, sha),
		sealCampaignFile(ctx, db, campaignID, kept),
	)
}

// inspectOnce keeps the input statistics of the cases. It routes GPU acquisition through
// internal/scheduler so inspection jobs are admitted and persisted in scheduler_jobs.
// When the GPU stays busy it keeps nothing, and the first worker tries again.
func inspectOnce(ctx context.Context, db *store.DB, campaignID string, cfg OptimizeConfig, dir string) error {
	path := filepath.Join(dir, "workloads.json")
	if _, err := os.Stat(path); err == nil {
		return nil
	}
	device := 0
	if len(cfg.DeviceIndices) > 0 {
		device = cfg.DeviceIndices[0]
	}
	var inspectWarn error
	runInspect := func(sctx context.Context) error {
		var lockWaitMs atomic.Int64
		lockCtx, cancel := context.WithCancel(proc.WithLockWaitTracker(sctx, &lockWaitMs)) // no deadline: the inspection itself runs under this context
		defer cancel()
		timer := time.AfterFunc(inspectTimeout/2, cancel)
		held, unlock, err := adapter.LockDevice(lockCtx, device)
		if spans := proc.CurrentLockWaitSpans(lockCtx); len(spans) > 0 && db != nil && campaignID != "" {
			if rerr := db.RecordGPULockWaitSpans(context.WithoutCancel(sctx), campaignID, fmt.Sprintf("%s-inspect-lock-%d", campaignID, time.Now().UTC().UnixNano()), "", spans); rerr != nil {
				recordEngineRSIFailure(context.WithoutCancel(sctx), db, campaignID, "inspect:lock_wait_span_failed", rerr)
			}
		}
		if !timer.Stop() && sctx.Err() == nil {
			if err == nil {
				unlock()
			}
			return errors.New("inspect lock wait timed out (deferred to worker)")
		}
		if err != nil {
			return err
		}
		defer unlock()
		rep, err := cfg.Adapter.InspectWorkloads(held, cfg.Cases, inspectTimeout)
		if err != nil {
			inspectWarn = err
			rep = adapter.WorkloadReport{Note: adapter.NoWorkloadData + ": " + err.Error()}
		}
		b, merr := json.MarshalIndent(rep, "", "  ")
		if merr != nil {
			return merr
		}
		if werr := os.WriteFile(path, b, 0o644); werr != nil {
			return werr
		}
		if rep.Available && db != nil && campaignID != "" {
			if serr := sealCampaignFile(context.WithoutCancel(sctx), db, campaignID, path); serr != nil {
				recordEngineRSIFailure(sctx, db, campaignID, "inspect:seal_workloads_failed", serr)
			}
		}
		return inspectWarn
	}
	if db == nil {
		err := runInspect(ctx)
		if errors.Is(err, inspectWarn) {
			return nil
		}
		return err
	}
	pReg := probe.NewRegistry().WithStore(db).WithCampaign(campaignID, "")
	pReg.Register(probe.NewFuncProbe("inspect-readiness", probe.KindEnvironment, func(context.Context) probe.Report {
		return probe.Report{Status: probe.StatusPass, Metrics: map[string]any{"cases": len(cfg.Cases)}}
	}))
	sched := scheduler.New(pReg, db)
	_, err := sched.Submit(ctx, scheduler.WorkItem{
		ID:         fmt.Sprintf("%s-inspect-%d", nonEmpty(campaignID, "camp"), time.Now().UTC().UnixNano()),
		CampaignID: campaignID,
		Kind:       scheduler.ResourceGPU,
		Slot:       fmt.Sprintf("slot-%d", device),
		Preflight:  []string{"inspect-readiness"},
		Execute:    runInspect,
	})
	// Keep campaign startup non-fatal when optional workload inspection fails or defers on a busy lock;
	// the scheduler_jobs receipt now accurately records FAILED instead of masking it as SUCCEEDED.
	if err != nil && (inspectWarn != nil || strings.Contains(err.Error(), "deferred to worker")) {
		return nil
	}
	return err
}

func stageDreamOnConfirmedCampaign(ctx context.Context, db *store.DB, root, explicitMemRoot, campaignID string) {
	memDir := strings.TrimSpace(explicitMemRoot)
	if store.IsDisabledPath(memDir) {
		return
	}
	if memDir == "" {
		memDir = store.MemoryDir(root)
	}
	if st, err := os.Stat(filepath.Join(memDir, "episodes", "episodes.jsonl")); err != nil || st.Size() == 0 {
		return
	}
	vc, verr := verify.NewClient("")
	if verr != nil {
		recordEngineRSIFailure(ctx, db, campaignID, "rsi:dream_verifier_failed", verr)
		return
	}
	defer vc.Close()
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		recordEngineRSIFailure(ctx, db, campaignID, "rsi:dream_open_memory_failed", err)
		return
	}
	defer ms.Close()
	res, err := rsi.RunDreamGateApply(ms, rsi.DreamApplyConfig{
		RunID:                   "campaign-" + memory.SafeID(campaignID),
		RSIDir:                  store.RSIDir(root),
		RequireNoMemoryFail:     true,
		OnlyIfWatermarkAdvanced: true,
		AcquireLock:             true,
	})
	if err != nil {
		recordEngineRSIFailure(ctx, db, campaignID, "rsi:dream_failed", err)
		return
	}
	if db != nil && len(res.Events) > 0 {
		if aerr := db.AppendRSIEvents(context.WithoutCancel(ctx), res.Events...); aerr != nil {
			recordEngineRSIFailure(ctx, db, campaignID, "rsi:dream_events_failed", aerr)
		}
	}
	if res.Gate != nil && !res.Gate.Passed {
		recordEngineRSIFailure(ctx, db, campaignID, "rsi:dream_gate_rejected", fmt.Errorf("reasons=%v", res.Gate.Reasons))
	}
}

// Worker evaluates the waiting submissions of a campaign. The queue starts it in its own process.
func (s *CampaignService) Worker(ctx context.Context, id, jobID string) error {
	o, closeDB, err := s.open(ctx, id)
	if err != nil {
		return err
	}
	defer closeDB()
	cfg, closeAll, err := s.Connect(o.spec)
	if err != nil {
		return err
	}
	defer closeAll()
	if err := inspectOnce(ctx, o.DB, o.ID, cfg, o.Dir); err != nil {
		return err
	}
	cfg = campaignRunConfig(cfg, o.Ledger, o.contract.BaselineSHA256)
	return o.RunWorker(ctx, jobID, func(ctx context.Context, sub store.Submission, path string) (campaign.Evaluation, error) {
		ev, err := evalSubmission(ctx, cfg, sub, path)
		if learn := ev.OnAccepted; learn != nil {
			ev.OnAccepted = func(ctx context.Context) {
				learn(ctx)
				done, gerr := o.DB.GetSubmission(ctx, sub.ID)
				if gerr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", gerr)
					return
				}
				s.settleSubmissionAttribution(ctx, o, done)
				s.maybePromoteCEGISCounterexample(ctx, o, done, path)
			}
		}
		return ev, err
	})
}

func (s *CampaignService) tryPreFinishBestQuickPromote(ctx context.Context, o *openCampaign, explicitWait bool, remaining time.Duration) bool {
	if ctx.Err() != nil {
		return false
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false
	}
	scoredSHAs := make(map[string]bool)
	bestScoredSpeedup := 0.0
	for _, sub := range subs {
		if sub.Purpose == store.PurposeConfirm {
			return false
		}
		if sub.Purpose == campaign.PurposeScore && sub.State == store.SubmissionDone {
			scoredSHAs[sub.SourceSHA256] = true
			var res struct {
				Accepted       bool    `json:"accepted"`
				Verdict        string  `json:"verdict"`
				GainPct        float64 `json:"gain_vs_baseline_pct"`
				GeomeanSpeedup float64 `json:"geomean_speedup"`
			}
			if json.Unmarshal([]byte(sub.ResultJSON), &res) == nil && (res.Accepted || res.Verdict == "GAIN") {
				spd := res.GeomeanSpeedup
				if spd <= 0 {
					if rSpd, ok := memory.SpeedupFromReductionPct(res.GainPct); ok {
						spd = rSpd
					}
				}
				if spd > bestScoredSpeedup {
					bestScoredSpeedup = spd
				}
			}
		}
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return false
	}
	if best := r.arch.Best(); best != nil && best.ID != "" && best.ID != "root" {
		if rSpd, ok := memory.SpeedupFromReductionPct(best.SpeedupPct); ok && rSpd > bestScoredSpeedup {
			bestScoredSpeedup = rSpd
		}
	}
	closeAll()
	var bestSub *store.Submission
	bestGeo := 1.0
	if bestScoredSpeedup > 0 {
		bestGeo = max(1.0, bestScoredSpeedup*1.01)
	}
	for i := range subs {
		sub := &subs[i]
		if sub.Purpose != campaign.PurposeQuick || sub.State != store.SubmissionDone || sub.ZeroGPUT0 || scoredSHAs[sub.SourceSHA256] {
			continue
		}
		var res struct {
			Verdict        string  `json:"verdict"`
			AllCases       bool    `json:"all_cases"`
			GeomeanSpeedup float64 `json:"geomean_speedup"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &res) != nil {
			continue
		}
		eligible := false
		if bestScoredSpeedup <= 0 {
			eligible = res.AllCases && (res.Verdict == "PASS_FASTER" || (res.Verdict == "PASS_SLOWER_ON_TAIL" && res.GeomeanSpeedup >= 1.05))
		} else {
			eligible = res.AllCases && res.Verdict == "PASS_FASTER"
		}
		if !eligible || res.GeomeanSpeedup <= bestGeo {
			continue
		}
		bestGeo = res.GeomeanSpeedup
		bestSub = sub
	}
	if bestSub == nil {
		return false
	}
	srcPath := o.SourcePath(bestSub.SourceSHA256, bestSub.SourceExt)
	if _, serr := os.Stat(srcPath); serr != nil {
		return false
	}
	var waitSec *int
	if explicitWait {
		ws := 0
		if remaining > 0 {
			ws = int(remaining / time.Second)
		}
		waitSec = &ws
	}
	parentID := bestSub.ParentID
	if strings.TrimSpace(parentID) == "" {
		parentID = "root"
	}
	// Memory keeps this text as the technique of a confirmed gain, so the agent's own hypothesis goes first.
	hyp := fmt.Sprintf("Pre-finish auto-promotion of best quick winner %s (%.3fx geomean)", bestSub.ID, bestGeo)
	if h := strings.TrimSpace(bestSub.Hypothesis); h != "" {
		hyp = h + " (" + hyp + ")"
	}
	raw, err := s.submitWithOpts(ctx, tools.CampaignSubmitArgs{
		Campaign:    o.ID,
		Path:        srcPath,
		Parent:      parentID,
		Purpose:     campaign.PurposeScore,
		Family:      bestSub.Family,
		Hypothesis:  hyp,
		WaitSeconds: waitSec,
	}, submitInternalOpts{quotaExempt: true, exemptReason: store.ExemptPreFinishQuick, skipWorkspaceRegister: true})
	if err != nil {
		return false
	}
	if rep, ok := raw.(SubmissionReply); ok && remaining > 0 {
		_, _ = o.Wait(ctx, rep.ID, remaining)
	}
	return true
}

func (s *CampaignService) tryPreFinishAutoSynthesize(ctx context.Context, o *openCampaign, explicitWait bool, remaining time.Duration) bool {
	if ctx.Err() != nil || !isSynthesizableExt(filepath.Ext(o.baseline)) {
		return false
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false
	}
	lastScoreWasSynth := false
	lastAutoSynthIdx := -1
	lastNonSynthScoreIdx := -1
	for i, sub := range subs {
		if sub.Purpose == store.PurposeConfirm || (sub.QuotaExempt && sub.ExemptReason == store.ExemptPreFinishSynth) {
			return false
		}
		if sub.QuotaExempt && sub.ExemptReason == store.ExemptAutoBucketSynth {
			lastAutoSynthIdx = i
			continue
		}
		if sub.Purpose == campaign.PurposeScore && sub.State == store.SubmissionDone {
			lastScoreWasSynth = sub.Family == "bucket_router_synthesis"
			if !lastScoreWasSynth {
				lastNonSynthScoreIdx = i
			}
		}
	}
	if lastScoreWasSynth && lastAutoSynthIdx < 0 {
		return false
	}
	if lastAutoSynthIdx >= 0 && lastNonSynthScoreIdx <= lastAutoSynthIdx {
		return false
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return false
	}
	numCases := len(r.cfg.Cases)
	sibSpecs := s.collectMultiStartSiblingSpecialists(ctx, o, r.cfg.Cases, filepath.Ext(o.baseline))
	hasOpportunity := len(r.regressedCases()) > 0 || countSynthesisSpecialists(subs, numCases)+len(sibSpecs) >= 2 || (len(sibSpecs) >= 1 && r.arch.Best() != nil)
	closeAll()
	if !hasOpportunity {
		return false
	}
	var sweepWait *int
	if explicitWait {
		waitSec := 0
		if remaining > 0 {
			waitSec = int(remaining / time.Second)
		}
		sweepWait = &waitSec
	}
	raw, err := s.sweepWithOpts(ctx, tools.CampaignSweepArgs{
		Campaign:    o.ID,
		Mode:        "synthesize",
		WaitSeconds: sweepWait,
		Promote:     true,
	}, sweepPreFinish)
	if err != nil {
		return false
	}
	rep, ok := raw.(CampaignSweepReply)
	if !ok || !rep.Synthesized || rep.PromotedSubmission == nil {
		return false
	}
	if remaining > 0 {
		_, _ = o.Wait(ctx, rep.PromotedSubmission.ID, remaining)
	}
	return true
}

func countSynthesisSpecialists(subs []store.Submission, numCases int) int {
	n := 0
	for _, sub := range subs {
		if sub.ZeroGPUT0 || sub.State != store.SubmissionDone || sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
			continue
		}
		v := resultVerdict(sub)
		if v == "GAIN" || v == "PASS_FASTER" || v == "PASS_SLOWER_ON_TAIL" || v == "PASS_SLOWER_THAN_PARENT" || v == "PASS_SLOWER" || v == "REGRESSION_VS_PARENT" || (v == "REGRESSION" && isCorrectMixedScoreResult(sub.ResultJSON, numCases)) {
			n++
		}
	}
	return n
}

// CampaignExportReply is returned by Export when a CONFIRMED champion is written to disk.
type CampaignExportReply struct {
	Campaign     string  `json:"campaign"`
	ChampionID   string  `json:"champion_id"`
	Verdict      string  `json:"verdict"`
	SourceSHA256 string  `json:"source_sha256"`
	GainPct      float64 `json:"gain_vs_baseline_pct"`
	OutPath      string  `json:"out_path"`
}

// Export writes the campaign's winning kernel to outPath strictly when fresh-seed confirmation
// passed (verdict == "CONFIRMED"), blocking accidental export of unconfirmed or failed-confirm nodes.
func (s *CampaignService) Export(ctx context.Context, campaignID, outPath string) (CampaignExportReply, error) {
	if strings.TrimSpace(outPath) == "" {
		return CampaignExportReply{}, errors.New("--out path is required for campaign export")
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return CampaignExportReply{}, err
	}
	defer closeDB()
	sealed, lerr := o.DB.ListSealedManifests(ctx, o.ID)
	if lerr != nil {
		return CampaignExportReply{}, fmt.Errorf("cannot verify sealed manifests for campaign %q: %w", o.ID, lerr)
	}
	if len(sealed) > 0 {
		if err := o.VerifySealed(ctx); err != nil {
			return CampaignExportReply{}, fmt.Errorf("cannot export from tampered campaign %q: %w", o.ID, err)
		}
	}
	c, err := o.DB.GetCampaign(ctx, o.ID)
	if err != nil {
		return CampaignExportReply{}, err
	}
	rep, err := o.report(ctx, c)
	if err != nil {
		return CampaignExportReply{}, err
	}
	if rep.Champion == nil || rep.Champion.Verdict != "CONFIRMED" || rep.Champion.Champion == "" {
		if plan, ok := LoadMultiStartPlan(s.Root, o.ID); ok && plan.WinnerCampaign != "" && plan.WinnerCampaign != o.ID {
			return s.Export(ctx, plan.WinnerCampaign, outPath)
		}
		return CampaignExportReply{}, fmt.Errorf("campaign %q has no CONFIRMED champion (state=%s, conclusion=%q); refusing to export unconfirmed kernel", o.ID, rep.State, rep.Conclusion)
	}
	srcPath := rep.Champion.SourcePath
	if srcPath == "" && rep.Champion.SourceSHA != "" {
		srcPath = o.SourcePath(rep.Champion.SourceSHA, filepath.Ext(o.baseline))
	}
	data, err := os.ReadFile(srcPath)
	if errors.Is(err, os.ErrNotExist) && rep.Champion.SourceSHA != "" {
		if mirrored, ok, merr := o.DB.GetCampaignSource(ctx, o.ID, rep.Champion.SourceSHA); merr == nil && ok {
			data, err = []byte(mirrored.Content), nil
		}
	}
	if err != nil {
		return CampaignExportReply{}, fmt.Errorf("read confirmed champion source %s: %w", srcPath, err)
	}
	if wantSHA := strings.TrimSpace(rep.Champion.SourceSHA); wantSHA != "" {
		if got := hashContent(string(data)); got != wantSHA {
			return CampaignExportReply{}, fmt.Errorf("%w: %s has sha256 %s, but the ledger confirmed %s; nothing was exported", campaign.ErrTampered, srcPath, got, wantSHA)
		}
	}
	if err := writeVerified(outPath, data, rep.Champion.SourceSHA); err != nil {
		return CampaignExportReply{}, err
	}
	return CampaignExportReply{
		Campaign:     o.ID,
		ChampionID:   rep.Champion.Champion,
		Verdict:      rep.Champion.Verdict,
		SourceSHA256: rep.Champion.SourceSHA,
		GainPct:      rep.Champion.GainPct,
		OutPath:      outPath,
	}, nil
}

// writeVerified puts data at path only after the bytes on disk have the wanted hash.
func writeVerified(path string, data []byte, sha string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".export-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(data)
	if err = errors.Join(err, tmp.Chmod(0o644), tmp.Close()); err != nil {
		return err
	}
	back, err := os.ReadFile(tmp.Name())
	if err != nil {
		return err
	}
	if got := hashContent(string(back)); got != sha {
		return fmt.Errorf("the exported file has sha256 %s instead of %s; nothing was exported", got, sha)
	}
	return os.Rename(tmp.Name(), path)
}
