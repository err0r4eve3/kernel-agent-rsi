package search

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// exemptWarmStart marks the re-measured champion of an earlier campaign, which the engine submits by itself.
const exemptWarmStart = "kb_warm_start"

const (
	minWarmStartPriorGainPct  = 5.0
	minWarmStartGPUBudgetSecs = 120
)

type warmStartCandidate struct {
	campaignID string
	ext        string
	gainPct    float64
	content    string
}

func (s *CampaignService) canRunAsyncWorker() bool {
	if s == nil || len(s.WorkerCmd) == 0 {
		return false
	}
	base := filepath.Base(s.WorkerCmd[0])
	return base != "true" && base != "sh" && base != "bash"
}

// tryWarmStartVerifiedChampion looks up prior CLOSED campaigns in the same ledger DB
// whose baseline matches curBaseline (canonical code hash + extension), whose hardware
// architecture matches curArch (verify.SameArch), whose workload cases/objective/timing_mode
// match, and whose closing close-gate review CONFIRMED its current champion with >=5% gain.
// It re-measures only the top candidate locally through the official ledger submission pipeline
// (keeping root untouched and respecting A10 single-promotion boundaries).
func (s *CampaignService) tryWarmStartVerifiedChampion(
	ctx context.Context,
	o *openCampaign,
	curArch string,
	curBaselinePath string,
) {
	if o == nil || o.DB == nil || !s.canRunAsyncWorker() {
		return
	}
	if store.IsDisabledPath(o.spec.Optimize.MemoryRoot) || o.spec.Optimize.KBHoldoutSameTask {
		return
	}
	if o.spec.Optimize.MultiStart != nil && o.spec.Optimize.MultiStart.Starts > 1 {
		return
	}
	// Require sufficient budget headroom before spending a warm-start re-measurement.
	b, berr := o.budget(ctx)
	if berr != nil || b.Exhausted {
		return
	}
	if b.MaxSubmissions != nil && *b.MaxSubmissions < 3 {
		return
	}
	if b.MaxGPUSeconds != nil && (*b.MaxGPUSeconds-b.GPUSecondsUsed) < minWarmStartGPUBudgetSecs {
		return
	}
	curBaseBytes, rerr := os.ReadFile(curBaselinePath)
	if rerr != nil || len(curBaseBytes) == 0 {
		return
	}
	curExt := strings.ToLower(filepath.Ext(curBaselinePath))
	curBaseCanon := patch.CanonicalCodeHash(string(curBaseBytes))
	if curBaseCanon == "" {
		return
	}

	best := findBestPriorConfirmedChampion(ctx, o.DB, o.ID, curArch, curExt, curBaseCanon, o.spec.Optimize)
	if best == nil {
		return
	}

	seedPath := filepath.Join(o.Dir, "eval", "warmstart-seed"+best.ext)
	if err := os.MkdirAll(filepath.Dir(seedPath), 0o755); err != nil {
		return
	}
	if err := os.WriteFile(seedPath, []byte(best.content), 0o644); err != nil {
		return
	}
	sub, _, serr := o.Submit(ctx, campaign.SubmitRequest{
		Path:         seedPath,
		Purpose:      campaign.PurposeScore,
		ParentID:     "root",
		ParentSHA:    o.contract.BaselineSHA256,
		Family:       "kb-warm-start",
		Hypothesis:   fmt.Sprintf("re-measure verified prior champion from %s (prior confirmed +%.1f%%)", best.campaignID, best.gainPct),
		QuotaExempt:  true,
		ExemptReason: exemptWarmStart,
	})
	if serr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "warmstart:submit_failed", serr)
		return
	}
	if !sub.Terminal() {
		waitDur := min(45*time.Second, s.wait(nil))
		if waitDur > 0 {
			if _, werr := o.Wait(ctx, sub.ID, waitDur); werr != nil && ctx.Err() == nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "warmstart:wait_failed", werr)
			}
		}
	}
}

// Compare positional features by case ID. Omit sampled timing and random tensor statistics.
type warmCase struct {
	Weight   float64
	Features []float64
	Workload *verify.AttentionWorkloadSpec
	Input    *adapter.WorkloadCase
}

func warmCases(opt OptimizeConfig, dir string) (map[int]warmCase, bool) {
	if len(opt.Cases) == 0 || len(opt.CaseFeatures) > len(opt.Cases) || len(opt.CaseWorkloads) > len(opt.Cases) {
		return nil, false
	}
	out := make(map[int]warmCase, len(opt.Cases))
	for i, id := range opt.Cases {
		if _, dup := out[id]; dup {
			return nil, false
		}
		c := warmCase{Weight: funnel.CaseWeight(opt.CaseWeights, id)}
		if i < len(opt.CaseFeatures) {
			c.Features = opt.CaseFeatures[i]
		}
		if i < len(opt.CaseWorkloads) {
			wl := opt.CaseWorkloads[i]
			wl.MeasuredUs = 0
			c.Workload = &wl
		}
		out[id] = c
	}
	data, err := os.ReadFile(filepath.Join(dir, "workloads.json"))
	if os.IsNotExist(err) {
		return out, true
	}
	var report adapter.WorkloadReport
	if err != nil || json.Unmarshal(data, &report) != nil {
		return nil, false
	}
	for _, input := range report.Cases {
		c, ok := out[input.Case]
		if !ok {
			continue
		}
		if c.Input != nil {
			return nil, false
		}
		for i, t := range input.Tensors {
			input.Tensors[i] = adapter.WorkloadTensor{Name: t.Name, Shape: t.Shape, DType: t.DType, Stride: t.Stride, NumEl: t.NumEl}
		}
		c.Input = &input
		out[input.Case] = c
	}
	return out, true
}

func equalWarmCases(a, b map[int]warmCase) bool {
	if len(a) != len(b) {
		return false
	}
	for id, ca := range a {
		cb, ok := b[id]
		if !ok || ca.Weight != cb.Weight || !slices.Equal(ca.Features, cb.Features) ||
			!reflect.DeepEqual(ca.Workload, cb.Workload) || !reflect.DeepEqual(ca.Input, cb.Input) {
			return false
		}
	}
	return true
}

func findBestPriorConfirmedChampion(
	ctx context.Context,
	db *store.DB,
	curCampaignID string,
	curArch string,
	curExt string,
	curBaseCanon string,
	curOpt OptimizeConfig,
) *warmStartCandidate {
	if !verify.IsConcreteArchTag(curArch) {
		return nil
	}
	root := filepath.Dir(db.Path())
	curCases, ok := warmCases(curOpt, filepath.Join(root, curCampaignID))
	if !ok {
		return nil
	}
	curObj := objectiveName(cmp.Or(strings.TrimSpace(curOpt.ObjectiveMode), "geomean"))
	curTiming := cmp.Or(strings.TrimSpace(curOpt.TimingMode), "cold")

	ids, err := db.ListCampaignIDs(ctx)
	if err != nil {
		return nil
	}
	var best *warmStartCandidate
	for _, campID := range ids {
		if campID == curCampaignID {
			continue
		}
		camp, gerr := db.GetCampaign(ctx, campID)
		if gerr != nil || camp.State != "closed" || camp.ChampionNodeID == nil || strings.TrimSpace(*camp.ChampionNodeID) == "" {
			continue
		}
		champID := strings.TrimSpace(*camp.ChampionNodeID)
		contract, cerr := db.GetCampaignContract(ctx, camp.ID)
		if cerr != nil {
			continue
		}
		priorSpec := CampaignSpec{Optimize: DefaultCampaignOptimizeConfig()}
		if json.Unmarshal([]byte(contract.ConfigJSON), &priorSpec) != nil {
			continue
		}
		priorArch := campaignArchName(priorSpec.Optimize)
		if !verify.IsConcreteArchTag(priorArch) || !verify.SameArch(curArch, priorArch) {
			continue
		}
		priorCases, ok := warmCases(priorSpec.Optimize, filepath.Join(root, campID))
		if !ok || !equalWarmCases(curCases, priorCases) {
			continue
		}
		priorObj := objectiveName(cmp.Or(strings.TrimSpace(priorSpec.Optimize.ObjectiveMode), "geomean"))
		if priorObj != curObj {
			continue
		}
		if cmp.Or(strings.TrimSpace(priorSpec.Optimize.TimingMode), "cold") != curTiming {
			continue
		}
		priorExt := strings.ToLower(filepath.Ext(priorSpec.Optimize.ControlPath))
		if curExt != "" && priorExt != "" && priorExt != curExt {
			continue
		}
		priorBase, bok, berr := db.GetCampaignSource(ctx, camp.ID, contract.BaselineSHA256)
		if berr != nil || !bok || priorBase.Content == "" || !priorBase.MatchesDigest() {
			continue
		}
		if patch.CanonicalCodeHash(priorBase.Content) != curBaseCanon {
			continue
		}
		done, serr := db.ListSubmissions(ctx, camp.ID, store.SubmissionDone)
		if serr != nil {
			continue
		}
		latestConfirm, err := latestCompletedConfirm(done)
		if err != nil || latestConfirm == nil || latestConfirm.Verdict != "CONFIRMED" || latestConfirm.Champion != champID ||
			latestConfirm.SourceSHA == "" || latestConfirm.GainPct < minWarmStartPriorGainPct {
			continue
		}
		// Require an explicit positive closing gate review matching the latest confirmed champion.
		gate, gerr := db.LatestCloseGateClaim(ctx, camp.ID, "")
		if gerr != nil || !gate.Confirms(champID) {
			continue
		}
		champSrc, cok, cerr := db.GetCampaignSource(ctx, camp.ID, latestConfirm.SourceSHA)
		if cerr != nil || !cok || champSrc.Content == "" || !champSrc.MatchesDigest() {
			continue
		}
		if patch.CanonicalCodeHash(champSrc.Content) == curBaseCanon {
			continue
		}
		ext := champSrc.Ext
		if ext == "" {
			ext = curExt
		}
		if best == nil || latestConfirm.GainPct > best.gainPct {
			best = &warmStartCandidate{
				campaignID: camp.ID,
				ext:        ext,
				gainPct:    latestConfirm.GainPct,
				content:    champSrc.Content,
			}
		}
	}
	return best
}
