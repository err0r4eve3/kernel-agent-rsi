package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const minWarmStartPriorGainPct = 5.0

type warmStartCandidate struct {
	campaignID string
	sourceSHA  string
	ext        string
	gainPct    float64
	content    string
}

// tryWarmStartVerifiedChampion looks up prior CLOSED campaigns in the same ledger DB
// whose baseline matches curBaseline (canonical code hash + extension), whose hardware
// architecture matches curArch (verify.SameArch), and whose closing close-gate review
// CONFIRMED a champion with >=5% gain. It re-measures only the top candidate locally
// through the official ledger submission pipeline (keeping root untouched and respecting
// A10 single-promotion boundaries).
func (s *CampaignService) canRunAsyncWorker() bool {
	if s == nil || len(s.WorkerCmd) == 0 {
		return false
	}
	base := filepath.Base(s.WorkerCmd[0])
	return base != "true" && base != "sh" && base != "bash"
}

func (s *CampaignService) tryWarmStartVerifiedChampion(
	ctx context.Context,
	o *openCampaign,
	curArch string,
	curBaselinePath string,
) {
	if o == nil || o.DB == nil || !s.canRunAsyncWorker() {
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
	curBaseBytes, rerr := os.ReadFile(curBaselinePath)
	if rerr != nil || len(curBaseBytes) == 0 {
		return
	}
	curExt := strings.ToLower(filepath.Ext(curBaselinePath))
	curBaseCanon := patch.CanonicalCodeHash(string(curBaseBytes))
	if curBaseCanon == "" {
		return
	}

	best := findBestPriorConfirmedChampion(ctx, o.DB, o.ID, curArch, curExt, curBaseCanon)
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
		ExemptReason: "kb_warm_start",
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

func findBestPriorConfirmedChampion(
	ctx context.Context,
	db *store.DB,
	curCampaignID string,
	curArch string,
	curExt string,
	curBaseCanon string,
) *warmStartCandidate {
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
		if gerr != nil || camp.State != "closed" {
			continue
		}
		// Require an explicit positive closing gate review before trusting a prior campaign.
		gate, gerr := db.LatestCloseGateClaim(ctx, camp.ID, "")
		if gerr != nil || gate == nil || !gate.Passed {
			continue
		}
		contract, cerr := db.GetCampaignContract(ctx, camp.ID)
		if cerr != nil {
			continue
		}
		var priorSpec CampaignSpec
		if json.Unmarshal([]byte(contract.ConfigJSON), &priorSpec) != nil {
			continue
		}
		priorArch := campaignArchName(priorSpec.Optimize)
		if curArch != "" && priorArch != "" && !verify.SameArch(curArch, priorArch) {
			continue
		}
		priorExt := strings.ToLower(filepath.Ext(priorSpec.Optimize.ControlPath))
		if curExt != "" && priorExt != "" && priorExt != curExt {
			continue
		}
		priorBase, bok, berr := db.GetCampaignSource(ctx, camp.ID, contract.BaselineSHA256)
		if berr != nil || !bok || priorBase.Content == "" {
			continue
		}
		if patch.CanonicalCodeHash(priorBase.Content) != curBaseCanon {
			continue
		}
		done, serr := db.ListSubmissions(ctx, camp.ID, store.SubmissionDone)
		if serr != nil {
			continue
		}
		for i := len(done) - 1; i >= 0; i-- {
			if done[i].Purpose != store.PurposeConfirm {
				continue
			}
			var conf ConfirmOutcome
			if json.Unmarshal([]byte(done[i].ResultJSON), &conf) != nil {
				continue
			}
			if conf.Verdict != "CONFIRMED" || conf.SourceSHA == "" || conf.GainPct < minWarmStartPriorGainPct {
				continue
			}
			champSrc, cok, cerr := db.GetCampaignSource(ctx, camp.ID, conf.SourceSHA)
			if cerr != nil || !cok || champSrc.Content == "" {
				continue
			}
			if patch.CanonicalCodeHash(champSrc.Content) == curBaseCanon {
				continue
			}
			ext := champSrc.Ext
			if ext == "" {
				ext = curExt
			}
			if best == nil || conf.GainPct > best.gainPct {
				best = &warmStartCandidate{
					campaignID: camp.ID,
					sourceSHA:  conf.SourceSHA,
					ext:        ext,
					gainPct:    conf.GainPct,
					content:    champSrc.Content,
				}
			}
			break
		}
	}
	return best
}
