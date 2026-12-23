package funnel

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
)

// gateT1 applies the optional T1 regression pruning (with deterministic UQ audit sampling)
// and ends the screen for rejected or T1-only candidates.
func (s *screenRun) gateT1() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	prunedAuditSample := false
	if !s.t1Rejected && !cfg.T1Only && cfg.T1PruneMaxRegressionPct < 0 && len(rep.T1Summary) > 0 {
		t1Gain := WeightedT1GainPctWithMode(rep.T1Summary, cfg.CaseWeights, cfg.ObjectiveMode)
		if t1Gain < cfg.T1PruneMaxRegressionPct {
			s.t1Rejected = true
			rep.PromotionStats.T1RegressionPruned = 1
			s.t1RejectReason = fmt.Sprintf("T1 regression gate pruned (weighted T1 gain %.2f%% < %.2f%%)", t1Gain, cfg.T1PruneMaxRegressionPct)
			if cfg.T1PruneAuditRate > 0 && deterministicSample(candBytes, cfg.T1PruneAuditRate) {
				prunedAuditSample = true
			}
		}
	}

	if s.t1Rejected && !cfg.AuditAllRejected && !prunedAuditSample {
		rep.StageReached = "T1"
		rep.Reason = s.t1RejectReason
		if rep.PromotionStats.T1RegressionPruned > 0 {
			rep.PromotionStats.T2ProcsSaved += 2 * cfg.PairedProcs
		}
		recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
		return true, nil
	}
	if cfg.T1Only {
		rep.StageReached = "T1"
		rep.Passed = !s.t1Rejected
		return true, nil
	}
	return false, nil
}

func deterministicSample(data []byte, rate float64) bool {
	if rate <= 0 {
		return false
	}
	if rate >= 1 {
		return true
	}
	sum := sha256.Sum256(data)
	u := float64(binary.BigEndian.Uint32(sum[:4])) / float64(math.MaxUint32)
	return u < rate
}
