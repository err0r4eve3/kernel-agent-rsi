package funnel

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// reusedResult is the T2 outcome of one native binary against one control and protocol.
type reusedResult struct {
	ID                 string                         `json:"id"`
	SourceSHA          string                         `json:"source_sha256"`
	Verdicts           []verify.VerdictResult         `json:"verdicts"`
	Aggregate          Aggregate                      `json:"aggregate"`
	Passed             bool                           `json:"passed"`
	Reason             string                         `json:"reason,omitempty"`
	PhysicsCheckStatus string                         `json:"physics_check_status,omitempty"`
	ByteFloorReports   map[int]verify.ByteFloorResult `json:"byte_floor_reports,omitempty"`
	RooflineReports    map[int]verify.RooflineResult  `json:"roofline_reports,omitempty"`
}

// reuseKey identifies the binary and everything else that decides a T2 result. It is empty when the
// binary is not fully known.
func (s *screenRun) reuseKey() string {
	cfg := &s.cfg
	if cfg.ResultCacheFile == "" || cfg.DisableIdenticalBinaryShortCircuit {
		return ""
	}
	sigs := make([]string, 0, len(cfg.Cases))
	for _, id := range cfg.Cases {
		sig := s.candSigs[id]
		if sig == "" {
			return ""
		}
		sigs = append(sigs, sig)
	}
	raw, err := json.Marshal([]any{
		s.ctrlSHA, cfg.Cases, sigs, s.envFP, cfg.Mode, cfg.Seed, cfg.TimingMode, cfg.FlushBytes,
		cfg.PairedProcs, cfg.PairedSamples, cfg.AdaptiveT2, cfg.PromotionRule, cfg.GuardrailPct,
		cfg.GuardrailMaxPairs, cfg.VerdictOpts, cfg.CaseWeights, cfg.ArchSpec, cfg.resolvedPhysicsSpecs(),
		cfg.ObjectiveMode, cfg.ResidentT2 && cfg.T1Resident != nil,
	})
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func loadReuseCache(path string) map[string]reusedResult {
	entries := map[string]reusedResult{}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &entries)
	}
	if entries == nil {
		entries = map[string]reusedResult{}
	}
	return entries
}

// reuseBinary skips T2 when an earlier candidate compiled to the same binary. T1 has already checked
// that this candidate is correct and supplied its signatures, so the lookup costs no process.
func (s *screenRun) reuseBinary() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	key := s.reuseKey()
	if key == "" || s.t1Rejected {
		return false, nil
	}
	hit, ok := loadReuseCache(cfg.ResultCacheFile)[key]
	if !ok {
		return false, nil
	}
	rep.StageReached = "T2"
	rep.Verdicts = hit.Verdicts
	agg := hit.Aggregate
	rep.Aggregate = &agg
	rep.Passed = hit.Passed
	rep.ReusedFrom = hit.ID
	rep.PhysicsCheckStatus = hit.PhysicsCheckStatus
	rep.ByteFloorReports = hit.ByteFloorReports
	rep.RooflineReports = hit.RooflineReports
	rep.Reason = fmt.Sprintf("same native binary as %s on all %d case(s); its T2 result is reused", hit.ID, len(cfg.Cases))
	if hit.Reason != "" {
		rep.Reason += ": " + hit.Reason
	}
	rep.PromotionStats.T2ProcsSaved += 2 * cfg.PairedProcs
	recordEpisodeIfEnabled(cfg, rep, string(s.ctrlBytes), string(s.candBytes), nil)
	return true, nil
}

// storeResult keeps a finished T2 result. Noisy or invalid measurements are left out, because a new
// measurement can improve them.
func (s *screenRun) storeResult() {
	cfg, rep := &s.cfg, &s.rep
	key := s.reuseKey()
	if key == "" || s.t1Rejected || rep.Aggregate == nil || rep.Aggregate.HasBad || (rep.Aggregate.HasNoisy && !rep.Passed) {
		return
	}
	for _, v := range rep.Verdicts { // the physics check runs after the aggregate
		if v.Verdict == "CHECK_MEASUREMENT" {
			return
		}
	}
	id := cfg.EpisodeID
	sha, err := adapter.SHA256File(cfg.CandidatePath)
	if err != nil {
		return // a result that names no source cannot be traced, and the next screen measures again
	}
	if id == "" {
		id = "source " + sha[:min(12, len(sha))]
	}
	entries := loadReuseCache(cfg.ResultCacheFile)
	entries[key] = reusedResult{
		ID: id, SourceSHA: sha, Verdicts: rep.Verdicts, Aggregate: *rep.Aggregate, Passed: rep.Passed, Reason: rep.Reason,
		PhysicsCheckStatus: rep.PhysicsCheckStatus, ByteFloorReports: rep.ByteFloorReports, RooflineReports: rep.RooflineReports,
	}
	if b, err := json.Marshal(entries); err == nil {
		// best-effort: the next screen of this source measures again
		_ = atomicLockedWrite(cfg.ResultCacheFile, b)
	}
}
