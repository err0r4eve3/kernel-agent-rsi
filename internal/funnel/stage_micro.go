package funnel

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

func microPassStampPath(cacheRoot string, ctrlBytes, candBytes []byte, c *harness.OperatorContract) string {
	if cacheRoot == "" || c == nil || len(candBytes) == 0 {
		return ""
	}
	contractJSON, err := json.Marshal(c)
	if err != nil {
		return ""
	}
	h := sha256.New()
	h.Write([]byte("karsi-micro-pass/v1\x00"))
	ctrlSum := sha256.Sum256(ctrlBytes)
	candSum := sha256.Sum256(candBytes)
	h.Write(ctrlSum[:])
	h.Write(candSum[:])
	h.Write(contractJSON)
	for _, mc := range c.MicroCases {
		for _, arg := range mc.CheckCmd {
			if st, serr := os.Stat(arg); serr == nil && st.Mode().IsRegular() && st.Size() <= 1<<20 {
				if b, rerr := os.ReadFile(arg); rerr == nil {
					sb := sha256.Sum256(b)
					h.Write(sb[:])
				}
			}
		}
	}
	key := hex.EncodeToString(h.Sum(nil))
	return filepath.Join(cacheRoot, "micro-pass", key+".json")
}

// screenMicroT1 runs millisecond-scale operator formal preconditions and micro-counterexamples
// before launching full-shape T1/T2 GPU evaluations. Same-hash quick->score promotions reuse a
// verified pass stamp in SharedCacheRoot, while fresh champion confirmations always run uncached.
func (s *screenRun) screenMicroT1() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	if cfg.OperatorContract == nil {
		rep.ContractWarning = cfg.ContractProblem
	}
	if cfg.CompileOnly || cfg.OperatorContract == nil {
		return false, nil
	}
	contract := cfg.OperatorContract.WithInterpreter(cfg.Adapter.Python())
	stampPath := ""
	if !cfg.Confirmation {
		stampPath = microPassStampPath(s.cacheRoot, s.ctrlBytes, s.candBytes, contract)
		if stampPath != "" {
			if raw, rerr := os.ReadFile(stampPath); rerr == nil {
				var cached harness.MicroEvalReport
				if json.Unmarshal(raw, &cached) == nil && cached.Passed && cached.Unverified == "" && cached.Stage != "skipped_incompatible_control" {
					return false, nil
				}
			}
		}
	}
	mrep, err := harness.RunMicroCounterexamples(cfg.Ctx, contract, cfg.ControlPath, cfg.CandidatePath, s.cacheRoot)
	if err != nil {
		return false, err
	}
	if !mrep.Passed {
		rep.StageReached = "T1_MICRO"
		rep.ErrorStage = "check"
		rep.MicroFailure = &mrep
		rep.PromotionStats.T1Incorrect = 1
		rep.PromotionStats.T1MicroRejected = 1
		rep.Reason = mrep.SummaryLine()
		rep.DiagnosticTrace = rep.Reason
		recordEpisodeIfEnabled(cfg, rep, string(s.ctrlBytes), string(s.candBytes), nil)
		return true, nil
	}
	if stampPath != "" && mrep.Unverified == "" && mrep.Stage != "skipped_incompatible_control" {
		b, merr := json.Marshal(mrep)
		if merr != nil {
			return false, fmt.Errorf("marshal micro-pass stamp: %w", merr)
		}
		if werr := proc.WriteFileAtomic(stampPath, b, 0o644); werr != nil {
			return false, fmt.Errorf("persist micro-pass stamp: %w", werr)
		}
	}
	return false, nil
}
