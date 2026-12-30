package search

import (
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

func (r *optimizeRun) recordControlOracleSamples(m caseMeasurements) {
	for _, mr := range m.results {
		if !mr.Correct || mr.OracleOutPath == "" {
			continue
		}
		digest, ctrlOut := funnel.ExtractOracleControl(mr.OracleOutPath)
		if digest == "" || len(ctrlOut) == 0 {
			continue
		}
		r.mu.Lock()
		if r.ctrlOracleByExpected == nil {
			r.ctrlOracleByExpected = make(map[string][]float64)
		}
		r.ctrlOracleByExpected[digest] = ctrlOut
		r.mu.Unlock()
	}
}

func (r *optimizeRun) lookupControlOracle(candOraclePath string) []float64 {
	digest := funnel.OracleExpectedDigest(candOraclePath)
	if digest == "" {
		return nil
	}
	r.mu.Lock()
	if out := r.ctrlOracleByExpected[digest]; len(out) > 0 {
		r.mu.Unlock()
		return out
	}
	cacheFile := r.cacheFile
	r.mu.Unlock()

	if cacheFile == "" {
		return nil
	}
	bc, err := funnel.LoadBaselineCache(cacheFile)
	if err != nil || bc == nil {
		return nil
	}
	for _, ent := range bc.Entries {
		if ent.ExpectedDigest == digest && len(ent.OracleControlOutput) > 0 {
			r.mu.Lock()
			if r.ctrlOracleByExpected == nil {
				r.ctrlOracleByExpected = make(map[string][]float64)
			}
			r.ctrlOracleByExpected[digest] = ent.OracleControlOutput
			r.mu.Unlock()
			return ent.OracleControlOutput
		}
	}
	return nil
}

// validateNoopEdits rejects edit lists where every non-empty edit has Search == Replace, while
// permitting multi-edit lists that combine an identity context anchor with real replacements.
func validateNoopEdits(allOps []patch.EditOp) error {
	firstNoop := -1
	hasChange := false
	for i, op := range allOps {
		if op.Search != "" && op.Search == op.Replace {
			if firstNoop < 0 {
				firstNoop = i
			}
			continue
		}
		if op.Search != op.Replace {
			hasChange = true
		}
	}
	if firstNoop >= 0 && !hasChange {
		return fmt.Errorf("edit[%d]: no-op edit (search equals replace)", firstNoop)
	}
	return nil
}
