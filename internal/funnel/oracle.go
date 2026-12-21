package funnel

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OracleAuditResult is the framework-side correctness verdict on harness oracle samples.
//
// The check harness (framework-owned, outside the candidate file) dumps sampled reference
// and candidate outputs. The funnel then (1) judges the candidate with the Rust Variant
// Zoo oracle under framework tolerances, and (2) audits the oracle itself on the same real
// reference data: known-illegal mutants (zero output, 2x scale, systematic offset) must be
// rejected and a known-legal jitter must be accepted. A failed self-audit means the
// tolerance cannot tell a broken kernel from a correct one on this workload.
type OracleAuditResult struct {
	Passed            bool     `json:"passed"`
	CandidateAccepted bool     `json:"candidate_accepted"`
	OracleSound       bool     `json:"oracle_sound"`
	IllegalKilled     int      `json:"illegal_killed"`
	IllegalTotal      int      `json:"illegal_total"`
	Points            int      `json:"points"`
	Reasons           []string `json:"reasons,omitempty"`
}

type oracleSample struct {
	Expected     []float64      `json:"expected"`
	Output       []*float64     `json:"output"`
	MutatedInput bool           `json:"mutated_input,omitempty"`
	Config       map[string]any `json:"config,omitempty"`
}

func cfgFloat(cfg map[string]any, key string, def float64) float64 {
	if cfg == nil {
		return def
	}
	if v, ok := cfg[key].(float64); ok && v > 0 {
		return v
	}
	return def
}

// AuditOracleSample loads a harness oracle dump and runs the candidate + mutant zoo.
// override (if non-nil) replaces the harness-provided tolerance config.
func AuditOracleSample(v *verify.Client, path string, override map[string]any) (OracleAuditResult, error) {
	var res OracleAuditResult
	b, err := os.ReadFile(path)
	if err != nil {
		return res, err
	}
	var s oracleSample
	if err := json.Unmarshal(b, &s); err != nil {
		return res, fmt.Errorf("parse oracle sample: %w", err)
	}
	if len(s.Expected) == 0 || len(s.Expected) != len(s.Output) {
		return res, fmt.Errorf("oracle sample needs equal-length expected/output, got %d/%d", len(s.Expected), len(s.Output))
	}
	res.Points = len(s.Expected)
	cfg := s.Config
	if override != nil {
		cfg = override
	}
	out := make([]float64, len(s.Output))
	nanCount := 0
	for i, p := range s.Output {
		if p == nil || math.IsNaN(*p) || math.IsInf(*p, 0) {
			nanCount++
			continue
		}
		out[i] = *p
	}
	if nanCount > 0 {
		res.Reasons = append(res.Reasons, fmt.Sprintf("candidate output has %d NaN/Inf/unwritten value(s) in %d sampled points", nanCount, len(out)))
		return res, nil
	}

	medianAtol := cfgFloat(cfg, "median_atol", 1e-3)
	maxAtol := cfgFloat(cfg, "max_atol", 5e-2)
	var rms float64
	for _, e := range s.Expected {
		rms += e * e
	}
	rms = math.Sqrt(rms / float64(len(s.Expected)))
	zero := make([]float64, len(s.Expected))
	scale2 := make([]float64, len(s.Expected))
	offset := make([]float64, len(s.Expected))
	jitter := make([]float64, len(s.Expected))
	shift := math.Max(4*maxAtol, 0.5*rms)
	for i, e := range s.Expected {
		scale2[i] = 2 * e
		offset[i] = e + shift
		if i%2 == 0 {
			jitter[i] = e + 0.1*medianAtol
		} else {
			jitter[i] = e - 0.1*medianAtol
		}
	}
	variants := []map[string]any{
		{"name": "candidate", "legal": true, "output": out, "mutated_input": s.MutatedInput},
		{"name": "legal_jitter", "legal": true, "output": jitter},
		{"name": "zero_output", "legal": false, "output": zero},
		{"name": "scale_2x", "legal": false, "output": scale2},
		{"name": "systematic_offset", "legal": false, "output": offset},
	}
	var cfgArg any // nil map must be omitted, not sent as JSON null
	if cfg != nil {
		cfgArg = cfg
	}
	raw, err := v.ZooAudit(s.Expected, variants, cfgArg)
	if err != nil {
		return res, err
	}
	enc, _ := json.Marshal(raw)
	var zr struct {
		Passed        bool `json:"passed"`
		IllegalKilled int  `json:"illegal_killed"`
		IllegalTotal  int  `json:"illegal_total"`
		Variants      []struct {
			Name                  string   `json:"name"`
			Legal                 bool     `json:"legal"`
			Accepted              bool     `json:"accepted"`
			CorrectClassification bool     `json:"correct_classification"`
			Reasons               []string `json:"reasons"`
		} `json:"variants"`
	}
	if err := json.Unmarshal(enc, &zr); err != nil {
		return res, err
	}
	res.IllegalKilled = zr.IllegalKilled
	res.IllegalTotal = zr.IllegalTotal
	res.OracleSound = true
	for _, vr := range zr.Variants {
		switch {
		case vr.Name == "candidate":
			res.CandidateAccepted = vr.Accepted
			if !vr.Accepted {
				res.Reasons = append(res.Reasons, "candidate rejected by framework oracle: "+joinReasons(vr.Reasons))
			}
		case !vr.CorrectClassification:
			res.OracleSound = false
			res.Reasons = append(res.Reasons, fmt.Sprintf("oracle self-audit: %s (legal=%t) misclassified", vr.Name, vr.Legal))
		}
	}
	res.Passed = res.CandidateAccepted && res.OracleSound
	return res, nil
}

func joinReasons(r []string) string {
	if len(r) == 0 {
		return "no reason given"
	}
	s := r[0]
	for _, x := range r[1:] {
		s += "; " + x
	}
	return s
}
