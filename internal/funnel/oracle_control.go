package funnel

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
)

// OracleSliceDigest returns a deterministic SHA-256 hex digest over an IEEE-754 float64 slice.
func OracleSliceDigest(vals []float64) string {
	if len(vals) == 0 {
		return ""
	}
	h := sha256.New()
	var buf [8]byte
	for _, v := range vals {
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v))
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func readOracleSample(path string) (oracleSample, bool) {
	if strings.TrimSpace(path) == "" {
		return oracleSample{}, false
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return oracleSample{}, false
	}
	var s oracleSample
	err = json.Unmarshal(b, &s)
	return s, err == nil && len(s.Expected) > 0
}

// OracleExpectedDigest reads an oracle sample JSON and hashes its Expected reference vector.
func OracleExpectedDigest(path string) string {
	s, ok := readOracleSample(path)
	if !ok {
		return ""
	}
	return OracleSliceDigest(s.Expected)
}

// ExtractOracleControl extracts the Expected vector digest and finite sampled Output from a control
// check oracle dump so standalone C++/CUDA/HIP/MACA adapter-cmd candidate checks measure
// signed_ulp_bias against the real GPU baseline rather than a placeholder reference echo.
func ExtractOracleControl(path string) (expectedDigest string, controlOut []float64) {
	s, ok := readOracleSample(path)
	if !ok || len(s.Output) != len(s.Expected) {
		return "", nil
	}
	out, bad := validateFiniteOutput(s.Output)
	if bad > 0 {
		return "", nil
	}
	return OracleSliceDigest(s.Expected), out
}

func resolveOracleControl(s oracleSample, cfg map[string]any, fallbackControlOut [][]float64) (*float64, []float64) {
	var fallback []float64
	if len(fallbackControlOut) > 0 {
		fallback = fallbackControlOut[0]
	}
	var ctrlMaxErr *float64
	if s.ControlMaxErr != nil && !math.IsInf(*s.ControlMaxErr, 0) && *s.ControlMaxErr > 0 {
		v := *s.ControlMaxErr
		ctrlMaxErr = &v
	}
	if len(s.ControlOutput) == len(s.Expected) {
		embeddedErr, embeddedCtrl := resolveEmbeddedControl(s.Expected, s.ControlOutput, ctrlMaxErr)
		// Standalone C/CUDA/MACA harnesses (karsi_write_oracle_json) echo expected into control_output.
		// Prefer the real GPU control output captured by T1 when embeddedCtrl merely echoes expected.
		if len(embeddedCtrl) > 0 && maxSliceDiff(embeddedCtrl, s.Expected) > 0 {
			return embeddedErr, embeddedCtrl
		}
	}
	if len(fallback) == len(s.Expected) {
		return resolveFallbackControl(s.Expected, fallback, cfg, ctrlMaxErr)
	}
	return ctrlMaxErr, nil
}

func resolveEmbeddedControl(expected []float64, rawCtrl []*float64, ctrlMaxErr *float64) (*float64, []float64) {
	validatedCtrl, badCtrl := validateFiniteOutput(rawCtrl)
	if badCtrl != 0 {
		return ctrlMaxErr, nil
	}
	if ctrlMaxErr == nil {
		if mx := maxSliceDiff(validatedCtrl, expected); mx > 0 {
			ctrlMaxErr = &mx
		}
	}
	return ctrlMaxErr, validatedCtrl
}

func resolveFallbackControl(expected, fallbackCtrl []float64, cfg map[string]any, ctrlMaxErr *float64) (*float64, []float64) {
	if ctrlMaxErr == nil && cfgFloat(cfg, "max_error_ratio", 0) > 0 {
		if mx := maxSliceDiff(fallbackCtrl, expected); mx > 0 {
			ctrlMaxErr = &mx
		}
	}
	return ctrlMaxErr, fallbackCtrl
}

func (s *screenRun) rememberControlOracle(caseID int, ctrlOut []float64) {
	if len(ctrlOut) == 0 {
		return
	}
	if s.ctrlOracleOut == nil {
		s.ctrlOracleOut = make(map[int][]float64)
	}
	s.ctrlOracleOut[caseID] = ctrlOut
}

func (s *screenRun) recordFreshControlOracle(caseID int, oraclePath string) (string, []float64) {
	digest, ctrlOut := ExtractOracleControl(oraclePath)
	s.rememberControlOracle(caseID, ctrlOut)
	return digest, ctrlOut
}

func (s *screenRun) auditCandidateOracle(caseID int, oraclePath string) {
	cfg, rep := &s.cfg, &s.rep
	if oraclePath == "" || cfg.Verifier == nil {
		return
	}
	oa, oerr := AuditOracleSample(cfg.Verifier, oraclePath, cfg.OracleConfig, s.ctrlOracleOut[caseID])
	if oerr != nil {
		oa = OracleAuditResult{Reasons: []string{"oracle sample unreadable: " + oerr.Error()}}
	}
	if rep.OracleAudits == nil {
		rep.OracleAudits = map[int]OracleAuditResult{}
	}
	rep.OracleAudits[caseID] = oa
	if !oa.Passed {
		s.t1Rejected = true
		rep.ErrorStage = "oracle"
		rep.DiagnosticTrace = joinReasons(oa.Reasons)
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 framework oracle rejected case=%d: %s", caseID, joinReasons(oa.Reasons))
	}
}
