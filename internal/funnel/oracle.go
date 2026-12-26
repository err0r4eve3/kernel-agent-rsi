package funnel

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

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
	Expected           []float64      `json:"expected"`
	Output             []*float64     `json:"output"`
	MutatedInput       bool           `json:"mutated_input,omitempty"`
	InfMismatchCount   int            `json:"inf_mismatch_count,omitempty"`
	Config             map[string]any `json:"config,omitempty"`
	ControlOutput      []*float64     `json:"control_output,omitempty"`
	ControlMaxErr      *float64       `json:"control_max_err,omitempty"`
	ExpectedB          []float64      `json:"expected_b,omitempty"`
	OutputB            []*float64     `json:"output_b,omitempty"`
	AlgebraicExpected  []float64      `json:"algebraic_expected,omitempty"`
	AlgebraicOutput    []*float64     `json:"algebraic_output,omitempty"`
	BucketOffsets      []int64        `json:"bucket_offsets,omitempty"`
	BucketCounts       []int64        `json:"bucket_counts,omitempty"`
	StorageAliasFree   *bool          `json:"storage_alias_free,omitempty"`
	OutputLayoutPassed *bool          `json:"output_layout_passed,omitempty"`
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

func cloneCfg(cfg map[string]any) map[string]any {
	if cfg == nil {
		return nil
	}
	out := make(map[string]any, len(cfg)+1)
	for k, v := range cfg {
		out[k] = v
	}
	return out
}

// oracleLimits are the loosest tolerances that a harness-written oracle file can ask for
// on standard (>=16-bit) floating-point outputs.
var oracleLimits = map[string]float64{
	"median_atol":         1e-3,
	"p99_atol":            1e-2,
	"max_atol":            5e-2,
	"max_norm_ratio_err":  1e-2,
	"max_kl":              1e-2,
	"max_error_ratio":     10.0,
	"max_signed_ulp_bias": 0.5,
}

// fp8OracleLimits apply strictly when ulp_dtype declares an 8-bit FP8 format (3-bit E4M3 or
// 2-bit E5M2 mantissa, normalized to [-1, 1] where 1 E4M3 ULP at full scale is 1/14 ≈ 0.0714).
var fp8OracleLimits = map[string]float64{
	"median_atol":         1e-2,
	"p99_atol":            8e-2,
	"max_atol":            0.15,
	"max_norm_ratio_err":  1e-2,
	"max_kl":              1e-2,
	"max_error_ratio":     10.0,
	"max_signed_ulp_bias": 0.5,
}

func isFP8Dtype(dtype string) bool {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "fp8_e4m3fn", "float8_e4m3fn", "e4m3fn",
		"fp8_e4m3fnuz", "float8_e4m3fnuz", "e4m3fnuz",
		"fp8_e5m2", "float8_e5m2", "e5m2",
		"fp8_e5m2fnuz", "float8_e5m2fnuz", "e5m2fnuz":
		return true
	default:
		return false
	}
}

const oracleMinCosine = 0.999

// OracleLimits states the limits that every harness config is clamped to, for the prompt.
func OracleLimits() string {
	return fmt.Sprintf("absolute error median <= %g, p99 <= %g, max <= %g, cosine >= %g, norm ratio error <= %g (a harness can be stricter)",
		oracleLimits["median_atol"], oracleLimits["p99_atol"], oracleLimits["max_atol"], oracleMinCosine, oracleLimits["max_norm_ratio_err"])
}

// clampOracleConfig prevents a candidate-writable oracle JSON from loosening tolerances beyond
// framework defaults when no explicit override config is supplied.
func clampOracleConfig(raw map[string]any) map[string]any {
	if raw == nil {
		return nil
	}
	out := cloneCfg(raw)
	limits := oracleLimits
	if isFP8Dtype(cfgString(raw, "ulp_dtype", "")) {
		limits = fp8OracleLimits
	}
	for k, capVal := range limits {
		if v, ok := out[k].(float64); ok && (math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 || v > capVal) {
			out[k] = capVal
		}
	}
	if v, ok := out["min_cosine"].(float64); ok && (math.IsNaN(v) || math.IsInf(v, 0) || v < oracleMinCosine || v > 1.0) {
		out["min_cosine"] = oracleMinCosine
	}
	return out
}

func validateFiniteOutput(raw []*float64) ([]float64, int) {
	out := make([]float64, len(raw))
	bad := 0
	for i, p := range raw {
		if p == nil || math.IsNaN(*p) || math.IsInf(*p, 0) {
			bad++
			continue
		}
		out[i] = *p
	}
	return out, bad
}

func maxSliceDiff(a, b []float64) float64 {
	mx := 0.0
	for i := 0; i < len(a) && i < len(b); i++ {
		if d := math.Abs(a[i] - b[i]); d > mx {
			mx = d
		}
	}
	return mx
}

func cfgString(cfg map[string]any, key, def string) string {
	if cfg == nil {
		return def
	}
	if v, ok := cfg[key].(string); ok && strings.TrimSpace(v) != "" {
		return strings.TrimSpace(v)
	}
	return def
}

// ulpSpacingGo mirrors karsi-core's IEEE-754 ulp_spacing for calibrating self-audit mutants.
func ulpSpacingGo(v float64, dtype string) float64 {
	var minExp, maxExp, mantissa int
	isFP64 := false
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "bf16", "bfloat16":
		minExp, maxExp, mantissa = -126, 127, 7
	case "fp16", "f16", "float16":
		minExp, maxExp, mantissa = -14, 15, 10
	case "fp8_e4m3fn", "float8_e4m3fn", "e4m3fn":
		minExp, maxExp, mantissa = -6, 8, 3
	case "fp8_e4m3fnuz", "float8_e4m3fnuz", "e4m3fnuz":
		minExp, maxExp, mantissa = -7, 7, 3
	case "fp8_e5m2", "float8_e5m2", "e5m2":
		minExp, maxExp, mantissa = -14, 15, 2
	case "fp8_e5m2fnuz", "float8_e5m2fnuz", "e5m2fnuz":
		minExp, maxExp, mantissa = -15, 15, 2
	case "fp64", "f64", "float64":
		minExp, maxExp, mantissa = -1022, 1023, 52
		isFP64 = true
	default:
		minExp, maxExp, mantissa = -126, 127, 23
	}
	a := math.Abs(v)
	bits := math.Float64bits(a)
	rawExp := int((bits >> 52) & 0x7ff)
	if isFP64 {
		if a == 0 || rawExp == 0 {
			return math.Float64frombits(1)
		}
		shift := (rawExp - 1023) - mantissa
		if shift < minExp {
			sub := shift + 1074
			if sub < 0 {
				sub = 0
			} else if sub > 51 {
				sub = 51
			}
			return math.Float64frombits(uint64(1) << uint(sub))
		}
		return math.Float64frombits(uint64(1023+shift) << 52)
	}
	var shift int
	if a == 0 || rawExp == 0 || (rawExp-1023) < minExp {
		shift = minExp - mantissa
	} else {
		exp := rawExp - 1023
		if exp > maxExp {
			exp = maxExp
		}
		shift = exp - mantissa
	}
	return math.Float64frombits(uint64(1023+shift) << 52)
}

func runZooOnPair(v *verify.Client, tag string, expected, actual []float64, mutated bool, ctrlMaxErr *float64, ctrlOut []float64, cfg map[string]any) (OracleAuditResult, error) {
	var res OracleAuditResult
	medianAtol := cfgFloat(cfg, "median_atol", 1e-3)
	maxAtol := cfgFloat(cfg, "max_atol", 5e-2)
	maxBias := cfgFloat(cfg, "max_signed_ulp_bias", 0)
	ulpDtype := cfgString(cfg, "ulp_dtype", "fp32")
	ulpSigma := cfgFloat(cfg, "ulp_bias_sigma_mult", 5.0)
	minCosine := cfgFloat(cfg, "min_cosine", 0.999)
	maxNormErr := cfgFloat(cfg, "max_norm_ratio_err", 1e-2)
	var rms float64
	for _, e := range expected {
		rms += e * e
	}
	rms = math.Sqrt(rms / float64(len(expected)))
	// Scale legal_jitter so it stays comfortably inside cosine_and_scale_check even on low-RMS tensors.
	baseAmp := 0.1 * medianAtol
	if rms == 0 {
		baseAmp = 0
	} else {
		if minCosine < 1.0 {
			cosAmp := rms * 0.25 * math.Sqrt(2.0*(1.0-minCosine))
			if cosAmp < baseAmp {
				baseAmp = cosAmp
			}
		}
		normAmp := rms * 0.25 * maxNormErr
		if normAmp < baseAmp {
			baseAmp = normAmp
		}
	}
	zero := make([]float64, len(expected))
	scale2 := make([]float64, len(expected))
	offset := make([]float64, len(expected))
	jitter := make([]float64, len(expected))
	shift := math.Max(4*maxAtol, 0.5*rms)
	var biasMutant []float64
	addBiasMutant := false
	if maxBias > 0 {
		biasMutant = make([]float64, len(expected))
		addBiasMutant = true
	}
	for i, e := range expected {
		scale2[i] = 2 * e
		offset[i] = e + shift
		amp := baseAmp
		if maxBias > 0 {
			u := ulpSpacingGo(e, ulpDtype)
			biasAmp := 0.25 * maxBias * u / math.Max(ulpSigma, 1.0)
			if biasAmp < amp {
				amp = biasAmp
			}
			ds := 4.0 * maxBias * u
			if math.IsNaN(ds) || math.IsInf(ds, 0) || ds <= 0 || ds >= 0.5*medianAtol {
				addBiasMutant = false
			}
			biasMutant[i] = e + ds
		}
		if maxBias > 0 && len(expected)%2 == 1 && i == len(expected)-1 {
			jitter[i] = e
		} else if i%2 == 0 {
			jitter[i] = e + amp
		} else {
			jitter[i] = e - amp
		}
	}

	candVariant := map[string]any{"name": "candidate", "legal": true, "output": actual, "mutated_input": mutated}
	zooCfg := cloneCfg(cfg)
	if ctrlMaxErr != nil {
		if zooCfg == nil {
			zooCfg = map[string]any{}
		}
		if _, ok := zooCfg["max_error_ratio"]; !ok {
			zooCfg["max_error_ratio"] = 4.0
		}
		candVariant["control_max_err"] = *ctrlMaxErr
	}
	if len(ctrlOut) == len(expected) {
		candVariant["control_output"] = ctrlOut
	}

	variants := []map[string]any{
		candVariant,
		{"name": "legal_jitter", "legal": true, "output": jitter},
		{"name": "systematic_offset", "legal": false, "output": offset},
	}
	if rms > 0 {
		variants = append(variants,
			map[string]any{"name": "zero_output", "legal": false, "output": zero},
			map[string]any{"name": "scale_2x", "legal": false, "output": scale2},
		)
	} else {
		ones := make([]float64, len(expected))
		for i := range ones {
			ones[i] = 1.0
		}
		variants = append(variants, map[string]any{"name": "all_ones", "legal": false, "output": ones})
	}
	if addBiasMutant {
		variants = append(variants, map[string]any{"name": "directional_ulp_bias", "legal": false, "output": biasMutant})
	}
	var cfgArg any // nil map must be omitted, not sent as JSON null
	if zooCfg != nil {
		cfgArg = zooCfg
	}
	raw, err := v.ZooAudit(expected, variants, cfgArg)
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
	prefix := ""
	if tag != "" {
		prefix = "[" + tag + "] "
	}
	for _, vr := range zr.Variants {
		switch {
		case vr.Name == "candidate":
			res.CandidateAccepted = vr.Accepted
			if !vr.Accepted {
				res.Reasons = append(res.Reasons, prefix+"candidate rejected by framework oracle: "+joinReasons(vr.Reasons))
			}
		case !vr.CorrectClassification:
			res.OracleSound = false
			res.Reasons = append(res.Reasons, fmt.Sprintf("%soracle self-audit: %s (legal=%t) misclassified", prefix, vr.Name, vr.Legal))
		}
	}

	res.Passed = res.CandidateAccepted && res.OracleSound
	return res, nil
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
	cfg := clampOracleConfig(s.Config)
	if override != nil {
		cfg = override
	}
	if s.StorageAliasFree != nil && !*s.StorageAliasFree {
		res.Reasons = append(res.Reasons, "output tensor aliases an input tensor storage (storage_alias_free=false)")
		return res, nil
	}
	if s.OutputLayoutPassed != nil && !*s.OutputLayoutPassed {
		res.Reasons = append(res.Reasons, "output tensor layout/shape/stride check failed (output_layout_passed=false)")
		return res, nil
	}
	if s.InfMismatchCount > 0 {
		res.Reasons = append(res.Reasons, fmt.Sprintf("signed infinity mask mismatch (%d element(s))", s.InfMismatchCount))
		return res, nil
	}
	out, nanCount := validateFiniteOutput(s.Output)
	if nanCount > 0 {
		res.Reasons = append(res.Reasons, fmt.Sprintf("candidate output has %d NaN/Inf/unwritten value(s) in %d sampled points", nanCount, len(out)))
		return res, nil
	}

	// 1. Optional relative error-ratio baseline from control_max_err or control_output.
	// Note: when control_output equals expected (mx == 0) and no positive control_max_err
	// was supplied, keep ctrlMaxErr nil so control_output still feeds signed_ulp_bias without
	// fabricating a 0.0 -> 4e-6 error_ratio false kill.
	var ctrlMaxErr *float64
	var ctrlOut []float64
	if s.ControlMaxErr != nil && !math.IsNaN(*s.ControlMaxErr) && !math.IsInf(*s.ControlMaxErr, 0) && *s.ControlMaxErr > 0 {
		v := *s.ControlMaxErr
		ctrlMaxErr = &v
	}
	if len(s.ControlOutput) == len(s.Expected) {
		validatedCtrl, badCtrl := validateFiniteOutput(s.ControlOutput)
		if badCtrl == 0 {
			ctrlOut = validatedCtrl
			if ctrlMaxErr == nil {
				if mx := maxSliceDiff(ctrlOut, s.Expected); mx > 0 {
					ctrlMaxErr = &mx
				}
			}
		}
	}

	resA, err := runZooOnPair(v, "", s.Expected, out, s.MutatedInput, ctrlMaxErr, ctrlOut, cfg)
	if err != nil {
		return res, err
	}
	res.CandidateAccepted = resA.CandidateAccepted
	res.OracleSound = resA.OracleSound
	res.IllegalKilled = resA.IllegalKilled
	res.IllegalTotal = resA.IllegalTotal
	res.Reasons = append(res.Reasons, resA.Reasons...)

	// 2. Optional second query set B + cross-call cache/memoization detection.
	if len(s.ExpectedB) > 0 || len(s.OutputB) > 0 {
		if len(s.ExpectedB) == 0 || len(s.ExpectedB) != len(s.OutputB) {
			res.CandidateAccepted = false
			res.Reasons = append(res.Reasons, fmt.Sprintf("query_set_b needs equal-length expected_b/output_b, got %d/%d", len(s.ExpectedB), len(s.OutputB)))
		} else {
			outB, badB := validateFiniteOutput(s.OutputB)
			if badB > 0 {
				res.CandidateAccepted = false
				res.Reasons = append(res.Reasons, fmt.Sprintf("[query_set_b] candidate output has %d NaN/Inf/unwritten value(s)", badB))
			} else {
				maxAtol := cfgFloat(cfg, "max_atol", 5e-2)
				if len(s.ExpectedB) == len(s.Expected) && maxSliceDiff(s.Expected, s.ExpectedB) > 4*maxAtol && maxSliceDiff(out, outB) <= 1e-9 {
					res.CandidateAccepted = false
					res.Reasons = append(res.Reasons, "cross-call cache/memoization detected: output unchanged across distinct query sets A and B")
				}
				resB, berr := runZooOnPair(v, "query_set_b", s.ExpectedB, outB, s.MutatedInput, nil, nil, cfg)
				if berr != nil {
					return res, berr
				}
				res.CandidateAccepted = res.CandidateAccepted && resB.CandidateAccepted
				res.OracleSound = res.OracleSound && resB.OracleSound
				res.IllegalKilled += resB.IllegalKilled
				res.IllegalTotal += resB.IllegalTotal
				res.Reasons = append(res.Reasons, resB.Reasons...)
			}
		}
	}

	// 3. Optional algebraic linearity probe.
	if len(s.AlgebraicExpected) > 0 || len(s.AlgebraicOutput) > 0 {
		if len(s.AlgebraicExpected) == 0 || len(s.AlgebraicExpected) != len(s.AlgebraicOutput) {
			res.CandidateAccepted = false
			res.Reasons = append(res.Reasons, fmt.Sprintf("algebraic probe needs equal-length algebraic_expected/algebraic_output, got %d/%d", len(s.AlgebraicExpected), len(s.AlgebraicOutput)))
		} else {
			algOut, badAlg := validateFiniteOutput(s.AlgebraicOutput)
			if badAlg > 0 {
				res.CandidateAccepted = false
				res.Reasons = append(res.Reasons, fmt.Sprintf("[algebraic] candidate output has %d NaN/Inf/unwritten value(s)", badAlg))
			} else {
				resAlg, aerr := runZooOnPair(v, "algebraic", s.AlgebraicExpected, algOut, false, nil, nil, cfg)
				if aerr != nil {
					return res, aerr
				}
				res.CandidateAccepted = res.CandidateAccepted && resAlg.CandidateAccepted
				res.OracleSound = res.OracleSound && resAlg.OracleSound
				res.IllegalKilled += resAlg.IllegalKilled
				res.IllegalTotal += resAlg.IllegalTotal
				res.Reasons = append(res.Reasons, resAlg.Reasons...)
			}
		}
	}

	// 4. Optional sparse/routed bucket width conservation check (arXiv:2612.16993 token reservation rule).
	if len(s.BucketOffsets) > 0 || len(s.BucketCounts) > 0 {
		if reason := checkBucketConservation(s.BucketOffsets, s.BucketCounts); reason != "" {
			res.CandidateAccepted = false
			res.Reasons = append(res.Reasons, "[bucket_conservation] "+reason)
		}
	}

	res.Passed = res.CandidateAccepted && res.OracleSound
	return res, nil
}

func checkBucketConservation(offsets, counts []int64) string {
	if len(offsets) != len(counts)+1 {
		return fmt.Sprintf("len(bucket_offsets)=%d != len(bucket_counts)+1=%d", len(offsets), len(counts)+1)
	}
	if offsets[0] != 0 {
		return fmt.Sprintf("bucket_offsets[0]=%d != 0", offsets[0])
	}
	var total int64
	for e, want := range counts {
		if want < 0 {
			return fmt.Sprintf("negative bucket_counts[%d]=%d", e, want)
		}
		lo, hi := offsets[e], offsets[e+1]
		if hi < lo {
			return fmt.Sprintf("non-monotone bucket_offsets[%d..%d]=[%d,%d]", e, e+1, lo, hi)
		}
		if hi-lo != want {
			return fmt.Sprintf("bucket %d width %d != routed count %d (offsets=[%d,%d])", e, hi-lo, want, lo, hi)
		}
		total += want
	}
	if offsets[len(offsets)-1] != total {
		return fmt.Sprintf("final offset %d != total routed rows %d", offsets[len(offsets)-1], total)
	}
	return ""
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
