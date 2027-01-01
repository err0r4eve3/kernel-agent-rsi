package funnel

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeOracleJSON(t *testing.T, dir, name string, doc map[string]any) string {
	t.Helper()
	b, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestAuditOracleSampleHardenedChecks(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	tmp := t.TempDir()
	expA := make([]float64, 64)
	expB := make([]float64, 64)
	algExp := make([]float64, 64)
	outA := make([]float64, 64)
	outB := make([]float64, 64)
	algOut := make([]float64, 64)
	for i := range expA {
		expA[i] = math.Sin(float64(i)*0.17)*2.0 + 0.5
		expB[i] = math.Cos(float64(i)*0.23)*2.0 - 0.5
		algExp[i] = -expA[i]
		outA[i] = expA[i]
		outB[i] = expB[i]
		algOut[i] = algExp[i]
	}

	cfg := map[string]any{
		"median_atol":        1e-2,
		"p99_atol":           2e-2,
		"max_atol":           5e-2,
		"min_cosine":         0.999,
		"max_norm_ratio_err": 1e-2,
	}

	// 1. Relative error-ratio spike (50x > 10x) rejected even though max_err=5e-3 < max_atol=5e-2.
	spikeA := append([]float64(nil), outA...)
	spikeA[5] += 0.005
	p1 := writeOracleJSON(t, tmp, "ratio_spike.json", map[string]any{
		"expected":        expA,
		"output":          spikeA,
		"control_max_err": 1e-4,
		"config":          cfg,
	})
	r1, err := AuditOracleSample(v, p1, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample ratio_spike: %v", err)
	}
	if r1.Passed || r1.CandidateAccepted || !strings.Contains(strings.Join(r1.Reasons, "; "), "error_ratio=") {
		t.Fatalf("expected error_ratio rejection, got %+v", r1)
	}

	// 2. Cross-call cache / memoization: distinct expected_b but output_b identical to output.
	p2 := writeOracleJSON(t, tmp, "cached_out.json", map[string]any{
		"expected":   expA,
		"output":     outA,
		"expected_b": expB,
		"output_b":   outA,
		"config":     cfg,
	})
	r2, err := AuditOracleSample(v, p2, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample cached_out: %v", err)
	}
	if r2.Passed || r2.CandidateAccepted || !strings.Contains(strings.Join(r2.Reasons, "; "), "cross-call cache") {
		t.Fatalf("expected cross-call cache rejection, got %+v", r2)
	}

	// 3. Algebraic probe mismatch rejected.
	badAlg := append([]float64(nil), outA...) // forgot to negate V
	p3 := writeOracleJSON(t, tmp, "bad_alg.json", map[string]any{
		"expected":           expA,
		"output":             outA,
		"algebraic_expected": algExp,
		"algebraic_output":   badAlg,
		"config":             cfg,
	})
	r3, err := AuditOracleSample(v, p3, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample bad_alg: %v", err)
	}
	if r3.Passed || r3.CandidateAccepted || !strings.Contains(strings.Join(r3.Reasons, "; "), "[algebraic]") {
		t.Fatalf("expected algebraic probe rejection, got %+v", r3)
	}

	// 4. Clean candidate passes all three hardened checks + self-audit.
	goodA := append([]float64(nil), outA...)
	goodA[5] += 0.00015 // 1.5x of ctrl_max=1e-4
	p4 := writeOracleJSON(t, tmp, "good.json", map[string]any{
		"expected":           expA,
		"output":             goodA,
		"control_max_err":    1e-4,
		"expected_b":         expB,
		"output_b":           outB,
		"algebraic_expected": algExp,
		"algebraic_output":   algOut,
		"config":             cfg,
	})
	r4, err := AuditOracleSample(v, p4, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample good: %v", err)
	}
	if !r4.Passed || !r4.CandidateAccepted || !r4.OracleSound {
		t.Fatalf("expected clean candidate to pass all checks, got %+v", r4)
	}
}

func TestAuditOracleSampleSignedUlpBias(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	tmp := t.TempDir()
	n := 128
	expected := make([]float64, n)
	drifted := make([]float64, n)
	jitter := make([]float64, n)
	for i := range expected {
		e := 1.0 + float64(i)*0.008
		expected[i] = e
		drifted[i] = e + 0.002 // well inside median_atol=1e-2, max_atol=5e-2, min_cosine=0.999
		amp := 0.00005
		if i%2 == 0 {
			jitter[i] = e + amp
		} else {
			jitter[i] = e - amp
		}
	}

	cfg := map[string]any{
		"median_atol":         1e-2,
		"p99_atol":            2e-2,
		"max_atol":            5e-2,
		"min_cosine":          0.999,
		"max_norm_ratio_err":  1e-2,
		"max_signed_ulp_bias": 0.05,
		"ulp_bias_sigma_mult": 5.0,
		"ulp_dtype":           "bf16",
	}

	// 1. Directional BF16 drift rejected by signed_ulp_bias, oracle self-audit stays sound.
	p1 := writeOracleJSON(t, tmp, "ulp_drift.json", map[string]any{
		"expected": expected,
		"output":   drifted,
		"config":   cfg,
	})
	r1, err := AuditOracleSample(v, p1, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample ulp_drift: %v", err)
	}
	if r1.Passed || r1.CandidateAccepted || !r1.OracleSound || !strings.Contains(strings.Join(r1.Reasons, "; "), "signed_ulp_bias") {
		t.Fatalf("expected signed_ulp_bias rejection with sound oracle, got %+v", r1)
	}

	// 2. Zero-mean alternating jitter passes with sound oracle.
	p2 := writeOracleJSON(t, tmp, "ulp_jitter.json", map[string]any{
		"expected": expected,
		"output":   jitter,
		"config":   cfg,
	})
	r2, err := AuditOracleSample(v, p2, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample ulp_jitter: %v", err)
	}
	if !r2.Passed || !r2.CandidateAccepted || !r2.OracleSound {
		t.Fatalf("expected zero-mean jitter to pass with sound oracle, got %+v", r2)
	}

	// 3. control_output mode catches directional drift relative to control.
	p3 := writeOracleJSON(t, tmp, "ulp_ctrl_drift.json", map[string]any{
		"expected":       expected,
		"control_output": expected,
		"output":         drifted,
		"config":         cfg,
	})
	r3, err := AuditOracleSample(v, p3, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample ulp_ctrl_drift: %v", err)
	}
	if r3.Passed || r3.CandidateAccepted || !r3.OracleSound || !strings.Contains(strings.Join(r3.Reasons, "; "), "signed_ulp_bias") {
		t.Fatalf("expected control_output signed_ulp_bias rejection, got %+v", r3)
	}

	// 4. control_output mode accepts candidate matching control.
	p4 := writeOracleJSON(t, tmp, "ulp_ctrl_ok.json", map[string]any{
		"expected":       expected,
		"control_output": expected,
		"output":         expected,
		"config":         cfg,
	})
	r4, err := AuditOracleSample(v, p4, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample ulp_ctrl_ok: %v", err)
	}
	if !r4.Passed || !r4.CandidateAccepted || !r4.OracleSound {
		t.Fatalf("expected control-matching candidate to pass, got %+v", r4)
	}
}

func TestAuditOracleSampleLowRmsLegalJitter(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	tmp := t.TempDir()
	n := 256
	expected := make([]float64, n)
	actual := make([]float64, n)
	for i := range expected {
		// Mimics causal_conv1d output scale (rms ~= 0.01) with median_atol=5e-3.
		e := 0.014 * math.Sin(float64(i)*0.31+0.2)
		expected[i] = e
		actual[i] = e + 1e-5*math.Cos(float64(i))
	}
	cfg := map[string]any{
		"median_atol":        5e-3,
		"p99_atol":           2e-2,
		"max_atol":           6e-2,
		"min_cosine":         0.999,
		"max_norm_ratio_err": 1e-2,
	}
	p1 := writeOracleJSON(t, tmp, "low_rms.json", map[string]any{
		"expected": expected,
		"output":   actual,
		"config":   cfg,
	})
	r1, err := AuditOracleSample(v, p1, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample low_rms: %v", err)
	}
	if !r1.Passed || !r1.CandidateAccepted || !r1.OracleSound || r1.IllegalKilled != r1.IllegalTotal {
		t.Fatalf("expected low-RMS causal_conv1d-like oracle to pass soundly, got %+v", r1)
	}

	// All-zero expected tensor must also keep oracle sound (amp=0 when rms=0).
	zeros := make([]float64, 64)
	p2 := writeOracleJSON(t, tmp, "zero_ref.json", map[string]any{
		"expected": zeros,
		"output":   zeros,
		"config":   cfg,
	})
	r2, err := AuditOracleSample(v, p2, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample zero_ref: %v", err)
	}
	if !r2.Passed || !r2.CandidateAccepted || !r2.OracleSound {
		t.Fatalf("expected zero-RMS oracle to pass soundly, got %+v", r2)
	}
}

func TestAuditOracleSampleMantissaTruncationAndBucketConservation(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	f32ToBF16Bits := func(x float32) uint16 {
		bits := math.Float32bits(x)
		lsb := (bits >> 16) & 1
		return uint16((bits + 0x7fff + lsb) >> 16)
	}
	bf16BitsToF64 := func(b uint16) float64 {
		return float64(math.Float32frombits(uint32(b) << 16))
	}

	tmp := t.TempDir()
	n := 1024
	expected := make([]float64, n)
	ctrlOut := make([]float64, n)
	truncB3 := make([]float64, n)
	legalJitter := make([]float64, n)
	rng := uint32(0x20261223)
	ctrlMaxErr := 0.0
	for i := 0; i < n; i++ {
		rng ^= rng << 13
		rng ^= rng >> 17
		rng ^= rng << 5
		mag := float32(0.05) + float32(rng&0xffff)/65535.0*float32(0.40)
		val := mag
		if i%2 == 1 {
			val = -mag
		}
		bRef := f32ToBF16Bits(val)
		ctrlOut[i] = bf16BitsToF64(bRef)
		expected[i] = ctrlOut[i]
		if d := math.Abs(ctrlOut[i] - float64(val)); d > ctrlMaxErr {
			ctrlMaxErr = d
		}
		truncB3[i] = bf16BitsToF64(bRef & 0xfffe)
		step := int32(0)
		switch (rng >> 16) & 7 {
		case 0:
			step = 1
		case 1:
			step = -1
		}
		legalJitter[i] = bf16BitsToF64(uint16(int32(bRef) + step))
	}

	cfg := map[string]any{
		"median_atol":         5e-3,
		"p99_atol":            2e-2,
		"max_atol":            5e-2,
		"min_cosine":          0.999,
		"max_norm_ratio_err":  1e-2,
		"max_error_ratio":     4.0,
		"max_signed_ulp_bias": 0.15,
		"ulp_bias_sigma_mult": 5.0,
		"ulp_dtype":           "bf16",
	}

	// 1. 1-bit bf16 mantissa truncation (b1-b3) is rejected by signed_ulp_bias even on symmetric +/- values.
	pTrunc := writeOracleJSON(t, tmp, "b3_trunc.json", map[string]any{
		"expected":        expected,
		"control_output":  ctrlOut,
		"control_max_err": ctrlMaxErr,
		"output":          truncB3,
		"bucket_offsets":  []int64{0, 0, 1, 64, 129, 192},
		"bucket_counts":   []int64{0, 1, 63, 65, 63},
		"config":          cfg,
	})
	rTrunc, err := AuditOracleSample(v, pTrunc, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample b3_trunc: %v", err)
	}
	if rTrunc.Passed || rTrunc.CandidateAccepted || !rTrunc.OracleSound || !strings.Contains(strings.Join(rTrunc.Reasons, "; "), "signed_ulp_bias") {
		t.Fatalf("expected 1-bit bf16 mantissa truncation to be rejected by signed_ulp_bias, got %+v", rTrunc)
	}

	// 2. Unbiased reduction jitter within 4x baseline error passes all checks including bucket conservation.
	pGood := writeOracleJSON(t, tmp, "good_jitter.json", map[string]any{
		"expected":        expected,
		"control_output":  ctrlOut,
		"control_max_err": ctrlMaxErr,
		"output":          legalJitter,
		"bucket_offsets":  []int64{0, 0, 1, 64, 129, 192},
		"bucket_counts":   []int64{0, 1, 63, 65, 63},
		"config":          cfg,
	})
	rGood, err := AuditOracleSample(v, pGood, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample good_jitter: %v", err)
	}
	if !rGood.Passed || !rGood.CandidateAccepted || !rGood.OracleSound {
		t.Fatalf("expected unbiased reduction jitter to pass, got %+v", rGood)
	}

	// 3. Default 4x error_ratio rejects a 4.5x spike when control_max_err is supplied.
	spike45 := append([]float64(nil), ctrlOut...)
	spike45[0] = expected[0] + 4.5*ctrlMaxErr
	pRatio := writeOracleJSON(t, tmp, "ratio_45x.json", map[string]any{
		"expected":        expected,
		"control_output":  ctrlOut,
		"control_max_err": ctrlMaxErr,
		"output":          spike45,
		"config": map[string]any{
			"median_atol":        5e-3,
			"p99_atol":           2e-2,
			"max_atol":           5e-2,
			"min_cosine":         0.999,
			"max_norm_ratio_err": 1e-2,
		},
	})
	rRatio, err := AuditOracleSample(v, pRatio, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample ratio_45x: %v", err)
	}
	if rRatio.Passed || rRatio.CandidateAccepted || !strings.Contains(strings.Join(rRatio.Reasons, "; "), "error_ratio=") {
		t.Fatalf("expected default 4x error_ratio rejection on 4.5x error spike, got %+v", rRatio)
	}

	// 4. b5/b7 bucket offset off-by-one (monotone + same endpoint 192, but last bucket width != count) is rejected.
	pBadBucket := writeOracleJSON(t, tmp, "b5_bucket.json", map[string]any{
		"expected":        expected,
		"control_output":  ctrlOut,
		"control_max_err": ctrlMaxErr,
		"output":          legalJitter,
		"bucket_offsets":  []int64{0, 0, 1, 64, 130, 192},
		"bucket_counts":   []int64{0, 1, 63, 65, 63},
		"config":          cfg,
	})
	rBucket, err := AuditOracleSample(v, pBadBucket, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample b5_bucket: %v", err)
	}
	if rBucket.Passed || rBucket.CandidateAccepted || !strings.Contains(strings.Join(rBucket.Reasons, "; "), "[bucket_conservation]") {
		t.Fatalf("expected bucket conservation rejection for b5 offset shift, got %+v", rBucket)
	}

	// 5. Supplying control_output == expected without control_max_err must NOT fabricate a 4e-6 error_ratio kill,
	// while still catching 1-bit bf16 mantissa truncation via signed_ulp_bias.
	pNoCtrlErrGood := writeOracleJSON(t, tmp, "no_ctrl_err_good.json", map[string]any{
		"expected":       expected,
		"control_output": ctrlOut,
		"output":         legalJitter,
		"config":         cfg,
	})
	rNoCtrlGood, err := AuditOracleSample(v, pNoCtrlErrGood, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample no_ctrl_err_good: %v", err)
	}
	if !rNoCtrlGood.Passed || !rNoCtrlGood.CandidateAccepted {
		t.Fatalf("expected control_output==expected without control_max_err to pass legal jitter, got %+v", rNoCtrlGood)
	}
	pNoCtrlErrBad := writeOracleJSON(t, tmp, "no_ctrl_err_b3.json", map[string]any{
		"expected":       expected,
		"control_output": ctrlOut,
		"output":         truncB3,
		"config":         cfg,
	})
	rNoCtrlBad, err := AuditOracleSample(v, pNoCtrlErrBad, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample no_ctrl_err_b3: %v", err)
	}
	if rNoCtrlBad.Passed || rNoCtrlBad.CandidateAccepted {
		t.Fatalf("expected control_output==expected without control_max_err to still reject b3 truncation, got %+v", rNoCtrlBad)
	}
}

func TestAuditOracleSampleSignedInfinityMaskParity(t *testing.T) {
	t.Parallel()
	v := newVerifier(t)
	tmp := t.TempDir()
	expected := make([]float64, 64)
	goodOut := make([]float64, 64)
	for i := range expected {
		expected[i] = 1.5 + 0.05*float64(i)
		goodOut[i] = expected[i] + 1e-6
	}
	cfg := map[string]any{
		"median_atol":        1e-3,
		"p99_atol":           1e-2,
		"max_atol":           5e-2,
		"min_cosine":         0.999,
		"max_norm_ratio_err": 1e-2,
	}

	pPass := writeOracleJSON(t, tmp, "topk_filter_inf_ok.json", map[string]any{
		"expected":           expected,
		"output":             goodOut,
		"inf_mismatch_count": 0,
		"config":             cfg,
	})
	rPass, err := AuditOracleSample(v, pPass, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample inf_ok: %v", err)
	}
	if !rPass.Passed || !rPass.CandidateAccepted {
		t.Fatalf("expected matching signed-infinity mask with finite top-k survivors to pass, got %+v", rPass)
	}

	pFail := writeOracleJSON(t, tmp, "topk_filter_inf_bad.json", map[string]any{
		"expected":           expected,
		"output":             goodOut,
		"inf_mismatch_count": 3,
		"config":             cfg,
	})
	rFail, err := AuditOracleSample(v, pFail, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample inf_bad: %v", err)
	}
	if rFail.Passed || rFail.CandidateAccepted || !strings.Contains(strings.Join(rFail.Reasons, "; "), "signed infinity mask mismatch") {
		t.Fatalf("expected inf_mismatch_count > 0 to fail closed, got %+v", rFail)
	}

	pAliasBad := writeOracleJSON(t, tmp, "alias_bad.json", map[string]any{
		"expected":           expected,
		"output":             goodOut,
		"storage_alias_free": false,
		"config":             cfg,
	})
	rAliasBad, err := AuditOracleSample(v, pAliasBad, nil)
	if err != nil || rAliasBad.Passed || rAliasBad.CandidateAccepted || !strings.Contains(strings.Join(rAliasBad.Reasons, ";"), "storage_alias_free") {
		t.Fatalf("expected storage_alias_free=false rejected, got %+v err=%v", rAliasBad, err)
	}

	pLayoutBad := writeOracleJSON(t, tmp, "layout_bad.json", map[string]any{
		"expected":             expected,
		"output":               goodOut,
		"output_layout_passed": false,
		"config":               cfg,
	})
	rLayoutBad, err := AuditOracleSample(v, pLayoutBad, nil)
	if err != nil || rLayoutBad.Passed || rLayoutBad.CandidateAccepted || !strings.Contains(strings.Join(rLayoutBad.Reasons, ";"), "output_layout_passed") {
		t.Fatalf("expected output_layout_passed=false rejected, got %+v err=%v", rLayoutBad, err)
	}
}

func TestAuditOracleSampleFP8MidpointULPvsDialectBias(t *testing.T) {
	t.Parallel()
	v := newVerifier(t)
	tmp := t.TempDir()

	if got := ulpSpacingGo(416.0, "fp8_e4m3fn"); got != 32.0 {
		t.Fatalf("ulpSpacingGo(416, fp8_e4m3fn) = %v, want 32", got)
	}
	if got := ulpSpacingGo(224.0, "fp8_e4m3fnuz"); got != 16.0 {
		t.Fatalf("ulpSpacingGo(224, fp8_e4m3fnuz) = %v, want 16", got)
	}

	// Normalized [-1, 1] E4M3FN quantized sample where 2 midpoint points flip by 1 FP8 ULP (32/448 ≈ 0.0714).
	const n = 256
	expected := make([]float64, n)
	good1ULP := make([]float64, n)
	bad2xBias := make([]float64, n)
	for i := 0; i < n; i++ {
		v0 := -0.95 + 1.90*float64(i)/float64(n-1)
		expected[i] = v0
		good1ULP[i] = v0
		bad2xBias[i] = 0.5 * v0 // fn vs fnuz 1-exponent-bias 2x scale error
	}
	good1ULP[7] = expected[7] - (32.0 / 448.0)
	good1ULP[241] = expected[241] + (32.0 / 448.0)

	fp8Cfg := map[string]any{
		"median_atol":        1e-2,
		"p99_atol":           8e-2,
		"max_atol":           0.15,
		"min_cosine":         0.999,
		"max_norm_ratio_err": 1e-2,
		"ulp_dtype":          "fp8_e4m3fn",
	}

	// 1. Without fp8 ulp_dtype, clampOracleConfig caps max_atol at 0.05 and rejects 0.0714.
	nonFP8Cfg := map[string]any{
		"median_atol":        1e-2,
		"p99_atol":           8e-2,
		"max_atol":           0.15,
		"min_cosine":         0.999,
		"max_norm_ratio_err": 1e-2,
		"ulp_dtype":          "bf16",
	}
	pClamped := writeOracleJSON(t, tmp, "bf16_clamped.json", map[string]any{
		"expected": expected,
		"output":   good1ULP,
		"config":   nonFP8Cfg,
	})
	rClamped, err := AuditOracleSample(v, pClamped, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample bf16_clamped: %v", err)
	}
	if rClamped.Passed || rClamped.CandidateAccepted {
		t.Fatalf("expected non-FP8 ulp_dtype to stay clamped at max_atol=0.05 and reject 0.0714 spike, got %+v", rClamped)
	}

	// 2. With fp8_e4m3fn ulp_dtype, sparse 1-ULP midpoint rounding passes AND self-audit kills all illegal mutants.
	pGoodFP8 := writeOracleJSON(t, tmp, "fp8_good_1ulp.json", map[string]any{
		"expected": expected,
		"output":   good1ULP,
		"config":   fp8Cfg,
	})
	rGoodFP8, err := AuditOracleSample(v, pGoodFP8, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample fp8_good_1ulp: %v", err)
	}
	if !rGoodFP8.Passed || !rGoodFP8.CandidateAccepted || !rGoodFP8.OracleSound {
		t.Fatalf("expected sparse 1-ULP FP8 midpoint rounding to pass with sound oracle, got %+v", rGoodFP8)
	}

	// 3. fn vs fnuz 2x exponent-bias scale error fails strictly.
	pBadBias := writeOracleJSON(t, tmp, "fp8_bad_2x_bias.json", map[string]any{
		"expected": expected,
		"output":   bad2xBias,
		"config":   fp8Cfg,
	})
	rBadBias, err := AuditOracleSample(v, pBadBias, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample fp8_bad_2x_bias: %v", err)
	}
	if rBadBias.Passed || rBadBias.CandidateAccepted {
		t.Fatalf("expected 2x FP8 exponent-bias error to be rejected, got %+v", rBadBias)
	}
}

// The judge lowers a looser limit without a word, so a harness that declares one tells its author a wrong limit.
func TestHarnessesDeclareTheLimitsOfTheJudge(t *testing.T) {
	t.Parallel()
	files, err := filepath.Glob("../../examples/*/*.py")
	if err != nil || len(files) == 0 {
		t.Fatal(err, len(files))
	}
	files = append(files, "../bench/skb_adapter_template.go")
	limit := regexp.MustCompile(`"(median_atol|p99_atol|max_atol)": ([0-9.e-]+)`)
	seen := 0
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasPrefix(filepath.Base(f), "test_") {
			continue
		}
		for _, m := range limit.FindAllSubmatchIndex(raw, -1) {
			key := string(raw[m[2]:m[3]])
			v, err := strconv.ParseFloat(string(raw[m[4]:m[5]]), 64)
			if err != nil {
				t.Fatal(f, err)
			}
			limits := oracleLimits
			if before := raw[max(0, m[0]-300):m[0]]; bytes.Contains(before, []byte("fp8")) {
				limits = fp8OracleLimits
			}
			if seen++; v > limits[key] {
				t.Errorf("%s declares %s=%g, the judge applies %g", f, key, v, limits[key])
			}
		}
	}
	if seen < 9 {
		t.Errorf("found only %d limits, so the pattern no longer fits the harnesses", seen)
	}
}
