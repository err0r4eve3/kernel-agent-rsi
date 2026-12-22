package funnel

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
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
