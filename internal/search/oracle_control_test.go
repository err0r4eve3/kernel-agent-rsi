package search

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestApplyInlineFusedEditsRejectsPureNoopAndAllowsMixedAnchorEdits(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	parentPath := filepath.Join(dir, "baseline.cu")
	candPath := filepath.Join(dir, "work.cu")
	baseSrc := "int a = 1;\nint b = 2;\nreturn a + b;\n"
	if err := os.WriteFile(parentPath, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Pure no-op edit list must still be rejected.
	_, _, _, _, _, err := applyFusedSubmitEdits(
		candPath, "root", parentPath, baseSrc,
		[]patch.EditOp{{Search: "int a = 1;", Replace: "int a = 1;"}},
		"",
	)
	if err == nil || !strings.Contains(err.Error(), "edit[0]: no-op edit (search equals replace)") {
		t.Fatalf("expected pure no-op rejection, got %v", err)
	}

	// 2. Multi-edit submission where edit[0] is an anchor no-op and edit[1] makes a real edit must succeed.
	n, _, _, _, _, err := applyFusedSubmitEdits(
		candPath, "root", parentPath, baseSrc,
		[]patch.EditOp{
			{Search: "int a = 1;", Replace: "int a = 1;"},
			{Search: "int b = 2;", Replace: "int b = 64;"},
		},
		"",
	)
	if err != nil {
		t.Fatalf("expected mixed anchor + real edit to succeed, got %v", err)
	}
	if n != 2 {
		t.Fatalf("applied count = %d, want 2", n)
	}
	gotBytes, rerr := os.ReadFile(candPath)
	if rerr != nil {
		t.Fatal(rerr)
	}
	if string(gotBytes) != "int a = 1;\nint b = 64;\nreturn a + b;\n" {
		t.Fatalf("unexpected resulting source:\n%s", string(gotBytes))
	}

	// 3. Missing anchor in a mixed edit list must still fail patch matching.
	_, _, _, _, _, err = applyFusedSubmitEdits(
		filepath.Join(dir, "work2.cu"), "root", parentPath, baseSrc,
		[]patch.EditOp{
			{Search: "int nonexistent = 99;", Replace: "int nonexistent = 99;"},
			{Search: "int b = 2;", Replace: "int b = 64;"},
		},
		"",
	)
	if err == nil {
		t.Fatalf("expected missing anchor to fail ApplyEdits")
	}
}

func TestQuickAuditOracleOutUsesRecordedControlOracle(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	dir := t.TempDir()
	const n = 256
	expected := make([]float64, n)
	ctrlOut := make([]float64, n)
	for i := 0; i < n; i++ {
		val := 1.0 + float64(i%16)*0.0625
		if i%2 == 1 {
			val = -val
		}
		expected[i] = val
		// ~0.32 fp32 ULP radial offset on GPU baseline
		ulp := math.Ldexp(1.0, -23)
		if val < 0 {
			ctrlOut[i] = val - 0.32*ulp
		} else {
			ctrlOut[i] = val + 0.32*ulp
		}
	}
	writeDoc := func(name string, out []float64) string {
		p := filepath.Join(dir, name)
		b, merr := json.Marshal(map[string]any{
			"expected": expected,
			"output":   out,
			"config": map[string]any{
				"median_atol":         5e-3,
				"p99_atol":            1e-2,
				"max_atol":            5e-2,
				"max_signed_ulp_bias": 0.25,
				"ulp_dtype":           "fp32",
			},
		})
		if merr != nil {
			t.Fatal(merr)
		}
		if werr := os.WriteFile(p, b, 0o644); werr != nil {
			t.Fatal(werr)
		}
		return p
	}
	ctrlOraclePath := writeDoc("ctrl.oracle.json", ctrlOut)
	candOraclePath := writeDoc("cand.oracle.json", ctrlOut)

	r := &optimizeRun{
		cfg:        OptimizeConfig{Verifier: v},
		baselineUs: make(map[int]float64),
	}
	if ok, _ := r.auditOracleOut(candOraclePath); ok {
		t.Fatalf("expected auditOracleOut before baseline recording to reject 0.32 ULP vs FP64 reference")
	}
	us := 10.0
	r.storeBaseline(caseMeasurements{
		route: routeSingle,
		results: map[int]adapter.MeasureResult{
			1: {Correct: true, MedianUs: &us, OracleOutPath: ctrlOraclePath},
		},
	})
	if ok, why := r.auditOracleOut(candOraclePath); !ok {
		t.Fatalf("expected auditOracleOut after storeBaseline to accept baseline-matching candidate, got %s", why)
	}
}
