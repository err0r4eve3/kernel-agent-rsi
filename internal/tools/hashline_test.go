package tools

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestHashlineToolsRoundTripAndDriftReject(t *testing.T) {
	src := strings.Join([]string{
		"__global__ void scale_k(float* out, int n) {",
		"    int i = blockIdx.x * blockDim.x + threadIdx.x;",
		"    if (i < n) out[i] *= 2.0f;",
		"}",
	}, "\n")

	binPath, err := verify.DiscoverBinary("")
	if err != nil {
		t.Fatalf("verify.DiscoverBinary: %v", err)
	}
	verifier, err := verify.NewClient(binPath)
	if err != nil {
		t.Fatalf("verify.NewClient(%s): %v", binPath, err)
	}
	defer verifier.Close()

	reg := NewBuiltinRegistry(BuiltinConfig{
		Verifier: verifier,
		SourceProvider: func() SourceSnapshot {
			return SourceSnapshot{ParentSource: src, FilePath: "kernel.cu"}
		},
	})

	// 1. Read anchored lines via read_hashlines tool.
	readRes := reg.Dispatch(context.Background(), "read_hashlines", json.RawMessage(`{"start_line":2,"end_line":3}`))
	if !readRes.OK {
		t.Fatalf("read_hashlines failed: %s", readRes.Error)
	}
	readMap := readRes.Data.(map[string]any)
	linesStr := readMap["lines"].(string)
	if !strings.Contains(linesStr, "2#") || !strings.Contains(linesStr, "3#") {
		t.Fatalf("unexpected read_hashlines output: %q", linesStr)
	}

	// 2. Apply valid hashline swap through lint_and_check_patch (runs real T0 karsi-verify lint when built).
	h3 := patch.ComputeLineHash("    if (i < n) out[i] *= 2.0f;")
	argsGood, _ := json.Marshal(map[string]any{
		"hashline_edits": []map[string]any{
			{
				"op":         "swap",
				"start_line": 3,
				"start_hash": h3,
				"content":    "    if (i < n) out[i] *= 4.0f;",
			},
		},
	})
	goodRes := reg.Dispatch(context.Background(), "lint_and_check_patch", argsGood)
	if !goodRes.OK {
		t.Fatalf("lint_and_check_patch failed: %s", goodRes.Error)
	}
	goodMap := goodRes.Data.(map[string]any)
	if ok, _ := goodMap["ok"].(bool); !ok {
		t.Fatalf("expected valid hashline edit to succeed, got %+v", goodMap)
	}
	if lp, _ := goodMap["lint_passed"].(bool); !lp {
		t.Fatalf("expected T0 lint_passed=true, got %+v", goodMap)
	}

	// 3. Stale hash must be rejected loudly with actual hash and nearby line hint.
	h2Actual := patch.ComputeLineHash("    int i = blockIdx.x * blockDim.x + threadIdx.x;")
	argsBad, _ := json.Marshal(map[string]any{
		"hashline_edits": []map[string]any{
			{
				"op":         "swap",
				"start_line": 2,
				"start_hash": h3,
				"content":    "    int i = 0;",
			},
		},
	})
	badRes := reg.Dispatch(context.Background(), "lint_and_check_patch", argsBad)
	if !badRes.OK {
		t.Fatalf("unexpected dispatch error on bad hashline call: %s", badRes.Error)
	}
	badMap := badRes.Data.(map[string]any)
	if ok, _ := badMap["ok"].(bool); ok {
		t.Fatalf("expected stale hash edit to be rejected, got %+v", badMap)
	}
	mErrs, _ := badMap["match_errors"].([]string)
	if len(mErrs) == 0 ||
		!strings.Contains(mErrs[0], "hash mismatch") ||
		!strings.Contains(mErrs[0], "actual "+h2Actual) ||
		!strings.Contains(mErrs[0], "hint: hash "+h3+" found at line 3") {
		t.Fatalf("expected detailed hash mismatch with actual hash & hint, got %+v", badMap)
	}

	// 4. Verify real T0 KP16 catches bad async copy via hashline_edits.
	t.Run("kp16_real_verifier", func(t *testing.T) {
		argsKP16, _ := json.Marshal(map[string]any{
			"hashline_edits": []map[string]any{
				{
					"op":         "swap",
					"start_line": 3,
					"start_hash": h3,
					"content":    "    __pipeline_memcpy_async(out, out, 16);",
				},
			},
		})
		kpRes := reg.Dispatch(context.Background(), "lint_and_check_patch", argsKP16)
		if !kpRes.OK {
			t.Fatalf("kp16 hashline dispatch failed: %s", kpRes.Error)
		}
		kpMap := kpRes.Data.(map[string]any)
		if ok, _ := kpMap["ok"].(bool); ok {
			t.Fatalf("expected KP16 to reject unpaired async copy, got %+v", kpMap)
		}
		if lp, _ := kpMap["lint_passed"].(bool); lp {
			t.Fatalf("expected lint_passed=false for KP16 violation, got %+v", kpMap)
		}
		rawKP, _ := json.Marshal(kpMap)
		if !strings.Contains(string(rawKP), "KP16") {
			t.Fatalf("expected KP16 diagnostic rule in lint output, got %s", rawKP)
		}
	})
}
