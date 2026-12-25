package tools

import (
	"context"
	"encoding/json"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const testWarp64Kernel = `// KARSI-PROTECTED-BEGIN
constexpr float kAtol = 1e-3f;
// KARSI-PROTECTED-END

// KARSI-EDITABLE-BEGIN
__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}
// KARSI-EDITABLE-END
`

func TestLintAndCheckPatchMatchesAndGuards(t *testing.T) {
	// 1. Exact match passes without verifier.
	res := LintAndCheckPatch(nil, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Edits: []patch.EditOp{{
			Search:  "val += __shfl_xor_sync(0xffffffff, val, 16);",
			Replace: "val += __shfl_xor_sync(0xffffffffffffffffULL, val, 32);\n    val += __shfl_xor_sync(0xffffffffffffffffULL, val, 16);",
		}},
	})
	if !res.OK || !res.ExactOK || !res.WSOK || !res.ProtectedOK || !res.DelimiterOK {
		t.Fatalf("expected exact patch OK, got %+v", res)
	}

	// 2. Whitespace-tolerant match sets ExactOK=false, WSOK=true, OK=true.
	wsRes := LintAndCheckPatch(nil, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Edits: []patch.EditOp{{
			Search:  "      val += __shfl_xor_sync(0xffffffff, val, 16);",
			Replace: "    val += __shfl_xor_sync(0xffffffffffffffffULL, val, 16);",
		}},
	})
	if !wsRes.OK || wsRes.ExactOK || !wsRes.WSOK {
		t.Fatalf("expected ws-tolerant match OK with ExactOK=false, got %+v", wsRes)
	}

	// 3. Missing search target returns NearestSnippet.
	miss := LintAndCheckPatch(nil, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Edits: []patch.EditOp{{
			Search:  "val += __shfl_xor_sync(0xffff0000, val, 99);",
			Replace: "val = 0;",
		}},
	})
	if miss.OK || miss.WSOK || !strings.Contains(miss.NearestSnippet, "__shfl_xor_sync") {
		t.Fatalf("expected mismatch with NearestSnippet, got %+v", miss)
	}

	// 4. Protected region edit must be rejected.
	prot := LintAndCheckPatch(nil, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Edits: []patch.EditOp{{
			Search:  "constexpr float kAtol = 1e-3f;",
			Replace: "constexpr float kAtol = 1.0f;",
		}},
	})
	if prot.OK || prot.ProtectedOK {
		t.Fatalf("expected protected edit rejected, got %+v", prot)
	}

	// 5. Delimiter imbalance must be caught.
	badDelim := LintAndCheckPatch(nil, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Edits: []patch.EditOp{{
			Search:  "return val;",
			Replace: "return (val;",
		}},
	})
	if badDelim.OK || badDelim.DelimiterOK {
		t.Fatalf("expected delimiter imbalance rejected, got %+v", badDelim)
	}
}

func TestLintAndCheckPatchRealVerifierWarp64(t *testing.T) {
	bin, err := verify.DiscoverBinary("")
	if err != nil {
		t.Skipf("karsi-verify binary unavailable: %v", err)
	}
	v, err := verify.NewClient(bin)
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	w64 := uint64(64)
	policy := &verify.PreflightPolicy{TargetWarpSize: &w64, StrictPortability: true}

	// Still has 32-lane mask + missing offset=32 -> must fail lint with KP11/KP12.
	bad := LintAndCheckPatch(v, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Policy:       policy,
		Edits: []patch.EditOp{{
			Search:  "return val;",
			Replace: "return val + 0.0f;",
		}},
	})
	if bad.OK || bad.LintPassed || bad.ErrorCount < 2 {
		t.Fatalf("expected warp64 lint failure, got %+v", bad)
	}

	// Full warp64 fix -> 0 errors.
	fixed := LintAndCheckPatch(v, LintPatchRequest{
		ParentSource: testWarp64Kernel,
		FilePath:     "k.cu",
		Policy:       policy,
		Edits: []patch.EditOp{{
			Search: `    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);`,
			Replace: `    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(~0ULL, val, offset);
    }`,
		}},
	})
	if !fixed.OK || !fixed.LintPassed || fixed.ErrorCount != 0 {
		t.Fatalf("expected warp64 fix to pass lint, got %+v", fixed)
	}
}

func TestRegistrySchemasAndDispatch(t *testing.T) {
	tracker := &SessionTracker{}
	reg := NewBuiltinRegistry(BuiltinConfig{
		SourceProvider: func() SourceSnapshot {
			return SourceSnapshot{ParentSource: testWarp64Kernel, FilePath: "k.cu"}
		},
		OnPatchChecked: tracker.Record,
	})
	if len(reg.openAITools("lint_and_check_patch", "code_slice")) != 2 {
		t.Fatalf("expected 2 OpenAI tools exported")
	}
	if len(reg.MCPTools()) < 3 {
		t.Fatalf("expected >=3 MCP tools exported")
	}

	res := reg.Dispatch(context.Background(), "lint_and_check_patch", json.RawMessage(`{"edits":[{"search":"return val;","replace":"return val;"}]}`))
	if !res.OK {
		t.Fatalf("dispatch lint_and_check_patch failed: %+v", res)
	}
	calls, passed, _, _, _ := tracker.snapshot()
	if calls != 1 || !passed {
		t.Fatalf("expected tracker calls=1 passed=true, got %d %v", calls, passed)
	}

	sres := reg.Dispatch(context.Background(), "code_slice", json.RawMessage(`{"symbol":"warp_reduce_sum","max_bytes":1200}`))
	if !sres.OK || !strings.Contains(sres.RawJSON, "warp_reduce_sum") {
		t.Fatalf("dispatch code_slice failed: %+v", sres)
	}
}

func TestLowerTriangularImports(t *testing.T) {
	out, err := exec.Command("go", "list", "-f", "{{.Imports}}", ".").Output()
	if err != nil {
		t.Fatalf("go list: %v", err)
	}
	imports := string(out)
	for _, forbidden := range []string{
		"internal/gateway",
		"internal/orchestrate",
		"internal/search",
		"internal/relay",
		"internal/mcp",
		"/cmd/",
	} {
		if strings.Contains(imports, forbidden) {
			t.Fatalf("L1 internal/tools must not import %s (imports: %s)", forbidden, imports)
		}
	}
}

func TestHWGetAndRecordToolsWithProvenance(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(filepath.Join(t.TempDir(), ".karsi-memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	reg := NewBuiltinRegistry(BuiltinConfig{
		Verifier:           vc,
		Memory:             mem,
		PublicHardwareDirs: []string{filepath.Join("..", "..", "hardware", "profiles")},
	})

	// Verified write without episode_id or raw_evidence must fail.
	bad := reg.Dispatch(context.Background(), "hw_record", json.RawMessage(`{
		"profile_id": "test-gpu",
		"kind": "metric",
		"key": "ceiling.copy_bandwidth_gbps",
		"value": 800,
		"unit": "GB/s",
		"status": "verified"
	}`))
	if bad.OK {
		t.Fatalf("expected verified hw_record without evidence to fail: %+v", bad)
	}

	// Providing raw_evidence auto-archives an L2 benchmark episode and succeeds.
	good := reg.Dispatch(context.Background(), "hw_record", json.RawMessage(`{
		"profile_id": "test-gpu",
		"kind": "metric",
		"key": "ceiling.copy_bandwidth_gbps",
		"value": 842.5,
		"unit": "GB/s",
		"status": "verified",
		"raw_evidence": "copy_bandwidth_gbps=842.5 GB/s"
	}`))
	if !good.OK || !strings.Contains(good.RawJSON, "842.5") {
		t.Fatalf("expected hw_record with raw_evidence to succeed: %+v", good)
	}

	getRes := reg.Dispatch(context.Background(), "hw_get", json.RawMessage(`{"profile_id":"rx7900xtx-gfx1100"}`))
	if !getRes.OK || !strings.Contains(getRes.RawJSON, "rx7900xtx-gfx1100") || !strings.Contains(getRes.RawJSON, "960") {
		t.Fatalf("expected hw_get to load public seed rx7900xtx-gfx1100: %+v", getRes)
	}

	strictMiss := reg.Dispatch(context.Background(), "hw_get", json.RawMessage(`{"arch":"gfx1100","device_name":"Radeon PRO W7900","strict":true}`))
	if strictMiss.OK {
		t.Fatalf("expected strict hw_get miss for W7900 vs RX 7900 XTX to fail loudly: %+v", strictMiss)
	}

	kbs, err := kb.Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatalf("kb.Load: %v", err)
	}
	kbReg := NewBuiltinRegistry(BuiltinConfig{Verifier: vc, KB: kbs})
	kbSearch := kbReg.Dispatch(context.Background(), "kb_search", json.RawMessage(`{"query":"WMMA VGPR","arch":"gfx1100","wave_mode":"wave32","index_only":true}`))
	if !kbSearch.OK || !strings.Contains(kbSearch.RawJSON, "index_catalog") || !strings.Contains(kbSearch.RawJSON, "karsi::amd.gfx1100.wmma.vgpr-cliff") {
		t.Fatalf("expected kb_search index_only to include curated gfx1100 card: %+v", kbSearch)
	}
	kbGet := kbReg.Dispatch(context.Background(), "kb_get", json.RawMessage(`{"id":"karsi::amd.gfx1100.wmma.vgpr-cliff"}`))
	if !kbGet.OK || !strings.Contains(kbGet.RawJSON, "1536 VGPRs") {
		t.Fatalf("expected kb_get to return full untruncated curated card: %+v", kbGet)
	}

	w64 := uint64(64)
	afReg := NewBuiltinRegistry(BuiltinConfig{
		Verifier:       vc,
		DefaultAutoFix: true,
		AllowWholeFile: true,
		Policy:         &verify.PreflightPolicy{TargetWarpSize: &w64},
	})
	afRes := afReg.Dispatch(context.Background(), "lint_and_check_patch", json.RawMessage(`{
		"file_path": "k.cu",
		"candidate_source": "__device__ float warp_sum(float v) {\n  v += __shfl_down_sync(0xffffffffu, v, 16);\n  return uint32_t(v);\n}\n",
		"diagnostic": "k.cu:3:10: error: unknown type name 'uint32_t'"
	}`))
	if !afRes.OK || !strings.Contains(afRes.RawJSON, `"autofixed":true`) {
		t.Fatalf("expected DefaultAutoFix + diagnostic + Policy.TargetWarpSize=64 to autofix shuffle mask and stdint.h: %+v", afRes)
	}
}

type captureFrictionOps struct {
	got       CampaignFrictionArgs
	gotFinish CampaignFinishArgs
	gotSweep  CampaignSweepArgs
}

func (c *captureFrictionOps) Start(context.Context, CampaignStartArgs) (any, error) { return nil, nil }
func (c *captureFrictionOps) Next(context.Context, CampaignNextArgs) (any, error)   { return nil, nil }
func (c *captureFrictionOps) Submit(context.Context, CampaignSubmitArgs) (any, error) {
	return nil, nil
}
func (c *captureFrictionOps) RestoreParent(context.Context, CampaignRestoreArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (c *captureFrictionOps) Sweep(_ context.Context, a CampaignSweepArgs) (any, error) {
	c.gotSweep = a
	return map[string]any{"ok": true}, nil
}
func (c *captureFrictionOps) Result(context.Context, CampaignResultArgs) (any, error) {
	return nil, nil
}
func (c *captureFrictionOps) Finish(_ context.Context, a CampaignFinishArgs) (any, error) {
	c.gotFinish = a
	return map[string]any{"ok": true}, nil
}
func (c *captureFrictionOps) ObserveToolError(context.Context, string, string, string) string {
	return ""
}
func (c *captureFrictionOps) Friction(_ context.Context, a CampaignFrictionArgs) (any, error) {
	c.got = a
	return map[string]any{"accepted_kind": a.Kind, "pattern": a.Pattern}, nil
}

func TestCampaignFrictionRegistryAcceptsUnknownKindAndSymptomFields(t *testing.T) {
	reg := NewRegistry()
	ops := &captureFrictionOps{}
	RegisterCampaignTools(reg, ops, nil)
	res := reg.Dispatch(context.Background(), "campaign_friction", json.RawMessage(`{
		"kind": "tool_bug",
		"pattern": "eval.slow-loader",
		"text": "loader runs before syntax check",
		"evidence": "eval.py:14",
		"tried": "campaign_submit(purpose=quick)",
		"workaround": "ran py_compile locally"
	}`))
	if !res.OK {
		t.Fatalf("Registry.Dispatch rejected unknown kind or symptom fields: %+v", res)
	}
	if ops.got.Kind != "tool_bug" || ops.got.Pattern != "eval.slow-loader" || ops.got.Tried == "" || ops.got.Workaround == "" {
		t.Fatalf("unexpected decoded args: %+v", ops.got)
	}

	schemas := make(map[string]map[string]any)
	for _, td := range reg.MCPTools() {
		name, _ := td["name"].(string)
		if is, ok := td["inputSchema"].(map[string]any); ok {
			if props, ok := is["properties"].(map[string]any); ok {
				schemas[name] = props
			}
		}
	}
	for _, toolName := range []string{"campaign_finish", "campaign_sweep"} {
		if schemas[toolName]["wait_seconds"] == nil {
			t.Fatalf("%s schema missing wait_seconds: %+v", toolName, schemas[toolName])
		}
	}

	finRes := reg.Dispatch(context.Background(), "campaign_finish", json.RawMessage(`{"wait_seconds":45}`))
	if !finRes.OK || ops.gotFinish.WaitSeconds == nil || *ops.gotFinish.WaitSeconds != 45 {
		t.Fatalf("campaign_finish wait_seconds decode failed: res=%+v got=%+v", finRes, ops.gotFinish)
	}
	swRes := reg.Dispatch(context.Background(), "campaign_sweep", json.RawMessage(`{"mode":"knobs","wait_seconds":60}`))
	if !swRes.OK || ops.gotSweep.WaitSeconds == nil || *ops.gotSweep.WaitSeconds != 60 {
		t.Fatalf("campaign_sweep wait_seconds decode failed: res=%+v got=%+v", swRes, ops.gotSweep)
	}
}
