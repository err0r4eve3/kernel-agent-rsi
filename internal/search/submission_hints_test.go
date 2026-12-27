package search

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestSubmitInlineAblateHintAndIRPathResolution(t *testing.T) {
	dir := t.TempDir()
	candSHA := "aaaaaaaaaaaaaaaa1111111111111111"
	parentSHA := "bbbbbbbbbbbbbbbb2222222222222222"
	o := &openCampaign{
		Ledger: &campaign.Ledger{
			ID:  "camp-hints",
			Dir: dir,
		},
		baseline: filepath.Join(dir, "base.py"),
		contract: store.CampaignContract{BaselineSHA256: parentSHA},
	}

	// 1. Inline ablation rubric hint fires on first trigger and watermark-throttles immediately after.
	allSubs := []store.Submission{
		{ID: "s0001", ParentID: "root", SourceSHA256: parentSHA, Purpose: campaign.PurposeScore, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
		{ID: "s0002", ParentID: "root", SourceSHA256: candSHA, Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
	}
	rubs := rsi.DiagnoseCampaignSubmissionsWithPolicy(allSubs, nil, 3)
	hints1 := throttleSubmitRubricHints(dir, o.baseline, "root", rubs)
	joined1 := strings.Join(hints1, "\n")
	if !strings.Contains(joined1, `purpose="ablate"`) {
		t.Fatalf("expected inline ablate hint on >=2 unrewarded submissions with 0 ablations, got %q", joined1)
	}
	if hints2 := throttleSubmitRubricHints(dir, o.baseline, "root", rubs); len(hints2) != 0 {
		t.Fatalf("expected watermark throttling on immediate repeat, got %v", hints2)
	}

	// 2. Real compiled IR files in eval/shared-caches resolve into concrete diag_ir paths.
	candDir := filepath.Join(dir, "eval", "shared-caches", "cache-"+candSHA[:16])
	parentDir := filepath.Join(dir, "eval", "shared-caches", "cache-"+parentSHA[:16])
	_ = os.MkdirAll(candDir, 0o755)
	_ = os.MkdirAll(parentDir, 0o755)
	candIR := filepath.Join(candDir, "kern.ttgir")
	parentIR := filepath.Join(parentDir, "kern.ttgir")
	_ = os.WriteFile(candIR, []byte("module {}\n"), 0o644)
	_ = os.WriteFile(parentIR, []byte("module {}\n"), 0o644)

	gotHints := buildSubmissionHintsWithContext(o, allSubs[1], CampaignBudget{SubmissionsUsed: 2}, nil, allSubs, false)
	gotJoined := strings.Join(gotHints, "\n")
	if !strings.Contains(gotJoined, "diag_ir(path=") || !strings.Contains(gotJoined, candIR) || !strings.Contains(gotJoined, parentIR) {
		t.Fatalf("expected resolved diag_ir paths on stagnation, got %q", gotJoined)
	}

	// 3. profile=true hint is suppressed on compiler_static when no vendor profiler passed,
	//    and emitted when a vendor profiler is available.
	_ = os.Remove(candIR)
	profSub := store.Submission{
		ID:           "s0003",
		ParentID:     "root",
		SourceSHA256: candSHA,
		Purpose:      campaign.PurposeQuick,
		State:        store.SubmissionDone,
		ResultJSON:   `{"verdict":"PASS_SLOWER_THAN_PARENT","profile":"[resident+static_ir] tier=compiler_static n_regs=64"}`,
	}
	noVendor := strings.Join(buildSubmissionHintsWithContext(o, profSub, CampaignBudget{}, nil, allSubs, false), "\n")
	if strings.Contains(noVendor, "profile=true") {
		t.Fatalf("expected profile=true suppressed when only static_ir ran and no vendor profiler passed, got %q", noVendor)
	}
	withVendor := strings.Join(buildSubmissionHintsWithContext(o, profSub, CampaignBudget{}, nil, allSubs, true), "\n")
	if !strings.Contains(withVendor, "profile=true") {
		t.Fatalf("expected profile=true emitted when vendor profiler is available, got %q", withVendor)
	}
}

func TestDedupSubmissionWireProfile(t *testing.T) {
	prof := "[resident+static_ir] tier=compiler_static n_regs=64 compact hotspot"
	out := SubmissionReply{
		SubmissionView: SubmissionView{
			Result: json.RawMessage(`{"verdict":"GAIN","gain_vs_baseline_pct":12.5,"profile":"` + prof + `"}`),
		},
		HotspotProfile: prof,
		NextState: &SubmissionNextState{
			ParentID:       "s0001",
			HotspotProfile: prof,
		},
	}
	dedupSubmissionWireProfile(&out, false)
	if !strings.Contains(string(out.Result), `"profile"`) {
		t.Fatalf("expected canonical result.profile preserved for ScoreOutcome contract, got %s", out.Result)
	}
	if out.HotspotProfile != "" || out.NextState.HotspotProfile != "" {
		t.Fatalf("expected duplicate HotspotProfile copies stripped, got top=%q next=%q", out.HotspotProfile, out.NextState.HotspotProfile)
	}
	if out.NextState.ProfileTier != "compiler_static" {
		t.Fatalf("expected ProfileTier preserved, got %q", out.NextState.ProfileTier)
	}
	// Explicit profile=true keeps top-level and NextState hotspot fields.
	exp := SubmissionReply{
		SubmissionView: SubmissionView{
			Result: json.RawMessage(`{"verdict":"GAIN","profile":"` + prof + `"}`),
		},
		HotspotProfile: prof,
		NextState: &SubmissionNextState{
			ParentID:       "s0001",
			HotspotProfile: prof,
		},
	}
	dedupSubmissionWireProfile(&exp, true)
	if exp.HotspotProfile == "" || exp.NextState.HotspotProfile == "" {
		t.Fatalf("expected explicit hotspot preserved, got top=%q next=%q", exp.HotspotProfile, exp.NextState.HotspotProfile)
	}
	// A distinct champion hotspot on NextState is preserved even when current result.profile is non-empty.
	diffChamp := SubmissionReply{
		SubmissionView: SubmissionView{
			Result: json.RawMessage(`{"verdict":"REGRESSION","profile":"[resident+static_ir] candidate regressed"}`),
		},
		NextState: &SubmissionNextState{
			ParentID:       "s0001",
			HotspotProfile: "[resident+static_ir] champion hotspot stage1=70%",
		},
	}
	dedupSubmissionWireProfile(&diffChamp, false)
	if diffChamp.NextState.HotspotProfile == "" {
		t.Fatalf("expected distinct champion hotspot on NextState retained")
	}
}

func TestQuickEvalDiagHintPrioritizesPrimaryNumericalFailureOverStridedView(t *testing.T) {
	r := &optimizeRun{
		cfg: OptimizeConfig{Cases: []int{1}},
	}
	// Primary [A] numerical error alongside [strided_view] must point to [A]/[B] first.
	both := r.quickEvalReport(filepath.Join(t.TempDir(), "draft.py"), []int{1}, caseMeasurements{
		results: map[int]adapter.MeasureResult{
			1: {
				Correct:     false,
				ErrorStage:  "check",
				CheckStderr: "output[A]: 2914/8192 elements outside tol | lse[A]: got -1e+30 want 3.87 | [strided_view] canary touched",
			},
		},
	}, nil, "", nil)
	if hint, _ := both["diag_hint"].(string); !strings.Contains(hint, "[A]/[B]") || strings.Contains(strings.ToLower(hint), "non-contiguous [strided_view]") {
		t.Fatalf("expected primary [A]/[B] diag_hint when both [A] and [strided_view] failed, got %q", hint)
	}
	// [strided_view] alone still surfaces the explicit stride hint.
	onlyStrided := r.quickEvalReport(filepath.Join(t.TempDir(), "draft.py"), []int{1}, caseMeasurements{
		results: map[int]adapter.MeasureResult{
			1: {
				Correct:     false,
				ErrorStage:  "check",
				CheckStderr: "[strided_view] output[strided_view] mismatch",
			},
		},
	}, nil, "", nil)
	if hint, _ := onlyStrided["diag_hint"].(string); !strings.Contains(hint, "[strided_view]") {
		t.Fatalf("expected [strided_view] diag_hint when only strided_view failed, got %q", hint)
	}
}

func TestDescribeTensorIncludesNonSyntheticRangeAndRule(t *testing.T) {
	vf := 0.093
	mn, mx := -1.0, 16127.0
	got := describeTensor(adapter.WorkloadTensor{
		Name: "sparse_indices", DType: "int32", Shape: []int64{62, 2048}, Stride: []int64{2048, 1},
		ValidFraction: &vf, ValidRule: "index >= 0", Min: &mn, Max: &mx, SyntheticValues: false,
	})
	if !strings.Contains(got, "index >= 0") || !strings.Contains(got, "range=[-1..16127]") {
		t.Fatalf("expected valid_rule and integer range in describeTensor, got %q", got)
	}
	syn := describeTensor(adapter.WorkloadTensor{
		Name: "q_nope", DType: "bfloat16", Shape: []int64{62, 16, 512},
		Min: &mn, Max: &mx, SyntheticValues: true,
	})
	if strings.Contains(syn, "range=") || !strings.Contains(syn, "(random values)") {
		t.Fatalf("synthetic tensor should keep compact random values tag, got %q", syn)
	}
}

func TestClassifySubmissionBottleneckPrioritizesSpillAndLowOccupancy(t *testing.T) {
	dsaJSON := `{"gpu_event_us":525.0,"physical_roofline_pct":1.27,"profile":"static_ir[_dsa_scan.amdgcn]: ir(amdgcn): bound=REGISTER_OR_SRAM_SPILL ops=1901 spills=114","buckets":[{"bucket":"B0_TINY","speedup_vs_root":32.1,"physical_roofline_pct":0.04},{"bucket":"B3_LARGE","speedup_vs_root":3.1,"physical_roofline_pct":2.0}]}`
	if b, _, _ := classifySubmissionBottleneck(dsaJSON); b != "REGISTER_OR_SRAM_SPILL" {
		t.Fatalf("expected REGISTER_OR_SRAM_SPILL for spilled DSA profile, got %q", b)
	}
	cdroJSON := `{"gpu_event_us":231.1,"n_regs":233,"occupancy_cliff":"REG=233 (13 waves/CU (low occupancy cliff))","physical_roofline_pct":15.39,"buckets":[{"bucket":"B0_TINY","speedup_vs_root":18.15,"physical_roofline_pct":6.03},{"bucket":"B3_LARGE","speedup_vs_root":6.26,"physical_roofline_pct":17.9}]}`
	if b, _, _ := classifySubmissionBottleneck(cdroJSON); b != "LOW_OCCUPANCY_UNDERUTILIZED" {
		t.Fatalf("expected LOW_OCCUPANCY_UNDERUTILIZED for high-VGPR low-roofline CDRO, got %q", b)
	}
}
