package search

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
