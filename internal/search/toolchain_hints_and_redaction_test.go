package search

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestAgentResultStripsSealedFullReportPathAndEmitsToolchainHints(t *testing.T) {
	t.Parallel()

	// 1. agentResult must strip sealed .karsi full_report_path on both passing and failing quick payloads.
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{
			name: "passing_quick",
			raw:  `{"passed":true,"verdict":"PASS_FASTER","case_us":"1:12us","full_report_path":"/tmp/.karsi/campaigns/c1/eval/full_report.json","worst_cases":[{"id":1,"correct":true,"us":12}]}`,
		},
		{
			name: "failing_quick",
			raw:  `{"passed":false,"verdict":"FAIL_CHECK","reason":"max diff 0.4","full_report_path":"/tmp/.karsi/campaigns/c1/eval/full_report.json","worst_cases":[{"id":1,"correct":false,"us":12}]}`,
		},
	} {
		got := string(agentResult(json.RawMessage(tc.raw)))
		if strings.Contains(got, "full_report_path") || strings.Contains(got, "/.karsi/") {
			t.Fatalf("%s leaked sealed full_report_path to agent view: %s", tc.name, got)
		}
		if !strings.Contains(got, `"verdict"`) {
			t.Fatalf("%s lost verdict field after sanitization: %s", tc.name, got)
		}
	}

	// 2. Pure eager PyTorch baseline (no parent IR) + candidate lowered IR -> single-target diag_ir hint.
	campDir := t.TempDir()
	wsDir := t.TempDir()
	candSHA := "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
	candCache := filepath.Join(campDir, "eval", "shared-caches", "cache-"+candSHA[:16])
	if err := os.MkdirAll(candCache, 0o755); err != nil {
		t.Fatal(err)
	}
	candIRFile := filepath.Join(candCache, "attn_kernel.ttgir")
	if err := os.WriteFile(candIRFile, []byte("module { tt.func public @attn_kernel() { tt.return } }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	o := &openCampaign{
		Ledger:   &campaign.Ledger{ID: "c-eager", Dir: campDir},
		contract: store.CampaignContract{BaselineSHA256: "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"},
		baseline: filepath.Join(campDir, "baseline.py"),
		workFile: filepath.Join(wsDir, "kernel.py"),
	}
	slowerSub := store.Submission{
		ID:           "s0001",
		CampaignID:   "c-eager",
		Purpose:      campaign.PurposeQuick,
		State:        "done",
		ParentID:     "root",
		SourceSHA256: candSHA,
		Family:       "pipeline_prefetch",
		ResultJSON:   `{"verdict":"PASS_SLOWER","stage":"T1"}`,
	}
	hints := buildSubmissionHintsWithContext(o, slowerSub, nil, []store.Submission{slowerSub}, false)
	joinedHints := strings.Join(hints, "\n")
	if !strings.Contains(joinedHints, "diag_ir(path=") || strings.Contains(joinedHints, "control_path=") {
		t.Fatalf("expected single-target diag_ir hint without control_path when baseline has no IR, got:\n%s", joinedHints)
	}

	// 3. Zero-spill candidate hitting occupancy_cliff without cached IR -> diag_resource_diff hint using candidate refs.
	occSHA := "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
	occSub := store.Submission{
		ID:           "s0002",
		CampaignID:   "c-eager",
		Purpose:      campaign.PurposeQuick,
		State:        "done",
		ParentID:     "root",
		SourceSHA256: occSHA,
		Family:       "tile_widen",
		ResultJSON:   `{"verdict":"PASS_SLOWER","stage":"T1","n_regs":96,"n_spills":0,"occupancy_cliff":"96 regs drops active waves from 8 to 4"}`,
	}
	occHints := strings.Join(buildSubmissionHintsWithContext(o, occSub, nil, []store.Submission{occSub}, false), "\n")
	if !strings.Contains(occHints, `diag_resource_diff(candidate_path="s0002", control_path="root")`) {
		t.Fatalf("expected candidate-ref diag_resource_diff hint on occupancy_cliff, got:\n%s", occHints)
	}

	// 4. Consecutive zero-GPU T0 static rejections -> lint_and_check_patch dry-run hint.
	t0First := store.Submission{
		ID:         "s0003",
		CampaignID: "c-eager",
		Purpose:    campaign.PurposeQuick,
		State:      "done",
		ParentID:   "root",
		ZeroGPUT0:  true,
		ResultJSON: `{"verdict":"REJECTED_T0","stage":"T0"}`,
	}
	t0Second := store.Submission{
		ID:         "s0004",
		CampaignID: "c-eager",
		Purpose:    campaign.PurposeQuick,
		State:      "done",
		ParentID:   "root",
		ZeroGPUT0:  true,
		ResultJSON: `{"verdict":"REJECTED_T0","stage":"T0"}`,
	}
	t0Hints := strings.Join(buildSubmissionHintsWithContext(o, t0Second, nil, []store.Submission{t0First, t0Second}, false), "\n")
	if !strings.Contains(t0Hints, "lint_and_check_patch(") || !strings.Contains(t0Hints, "autofix=true") {
		t.Fatalf("expected lint_and_check_patch autofix hint after consecutive T0 rejects, got:\n%s", t0Hints)
	}

	// 5. Zero-spill structural GAIN with tunable knobs -> watermark-throttled campaign_sweep(mode="knobs") hint.
	winSHA := "9999888877776666555544443333222211110000ffffeeeeddddccccbbbbaaaa"
	sourcesDir := filepath.Join(campDir, "sources")
	if err := os.MkdirAll(sourcesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	knobKernel := "import triton\nBLOCK_M = 64\nBLOCK_N = 64\nNUM_WARPS = 4\n"
	if err := os.WriteFile(o.SourcePath(winSHA, ".py"), []byte(knobKernel), 0o644); err != nil {
		t.Fatal(err)
	}
	winSub := store.Submission{
		ID:           "s0005",
		CampaignID:   "c-eager",
		Purpose:      campaign.PurposeScore,
		State:        "done",
		ParentID:     "root",
		SourceSHA256: winSHA,
		SourceExt:    ".py",
		ResultJSON:   `{"verdict":"GAIN","accepted":true,"n_spills":0}`,
	}
	due := throttleKnobSweepHint(o, winSub, false, CampaignBudget{})
	if hint := strings.Join(textsOf(due), ""); !strings.Contains(hint, `campaign_sweep(parent="s0005", mode="knobs", promote=true)`) {
		t.Fatalf("expected post-GAIN knob sweep hint, got %q", hint)
	}
	markShown(o.Dir, []string{"a hint", "b hint", "c hint"}, due)
	if again := throttleKnobSweepHint(o, winSub, false, CampaignBudget{}); len(again) != 1 {
		t.Fatalf("the agent never got the hint, but it is gone: %v", again)
	}
	markShown(o.Dir, textsOf(due), due)
	if second := throttleKnobSweepHint(o, winSub, false, CampaignBudget{}); len(second) != 0 {
		t.Fatalf("expected watermark to suppress duplicate knob sweep hint for same champion, got %v", second)
	}
}
