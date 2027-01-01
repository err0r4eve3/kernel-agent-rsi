package search

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// The four campaigns fused_qk_rmsnorm and fused_qkv_rope (batch_a, 2026-12-26) ran with the problem spec of
// mla_decode_attention. The baseline could not run there either, but 14 drafts were recorded as broken kernels.
func TestQuickDoesNotBlameADraftForAFaultOfTheBaseline(t *testing.T) {
	t.Parallel()
	const runs = "echo '{\"samples_us\":[10,10,10,10]}'"
	const wrongSpec = "echo \"TypeError: __init__() got an unexpected keyword argument 'nhead'\" >&2; exit 1"
	for name, tc := range map[string]struct{ compile, check string }{
		"compile": {compile: wrongSpec, check: "true"},
		"check":   {compile: `cp "$1" "$2"`, check: wrongSpec},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			control := filepath.Join(dir, "baseline.py")
			mustWrite(t, control, "def run(x):\n    return x\n")
			r, err := openCampaignRun(context.Background(), OptimizeConfig{
				ControlPath:   control,
				Cases:         []int{1, 2},
				DeviceIndices: []int{int(500 + lifecycleDevice.Add(1))},
				OutputDir:     filepath.Join(dir, "out"),
				Adapter:       shellAdapter(t, dir, tc.compile, tc.check, runs),
				Verifier:      searchVerifier(t),
				SkipT0:        true,
			})
			if err != nil {
				t.Fatal(err)
			}
			out, err := r.evalQuick(context.Background(), "def run(x):\n    return x + 0\n", []int{1, 2})
			if !errors.Is(err, adapter.ErrSetup) || !strings.Contains(err.Error(), "nhead") {
				t.Fatalf("outcome = %s, err = %v; want a setup fault that quotes the error of the baseline", out.ResultJSON, err)
			}
		})
	}
}

// A baseline that runs leaves the verdict on the draft.
func TestQuickBlamesADraftThatFailsWhereTheBaselineRuns(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	control := filepath.Join(dir, "baseline.py")
	mustWrite(t, control, "def run(x):\n    return x\n")
	r, err := openCampaignRun(context.Background(), OptimizeConfig{
		ControlPath:   control,
		Cases:         []int{1, 2},
		DeviceIndices: []int{int(500 + lifecycleDevice.Add(1))},
		OutputDir:     filepath.Join(dir, "out"),
		Adapter: shellAdapter(t, dir, `grep -q SYNTAX "$1" && { echo "error: bad syntax" >&2; exit 1; }; cp "$1" "$2"`,
			`grep -q WRONG "$2" && { echo "max_abs_err=0.4" >&2; exit 1; }; true`, "echo '{\"samples_us\":[10,10,10,10]}'"),
		Verifier: searchVerifier(t),
		SkipT0:   true,
	})
	if err != nil {
		t.Fatal(err)
	}
	for src, want := range map[string]string{"SYNTAX\n": `"FAIL_COMPILE"`, "WRONG\n": `"FAIL_CHECK"`} {
		out, err := r.evalQuick(context.Background(), src, []int{1, 2})
		if err != nil || !strings.Contains(out.ResultJSON, want) {
			t.Errorf("%q: outcome = %s, err = %v; want %s", src, out.ResultJSON, err, want)
		}
	}
	if _, err := os.Stat(control); err != nil {
		t.Fatal(err)
	}
}

// A sweep without a baseline gives trials without a speed, so the ledger must say why it has none.
func TestASweepRecordsWhyItsBaselineFailed(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	control := filepath.Join(dir, "baseline.c")
	mustWrite(t, control, "int BLOCK = 64;\nint f(void) { return BLOCK; }\n")
	// The compiler hangs on the source of the baseline only.
	runner := shellAdapter(t, dir, `grep -q "BLOCK = 64" "$1" && sleep 5; cp "$1" "$2"`, "true", "echo '{\"samples_us\":[10,10,10,10]}'")
	specPath := filepath.Join(dir, "spec.json")
	raw, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatal(err)
	}
	mustWrite(t, specPath, strings.Replace(string(raw), "{", `{"compile_timeout_sec":1,`, 1))
	vc := searchVerifier(t)
	svc := &CampaignService{
		Root: filepath.Join(dir, "campaigns"),
		Prepare: func(tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{AdapterSpec: specPath, Optimize: OptimizeConfig{
				ControlPath: control, Cases: []int{1}, DeviceIndices: []int{2200 + int(lifecycleDevice.Add(1))},
				TimingMode: "warm", Monitor: "noop", MemoryRoot: "none", SkipT0: true,
			}}, []string{specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Verifier, cfg.Adapter = vc, runner
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "c-slow"}); err != nil {
		t.Fatal(err)
	}
	maxTrials, waitSec := 2, 20
	_, sweepErr := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "c-slow", Mode: "knobs", MaxTrials: &maxTrials, WaitSeconds: &waitSec, Params: tools.ParamGrid{"BLOCK": {"128"}},
	})
	o, closeDB, err := svc.open(ctx, "c-slow")
	if err != nil {
		t.Fatal(err)
	}
	defer closeDB()
	noted, err := o.DB.ListFrictions(ctx, "c-slow")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(noted, func(f store.Friction) bool {
		return f.Signature == "measure:baseline_failed" && strings.Contains(f.Text, "timed out")
	}) {
		t.Errorf("the ledger gives no reason for the missing baseline (sweep error %v): %+v", sweepErr, noted)
	}
}
