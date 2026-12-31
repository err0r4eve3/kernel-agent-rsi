package search

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/synth"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestKBHoldoutAndMACARowColCoordinateContract(t *testing.T) {
	t.Parallel()
	st, err := kb.Load("../../kb")
	if err != nil {
		t.Fatalf("kb.Load: %v", err)
	}
	var mmaCard, v3Card *kb.Card
	for i := range st.Cards {
		switch st.Cards[i].ID {
		case "karsi::maca.xcore.mma-layout-and-odd-block-alignment":
			mmaCard = &st.Cards[i]
		case "karsi::maca.xcore.mxfp4-f16-lut-dsplit-wy-and-serving-gates":
			v3Card = &st.Cards[i]
		}
	}
	if mmaCard == nil || v3Card == nil {
		t.Fatalf("missing expected xcore KB cards: mma=%v v3=%v", mmaCard != nil, v3Card != nil)
	}
	mmaText := mmaCard.Summary + "\n" + mmaCard.Content
	for _, want := range []string{"row-major", "column-major", "(a, b, c)", "(b, a, c)"} {
		if !strings.Contains(mmaText, want) {
			t.Fatalf("expected mma layout card to specify %q, got:\n%s", want, mmaText)
		}
	}
	v3Text := v3Card.Summary + "\n" + v3Card.Content
	for _, want := range []string{"0x42403C00", "#pragma unroll", "src_pend", "__launch_bounds__"} {
		if !strings.Contains(v3Text, want) {
			t.Fatalf("expected v3 hardware/serving card to specify %q, got:\n%s", want, v3Text)
		}
	}

	// Verify kb_holdout_same_task shields v3-derived card on its origin task while exposing it to new tasks.
	heldOut := st.SearchWithOptions("MXFP4 byte_perm 0x42403C00 Chunked WY", kb.SearchOptions{
		Limit:          10,
		PreferBackends: []string{"maca"},
		HoldoutTask:    "mxfp4_moe_v3_xcore",
	})
	for _, hit := range heldOut {
		if hit.ID == v3Card.ID {
			t.Fatalf("expected HoldoutTask=mxfp4_moe_v3_xcore to shield %s", v3Card.ID)
		}
	}
	allowed := st.SearchWithOptions("MXFP4 byte_perm 0x42403C00 Chunked WY", kb.SearchOptions{
		Limit:          10,
		PreferBackends: []string{"maca"},
		HoldoutTask:    "deepseek_v4_mxfp4_ffn",
	})
	foundAllowed := false
	for _, hit := range allowed {
		if hit.ID == v3Card.ID {
			foundAllowed = true
			break
		}
	}
	if !foundAllowed {
		t.Fatalf("expected %s to surface for a distinct MACA operator", v3Card.ID)
	}

	// Verify MACA first-screen T0 redlines and C++ spill hints carry the fixed guidance.
	w64 := uint64(64)
	redlines := strings.Join(buildT0Redlines(OptimizeConfig{
		ControlPath: "baseline.cu",
		ArchSpec:    &verify.ArchSpec{Name: "xcore1020"},
		LintPolicy:  &verify.PreflightPolicy{Language: "maca", TargetBackend: "maca", TargetWarpSize: &w64},
	}), "\n")
	for _, want := range []string{"row-major", "column-major", "(a, b, c)", "(b, a, c)"} {
		if !strings.Contains(redlines, want) {
			t.Fatalf("expected MACA T0 redline to distinguish %q, got:\n%s", want, redlines)
		}
	}
	cppHint := formatSpillEliminationHint("s0006", 544, 128, false, "xcore1020")
	if strings.Contains(cppHint, "avoid full `#pragma unroll`") || !strings.Contains(cppHint, "keeping full `#pragma unroll`") {
		t.Fatalf("expected C++ spill hint to preserve full #pragma unroll on frag[i] arrays, got:\n%s", cppHint)
	}
}

func TestQuickPrecompileBeforeLockAndResourceCliff(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	vc := searchVerifier(t)
	bin := buildCLIForSearch(t)
	benchLog := filepath.Join(dir, "bench.log")

	compileScript := filepath.Join(dir, "compile.sh")
	compileBody := `#!/usr/bin/env bash
set -euo pipefail
SRC="$1"
OUT="$3"
if grep -q "SYNTAX_ERR" "$SRC"; then
  echo "error: undeclared identifier 'SYNTAX_ERR'" >&2
  exit 1
fi
if grep -q "SPILL_544" "$SRC"; then
  cat >&2 <<'EOF'
ptxas info    : Compiling entry function 'dsa_prefill_br8' for 'sm_80'
ptxas info    : Function properties for dsa_prefill_br8
    544 bytes stack frame, 544 bytes spill stores, 544 bytes spill loads
ptxas info    : Used 128 registers, 18720 bytes smem
EOF
elif grep -q "SPILL_16" "$SRC"; then
  cat >&2 <<'EOF'
ptxas info    : Compiling entry function 'dsa_prefill_br8' for 'sm_80'
ptxas info    : Function properties for dsa_prefill_br8
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 96 registers, 18720 bytes smem
EOF
else
  cat >&2 <<'EOF'
ptxas info    : Compiling entry function 'dsa_prefill_br8' for 'sm_80'
ptxas info    : Function properties for dsa_prefill_br8
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 18720 bytes smem
EOF
fi
cat <<'RUNNER' > "$OUT"
#!/usr/bin/env bash
if [ "$1" = "--check" ]; then
  exit 0
fi
echo "bench:$2" >> "` + benchLog + `"
echo '{"samples_us":[20.0,20.0,20.0,20.0],"gpu_event_us":20.0,"pre_call_flushes":4}'
RUNNER
echo "# $(shasum -a 256 "$SRC" | awk '{print $1}')" >> "$OUT"
chmod +x "$OUT"
`
	mustWrite(t, compileScript, compileBody)
	if err := os.Chmod(compileScript, 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specRaw, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd:       []string{compileScript, "{source}", "-o", "{artifact}"},
		CheckCmd:         []string{"{artifact}", "--check", "{case}"},
		BenchCmd:         []string{"{artifact}", "--bench", "{case}"},
		StructuredErrors: true,
		TimeoutSec:       15,
	})
	mustWrite(t, specPath, string(specRaw))

	ctrlPath := filepath.Join(dir, "baseline.cu")
	mustWrite(t, ctrlPath, "__global__ void dsa_prefill_br8(float* y) { y[0] = 1.0f; }\n")

	dev := int(500 + lifecycleDevice.Add(1))
	cfg := OptimizeConfig{
		ControlPath:   ctrlPath,
		Cases:         []int{1, 2, 3},
		DeviceIndices: []int{dev},
		OutputDir:     filepath.Join(dir, "out"),
		Adapter:       &adapter.Runner{BridgeCmd: []string{bin, "adapter-cmd", "--spec", specPath}},
		Verifier:      vc,
		SkipT0:        true,
	}
	r, err := openCampaignRun(context.Background(), cfg, false)
	if err != nil {
		t.Fatalf("openCampaignRun: %v", err)
	}

	// Hold the exclusive GPU device lock on dev while evaluating compile-fail and 544B spill-cliff quick drafts:
	// both MUST finish before acquiring the GPU lock (and with 0 bench runs). The lock is held until then, so a
	// draft that waits for it always reaches the deadline, however long that is.
	_, unlockGPU, err := adapter.LockDevice(context.Background(), dev)
	if err != nil {
		t.Fatalf("LockDevice: %v", err)
	}

	shortCtx, cancelShort := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancelShort()

	soCompile, err := r.evalQuick(shortCtx, "__global__ void dsa_prefill_br8(float* y) { SYNTAX_ERR }\n", []int{1, 2, 3})
	if err != nil {
		unlockGPU()
		t.Fatalf("evalQuick compile failure waited on GPU lock: %v", err)
	}
	if !strings.Contains(soCompile.ResultJSON, `"FAIL_COMPILE"`) || soCompile.GPUMillis != 0 {
		unlockGPU()
		t.Fatalf("expected zero-GPU FAIL_COMPILE, got gpu_ms=%d json=%s", soCompile.GPUMillis, soCompile.ResultJSON)
	}

	soCliff, err := r.evalQuick(shortCtx, "// SPILL_544\n__global__ void dsa_prefill_br8(float* y) { y[0] = 2.0f; }\n", []int{1, 2, 3})
	unlockGPU()
	if err != nil {
		t.Fatalf("evalQuick 544B spill cliff waited on GPU lock: %v", err)
	}
	if !strings.Contains(soCliff.ResultJSON, `"RESOURCE_CLIFF"`) || !strings.Contains(soCliff.ResultJSON, `"error_stage":"resource_cliff"`) || soCliff.GPUMillis != 0 {
		t.Fatalf("expected pre-lock RESOURCE_CLIFF with gpu_ms=0, got gpu_ms=%d json=%s", soCliff.GPUMillis, soCliff.ResultJSON)
	}
	if _, statErr := os.Stat(benchLog); !os.IsNotExist(statErr) {
		t.Fatalf("expected 0 GPU bench calls on compile error and 544B spill cliff")
	}

	// Mild spill below the 256B cliff threshold must NOT be blocked by the pre-gate; it runs timing and emits spill_warning.
	soMild, err := r.evalQuick(context.Background(), "// SPILL_16\n__global__ void dsa_prefill_br8(float* y) { y[0] = 3.0f; }\n", []int{1, 2, 3})
	if err != nil {
		t.Fatalf("evalQuick mild 16B spill failed: %v", err)
	}
	if strings.Contains(soMild.ResultJSON, `"RESOURCE_CLIFF"`) || !strings.Contains(soMild.ResultJSON, `"spill_warning"`) {
		t.Fatalf("expected mild 16B spill to measure and emit spill_warning, got %s", soMild.ResultJSON)
	}
}

func TestQuickRouteSingleFailFastOnCheckOrOracle(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	vc := searchVerifier(t)
	bin := buildCLIForSearch(t)
	checkLog := filepath.Join(dir, "checks.log")

	compileScript := filepath.Join(dir, "compile.sh")
	compileBody := `#!/usr/bin/env bash
set -euo pipefail
SRC="$1"
OUT="$3"
MODE="ok"
if grep -q "BAD_CHECK" "$SRC"; then MODE="bad_check"; fi
if grep -q "BAD_ORACLE" "$SRC"; then MODE="bad_oracle"; fi
cat <<RUNNER > "$OUT"
#!/usr/bin/env bash
set -euo pipefail
ACT="\$1"
CASE="\$2"
ORACLE="\${3:-}"
if [ "\$ACT" = "--check" ]; then
  echo "` + "${MODE}" + `:\$CASE" >> "` + checkLog + `"
  if [ "` + "${MODE}" + `" = "bad_check" ]; then
    echo "max_abs_err=0.42 exceeds tol" >&2
    exit 1
  fi
  if [ -n "\$ORACLE" ]; then
    if [ "` + "${MODE}" + `" = "bad_oracle" ]; then
      printf '{"expected":[1.0,2.0,3.0,4.0],"output":[1.25,2.25,3.25,4.25],"control_max_err":0.0001}\n' > "\$ORACLE"
    else
      printf '{"expected":[1.0,2.0,3.0,4.0],"output":[1.0,2.0,3.0,4.0],"control_max_err":0.0001}\n' > "\$ORACLE"
    fi
  fi
  exit 0
fi
echo '{"samples_us":[30.0,30.0,30.0,30.0],"gpu_event_us":30.0,"pre_call_flushes":4}'
RUNNER
echo "# $(shasum -a 256 "$SRC" | awk '{print $1}')" >> "$OUT"
chmod +x "$OUT"
`
	mustWrite(t, compileScript, compileBody)
	if err := os.Chmod(compileScript, 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specRaw, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd:       []string{compileScript, "{source}", "-o", "{artifact}"},
		CheckCmd:         []string{"{artifact}", "--check", "{case}", "{oracle_out}"},
		BenchCmd:         []string{"{artifact}", "--bench", "{case}"},
		StructuredErrors: true,
		TimeoutSec:       15,
	})
	mustWrite(t, specPath, string(specRaw))

	ctrlPath := filepath.Join(dir, "baseline.cu")
	mustWrite(t, ctrlPath, "__global__ void mxfp4_moe(float* y) { y[0] = 1.0f; }\n")

	dev := int(500 + lifecycleDevice.Add(1))
	cfg := OptimizeConfig{
		ControlPath:   ctrlPath,
		Cases:         []int{1, 2, 3, 4, 5, 6},
		DeviceIndices: []int{dev},
		OutputDir:     filepath.Join(dir, "out"),
		Adapter:       &adapter.Runner{BridgeCmd: []string{bin, "adapter-cmd", "--spec", specPath}},
		Verifier:      vc,
		OracleConfig:  map[string]any{"max_atol": 0.01, "max_rtol": 0.01, "max_error_ratio": 2.0},
		SkipT0:        true,
	}
	r, err := openCampaignRun(context.Background(), cfg, false)
	if err != nil {
		t.Fatalf("openCampaignRun: %v", err)
	}

	// 1. Primary check failure on Case 1 must NOT run Cases 2..6.
	soCheck, err := r.evalQuick(context.Background(), "// BAD_CHECK\n__global__ void mxfp4_moe(float* y) { y[0] = 0.0f; }\n", cfg.Cases)
	if err != nil {
		t.Fatalf("evalQuick BAD_CHECK: %v", err)
	}
	if !strings.Contains(soCheck.ResultJSON, `"FAIL_CHECK"`) {
		t.Fatalf("expected FAIL_CHECK on BAD_CHECK, got %s", soCheck.ResultJSON)
	}
	rawLog, _ := os.ReadFile(checkLog)
	for _, line := range strings.Split(strings.TrimSpace(string(rawLog)), "\n") {
		if strings.HasPrefix(line, "bad_check:") && line != "bad_check:1" {
			t.Fatalf("expected BAD_CHECK to short-circuit after case 1, saw log:\n%s", string(rawLog))
		}
	}

	// 2. OracleGate failure on Case 1 (reproducing mxfp4-moe s0001..s0003 Q8_1 p50>0.001) must ALSO stop after Case 1.
	soOracle, err := r.evalQuick(context.Background(), "// BAD_ORACLE\n__global__ void mxfp4_moe(float* y) { y[0] = 1.25f; }\n", cfg.Cases)
	if err != nil {
		t.Fatalf("evalQuick BAD_ORACLE: %v", err)
	}
	if !strings.Contains(soOracle.ResultJSON, `"FAIL_CHECK"`) || !strings.Contains(soOracle.ResultJSON, "oracle") {
		t.Fatalf("expected oracle FAIL_CHECK on BAD_ORACLE, got %s", soOracle.ResultJSON)
	}
	rawLog2, _ := os.ReadFile(checkLog)
	oracleChecks := 0
	for _, line := range strings.Split(strings.TrimSpace(string(rawLog2)), "\n") {
		if strings.HasPrefix(line, "bad_oracle:") {
			oracleChecks++
			if line != "bad_oracle:1" {
				t.Fatalf("expected BAD_ORACLE to short-circuit after case 1, saw log:\n%s", string(rawLog2))
			}
		}
	}
	if oracleChecks != 1 {
		t.Fatalf("expected exactly 1 case check on BAD_ORACLE, got %d:\n%s", oracleChecks, string(rawLog2))
	}
}

func TestBucketRouterSynthesisExemptFromKnobTrialCapAndV3Q8StreamSignature(t *testing.T) {
	t.Parallel()
	// 1. End-to-end CampaignService.Sweep(mode="synthesize") over two complementary native C++ specialists
	// (including >25s router compile+check inside a 60s wait_seconds budget)
	// plus multi-case non-shared compiler log peak extraction check.
	dir := t.TempDir()
	bin := buildCLIForSearch(t)
	compileScript := filepath.Join(dir, "compile_q8.sh")
	compileBody := `#!/usr/bin/env bash
set -euo pipefail
SRC="$1"
CASE_ID="$2"
OUT="$4"
MODE="base"
if grep -q "namespace _karsi_ns0" "$SRC"; then
  MODE="router"
elif grep -q "run_tiled<4>" "$SRC"; then
  MODE="s0003"
elif grep -q "run_tiled<1>" "$SRC"; then
  MODE="s0008"
fi
if [ "$MODE" = "router" ] && [ "$CASE_ID" = "2" ]; then
  sleep 26
fi
if [ "$CASE_ID" = "2" ]; then
  echo "ptxas info : Compiling entry function 'k' for 'sm_80'" >&2
  echo "ptxas info : Function properties for k" >&2
  echo "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" >&2
  echo "ptxas info : Used 112 registers, 15520 bytes smem" >&2
else
  echo "ptxas info : Compiling entry function 'k' for 'sm_80'" >&2
  echo "ptxas info : Function properties for k" >&2
  echo "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" >&2
  echo "ptxas info : Used 62 registers, 7800 bytes smem" >&2
fi
cat <<RUNNER > "$OUT"
#!/usr/bin/env bash
set -euo pipefail
if [ "\$1" = "--check" ]; then exit 0; fi
CASE="\$2"
US="200.0"
case "` + "${MODE}" + `:\$CASE" in
  router:1|s0008:1) US="40.0" ;;
  s0008:2) US="120.0" ;;
  s0003:1) US="140.0" ;;
  router:2|s0003:2) US="30.0" ;;
esac
printf '{"samples_us":[%s,%s,%s,%s],"gpu_event_us":%s,"pre_call_flushes":4}\n' "\$US" "\$US" "\$US" "\$US" "\$US"
RUNNER
echo "# $(shasum -a 256 "$SRC" | awk '{print $1}'):$CASE_ID" >> "$OUT"
chmod +x "$OUT"
`
	mustWrite(t, compileScript, compileBody)
	if err := os.Chmod(compileScript, 0o755); err != nil {
		t.Fatal(err)
	}
	inspectScript := filepath.Join(dir, "inspect.sh")
	mustWrite(t, inspectScript, `#!/usr/bin/env bash
cat <<'EOF'
{"cases":[{"case":1,"axes":{"n_mats":3,"K":3072,"ncols_dst":16}},{"case":2,"axes":{"n_mats":3,"K":3072,"ncols_dst":64}}]}
EOF
`)
	if err := os.Chmod(inspectScript, 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "q8-spec.json")
	specRaw, _ := json.Marshal(map[string]any{
		"compile_cmd":           []string{compileScript, "{source}", "{case}", "-o", "{artifact}"},
		"inspect_workloads_cmd": []string{inspectScript},
		"check_cmd":             []string{"{artifact}", "--check", "{case}"},
		"bench_cmd":             []string{"{artifact}", "--bench", "{case}"},
		"structured_errors":     true,
		"timeout_sec":           45,
	})
	mustWrite(t, specPath, string(specRaw))

	baseCU := filepath.Join(dir, "baseline.cu")
	mustWrite(t, baseCU, `
#include <stdint.h>
#include "cuda_runtime.h"
void launch_q8_0_mmvq_xcore(const void* const* h_x_ptrs, const int* h_nrows, float* const* h_dst_ptrs, const void* vy_q8_1, int n_mats, int K, int ncols_dst, cudaStream_t stream) {
    (void)h_x_ptrs; (void)h_nrows; (void)h_dst_ptrs; (void)vy_q8_1; (void)n_mats; (void)K; (void)ncols_dst; (void)stream;
}
`)
	dev := int(500 + lifecycleDevice.Add(1))
	svc := &CampaignService{
		Root:      filepath.Join(dir, ".karsi"),
		WorkerCmd: idleWorkerCmd,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1, 2},
					DeviceIndices: []int{dev},
					PairedProcs:   2,
					PairedSamples: 4,
					TimingMode:    "cold",
					ObjectiveMode: "geomean",
					ArchSpec:      &verify.ArchSpec{Name: "xcore1020"},
					SkipT0:        true,
				},
			}, []string{specPath}, nil
		},
		Connect: func(sp CampaignSpec) (OptimizeConfig, func(), error) {
			v := searchVerifier(t)
			oc := sp.Optimize
			oc.Adapter = &adapter.Runner{BridgeCmd: []string{bin, "adapter-cmd", "--spec", specPath}}
			oc.Verifier = v
			oc.SkipT0 = true
			return oc, func() {}, nil
		},
	}
	ctx := context.Background()
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:    "v3-q8-synth-e2e",
		Baseline:    baseCU,
		AdapterSpec: specPath,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Verify multi-case non-shared compilation takes peak n_regs=112 from Case 2 (not Case 1's 62).
	waitZero := 0
	qRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "v3-q8-synth-e2e",
		Path:        baseCU,
		Parent:      "root",
		Purpose:     campaign.PurposeQuick,
		Family:      "probe",
		Hypothesis:  "verify multi-case compiler stat peak",
		WaitSeconds: &waitZero,
	})
	if err != nil {
		t.Fatalf("Submit quick: %v", err)
	}
	if err := svc.Worker(ctx, "v3-q8-synth-e2e", "wq"); err != nil {
		t.Fatalf("Worker quick: %v", err)
	}
	qResRaw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "v3-q8-synth-e2e", Submission: qRaw.(SubmissionReply).ID, WaitSeconds: &waitZero})
	if err != nil {
		t.Fatalf("Result quick: %v", err)
	}
	if !strings.Contains(string(qResRaw.(SubmissionReply).Result), `"n_regs":112`) {
		t.Fatalf("expected multi-case quick compiler stats to capture peak n_regs=112 across cases, got %s", string(qResRaw.(SubmissionReply).Result))
	}

	// 2. Reproduce neon-v3-q8-mmvq (+6.73% synthesis headroom: s0008 3.940x + s0003 Case 6 414.464us -> 4.205x)
	// with the real v3 trailing `cudaStream_t stream` parameter, `using` type aliases, and template helpers.
	s0008 := `
#include <stdint.h>
#include "cuda_runtime.h"
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct Q8GroupArgs { const void* x[8]; float* dst[8]; uint32_t nrows[8]; uint32_t block_end[8]; int n_mats; };
template <int TILES> static inline float run_tiled(int ncols) { return (float)(ncols * 10 + TILES); }
void launch_q8_0_mmvq_xcore(
    const void* const* h_x_ptrs,
    const int* h_nrows,
    float* const* h_dst_ptrs,
    const void* vy_q8_1,
    int n_mats, int K, int ncols_dst,
    cudaStream_t stream
) {
    (void)h_x_ptrs; (void)h_nrows; (void)vy_q8_1; (void)n_mats; (void)K; (void)stream;
    h_dst_ptrs[0][0] = (ncols_dst <= 16) ? run_tiled<1>(ncols_dst) : run_tiled<2>(ncols_dst);
}
`
	s0003 := `
#include <stdint.h>
#include "cuda_runtime.h"
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct Q8GroupArgs { const void* x[8]; float* dst[8]; uint32_t nrows[8]; uint32_t block_end[8]; int n_mats; };
template <int TILES> static inline float run_tiled(int ncols) { return (float)(ncols * 100 + TILES); }
void launch_q8_0_mmvq_xcore(
    const void* const* h_x_ptrs,
    const int* h_nrows,
    float* const* h_dst_ptrs,
    const void* vy_q8_1,
    int n_mats, int K, int ncols_dst,
    cudaStream_t stream
) {
    (void)h_x_ptrs; (void)h_nrows; (void)vy_q8_1; (void)n_mats; (void)K; (void)stream;
    h_dst_ptrs[0][0] = run_tiled<4>(ncols_dst);
}
`
	p08 := filepath.Join(dir, "s0008.cu")
	p03 := filepath.Join(dir, "s0003.cu")
	mustWrite(t, p08, s0008)
	mustWrite(t, p03, s0003)
	for i, spPath := range []string{p08, p03} {
		if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign:    "v3-q8-synth-e2e",
			Path:        spPath,
			Parent:      "root",
			Purpose:     campaign.PurposeQuick,
			Family:      "tiling",
			Hypothesis:  "specialist",
			WaitSeconds: &waitZero,
		}); err != nil {
			t.Fatalf("Submit quick specialist %d: %v", i, err)
		}
		if err := svc.Worker(ctx, "v3-q8-synth-e2e", "ws"); err != nil {
			t.Fatalf("Worker quick specialist %d: %v", i, err)
		}
	}
	waitSixty := 60
	swRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "v3-q8-synth-e2e",
		Mode:        "synthesize",
		WaitSeconds: &waitSixty,
	})
	if err != nil {
		t.Fatalf("Sweep synthesize: %v", err)
	}
	swRep := swRaw.(CampaignSweepReply)
	if !swRep.Synthesized || swRep.GeomeanSpeedup < 5.5 {
		t.Fatalf("expected CampaignService.Sweep(mode=synthesize) to synthesize C++ bucket router (~5.77x vs ~3.09x single best) past 25s knob cap, got %+v", swRep)
	}

	cases := []int{1, 2, 3, 4, 5, 6}
	baseUs := map[int]float64{1: 97.792, 2: 337.280, 3: 1850.752, 4: 487.936, 5: 962.048, 6: 3814.400}
	workloads := []adapter.WorkloadCase{
		{Case: 1, Axes: map[string]any{"ncols_dst": 1, "K": 3072, "n_mats": 3}},
		{Case: 2, Axes: map[string]any{"ncols_dst": 1, "K": 3072, "n_mats": 1}},
		{Case: 3, Axes: map[string]any{"ncols_dst": 6, "K": 768, "n_mats": 1}},
		{Case: 4, Axes: map[string]any{"ncols_dst": 8, "K": 3072, "n_mats": 3}},
		{Case: 5, Axes: map[string]any{"ncols_dst": 16, "K": 3072, "n_mats": 3}},
		{Case: 6, Axes: map[string]any{"ncols_dst": 64, "K": 3072, "n_mats": 3}},
	}
	specs := []synth.PythonSpecialist{
		{
			ID:              "neon-v3-q8-mmvq-s0008",
			Source:          s0008,
			NativeSignature: "sig-v3-s0008",
			CaseLatenciesUs: map[int]float64{1: 97.792, 2: 338.432, 3: 36.352, 4: 210.048, 5: 192.384, 6: 600.704},
		},
		{
			ID:              "neon-v3-q8-mmvq-s0003",
			Source:          s0003,
			NativeSignature: "sig-v3-s0003",
			CaseLatenciesUs: map[int]float64{1: 112.000, 2: 382.000, 3: 48.000, 4: 245.000, 5: 230.000, 6: 414.464},
		},
	}

	router, ok, err := synth.SynthesizeNativeBucketRouter(".cu", cases, baseUs, workloads, specs)
	if err != nil || !ok {
		t.Fatalf("expected v3 q8_0_mmvq native router synthesis to succeed, ok=%v err=%v", ok, err)
	}
	// Hand-computed unweighted geomean: (1.0 * (337.28/338.432) * (1850.752/36.352) * (487.936/210.048) * (962.048/192.384) * (3814.4/414.464))^(1/6) = 4.1914x (+6.40% over 3.9396x).
	if router.ExpectedGeomean < 4.185 || router.ExpectedGeomean > 4.200 {
		t.Fatalf("expected synthesized geomean ~4.191x (>3.940x * 1.015), got %.4fx", router.ExpectedGeomean)
	}
	if router.CaseToVariantID[5] != "neon-v3-q8-mmvq-s0008" || router.CaseToVariantID[6] != "neon-v3-q8-mmvq-s0003" {
		t.Fatalf("unexpected routing table: %+v", router.CaseToVariantID)
	}

	if cxx, lookErr := exec.LookPath("c++"); lookErr == nil {
		dir := t.TempDir()
		mustWrite(t, filepath.Join(dir, "cuda_runtime.h"), "typedef void* cudaStream_t;\n")
		srcPath := filepath.Join(dir, "v3_q8_router.cpp")
		binPath := filepath.Join(dir, "v3_q8_router")
		driver := router.Source + `
#include <cassert>
int main() {
    float out = 0.0f;
    float* outs[1] = {&out};
    launch_q8_0_mmvq_xcore(nullptr, nullptr, outs, nullptr, 3, 3072, 16, nullptr);
    assert(out == 161.0f); // s0008 (ncols_dst <= 16)
    launch_q8_0_mmvq_xcore(nullptr, nullptr, outs, nullptr, 3, 3072, 64, nullptr);
    assert(out == 6404.0f); // s0003 (ncols_dst == 64)
    return 0;
}
`
		mustWrite(t, srcPath, driver)
		if out, cerr := exec.Command(cxx, "-std=c++17", "-Werror", "-I"+dir, srcPath, "-o", binPath).CombinedOutput(); cerr != nil {
			t.Fatalf("host C++ compile failed on v3 stream-signature router: %v\n%s", cerr, string(out))
		}
		if out, rerr := exec.Command(binPath).CombinedOutput(); rerr != nil {
			t.Fatalf("compiled v3 router failed runtime assertions: %v\n%s", rerr, string(out))
		}
	}
}
