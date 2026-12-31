package funnel

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
)

func writeCompileCmdAdapter(t *testing.T, dir, compileLogPath string) (*adapter.Runner, string, string) {
	t.Helper()
	bin := buildCLIBin(t, repoRoot(t))
	compileScript := filepath.Join(dir, "compile.sh")
	body := `#!/usr/bin/env bash
set -euo pipefail
SRC="$1"
OUT="$3"
echo "compile:$SRC" >> "` + compileLogPath + `"
if grep -q "SYNTAX_ERROR" "$SRC"; then
  echo "error: expected ';' before '}' token" >&2
  exit 1
fi
cat <<'RUNNER' > "$OUT"
#!/usr/bin/env bash
if [ "$1" = "--check" ]; then
  exit 0
fi
echo '{"samples_us":[10.0,10.0,10.0,10.0],"pre_call_flushes":4}'
RUNNER
# Embed source content so distinct valid kernels produce distinct native signatures unless NOOP_SAME_BIN is set.
if ! grep -q "NOOP_SAME_BIN" "$SRC"; then
  echo "# $(shasum -a 256 "$SRC" | awk '{print $1}')" >> "$OUT"
fi
chmod +x "$OUT"
`
	if err := os.WriteFile(compileScript, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	refScript := filepath.Join(dir, "ref.sh")
	if err := os.WriteFile(refScript, []byte("#!/usr/bin/env bash\necho ok > \"$1\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "adapter-spec.json")
	spec := map[string]any{
		"compile_cmd":       []string{compileScript, "{source}", "-o", "{artifact}"},
		"reference_cmd":     []string{refScript, "{ref_out}"},
		"check_cmd":         []string{"{artifact}", "--check", "{case}"},
		"bench_cmd":         []string{"{artifact}", "--bench", "{case}", "{samples}"},
		"structured_errors": true,
		"timeout_sec":       15,
	}
	raw, _ := json.Marshal(spec)
	if err := os.WriteFile(specPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	ctrl := filepath.Join(dir, "ctrl.cu")
	cand := filepath.Join(dir, "cand.cu")
	if err := os.WriteFile(ctrl, []byte("// NOOP_SAME_BIN\n__global__ void k() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte("__global__ void k() { int x = 1; (void)x; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	r := &adapter.Runner{
		BridgeCmd: []string{bin, "adapter-cmd", "--spec", specPath},
	}
	return r, ctrl, cand
}

func TestPrecompileBeforeLockFailsCompileWithZeroGPULockWait(t *testing.T) {
	dir := t.TempDir()
	compileLog := filepath.Join(dir, "compiles.log")
	runner, ctrl, _ := writeCompileCmdAdapter(t, dir, compileLog)
	badCand := filepath.Join(dir, "bad.cu")
	if err := os.WriteFile(badCand, []byte("__global__ void k() { SYNTAX_ERROR }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Hold the exclusive GPU device lock on a dummy device index (77) for the entire test:
	// if RunScreen tried to acquire the GPU lock before compiling, ctx (30s) would time out!
	const testDevice = 77
	_, unlockGPU, err := adapter.LockDevice(context.Background(), testDevice)
	if err != nil {
		t.Fatalf("LockDevice: %v", err)
	}
	defer unlockGPU()

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cfg := NewScreenConfig(ctx, ctrl, badCand, []int{1, 2, 3, 4})
	cfg.Adapter = runner
	cfg.DeviceIndex = testDevice
	cfg.T1Only = true
	cfg.SkipT0 = true
	cfg.OutputDir = filepath.Join(dir, "out")
	cfg.SharedCacheRoot = filepath.Join(dir, "shared")
	cfg.CacheFile = filepath.Join(dir, "baseline-cache.json")

	rep, err := RunScreen(cfg)
	if err != nil {
		t.Fatalf("expected compile failure without waiting on held GPU lock, got err=%v", err)
	}
	if rep.StageReached != "T1" || rep.ErrorStage != "compile" || rep.Passed {
		t.Fatalf("unexpected compile failure report: stage=%q error_stage=%q passed=%v reason=%q", rep.StageReached, rep.ErrorStage, rep.Passed, rep.Reason)
	}
	if !strings.Contains(rep.DiagnosticTrace, "expected ';'") {
		t.Fatalf("expected compiler diagnostic trace, got %q", rep.DiagnosticTrace)
	}
}

func TestSharedArtifactSinglePreflightShortCircuitsIdenticalBinary(t *testing.T) {
	dir := t.TempDir()
	compileLog := filepath.Join(dir, "compiles.log")
	runner, ctrl, _ := writeCompileCmdAdapter(t, dir, compileLog)
	sameBinCand := filepath.Join(dir, "same_bin.cu")
	// Different source SHA-256 (extra comment), same compiled binary bytes because NOOP_SAME_BIN is present.
	if err := os.WriteFile(sameBinCand, []byte("// NOOP_SAME_BIN\n// comment tweak\n__global__ void k() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := NewScreenConfig(context.Background(), ctrl, sameBinCand, []int{1, 2, 3, 4, 5, 6})
	cfg.Adapter = runner
	cfg.DeviceIndex = 78
	cfg.T1Only = true
	cfg.SkipT0 = true
	cfg.OutputDir = filepath.Join(dir, "out")
	cfg.SharedCacheRoot = filepath.Join(dir, "shared")
	cfg.CacheFile = filepath.Join(dir, "baseline-cache.json")

	rep, err := RunScreen(cfg)
	if err != nil {
		t.Fatalf("RunScreen: %v", err)
	}
	if rep.StageReached != "PREFLIGHT" || rep.ErrorStage != "identical_binary" {
		t.Fatalf("expected PREFLIGHT identical_binary short-circuit, got stage=%q err_stage=%q reason=%q", rep.StageReached, rep.ErrorStage, rep.Reason)
	}
	// SharedArtifact compile_cmd must invoke compile once for ctrl and once for cand (2 total, NOT 12 across 6 cases).
	if rep.AdapterCalls != 2 {
		t.Fatalf("expected exactly 2 compile adapter calls across 6 cases for SharedArtifact, got %d", rep.AdapterCalls)
	}
}

func TestMicroCacheSkipsSameHashAndRunsOnConfirm(t *testing.T) {
	dir := t.TempDir()
	compileLog := filepath.Join(dir, "compiles.log")
	runner, ctrl, cand := writeCompileCmdAdapter(t, dir, compileLog)

	probeHits := filepath.Join(dir, "micro_hits.log")
	probeSh := filepath.Join(dir, "micro_probe.sh")
	probeBody := "#!/usr/bin/env bash\necho hit >> \"" + probeHits + "\"\nexit 0\n"
	if err := os.WriteFile(probeSh, []byte(probeBody), 0o755); err != nil {
		t.Fatal(err)
	}
	contract := &harness.OperatorContract{
		Schema:    harness.OperatorContractSchemaV1,
		Task:      "test_op",
		Signature: "void k()",
		MicroCases: []harness.MicroCounterexampleSpec{
			{
				Name:           "micro_ok",
				PreconditionID: "P1",
				CheckCmd:       []string{"/bin/bash", probeSh, "{candidate}"},
				TimeoutMillis:  5000,
			},
		},
	}

	sharedCache := filepath.Join(dir, "shared")
	baseCache := filepath.Join(dir, "base-cache.json")

	runOnce := func(t1Only, confirm bool, outSub string) {
		t.Helper()
		cfg := NewScreenConfig(context.Background(), ctrl, cand, []int{1})
		cfg.Adapter = runner
		cfg.DeviceIndex = 79
		cfg.T1Only = t1Only
		cfg.Confirmation = confirm
		cfg.SkipT0 = true
		cfg.OperatorContract = contract
		cfg.OutputDir = filepath.Join(dir, outSub)
		cfg.SharedCacheRoot = sharedCache
		cfg.CacheFile = baseCache
		cfg.PairedProcs = 2
		cfg.PairedSamples = 2
		rep, err := RunScreen(cfg)
		if err != nil {
			t.Fatalf("RunScreen(%s): %v", outSub, err)
		}
		if rep.StageReached == "T1_MICRO" {
			t.Fatalf("unexpected T1_MICRO failure on %s: %s", outSub, rep.Reason)
		}
	}

	countHits := func() int {
		b, err := os.ReadFile(probeHits)
		if err != nil {
			return 0
		}
		lines := strings.Split(strings.TrimSpace(string(b)), "\n")
		if len(lines) == 1 && lines[0] == "" {
			return 0
		}
		return len(lines)
	}

	// 1. Initial quick screen runs ctrl compat + candidate micro probe (2 invocations).
	runOnce(true, false, "quick1")
	firstHits := countHits()
	if firstHits == 0 {
		t.Fatalf("expected initial quick screen to execute micro probe")
	}

	// 2. Same-hash promotion screen reuses the verified T1_MICRO pass stamp (0 new probe invocations!).
	runOnce(true, false, "promote_same_hash")
	if got := countHits(); got != firstHits {
		t.Fatalf("expected same-hash promotion to hit T1_MICRO pass cache (%d), got %d", firstHits, got)
	}

	// 3. Fresh champion confirmation (Confirmation=true) MUST bypass T1_MICRO cache and re-execute probe!
	runOnce(true, true, "confirm_fresh")
	afterConfirmHits := countHits()
	if afterConfirmHits <= firstHits {
		t.Fatalf("expected Confirmation=true screen to bypass T1_MICRO cache and run probe (>%d), got %d", firstHits, afterConfirmHits)
	}

	// 4. Editing the interpreter-invoked probe script in-place invalidates the T1_MICRO cache key!
	if err := os.WriteFile(probeSh, []byte(probeBody+"# edited\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	runOnce(true, false, "after_probe_edit")
	if got := countHits(); got <= afterConfirmHits {
		t.Fatalf("expected in-place probe script edit to invalidate T1_MICRO cache (>%d), got %d", afterConfirmHits, got)
	}
}
