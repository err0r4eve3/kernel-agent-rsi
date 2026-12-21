package funnel

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestCCPUAdapterEndToEndWithRealCompiler(t *testing.T) {
	if _, err := exec.LookPath("cc"); err != nil {
		t.Skip("host C compiler (cc) not available")
	}
	root := repoRoot(t)
	cliBin := buildCLIBin(t, root)
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tmp := t.TempDir()
	refBin := filepath.Join(tmp, "reference_runner")
	refSrc := filepath.Join(root, "examples", "c_cpu_adapter", "reference.c")
	if out, err := exec.Command("cc", "-O2", refSrc, "-lm", "-o", refBin).CombinedOutput(); err != nil {
		t.Fatalf("build C reference failed: %v\n%s", err, string(out))
	}

	spec := adapter.CmdAdapterSpec{
		CompileCmd:       []string{"cc", "-O2", "{source}", "-lm", "-o", "{artifact}"},
		ReferenceCmd:     []string{refBin, "--case", "{case}", "--seed", "{seed}", "--out", "{ref_out}"},
		CheckCmd:         []string{"{artifact}", "--mode", "check", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}"},
		BenchCmd:         []string{"{artifact}", "--mode", "bench", "--case", "{case}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}"},
		StructuredErrors: true,
		TimeoutSec:       30,
	}
	specPath := filepath.Join(tmp, "c-spec.json")
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	ar := &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}}
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	ctrlSrc := filepath.Join(root, "examples", "c_cpu_adapter", "control.c")
	fastSrc := filepath.Join(root, "examples", "c_cpu_adapter", "fast.c")
	brokenSrc := filepath.Join(root, "examples", "c_cpu_adapter", "broken.c")

	// 1. Broken kernel fails T1 correctness and records diagnostic trace into L2.
	br, err := RunScreen(ScreenConfig{
		ControlPath:   ctrlSrc,
		CandidatePath: brokenSrc,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		MemoryStore:   st,
		EpisodeID:     "ep-c-broken",
		Family:        "c-broken",
		OutputDir:     filepath.Join(tmp, "out-broken"),
		SkipT0:        true,
		TimingMode:    "cold",
		FlushBytes:    64 * 1024,
		ScreenSamples: 2,
	})
	if err != nil {
		t.Fatalf("broken screen returned hard error: %v", err)
	}
	if br.StageReached != "T1" || br.ErrorStage != "check" || !strings.Contains(br.DiagnosticTrace, "max_abs_err=2.39") {
		t.Fatalf("expected T1 check failure with stderr trace, got %+v", br)
	}

	// 2. Fast compiled kernel completes full T0->T1->T2 cold paired pipeline with real binary signatures.
	rep, err := RunScreen(ScreenConfig{
		ControlPath:   ctrlSrc,
		CandidatePath: fastSrc,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		MemoryStore:   st,
		EpisodeID:     "ep-c-fast",
		Family:        "c-unroll",
		OutputDir:     filepath.Join(tmp, "out-fast"),
		SkipT0:        true,
		TimingMode:    "cold",
		FlushBytes:    64 * 1024,
		ScreenSamples: 2,
		PairedProcs:   4,
		PairedSamples: 4,
	})
	if err != nil {
		t.Fatalf("fast C screen failed: %v", err)
	}
	if rep.StageReached != "T2" || len(rep.Verdicts) != 1 {
		t.Fatalf("expected T2 verdict from real C binaries, got %+v", rep)
	}
	if rep.Verdicts[0].Verdict == "CHECK_MEASUREMENT" || rep.Verdicts[0].Verdict == "INCORRECT" {
		t.Fatalf("expected valid measurement & correctness on real C kernel, got %+v", rep.Verdicts[0])
	}
	if _, err := os.Stat(rep.VerdictMarkdownPath); err != nil {
		t.Fatalf("expected VERDICT.md written, err=%v", err)
	}
}
