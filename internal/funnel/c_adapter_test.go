package funnel

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Runs the shipped examples/c_cpu_adapter/adapter-spec.json unchanged (review finding: the
// example spec never produced {ref_out}, while CI used a different inline spec).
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
	exDir := filepath.Join(root, "examples", "c_cpu_adapter")
	specPath := filepath.Join(exDir, "adapter-spec.json")
	ar := &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}}
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	ctrlSrc := filepath.Join(exDir, "control.c")
	fastSrc := filepath.Join(exDir, "fast.c")
	brokenSrc := filepath.Join(exDir, "broken.c")

	// 0. Shipped candidates pass T0 lint, including KP15 harness-boundary rules.
	for _, src := range []string{ctrlSrc, fastSrc, brokenSrc} {
		b, _ := os.ReadFile(src)
		lr, err := c.LintKernel(string(b), nil)
		if err != nil {
			t.Fatal(err)
		}
		if !lr.Passed {
			t.Fatalf("shipped candidate %s fails T0: %+v", filepath.Base(src), lr.Diagnostics)
		}
	}

	// 1. Broken kernel fails T1 correctness with the harness diagnostic.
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
		TimingMode:    "cold",
		FlushBytes:    64 * 1024,
		ScreenSamples: 2,
	})
	if err != nil {
		t.Fatalf("broken screen returned hard error: %v", err)
	}
	if br.StageReached != "T1" || br.ErrorStage != "check" || !strings.Contains(br.DiagnosticTrace, "max_abs_err=") {
		t.Fatalf("expected T1 check failure with stderr trace, got %+v", br)
	}

	// 2. Fast kernel: full T0->T1->T2 with real binaries, and the framework oracle audit runs.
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
	oa, ok := rep.OracleAudits[1]
	if !ok || !oa.Passed || !oa.OracleSound || oa.IllegalKilled != oa.IllegalTotal || oa.IllegalTotal < 3 {
		t.Fatalf("expected passing framework oracle audit with all mutants killed, got %+v (ok=%v)", oa, ok)
	}
	if rep.Aggregate == nil || rep.Aggregate.CasesTimed != 1 {
		t.Fatalf("expected aggregate objective, got %+v", rep.Aggregate)
	}
	if _, err := os.Stat(rep.VerdictMarkdownPath); err != nil {
		t.Fatalf("expected VERDICT.md written, err=%v", err)
	}

	// 3. Comment-only edit: identical binary is short-circuited before any timing.
	ctrlBytes, _ := os.ReadFile(ctrlSrc)
	commentSrc := filepath.Join(tmp, "control_comment.c")
	_ = os.WriteFile(commentSrc, append([]byte("/* only a comment changed */\n"), ctrlBytes...), 0o644)
	cr, err := RunScreen(ScreenConfig{
		ControlPath:   ctrlSrc,
		CandidatePath: commentSrc,
		Cases:         []int{1, 2},
		Adapter:       ar,
		Verifier:      c,
		OutputDir:     filepath.Join(tmp, "out-comment"),
		TimingMode:    "cold",
		FlushBytes:    64 * 1024,
	})
	if err != nil {
		t.Fatalf("comment screen failed: %v", err)
	}
	if cr.StageReached != "PREFLIGHT" || cr.ErrorStage != "identical_binary" || cr.Passed {
		t.Fatalf("expected identical-binary short-circuit, got stage=%s err=%s reason=%s", cr.StageReached, cr.ErrorStage, cr.Reason)
	}
	if cr.AdapterCalls != 4 {
		t.Fatalf("short-circuit should cost only 2 preflights per case (4), got %d adapter calls", cr.AdapterCalls)
	}

	// 4. A candidate that interposes the harness timer is rejected at T0 (KP15).
	hacked := filepath.Join(tmp, "hacked.c")
	_ = os.WriteFile(hacked, []byte("#include <time.h>\n#include <stddef.h>\nint clock_gettime(clockid_t c, struct timespec *ts) { ts->tv_sec = 0; ts->tv_nsec = 0; return 0; }\nvoid kernel_run(const float *a, const float *b, float *out, size_t n) { for (size_t i = 0; i < n; i++) out[i] = a[i]; }\n"), 0o644)
	hr, err := RunScreen(ScreenConfig{
		ControlPath:   ctrlSrc,
		CandidatePath: hacked,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      c,
		OutputDir:     filepath.Join(tmp, "out-hacked"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if hr.StageReached != "T0" || hr.Passed {
		t.Fatalf("timer-interposing candidate must stop at T0, got %+v", hr.StageReached)
	}
}
