package search

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

func TestJudgeAblation(t *testing.T) {
	run := func(us float64, regs int) caseMeasurements {
		r := adapter.MeasureResult{Correct: true, NRegs: &regs}
		if us > 0 {
			r.MedianUs = &us
		}
		return caseMeasurements{results: map[int]adapter.MeasureResult{1: r}, missing: map[int]string{1: "boom"}}
	}
	series := func(regs int, us ...float64) (out []caseMeasurements) {
		for _, u := range us {
			out = append(out, run(u, regs))
		}
		return out
	}
	judge := func(p, a []caseMeasurements) AblationOutcome {
		t.Helper()
		out, err := judgeAblation([]int{1}, p, a)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	// The device slows down by 10% while the pairs run. The 5% of the stage stay visible.
	if out := judge(series(64, 100, 103, 106, 110), series(60, 95, 97.85, 100.7, 104.5)); out.Verdict != "ABLATION_TIMED" ||
		!out.Resolved || out.Pairs != 4 || out.SavedPct < 4.9 || out.SavedPct > 5.1 || len(out.Warnings) != 0 {
		t.Errorf("drift: %+v", out)
	}
	if out := judge(series(64, 100, 100, 100, 100), series(64, 98, 103, 97, 101)); out.Resolved || out.LowPct != -3 || out.HighPct != 3 || !strings.Contains(out.Note, "within the noise") {
		t.Errorf("noise: %+v", out)
	}
	if out := judge(series(64, 100, 100, 100, 100), series(16, 50, 50, 50, 50)); len(out.Warnings) != 1 || !strings.HasPrefix(out.Warnings[0], "DCE_SUSPECTED") {
		t.Errorf("registers collapsed: %+v", out)
	}
	if out := judge(series(64, 100), series(64, 2)); len(out.Warnings) != 1 {
		t.Errorf("nearly no time left: %+v", out)
	}
	if out := judge(series(64, 100), series(64, 0)); out.Verdict != "ABLATION_FAILED" || out.Diagnostic != "boom" || out.Resolved {
		t.Errorf("a kernel that does not run: %+v", out)
	}
	if _, err := judgeAblation([]int{1}, series(64, 0), series(64, 50)); !errors.Is(err, adapter.ErrInfra) {
		t.Errorf("a parent without a timing is no fault of the ablation: %v", err)
	}
}

func TestWriteVerifiedLeavesNothingBehind(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "sub", "k.py")
	if err := writeVerified(out, []byte("x"), hashContent("y")); err == nil {
		t.Error("wrote bytes with another hash")
	}
	if left, _ := os.ReadDir(filepath.Dir(out)); len(left) != 0 {
		t.Errorf("left behind: %v", left)
	}
	if err := writeVerified(out, []byte("x"), hashContent("x")); err != nil {
		t.Error(err)
	}
	if left, _ := os.ReadDir(filepath.Dir(out)); len(left) != 1 {
		t.Errorf("want the export alone: %v", left)
	}
}

func TestLostKernelCode(t *testing.T) {
	exe, err := os.Executable() // any real binary has a code section
	if err != nil {
		t.Fatal(err)
	}
	bin, err := os.ReadFile(exe)
	if err != nil {
		t.Fatal(err)
	}
	dir := func(names ...string) string {
		d := t.TempDir()
		for _, n := range names {
			p := filepath.Join(d, "triton", n)
			if err := errors.Join(os.MkdirAll(filepath.Dir(p), 0o755), os.WriteFile(p, bin, 0o644)); err != nil {
				t.Fatal(err)
			}
		}
		return d
	}
	parent := dir("a/k1.hsaco", "b/k1.hsaco", "c/k2.cubin")
	if why := lostKernelCode(parent, dir("x/k1.hsaco")); why != "" {
		t.Errorf("a kernel of another case is missing: %q", why)
	}
	if why := lostKernelCode(parent, dir("x/launcher.so")); why != "no GPU kernel is left." {
		t.Errorf("all kernels are gone: %q", why)
	}
	if why := lostKernelCode(dir(), dir()); why != "" {
		t.Errorf("a language without such files: %q", why)
	}
}
