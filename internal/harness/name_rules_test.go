package harness

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
)

func TestAPINamesOfAPythonSource(t *testing.T) {
	for name, c := range map[string]struct{ src, want string }{
		"call over lines":     {"kernel[(n,)](\n    x,  # input\n    maxnreg=64,\n)\n", "maxnreg= 3"},
		"attribute":           {"y = tl.exp2(x)\nz = tl.exp2(y)\n", ".exp2 1"},
		"attribute on a line": {"y = (x\n     .to(\n         device=d))\n", ".to 2, device= 3"},
		"comparison":          {"f(a == b)\n", ""},
		"comment":             {"# launch(x, maxnreg=64) or tl.foo fails here\n", ""},
		"strings":             {"\"\"\"launch(x, maxnreg=64)\ntl.foo\"\"\"\ns = 'f(a=1) .b' + \"\\\"(c=2)\"\nf(s, kept=1)\n", "kept= 4"},
		"own parameter":       {"def launch(x, maxnreg=max(1, 2), *, deep=None):\n    pass\nlaunch(1, maxnreg=3, deep=4, other=5)\n", "other= 3"},
		"own attribute":       {"class M:\n    def f(self):\n        return self.scale + self.net.weight\n", ".weight 3"},
	} {
		var got []string
		names := apiNames(c.src)
		for _, n := range slices.Sorted(maps.Keys(names)) {
			got = append(got, n+" "+string(rune('0'+names[n])))
		}
		if strings.Join(got, ", ") != c.want {
			t.Errorf("%s: got %q, want %q", name, strings.Join(got, ", "), c.want)
		}
	}
}

const (
	launchLimited = "def run(kernel, x):\n    kernel[(1,)](x, maxnreg=64)\n    return x\n"
	launchOther   = "def go(kernel, y):\n    kernel[(2,)](y, maxnreg=32)\n    return y\n"
	launchPlain   = "def run(kernel, x):\n    kernel[(1,)](x, num_warps=4)\n    return x\n"
	unknownArg    = "KeyError: 'Keyword argument maxnreg was specified but unrecognised'"
)

func TestNameRulesFollowTheBuilds(t *testing.T) {
	now := time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC)
	failed := func(run, src, why string, age time.Duration) build {
		return build{run: run, step: run + "-s1", source: src, failure: why, at: now.Add(-age)}
	}
	built := func(src string) build { return build{run: "ok", step: "ok-s1", source: src} }
	const day = 24 * time.Hour
	for name, c := range map[string]struct {
		builds []build
		want   string
	}{
		"one campaign":       {[]build{failed("a", launchLimited, unknownArg, day), failed("a", launchLimited, unknownArg, day)}, "warning ER-API-ROCM-ARG-MAXNREG"},
		"two campaigns":      {[]build{failed("a", launchLimited, unknownArg, 90*day), failed("b", launchOther, unknownArg, day)}, "error ER-API-ROCM-ARG-MAXNREG"},
		"the same kernel":    {[]build{failed("a", launchLimited, unknownArg, day), failed("b", launchLimited, unknownArg, day)}, "warning ER-API-ROCM-ARG-MAXNREG"},
		"two kernels":        {[]build{failed("a", launchLimited, unknownArg, day), failed("a", launchOther, unknownArg, day)}, "warning ER-API-ROCM-ARG-MAXNREG"},
		"long ago":           {[]build{failed("a", launchLimited, unknownArg, 90*day), failed("b", launchOther, unknownArg, 40*day)}, "warning ER-API-ROCM-ARG-MAXNREG"},
		"a kernel builds":    {[]build{failed("a", launchLimited, unknownArg, day), failed("b", launchLimited, unknownArg, day), built(launchLimited)}, ""},
		"only in a comment":  {[]build{failed("a", launchLimited, unknownArg, day), built("# maxnreg=64 fails\n" + launchPlain)}, "warning ER-API-ROCM-ARG-MAXNREG"},
		"not in the kernel":  {[]build{failed("a", launchPlain, unknownArg, day)}, ""},
		"not in the message": {[]build{failed("a", launchLimited, "RuntimeError: out of memory", day)}, ""},
		"own parameter":      {[]build{failed("a", "def run(x, maxnreg=1):\n    return run(x, maxnreg=2)\n", unknownArg, day)}, ""},
		"attribute": {[]build{failed("a", "y = tl.exp99(x)\n", "AttributeError: module 'triton.language' has no attribute 'exp99'", day)},
			"warning ER-API-ROCM-ATTR-EXP99"},
	} {
		var got []string
		for _, r := range nameRulesFrom(c.builds, "rocm", now) {
			got = append(got, r.Severity+" "+r.ID)
			if !slices.Equal(r.Backends, []string{"rocm"}) || len(r.SourceEpisodeIDs) == 0 || validateRuleSafety(r) != nil {
				t.Errorf("%s: %+v (%v)", name, r, validateRuleSafety(r))
			}
		}
		if strings.Join(got, ", ") != c.want {
			t.Errorf("%s: got %q, want %q", name, strings.Join(got, ", "), c.want)
		}
	}
}

// writeBuild adds a step and the source of its kernel to a dataset.
func writeBuild(t *testing.T, dir, vis string, s datarsi.CorpusStep, src string) {
	t.Helper()
	sum := sha256.Sum256([]byte(src))
	s.SourceSHA256, s.SourceExt = hex.EncodeToString(sum[:]), ".py"
	s.BlobRelPath = filepath.Join("blobs", s.SourceSHA256+".py")
	row, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, vis, "blobs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, vis, s.BlobRelPath), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(dir, vis, datarsi.CorpusStepsFile), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.Write(append(row, '\n')); err != nil {
		t.Fatal(err)
	}
}

func TestLearnNameRulesReadsAllDatasets(t *testing.T) {
	now := time.Now()
	step := func(run, arch, verdict, failure string) datarsi.CorpusStep {
		return datarsi.CorpusStep{RunID: run, StepID: run + "-s1", ArchTag: arch, Verdict: verdict, Failure: failure, FinishedAt: now.UTC().Format(time.RFC3339Nano)}
	}
	own, shared := t.TempDir(), t.TempDir()
	learned := func(arch, control string) string {
		t.Helper()
		rules, err := LearnNameRules([]string{own, shared, filepath.Join(own, "none")}, arch, control, now)
		if err != nil {
			t.Fatal(err)
		}
		var got []string
		for _, r := range rules {
			got = append(got, r.Severity+" "+r.ID)
		}
		return strings.Join(got, ", ")
	}
	writeBuild(t, own, datarsi.VisibilityPublic, step("a", "gfx1100", "FAIL_COMPILE", unknownArg), launchLimited)
	// These say neither that the kernel built nor that it did not. A private kernel and another backend do not count.
	for _, verdict := range []string{"REJECTED_T0", "REJECTED_T1", "TIMEOUT", "VOID", ""} {
		writeBuild(t, shared, datarsi.VisibilityPublic, step("run-"+verdict, "gfx1100", verdict, unknownArg), launchLimited)
	}
	writeBuild(t, shared, datarsi.VisibilityPrivate, step("nda", "gfx1100", "FAIL_COMPILE", unknownArg), launchLimited)
	writeBuild(t, shared, datarsi.VisibilityPublic, step("cuda", "sm_89", "GAIN", ""), launchLimited)
	if got := learned("gfx1100", launchPlain); got != "warning ER-API-ROCM-ARG-MAXNREG" {
		t.Errorf("after one campaign: %q", got)
	}
	writeBuild(t, shared, datarsi.VisibilityPublic, step("b", "gfx1201", "COMPILE_ERROR", unknownArg), launchOther)
	// Earlier releases called a kernel wrong when the compiler refused it in a contract probe.
	for i, why := range []string{"candidate raised " + unknownArg, "P1: candidate failed to load: " + unknownArg} {
		writeBuild(t, shared, datarsi.VisibilityPublic, step("old", "gfx1100", "FAIL_CHECK", why), strings.Repeat("\n", i+1)+launchLimited)
	}
	if got := learned("gfx1100", launchPlain); got != "error ER-API-ROCM-ARG-MAXNREG" {
		t.Errorf("after two campaigns in two datasets: %q", got)
	}
	if got := learned("gfx1100", launchLimited); got != "" {
		t.Errorf("the control uses the name and builds: %q", got)
	}
	if got := learned("sm_89", launchPlain) + learned("unknown", launchPlain); got != "" {
		t.Errorf("rules for another backend: %q", got)
	}
	writeBuild(t, shared, datarsi.VisibilityPublic, step("c", "gfx1100", "INCORRECT_ORACLE", ""), "# new toolchain\n"+launchLimited)
	if got := learned("gfx1100", launchPlain); got != "" {
		t.Errorf("a kernel with the name builds now, though its result is wrong: %q", got)
	}

	if err := os.RemoveAll(filepath.Join(shared, datarsi.VisibilityPublic, "blobs")); err != nil {
		t.Fatal(err)
	}
	if _, err := LearnNameRules([]string{own, shared}, "gfx1100", launchPlain, now); err == nil || !strings.Contains(err.Error(), shared) {
		t.Errorf("a dataset without its sources: %v", err)
	}
}

// A name that a kernel of the corpora uses is known to the backend, whatever the campaigns say.
func TestAKnownGoodKernelRefutesANameRule(t *testing.T) {
	dir, now := t.TempDir(), time.Now()
	src := "def run(kernel, x):\n    kernel[(1,)](x, num_stages=1)\n    return x\n"
	for _, run := range []string{"a", "b"} {
		writeBuild(t, dir, datarsi.VisibilityPublic, datarsi.CorpusStep{RunID: run, StepID: run + "-s1", ArchTag: "gfx1100", Verdict: "FAIL_COMPILE",
			Failure: "ValueError: num_stages is out of range", FinishedAt: now.UTC().Format(time.RFC3339Nano)}, "# "+run+"\n"+src)
	}
	rules, err := LearnNameRules([]string{dir}, "gfx1100", "", now)
	if err != nil || len(rules) > 0 {
		t.Fatalf("got %+v, %v", rules, err)
	}
}

func TestANameRuleReadsCodeOnly(t *testing.T) {
	rule := nameRulesFrom([]build{
		{run: "a", step: "a-s1", source: launchLimited, failure: unknownArg, at: time.Now()},
		{run: "b", step: "b-s1", source: launchOther, failure: unknownArg, at: time.Now()},
	}, "rocm", time.Now())
	target := RuleTarget{Backend: "rocm", WaveWidth: 64}
	got := CheckVerifierRules("# note\n"+launchLimited, target, rule)
	if len(got) != 1 || got[0].Severity != "error" || got[0].Line != 3 || !strings.Contains(got[0].Excerpt, "maxnreg=64") || !strings.Contains(got[0].Message, unknownArg) {
		t.Errorf("a kernel that uses the name: %+v", got)
	}
	if got := CheckVerifierRules("# kernel(x, maxnreg=64) fails on ROCm\n"+launchPlain, target, rule); len(got) > 0 {
		t.Errorf("a comment is no use: %+v", got)
	}
	if got := CheckVerifierRules(launchLimited, RuleTarget{Backend: "cuda", WaveWidth: 32}, rule); len(got) > 0 {
		t.Errorf("the rule is for ROCm: %+v", got)
	}
}

func TestNameRuleLinesPutRefusalsFirst(t *testing.T) {
	rule := func(id, sev, backend string) VerifierRule {
		return VerifierRule{ID: id, Severity: sev, APIName: "x=", Pattern: "x", Description: "about " + id, Backends: []string{backend}}
	}
	rules := []VerifierRule{rule("w1", "warning", "rocm"), rule("w2", "warning", "rocm"), rule("cuda", "error", "cuda"), rule("e1", "error", "rocm"),
		{ID: "ER-HAND", Severity: "error", Pattern: "y", Description: "no name rule"}}
	got := strings.Join(NameRuleLines(rules, "gfx1100", 2), "\n")
	if got != "[e1] T0 rejects this: about e1\n[w1] Avoid this: about w1" {
		t.Errorf("got %q", got)
	}
}
