package harness

import (
	"context"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func writeFile(t *testing.T, path, body string) string {
	t.Helper()
	if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func shellCase(name, body string) MicroCounterexampleSpec {
	return MicroCounterexampleSpec{Name: name, PreconditionID: "P1", CheckCmd: []string{"/bin/sh", "-c", body, "sh", "{candidate}"}}
}

// TestUncheckedContractIsNeverRecordedAsVerified covers absence-as-pass: a check that did not run is no evidence.
func TestUncheckedContractIsNeverRecordedAsVerified(t *testing.T) {
	ctx, dir := context.Background(), t.TempDir()
	ctrl := writeFile(t, filepath.Join(dir, "ctrl.py"), "control\n")
	champ := writeFile(t, filepath.Join(dir, "champ.py"), "champion\n")
	pre := []PreconditionSpec{{ID: "P1", Statement: "rule"}}
	ok, skip := shellCase("ok", "exit 0"), shellCase("skip", "exit 77")
	for name, cases := range map[string][]MicroCounterexampleSpec{
		"every probe skipped": {skip},
		"one probe skipped":   {ok, skip},
		"no check at all":     nil,
	} {
		c := &OperatorContract{Task: "op", Preconditions: pre, MicroCases: cases}
		if err := VerifyContractZeroFP(ctx, c, ctrl, []string{champ}, dir); !errors.Is(err, ErrContractUnverified) {
			t.Errorf("%s: want ErrContractUnverified, got %v", name, err)
		}
		if _, _, err := RatchetContractAgainstChampion(ctx, c, ctrl, champ, dir); err != nil {
			t.Fatal(err)
		}
		if c.ControlVerifiedSHA != "" || len(c.VerifiedChampionSHAs) != 0 {
			t.Errorf("%s: recorded as verified: %+v", name, c)
		}
	}

	c := &OperatorContract{Task: "op", Preconditions: pre, MicroCases: []MicroCounterexampleSpec{ok}}
	if err := VerifyContractZeroFP(ctx, c, ctrl, []string{champ}, dir); err != nil || c.ControlVerifiedSHA == "" || len(c.VerifiedChampionSHAs) != 1 {
		t.Errorf("a contract whose probes ran must be verified: %v %+v", err, c)
	}

	// A skipped probe must not hide the failure of another one.
	c = &OperatorContract{Task: "op", Preconditions: pre, MicroCases: []MicroCounterexampleSpec{skip, shellCase("fp", `! grep -q champion "$1"`)}}
	if err := VerifyContractZeroFP(ctx, c, ctrl, []string{champ}, dir); err == nil || errors.Is(err, ErrContractUnverified) {
		t.Errorf("want a false positive on the champion, got %v", err)
	}

	// Each check has its own control result: the first one fails on the control, the second one refutes the champion.
	c = &OperatorContract{Task: "op", Preconditions: pre, MicroCases: []MicroCounterexampleSpec{
		shellCase("not for this control", "exit 1"), shellCase("fp", `! grep -q champion "$1"`)}}
	if pruned, _, err := RatchetContractAgainstChampion(ctx, c, ctrl, champ, dir); err != nil || len(pruned) != 1 || pruned[0] != "micro_case:fp" {
		t.Errorf("pruned %v, err %v", pruned, err)
	}
}

// A suite once stopped at its first failure and blamed the precondition of that probe. All six failures of the real
// campaign r3-r1 were a wrong LSE merge (P5), and each report blamed the index domain (P2) that the first probe tests.
func TestMicroFailureBlamesOnlyWhatTheProbesShow(t *testing.T) {
	c := &OperatorContract{Preconditions: []PreconditionSpec{{ID: "P1", Statement: "a"}, {ID: "P2", Statement: "b"}, {ID: "P5", Statement: "c"}, {ID: "P6", Statement: "d"}}}
	suite := MicroCounterexampleSpec{Name: "suite", ScriptBody: "index logits tail suite", SubCases: []MicroSubCase{
		{Name: "index", PreconditionID: "P2"}, {Name: "logits", PreconditionID: "P5"}, {Name: "tail", PreconditionID: "P2"}}}
	single := MicroCounterexampleSpec{Name: "logits", PreconditionID: "P5", SubCases: suite.SubCases[1:2]}
	for name, tc := range map[string]struct {
		mc             MicroCounterexampleSpec
		stdout, stderr string
		failed, passed string
		blamed         string
	}{
		"wrong everywhere": {suite, "run tail\nfailed tail\nrun index\nfailed index\nrun logits\nfailed logits\n",
			"tail: out[1] 3/9\nindex: out[1] 9/9\nlogits: out[1] 9/9\n", "tail index logits", "", ""},
		"one precondition": {suite, "run tail\nfailed tail\nrun index\nfailed index\nrun logits\nok logits\n",
			"tail: out[0] 3/9\nindex: out[0] 9/9\n", "tail index", "logits", "P2"},
		"two preconditions": {suite, "run tail\nfailed tail\nrun index\nok index\nrun logits\nfailed logits\n",
			"tail: out[0] 3/9\nlogits: out[0] 9/9\n", "tail logits", "index", ""},
		"a measured violation needs no other probe": {suite, "run tail\nfailed tail\n",
			"P6: tail: mutated input arg[0] in place\n", "tail", "", "P6"},
		"a fault that ends the process": {suite, "run tail\nok tail\nrun logits\n",
			"Memory access fault by GPU node-1. Reason: Page not present\n", "logits", "tail", "P5"},
		"an older suite, first probe":    {suite, "", "warning: noise\nindex: out[0] 9/9\nException ignored in: x\n", "index", "", ""},
		"an older suite, second probe":   {suite, "", "logits: out[0] 9/9\n", "logits", "index", "P5"},
		"a check of the source":          {suite, "", "P1: the suite needs run()\n", "suite", "", "P1"},
		"a probe of its own":             {single, "", "logits: out[0] 9/9\n", "logits", "", "P5"},
		"a probe of its own that faults": {single, "", "Segmentation fault\n", "", "", "P5"},
		"a suite without any label":      {suite, "", "Segmentation fault\n", "", "", ""},
	} {
		failed, passed := c.readProbes(tc.mc, tc.stdout, tc.stderr, "signal: aborted")
		var names []string
		for _, p := range failed {
			names = append(names, p.name)
		}
		if got := strings.Join(names, " "); got != tc.failed {
			t.Errorf("%s: failed %q, want %q", name, got, tc.failed)
		}
		if got := strings.Join(passed, " "); got != tc.passed {
			t.Errorf("%s: passed %q, want %q", name, got, tc.passed)
		}
		if got := tc.mc.blamedPrecondition(failed, passed); got != tc.blamed {
			t.Errorf("%s: blamed %q, want %q", name, got, tc.blamed)
		}
	}
}

// A hang gives no message of its own, so the report has to say where it happened and what failed before.
func TestAProbeThatHangsIsNamed(t *testing.T) {
	dir := t.TempDir()
	cand := writeFile(t, filepath.Join(dir, "cand.sh"), "")
	c := &OperatorContract{Task: "op", RunnerCmd: []string{"sh", "{script}"},
		Preconditions: []PreconditionSpec{{ID: "P2", Statement: "a"}, {ID: "P5", Statement: "b"}},
		MicroCases: []MicroCounterexampleSpec{{Name: "suite", TimeoutMillis: 300,
			ScriptBody: "echo run index; echo 'index: out[0] 9/9' >&2; echo failed index; echo run logits; sleep 5",
			SubCases:   []MicroSubCase{{Name: "index", PreconditionID: "P2"}, {Name: "logits", PreconditionID: "P5"}}}}}
	rep, err := RunMicroCounterexamples(context.Background(), c, cand, cand, dir)
	want := "out[0] 9/9 | logits: the process ended during this probe: timed out after 300ms"
	if err != nil || strings.Join(rep.FailedCases, " ") != "index logits" || !strings.HasPrefix(rep.Diagnostic, want) {
		t.Errorf("want failed probes index and logits and %q, got %+v %v", want, rep, err)
	}
}

// A kernel that never ran breaks no precondition, whatever the failure line names. After a probe that passed, it did run.
func TestAKernelThatDidNotBuildBlamesNoPrecondition(t *testing.T) {
	dir := t.TempDir()
	cand := writeFile(t, filepath.Join(dir, "cand.sh"), "")
	for script, want := range map[string]MicroEvalReport{
		"echo run a; echo 'a: did not build: x' >&2; echo failed a; echo run b; echo 'b: did not build: x' >&2; echo failed b; exit 70":     {NotBuilt: true, Diagnostic: "did not build: x"},
		"echo run a; echo 'a: did not build: x' >&2; echo failed a; echo run b; echo 'b: did not build: y (z)' >&2; echo failed b; exit 70": {NotBuilt: true, Diagnostic: "did not build: x | b: did not build: y"},
		"echo 'P1: failed to load: x' >&2; exit 70":                                                 {NotBuilt: true, Diagnostic: "failed to load: x"},
		"echo 'P1: no entry' >&2; exit 1":                                                           {ViolatedPreconditionID: "P1", Diagnostic: "no entry"},
		"echo run a; echo ok a; echo run b; echo 'b: did not build: x' >&2; echo failed b; exit 70": {ViolatedPreconditionID: "P2", Diagnostic: "did not build: x"},
	} {
		c := &OperatorContract{Task: "op", RunnerCmd: []string{"sh", "{script}"},
			Preconditions: []PreconditionSpec{{ID: "P1", Statement: "entry"}, {ID: "P2", Statement: "tail"}},
			MicroCases: []MicroCounterexampleSpec{{Name: "suite", ScriptBody: script,
				SubCases: []MicroSubCase{{Name: "a", PreconditionID: "P2"}, {Name: "b", PreconditionID: "P2"}}}}}
		rep, err := RunMicroCounterexamples(context.Background(), c, cand, cand, dir)
		if err != nil || rep.Passed || rep.NotBuilt != want.NotBuilt || rep.ViolatedPreconditionID != want.ViolatedPreconditionID || rep.Diagnostic != want.Diagnostic {
			t.Errorf("%s:\ngot  %+v %v\nwant %+v", script, rep, err, want)
		}
		if want.NotBuilt && rep.SummaryLine() != want.Diagnostic {
			t.Errorf("the summary must only say why it did not build: %q", rep.SummaryLine())
		}
	}
}

// The system python3 often has no torch, and then every probe would be skipped.
func TestProbesRunWithTheInterpreterOfTheJudge(t *testing.T) {
	dir := t.TempDir()
	cand := writeFile(t, filepath.Join(dir, "cand.py"), "")
	python := writeFile(t, filepath.Join(dir, "python"), "#!/bin/sh\nexit 0\n")
	c := &OperatorContract{Task: "op", MicroCases: []MicroCounterexampleSpec{{Name: "x", ScriptBody: "import sys; sys.exit(77)"}}}
	for want, contract := range map[bool]*OperatorContract{false: c, true: c.WithInterpreter(python)} {
		rep, err := RunMicroCounterexamples(context.Background(), contract, cand, cand, dir)
		if err != nil || rep.Verified() != want {
			t.Errorf("want verified=%v, got %+v %v", want, rep, err)
		}
	}
}

var updateContracts = flag.Bool("update", false, "write the shared suite into the shipped contracts")

const (
	sharedSuitePath  = "../../examples/_shared/karsi_contract_suite.py"
	sharedSuiteFirst = "\"\"\"Runs the probes of an operator contract"
	sharedSuiteCall  = "\n\nif __name__ == \"__main__\":\n"
)

// Six copies of the suite had drifted apart. A probe that is listed nowhere, or whose inputs lose their strides,
// reports success without testing the rule.
func TestShippedContractsRunEveryProbeWithTheSharedSuite(t *testing.T) {
	raw, err := os.ReadFile(sharedSuitePath)
	if err != nil {
		t.Fatal(err)
	}
	suite := string(raw)
	if n := strings.Count(suite, "[_karsi_copy(t) for t in cargs]"); n != 2 {
		t.Errorf("control and candidate inputs must keep offset and strides, got %d such copies", n)
	}
	paths, err := filepath.Glob("../../examples/*/contracts/*.json")
	if err != nil || len(paths) == 0 {
		t.Fatalf("no shipped contracts: %v", err)
	}
	probeName := regexp.MustCompile(`"name": "([^"]+)"`)
	for _, p := range paths {
		c, err := LoadOperatorContract(p)
		if err != nil {
			t.Fatal(err)
		}
		mc := &c.MicroCases[0]
		at, call := strings.Index(mc.ScriptBody, sharedSuiteFirst), strings.LastIndex(mc.ScriptBody, sharedSuiteCall)
		if at < 0 || call < at {
			t.Errorf("%s: the script does not hold the shared suite", p)
			continue
		}
		if mc.ScriptBody[at:call] != suite {
			if !*updateContracts {
				t.Errorf("%s: the script holds another version of %s; run: go test ./internal/harness -run TestShippedContracts -args -update", p, sharedSuitePath)
				continue
			}
			mc.ScriptBody = mc.ScriptBody[:at] + suite + mc.ScriptBody[call:]
			if _, err := SaveOperatorContract(p, *c); err != nil {
				t.Fatal(err)
			}
		}
		listed := map[string]bool{}
		for _, sc := range mc.SubCases {
			listed[sc.Name] = true
		}
		for _, m := range probeName.FindAllStringSubmatch(mc.ScriptBody, -1) {
			if !listed[m[1]] {
				t.Errorf("%s: probe %s is not in sub_cases", p, m[1])
			}
		}
	}
}
