package harness

import (
	"context"
	"errors"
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

func TestMicroFailureNamesTheProbeAndTheRule(t *testing.T) {
	c := &OperatorContract{Preconditions: []PreconditionSpec{{ID: "P1", Statement: "a"}, {ID: "P2", Statement: "b"}, {ID: "P6", Statement: "c"}}}
	mc := MicroCounterexampleSpec{Name: "suite", SubCases: []MicroSubCase{{Name: "tail", PreconditionID: "P2"}}}
	for stderr, want := range map[string][2]string{
		"tail: out[0] 3/9 elements outside tol":              {"tail", "P2"},
		"P6: tail: mutated input arg[0] in place":            {"tail", "P6"},
		"P1: no entry; P6: no return":                        {"suite", "P1"},
		"warning: noise\ntail: bad\nException ignored in: x": {"tail", "P2"},
		"Segmentation fault":                                 {"suite", ""},
	} {
		if name, id := c.attributeMicroFailure(mc, stderr); name != want[0] || id != want[1] {
			t.Errorf("%q: got %s %s, want %v", stderr, name, id, want)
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

// A probe that is listed nowhere or whose inputs lose their strides reports success without testing the rule.
func TestShippedContractsRunEveryProbeWithItsStrides(t *testing.T) {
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
		for _, mc := range c.MicroCases {
			listed := map[string]bool{}
			for _, sc := range mc.SubCases {
				listed[sc.Name] = true
			}
			for _, m := range probeName.FindAllStringSubmatch(mc.ScriptBody, -1) {
				if !listed[m[1]] {
					t.Errorf("%s: probe %s is not in sub_cases", p, m[1])
				}
			}
			if strings.Contains(mc.ScriptBody, "skip_names") {
				t.Errorf("%s: the driver skips probes by name", p)
			}
			if n := strings.Count(mc.ScriptBody, "[_karsi_copy(t) for t in cargs]"); n != 2 {
				t.Errorf("%s: control and candidate inputs must keep offset and strides, got %d such copies", p, n)
			}
		}
	}
}
