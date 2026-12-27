package harness

import (
	"context"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestMinedRuleStaysOnItsHardware(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	bad := func(id, src string) datarsi.Trajectory {
		return datarsi.Trajectory{EpisodeID: id, CampaignID: "c", Verdict: "REJECTED_T0", ArchTag: "gfx90a", AfterSlice: src, TraceExcerpt: "KP11 0xffffffff mask on warp64"}
	}
	const cuda32 = "unsigned m = __ballot_sync(0xffffffff, pred);"
	if _, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		bad("bad-1", "uint64_t m = 0xffffffff;"), bad("bad-2", "unsigned mask = 0xFFFFFFFF;"),
		{EpisodeID: "good-1", CampaignID: "c", Verdict: "GAIN", SpeedupPct: 18, ArchTag: "sm_89", AfterSlice: cuda32},
	}, datarsi.IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	rec, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{RunID: "r", CampaignID: "c", StateDir: stateDir, MinRepeats: 2})
	if err != nil || !rec.Approved {
		t.Fatalf("a legal 32-lane kernel must not block a 64-lane rule: %+v err=%v", rec, err)
	}
	rules, err := LoadVerifierRules(stateDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		arch          string
		errors, warns int
	}{{"sm_89", 0, 0}, {"gfx1100", 0, 0}, {"gfx90a", 1, 0}, {"maca-c600", 1, 0}, {"", 0, 1}} {
		var spec *verify.ArchSpec
		if tc.arch != "" {
			spec = &verify.ArchSpec{Name: tc.arch}
		}
		rep, err := LintKernelWithRules(nil, cuda32, nil, spec, rules)
		if err != nil || rep.ErrorCount != tc.errors || rep.WarningCount != tc.warns {
			t.Errorf("arch %q: got %d errors, %d warnings (err=%v), want %d and %d", tc.arch, rep.ErrorCount, rep.WarningCount, err, tc.errors, tc.warns)
		}
	}
}

// Rules saved before they had a scope must not keep rejecting kernels for other hardware.
func TestSavedRulesWithoutScopeAreLimited(t *testing.T) {
	dir := t.TempDir()
	if _, err := saveVerifierRules(dir, []VerifierRule{
		{ID: "ER-WARP64_MASK", Pattern: `0x[fF]{8}\b`, Severity: "error"},
		{ID: "ER-CLUSTER-OOM", Pattern: `big_buffer`, Severity: "error"},
		{ID: "ER-HOST_IO_IN_KERNEL", Pattern: `\bfopen\s*\(`, Severity: "error"},
	}); err != nil {
		t.Fatal(err)
	}
	rules, err := LoadVerifierRules(dir)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]string{}
	for _, d := range CheckVerifierRules("a = 0xffffffff;\nbig_buffer;\nfopen(x);", ruleTargetOfArch("sm_89"), rules) {
		got[d.RuleID] = d.Severity
	}
	if len(got) != 2 || got["ER-CLUSTER-OOM"] != "warning" || got["ER-HOST_IO_IN_KERNEL"] != "error" {
		t.Fatalf("got %v", got)
	}
}

// The corpus gates do not know the hardware of a kernel, so a scoped rule must not slip through them.
func TestCorpusGateCountsScopedRules(t *testing.T) {
	const src = "void kernel_main(void) {}"
	rule := VerifierRule{ID: "ER-X", Pattern: `void`, Severity: "error", Backends: []string{"cuda"}}
	for name, tc := range map[string]struct {
		policy *verify.PreflightPolicy
		want   bool
	}{
		"unknown target": {nil, true},
		"its target":     {&verify.PreflightPolicy{TargetBackend: "cuda"}, true},
		"other target":   {&verify.PreflightPolicy{TargetBackend: "rocm"}, false},
	} {
		if got, err := kernelRejectedByGate(src, nil, tc.policy, []VerifierRule{rule}, nil, false); err != nil || got != tc.want {
			t.Errorf("%s: rejected=%t err=%v, want %t", name, got, err, tc.want)
		}
	}
	rule.Severity = "warning"
	if got, _ := kernelRejectedByGate(src, nil, nil, []VerifierRule{rule}, nil, false); got {
		t.Error("a rule that only warns must not count as a rejection")
	}
}

// A policy may call the backend by any of its names. None of them may switch a scoped rule off.
func TestPolicyBackendNamesReachTheirRules(t *testing.T) {
	rule := VerifierRule{ID: ruleNonCUDAPTXAsm, Pattern: `ptx`, Severity: "error"}.withKnownScope()
	for name, want := range map[string]string{"rocm": "error", "hip": "error", "AMD": "error", "hygon": "error", "maca": "error", "metax": "error", "cuda": "", "who": "warning"} {
		got := ""
		for _, d := range CheckVerifierRules("ptx", ruleTargetOf(&verify.PreflightPolicy{TargetBackend: name}, nil), []VerifierRule{rule}) {
			got = d.Severity
		}
		if got != want {
			t.Errorf("backend %q: %q, want %q", name, got, want)
		}
	}
	if got := ruleTargetOf(&verify.PreflightPolicy{TargetBackend: "hip"}, &verify.ArchSpec{Name: "gfx90a"}); got != (RuleTarget{Backend: "rocm", WaveWidth: 64}) {
		t.Errorf("hip on gfx90a: %+v", got)
	}
}

// The gates know nothing about the hardware of a corpus file. A live 64-lane rule must not turn a legal 32-lane
// kernel into a false positive, and a new rule must still prove itself or be told the target.
func TestLiveScopedRuleSparesLegalKernelsOfUnknownHardware(t *testing.T) {
	const cuda32 = "unsigned m = __ballot_sync(0xffffffff, pred);"
	warp64 := VerifierRule{ID: ruleWarp64Mask, Pattern: `0x[fF]{8}\b`, Severity: "error"}.withKnownScope()
	live := []VerifierRule{warp64}
	cuda := &verify.PreflightPolicy{TargetBackend: "cuda"}
	for name, tc := range map[string]struct {
		live   []VerifierRule
		policy *verify.PreflightPolicy
		want   bool
	}{"live": {live, nil, false}, "new": {nil, nil, true}, "new with a target": {nil, cuda, false}} {
		if got, err := kernelRejectedByGate(cuda32, nil, tc.policy, []VerifierRule{warp64}, tc.live, false); err != nil || got != tc.want {
			t.Errorf("%s rule: rejected=%t err=%v, want %t", name, got, err, tc.want)
		}
	}
	other := VerifierRule{ID: "ER-HOST_IO_IN_KERNEL", Pattern: `\bfopen\s*\(`, Severity: "error"}
	cases := func(target RuleTarget) []RuleReplayCase {
		return []RuleReplayCase{{Name: "clean:a.cu", Source: cuda32, Target: target}, {Name: "bad", Source: "fopen(x);", ExpectHit: true}, {Name: "bad64", Source: "0xffffffff", ExpectHit: true}}
	}
	for name, tc := range map[string]struct {
		existing, proposed []VerifierRule
		target             RuleTarget
		want               bool
	}{
		"a new rule beside a live one": {live, []VerifierRule{other}, RuleTarget{}, true},
		"a live rule is mined again":   {live, []VerifierRule{warp64, other}, RuleTarget{}, true},
		"a new rule, unknown target":   {nil, live, RuleTarget{}, false},
		"a new rule, target elsewhere": {nil, live, ruleTargetOf(cuda, nil), true},
	} {
		if res, err := ValidateAndPromoteRules(tc.existing, tc.proposed, cases(tc.target)); err != nil || res.Approved != tc.want {
			t.Errorf("%s: approved=%t %v err=%v, want %t", name, res.Approved, res.Errors, err, tc.want)
		}
	}
}
