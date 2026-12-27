package harness

import (
	"cmp"
	"regexp"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// RuleTarget is the hardware that a kernel is checked for. Empty fields are unknown.
type RuleTarget struct {
	Backend   string
	WaveWidth int
}

// ruleTargetOf reads the target from an explicit policy first and from the arch spec second.
func ruleTargetOf(pol *verify.PreflightPolicy, arch *verify.ArchSpec) RuleTarget {
	var t RuleTarget
	if arch != nil {
		t = ruleTargetOfArch(arch.Name)
	}
	if p := verify.PolicyWithArch(pol, arch); p != nil {
		if named := ruleTargetOfBackend(p.TargetBackend); named.Backend != "" && named.Backend != t.Backend {
			t = named
		}
		if p.TargetWarpSize != nil {
			t.WaveWidth = int(*p.TargetWarpSize)
		}
	}
	if t.Backend == "cuda" && t.WaveWidth == 0 {
		t.WaveWidth = 32
	}
	return t
}

func ruleTargetOfArch(name string) RuleTarget {
	c := verify.ClassifyArch(name)
	return RuleTarget{Backend: c.Backend, WaveWidth: c.WaveWidth}
}

// ruleTargetOfBackend reads a policy backend under any of its names, such as hip for rocm or metax for maca.
// A name that nobody knows leaves the target unknown, so that scoped rules still warn.
func ruleTargetOfBackend(name string) RuleTarget {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "hcu", "hygon": // runs the ROCm stack
		return RuleTarget{Backend: "rocm"}
	}
	return ruleTargetOfArch(name)
}

type ruleReach int

const (
	ruleElsewhere ruleReach = iota // the rule is for other hardware
	ruleUnsure                     // the rule is limited to some hardware and the target is unknown
	ruleApplies
)

// reach tells whether the rule is meant for the target. A rule without a scope is meant for all hardware.
func (r VerifierRule) reach(t RuleTarget) ruleReach {
	out := ruleApplies
	if len(r.Backends) > 0 {
		switch {
		case t.Backend == "":
			out = ruleUnsure
		case !slices.Contains(r.Backends, t.Backend):
			return ruleElsewhere
		}
	}
	if len(r.WaveWidths) > 0 {
		switch {
		case t.WaveWidth == 0:
			out = ruleUnsure
		case !slices.Contains(r.WaveWidths, t.WaveWidth):
			return ruleElsewhere
		}
	}
	return out
}

const (
	ruleWarp64Mask    = "ER-WARP64_MASK"
	ruleNonCUDAPTXAsm = "ER-NONCUDA-PTX-ASM"
	ruleClusterPrefix = "ER-CLUSTER-"
)

// withKnownScope fills the scope of mined rules that were saved before rules had one. A cluster rule says
// nothing about where its failures happened, so it can only warn until it is mined again.
func (r VerifierRule) withKnownScope() VerifierRule {
	if len(r.Backends) > 0 || len(r.WaveWidths) > 0 {
		return r
	}
	switch id := strings.ToUpper(strings.TrimSpace(r.ID)); {
	case id == ruleWarp64Mask:
		r.WaveWidths = []int{64}
	case id == ruleNonCUDAPTXAsm:
		r.Backends = []string{"maca", "rocm"}
	case strings.HasPrefix(id, ruleClusterPrefix):
		r.Severity = "warning"
	}
	return r
}

func withKnownScopes(rules []VerifierRule) []VerifierRule {
	for i := range rules {
		rules[i] = rules[i].withKnownScope()
	}
	return rules
}

// scopeToEvidence limits a rule to the hardware on which its failures were seen.
func (r VerifierRule) scopeToEvidence(archs []string) VerifierRule {
	for _, a := range archs {
		t := ruleTargetOfArch(a)
		if t.Backend == "" || t.WaveWidth == 0 {
			continue
		}
		if !slices.Contains(r.Backends, t.Backend) {
			r.Backends = append(r.Backends, t.Backend)
		}
		if !slices.Contains(r.WaveWidths, t.WaveWidth) {
			r.WaveWidths = append(r.WaveWidths, t.WaveWidth)
		}
	}
	slices.Sort(r.Backends)
	slices.SortFunc(r.WaveWidths, cmp.Compare[int])
	return r.withKnownScope()
}

// forAnyTarget drops the scope of the rules that may or may not be meant for the target. A gate that decides
// whether a rule may go live has to assume that the rule applies.
func forAnyTarget(t RuleTarget, rules []VerifierRule) []VerifierRule {
	out := slices.Clone(rules)
	for i, r := range out {
		if r.reach(t) == ruleUnsure {
			out[i].Backends, out[i].WaveWidths = nil, nil
		}
	}
	return out
}

// scopedRegexp is a compiled rule that only looks at samples from hardware the rule can be meant for.
type scopedRegexp struct {
	re   *regexp.Regexp
	rule VerifierRule
}

func (s scopedRegexp) hits(tc RuleReplayCase) bool {
	return s.rule.reach(ruleTargetOfArch(tc.Arch)) != ruleElsewhere && s.re.MatchString(tc.Source)
}
