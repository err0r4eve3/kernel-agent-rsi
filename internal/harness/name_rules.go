package harness

import (
	"cmp"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// A name rule says that a backend does not know a name of an API, such as an option of a launch. It comes from the
// builds of earlier campaigns: a compiler error names something that the kernel uses, and no kernel that built on this
// backend uses it. Each campaign learns the rules anew at its start, so that a kernel that uses the name and builds
// takes the rule away, and campaigns in other run roots count too.
const (
	// nameRuleErrorRuns is the number of campaigns, and of different kernels, that have to fail on a name before T0
	// refuses it. One of them gives a warning, because a message can name something that is not at fault, and a second
	// run of the same kernel says nothing new.
	nameRuleErrorRuns = 2
	// nameRuleErrorAge is how long a failure justifies an error. A refused kernel never reaches the compiler, so after
	// an upgrade of the toolchain only a rule that warns can be proved wrong.
	nameRuleErrorAge = 30 * 24 * time.Hour
)

var (
	// pyNameRe finds the names in a Python source. Strings, comments, attributes of self and the parameters of a def
	// match as a whole, so that the names in them do not count.
	pyNameRe = regexp.MustCompile(`(?s)""".*?"""|'''.*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|#[^\n]*|\b(?:self|cls)\.\w+` +
		`|\bdef\s+\w+\s*(\((?:[^()]|\([^()]*\))*\))` +
		`|[(,](?:\s|#[^\n]*)*([A-Za-z_]\w*)\s*=` +
		`|(\.\s*[A-Za-z_]\w*)`)
	pyParamRe   = regexp.MustCompile(`[(,](?:[\s*]|#[^\n]*)*([A-Za-z_]\w*)`)
	errorWordRe = regexp.MustCompile(`[A-Za-z_]\w{3,}`)
	// neverRanRe matches a wrong result that has no output behind it. The contract probes of earlier releases gave it
	// to a kernel that the compiler had refused.
	neverRanRe = regexp.MustCompile(`\bcandidate (?:raised|failed to load|did not build)\b`)
)

// apiNames returns the names that a Python source takes from an API, each with the first line that uses it: "name="
// for a keyword of a call, and ".name" for an attribute.
func apiNames(src string) map[string]int {
	used := make(map[string]int)
	var own []string
	for _, m := range pyNameRe.FindAllStringSubmatchIndex(src, -1) {
		var name string
		switch {
		case m[2] >= 0:
			for _, p := range pyParamRe.FindAllStringSubmatch(src[m[2]:m[3]], -1) {
				own = append(own, p[1]+"=")
			}
			continue
		case m[4] >= 0 && !strings.HasPrefix(src[m[1]:], "="):
			name = src[m[4]:m[5]] + "="
		case m[6] >= 0:
			name = strings.Join(strings.Fields(src[m[6]:m[7]]), "")
		default:
			continue
		}
		if used[name] == 0 {
			used[name] = strings.Count(src[:m[1]], "\n") + 1
		}
	}
	for _, name := range own {
		delete(used, name)
	}
	return used
}

// build is what the compiler of the backend said about one kernel.
type build struct {
	run, step, source string
	failure           string // why it did not build; "" for a kernel that did
	at                time.Time
}

// readBuilds returns the public builds of Python kernels for a backend, one per kernel for those that built. It leaves
// out the steps that do not say whether the kernel built. The control of a campaign built, or it had not started.
func readBuilds(datasetDir, backend string) ([]build, error) {
	steps, err := datarsi.ReadCorpusSteps(datasetDir, datarsi.VisibilityPublic)
	if err != nil {
		return nil, err
	}
	var out []build
	seen := make(map[string]bool)
	add := func(b build, path, sha string) error {
		if path == "" || b.failure == "" && seen[path] {
			return nil
		}
		raw, err := datarsi.ReadCorpusBlob(datasetDir, datarsi.VisibilityPublic, path, sha)
		if err != nil {
			return fmt.Errorf("step %s: %w", b.step, err)
		}
		seen[path] = seen[path] || b.failure == ""
		b.source = string(raw)
		out = append(out, b)
		return nil
	}
	for _, s := range steps {
		if s.SourceExt != ".py" || ruleTargetOfArch(s.ArchTag).Backend != backend {
			continue
		}
		b := build{run: s.RunID, step: s.StepID}
		if s.ParentStepID == "root" {
			if err := add(b, s.ParentBlobRelPath, s.ParentSHA256); err != nil {
				return nil, err
			}
		}
		switch verify.OutcomeOf(s.Verdict, "") {
		case verify.OutcomeUnknown, verify.OutcomeScreened, verify.OutcomeBrokeOff, verify.OutcomeVoided:
			continue
		case verify.OutcomeNotBuilt:
			if verify.CanonicalVerdict(s.Verdict, "") != "COMPILE_ERROR" || s.Failure == "" {
				continue
			}
			b.failure = s.Failure
		case verify.OutcomeWrong:
			if neverRanRe.MatchString(s.Failure) {
				continue
			}
		}
		b.at, _ = time.Parse(time.RFC3339Nano, cmp.Or(s.FinishedAt, s.CreatedAt)) // an unknown time is an old one
		if err := add(b, s.BlobRelPath, s.SourceSHA256); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// nameRulesFrom returns a rule for each API name that a compiler error names, that the failed kernel uses, and that no
// kernel uses that built.
func nameRulesFrom(builds []build, backend string, now time.Time) []VerifierRule {
	bad := make(map[string][]build)
	for _, b := range builds {
		if b.failure == "" {
			continue
		}
		used := apiNames(b.source)
		words := errorWordRe.FindAllString(b.failure, -1)
		slices.Sort(words)
		for _, w := range slices.Compact(words) {
			for _, name := range []string{w + "=", "." + w} {
				if used[name] > 0 {
					bad[name] = append(bad[name], b)
				}
			}
		}
	}
	for _, b := range builds {
		if b.failure != "" {
			continue
		}
		var used map[string]int
		for name := range bad {
			if !strings.Contains(b.source, strings.Trim(name, ".=")) {
				continue
			}
			if used == nil {
				used = apiNames(b.source)
			}
			if used[name] > 0 {
				delete(bad, name)
			}
		}
	}
	var rules []VerifierRule
	for name, failed := range bad {
		slices.SortFunc(failed, func(a, b build) int { return cmp.Or(a.at.Compare(b.at), cmp.Compare(a.step, b.step)) })
		last := failed[len(failed)-1]
		var steps []string
		runs, kernels := make(map[string]bool), make(map[string]bool)
		for _, b := range failed {
			steps = append(steps, b.step)
			runs[b.run], kernels[b.source] = true, true
		}
		word, role := strings.Trim(name, ".="), "ATTR"
		if strings.HasSuffix(name, "=") {
			role = "ARG"
		}
		r := VerifierRule{
			ID: "ER-API-" + strings.ToUpper(backend+"-"+role+"-"+word),
			Description: fmt.Sprintf("`%s` failed to compile on %s in %d campaign(s), and no kernel that uses it compiled there: %s",
				name, backend, len(runs), verify.ClipHead(last.failure, 200)),
			Pattern:          `\b` + word + `\b`,
			APIName:          name,
			Severity:         "warning",
			SourceEpisodeIDs: steps[max(0, len(steps)-8):],
			Backends:         []string{backend},
		}
		if min(len(runs), len(kernels)) >= nameRuleErrorRuns && now.Sub(last.at) < nameRuleErrorAge {
			r.Severity = "error"
		}
		rules = append(rules, r)
	}
	slices.SortFunc(rules, func(a, b VerifierRule) int { return cmp.Compare(a.ID, b.ID) })
	return rules
}

// LearnNameRules returns the name rules for the backend of arch that the public builds in the datasets support.
// control is a kernel that builds there.
func LearnNameRules(datasetDirs []string, arch, control string, now time.Time) ([]VerifierRule, error) {
	backend := ruleTargetOfArch(arch).Backend
	if backend == "" {
		return nil, nil
	}
	builds := []build{{source: control}}
	for _, dir := range datasetDirs {
		found, err := readBuilds(dir, backend)
		if err != nil {
			return nil, fmt.Errorf("builds in %s: %w", dir, err)
		}
		builds = append(builds, found...)
	}
	var rules []VerifierRule
	for _, r := range nameRulesFrom(builds, backend, now) {
		strict := r
		strict.Severity = "error"
		hits, skipped, err := checkNewRules([]VerifierRule{strict}, nil)
		if err != nil {
			return nil, err
		}
		if len(hits) > 0 {
			continue // a kernel that is known to be good uses the name
		}
		if len(skipped) > 0 {
			r.Severity = "warning" // this host has no such kernels to check the rule with
		}
		rules = append(rules, r)
	}
	return rules, nil
}

// NameRuleLines describes the name rules for the backend of arch, those that T0 enforces first.
func NameRuleLines(rules []VerifierRule, arch string, limit int) []string {
	var refused, warned []string
	for _, r := range rules {
		switch {
		case r.APIName == "" || r.reach(ruleTargetOfArch(arch)) != ruleApplies:
		case strings.EqualFold(r.Severity, "error"):
			refused = append(refused, fmt.Sprintf("[%s] T0 rejects this: %s", r.ID, r.Description))
		default:
			warned = append(warned, fmt.Sprintf("[%s] Avoid this: %s", r.ID, r.Description))
		}
	}
	lines := append(refused, warned...)
	return lines[:min(limit, len(lines))]
}
