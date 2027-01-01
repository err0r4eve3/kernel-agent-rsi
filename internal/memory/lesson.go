package memory

import (
	"regexp"
	"strings"
	"time"
)

var (
	// Campaign candidates are stored as sources/<sha256>.<ext>, so this prefix names no technique.
	hashScreenRe = regexp.MustCompile(`\bscreen [0-9a-f]{64}\.\w+ `)
	retestRe     = regexp.MustCompile(`^re-test of \S+ with fresh inputs: `)
	verdictTagRe = regexp.MustCompile(`\bverdict=\S+ ?`)
)

// NamesOnlySourceHash reports whether text identifies a candidate only by its content-addressed file name.
func NamesOnlySourceHash(text string) bool {
	return hashScreenRe.MatchString(text)
}

// ClipRunes shortens text to maxRunes without splitting a multi-byte character.
func ClipRunes(text string, maxRunes int) string {
	r := []rune(text)
	if maxRunes <= 3 || len(r) <= maxRunes {
		return text
	}
	return string(r[:maxRunes-3]) + "..."
}

// Outcome returns the one-line summary without the source hash and the verdict that every reader prints apart.
func (ep Episode) Outcome() string {
	s := strings.Join(strings.Fields(ep.Summary), " ")
	if !machineSummaryRe.MatchString(s) {
		return s
	}
	s = retestRe.ReplaceAllString(hashScreenRe.ReplaceAllString(s, ""), "re-tested: ")
	return strings.TrimSpace(verdictTagRe.ReplaceAllString(s, ""))
}

// machineSummaryRe matches the summaries that the funnel and the champion re-test write by themselves.
var machineSummaryRe = regexp.MustCompile(`^(?:screen [0-9a-f]{64}\.|re-test of )`)

// NamesTechnique reports whether Lesson says what was changed, and not only what was measured.
func (ep Episode) NamesTechnique() bool {
	return ep.Lesson(maxExcerptChars) != ep.Outcome() || !machineSummaryRe.MatchString(ep.Summary)
}

// Lesson returns what an experiment changed and what it measured. Content holds the agent's hypothesis for
// experiments; raw JSON evidence and other kinds fall back to the outcome alone.
func (ep Episode) Lesson(maxHypothesisRunes int) string {
	hyp := strings.Join(strings.Fields(ep.Content), " ")
	if ep.Kind != "experiment" || hyp == "" || strings.HasPrefix(hyp, "{") || strings.HasPrefix(hyp, "[") {
		return ep.Outcome()
	}
	return ClipRunes(hyp, maxHypothesisRunes) + " => " + ep.Outcome()
}

// EvidenceDate returns the UTC day on which the episode was recorded, or "" when the timestamp is unusable.
func (ep Episode) EvidenceDate() string {
	ts := strings.TrimSpace(ep.Timestamp)
	if t, err := time.Parse(time.RFC3339, ts); err == nil {
		return t.UTC().Format(time.DateOnly)
	}
	day := ts[:min(len(ts), len(time.DateOnly))]
	if _, err := time.Parse(time.DateOnly, day); err != nil {
		return ""
	}
	return day
}
