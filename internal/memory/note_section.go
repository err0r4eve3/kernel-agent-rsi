package memory

import (
	"iter"
	"strings"
)

// The sections of a distilled note. The writer of the notes and each of its readers use these headings.
const (
	NoteGains = "## Verified Gains (technique-card)"
	NoteAnti  = "## Deterministic Anti-Strategies (anti-strategy)"
	NoteObs   = "## Observations"
	NoteRules = "## Conditional Search Rules (proposal / diagnosis / switching)"
)

// NoteSection returns the section that a heading line starts, or "" for another heading. A handwritten heading only
// has to contain the name of the section.
func NoteSection(heading string) string {
	low := strings.ToLower(heading)
	switch {
	case strings.Contains(low, "verified gains"):
		return NoteGains
	case strings.Contains(low, "anti-strategies"):
		return NoteAnti
	case strings.Contains(low, "observations"):
		return NoteObs
	case strings.Contains(low, "conditional search rules"):
		return NoteRules
	}
	return ""
}

// NoteBullets yields the section and the text of each bullet line of a note body. It leaves out the line that counts
// the omitted episodes.
func NoteBullets(body string) iter.Seq2[string, string] {
	return func(yield func(string, string) bool) {
		section := ""
		for line := range strings.SplitSeq(body, "\n") {
			t := strings.TrimSpace(line)
			if strings.HasPrefix(t, "## ") {
				section = NoteSection(t)
				continue
			}
			item, ok := strings.CutPrefix(t, "- ")
			if ok && !strings.HasPrefix(item, "... (") && !yield(section, item) {
				return
			}
		}
	}
}
