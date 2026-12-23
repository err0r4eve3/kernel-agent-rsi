package search

import (
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

const (
	maxParentDiffBytes  = 1200
	maxRepairDiffBytes  = 8000
	parentDiffContext   = 3
	maxFeedbackLogItems = 64
	maxFeedbackResults  = 3
	maxFeedbackFailures = 3
	maxFeedbackTrials   = 4
)

type feedbackKind int

const (
	feedbackResult  feedbackKind = iota // measured candidate: per-case verdicts, profile, diagnostics
	feedbackFailure                     // rejected or failed proposal
	feedbackTrial                       // draft measured inside a tool loop but not submitted
	feedbackState                       // current portfolio standing; only the newest one matters
)

type feedbackEvent struct {
	seq  int
	kind feedbackKind
	text string
}

// feedbackLog is the ordered evaluation feedback of one run. Each PrefixSession keeps its own
// read position, so Planner and Executor both receive every event exactly once.
type feedbackLog struct {
	seq    int
	events []feedbackEvent
}

func (l *feedbackLog) push(kind feedbackKind, text string) {
	if text = strings.TrimSpace(text); text == "" {
		return
	}
	l.seq++
	l.events = append(l.events, feedbackEvent{seq: l.seq, kind: kind, text: text})
	if len(l.events) > maxFeedbackLogItems {
		l.events = append([]feedbackEvent(nil), l.events[len(l.events)-maxFeedbackLogItems:]...)
	}
}

func (l *feedbackLog) snapshot() []feedbackEvent {
	return append([]feedbackEvent(nil), l.events...)
}

// renderFeedback formats the newest unseen events in chronological order within fixed caps.
func renderFeedback(events []feedbackEvent, afterSeq int) (string, int) {
	seen := afterSeq
	left := map[feedbackKind]int{feedbackResult: maxFeedbackResults, feedbackFailure: maxFeedbackFailures, feedbackTrial: maxFeedbackTrials, feedbackState: 1}
	limit := map[feedbackKind]int{feedbackResult: 2400, feedbackFailure: 600, feedbackTrial: maxTrialBytes, feedbackState: 240}
	label := map[feedbackKind]string{feedbackResult: "result", feedbackFailure: "failed", feedbackTrial: "tried, not submitted", feedbackState: "portfolio"}
	dup := make(map[string]bool)
	var lines []string
	for i := len(events) - 1; i >= 0; i-- {
		e := events[i]
		if e.seq <= afterSeq {
			break
		}
		if e.seq > seen {
			seen = e.seq
		}
		text := trimMax(e.text, limit[e.kind])
		if e.kind == feedbackTrial {
			text = clipBlock(e.text, limit[e.kind]) // a diff is unreadable on one line
		}
		line := "- " + label[e.kind] + ": " + text
		if left[e.kind] == 0 || dup[line] {
			continue
		}
		left[e.kind]--
		dup[line] = true
		lines = append([]string{line}, lines...)
	}
	return strings.Join(lines, "\n"), seen
}

// PreparedTurn is one rendered request that has not entered the session history yet.
// Parent and feedback positions advance only on CommitPrepared, so a failed or cancelled
// LLM call cannot make the session believe the model has seen content it never received.
type PreparedTurn struct {
	Delta    string
	Messages []ChatMessage

	commitDelta string
	parentID    string
	parentSrc   string
	parentSync  string
	feedbackSeq int
	lessons     string
}

// Prepare renders the next user turn: parent sync, unseen feedback, and the step or repair payload.
func (s *PrefixSession) Prepare(in DeltaInput, parentSource string, events []feedbackEvent) *PreparedTurn {
	s.mu.Lock()
	defer s.mu.Unlock()
	t := &PreparedTurn{parentID: in.ParentID, parentSrc: parentSource, feedbackSeq: s.feedbackSeq, lessons: s.lastLessons}
	t.parentSync = s.renderParentSyncLocked(in.ParentID, parentSource)
	in.ParentSync = t.parentSync
	if in.ActiveLessons == s.lastLessons {
		in.ActiveLessons = "" // already in this history
	} else if in.RepairAttempt == 0 {
		t.lessons = in.ActiveLessons
	}
	if in.RepairAttempt == 0 {
		in.Feedback, t.feedbackSeq = renderFeedback(events, s.feedbackSeq)
	} else {
		in.RepairBase = renderRepairBase(in.ParentID, parentSource, in.BrokenSource, s.hashlineBase)
	}
	t.Delta = FormatCompactDelta(in)
	t.commitDelta = t.Delta
	if in.RepairAttempt > 0 {
		// The broken window is only useful for the repair itself; keep history short.
		t.commitDelta = fmt.Sprintf("it%02d repair#%d fam=%s", in.Iteration, in.RepairAttempt, in.Family) + t.parentSync
	}
	t.Messages = s.snapshotLocked(t.Delta)
	return t
}

// CommitPrepared records a completed turn and advances the session's parent and feedback positions.
func (s *PrefixSession) CommitPrepared(t *PreparedTurn, compactAssistant string) {
	if t == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if t.parentSync != "" {
		s.lastParentID, s.lastParentSrc = t.parentID, t.parentSrc
	}
	if t.feedbackSeq > s.feedbackSeq {
		s.feedbackSeq = t.feedbackSeq
	}
	s.lastLessons = t.lessons
	s.commitLocked(t.commitDelta, compactAssistant)
}

// renderParentSyncLocked grounds the model on the exact parent its edits will be applied to.
// Diffs are always relative to the immutable baseline, so they stay valid after epoch compaction
// and when overlapping turns commit out of order. A parent that does not fit a small diff is sent
// as source; it is never cut, because edits must match the parent text exactly.
func (s *PrefixSession) renderParentSyncLocked(parentID, parentSource string) string {
	if parentID == "" || parentSource == "" || parentSource == s.lastParentSrc {
		return ""
	}
	if parentSource == s.baselineSrc {
		return fmt.Sprintf("\n## Parent Sync (%s)\nEdit the Baseline Source above, unchanged.", parentID)
	}
	diff, anchors, shifted := compactParentDiff(s.baselineSrc, parentSource)
	if len(diff) <= maxParentDiffBytes && !(s.hashlineBase && shifted) {
		out := fmt.Sprintf("\n## Parent Sync (root -> %s)\nEdit the Baseline Source with this diff applied.\n```diff\n%s\n```", parentID, diff)
		if s.hashlineBase {
			out += "\nCurrent anchors for the changed regions (other baseline anchors still hold):\n```\n" + anchors + "\n```"
		}
		return out
	}
	return fmt.Sprintf("\n## Parent Sync (%s)\nEdit this source; it replaces the Baseline Source.\n```\n%s\n```", parentID, formatSessionSource(parentSource, s.maxSourceBytes, s.hashlineBase))
}

// formatSessionSource renders source for a session. Anchors are only valid on the complete text,
// so an over-budget source falls back to focused windows without anchors.
func formatSessionSource(source string, maxBytes int, hashlines bool) string {
	if maxBytes > 0 && len(source) > maxBytes {
		return patch.FormatFocusedSource(source, maxBytes, nil)
	}
	if hashlines {
		return patch.FormatHashlines(source, 1, 0)
	}
	return source
}

// compactParentDiff keeps only changed lines plus a little context. It also returns hashline anchors
// for the kept regions and whether any unchanged line moved to a different line number.
func compactParentDiff(base, parent string) (diff, anchors string, shifted bool) {
	var ops []string
	for i, ln := range strings.Split(strings.TrimSuffix(memory.UnifiedDiff("root", "parent", base, parent), "\n"), "\n") {
		if i >= 3 && ln != "" { // skip ---, +++ and @@ headers
			ops = append(ops, ln)
		}
	}
	keep := make([]bool, len(ops))
	for i, op := range ops {
		if op[0] == ' ' {
			continue
		}
		for j := maxInt(0, i-parentDiffContext); j < len(ops) && j <= i+parentDiffContext; j++ {
			keep[j] = true
		}
	}
	var hunks, anchorParts []string
	oldLn, newLn, first, last := 0, 0, 0, 0
	flush := func() {
		if first > 0 {
			anchorParts = append(anchorParts, patch.FormatHashlines(parent, first, last))
		}
		first, last = 0, 0
	}
	for i, op := range ops {
		if op[0] != '+' {
			oldLn++
		}
		if op[0] != '-' {
			newLn++
		}
		if op[0] == ' ' && oldLn != newLn {
			shifted = true
		}
		if !keep[i] {
			flush()
			continue
		}
		if i == 0 || !keep[i-1] {
			hunks = append(hunks, fmt.Sprintf("@@ line %d @@", maxInt(1, newLn)))
		}
		hunks = append(hunks, op)
		if op[0] != '-' {
			if first == 0 {
				first = newLn
			}
			last = newLn
		}
	}
	flush()
	return strings.Join(hunks, "\n"), strings.Join(anchorParts, "\n"), shifted
}

// clipBlock bounds multi-line text without collapsing its line structure.
func clipBlock(s string, maxBytes int) string {
	s = strings.Trim(s, "\n")
	if len(s) <= maxBytes {
		return s
	}
	return strings.ToValidUTF8(s[:maxBytes], "") + "\n...[truncated]"
}

// renderRepairBase shows the source that a repair must edit. The history only keeps a shortened
// form of the failed edits, so without this the model cannot tell what it wrote or which text
// its next edits are matched against. It must agree with repairBases.
func renderRepairBase(parentID, parent, broken string, hashlines bool) string {
	if broken == "" || broken == parent {
		return fmt.Sprintf("\nYour last edits are NOT in effect. Send complete corrected edits against parent %s.", parentID)
	}
	diff, anchors, _ := compactParentDiff(parent, broken)
	out := fmt.Sprintf("\nThe broken candidate below was built from %s with your edits. Send only the fix, as edits against the broken candidate.", parentID)
	out += "\n## Broken Candidate (diff from " + parentID + ")\n```diff\n" + clipBlock(diff, maxRepairDiffBytes) + "\n```"
	if hashlines {
		out += "\nAnchors of the broken candidate:\n```\n" + clipBlock(anchors, maxRepairDiffBytes) + "\n```"
	}
	return out
}

// repairBases lists the sources that repair edits are tried against, in order. The broken candidate
// comes first because the repair request asks for edits against it; the parent still accepts a model
// that resends its whole change.
func repairBases(parent, broken string) []string {
	if broken == "" || broken == parent {
		return []string{parent}
	}
	return []string{broken, parent}
}
