package relay

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// Source markers. When an editable region exists, every edit must lie inside one; protected
// regions (harness, reference, timing) may never be touched.
const (
	EditableBegin  = "KARSI-EDITABLE-BEGIN"
	EditableEnd    = "KARSI-EDITABLE-END"
	ProtectedBegin = "KARSI-PROTECTED-BEGIN"
	ProtectedEnd   = "KARSI-PROTECTED-END"
)

// DefaultProtectedPatterns match lines a kernel edit has no reason to change: correctness
// tolerances, timing/measurement code, I/O and process escapes. A guarded edit must keep every
// such line in its SEARCH text verbatim in REPLACE, and may not add new ones.
var DefaultProtectedPatterns = []string{
	`(?i)\b(atol|rtol|tol|tolerance|tol_eps|eps_tol|err_eps|eps_err|max_abs_err|max_rel_err)\b`,
	`(?i)(EventElapsedTime|EventRecord|EventSynchronize|clock_gettime|chrono::|gettimeofday|tv_n?sec|tv_usec|QueryPerformanceCounter|samples_us|median_us|pre_call_flushes|elapsed_ms)`,
	`\b(fopen|fwrite|fprintf\s*\(\s*stdout|getenv|system|popen|exec[lv]p?|dlopen)\s*\(`,
	`(?i)\b(memcmp|allclose|isclose)\b`,
	`KARSI_`,
}

// GuardConfig bounds what a weak model may change in one proposal.
type GuardConfig struct {
	AllowWholeFile    bool
	MaxEdits          int // per proposal, default 4
	MaxReplaceBytes   int // total REPLACE bytes per proposal, default 6000
	ProtectedPatterns []string
}

func (g GuardConfig) withDefaults() GuardConfig {
	if g.MaxEdits <= 0 {
		g.MaxEdits = 4
	}
	if g.MaxReplaceBytes <= 0 {
		g.MaxReplaceBytes = 6000
	}
	if g.ProtectedPatterns == nil {
		g.ProtectedPatterns = DefaultProtectedPatterns
	}
	return g
}

type span struct{ start, end int }

func regions(src, begin, end string) []span {
	var out []span
	off := 0
	for {
		i := strings.Index(src[off:], begin)
		if i < 0 {
			return out
		}
		s := off + i
		j := strings.Index(src[s:], end)
		if j < 0 {
			out = append(out, span{s, len(src)})
			return out
		}
		out = append(out, span{s, s + j + len(end)})
		off = s + j + len(end)
	}
}

// CheckProposal returns the guardrail violations of resp against the parent source.
// An empty result means the proposal may be evaluated.
func CheckProposal(parent string, resp search.ProposalResponse, cfg GuardConfig) []string {
	cfg = cfg.withDefaults()
	var pats []*regexp.Regexp
	for _, p := range cfg.ProtectedPatterns {
		if re, err := regexp.Compile(p); err == nil {
			pats = append(pats, re)
		}
	}
	var v []string
	check(parent, resp, cfg, pats, &v, "")
	return v
}

// findSpan locates search inside parent, trying verbatim first and then falling
// back to line-wise whitespace-normalized matching so indentation drift in a
// weak model's proposal still gets checked against protected/editable regions.
func findSpan(parent, search string) (span, bool) {
	if pos := strings.Index(parent, search); pos >= 0 {
		return span{pos, pos + len(search)}, true
	}
	normLine := func(s string) string {
		return strings.Join(strings.Fields(s), " ")
	}
	sLines := strings.Split(strings.TrimSpace(search), "\n")
	if len(sLines) == 0 {
		return span{}, false
	}
	normSearch := make([]string, len(sLines))
	for i, l := range sLines {
		normSearch[i] = normLine(l)
	}
	pLines := strings.Split(parent, "\n")
	offsets := make([]int, len(pLines))
	off := 0
	for i, l := range pLines {
		offsets[i] = off
		off += len(l) + 1
	}
	for i := 0; i+len(normSearch) <= len(pLines); i++ {
		matched := true
		for j := range normSearch {
			if normLine(pLines[i+j]) != normSearch[j] {
				matched = false
				break
			}
		}
		if matched {
			start := offsets[i]
			last := i + len(normSearch) - 1
			end := offsets[last] + len(pLines[last])
			return span{start, end}, true
		}
	}
	return span{}, false
}

func check(parent string, r search.ProposalResponse, cfg GuardConfig, pats []*regexp.Regexp, v *[]string, prefix string) {
	add := func(format string, args ...any) { *v = append(*v, prefix+fmt.Sprintf(format, args...)) }
	if strings.TrimSpace(r.CandidateSource) != "" && !cfg.AllowWholeFile {
		add("whole-file rewrite (candidate_source) is disabled; send SEARCH/REPLACE edits instead")
	}
	if n := len(r.Edits) + len(r.HashlineEdits); n > cfg.MaxEdits {
		add("%d edits exceed the limit of %d; make one small change", n, cfg.MaxEdits)
	}
	editable := regions(parent, EditableBegin, EditableEnd)
	protected := regions(parent, ProtectedBegin, ProtectedEnd)
	total := 0
	for i, e := range r.Edits {
		total += len(e.Replace)
		if e.Search == "" {
			add("edit %d: empty search text", i+1)
			continue
		}
		sp, ok := findSpan(parent, e.Search)
		if !ok {
			add("edit %d: search text not found in parent source (verbatim or whitespace-normalized)", i+1)
			continue
		}
		for _, p := range protected {
			if sp.start < p.end && p.start < sp.end {
				add("edit %d: touches a %s region", i+1, ProtectedBegin)
			}
		}
		if len(editable) > 0 {
			inside := false
			for _, ed := range editable {
				if sp.start >= ed.start && sp.end <= ed.end {
					inside = true
				}
			}
			if !inside {
				add("edit %d: outside every %s/%s region", i+1, EditableBegin, EditableEnd)
			}
		}
		if line := protectedChange(e.Search, e.Replace, pats); line != "" {
			add("edit %d: changes protected line %q (tolerance/timing/IO code is off limits)", i+1, clip(line, 80))
		}
		if hit := addedCollapsedProtected(e.Search, e.Replace, pats); hit != "" {
			add("edit %d: introduces protected pattern across comment/continuation %q", i+1, clip(hit, 80))
		}
	}
	for _, h := range r.HashlineEdits {
		total += len(h.Content)
	}
	checkApplied(parent, r, cfg, pats, add)
	if total > cfg.MaxReplaceBytes {
		add("replace text totals %d bytes, limit %d", total, cfg.MaxReplaceBytes)
	}
	for k := range r.ParamOverrides {
		for _, re := range pats {
			if re.MatchString(k) {
				add("param override %q targets a protected setting", k)
				break
			}
		}
	}
	for i, b := range r.Batch {
		check(parent, b, cfg, pats, v, fmt.Sprintf("batch[%d]: ", i))
	}
}

// checkApplied applies the proposal the way the evaluator does and checks the resulting
// source, which covers hashline edits and param overrides as well as SEARCH/REPLACE.
func checkApplied(parent string, r search.ProposalResponse, cfg GuardConfig, pats []*regexp.Regexp, add func(string, ...any)) {
	if strings.TrimSpace(r.CandidateSource) != "" {
		if cfg.AllowWholeFile && !sameProtected(parent, r.CandidateSource) {
			add("candidate_source changes a %s region or a region marker", ProtectedBegin)
		}
		return
	}
	cur := parent
	if len(r.HashlineEdits) > 0 {
		next, err := patch.ApplyHashlineEdits(cur, r.HashlineEdits)
		if err != nil {
			add("hashline_edits do not apply to the parent source: %v", err)
			return
		}
		checkHashlineSpans(parent, r.HashlineEdits, add)
		if line := protectedChange(parent, next, pats); line != "" {
			add("hashline_edits change protected line %q (tolerance/timing/IO code is off limits)", clip(line, 80))
		}
		cur = next
	}
	if len(r.Edits) > 0 {
		next, err := patch.ApplyEdits(cur, r.Edits)
		if err != nil {
			fixed, _ := patch.AutoRepairEdits(cur, r.Edits)
			next, err = patch.ApplyEdits(cur, fixed)
		}
		if err == nil { // unmatched SEARCH text is reported per edit
			cur = next
		}
	}
	if len(regions(parent, EditableBegin, EditableEnd)) > 0 &&
		outsideRegions(parent, EditableBegin, EditableEnd) != outsideRegions(cur, EditableBegin, EditableEnd) {
		add("edits change source outside every %s/%s region", EditableBegin, EditableEnd)
	}
	if len(r.ParamOverrides) > 0 {
		if next, _, err := patch.ApplyParamOverrides(cur, r.ParamOverrides); err == nil {
			cur = next
		}
	}
	if !sameProtected(parent, cur) {
		add("proposal changes a %s region or a region marker", ProtectedBegin)
	}
}

// checkHashlineSpans applies the region rules to each hashline op by line number.
func checkHashlineSpans(parent string, ops []patch.HashlineOp, add func(string, ...any)) {
	lineRegions := func(begin, end string) []span {
		var out []span
		for _, s := range regions(parent, begin, end) {
			out = append(out, span{1 + strings.Count(parent[:s.start], "\n"), 1 + strings.Count(parent[:s.end], "\n")})
		}
		return out
	}
	protected := lineRegions(ProtectedBegin, ProtectedEnd)
	editable := lineRegions(EditableBegin, EditableEnd)
	for i, op := range ops {
		first, last := op.StartLine, max(op.EndLine, op.StartLine)
		// An insert touches the gap below line `gap`; it is inside a region when both
		// neighbouring lines belong to it.
		gap := -1
		switch strings.ToLower(strings.TrimSpace(op.Op)) {
		case "ins_after":
			gap = op.StartLine
		case "ins_before":
			gap = op.StartLine - 1
		}
		for _, p := range protected {
			if (gap < 0 && first <= p.end && p.start <= last) || (gap >= p.start && gap < p.end) {
				add("hashline_edit %d: touches a %s region", i+1, ProtectedBegin)
			}
		}
		if len(editable) == 0 {
			continue
		}
		inside := false
		for _, e := range editable {
			if (gap < 0 && first > e.start && last < e.end) || (gap >= e.start && gap < e.end) {
				inside = true
			}
		}
		if !inside {
			add("hashline_edit %d: outside every %s/%s region", i+1, EditableBegin, EditableEnd)
		}
	}
}

// sameProtected reports whether the protected regions and the number of region markers
// are unchanged.
func sameProtected(before, after string) bool {
	for _, m := range []string{EditableBegin, EditableEnd, ProtectedBegin, ProtectedEnd} {
		if strings.Count(before, m) != strings.Count(after, m) {
			return false
		}
	}
	a, b := regions(before, ProtectedBegin, ProtectedEnd), regions(after, ProtectedBegin, ProtectedEnd)
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if before[a[i].start:a[i].end] != after[b[i].start:b[i].end] {
			return false
		}
	}
	return true
}

func outsideRegions(src, begin, end string) string {
	var b strings.Builder
	off := 0
	for _, s := range regions(src, begin, end) {
		b.WriteString(src[off:s.start])
		b.WriteByte(0)
		off = s.end
	}
	b.WriteString(src[off:])
	return b.String()
}

// protectedChange returns the first protected line removed, altered, or added by the edit.
func protectedChange(search, replace string, pats []*regexp.Regexp) string {
	isProt := func(l string) bool {
		for _, re := range pats {
			if re.MatchString(l) {
				return true
			}
		}
		return false
	}
	count := func(text string) map[string]int {
		m := map[string]int{}
		for _, l := range strings.Split(text, "\n") {
			l = strings.TrimSpace(l)
			if l != "" && isProt(l) {
				m[l]++
			}
		}
		return m
	}
	before, after := count(search), count(replace)
	for l, n := range before {
		if after[l] < n {
			return l
		}
	}
	for l, n := range after {
		if before[l] < n {
			return l
		}
	}
	return ""
}

var (
	reLineCont     = regexp.MustCompile(`\\\r?\n`)
	reBlockComment = regexp.MustCompile(`(?s)/\*.*?\*/`)
)

func addedCollapsedProtected(before, after string, pats []*regexp.Regexp) string {
	cb := reBlockComment.ReplaceAllString(reLineCont.ReplaceAllString(before, ""), " ")
	ca := reBlockComment.ReplaceAllString(reLineCont.ReplaceAllString(after, ""), " ")
	for _, re := range pats {
		bm := re.FindAllString(cb, -1)
		am := re.FindAllString(ca, -1)
		if len(am) > len(bm) {
			bCount := make(map[string]int, len(bm))
			for _, m := range bm {
				bCount[m]++
			}
			for _, m := range am {
				if bCount[m] > 0 {
					bCount[m]--
					continue
				}
				return m
			}
		}
	}
	return ""
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
