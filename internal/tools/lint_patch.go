package tools

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	EditableBegin  = "KARSI-EDITABLE-BEGIN"
	EditableEnd    = "KARSI-EDITABLE-END"
	ProtectedBegin = "KARSI-PROTECTED-BEGIN"
	ProtectedEnd   = "KARSI-PROTECTED-END"

	DefaultMaxEdits        = 4
	DefaultMaxReplaceBytes = 6000
)

// DefaultProtectedPatterns mirror the relay guard rules so L1 lint_and_check_patch
// enforces identical boundaries for every caller.
var DefaultProtectedPatterns = []string{
	`(?i)\b(atol|rtol|tol|tolerance|tol_eps|eps_tol|err_eps|eps_err|max_abs_err|max_rel_err)\b`,
	`(?i)(EventElapsedTime|EventRecord|EventSynchronize|clock_gettime|chrono::|gettimeofday|tv_n?sec|tv_usec|QueryPerformanceCounter|samples_us|median_us|pre_call_flushes|elapsed_ms)`,
	`\b(fopen|fwrite|fprintf\s*\(\s*stdout|getenv|system|popen|exec[lv]p?|dlopen)\s*\(`,
	`(?i)\b(memcmp|allclose|isclose)\b`,
	`KARSI_`,
}

// LintPatchRequest is the structured input for in-memory patch application and static verification.
type LintPatchRequest struct {
	ParentSource      string                  `json:"parent_source,omitempty"`
	BrokenSource      string                  `json:"broken_source,omitempty"`
	// ProtectBase is the source whose protected and locked regions must survive (default: ParentSource).
	// Callers that move ParentSource along with a draft set it, so that no draft becomes its own judge.
	ProtectBase       string                  `json:"-"`
	FilePath          string                  `json:"file_path,omitempty"`
	CandidateSource   string                  `json:"candidate_source,omitempty"`
	Edits             []patch.EditOp          `json:"edits,omitempty"`
	HashlineEdits     []patch.HashlineOp      `json:"hashline_edits,omitempty"`
	ParamOverrides    map[string]string       `json:"param_overrides,omitempty"`
	AutoFix           bool                    `json:"autofix,omitempty"`
	Diagnostic        string                  `json:"diagnostic,omitempty"`
	AllowWholeFile    bool                    `json:"allow_whole_file,omitempty"`
	MaxEdits          int                     `json:"max_edits,omitempty"`
	MaxReplaceBytes   int                     `json:"max_replace_bytes,omitempty"`
	ProtectedPatterns []string                `json:"protected_patterns,omitempty"`
	Policy            *verify.PreflightPolicy `json:"policy,omitempty"`
	ArchSpec          *verify.ArchSpec        `json:"arch_spec,omitempty"`
	EvolvedRules      []harness.VerifierRule  `json:"-"`
	ThreadsPerBlock   int                     `json:"threads_per_block,omitempty"`
}

// LintPatchResult captures patch-match, protected-boundary, syntax-balance, and Rust KP lint results.
type LintPatchResult struct {
	OK             bool                    `json:"ok"`
	ExactOK        bool                    `json:"exact_ok"`
	WSOK           bool                    `json:"ws_ok"`
	ProtectedOK    bool                    `json:"protected_ok"`
	DelimiterOK    bool                    `json:"delimiter_ok"`
	LintPassed     bool                    `json:"lint_passed"`
	AppliedOn      string                  `json:"applied_on,omitempty"` // "parent" | "broken" | "whole_file"
	MatchErrors    []string                `json:"match_errors,omitempty"`
	NearestSnippet string                  `json:"nearest_snippet,omitempty"`
	ErrorCount     int                     `json:"error_count"`
	WarningCount   int                     `json:"warning_count"`
	Errors         []verify.LintDiagnostic `json:"errors,omitempty"`
	Warnings       []verify.LintDiagnostic `json:"warnings,omitempty"`
	Autofixed      bool                    `json:"autofixed,omitempty"`
	AutofixActions []patch.AutofixAction   `json:"autofix_actions,omitempty"`
	PatchedSource  string                  `json:"-"`
}

// ToolSummary returns a compact LLM-facing representation omitting PatchedSource.
func (r LintPatchResult) ToolSummary() map[string]any {
	out := map[string]any{
		"ok":            r.OK,
		"exact_ok":      r.ExactOK,
		"ws_ok":         r.WSOK,
		"protected_ok":  r.ProtectedOK,
		"delimiter_ok":  r.DelimiterOK,
		"lint_passed":   r.LintPassed,
		"applied_on":    r.AppliedOn,
		"error_count":   r.ErrorCount,
		"warning_count": r.WarningCount,
	}
	if len(r.MatchErrors) > 0 {
		out["match_errors"] = r.MatchErrors
	}
	if r.NearestSnippet != "" {
		out["nearest_snippet"] = r.NearestSnippet
	}
	if len(r.Errors) > 0 {
		out["errors"] = r.Errors
	}
	if len(r.Warnings) > 0 {
		out["warnings"] = r.Warnings
	}
	if r.Autofixed {
		out["autofixed"] = true
	}
	if len(r.AutofixActions) > 0 {
		out["autofix_actions"] = r.AutofixActions
	}
	return out
}

type textSpan struct{ start, end int }

func findMarkerSpans(src, begin, end string) []textSpan {
	var out []textSpan
	off := 0
	for {
		i := strings.Index(src[off:], begin)
		if i < 0 {
			return out
		}
		s := off + i
		j := strings.Index(src[s:], end)
		if j < 0 {
			out = append(out, textSpan{s, len(src)})
			return out
		}
		out = append(out, textSpan{s, s + j + len(end)})
		off = s + j + len(end)
	}
}

func compileProtectedPatterns(pats []string) []*regexp.Regexp {
	if pats == nil {
		pats = DefaultProtectedPatterns
	}
	out := make([]*regexp.Regexp, 0, len(pats))
	for _, p := range pats {
		if re, err := regexp.Compile(p); err == nil {
			out = append(out, re)
		}
	}
	return out
}

// LintAndCheckPatch applies edits/overrides in memory, checks protected regions and delimiter
// balance, and runs karsi-verify LintKernel (when verifier != nil).
func LintAndCheckPatch(verifier *verify.Client, req LintPatchRequest) LintPatchResult {
	res := LintPatchResult{
		ExactOK:     true,
		WSOK:        true,
		ProtectedOK: true,
		DelimiterOK: true,
		LintPassed:  verifier == nil,
	}

	maxEdits := req.MaxEdits
	if maxEdits <= 0 {
		maxEdits = DefaultMaxEdits
	}
	maxReplace := req.MaxReplaceBytes
	if maxReplace <= 0 {
		maxReplace = DefaultMaxReplaceBytes
	}
	pats := compileProtectedPatterns(req.ProtectedPatterns)
	protectBase := req.ProtectBase
	if protectBase == "" {
		protectBase = req.ParentSource
	}

	// Whole-file rewrite path.
	if strings.TrimSpace(req.CandidateSource) != "" {
		if !req.AllowWholeFile {
			res.ExactOK = false
			res.WSOK = false
			res.MatchErrors = append(res.MatchErrors, "whole-file rewrite (candidate_source) is disabled; submit minimal SEARCH/REPLACE edits")
			return res
		}
		res.AppliedOn = "whole_file"
		res.PatchedSource = req.CandidateSource
		if err := checkProtectedWholeFile(protectBase, req.CandidateSource, pats); err != "" {
			res.ProtectedOK = false
			res.MatchErrors = append(res.MatchErrors, err)
			return res
		}
	} else {
		if len(req.Edits) == 0 && len(req.HashlineEdits) == 0 && len(req.ParamOverrides) == 0 {
			res.ExactOK = false
			res.WSOK = false
			res.MatchErrors = append(res.MatchErrors, "provide non-empty edits, hashline_edits, or param_overrides")
			return res
		}
		if n := len(req.Edits) + len(req.HashlineEdits); n > maxEdits {
			res.ExactOK = false
			res.WSOK = false
			res.MatchErrors = append(res.MatchErrors, fmt.Sprintf("%d edits exceed limit of %d; keep each patch minimal", n, maxEdits))
			return res
		}
		totalReplace := 0
		for _, e := range req.Edits {
			totalReplace += len(e.Replace)
		}
		for _, e := range req.HashlineEdits {
			totalReplace += len(e.Content)
		}
		if totalReplace > maxReplace {
			res.ExactOK = false
			res.WSOK = false
			res.MatchErrors = append(res.MatchErrors, fmt.Sprintf("replace text totals %d bytes, limit %d", totalReplace, maxReplace))
			return res
		}
		for k := range req.ParamOverrides {
			for _, re := range pats {
				if re.MatchString(k) {
					res.ProtectedOK = false
					res.MatchErrors = append(res.MatchErrors, fmt.Sprintf("param override %q targets a protected setting", k))
					break
				}
			}
		}
		if !res.ProtectedOK {
			res.ExactOK = false
			res.WSOK = false
			return res
		}

		// A repair edits the broken candidate, so try it first. The parent still accepts a model that
		// resends its whole change.
		// Apply hashline_edits -> edits -> param_overrides (matching relay/guard.go).
		base, appliedOn := req.ParentSource, "parent"
		repair := req.BrokenSource != "" && req.BrokenSource != req.ParentSource
		if repair {
			base, appliedOn = req.BrokenSource, "broken"
		}
		patched, exactOK, err := applyCandidateAll(base, req.HashlineEdits, req.Edits, req.ParamOverrides)
		if err != nil && repair {
			if patched2, exactOK2, err2 := applyCandidateAll(req.ParentSource, req.HashlineEdits, req.Edits, req.ParamOverrides); err2 == nil {
				appliedOn = "parent"
				patched, exactOK, err = patched2, exactOK2, nil
			}
		}
		if err != nil {
			res.ExactOK = false
			res.WSOK = false
			res.MatchErrors = append(res.MatchErrors, err.Error())
			if len(req.Edits) > 0 {
				res.NearestSnippet = findNearestSnippet(base, req.Edits[0].Search, 4)
			}
			return res
		}
		res.ExactOK = exactOK
		res.WSOK = true
		res.AppliedOn = appliedOn
		res.PatchedSource = patched

		if pErr := checkProtectedWholeFile(protectBase, patched, pats); pErr != "" {
			res.ProtectedOK = false
			res.MatchErrors = append(res.MatchErrors, pErr)
			return res
		}
	}

	// Optional zero-LLM mechanical repair (64-lane shuffle mask/width, tl.constexpr, indentation, headers).
	if req.AutoFix {
		targetWarp := 0
		if req.ArchSpec != nil && req.ArchSpec.WarpSize != nil {
			targetWarp = int(*req.ArchSpec.WarpSize)
		} else if req.Policy != nil && req.Policy.TargetWarpSize != nil {
			targetWarp = int(*req.Policy.TargetWarpSize)
		}
		af := patch.AutoFix(res.PatchedSource, patch.AutofixOptions{
			FilePath:       req.FilePath,
			Diagnostic:     req.Diagnostic,
			TargetWarpSize: targetWarp,
		})
		if af.Changed && checkProtectedWholeFile(protectBase, af.Source, pats) == "" {
			if protectBase == "" || len(patch.ValidateLockedRegions(protectBase, af.Source, patch.LockPolicy{})) == 0 {
				res.PatchedSource = af.Source
				res.Autofixed = true
				res.AutofixActions = af.Actions
			}
		}
	}

	// Enforce evolve-block, KARSI-LOCKED/PROTECTED, and block-comment balance for callers of LintAndCheckPatch.
	if protectBase != "" {
		if vs := patch.ValidateLockedRegions(protectBase, res.PatchedSource, patch.LockPolicy{}); len(vs) > 0 {
			res.ProtectedOK = false
			res.MatchErrors = append(res.MatchErrors, fmt.Sprintf("%s: %s", vs[0].Rule, vs[0].Message))
			return res
		}
	}

	// Delimiter balance check for code sources (skip JSON/Markdown/plain text).
	ext := strings.ToLower(filepath.Ext(req.FilePath))
	if ext != ".json" && ext != ".md" && ext != ".txt" {
		if err := patch.CheckDelimiterBalance(res.PatchedSource); err != nil {
			res.DelimiterOK = false
			res.MatchErrors = append(res.MatchErrors, "delimiter balance: "+err.Error())
			return res
		}
	}

	// Run Rust unified linter when available.
	if verifier != nil {
		rep, err := verifier.LintKernel(res.PatchedSource, verify.PolicyWithArch(req.Policy, req.ArchSpec))
		if err != nil {
			res.LintPassed = false
			res.ErrorCount = 1
			res.Errors = []verify.LintDiagnostic{{
				RuleID:   "LINT_IPC",
				Severity: "error",
				Line:     0,
				Message:  err.Error(),
			}}
			return res
		}
		res.LintPassed = rep.Passed
		res.ErrorCount = rep.ErrorCount
		res.WarningCount = rep.WarningCount
		for _, d := range rep.Diagnostics {
			if strings.EqualFold(d.Severity, "error") {
				res.Errors = append(res.Errors, d)
			} else {
				res.Warnings = append(res.Warnings, d)
			}
		}
	}

	if len(req.EvolvedRules) > 0 {
		for _, d := range harness.CheckVerifierRules(res.PatchedSource, req.EvolvedRules) {
			if strings.EqualFold(d.Severity, "error") {
				res.LintPassed = false
				res.ErrorCount++
				res.Errors = append(res.Errors, d)
			} else {
				res.WarningCount++
				res.Warnings = append(res.Warnings, d)
			}
		}
	}

	res.OK = res.WSOK && res.ProtectedOK && res.DelimiterOK && res.LintPassed
	return res
}

func applyCandidateAll(base string, hashlineEdits []patch.HashlineOp, edits []patch.EditOp, overrides map[string]string) (string, bool, error) {
	exactOK := true
	cur := base
	if len(hashlineEdits) > 0 {
		var err error
		cur, err = patch.ApplyHashlineEdits(cur, hashlineEdits)
		if err != nil {
			return "", false, err
		}
	}
	if len(edits) > 0 {
		// Probe exact single-hit match independently from patch.ApplyEdits' ws fallback.
		probe := cur
		for _, e := range edits {
			want := e.ExpectCount
			if want <= 0 {
				want = 1
			}
			if e.Search == "" || strings.Count(probe, e.Search) != want {
				exactOK = false
				break
			}
			probe = strings.Replace(probe, e.Search, e.Replace, want)
		}
		var err error
		cur, err = patch.ApplyEdits(cur, edits)
		if err != nil {
			return "", false, err
		}
	}
	if len(overrides) > 0 {
		var err error
		cur, _, err = patch.ApplyParamOverrides(cur, overrides)
		if err != nil {
			return "", exactOK, err
		}
	}
	return cur, exactOK, nil
}

// CheckProtectedDiff verifies that marker regions (KARSI-PROTECTED/EDITABLE) remain verbatim
// and that no line matching protected patterns (tolerance/timing/IO/exec) was altered, removed, or added.
func CheckProtectedDiff(before, after string, patterns []string) string {
	return checkProtectedWholeFile(before, after, compileProtectedPatterns(patterns))
}

// CheckProtectedParamOverrides rejects param_overrides keys that target protected settings.
func CheckProtectedParamOverrides(overrides map[string]string, patterns []string) string {
	pats := compileProtectedPatterns(patterns)
	for k := range overrides {
		for _, re := range pats {
			if re.MatchString(k) {
				return fmt.Sprintf("param override %q targets a protected setting", k)
			}
		}
	}
	return ""
}

func checkProtectedWholeFile(before, after string, pats []*regexp.Regexp) string {
	if before == "" {
		// Still block adding banned IO/timing calls when no parent was provided.
		if added := addedProtectedLine("", after, pats); added != "" {
			return fmt.Sprintf("protected line added: %q", clipStr(added, 80))
		}
		return ""
	}
	// 1. Every KARSI-PROTECTED-BEGIN/END region must remain verbatim.
	beforeProt := findMarkerSpans(before, ProtectedBegin, ProtectedEnd)
	afterProt := findMarkerSpans(after, ProtectedBegin, ProtectedEnd)
	if len(beforeProt) > 0 {
		if len(beforeProt) != len(afterProt) {
			return fmt.Sprintf("%s region count changed (%d -> %d)", ProtectedBegin, len(beforeProt), len(afterProt))
		}
		for i := range beforeProt {
			if before[beforeProt[i].start:beforeProt[i].end] != after[afterProt[i].start:afterProt[i].end] {
				return fmt.Sprintf("edit modifies %s/%s region #%d", ProtectedBegin, ProtectedEnd, i+1)
			}
		}
	}
	// 2. If KARSI-EDITABLE-BEGIN/END exist, segments outside editable spans must remain verbatim.
	beforeEdit := findMarkerSpans(before, EditableBegin, EditableEnd)
	afterEdit := findMarkerSpans(after, EditableBegin, EditableEnd)
	if len(beforeEdit) > 0 {
		if len(beforeEdit) != len(afterEdit) {
			return fmt.Sprintf("%s region count changed (%d -> %d)", EditableBegin, len(beforeEdit), len(afterEdit))
		}
		prevB, prevA := 0, 0
		for i := range beforeEdit {
			if before[prevB:beforeEdit[i].start] != after[prevA:afterEdit[i].start] {
				return fmt.Sprintf("edit modifies code outside %s/%s region", EditableBegin, EditableEnd)
			}
			prevB = beforeEdit[i].end
			prevA = afterEdit[i].end
		}
		if before[prevB:] != after[prevA:] {
			return fmt.Sprintf("edit modifies code outside %s/%s region", EditableBegin, EditableEnd)
		}
	}
	// 3. Protected line patterns (tolerance, timing, IO, exec) cannot be removed, altered, or added.
	if line := changedProtectedLine(before, after, pats); line != "" {
		return fmt.Sprintf("changes protected line %q (tolerance/timing/IO code is off limits)", clipStr(line, 80))
	}
	// 4. Detect banned calls split across line continuations or block comments.
	if hit := addedCollapsedProtectedCall(before, after, pats); hit != "" {
		return fmt.Sprintf("protected call added across comment/continuation: %q", clipStr(hit, 80))
	}
	return ""
}

var (
	reLineCont     = regexp.MustCompile(`\\\r?\n`)
	reBlockComment = regexp.MustCompile(`(?s)/\*.*?\*/`)
)

func collapseForPatternCheck(s string) string {
	s = reLineCont.ReplaceAllString(s, "")
	return reBlockComment.ReplaceAllString(s, " ")
}

func addedCollapsedProtectedCall(before, after string, pats []*regexp.Regexp) string {
	cb := collapseForPatternCheck(before)
	ca := collapseForPatternCheck(after)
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

func lineMatchesAny(line string, pats []*regexp.Regexp) bool {
	for _, re := range pats {
		if re.MatchString(line) {
			return true
		}
	}
	return false
}

func countProtectedLines(text string, pats []*regexp.Regexp) map[string]int {
	m := make(map[string]int)
	for _, l := range strings.Split(text, "\n") {
		l = strings.TrimSpace(l)
		if l != "" && lineMatchesAny(l, pats) {
			m[l]++
		}
	}
	return m
}

func changedProtectedLine(before, after string, pats []*regexp.Regexp) string {
	b := countProtectedLines(before, pats)
	a := countProtectedLines(after, pats)
	for l, n := range b {
		if a[l] < n {
			return l
		}
	}
	for l, n := range a {
		if b[l] < n {
			return l
		}
	}
	return ""
}

func addedProtectedLine(before, after string, pats []*regexp.Regexp) string {
	b := countProtectedLines(before, pats)
	a := countProtectedLines(after, pats)
	for l, n := range a {
		if b[l] < n {
			return l
		}
	}
	return ""
}

func tokenizeIdent(s string) map[string]bool {
	out := make(map[string]bool)
	var cur strings.Builder
	flush := func() {
		if cur.Len() >= 2 {
			out[strings.ToLower(cur.String())] = true
		}
		cur.Reset()
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return out
}

// findNearestSnippet locates the line-numbered window in source with highest token overlap to query.
func findNearestSnippet(source, query string, radius int) string {
	if strings.TrimSpace(source) == "" || strings.TrimSpace(query) == "" {
		return ""
	}
	qToks := tokenizeIdent(query)
	if len(qToks) == 0 {
		return ""
	}
	lines := strings.Split(source, "\n")
	bestIdx := -1
	bestScore := 0
	for i, line := range lines {
		lToks := tokenizeIdent(line)
		score := 0
		for t := range qToks {
			if lToks[t] {
				score++
			}
		}
		if score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}
	if bestIdx < 0 || bestScore == 0 {
		return ""
	}
	if radius <= 0 {
		radius = 4
	}
	start := bestIdx - radius
	if start < 0 {
		start = 0
	}
	end := bestIdx + radius
	if end >= len(lines) {
		end = len(lines) - 1
	}
	var sb strings.Builder
	for i := start; i <= end; i++ {
		fmt.Fprintf(&sb, "%4d: %s\n", i+1, lines[i])
	}
	return strings.TrimRight(sb.String(), "\n")
}

func clipStr(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
