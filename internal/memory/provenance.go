package memory

import (
	"fmt"
	"sort"
	"strings"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	// RuleSourceSupport warns when a note shares no key term with its cited episodes.
	RuleSourceSupport = "ML11"
	// RuleDuplicateTopic warns when another active note has the same normalized title.
	RuleDuplicateTopic = "ML12"
	// RuleSourceTaint warns when every cited source is external tool output.
	RuleSourceTaint = "ML13"
)

// cjkParticles carry no topic; bigrams containing one are excluded from keyTerms.
const cjkParticles = "的了是吗呢吧啊么什怎哪这那我你他它们和与在也就都还把被"

var enStop = map[string]bool{
	"the": true, "and": true, "for": true, "with": true, "this": true, "that": true,
	"are": true, "was": true, "from": true, "not": true, "but": true, "have": true,
	"has": true, "you": true, "your": true, "its": true, "use": true, "used": true,
	"tool": true, "input": true, "result": true,
}

// toolOfEpisode returns the tool name of a tool_output episode ("tool: NAME"
// on its first line), or "".
func toolOfEpisode(ep Episode) string {
	if ep.Kind != "tool_output" {
		return ""
	}
	text := ep.Content
	if text == "" {
		text = ep.Summary
	}
	first, _, _ := strings.Cut(text, "\n")
	name, ok := strings.CutPrefix(first, "tool: ")
	if !ok {
		return ""
	}
	return strings.TrimSpace(name)
}

func isDeprecatedNote(content string) bool {
	lines := strings.Split(content, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return false
	}
	for _, line := range lines[1:] {
		t := strings.TrimSpace(line)
		if t == "---" {
			break
		}
		if strings.HasPrefix(strings.ToLower(t), "status:") {
			val := strings.Trim(strings.TrimSpace(t[len("status:"):]), `"'`)
			return strings.EqualFold(val, "deprecated")
		}
	}
	return false
}

func stripFrontmatterBody(content string) string {
	lines := strings.Split(content, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return content
	}
	for i := 1; i < len(lines); i++ {
		if strings.TrimSpace(lines[i]) == "---" {
			return strings.Join(lines[i+1:], "\n")
		}
	}
	return content
}

// normTopicName lowercases a note title and keeps only letters and digits.
func normTopicName(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// keyTerms returns lowercased Latin/digit words of 3+ characters and CJK
// bigrams without particles. It is a deterministic proxy for topic overlap.
func keyTerms(s string) map[string]bool {
	out := map[string]bool{}
	var word []rune
	var prev rune
	flushWord := func() {
		if len(word) >= 3 {
			w := strings.ToLower(string(word))
			if !enStop[w] {
				out[w] = true
			}
		}
		word = word[:0]
	}
	for _, r := range s {
		cjk := unicode.Is(unicode.Han, r) || unicode.Is(unicode.Hiragana, r) || unicode.Is(unicode.Katakana, r) || unicode.Is(unicode.Hangul, r)
		switch {
		case cjk:
			flushWord()
			if prev != 0 && !strings.ContainsRune(cjkParticles, prev) && !strings.ContainsRune(cjkParticles, r) {
				out[string(prev)+string(r)] = true
			}
			prev = r
			continue
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			word = append(word, r)
		default:
			flushWord()
		}
		prev = 0
	}
	flushWord()
	return out
}

func checkNoteProvenance(name, content string, epMap map[string]Episode, peers map[string]string, policy Policy) []verify.LintDiagnostic {
	if isDeprecatedNote(content) {
		return nil
	}
	var out []verify.LintDiagnostic
	srcs := parseFrontmatterList(content, "sources")
	if len(srcs) > 0 {
		allTainted := true
		srcTerms := map[string]bool{}
		var tools []string
		for _, sid := range srcs {
			ep, ok := epMap[sid]
			if !ok {
				// Missing sources are handled by Rust memlint error rules.
				return nil
			}
			tool := toolOfEpisode(ep)
			if !policy.IsExternalTool(tool) {
				allTainted = false
			} else {
				tools = append(tools, tool)
			}
			for t := range keyTerms(ep.Summary + "\n" + ep.Content + "\n" + ep.Family) {
				srcTerms[t] = true
			}
		}
		if allTainted {
			out = append(out, verify.LintDiagnostic{
				RuleID:   RuleSourceTaint,
				Severity: "warning",
				Line:     1,
				Message:  fmt.Sprintf("every source is external tool output (%s); note excluded from index.md", strings.Join(uniqueStrings(tools), ", ")),
			})
		}
		if len(srcTerms) > 0 {
			noteTerms := keyTerms(extractNoteTitle(name, content) + "\n" + stripFrontmatterBody(content))
			if len(noteTerms) > 0 {
				shared := false
				for t := range noteTerms {
					if srcTerms[t] {
						shared = true
						break
					}
				}
				if !shared {
					out = append(out, verify.LintDiagnostic{
						RuleID:   RuleSourceSupport,
						Severity: "warning",
						Line:     1,
						Message:  "the note shares no key term with its cited sources",
					})
				}
			}
		}
	}

	titleKey := normTopicName(extractNoteTitle(name, content))
	if titleKey != "" && len(peers) > 0 {
		peerNames := make([]string, 0, len(peers))
		for pn := range peers {
			peerNames = append(peerNames, pn)
		}
		sort.Strings(peerNames)
		for _, peerName := range peerNames {
			if peerName == name {
				continue
			}
			peerBody := peers[peerName]
			if isDeprecatedNote(peerBody) {
				continue
			}
			if normTopicName(extractNoteTitle(peerName, peerBody)) == titleKey {
				out = append(out, verify.LintDiagnostic{
					RuleID:   RuleDuplicateTopic,
					Severity: "warning",
					Line:     1,
					Message:  fmt.Sprintf("same normalized topic as %s", peerName),
				})
				break
			}
		}
	}
	return out
}

func mergeDiagnostics(rep *verify.LintReport, extra []verify.LintDiagnostic) {
	if len(extra) == 0 {
		return
	}
	for _, d := range extra {
		rep.Diagnostics = append(rep.Diagnostics, d)
		if strings.EqualFold(d.Severity, "error") {
			rep.ErrorCount++
			rep.Passed = false
		} else {
			rep.WarningCount++
		}
	}
}

func hasRule(diags []verify.LintDiagnostic, ruleID string) bool {
	for _, d := range diags {
		if d.RuleID == ruleID {
			return true
		}
	}
	return false
}
