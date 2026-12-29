package rsi

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// StagedNote represents one candidate L1 note update emitted into staging/ by dream.
type StagedNote struct {
	Slug    string `json:"slug"`
	Content string `json:"content"`
}

// Synthesizer transforms L2 episodes + current L1 notes into candidate staged notes.
// Callers may plug an LLM-backed synthesizer or use DeterministicSynthesizer for zero-API runs.
type Synthesizer func(episodes []memory.Episode, liveNotes map[string]string) ([]StagedNote, error)

// DreamResult points to the non-destructive staging area and its unified diff.
type DreamResult struct {
	RunID       string   `json:"run_id"`
	StagingDir  string   `json:"staging_dir"`
	DiffPath    string   `json:"diff_path"`
	StagedNotes []string `json:"staged_notes"`
	// RemovedNotes are the staged deletions of live notes; StagedNotes lists them too.
	RemovedNotes    []string `json:"removed_notes,omitempty"`
	AdHocNotesCount int      `json:"ad_hoc_notes_count,omitempty"`
}

// removeNoteMarker is the staged content that makes Apply delete the live note of the same name.
const removeNoteMarker = "<!-- karsi:remove-note -->\n"

var noteCountsRe = regexp.MustCompile(`\(gains=(\d+), fails=(\d+)\)`)

func isIDByte(b byte) bool {
	return b == '_' || b == '-' || b >= '0' && b <= '9' || b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z'
}

// citesAny reports whether line names one of ids as a whole token, so that ep-1 does not match ep-10 or ep-1.2.
func citesAny(line string, ids map[string]bool) bool {
	for id := range ids {
		for from := 0; ; {
			i := strings.Index(line[from:], id)
			if i < 0 {
				break
			}
			start, end := from+i, from+i+len(id)
			before := start > 0 && (isIDByte(line[start-1]) || line[start-1] == '.' && start > 1 && isIDByte(line[start-2]))
			after := end < len(line) && (isIDByte(line[end]) || line[end] == '.' && end+1 < len(line) && isIDByte(line[end+1]))
			if !before && !after {
				return true
			}
			from = start + 1
		}
	}
	return false
}

// revokeNote drops every source and body line of a parsed note that cites a dead episode. It reports
// whether it dropped anything and whether a source survives.
func revokeNote(pn parsedParentNote, dead map[string]bool) (out string, changed, survives bool) {
	for _, id := range pn.sources {
		if dead[id] {
			changed = true
		} else {
			survives = true
		}
	}
	var kept []string
	var droppedGains, droppedFails int
	fences, section := 0, ""
	for _, line := range strings.Split(strings.TrimSpace(pn.raw), "\n") {
		t := strings.TrimSpace(line)
		switch {
		case t == "---" && fences < 2:
			fences++
		case fences < 2: // frontmatter
			if list, ok := strings.CutPrefix(t, "sources:"); ok {
				trimmedList := strings.TrimSpace(list)
				if strings.Contains(trimmedList, "[") {
					var ids []string
					for _, item := range strings.Split(strings.Trim(trimmedList, "[]"), ",") {
						if !dead[strings.Trim(item, `"' `)] {
							ids = append(ids, strings.TrimSpace(item))
						}
					}
					line = "sources: [" + strings.Join(ids, ", ") + "]"
				} else if trimmedList != "" && dead[strings.Trim(trimmedList, `"' `)] {
					line = "sources: []"
				}
			} else if id, ok := strings.CutPrefix(t, "- "); ok && dead[strings.Trim(id, `"' `)] {
				continue
			}
		case strings.HasPrefix(t, "## "):
			section = strings.ToLower(t)
		case citesAny(line, dead):
			changed = true
			if strings.HasPrefix(t, "- ") && strings.Contains(section, "verified gains") {
				droppedGains++
			} else if strings.HasPrefix(t, "- ") && strings.Contains(section, "anti-strategies") {
				droppedFails++
			}
			continue
		}
		kept = append(kept, line)
	}
	out = strings.Join(kept, "\n") + "\n"
	if m := noteCountsRe.FindStringSubmatch(out); m != nil {
		gains, _ := strconv.Atoi(m[1])
		fails, _ := strconv.Atoi(m[2])
		out = strings.Replace(out, m[0], fmt.Sprintf("(gains=%d, fails=%d)", max(0, gains-droppedGains), max(0, fails-droppedFails)), 1)
	}
	return out, changed, survives
}

func oneLineField(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return strings.TrimSpace(s)
}

const (
	maxDreamSectionLines = 8
	// maxDreamNoteBytes bounds any single synthesized L1 policy note.
	maxDreamNoteBytes = 6144
	// maxDreamTotalBytes enforces RSI-Kernel's 24 KB frozen policy serialization ceiling
	// across generations (P1 -> P2 -> P3) so parent inheritance never bloats prompt budgets.
	maxDreamTotalBytes = 24576
)

type dreamGroupKey struct {
	arch string
	fam  string
}

type parsedParentNote struct {
	slug    string
	sources []string
	gains   []string
	antis   []string
	rules   []string
	obs     []string
	raw     string
}

var episodeTagInBulletRe = func(line string) (epID string, kind string) {
	// Matches `- [arch] [ep-id] `KIND`: ...` or `- [ep-id] `KIND`: ...`
	rest := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line), "-"))
	for strings.HasPrefix(rest, "[") {
		end := strings.IndexByte(rest, ']')
		if end <= 1 {
			break
		}
		tok := strings.TrimSpace(rest[1:end])
		after := strings.TrimSpace(rest[end+1:])
		if strings.HasPrefix(after, "`") {
			closeTick := strings.IndexByte(after[1:], '`')
			if closeTick > 0 {
				return tok, after[1 : 1+closeTick]
			}
			return tok, ""
		}
		rest = after
	}
	return "", ""
}

func parseParentLiveNote(name, raw string) (parsedParentNote, bool) {
	trimmed := strings.ReplaceAll(strings.TrimSpace(raw), "\r\n", "\n")
	if !strings.HasPrefix(trimmed, "---\n") {
		return parsedParentNote{}, false
	}
	endFM := strings.Index(trimmed[4:], "\n---\n")
	if endFM < 0 {
		return parsedParentNote{}, false
	}
	fm := trimmed[4 : 4+endFM]
	body := trimmed[4+endFM+5:]
	var sources []string
	hasVerified := false
	inSources := false
	for _, l := range strings.Split(fm, "\n") {
		tl := strings.TrimSpace(l)
		if strings.HasPrefix(tl, "verified:") {
			hasVerified = true
			inSources = false
			continue
		}
		if strings.HasPrefix(tl, "sources:") {
			inline := strings.TrimSpace(strings.TrimPrefix(tl, "sources:"))
			if inline == "" {
				inSources = true
			} else if strings.HasPrefix(inline, "[") && strings.HasSuffix(inline, "]") {
				for _, item := range strings.Split(strings.Trim(inline, "[]"), ",") {
					if id := oneLineField(strings.Trim(item, `"' `)); id != "" {
						sources = append(sources, id)
					}
				}
				inSources = false
			} else {
				if id := oneLineField(strings.Trim(inline, `"' `)); id != "" {
					sources = append(sources, id)
				}
				inSources = false
			}
			continue
		}
		if inSources {
			if strings.HasPrefix(tl, "- ") {
				if id := oneLineField(strings.Trim(strings.TrimPrefix(tl, "- "), `"' `)); id != "" {
					sources = append(sources, id)
				}
			} else if tl != "" {
				inSources = false
			}
		}
	}
	if !hasVerified || len(sources) == 0 {
		return parsedParentNote{}, false
	}
	slug := memory.SafeID(strings.TrimSuffix(name, ".md"))
	pn := parsedParentNote{slug: slug, sources: sources, raw: raw}
	curSec := ""
	for _, l := range strings.Split(body, "\n") {
		tl := strings.TrimSpace(l)
		if strings.HasPrefix(tl, "## ") {
			low := strings.ToLower(tl)
			switch {
			case strings.Contains(low, "verified gains"):
				curSec = "gains"
			case strings.Contains(low, "anti-strategies"):
				curSec = "antis"
			case strings.Contains(low, "conditional search rules"):
				curSec = "rules"
			case strings.Contains(low, "observations"):
				curSec = "obs"
			default:
				curSec = ""
			}
			continue
		}
		if !strings.HasPrefix(tl, "- ") || strings.HasPrefix(tl, "- ... (") {
			continue
		}
		switch curSec {
		case "gains":
			pn.gains = append(pn.gains, tl)
		case "antis":
			pn.antis = append(pn.antis, tl)
		case "rules":
			pn.rules = append(pn.rules, tl)
		case "obs":
			pn.obs = append(pn.obs, tl)
		}
	}
	return pn, true
}

func mergeUniqueLines(primary, inherited []string, blockedEpIDs map[string]bool) []string {
	var out []string
	seenLine := make(map[string]bool)
	seenEpSlot := make(map[string]bool)
	add := func(line string, checkBlocked bool) {
		line = strings.TrimSpace(line)
		if line == "" || seenLine[line] {
			return
		}
		epID, kind := episodeTagInBulletRe(line)
		if checkBlocked && epID != "" && blockedEpIDs[epID] {
			return
		}
		slotKey := ""
		if epID != "" {
			slotKey = epID + "|" + kind
			if seenEpSlot[slotKey] {
				return
			}
		}
		seenLine[line] = true
		if slotKey != "" {
			seenEpSlot[slotKey] = true
		}
		out = append(out, line)
	}
	for _, l := range primary {
		add(l, false)
	}
	for _, l := range inherited {
		add(l, true)
	}
	return out
}

// maxLessonRunes bounds the hypothesis text of one bullet; the median recorded hypothesis has about 175.
const maxLessonRunes = 200

// ruleText returns a rule bullet without the episode tags, to compare rules that differ only in their anchor.
func ruleText(line string) string {
	if i := strings.IndexByte(line, '`'); i >= 0 {
		return line[i:]
	}
	return line
}

// buildConditionalSearchRules puts rules that an episode supports first. A generic rule only fills a slot
// (proposal, diagnosis, switching) that has no such rule, so generations do not pile up copies of it.
func buildConditionalSearchRules(k dreamGroupKey, eps []memory.Episode, inheritedRules []string, blockedEpIDs map[string]bool) []string {
	scope := k.fam
	if k.arch != "" {
		scope = fmt.Sprintf("%s [arch=%s]", k.fam, k.arch)
	}
	generic := []struct{ slot, text string }{
		{"`SWITCHING`", fmt.Sprintf("`SWITCHING`: When a new %s layout requires preprocessing or >=2 consecutive edits stall -> price both extra scans and kernel launches against bounded tile/residency repair before full rewrite.", scope)},
		{"`DIAGNOSIS`", fmt.Sprintf("`DIAGNOSIS`: When a claimed %s fast path alters launch or tile geometry -> verify host dispatch, device dispatch, and tail masks agree before full paired scoring.", scope)},
		{"`PROPOSAL`", fmt.Sprintf("`PROPOSAL`: When %s stalls on local parameter tweaks -> preserve verified arithmetic core and vary operand residency, contiguous vector grouping, or producer-consumer handoff.", scope)},
	}
	var fresh []string
	hasProposal, hasDiag, hasSwitch := false, false, false
	anchorID := ""
	for i := len(eps) - 1; i >= 0; i-- {
		ep := eps[i]
		id := oneLineField(ep.ID)
		if anchorID == "" && id != "" {
			anchorID = id
		}
		lesson := ep.Lesson(maxLessonRunes)
		switch ep.Verdict {
		case "GAIN":
			// A gain without a hypothesis proposes nothing; it stays a bullet under Verified Gains.
			if !hasProposal && ep.NamesTechnique() && isConfirmedGainEpisode(ep) {
				hasProposal = true
				fresh = append(fresh, fmt.Sprintf("- [%s] `PROPOSAL`: When optimizing %s -> prioritize structural pattern (%s); except when target bucket is >=75%% roofline-saturated.", id, scope, lesson))
			}
		case "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT", "REJECTED_T0", "CHECK_MEASUREMENT":
			if !hasDiag {
				hasDiag = true
				fresh = append(fresh, fmt.Sprintf("- [%s] `DIAGNOSIS`: When %s hits %s -> verify host/device dispatch geometry, bounds, and types against (%s) before spending another GPU run.", id, scope, ep.Verdict, lesson))
			}
		case "REGRESSION":
			if !hasSwitch {
				hasSwitch = true
				fresh = append(fresh, fmt.Sprintf("- [%s] `SWITCHING`: When %s regresses (%s) -> price extra global-memory scans + kernel launches against stage ceiling and pivot parent instead of retuning tile sizes.", id, scope, lesson))
			}
		}
	}

	seen := make(map[string]bool)
	for _, g := range generic {
		seen[g.text] = true
	}
	for _, l := range fresh {
		seen[ruleText(l)] = true
	}
	var supported []string
	for _, l := range inheritedRules {
		if t := ruleText(l); !seen[t] && !memory.NamesOnlySourceHash(l) {
			seen[t] = true
			supported = append(supported, l)
		}
	}
	out := mergeUniqueLines(fresh, supported, blockedEpIDs)
	for _, g := range generic {
		filled := slices.ContainsFunc(out, func(l string) bool { return strings.HasPrefix(ruleText(l), g.slot) })
		if !filled && anchorID != "" {
			out = append(out, fmt.Sprintf("- [%s] %s", anchorID, g.text))
		}
	}
	return out
}

// newestEvidenceDate returns the day of the newest episode, or fallback when none has a usable timestamp.
// Dream reads old evidence again; the run date would make every note look freshly verified.
func newestEvidenceDate(eps []memory.Episode, fallback string) string {
	newest := ""
	for _, ep := range eps {
		newest = max(newest, ep.EvidenceDate())
	}
	if newest == "" {
		return fallback
	}
	return newest
}

// dropFlaggedLines removes the body lines that memlint rejects. Bullets quote agent hypotheses, and the gate
// rejects the whole run for one bad line, which would stop consolidation until someone edits the ledger.
func dropFlaggedLines(store *memory.Store, content string) (string, error) {
	if store.Verifier == nil {
		return content, nil
	}
	rep, err := store.Verifier.LintMemory(content, verify.MemoryLintConfig{})
	if err != nil {
		return "", err
	}
	flagged := make(map[int]bool)
	for _, d := range rep.Diagnostics {
		if strings.EqualFold(d.Severity, "error") {
			flagged[d.Line] = true
		}
	}
	if len(flagged) == 0 {
		return content, nil
	}
	var kept []string
	for i, line := range strings.Split(content, "\n") {
		if !flagged[i+1] || !strings.HasPrefix(line, "- ") {
			kept = append(kept, line)
		}
	}
	return strings.Join(kept, "\n"), nil
}

func clampNoteBytes(content string, maxBytes int) (string, bool) {
	if maxBytes <= 0 || len(content) <= maxBytes {
		return content, true
	}
	trimmed := strings.TrimSpace(content)
	endFM := -1
	if strings.HasPrefix(trimmed, "---\n") {
		if idx := strings.Index(trimmed[4:], "\n---\n"); idx >= 0 {
			endFM = 4 + idx + 5
		}
	}
	lines := strings.Split(content, "\n")
	minLines := 6
	if endFM > 0 {
		fmLines := strings.Count(trimmed[:endFM], "\n") + 2
		if fmLines > minLines {
			minLines = fmLines
		}
	}
	for len(lines) > minLines && len(strings.Join(lines, "\n"))+1 > maxBytes {
		lines = lines[:len(lines)-1]
	}
	out := strings.TrimRight(strings.Join(lines, "\n"), "\n") + "\n"
	if len(out) > maxBytes {
		return "", false
	}
	return out, true
}

// rankStagedNotes orders notes for the byte budget: settled outcomes, reads, confirmed gains, then the newest
// evidence. Without the last two, a store with no usage history kept the families that sort first by name.
func rankStagedNotes(list []StagedNote, stats map[string]memory.UsageStat) {
	now := time.Now()
	stat := func(n StagedNote) memory.UsageStat {
		return stats[memory.NormalizeUsageKey("note:"+memory.SafeID(strings.TrimSuffix(n.Slug, ".md")))]
	}
	hasGain := func(n StagedNote) int {
		if strings.Contains(n.Content, "\n## Verified Gains") {
			return 1
		}
		return 0
	}
	slices.SortStableFunc(list, func(a, b StagedNote) int {
		sa, sb := stat(a), stat(b)
		return cmp.Or(
			cmp.Compare(sb.HelpfulCount-sb.HarmfulCount, sa.HelpfulCount-sa.HarmfulCount),
			cmp.Compare(sb.RecentUsage(now), sa.RecentUsage(now)),
			cmp.Compare(hasGain(b), hasGain(a)),
			cmp.Compare(verifiedDate(b.Content), verifiedDate(a.Content)),
			cmp.Compare(a.Slug, b.Slug),
		)
	})
}

func enforceDreamPolicyBudget(updated []StagedNote, inherited []StagedNote, maxTotal int) []StagedNote {
	if maxTotal <= 0 {
		return append(updated, inherited...)
	}
	var out []StagedNote
	used := 0
	for _, n := range updated {
		rem := min(maxDreamNoteBytes, maxTotal-used)
		if rem < 256 {
			break
		}
		c, ok := clampNoteBytes(n.Content, rem)
		if !ok {
			continue
		}
		n.Content = c
		out = append(out, n)
		used += len(c)
	}
	for _, n := range inherited {
		rem := min(maxDreamNoteBytes, maxTotal-used)
		if rem < 256 {
			continue
		}
		c, ok := clampNoteBytes(n.Content, rem)
		if !ok {
			continue
		}
		n.Content = c
		out = append(out, n)
		used += len(c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Slug < out[j].Slug })
	return out
}

func episodeGroupKey(ep memory.Episode) dreamGroupKey {
	fam := strings.TrimSpace(ep.Family)
	if fam == "" {
		fam = "general"
	}
	arch := ""
	if a := oneLineField(ep.Metadata[memory.MetaArch]); a != "" {
		arch = verify.CanonicalArchTag(a)
	}
	return dreamGroupKey{arch: arch, fam: fam}
}

func appendBoundedSection(sb *strings.Builder, heading string, lines []string) {
	if len(lines) == 0 {
		return
	}
	sb.WriteString("\n" + heading + "\n")
	shown := lines
	if len(shown) > maxDreamSectionLines {
		shown = shown[:maxDreamSectionLines]
	}
	sb.WriteString(strings.Join(shown, "\n") + "\n")
	if omitted := len(lines) - len(shown); omitted > 0 {
		sb.WriteString(fmt.Sprintf("- ... (%d older episode(s) omitted; inspect L2 sources in frontmatter)\n", omitted))
	}
}

// IsDreamEligibleEpisode enforces Verifier-as-Gatekeeper (VaG, arXiv:2608.05810) pre-commit isolation
// plus the minimum-signal gate: provisional, staged, rejected, void, control-only, or zero-signal
// verdicts must never enter L1 dream distillation where they could contaminate or dilute policy notes.
func IsDreamEligibleEpisode(ep memory.Episode) bool {
	v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
	switch v {
	case "VOID", "CONTROL_ONLY", "PROVISIONAL", "STAGED", "REJECTED", "REJECTED_GATE", "UNVERIFIED",
		"INCONCLUSIVE", "NOISY", "COMPILE_ONLY_OK":
		return false
	}
	if ep.Metadata != nil {
		for _, k := range []string{"gate_status", "status", "tier"} {
			st := strings.ToLower(strings.TrimSpace(ep.Metadata[k]))
			switch st {
			case "provisional", "staged", "rejected", "void", "unverified", "control_only":
				return false
			}
		}
	}
	return true
}

// isConfirmedGainEpisode enforces epistemic separation between fresh-seed confirmed gains
// and mid-campaign provisional score gains. Episodes outside a campaign stay eligible unless
// explicitly marked confirmed="false".
func isConfirmedGainEpisode(ep memory.Episode) bool {
	if !strings.EqualFold(strings.TrimSpace(ep.Verdict), "GAIN") {
		return false
	}
	if ep.Metadata == nil {
		return true
	}
	conf := strings.ToLower(strings.TrimSpace(ep.Metadata[memory.MetaConfirmed]))
	if conf == "false" {
		return false
	}
	if strings.TrimSpace(ep.Metadata[memory.MetaCampaignID]) != "" {
		return conf == "true"
	}
	return true
}

func isAdHocEpisode(ep memory.Episode) bool {
	if strings.EqualFold(strings.TrimSpace(ep.Kind), "note_import") {
		return true
	}
	if ep.Metadata != nil && strings.EqualFold(strings.TrimSpace(ep.Metadata[memory.MetaNoteOrigin]), "ad_hoc") {
		return true
	}
	return false
}

func formatEpisodeHandles(ep memory.Episode) string {
	if ep.Metadata == nil {
		return ""
	}
	var parts []string
	if tk := oneLineField(ep.Metadata[memory.MetaTask]); tk != "" {
		parts = append(parts, "task="+tk)
	}
	if regs := oneLineField(ep.Metadata[memory.MetaNRegs]); regs != "" {
		parts = append(parts, "regs="+regs)
	}
	if spills := oneLineField(ep.Metadata[memory.MetaNSpills]); spills != "" {
		if n, err := strconv.Atoi(spills); err == nil && n > 0 {
			parts = append(parts, "spills="+spills+" register spill n_spills")
		}
	}
	if held := oneLineField(ep.Metadata[memory.MetaHeldFixed]); held != "" {
		if len(held) > 80 {
			held = held[:77] + "..."
		}
		parts = append(parts, "held_fixed="+held)
	}
	if len(parts) == 0 {
		return ""
	}
	return " (" + strings.Join(parts, "; ") + ")"
}

// DeterministicSynthesizer groups episodes by (arch, family) into compact,
// newest-first provenance-linked L1 notes split into technique-card,
// anti-strategy, and 3-slot conditional search rules (Proposal / Diagnosis / Switching)
// while inheriting unrevoked parent liveNotes within a 24 KB frozen policy ceiling
// (distilled from RSI-Kernel RQ3 parent inheritance, arXiv:2612.33075).
func DeterministicSynthesizer(episodes []memory.Episode, liveNotes map[string]string) ([]StagedNote, error) {
	return synthesizeDeterministic(episodes, liveNotes, nil)
}

func synthesizeDeterministic(episodes []memory.Episode, liveNotes map[string]string, stats map[string]memory.UsageStat) ([]StagedNote, error) {
	blockedEpIDs := make(map[string]bool)
	groups := make(map[dreamGroupKey][]memory.Episode)
	for _, ep := range episodes {
		// Only direct links are visible here; Dream revokes whole chains from the full ledger.
		if old := oneLineField(ep.Metadata[memory.SupersedesKey]); old != "" && old != oneLineField(ep.ID) {
			blockedEpIDs[old] = true
		}
		id := oneLineField(ep.ID)
		if !IsDreamEligibleEpisode(ep) {
			if id != "" {
				blockedEpIDs[id] = true
			}
			continue
		}
		k := episodeGroupKey(ep)
		groups[k] = append(groups[k], ep)
	}

	parentBySlug := make(map[string]parsedParentNote)
	for rawName, rawBody := range liveNotes {
		if pn, ok := parseParentLiveNote(rawName, rawBody); ok {
			if out, changed, survives := revokeNote(pn, blockedEpIDs); changed {
				if !survives {
					continue
				}
				if pn, ok = parseParentLiveNote(rawName, out); !ok {
					continue
				}
			}
			parentBySlug[pn.slug] = pn
		}
	}

	today := time.Now().UTC().Format("2006-01-02")
	keys := make([]dreamGroupKey, 0, len(groups))
	for k := range groups {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].fam != keys[j].fam {
			return keys[i].fam < keys[j].fam
		}
		return keys[i].arch < keys[j].arch
	})

	touchedSlugs := make(map[string]bool, len(keys))
	var updated []StagedNote
	for _, k := range keys {
		eps := groups[k]
		slug := "family-" + memory.SafeID(k.fam)
		if k.arch != "" {
			slug = "family-" + memory.SafeID(k.arch) + "-" + memory.SafeID(k.fam)
		}
		touchedSlugs[slug] = true
		parent, hasParent := parentBySlug[slug]

		var srcLines []string
		seenSrc := make(map[string]bool)
		addSrc := func(id string) {
			id = oneLineField(id)
			if id == "" || seenSrc[id] || blockedEpIDs[id] {
				return
			}
			seenSrc[id] = true
			srcLines = append(srcLines, "  - "+id)
		}
		var gainLines []string
		var antiLines []string
		var otherLines []string
		taskSet := make(map[string]bool)
		for i := len(eps) - 1; i >= 0; i-- {
			ep := eps[i]
			addSrc(ep.ID)
			if tk := memory.CanonicalTaskName(ep.Metadata[memory.MetaTask]); tk != "" {
				taskSet[tk] = true
			}
			v := ep.Verdict
			if v == "" {
				v = "UNKNOWN"
			}
			prefix := ""
			if k.arch != "" {
				prefix = "[" + k.arch + "] "
			}
			handles := formatEpisodeHandles(ep)
			if isAdHocEpisode(ep) {
				sumText := oneLineField(ep.Summary)
				if c := oneLineField(ep.Content); c != "" && c != sumText {
					sumText = sumText + " — " + memory.ClipRunes(c, 160)
				}
				otherLines = append(otherLines, fmt.Sprintf("- %s[%s] `OBSERVATION`: %s%s [ad-hoc note]", prefix, oneLineField(ep.ID), sumText, handles))
				continue
			}
			lesson := ep.Lesson(maxLessonRunes)
			line := fmt.Sprintf("- %s[%s] `%s`: %s%s", prefix, oneLineField(ep.ID), v, lesson, handles)
			switch v {
			case "GAIN":
				if isConfirmedGainEpisode(ep) {
					gainLines = append(gainLines, line)
				} else {
					otherLines = append(otherLines, fmt.Sprintf("- %s[%s] (provisional-unconfirmed) `%s`: %s%s", prefix, oneLineField(ep.ID), v, lesson, handles))
				}
			case "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT", "REGRESSION", "REJECTED_T0", "CHECK_MEASUREMENT":
				antiLines = append(antiLines, line)
			default:
				otherLines = append(otherLines, line)
			}
		}
		if hasParent {
			for _, pid := range parent.sources {
				addSrc(pid)
			}
			gainLines = mergeUniqueLines(gainLines, parent.gains, blockedEpIDs)
			antiLines = mergeUniqueLines(antiLines, parent.antis, blockedEpIDs)
			otherLines = mergeUniqueLines(otherLines, parent.obs, blockedEpIDs)
		}
		var inheritedRules []string
		if hasParent {
			inheritedRules = parent.rules
		}
		ruleLines := buildConditionalSearchRules(k, eps, inheritedRules, blockedEpIDs)
		gains := len(gainLines)
		fails := len(antiLines)

		var taskList []string
		for tk := range taskSet {
			taskList = append(taskList, tk)
		}
		sort.Strings(taskList)

		var sb strings.Builder
		sb.WriteString("---\n")
		verified := newestEvidenceDate(eps, today)
		if hasParent && slices.ContainsFunc(parent.sources, func(id string) bool {
			return !slices.ContainsFunc(eps, func(ep memory.Episode) bool { return oneLineField(ep.ID) == id })
		}) { // only the parent knows the date of a source that is not in this batch
			verified = max(verified, verifiedDate(parent.raw))
		}
		sb.WriteString("verified: " + verified + "\n")
		if k.arch != "" {
			sb.WriteString("arch: " + k.arch + "\n")
		}
		if len(taskList) > 0 {
			sb.WriteString("derived_from: [" + strings.Join(taskList, ", ") + "]\n")
		}
		sb.WriteString("sources:\n")
		sb.WriteString(strings.Join(srcLines, "\n") + "\n")
		sb.WriteString("---\n\n")
		if k.arch == "" {
			sb.WriteString(fmt.Sprintf("# Family: %s (gains=%d, fails=%d)\n", k.fam, gains, fails))
		} else {
			sb.WriteString(fmt.Sprintf("# Family: %s [arch=%s] (gains=%d, fails=%d)\n", k.fam, k.arch, gains, fails))
		}
		sb.WriteString("\n> Scope: directional summary only; inspect L2 sources in frontmatter for exact per-case timings and diffs.\n")
		// Evidence goes first, because clampNoteBytes cuts from the end.
		appendBoundedSection(&sb, "## Verified Gains (technique-card)", gainLines)
		appendBoundedSection(&sb, "## Deterministic Anti-Strategies (anti-strategy)", antiLines)
		appendBoundedSection(&sb, "## Observations", otherLines)
		appendBoundedSection(&sb, "## Conditional Search Rules (proposal / diagnosis / switching)", ruleLines)
		updated = append(updated, StagedNote{
			Slug:    slug,
			Content: sb.String(),
		})
	}

	var inherited []StagedNote
	parentSlugs := make([]string, 0, len(parentBySlug))
	for s := range parentBySlug {
		if !touchedSlugs[s] {
			parentSlugs = append(parentSlugs, s)
		}
	}
	sort.Strings(parentSlugs)
	for _, s := range parentSlugs {
		pn := parentBySlug[s]
		var keptSrc []string
		hasBlocked := false
		for _, sid := range pn.sources {
			if blockedEpIDs[sid] {
				hasBlocked = true
				continue
			}
			keptSrc = append(keptSrc, "  - "+sid)
		}
		if len(keptSrc) == 0 {
			continue
		}
		rawContent := pn.raw
		if hasBlocked {
			gains := mergeUniqueLines(nil, pn.gains, blockedEpIDs)
			antis := mergeUniqueLines(nil, pn.antis, blockedEpIDs)
			rules := mergeUniqueLines(nil, pn.rules, blockedEpIDs)
			obs := mergeUniqueLines(nil, pn.obs, blockedEpIDs)
			var sb strings.Builder
			verified := verifiedDate(pn.raw)
			if verified == "" {
				verified = today
			}
			sb.WriteString("---\nverified: " + verified + "\nsources:\n" + strings.Join(keptSrc, "\n") + "\n---\n\n")
			sb.WriteString(fmt.Sprintf("# Inherited Policy: %s (gains=%d, fails=%d)\n", pn.slug, len(gains), len(antis)))
			appendBoundedSection(&sb, "## Verified Gains (technique-card)", gains)
			appendBoundedSection(&sb, "## Deterministic Anti-Strategies (anti-strategy)", antis)
			appendBoundedSection(&sb, "## Observations", obs)
			appendBoundedSection(&sb, "## Conditional Search Rules (proposal / diagnosis / switching)", rules)
			rawContent = sb.String()
		}
		inherited = append(inherited, StagedNote{
			Slug:    pn.slug,
			Content: rawContent,
		})
	}
	rankStagedNotes(updated, stats)
	rankStagedNotes(inherited, stats)
	return enforceDreamPolicyBudget(updated, inherited, maxDreamTotalBytes), nil
}

// BuildAutoReplayCases synthesizes up to 6 non-empty recall cases from recent GAIN and
// hard-failure/regression episodes so maybeDream runs a real 3-arm gate (baseline vs candidate vs no_memory).
// When multiple architectures share a family, each case excludes an episode from another architecture
// to catch cross-arch bleed during offline consolidation.
func BuildAutoReplayCases(episodes []memory.Episode) []ReplayCase {
	if len(episodes) == 0 {
		return nil
	}
	latestByFamArch := make(map[string]map[string]string)
	for _, ep := range episodes {
		if !IsDreamEligibleEpisode(ep) {
			continue
		}
		v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
		if v == "" || v == "CONTROL_ONLY" || v == "INCONCLUSIVE" || v == "NOISY" {
			continue
		}
		k := episodeGroupKey(ep)
		if k.arch == "" {
			continue
		}
		if latestByFamArch[k.fam] == nil {
			latestByFamArch[k.fam] = make(map[string]string)
		}
		latestByFamArch[k.fam][k.arch] = ep.ID
	}

	var cases []ReplayCase
	seen := make(map[string]bool)
	for i := len(episodes) - 1; i >= 0 && len(cases) < 6; i-- {
		ep := episodes[i]
		if !IsDreamEligibleEpisode(ep) {
			continue
		}
		v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
		if v == "" || v == "CONTROL_ONLY" || v == "INCONCLUSIVE" || v == "NOISY" {
			continue
		}
		k := episodeGroupKey(ep)
		key := k.arch + "|" + k.fam + "|" + v
		if seen[key] {
			continue
		}
		seen[key] = true
		query := k.fam + " " + v
		excludes := ""
		if k.arch != "" {
			query = k.arch + " " + k.fam + " " + v
			var others []string
			for otherArch := range latestByFamArch[k.fam] {
				if otherArch != k.arch {
					others = append(others, otherArch)
				}
			}
			sort.Strings(others)
			if len(others) > 0 {
				excludes = latestByFamArch[k.fam][others[0]]
			}
		}
		cases = append(cases, ReplayCase{
			ID:       "auto-" + memory.SafeID(ep.ID),
			Kind:     "recall",
			Query:    query,
			Contains: ep.ID,
			Excludes: excludes,
		})
	}
	return cases
}

func deadEpisodeIDs(eps []memory.Episode) map[string]bool {
	effective := memory.EffectiveEpisodes(eps)
	dead := memory.SupersededIDs(eps)
	for _, ep := range effective {
		if id := oneLineField(ep.ID); id != "" && !IsDreamEligibleEpisode(ep) {
			dead[id] = true
		}
	}
	return dead
}

// Dream writes candidate notes and a unified staging.diff under <store>/staging/<runID>/
// without touching live L1 notes or L2 episodes. Superseded and ineligible episodes are revoked from the
// parent notes before synthesis; a live note that cites one and gets no replacement is staged for deletion.
func Dream(store *memory.Store, runID string, synth Synthesizer) (DreamResult, error) {
	unlock, err := acquireDreamLock(store.Root)
	if err != nil {
		return DreamResult{}, err
	}
	defer unlock()
	return dreamLocked(store, runID, synth)
}

func dreamLocked(store *memory.Store, runID string, synth Synthesizer) (DreamResult, error) {
	if runID == "" {
		runID = fmt.Sprintf("dream-%d", time.Now().UTC().UnixNano())
	}
	if !isSafeRunID(runID) {
		return DreamResult{}, fmt.Errorf("invalid dream runID %q", runID)
	}
	isDefaultSynth := synth == nil || reflect.ValueOf(synth).Pointer() == reflect.ValueOf(DeterministicSynthesizer).Pointer()
	if synth == nil {
		synth = DeterministicSynthesizer
	}
	eps, err := store.ListEpisodes()
	if err != nil {
		return DreamResult{}, err
	}
	_, liveNotes, err := store.ListNotes()
	if err != nil {
		return DreamResult{}, err
	}
	adHocNotes, err := store.ListAdHocNotes()
	if err != nil {
		return DreamResult{}, err
	}
	effective := memory.EffectiveEpisodes(eps)
	dead := deadEpisodeIDs(eps)
	parents := make(map[string]string, len(liveNotes))
	var revoked []string
	for name, raw := range liveNotes {
		if pn, ok := parseParentLiveNote(name, raw); ok {
			if out, changed, survives := revokeNote(pn, dead); changed {
				revoked = append(revoked, name)
				if !survives {
					continue
				}
				raw = out
			}
		}
		parents[name] = raw
	}
	stats, _ := store.UsageStats()
	var candidates []StagedNote
	if isDefaultSynth {
		candidates, err = synthesizeDeterministic(effective, parents, stats)
	} else {
		candidates, err = synth(effective, parents)
		if err == nil && len(stats) > 0 && len(candidates) > 1 {
			rankStagedNotes(candidates, stats)
			candidates = enforceDreamPolicyBudget(candidates, nil, maxDreamTotalBytes)
		}
	}
	if err != nil {
		return DreamResult{}, err
	}
	for i := range candidates {
		if candidates[i].Content, err = dropFlaggedLines(store, candidates[i].Content); err != nil {
			return DreamResult{}, err
		}
	}
	replaced := make(map[string]bool, len(candidates))
	for _, cand := range candidates {
		replaced[memory.SafeID(strings.TrimSuffix(cand.Slug, ".md"))+".md"] = true
	}

	stagingDir := filepath.Join(store.Root, "staging", runID)
	notesDir := filepath.Join(stagingDir, "notes")
	// A reused run ID must not carry staged notes over from the earlier run.
	if err := os.RemoveAll(stagingDir); err != nil {
		return DreamResult{}, err
	}
	if err := os.MkdirAll(notesDir, 0o755); err != nil {
		return DreamResult{}, err
	}

	var diffParts []string
	var stagedNames []string
	for _, cand := range candidates {
		slug := memory.SafeID(strings.TrimSuffix(cand.Slug, ".md"))
		name := slug + ".md"
		target := filepath.Join(notesDir, name)
		if err := os.WriteFile(target, []byte(cand.Content), 0o644); err != nil {
			return DreamResult{}, err
		}
		prev := liveNotes[name]
		d := memory.UnifiedDiff("live/"+name, "staging/"+name, prev, cand.Content)
		if d != "" {
			diffParts = append(diffParts, d)
		}
		stagedNames = append(stagedNames, name)
	}
	var removed []string
	sort.Strings(revoked)
	for _, name := range revoked {
		if replaced[name] {
			continue
		}
		if err := os.WriteFile(filepath.Join(notesDir, name), []byte(removeNoteMarker), 0o644); err != nil {
			return DreamResult{}, err
		}
		diffParts = append(diffParts, memory.UnifiedDiff("live/"+name, "staging/"+name, liveNotes[name], ""))
		stagedNames = append(stagedNames, name)
		removed = append(removed, name)
	}
	sort.Strings(stagedNames)

	diffPath := filepath.Join(stagingDir, "staging.diff")
	if err := os.WriteFile(diffPath, []byte(strings.Join(diffParts, "\n")), 0o644); err != nil {
		return DreamResult{}, err
	}
	return DreamResult{
		RunID:           runID,
		StagingDir:      stagingDir,
		DiffPath:        diffPath,
		StagedNotes:     stagedNames,
		RemovedNotes:    removed,
		AdHocNotesCount: len(adHocNotes),
	}, nil
}
