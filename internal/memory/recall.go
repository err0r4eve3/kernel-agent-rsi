package memory

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	defaultReadLines = 80
	maxReadLines     = 200
	defaultRouteCap  = 6
)

// RecallOptions scopes memory recall, L0 routing, and ReadItem by architecture,
// same-task holdout, and ratchet-evicted IDs.
type RecallOptions struct {
	Limit           int                `json:"limit,omitempty"`
	Arch            string             `json:"arch,omitempty"`
	HoldoutTask     string             `json:"holdout_task,omitempty"`
	AllowCampaignID string             `json:"allow_campaign_id,omitempty"`
	ExcludedIDs     map[string]bool    `json:"excluded_ids,omitempty"`
	GuardState      *verify.GuardState `json:"guard_state,omitempty"`
}

// MemoryReadResult returns a bounded line slice of one L1 note or L2 episode.
type MemoryReadResult struct {
	Layer          string   `json:"layer"`
	ID             string   `json:"id"`
	Ref            string   `json:"ref"` // what a submission cites in evidence_refs
	Title          string   `json:"title"`
	StartLine      int      `json:"start_line"`
	EndLine        int      `json:"end_line"`
	TotalLines     int      `json:"total_lines"`
	Truncated      bool     `json:"truncated,omitempty"`
	NextLineOffset int      `json:"next_line_offset,omitempty"`
	AsOf           string   `json:"as_of,omitempty"` // day of the newest evidence
	Content        string   `json:"content"`
	Sources        []string `json:"sources,omitempty"`
}

// bulletTagsRe matches the "[arch] [episode] " tags in front of the verdict of a Dream bullet.
var bulletTagsRe = regexp.MustCompile("^(?:\\[[^\\]]+\\] )+(?:\\(provisional-unconfirmed\\) )?`")

var titleArchBracketRe = regexp.MustCompile(`(?i)\[arch=([^\]]+)\]`)

func parseFrontmatterList(content string, keyName string) []string {
	lines := strings.Split(content, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return nil
	}
	target := strings.ToLower(strings.TrimSpace(keyName)) + ":"
	var out []string
	inList := false
	for _, line := range lines[1:] {
		t := strings.TrimSpace(line)
		if t == "---" {
			break
		}
		if inList {
			if strings.HasPrefix(t, "- ") {
				val := strings.Trim(strings.TrimSpace(strings.TrimPrefix(t, "- ")), `"'`)
				if val != "" {
					out = append(out, val)
				}
				continue
			}
			inList = false
		}
		if strings.HasPrefix(strings.ToLower(t), target) {
			val := strings.TrimSpace(t[len(target):])
			if val == "" {
				inList = true
			} else if strings.HasPrefix(val, "[") && strings.HasSuffix(val, "]") {
				for _, part := range strings.Split(val[1:len(val)-1], ",") {
					item := strings.Trim(strings.TrimSpace(part), `"'`)
					if item != "" {
						out = append(out, item)
					}
				}
			} else {
				for _, part := range strings.Split(val, ",") {
					item := strings.Trim(strings.TrimSpace(part), `"'`)
					if item != "" {
						out = append(out, item)
					}
				}
			}
		}
	}
	return out
}

func isExcludedID(layer, id string, excluded map[string]bool) bool {
	if len(excluded) == 0 {
		return false
	}
	switch layer {
	case "note":
		name := id
		if !strings.HasSuffix(name, ".md") {
			name += ".md"
		}
		slug := strings.TrimSuffix(name, ".md")
		return excluded[id] || excluded[name] || excluded[slug] || excluded["note:"+name] || excluded["note:"+slug]
	case "episode":
		return excluded[id] || excluded["ep:"+id] || excluded["exp:"+id]
	default:
		return excluded[id]
	}
}

func collectNoteArches(name, raw string, epMap map[string]Episode) []string {
	var out []string
	seen := make(map[string]bool)
	add := func(a string) {
		a = strings.TrimSpace(a)
		if a == "" || strings.EqualFold(a, "generic") || strings.EqualFold(a, "any") {
			return
		}
		low := strings.ToLower(a)
		if seen[low] {
			return
		}
		seen[low] = true
		out = append(out, a)
	}
	for _, a := range parseFrontmatterList(raw, "arch") {
		add(a)
	}
	title := extractNoteTitle(name, raw)
	for _, m := range titleArchBracketRe.FindAllStringSubmatch(title, -1) {
		add(m[1])
	}
	srcs := parseSourcesFrontmatter(raw)
	for _, sid := range srcs {
		if ep, ok := epMap[sid]; ok {
			add(ep.Metadata[MetaArch])
		}
	}
	if len(out) == 0 && len(srcs) == 0 {
		// Fall back to explicit chip tokens in filename/title when a standalone note has no sources.
		cls := verify.ClassifyArch(name + " " + title)
		if cls.Chip != "" {
			add(cls.Chip)
		}
	}
	return out
}

func collectNoteTasks(raw string, epMap map[string]Episode, allowCamp string) []string {
	var out []string
	seen := make(map[string]bool)
	add := func(t string) {
		c := verify.CanonicalTaskName(t)
		if c == "" || seen[c] {
			return
		}
		seen[c] = true
		out = append(out, c)
	}
	for _, t := range parseFrontmatterList(raw, "task") {
		add(t)
	}
	for _, t := range parseFrontmatterList(raw, "derived_from") {
		add(t)
	}
	srcs := parseSourcesFrontmatter(raw)
	if allowCamp != "" && len(srcs) > 0 {
		allSameCamp := true
		for _, sid := range srcs {
			ep, ok := epMap[sid]
			if !ok || strings.TrimSpace(ep.Metadata[MetaCampaignID]) != allowCamp {
				allSameCamp = false
				break
			}
		}
		if allSameCamp {
			return nil
		}
	}
	for _, sid := range srcs {
		if ep, ok := epMap[sid]; ok {
			if allowCamp != "" && strings.TrimSpace(ep.Metadata[MetaCampaignID]) == allowCamp {
				continue
			}
			if tk := strings.TrimSpace(ep.Metadata[MetaTask]); tk != "" {
				add(tk)
			} else if strings.TrimSpace(ep.Parent) != "" {
				add(ep.Parent)
			}
		}
	}
	return out
}

// IsEpisodeAllowed enforces ratchet exclusion, supersession, 3-layer architecture isolation, and
// same-task holdout (with Parent fallback when MetaTask is absent) across recall and hint paths.
func IsEpisodeAllowed(ep Episode, superseded map[string]bool, opts RecallOptions) (bool, string) {
	if isExcludedID("episode", ep.ID, opts.ExcludedIDs) {
		return false, "excluded by ratchet filter"
	}
	if superseded[ep.ID] {
		return false, "episode superseded by later correction"
	}
	archTrim := strings.TrimSpace(opts.Arch)
	if archTrim != "" {
		if epArch := strings.TrimSpace(ep.Metadata[MetaArch]); epArch != "" && !verify.SameArch(epArch, archTrim) {
			return false, fmt.Sprintf("episode arch %q does not match %q", epArch, archTrim)
		}
	}
	hold := verify.CanonicalTaskName(opts.HoldoutTask)
	allowCamp := strings.TrimSpace(opts.AllowCampaignID)
	if hold != "" && (allowCamp == "" || strings.TrimSpace(ep.Metadata[MetaCampaignID]) != allowCamp) {
		epTask := verify.CanonicalTaskName(ep.Metadata[MetaTask])
		if epTask == "" && strings.TrimSpace(ep.Parent) != "" {
			epTask = verify.CanonicalTaskName(ep.Parent)
		}
		if epTask != "" && epTask == hold {
			return false, fmt.Sprintf("episode withheld by same-task holdout (%s)", hold)
		}
	}
	return true, ""
}

// isItemAllowed enforces ratchet exclusion, 3-layer architecture isolation, formal guard satisfiability, and same-task holdout
// identically across RecallWithOptions, RoutesForScope, and ReadItem.
func isItemAllowed(layer, id, rawNote string, epMap map[string]Episode, old map[string]bool, opts RecallOptions) (bool, string) {
	if isExcludedID(layer, id, opts.ExcludedIDs) {
		return false, "excluded by ratchet filter"
	}
	archTrim := strings.TrimSpace(opts.Arch)
	canonArch := ""
	if archTrim != "" {
		canonArch = strings.ToLower(verify.CanonicalArchTag(archTrim))
	}
	hold := verify.CanonicalTaskName(opts.HoldoutTask)

	switch layer {
	case "hardware":
		if archTrim != "" {
			idLow := strings.ToLower(id)
			if !verify.SameArch(id, archTrim) && (canonArch == "" || !strings.Contains(idLow, canonArch)) {
				return false, fmt.Sprintf("hardware profile %q does not match arch %q", id, archTrim)
			}
		}
		return true, ""
	case "episode":
		if old[id] {
			return false, "episode superseded by later correction"
		}
		ep, ok := epMap[id]
		if !ok {
			return false, fmt.Sprintf("episode %q missing from L2 ledger", id)
		}
		return IsEpisodeAllowed(ep, old, opts)
	case "note":
		if strings.TrimSpace(rawNote) == "" {
			return false, fmt.Sprintf("note %q missing body", id)
		}
		if archTrim != "" {
			arches := collectNoteArches(id, rawNote, epMap)
			if len(arches) > 0 {
				matched := false
				for _, a := range arches {
					if verify.SameArch(a, archTrim) {
						matched = true
						break
					}
				}
				if !matched {
					return false, fmt.Sprintf("note arches %v do not match %q", arches, archTrim)
				}
			}
		}
		if hold != "" {
			for _, tk := range collectNoteTasks(rawNote, epMap, strings.TrimSpace(opts.AllowCampaignID)) {
				if tk == hold {
					return false, fmt.Sprintf("note withheld by same-task holdout (%s)", hold)
				}
			}
		}
		if disp, reason := evalNoteFormalGuard(rawNote, opts.GuardState); disp == verify.GuardRefuted {
			return false, reason
		}
		return true, ""
	default:
		return true, ""
	}
}

// RecallWithOptions searches L1 notes, L2 episodes, and hardware profiles with 3-layer arch isolation,
// same-task holdout, ratchet exclusion, and usage/outcome utility reranking.
func (s *Store) RecallWithOptions(query string, opts RecallOptions) ([]RecallHit, error) {
	limit := opts.Limit
	if limit <= 0 {
		limit = DefaultRecallK
	}
	if s.index == nil {
		if err := s.Reindex(); err != nil {
			return nil, err
		}
	} else {
		if _, err := s.SyncNotes(); err != nil {
			return nil, err
		}
	}
	eps, err := s.ListEpisodes()
	if err != nil {
		return nil, err
	}
	old := SupersededIDs(eps)
	epMap := make(map[string]Episode, len(eps))
	for _, ep := range eps {
		epMap[ep.ID] = ep
	}
	_, noteContents, err := s.ListNotes()
	if err != nil {
		return nil, err
	}
	// best-effort: the counts only order the notes, and the next write replaces a damaged file and keeps a copy
	usageStats, _ := s.UsageStats()

	searchLimit := limit*6 + len(old) + len(opts.ExcludedIDs) + 12
	found, err := s.index.Search(query, searchLimit)
	if err != nil {
		return nil, err
	}

	hits := make([]RecallHit, 0, min(limit, len(found)))
	for _, h := range found {
		rawNote := ""
		if h.Layer == "note" {
			rawNote = noteContents[h.ID]
		}
		if ok, _ := isItemAllowed(h.Layer, h.ID, rawNote, epMap, old, opts); !ok {
			continue
		}
		if h.Layer == "note" {
			st := usageStats[NormalizeUsageKey("note:"+h.ID)]
			h.Score = scoreNoteRecallHit(rawNote, h.Score, st, opts.GuardState)
		} else if h.Layer == "episode" {
			st := usageStats[NormalizeUsageKey("ep:"+h.ID)]
			h.Score *= utilityMultiplier(st)
		}
		hits = append(hits, h)
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].Layer+":"+hits[i].ID < hits[j].Layer+":"+hits[j].ID
	})
	if len(hits) > limit {
		hits = hits[:limit]
	}

	for i := range hits {
		hits[i].Ref = CitationRef(hits[i].Layer, hits[i].ID)
		if hits[i].Layer == "episode" {
			if ep, ok := epMap[hits[i].ID]; ok {
				hits[i].Snippet = formatEpisodeRecallSnippet(ep, 420)
				hits[i].AsOf = ep.EvidenceDate()
			}
			continue
		}
		if hits[i].Layer == "note" {
			fm, _ := splitFrontmatterFields(noteContents[hits[i].ID])
			hits[i].AsOf = fm["verified"]
		}
		if hits[i].Layer != "note" || len(hits[i].Sources) == 0 {
			continue
		}
		for _, sid := range hits[i].Sources {
			if ok, _ := isItemAllowed("episode", sid, "", epMap, old, opts); !ok {
				continue
			}
			ep, ok := epMap[sid]
			if !ok {
				continue
			}
			raw := ep.Outcome()
			if ep.Content != "" {
				raw += " | " + ep.Content
			}
			if len([]rune(raw)) > maxExcerptChars {
				raw = string([]rune(raw)[:maxExcerptChars]) + "…"
			}
			hits[i].SourceExcerpts = append(hits[i].SourceExcerpts, SourceExcerpt{
				EpisodeID: ep.ID,
				Verdict:   ep.Verdict,
				Excerpt:   raw,
			})
		}
	}
	return hits, nil
}

// ReadItem returns a bounded line slice of one L1 note or L2 episode after enforcing the exact same
// quarantine, arch-isolation, same-task holdout, and ratchet-exclusion gates as RecallWithOptions.
func (s *Store) ReadItem(id string, lineOffset, maxLines int, opts RecallOptions) (MemoryReadResult, error) {
	reqID := strings.TrimSpace(id)
	if reqID == "" {
		return MemoryReadResult{}, fmt.Errorf("memory item id must be nonempty")
	}
	if lineOffset <= 0 {
		lineOffset = 1
	}
	if maxLines <= 0 {
		maxLines = defaultReadLines
	}
	if maxLines > maxReadLines {
		maxLines = maxReadLines
	}
	if _, err := s.SyncNotes(); err != nil {
		return MemoryReadResult{}, err
	}
	eps, err := s.ListEpisodes()
	if err != nil {
		return MemoryReadResult{}, err
	}
	old := SupersededIDs(eps)
	epMap := make(map[string]Episode, len(eps))
	for _, ep := range eps {
		epMap[ep.ID] = ep
	}

	wantNoteOnly := strings.HasPrefix(reqID, "note:")
	wantEpOnly := strings.HasPrefix(reqID, "ep:") || strings.HasPrefix(reqID, "exp:")
	cleanID := reqID
	if wantNoteOnly {
		cleanID = strings.TrimSpace(strings.TrimPrefix(reqID, "note:"))
	} else if strings.HasPrefix(reqID, "ep:") {
		cleanID = strings.TrimSpace(strings.TrimPrefix(reqID, "ep:"))
	} else if strings.HasPrefix(reqID, "exp:") {
		cleanID = strings.TrimSpace(strings.TrimPrefix(reqID, "exp:"))
	}

	// 1. Try L1 note first unless explicitly prefixed ep:/exp:.
	if !wantEpOnly {
		noteName := cleanID
		if !strings.HasSuffix(noteName, ".md") {
			noteName = SafeID(noteName) + ".md"
		} else {
			noteName = SafeID(strings.TrimSuffix(noteName, ".md")) + ".md"
		}
		notePath := filepath.Join(s.notesDir(), noteName)
		if b, rerr := os.ReadFile(notePath); rerr == nil {
			s.mu.RLock()
			_, isQ := s.quarantined[noteName]
			s.mu.RUnlock()
			if isQ {
				return MemoryReadResult{}, fmt.Errorf("note %q is quarantined by memlint", noteName)
			}
			raw := string(b)
			if ok, reason := isItemAllowed("note", noteName, raw, epMap, old, opts); !ok {
				return MemoryReadResult{}, fmt.Errorf("note %q blocked: %s", noteName, reason)
			}
			res := sliceMemoryLines("note", noteName, extractNoteTitle(noteName, raw), raw, parseSourcesFrontmatter(raw), lineOffset, maxLines)
			fm, _ := splitFrontmatterFields(raw)
			res.AsOf = fm["verified"]
			return res, nil
		}
		if wantNoteOnly {
			return MemoryReadResult{}, fmt.Errorf("note %q not found", cleanID)
		}
	}

	// 2. Try L2 episode.
	ep, ok := epMap[cleanID]
	if !ok {
		return MemoryReadResult{}, fmt.Errorf("memory item %q not found", reqID)
	}
	if allowed, reason := isItemAllowed("episode", ep.ID, "", epMap, old, opts); !allowed {
		return MemoryReadResult{}, fmt.Errorf("episode %q blocked: %s", ep.ID, reason)
	}
	full := formatEpisodeFullText(ep)
	res := sliceMemoryLines("episode", ep.ID, ep.Outcome(), full, []string{ep.ID}, lineOffset, maxLines)
	res.AsOf = ep.EvidenceDate()
	return res, nil
}

func formatEpisodeFullText(ep Episode) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "# Episode: %s\n", ep.ID)
	fmt.Fprintf(&sb, "timestamp: %s\nkind: %s\nfamily: %s\nverdict: %s\n", ep.Timestamp, ep.Kind, ep.Family, ep.Verdict)
	if len(ep.Cases) > 0 {
		fmt.Fprintf(&sb, "cases: %s\n", strings.Join(ep.Cases, ","))
	}
	if len(ep.Metadata) > 0 {
		keys := make([]string, 0, len(ep.Metadata))
		for k := range ep.Metadata {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&sb, "%s: %s\n", k, ep.Metadata[k])
		}
	}
	sb.WriteString("\n## Summary\n")
	sb.WriteString(strings.TrimSpace(ep.Summary) + "\n")
	if strings.TrimSpace(ep.Content) != "" {
		sb.WriteString("\n## Content\n")
		sb.WriteString(strings.TrimSpace(ep.Content) + "\n")
	}
	if strings.TrimSpace(ep.Diff) != "" {
		sb.WriteString("\n## Diff\n")
		sb.WriteString(strings.TrimSpace(ep.Diff) + "\n")
	}
	if strings.TrimSpace(ep.Trace) != "" {
		sb.WriteString("\n## Trace\n")
		sb.WriteString(strings.TrimSpace(ep.Trace) + "\n")
	}
	return sb.String()
}

// CitationRef names a note or an episode the way evidence_refs and the usage statistics do. Other layers carry no
// outcome, so they have no reference.
func CitationRef(layer, id string) string {
	switch layer {
	case "note":
		return NormalizeUsageKey("note:" + id)
	case "episode":
		return NormalizeUsageKey("ep:" + id)
	}
	return ""
}

// ReadText returns a bounded line slice of a text that is outside the memory store, with the limits of ReadItem.
func ReadText(layer, id, title, content string, lineOffset, maxLines int) MemoryReadResult {
	if maxLines <= 0 {
		maxLines = defaultReadLines
	}
	return sliceMemoryLines(layer, id, title, content, nil, max(lineOffset, 1), min(maxLines, maxReadLines))
}

func sliceMemoryLines(layer, id, title, content string, sources []string, lineOffset, maxLines int) MemoryReadResult {
	normalized := strings.ReplaceAll(strings.TrimSuffix(content, "\n"), "\r\n", "\n")
	lines := strings.Split(normalized, "\n")
	total := len(lines)
	if lineOffset > total {
		return MemoryReadResult{
			Layer:      layer,
			ID:         id,
			Ref:        CitationRef(layer, id),
			Title:      title,
			StartLine:  lineOffset,
			EndLine:    total,
			TotalLines: total,
			Sources:    sources,
		}
	}
	startIdx := lineOffset - 1
	endIdx := min(total, startIdx+maxLines)
	res := MemoryReadResult{
		Layer:      layer,
		ID:         id,
		Ref:        CitationRef(layer, id),
		Title:      title,
		StartLine:  lineOffset,
		EndLine:    endIdx,
		TotalLines: total,
		Content:    strings.Join(lines[startIdx:endIdx], "\n"),
		Sources:    sources,
	}
	if endIdx < total {
		res.Truncated = true
		res.NextLineOffset = endIdx + 1
	}
	return res
}

func extractNoteHook(body string, maxRunes int) string {
	if maxRunes <= 0 {
		maxRunes = 120
	}
	fmFields, rest := splitFrontmatterFields(body)
	candidate := ""
	for _, k := range []string{"summary", "description"} {
		if v := strings.TrimSpace(fmFields[k]); v != "" {
			candidate = v
			break
		}
	}
	if candidate == "" {
		var gainBullet, adHocBullet, antiBullet, obsBullet, ruleBullet string
		inSec := ""
		for _, line := range strings.Split(rest, "\n") {
			t := strings.TrimSpace(line)
			if strings.HasPrefix(t, "## ") {
				low := strings.ToLower(t)
				switch {
				case strings.Contains(low, "verified gains"):
					inSec = "gains"
				case strings.Contains(low, "anti-strategies"):
					inSec = "anti"
				case strings.Contains(low, "observations"):
					inSec = "obs"
				case strings.Contains(low, "conditional search rules"):
					inSec = "rules"
				default:
					inSec = "other"
				}
				continue
			}
			if !strings.HasPrefix(t, "- ") || strings.HasPrefix(t, "- ... (") {
				continue
			}
			item := strings.TrimPrefix(t, "- ")
			switch inSec {
			case "gains":
				if gainBullet == "" {
					gainBullet = item
				}
			case "obs":
				if strings.Contains(item, "[ad-hoc note]") && adHocBullet == "" {
					adHocBullet = item
				} else if obsBullet == "" {
					obsBullet = item
				}
			case "anti":
				if antiBullet == "" {
					antiBullet = item
				}
			case "rules":
				if strings.Contains(item, "`PROPOSAL`") && ruleBullet == "" {
					ruleBullet = item
				}
			}
		}
		switch {
		case gainBullet != "":
			candidate = gainBullet
		case adHocBullet != "":
			candidate = adHocBullet
		case antiBullet != "":
			candidate = antiBullet
		case obsBullet != "":
			candidate = obsBullet
		case ruleBullet != "":
			candidate = ruleBullet
		}
	}
	if candidate == "" {
		for _, line := range strings.Split(rest, "\n") {
			t := strings.TrimSpace(line)
			if t == "" || strings.HasPrefix(t, "#") || strings.HasPrefix(t, ">") || t == "---" {
				continue
			}
			candidate = strings.TrimPrefix(t, "- ")
			break
		}
	}
	candidate = strings.Join(strings.Fields(candidate), " ")
	candidate = bulletTagsRe.ReplaceAllStringFunc(candidate, stripBulletTags) // the route already names the note and its arch
	runes := []rune(candidate)
	if len(runes) > maxRunes {
		return string(runes[:maxRunes-1]) + "…"
	}
	return candidate
}

// stripBulletTags keeps the unconfirmed mark, because the hook must not present such a gain as verified.
func stripBulletTags(tags string) string {
	if strings.Contains(tags, "(provisional-unconfirmed)") {
		return "(provisional-unconfirmed) `"
	}
	return "`"
}

func classifyNoteSignalTier(body string) int {
	hasGain := false
	hasAdHoc := false
	hasAnti := false
	inSec := ""
	for _, line := range strings.Split(body, "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "## ") {
			low := strings.ToLower(t)
			switch {
			case strings.Contains(low, "verified gains"):
				inSec = "gains"
			case strings.Contains(low, "anti-strategies"):
				inSec = "anti"
			case strings.Contains(low, "observations"):
				inSec = "obs"
			default:
				inSec = ""
			}
			continue
		}
		if !strings.HasPrefix(t, "- ") || strings.HasPrefix(t, "- ... (") {
			continue
		}
		switch inSec {
		case "gains":
			hasGain = true
		case "obs":
			if strings.Contains(t, "[ad-hoc note]") {
				hasAdHoc = true
			}
		case "anti":
			hasAnti = true
		}
	}
	switch {
	case hasGain && hasAdHoc:
		return 4
	case hasGain:
		return 3
	case hasAdHoc:
		return 2
	case hasAnti:
		return 1
	default:
		return 0
	}
}

type rankedNoteEntry struct {
	name       string
	slug       string
	title      string
	hook       string
	verified   string
	net        int
	usage      int
	signalTier int
	entailed   bool
}

func (s *Store) rankedActiveNotes(opts RecallOptions, checkScope bool) ([]rankedNoteEntry, error) {
	if _, err := s.SyncNotes(); err != nil {
		return nil, err
	}
	names, contents, err := s.ListNotes()
	if err != nil {
		return nil, err
	}
	eps, err := s.ListEpisodes()
	if err != nil {
		return nil, err
	}
	old := SupersededIDs(eps)
	epMap := make(map[string]Episode, len(eps))
	for _, ep := range eps {
		epMap[ep.ID] = ep
	}
	// best-effort: the counts only order the notes, and the next write replaces a damaged file and keeps a copy
	usageStats, _ := s.UsageStats()
	now := time.Now()

	s.mu.RLock()
	var entries []rankedNoteEntry
	for _, name := range names {
		if _, isQ := s.quarantined[name]; isQ {
			continue
		}
		if s.tainted[name] {
			continue
		}
		body := contents[name]
		if isDeprecatedNote(body) {
			continue
		}
		if checkScope {
			if ok, _ := isItemAllowed("note", name, body, epMap, old, opts); !ok {
				continue
			}
		}
		slug := strings.TrimSuffix(name, ".md")
		fm, _ := splitFrontmatterFields(body)
		st := usageStats[NormalizeUsageKey("note:"+slug)]
		disp, _ := evalNoteFormalGuard(body, opts.GuardState)
		entries = append(entries, rankedNoteEntry{
			name:       name,
			slug:       slug,
			title:      extractNoteTitle(name, body),
			hook:       extractNoteHook(body, 120),
			verified:   fm["verified"],
			net:        st.net(),
			usage:      st.RecentUsage(now),
			signalTier: classifyNoteSignalTier(body),
			entailed:   disp == verify.GuardEntailed,
		})
	}
	s.mu.RUnlock()

	sort.Slice(entries, func(i, j int) bool {
		return lessRankedNoteEntries(entries[i], entries[j])
	})
	return entries, nil
}

// RoutesForScope returns compact L0 route lines filtered by arch, same-task holdout, and ratchet exclusions,
// paired with "note_idx:<slug>" audit refs for white-box session tracking.
func (s *Store) RoutesForScope(opts RecallOptions, maxBytes int) ([]string, []string, error) {
	if maxBytes <= 0 {
		maxBytes = 900
	}
	entries, err := s.rankedActiveNotes(opts, true)
	if err != nil {
		return nil, nil, err
	}
	var routes, auditRefs []string
	used := 0
	for _, e := range entries {
		if len(routes) >= defaultRouteCap {
			break
		}
		line := fmt.Sprintf("[Mem-Route %s] %s", e.slug, e.title)
		if e.hook != "" {
			line += " — " + e.hook
		}
		line += fmt.Sprintf(" — recall(id=%q)", e.name)
		if len(routes) > 0 && used+len(line)+1 > maxBytes {
			break
		}
		if len(routes) == 0 && len(line) > maxBytes {
			// Ensure first highest-ranked route fits budget cleanly.
			maxTitle := max(48, maxBytes-len(e.slug)-len(e.name)-40)
			if len([]rune(e.title)) > maxTitle {
				e.title = string([]rune(e.title)[:maxTitle-1]) + "…"
			}
			line = fmt.Sprintf("[Mem-Route %s] %s — recall(id=%q)", e.slug, e.title, e.name)
		}
		routes = append(routes, line)
		auditRefs = append(auditRefs, "note_idx:"+e.slug)
		used += len(line) + 1
	}
	return routes, auditRefs, nil
}
