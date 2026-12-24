package kb

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

// Card represents one read-only hardware constraint or Kernel Zoo reference card.
type Card struct {
	ID              string   `json:"id"`
	Title           string   `json:"title"`
	Tags            []string `json:"tags,omitempty"`
	Backend         string   `json:"backend,omitempty"`
	Arch            []string `json:"arch,omitempty"`
	WaveMode        string   `json:"wave_mode,omitempty"`
	CardType        string   `json:"card_type,omitempty"` // technique-card | anti-strategy | symptom-card | doc
	Status          string   `json:"status,omitempty"`
	WhenNarrow      string   `json:"when_narrow,omitempty"`
	WhenBroad       string   `json:"when_broad,omitempty"`
	Summary         string   `json:"summary,omitempty"`
	FailureCategory string   `json:"failure_category,omitempty"`
	Toolchain       string   `json:"toolchain,omitempty"`
	Helpful         int      `json:"helpful,omitempty"`
	Harmful         int      `json:"harmful,omitempty"`
	SchemaVersion   string   `json:"schema_version,omitempty"`
	Path            string   `json:"path"`
	Content         string   `json:"content"`
}

// SearchHit returns a ranked KB card with compact snippet or single-line index metadata.
type SearchHit struct {
	ID              string   `json:"id"`
	Title           string   `json:"title"`
	Tags            []string `json:"tags,omitempty"`
	Backend         string   `json:"backend,omitempty"`
	Arch            []string `json:"arch,omitempty"`
	WaveMode        string   `json:"wave_mode,omitempty"`
	CardType        string   `json:"card_type,omitempty"`
	Status          string   `json:"status,omitempty"`
	WhenNarrow      string   `json:"when_narrow,omitempty"`
	WhenBroad       string   `json:"when_broad,omitempty"`
	Summary         string   `json:"summary,omitempty"`
	FailureCategory string   `json:"failure_category,omitempty"`
	Helpful         int      `json:"helpful,omitempty"`
	Harmful         int      `json:"harmful,omitempty"`
	Score           float64  `json:"score"`
	Snippet         string   `json:"snippet"`
	Path            string   `json:"path"`
}

// SearchOptions controls BM25 ranking, strict arch/wave isolation, backend filtering, and snippet size.
type SearchOptions struct {
	Limit           int
	MaxSnippetRunes int
	ExcludeBackends []string
	PreferBackends  []string
	RequireArch     string   // strict arch boundary (e.g. "gfx1100", "maca", "sm_90")
	RequireWaveMode string   // optional "wave32" | "wave64" | "warp128"
	CardTypes       []string // optional filter e.g. ["technique-card", "anti-strategy"]
}

const DefaultSnippetRunes = 1600

// Store is an immutable, pure-Go BM25 index over one or more read-only KB directories.
type Store struct {
	Cards []Card
	byID  map[string]int
	df    map[string]int
	tf    []map[string]int
	dl    []int
	avgDL float64
}

// isDir reports whether path exists and is a directory.
func isDir(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// DiscoverDir resolves the knowledge base directory using explicit flag, KARSI_KB_DIR,
// current working directory ./kb, and paths relative to the running executable.
func DiscoverDir(explicit string) string {
	cwd, _ := os.Getwd()
	exePath, _ := os.Executable()
	return discoverDirFrom(explicit, os.Getenv("KARSI_KB_DIR"), cwd, exePath)
}

func discoverDirFrom(explicit, envDir, cwd, exePath string) string {
	explicit = strings.TrimSpace(explicit)
	if explicit != "" && explicit != "kb" {
		return explicit
	}
	if explicit == "kb" && cwd != "" && isDir(filepath.Join(cwd, "kb")) {
		return explicit
	}
	envDir = strings.TrimSpace(envDir)
	if envDir != "" && isDir(envDir) {
		return envDir
	}
	if cwd != "" {
		cwdKB := filepath.Join(cwd, "kb")
		if isDir(cwdKB) {
			return cwdKB
		}
	}
	if exePath != "" {
		resolved := exePath
		if r, err := filepath.EvalSymlinks(exePath); err == nil {
			resolved = r
		}
		exeDir := filepath.Dir(resolved)
		candidates := []string{
			filepath.Join(exeDir, "kb"),
			filepath.Join(exeDir, "..", "kb"),
			filepath.Join(exeDir, "..", "share", "kernel-agent-rsi", "kb"),
		}
		for _, cand := range candidates {
			if isDir(cand) {
				if abs, err := filepath.Abs(cand); err == nil {
					return abs
				}
				return cand
			}
		}
	}
	if explicit != "" {
		return explicit
	}
	return "kb"
}

// Load reads every .md and .json card from dirs recursively (skipping index.json manifests and symlinks)
// and builds a pure-Go BM25 index. Supports both flat Card JSON and structured clean-1.3 / karsi-kb-card/v1 JSON.
func Load(dirs ...string) (*Store, error) {
	var cards []Card
	for _, dir := range dirs {
		if strings.TrimSpace(dir) == "" {
			continue
		}
		err := filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				return nil
			}
			if d.Type()&os.ModeSymlink != 0 {
				return nil
			}
			nameLower := strings.ToLower(d.Name())
			ext := filepath.Ext(nameLower)
			if ext != ".md" && ext != ".json" {
				return nil
			}
			if nameLower == "index.json" {
				return nil
			}
			raw, rerr := os.ReadFile(p)
			if rerr != nil {
				return rerr
			}
			if ext == ".json" {
				if c, ok := parseJSONCard(p, raw); ok {
					cards = append(cards, c)
					return nil
				}
				// Skip non-card JSON metadata files rather than indexing raw braces.
				return nil
			}
			c := parseMarkdownCard(p, string(raw))
			cards = append(cards, c)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("load kb dir %q: %w", dir, err)
		}
	}

	sort.Slice(cards, func(i, j int) bool { return cards[i].ID < cards[j].ID })
	s := &Store{
		Cards: cards,
		byID:  make(map[string]int, len(cards)),
		df:    make(map[string]int),
		tf:    make([]map[string]int, len(cards)),
		dl:    make([]int, len(cards)),
	}
	totalLen := 0
	for i, c := range cards {
		s.byID[strings.ToLower(strings.TrimSpace(c.ID))] = i
		text := strings.Join([]string{
			c.ID,
			c.Title,
			strings.Join(c.Tags, " "),
			c.Backend,
			strings.Join(c.Arch, " "),
			c.WaveMode,
			c.CardType,
			c.WhenNarrow,
			c.WhenBroad,
			c.Summary,
			c.Content,
		}, " ")
		toks := tokenize(text)
		s.dl[i] = len(toks)
		totalLen += len(toks)
		freq := make(map[string]int)
		seen := make(map[string]bool)
		for _, tok := range toks {
			freq[tok]++
			if !seen[tok] {
				s.df[tok]++
				seen[tok] = true
			}
		}
		s.tf[i] = freq
	}
	if len(cards) > 0 {
		s.avgDL = float64(totalLen) / float64(len(cards))
	}
	return s, nil
}

// structuredJSONCard covers both atrex clean-1.3 and karsi-kb-card/v1 JSON records.
type structuredJSONCard struct {
	Store         string   `json:"store"`
	WikiID        string   `json:"wiki_id"`
	ID            string   `json:"id"`
	Source        string   `json:"source"`
	SchemaVersion string   `json:"schema_version"`
	Type          string   `json:"type"`
	CardType      string   `json:"card_type"`
	Status        string   `json:"status"`
	Title         string   `json:"title"`
	Backend       string   `json:"backend"`
	Tags          []string `json:"tags"`
	IndexSummary  string   `json:"index_summary"`
	Summary       string   `json:"summary"`
	AppliesTo     *struct {
		Vendor    string   `json:"vendor"`
		Arch      []string `json:"arch"`
		WaveMode  string   `json:"wave_mode"`
		DSL       []string `json:"dsl"`
		Operators []string `json:"operators"`
		Dtypes    []string `json:"dtypes"`
		Regimes   []string `json:"regimes"`
	} `json:"applies_to"`
	WhenConditions *struct {
		WhenNarrow string `json:"when_narrow"`
		WhenBroad  string `json:"when_broad"`
	} `json:"when_conditions"`
	ACECounters *struct {
		Helpful int `json:"helpful"`
		Harmful int `json:"harmful"`
	} `json:"ace_counters"`
	Payload map[string]any `json:"payload"`
	Content string         `json:"content"`
	Prov    *struct {
		Compiler string `json:"compiler"`
	} `json:"provenance"`
	Retrieval *struct {
		Scope *struct {
			Vendor        string   `json:"vendor"`
			Arch          string   `json:"arch"`
			Architectures []string `json:"architectures"`
			DSL           string   `json:"dsl"`
			Operators     []string `json:"operators"`
		} `json:"scope"`
		TechniqueTags []string `json:"technique_tags"`
		Triggers      []string `json:"triggers"`
	} `json:"retrieval"`
}

func parseJSONCard(path string, raw []byte) (Card, bool) {
	base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))

	// Try flat Card JSON first when content is explicitly populated.
	var flat Card
	if err := json.Unmarshal(raw, &flat); err == nil && strings.TrimSpace(flat.Content) != "" {
		if flat.ID == "" {
			flat.ID = base
		}
		if flat.Title == "" {
			flat.Title = flat.ID
		}
		flat.Path = path
		return flat, true
	}

	// Try structured clean-1.3 / karsi-kb-card/v1 JSON.
	var sc structuredJSONCard
	if err := json.Unmarshal(raw, &sc); err != nil {
		return Card{}, false
	}
	if sc.WikiID == "" && sc.ID == "" && sc.Payload == nil && sc.IndexSummary == "" {
		return Card{}, false
	}
	c := Card{
		ID:            firstNonEmpty(sc.WikiID, sc.ID, base),
		Title:         firstNonEmpty(sc.Title, sc.IndexSummary, sc.Summary, sc.ID, sc.WikiID, base),
		Tags:          append([]string(nil), sc.Tags...),
		Backend:       strings.TrimSpace(sc.Backend),
		CardType:      firstNonEmpty(sc.Type, sc.CardType),
		Status:        strings.TrimSpace(sc.Status),
		Summary:       firstNonEmpty(sc.IndexSummary, sc.Summary),
		SchemaVersion: strings.TrimSpace(sc.SchemaVersion),
		Path:          path,
	}
	if sc.AppliesTo != nil {
		for _, a := range sc.AppliesTo.Arch {
			if t := strings.ToLower(strings.TrimSpace(a)); t != "" {
				c.Arch = append(c.Arch, t)
			}
		}
		c.WaveMode = strings.ToLower(strings.TrimSpace(sc.AppliesTo.WaveMode))
		if c.Backend == "" {
			if len(sc.AppliesTo.DSL) > 0 {
				c.Backend = strings.ToLower(strings.TrimSpace(sc.AppliesTo.DSL[0]))
			} else if sc.AppliesTo.Vendor != "" {
				c.Backend = strings.ToLower(strings.TrimSpace(sc.AppliesTo.Vendor))
			}
		}
		c.Tags = appendUnique(c.Tags, sc.AppliesTo.DSL...)
		c.Tags = appendUnique(c.Tags, sc.AppliesTo.Operators...)
		c.Tags = appendUnique(c.Tags, sc.AppliesTo.Dtypes...)
		c.Tags = appendUnique(c.Tags, sc.AppliesTo.Regimes...)
	}
	if sc.Retrieval != nil {
		if sc.Retrieval.Scope != nil {
			if len(c.Arch) == 0 {
				for _, a := range sc.Retrieval.Scope.Architectures {
					if t := strings.ToLower(strings.TrimSpace(a)); t != "" {
						c.Arch = append(c.Arch, t)
					}
				}
				if len(c.Arch) == 0 && strings.TrimSpace(sc.Retrieval.Scope.Arch) != "" {
					c.Arch = append(c.Arch, strings.ToLower(strings.TrimSpace(sc.Retrieval.Scope.Arch)))
				}
			}
			if c.Backend == "" {
				c.Backend = firstNonEmpty(strings.ToLower(sc.Retrieval.Scope.DSL), strings.ToLower(sc.Retrieval.Scope.Vendor))
			}
			c.Tags = appendUnique(c.Tags, sc.Retrieval.Scope.Operators...)
		}
		c.Tags = appendUnique(c.Tags, sc.Retrieval.TechniqueTags...)
		if c.WhenNarrow == "" && len(sc.Retrieval.Triggers) > 0 {
			c.WhenNarrow = strings.TrimSpace(sc.Retrieval.Triggers[0])
		}
	}
	if sc.WhenConditions != nil {
		c.WhenNarrow = firstNonEmpty(sc.WhenConditions.WhenNarrow, c.WhenNarrow)
		c.WhenBroad = strings.TrimSpace(sc.WhenConditions.WhenBroad)
	}
	if sc.ACECounters != nil {
		c.Helpful = sc.ACECounters.Helpful
		c.Harmful = sc.ACECounters.Harmful
	}
	if sc.Prov != nil {
		c.Toolchain = strings.TrimSpace(sc.Prov.Compiler)
	}
	if fc, ok := sc.Payload["failure_category"].(string); ok {
		c.FailureCategory = strings.TrimSpace(fc)
	}

	var sb strings.Builder
	if c.Title != "" {
		sb.WriteString("# " + c.Title + "\n")
	}
	if c.Summary != "" && c.Summary != c.Title {
		sb.WriteString(c.Summary + "\n")
	}
	if c.WhenNarrow != "" {
		sb.WriteString("WHEN (narrow): " + c.WhenNarrow + "\n")
	}
	if c.WhenBroad != "" {
		sb.WriteString("WHEN (broad): " + c.WhenBroad + "\n")
	}
	if strings.TrimSpace(sc.Content) != "" {
		sb.WriteString(strings.TrimSpace(sc.Content) + "\n")
	}
	if len(sc.Payload) > 0 {
		keys := make([]string, 0, len(sc.Payload))
		for k := range sc.Payload {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			v := sc.Payload[k]
			if v == nil {
				continue
			}
			switch tv := v.(type) {
			case string:
				if strings.TrimSpace(tv) != "" {
					fmt.Fprintf(&sb, "- %s: %s\n", k, strings.TrimSpace(tv))
				}
			default:
				b, _ := json.Marshal(tv)
				fmt.Fprintf(&sb, "- %s: %s\n", k, string(b))
			}
		}
	}
	c.Content = strings.TrimSpace(sb.String())
	if c.Content == "" {
		return Card{}, false
	}
	return c, true
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if t := strings.TrimSpace(v); t != "" {
			return t
		}
	}
	return ""
}

func appendUnique(dst []string, more ...string) []string {
	seen := make(map[string]bool, len(dst))
	for _, d := range dst {
		seen[strings.ToLower(strings.TrimSpace(d))] = true
	}
	for _, m := range more {
		t := strings.TrimSpace(m)
		if t == "" {
			continue
		}
		k := strings.ToLower(t)
		if seen[k] {
			continue
		}
		seen[k] = true
		dst = append(dst, t)
	}
	return dst
}

func parseListValue(raw string) []string {
	raw = strings.Trim(strings.TrimSpace(raw), "[]")
	var out []string
	for _, t := range strings.Split(raw, ",") {
		t = strings.Trim(strings.TrimSpace(t), `"'`)
		if t != "" {
			out = append(out, t)
		}
	}
	return out
}

func parseMarkdownCard(path, text string) Card {
	base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	card := Card{
		ID:      base,
		Title:   base,
		Path:    path,
		Content: text,
	}
	body := text
	if strings.HasPrefix(text, "---\n") {
		if end := strings.Index(text[4:], "\n---"); end >= 0 {
			fm := text[4 : 4+end]
			body = strings.TrimSpace(text[4+end+4:])
			for _, line := range strings.Split(fm, "\n") {
				line = strings.TrimSpace(line)
				switch {
				case strings.HasPrefix(line, "id:"):
					card.ID = strings.TrimSpace(strings.TrimPrefix(line, "id:"))
				case strings.HasPrefix(line, "title:"):
					card.Title = strings.TrimSpace(strings.TrimPrefix(line, "title:"))
				case strings.HasPrefix(line, "backend:"):
					card.Backend = strings.TrimSpace(strings.TrimPrefix(line, "backend:"))
				case strings.HasPrefix(line, "tags:"):
					card.Tags = parseListValue(strings.TrimPrefix(line, "tags:"))
				case strings.HasPrefix(line, "arch:"):
					for _, a := range parseListValue(strings.TrimPrefix(line, "arch:")) {
						card.Arch = append(card.Arch, strings.ToLower(a))
					}
				case strings.HasPrefix(line, "wave_mode:"):
					card.WaveMode = strings.ToLower(strings.TrimSpace(strings.TrimPrefix(line, "wave_mode:")))
				case strings.HasPrefix(line, "card_type:"):
					card.CardType = strings.TrimSpace(strings.TrimPrefix(line, "card_type:"))
				case strings.HasPrefix(line, "type:"):
					if card.CardType == "" {
						card.CardType = strings.TrimSpace(strings.TrimPrefix(line, "type:"))
					}
				case strings.HasPrefix(line, "status:"):
					card.Status = strings.TrimSpace(strings.TrimPrefix(line, "status:"))
				case strings.HasPrefix(line, "when_narrow:"):
					card.WhenNarrow = strings.TrimSpace(strings.TrimPrefix(line, "when_narrow:"))
				case strings.HasPrefix(line, "when_broad:"):
					card.WhenBroad = strings.TrimSpace(strings.TrimPrefix(line, "when_broad:"))
				case strings.HasPrefix(line, "summary:"):
					card.Summary = strings.TrimSpace(strings.TrimPrefix(line, "summary:"))
				case strings.HasPrefix(line, "failure_category:"):
					card.FailureCategory = strings.TrimSpace(strings.TrimPrefix(line, "failure_category:"))
				case strings.HasPrefix(line, "toolchain:"):
					card.Toolchain = strings.TrimSpace(strings.TrimPrefix(line, "toolchain:"))
				case strings.HasPrefix(line, "helpful:"):
					if n, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "helpful:"))); err == nil {
						card.Helpful = n
					}
				case strings.HasPrefix(line, "harmful:"):
					if n, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "harmful:"))); err == nil {
						card.Harmful = n
					}
				}
			}
		}
	}
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "# ") && card.Title == base {
			card.Title = strings.TrimSpace(strings.TrimPrefix(line, "# "))
			break
		}
	}
	card.Content = body
	return card
}

func tokenize(s string) []string {
	var toks []string
	var cur []rune
	flush := func() {
		if len(cur) > 0 {
			toks = append(toks, strings.ToLower(string(cur)))
			cur = cur[:0]
		}
	}
	for _, r := range s {
		if unicode.Is(unicode.Han, r) {
			flush()
			toks = append(toks, string(r))
		} else if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()
	return toks
}

// Get returns the full, untruncated Card for id (case-insensitive exact match).
func (s *Store) Get(id string) (Card, bool) {
	if s == nil {
		return Card{}, false
	}
	key := strings.ToLower(strings.TrimSpace(id))
	if key == "" {
		return Card{}, false
	}
	if idx, ok := s.byID[key]; ok && idx >= 0 && idx < len(s.Cards) {
		return s.Cards[idx], true
	}
	return Card{}, false
}

// Search ranks KB cards with BM25 (k1=1.2, b=0.75) and returns up to limit hits.
func (s *Store) Search(query string, limit int) []SearchHit {
	return s.SearchWithOptions(query, SearchOptions{Limit: limit, MaxSnippetRunes: DefaultSnippetRunes})
}

// cardOwnedByBackend reports whether a card is written for backend. Tags are ignored: a generic
// or MACA card may be tagged with every backend it discusses.
func cardOwnedByBackend(c Card, backend string) bool {
	b := strings.ToLower(strings.TrimSpace(backend))
	if b == "" {
		return false
	}
	id := strings.ToLower(strings.TrimSpace(c.ID))
	if strings.EqualFold(strings.TrimSpace(c.Backend), b) || strings.HasPrefix(id, b+"-") || strings.HasPrefix(id, b+"_") {
		return true
	}
	for _, a := range c.Arch {
		if strings.HasPrefix(strings.ToLower(strings.TrimSpace(a)), b) {
			return true
		}
	}
	return false
}

func cardMatchesBackend(c Card, backend string) bool {
	b := strings.ToLower(strings.TrimSpace(backend))
	if b == "" {
		return false
	}
	cb := strings.ToLower(strings.TrimSpace(c.Backend))
	id := strings.ToLower(strings.TrimSpace(c.ID))
	if cb == b || strings.HasPrefix(id, b+"-") || strings.HasPrefix(id, b+"_") {
		return true
	}
	for _, a := range c.Arch {
		al := strings.ToLower(strings.TrimSpace(a))
		if al == b || strings.HasPrefix(al, b) {
			return true
		}
	}
	for _, tag := range c.Tags {
		if strings.ToLower(strings.TrimSpace(tag)) == b {
			return true
		}
	}
	return false
}

func normalizeArchToken(s string) string {
	t := strings.ToLower(strings.TrimSpace(s))
	if strings.HasPrefix(t, "sm_") && len(t) > 3 {
		return "sm" + t[3:]
	}
	return t
}

func archFamilyContains(family, cardArch string) bool {
	ca := normalizeArchToken(cardArch)
	switch normalizeArchToken(family) {
	case "rocm", "hip", "amd":
		return strings.HasPrefix(ca, "gfx") || ca == "rocm" || ca == "rdna3" || ca == "cdna3"
	case "rdna3":
		return strings.HasPrefix(ca, "gfx11") || ca == "rdna3"
	case "cdna3":
		return strings.HasPrefix(ca, "gfx94") || ca == "cdna3"
	case "cuda", "nvidia":
		return strings.HasPrefix(ca, "sm") && len(ca) >= 4 && ca[2] >= '0' && ca[2] <= '9'
	case "maca", "metax":
		return ca == "maca" || ca == "c600" || strings.HasPrefix(ca, "mxc")
	default:
		return false
	}
}

func cardMatchesArch(c Card, reqArch string) (allowed bool, exactMatch bool) {
	want := strings.ToLower(strings.TrimSpace(reqArch))
	if want == "" {
		return true, false
	}
	if len(c.Arch) == 0 {
		// Hardware-neutral cards remain eligible unless excluded by backend.
		return true, false
	}
	normWant := normalizeArchToken(want)
	familyMatched := false
	for _, a := range c.Arch {
		al := strings.ToLower(strings.TrimSpace(a))
		if al == want || normalizeArchToken(al) == normWant {
			return true, true
		}
		if archFamilyContains(want, al) {
			familyMatched = true
		}
	}
	if familyMatched {
		return true, false
	}
	// Never cross-fallback across explicit architecture boundaries.
	return false, false
}

func cardMatchesWaveMode(c Card, reqWave string) bool {
	want := strings.ToLower(strings.TrimSpace(reqWave))
	if want == "" || strings.TrimSpace(c.WaveMode) == "" {
		return true
	}
	return strings.EqualFold(strings.TrimSpace(c.WaveMode), want)
}

func cardMatchesTypes(c Card, types []string) bool {
	if len(types) == 0 {
		return true
	}
	ct := strings.ToLower(strings.TrimSpace(c.CardType))
	for _, want := range types {
		if strings.EqualFold(ct, strings.TrimSpace(want)) {
			return true
		}
	}
	return false
}

// SearchWithOptions ranks KB cards with BM25, enforces strict arch/wave boundaries,
// filters out excluded backends (unless explicitly named in query), boosts preferred
// backends and exact-arch matches, and extracts query-relevant paragraphs.
func (s *Store) SearchWithOptions(query string, opts SearchOptions) []SearchHit {
	if s == nil || len(s.Cards) == 0 {
		return nil
	}
	limit := opts.Limit
	if limit <= 0 {
		limit = 5
	}
	maxRunes := opts.MaxSnippetRunes
	if maxRunes <= 0 {
		maxRunes = DefaultSnippetRunes
	}
	qtoks := tokenize(query)
	if len(qtoks) == 0 {
		return nil
	}
	qset := make(map[string]bool, len(qtoks))
	for _, qt := range qtoks {
		qset[qt] = true
	}
	n := float64(len(s.Cards))
	k1 := 1.2
	b := 0.75
	avgDL := s.avgDL
	if avgDL <= 0 {
		avgDL = 1
	}

	var hits []SearchHit
	for i, c := range s.Cards {
		// Strict arch and wave_mode isolation (never relaxed across generations).
		archAllowed, archExact := cardMatchesArch(c, opts.RequireArch)
		if !archAllowed {
			continue
		}
		if !cardMatchesWaveMode(c, opts.RequireWaveMode) {
			continue
		}
		if !cardMatchesTypes(c, opts.CardTypes) {
			continue
		}
		excluded := false
		for _, eb := range opts.ExcludeBackends {
			if archExact {
				break // A card for this exact arch stays, whatever language it is written in.
			}
			ebl := strings.ToLower(strings.TrimSpace(eb))
			if ebl != "" && !qset[ebl] && cardOwnedByBackend(c, ebl) {
				excluded = true
				break
			}
		}
		if excluded {
			continue
		}

		score := 0.0
		seen := make(map[string]bool)
		for _, qt := range qtoks {
			if seen[qt] {
				continue
			}
			seen[qt] = true
			tf := float64(s.tf[i][qt])
			if tf == 0 {
				continue
			}
			df := float64(s.df[qt])
			idf := math.Log((n-df+0.5)/(df+0.5) + 1.0)
			dl := float64(s.dl[i])
			score += idf * (tf * (k1 + 1.0)) / (tf + k1*(1.0-b+b*dl/avgDL))
		}
		if score > 0 {
			if archExact {
				score *= 1.5
			}
			for _, pb := range opts.PreferBackends {
				if cardMatchesBackend(c, pb) {
					score *= 1.35
					break
				}
			}
			hits = append(hits, hitFromCard(c, score, extractRelevantSnippet(c.Content, qtoks, maxRunes)))
		}
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].ID < hits[j].ID
	})
	if len(hits) > limit {
		hits = hits[:limit]
	}
	return hits
}

func hitFromCard(c Card, score float64, snippet string) SearchHit {
	return SearchHit{
		ID:              c.ID,
		Title:           c.Title,
		Tags:            c.Tags,
		Backend:         c.Backend,
		Arch:            c.Arch,
		WaveMode:        c.WaveMode,
		CardType:        c.CardType,
		Status:          c.Status,
		WhenNarrow:      c.WhenNarrow,
		WhenBroad:       c.WhenBroad,
		Summary:         c.Summary,
		FailureCategory: c.FailureCategory,
		Helpful:         c.Helpful,
		Harmful:         c.Harmful,
		Score:           score,
		Snippet:         snippet,
		Path:            c.Path,
	}
}

// List returns metadata for all loaded KB cards.
func (s *Store) List() []SearchHit {
	if s == nil {
		return nil
	}
	out := make([]SearchHit, 0, len(s.Cards))
	for _, c := range s.Cards {
		out = append(out, hitFromCard(c, 0, compactSnippet(c.Content, 240)))
	}
	return out
}

// FormatIndexLine renders one compact single-line index catalog entry for lazy-loading via kb_get.
func FormatIndexLine(h SearchHit) string {
	typ := firstNonEmpty(h.CardType, "doc")
	arch := "generic"
	if len(h.Arch) > 0 {
		arch = strings.Join(h.Arch, ",")
	} else if strings.TrimSpace(h.Backend) != "" {
		arch = strings.TrimSpace(h.Backend)
	}
	when := compactSnippet(firstNonEmpty(h.WhenNarrow, h.WhenBroad), 80)
	summary := compactSnippet(firstNonEmpty(h.Summary, h.Title, h.Snippet), 120)
	if when != "" {
		return fmt.Sprintf("- [%s] (%s|%s|+%d/-%d) WHEN: %s — %s", h.ID, typ, arch, h.Helpful, h.Harmful, when, summary)
	}
	return fmt.Sprintf("- [%s] (%s|%s|+%d/-%d) %s", h.ID, typ, arch, h.Helpful, h.Harmful, summary)
}

// FormatIndexCatalog renders a strictly byte-bounded single-line index catalog of hits.
func FormatIndexCatalog(hits []SearchHit, maxBytes int) string {
	if len(hits) == 0 {
		return ""
	}
	var sb strings.Builder
	for _, h := range hits {
		line := FormatIndexLine(h) + "\n"
		if maxBytes > 0 && sb.Len()+len(line) > maxBytes {
			break
		}
		sb.WriteString(line)
	}
	return strings.TrimRight(sb.String(), "\n")
}

func extractRelevantSnippet(text string, qtoks []string, maxRunes int) string {
	trimmed := strings.TrimSpace(text)
	if len([]rune(trimmed)) <= maxRunes {
		return trimmed
	}
	lines := strings.Split(trimmed, "\n")
	if len(lines) <= 1 {
		return compactSnippet(trimmed, maxRunes)
	}
	qset := make(map[string]bool, len(qtoks))
	for _, qt := range qtoks {
		qset[qt] = true
	}
	type scoredLine struct {
		idx   int
		text  string
		score int
	}
	var heading string
	var candidates []scoredLine
	for i, ln := range lines {
		lnTrim := strings.TrimSpace(ln)
		if lnTrim == "" {
			continue
		}
		if heading == "" && strings.HasPrefix(lnTrim, "#") {
			heading = lnTrim
			continue
		}
		sc := 0
		for _, tok := range tokenize(lnTrim) {
			if qset[tok] {
				sc++
			}
		}
		candidates = append(candidates, scoredLine{idx: i, text: lnTrim, score: sc})
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].score != candidates[j].score {
			return candidates[i].score > candidates[j].score
		}
		return candidates[i].idx < candidates[j].idx
	})
	chosen := make(map[int]string)
	used := 0
	if heading != "" {
		used = len([]rune(heading)) + 1
	}
	for _, c := range candidates {
		need := len([]rune(c.text)) + 1
		if used+need > maxRunes {
			continue
		}
		chosen[c.idx] = c.text
		used += need
	}
	if len(chosen) == 0 {
		return compactSnippet(trimmed, maxRunes)
	}
	var out []string
	if heading != "" {
		out = append(out, heading)
	}
	for i := range lines {
		if txt, ok := chosen[i]; ok {
			out = append(out, txt)
		}
	}
	return strings.Join(out, "\n")
}

func compactSnippet(text string, maxRunes int) string {
	s := strings.Join(strings.Fields(text), " ")
	r := []rune(s)
	if len(r) > maxRunes {
		return string(r[:maxRunes]) + "..."
	}
	return s
}
