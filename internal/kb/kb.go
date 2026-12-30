package kb

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
)

// Card represents one read-only hardware constraint or Kernel Zoo reference card.
type Card struct {
	ID              string   `json:"id"`
	Title           string   `json:"title,omitempty"`
	Tags            []string `json:"tags,omitempty"`
	Backend         string   `json:"backend,omitempty"`
	Arch            []string `json:"arch,omitempty"`
	PortableScope   string   `json:"portable_scope,omitempty"`
	WaveMode        string   `json:"wave_mode,omitempty"`
	CardType        string   `json:"card_type,omitempty"` // technique-card | anti-strategy | symptom-card | doc
	Stage           string   `json:"stage,omitempty"`     // q1_draft | q2_refine
	CostVeto        string   `json:"cost_veto,omitempty"` // explicit compute/register/accuracy trade-off veto
	Boundary        string   `json:"boundary,omitempty"`
	RequiresSignals []string `json:"requires_signals,omitempty"`
	BottleneckTags  []string `json:"bottleneck_tags,omitempty"`
	Status          string   `json:"status,omitempty"`
	WhenNarrow      string   `json:"when_narrow,omitempty"`
	WhenBroad       string   `json:"when_broad,omitempty"`
	Summary         string   `json:"summary,omitempty"`
	FailureCategory string   `json:"failure_category,omitempty"`
	Toolchain       string   `json:"toolchain,omitempty"`
	Helpful         int      `json:"helpful,omitempty"`
	Harmful         int      `json:"harmful,omitempty"`
	DerivedFrom     []string `json:"derived_from,omitempty"` // operators whose campaigns taught this card
	SourceRefs      []string `json:"source_refs,omitempty"`  // files this card was written from (provenance.source_ref, frontmatter sources)
	SchemaVersion   string   `json:"schema_version,omitempty"`
	Path            string   `json:"path,omitempty"`
	Content         string   `json:"content"`
	rel             string   // lower-case slash path relative to the KB root it was loaded from
}

// ForAgent is the card as kb_get returns it: without the fields that serve search and bookkeeping, and without
// a field whose text the content already has.
func (c Card) ForAgent() Card {
	c.Tags, c.BottleneckTags, c.SourceRefs, c.DerivedFrom = nil, nil, nil, nil
	c.Path, c.SchemaVersion, c.PortableScope = "", "", ""
	content := wordsOnly(c.Content)
	for _, f := range []*string{&c.Summary, &c.WhenNarrow, &c.WhenBroad, &c.CostVeto, &c.Boundary, &c.FailureCategory, &c.Title} {
		if strings.Contains(content, wordsOnly(*f)) {
			*f = ""
		}
	}
	if c.Summary == c.Title {
		c.Summary = ""
	}
	return c
}

// wordsOnly keeps letters and digits, so that line breaks, quotes and markup do not hide a repeated text.
func wordsOnly(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return unicode.ToLower(r)
		}
		return -1
	}, s)
}

func relKey(root, p string) string {
	r, err := filepath.Rel(root, p)
	if err != nil {
		r = filepath.Base(p)
	}
	return strings.ToLower(filepath.ToSlash(r))
}

// SearchHit returns a ranked KB card with compact snippet or single-line index metadata.
type SearchHit struct {
	ID              string   `json:"id"`
	Title           string   `json:"title"`
	Tags            []string `json:"tags,omitempty"`
	Backend         string   `json:"backend,omitempty"`
	Arch            []string `json:"arch,omitempty"`
	PortableScope   string   `json:"portable_scope,omitempty"`
	WaveMode        string   `json:"wave_mode,omitempty"`
	CardType        string   `json:"card_type,omitempty"`
	Stage           string   `json:"stage,omitempty"`
	CostVeto        string   `json:"cost_veto,omitempty"`
	Boundary        string   `json:"boundary,omitempty"`
	RequiresSignals []string `json:"requires_signals,omitempty"`
	BottleneckTags  []string `json:"bottleneck_tags,omitempty"`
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

// SearchOptions controls BM25 ranking, strict arch/wave/signal global veto rules, Q1/Q2 stage ranking, and snippet size.
type SearchOptions struct {
	Limit              int
	MaxSnippetRunes    int
	ExcludeBackends    []string
	PreferBackends     []string
	RequireArch        string             // strict arch boundary (e.g. "gfx1100", "maca", "sm_90")
	RequireWaveMode    string             // optional "wave32" | "wave64" | "warp128" (auto-inferred from RequireArch when omitted)
	CardTypes          []string           // optional filter e.g. ["technique-card", "anti-strategy"]
	Stage              string             // optional "draft" (Q1 feasibility) | "refine" (Q2 latency/bottleneck)
	ActiveSignals      []string           // unlocked physical signals (e.g. "precision_fail", "high_cancellation", "register_spill")
	DominantBound      string             // optional UnifiedBottleneckSignature tag (e.g. "REGISTER_OR_SRAM_SPILL")
	ExcludeCardIDs     map[string]bool    // card IDs evicted by online ratchet_evicted.json / ratchet_pool.json
	HoldoutTask        string             // hide the cards about this operator (kb_holdout_same_task)
	RatchetMultipliers map[string]float64 // empirical score multipliers loaded from ratchet_pool.json
}

const (
	DefaultSnippetRunes       = 1600
	CompactSearchSnippetRunes = 360
)

// Store is an immutable, pure-Go BM25 index over one or more read-only KB directories.
type Store struct {
	Cards []Card
	byID  map[string]int
	df    map[string]int
	tf    []map[string]int
	dl    []int
	avgDL float64
}

// nonCardDocs are Markdown files that sit next to cards but describe the KB itself.
var nonCardDocs = map[string]bool{"notice": true, "readme": true, "license": true, "changelog": true, "contributing": true}

// IsCardFile reports whether a directory entry is a KB card file. The loader and `lint kb` both use it,
// so the cards an agent can retrieve are exactly the cards CI lints.
func IsCardFile(d fs.DirEntry) bool {
	if d == nil || d.IsDir() || d.Type()&fs.ModeSymlink != 0 {
		return false
	}
	name := strings.ToLower(d.Name())
	if strings.HasPrefix(name, ".") || name == "index.json" {
		return false
	}
	ext := filepath.Ext(name)
	switch ext {
	case ".json":
		return true
	case ".md":
		return !nonCardDocs[strings.TrimSuffix(name, ext)]
	}
	return false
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
			if !IsCardFile(d) {
				return nil
			}
			ext := filepath.Ext(strings.ToLower(d.Name()))
			raw, rerr := os.ReadFile(p)
			if rerr != nil {
				return rerr
			}
			if ext == ".json" {
				if c, ok := parseJSONCard(p, raw); ok {
					c.rel = relKey(dir, p)
					cards = append(cards, c)
					return nil
				}
				// Skip non-card JSON metadata files rather than indexing raw braces.
				return nil
			}
			c := parseMarkdownCard(p, string(raw))
			c.rel = relKey(dir, p)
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
		for _, tok := range toks {
			freq[tok]++
			if freq[tok] == 1 {
				s.df[tok]++
			}
		}
		s.tf[i] = freq
	}
	if len(cards) > 0 {
		s.avgDL = float64(totalLen) / float64(len(cards))
	}
	return s, nil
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
