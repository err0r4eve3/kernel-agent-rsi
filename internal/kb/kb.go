package kb

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Card represents one read-only hardware constraint or Kernel Zoo reference card.
type Card struct {
	ID              string   `json:"id"`
	Title           string   `json:"title"`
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
	Path            string   `json:"path"`
	Content         string   `json:"content"`
	rel             string   // lower-case slash path relative to the KB root it was loaded from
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
	Store           string   `json:"store"`
	WikiID          string   `json:"wiki_id"`
	ID              string   `json:"id"`
	Source          string   `json:"source"`
	SchemaVersion   string   `json:"schema_version"`
	Type            string   `json:"type"`
	CardType        string   `json:"card_type"`
	Stage           string   `json:"stage"`
	CostVeto        string   `json:"cost_veto"`
	RequiresSignals []string `json:"requires_signals"`
	BottleneckTags  []string `json:"bottleneck_tags"`
	Status          string   `json:"status"`
	Title           string   `json:"title"`
	Backend         string   `json:"backend"`
	Tags            []string `json:"tags"`
	IndexSummary    string   `json:"index_summary"`
	Summary         string   `json:"summary"`
	DerivedFrom     []string `json:"derived_from"`
	AppliesTo       *struct {
		Vendor        string   `json:"vendor"`
		Arch          []string `json:"arch"`
		PortableScope string   `json:"portable_scope"`
		WaveMode      string   `json:"wave_mode"`
		DSL           []string `json:"dsl"`
		Operators     []string `json:"operators"`
		Dtypes        []string `json:"dtypes"`
		Regimes       []string `json:"regimes"`
	} `json:"applies_to"`
	PortableScope  string `json:"portable_scope"`
	Boundary       string `json:"boundary"`
	WhenConditions *struct {
		WhenNarrow      string   `json:"when_narrow"`
		WhenBroad       string   `json:"when_broad"`
		Boundary        string   `json:"boundary"`
		CostVeto        string   `json:"cost_veto"`
		RequiresSignals []string `json:"requires_signals"`
		BottleneckTags  []string `json:"bottleneck_tags"`
	} `json:"when_conditions"`
	ACECounters *struct {
		Helpful int `json:"helpful"`
		Harmful int `json:"harmful"`
	} `json:"ace_counters"`
	Payload map[string]any `json:"payload"`
	Content string         `json:"content"`
	Prov    *struct {
		Compiler    string   `json:"compiler"`
		SourceTask  string   `json:"source_task"`
		SourceRef   string   `json:"source_ref"`
		DerivedFrom []string `json:"derived_from"`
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
		ID:              firstNonEmpty(sc.WikiID, sc.ID, base),
		Title:           firstNonEmpty(sc.Title, sc.IndexSummary, sc.Summary, sc.ID, sc.WikiID, base),
		Tags:            append([]string(nil), sc.Tags...),
		Backend:         strings.TrimSpace(sc.Backend),
		CardType:        firstNonEmpty(sc.Type, sc.CardType),
		Stage:           strings.ToLower(strings.TrimSpace(sc.Stage)),
		CostVeto:        strings.TrimSpace(sc.CostVeto),
		Boundary:        strings.TrimSpace(sc.Boundary),
		PortableScope:   strings.TrimSpace(sc.PortableScope),
		RequiresSignals: append([]string(nil), sc.RequiresSignals...),
		BottleneckTags:  append([]string(nil), sc.BottleneckTags...),
		Status:          strings.TrimSpace(sc.Status),
		Summary:         firstNonEmpty(sc.IndexSummary, sc.Summary),
		DerivedFrom:     append([]string(nil), sc.DerivedFrom...),
		SchemaVersion:   strings.TrimSpace(sc.SchemaVersion),
		Path:            path,
	}
	if sc.AppliesTo != nil {
		for _, a := range sc.AppliesTo.Arch {
			if t := strings.ToLower(strings.TrimSpace(a)); t != "" {
				c.Arch = append(c.Arch, t)
			}
		}
		c.WaveMode = strings.ToLower(strings.TrimSpace(sc.AppliesTo.WaveMode))
		c.PortableScope = firstNonEmpty(c.PortableScope, sc.AppliesTo.PortableScope)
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
		c.CostVeto = firstNonEmpty(c.CostVeto, sc.WhenConditions.CostVeto)
		c.Boundary = firstNonEmpty(c.Boundary, sc.WhenConditions.Boundary)
		c.RequiresSignals = appendUnique(c.RequiresSignals, sc.WhenConditions.RequiresSignals...)
		c.BottleneckTags = appendUnique(c.BottleneckTags, sc.WhenConditions.BottleneckTags...)
	}
	if sc.ACECounters != nil {
		c.Helpful = sc.ACECounters.Helpful
		c.Harmful = sc.ACECounters.Harmful
	}
	if sc.Prov != nil {
		c.Toolchain = strings.TrimSpace(sc.Prov.Compiler)
		c.DerivedFrom = appendUnique(c.DerivedFrom, sc.Prov.DerivedFrom...)
		if st := strings.TrimSpace(sc.Prov.SourceTask); st != "" {
			c.DerivedFrom = appendUnique(c.DerivedFrom, st)
		}
		c.SourceRefs = appendUnique(c.SourceRefs, sc.Prov.SourceRef)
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
	if c.CostVeto != "" {
		sb.WriteString("COST_VETO: " + c.CostVeto + "\n")
	}
	if c.Boundary != "" {
		sb.WriteString("BOUNDARY: " + c.Boundary + "\n")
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
				case strings.HasPrefix(line, "stage:"):
					card.Stage = strings.ToLower(strings.TrimSpace(strings.TrimPrefix(line, "stage:")))
				case strings.HasPrefix(line, "cost_veto:"):
					card.CostVeto = strings.Trim(strings.TrimSpace(strings.TrimPrefix(line, "cost_veto:")), `"'`)
				case strings.HasPrefix(line, "boundary:"):
					card.Boundary = strings.Trim(strings.TrimSpace(strings.TrimPrefix(line, "boundary:")), `"'`)
				case strings.HasPrefix(line, "portable_scope:"):
					card.PortableScope = strings.Trim(strings.TrimSpace(strings.TrimPrefix(line, "portable_scope:")), `"'`)
				case strings.HasPrefix(line, "requires_signals:"):
					card.RequiresSignals = parseListValue(strings.TrimPrefix(line, "requires_signals:"))
				case strings.HasPrefix(line, "bottleneck_tags:"):
					card.BottleneckTags = parseListValue(strings.TrimPrefix(line, "bottleneck_tags:"))
				case strings.HasPrefix(line, "type:"):
					if card.CardType == "" {
						card.CardType = strings.TrimSpace(strings.TrimPrefix(line, "type:"))
					}
				case strings.HasPrefix(line, "derived_from:"):
					card.DerivedFrom = parseListValue(strings.TrimPrefix(line, "derived_from:"))
				case strings.HasPrefix(line, "sources:"):
					card.SourceRefs = parseListValue(strings.TrimPrefix(line, "sources:"))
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

func cardMatchesArch(c Card, reqArch string) (allowed bool, exactMatch bool) {
	want := strings.ToLower(strings.TrimSpace(reqArch))
	if want == "" {
		return true, false
	}
	if len(c.Arch) == 0 {
		// Hardware-neutral cards remain eligible unless excluded by backend.
		return true, false
	}
	wantIsMaca := verify.InferBackendFromArch(want) == "maca"
	familyMatched := false
	for _, a := range c.Arch {
		if verify.SameArch(a, want) {
			return true, true
		}
		// MetaX cards apply across the XCORE generations; the exact match above ranks the right chip first.
		if verify.ArchFamilyCovers(want, a) || verify.ArchFamilyCovers(a, want) || wantIsMaca && verify.InferBackendFromArch(a) == "maca" {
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

func cardPassesSignalVeto(c Card, queryLow string, qset map[string]bool, activeSignals []string) bool {
	if len(c.RequiresSignals) == 0 {
		return true
	}
	// Only an exact full card-ID mention in the query bypasses signal veto directly.
	idLow := strings.ToLower(strings.TrimSpace(c.ID))
	if idLow != "" && strings.Contains(queryLow, idLow) {
		return true
	}
	active := make(map[string]bool, len(activeSignals))
	for _, s := range activeSignals {
		active[strings.ToLower(strings.TrimSpace(s))] = true
	}
	for _, req := range c.RequiresSignals {
		rl := strings.ToLower(strings.TrimSpace(req))
		if rl == "" {
			continue
		}
		if active[rl] || qset[rl] {
			return true
		}
		// Allow explicit domain tokens in query to unlock domain-specific cards.
		switch rl {
		case "mla_latent_kv":
			if qset["mla"] || qset["kv_lora_rank"] || qset["ckv"] || qset["kpe"] || qset["latent"] {
				return true
			}
		case "precision_fail", "high_cancellation":
			if qset["dual"] || qset["triple"] || qset["residual"] || qset["ulp"] || qset["cancellation"] {
				return true
			}
		}
	}
	return false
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

func cardTypePrior(c Card, opts SearchOptions) float64 {
	switch strings.ToLower(strings.TrimSpace(c.CardType)) {
	case "technique-card", "symptom-card":
		return 1.08
	case "anti-strategy":
		mult := 1.05
		wantBound := strings.ToUpper(strings.TrimSpace(opts.DominantBound))
		matched := false
		if wantBound != "" {
			for _, bt := range c.BottleneckTags {
				if strings.EqualFold(strings.TrimSpace(bt), wantBound) {
					matched = true
					break
				}
			}
		}
		if !matched && len(opts.ActiveSignals) > 0 {
			for _, sig := range opts.ActiveSignals {
				sl := strings.ToLower(strings.TrimSpace(sig))
				if sl == "" {
					continue
				}
				if c.FailureCategory != "" && strings.EqualFold(strings.TrimSpace(c.FailureCategory), sl) {
					matched = true
					break
				}
				for _, req := range c.RequiresSignals {
					if strings.EqualFold(strings.TrimSpace(req), sl) {
						matched = true
						break
					}
				}
				if matched {
					break
				}
			}
		}
		if matched {
			mult *= 1.12
		}
		return mult
	case "doc":
		return 0.92
	default:
		return 1.00
	}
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

	effWave := opts.RequireWaveMode
	if strings.TrimSpace(effWave) == "" && strings.TrimSpace(opts.RequireArch) != "" {
		effWave = verify.WaveModeTag(opts.RequireArch)
	}

	var hits []SearchHit
	heldOut := s.HeldOut(opts.HoldoutTask)
	for i, c := range s.Cards {
		if opts.excludes(c.ID) || heldOut(c) {
			continue
		}
		// Strict arch, wave_mode, and signal-gated cost veto isolation.
		archAllowed, archExact := cardMatchesArch(c, opts.RequireArch)
		if !archAllowed {
			continue
		}
		if !cardMatchesWaveMode(c, effWave) {
			continue
		}
		if !cardMatchesTypes(c, opts.CardTypes) {
			continue
		}
		if !cardPassesSignalVeto(c, strings.ToLower(query), qset, opts.ActiveSignals) {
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
			// EvoKernel Q1 (draft feasibility) / Q2 (refinement latency & bottleneck) stage reranking.
			switch strings.ToLower(strings.TrimSpace(opts.Stage)) {
			case "draft", "q1", "q1_draft":
				switch c.Stage {
				case "q1_draft", "draft":
					score *= 1.30
				case "q2_refine", "refine":
					score *= 0.72
				}
			case "refine", "q2", "q2_refine":
				if c.Stage == "q2_refine" || c.Stage == "refine" {
					score *= 1.15
				}
			}
			if wantBound := strings.ToUpper(strings.TrimSpace(opts.DominantBound)); wantBound != "" {
				for _, bt := range c.BottleneckTags {
					if strings.EqualFold(strings.TrimSpace(bt), wantBound) {
						score *= 1.45
						break
					}
				}
			}
			// Card-type prior and active warning relevance lift (distilled from AKA wiki_score.py).
			score *= cardTypePrior(c, opts)
			// Evidence-tier and toolchain-drift status demotion (closes ReconcileToolchainLineage -> kb.Search).
			switch strings.ToLower(strings.TrimSpace(c.Status)) {
			case "reference":
				score *= 0.85
			case "reference_only_needs_revalidation", "stale_pending_probe_reverify":
				score *= 0.80
			}
			// Bounded confidence-faded positive feedback band (CONFIDENCE_N=8, BAND=0.35, cap 1.35x)
			// paired with asymmetric online ACE negative-transfer decay.
			if c.Helpful > c.Harmful {
				total := float64(c.Helpful + c.Harmful)
				conf := math.Min(1.0, total/8.0)
				net := float64(c.Helpful-c.Harmful) / total
				score *= 1.0 + 0.35*conf*net
			} else if c.Harmful > c.Helpful {
				score *= math.Pow(0.65, float64(c.Harmful-c.Helpful))
				if c.Harmful >= 3 && c.Helpful == 0 {
					score *= 0.25
				}
			}
			if len(opts.RatchetMultipliers) > 0 {
				if mult, ok := opts.RatchetMultipliers[c.ID]; ok && mult > 0 {
					score *= mult
				} else if mult, ok := opts.RatchetMultipliers["kb:"+c.ID]; ok && mult > 0 {
					score *= mult
				}
			}
			snip := extractRelevantSnippet(c.Content, qtoks, maxRunes)
			if c.CostVeto != "" && !strings.Contains(snip, "COST_VETO:") {
				snip = "COST_VETO: " + c.CostVeto + "\n" + snip
			}
			hits = append(hits, hitFromCard(c, score, snip))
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
		Stage:           c.Stage,
		CostVeto:        c.CostVeto,
		RequiresSignals: c.RequiresSignals,
		BottleneckTags:  c.BottleneckTags,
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

// CompactHit is the token-slim tool response item for kb_search (omits internal BM25 tag arrays,
// host filesystem paths, and duplicated header text, directing full reads to kb_get(id)).
type CompactHit struct {
	ID         string   `json:"id"`
	Title      string   `json:"title"`
	Backend    string   `json:"backend,omitempty"`
	Arch       []string `json:"arch,omitempty"`
	WaveMode   string   `json:"wave_mode,omitempty"`
	CardType   string   `json:"card_type,omitempty"`
	Stage      string   `json:"stage,omitempty"`
	CostVeto   string   `json:"cost_veto,omitempty"`
	WhenNarrow string   `json:"when_narrow,omitempty"`
	Summary    string   `json:"summary,omitempty"`
	Score      float64  `json:"score"`
	Snippet    string   `json:"snippet,omitempty"`
}

// CompactSearchResponse builds the token-slim payload returned by MCP and builtin kb_search.
func CompactSearchResponse(hits []SearchHit, indexOnly bool) map[string]any {
	if indexOnly {
		return map[string]any{
			"count":         len(hits),
			"index_catalog": FormatIndexCatalog(hits, 4096),
		}
	}
	out := make([]CompactHit, 0, len(hits))
	for _, h := range hits {
		snip := stripDuplicateHeaderLines(h)
		out = append(out, CompactHit{
			ID:         h.ID,
			Title:      h.Title,
			Backend:    h.Backend,
			Arch:       h.Arch,
			WaveMode:   h.WaveMode,
			CardType:   h.CardType,
			Stage:      h.Stage,
			CostVeto:   compactSnippet(h.CostVeto, 160),
			WhenNarrow: compactSnippet(firstNonEmpty(h.WhenNarrow, h.WhenBroad), 140),
			Summary:    compactSnippet(h.Summary, 160),
			Score:      math.Round(h.Score*100) / 100,
			Snippet:    snip,
		})
	}
	return map[string]any{"hits": out}
}

func stripDuplicateHeaderLines(h SearchHit) string {
	lines := strings.Split(h.Snippet, "\n")
	kept := make([]string, 0, len(lines))
	for _, ln := range lines {
		t := strings.TrimSpace(ln)
		if t == "" {
			continue
		}
		if strings.HasPrefix(t, "# ") && strings.TrimSpace(strings.TrimPrefix(t, "# ")) == strings.TrimSpace(h.Title) {
			continue
		}
		if h.Summary != "" && t == strings.TrimSpace(h.Summary) {
			continue
		}
		if strings.HasPrefix(t, "COST_VETO:") && h.CostVeto != "" {
			continue
		}
		if strings.HasPrefix(t, "WHEN (narrow):") || strings.HasPrefix(t, "WHEN (broad):") {
			continue
		}
		kept = append(kept, ln)
	}
	return strings.TrimSpace(strings.Join(kept, "\n"))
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
	vetoSuffix := ""
	if strings.TrimSpace(h.CostVeto) != "" {
		vetoSuffix = " [VETO: " + compactSnippet(h.CostVeto, 72) + "]"
	}
	if when != "" {
		return fmt.Sprintf("- [%s] (%s|%s|+%d/-%d) WHEN: %s — %s%s", h.ID, typ, arch, h.Helpful, h.Harmful, when, summary, vetoSuffix)
	}
	return fmt.Sprintf("- [%s] (%s|%s|+%d/-%d) %s%s", h.ID, typ, arch, h.Helpful, h.Harmful, summary, vetoSuffix)
}

// FormatBoundedIndexLine renders FormatIndexLine capped to maxBytes while preserving any [VETO: ...] warning.
func FormatBoundedIndexLine(h SearchHit, maxBytes int) string {
	line := FormatIndexLine(h)
	if maxBytes <= 0 || len(line) <= maxBytes {
		return line
	}
	veto := ""
	if strings.TrimSpace(h.CostVeto) != "" {
		veto = " [VETO: " + compactSnippet(h.CostVeto, 64) + "]"
	}
	if veto != "" && maxBytes > len(veto)+16 {
		headBudget := maxBytes - len(veto) - 3
		return line[:headBudget] + "..." + veto
	}
	if maxBytes > 3 {
		return line[:maxBytes-3] + "..."
	}
	return line[:maxBytes]
}

// LoadRatchetFilter reads <rsiDir>/ratchet_pool.json and <rsiDir>/ratchet_evicted.json,
// returning evicted KB card IDs and empirical score multipliers for active items.
func LoadRatchetFilter(rsiDir string) (evicted map[string]bool, multipliers map[string]float64) {
	if strings.TrimSpace(rsiDir) == "" {
		return nil, nil
	}
	type item struct {
		ID     string `json:"id"`
		Trials int    `json:"trials"`
		Passes int    `json:"passes"`
	}
	normID := func(id string) string {
		return strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(id), "kb:"))
	}
	if b, err := os.ReadFile(store.RatchetEvictedPath(rsiDir)); err == nil {
		var ev []item
		if json.Unmarshal(b, &ev) == nil && len(ev) > 0 {
			evicted = make(map[string]bool, len(ev))
			for _, it := range ev {
				if cid := normID(it.ID); cid != "" {
					evicted[cid] = true
				}
			}
		}
	}
	if b, err := os.ReadFile(store.RatchetPoolPath(rsiDir)); err == nil {
		var pool []item
		if json.Unmarshal(b, &pool) == nil && len(pool) > 0 {
			multipliers = make(map[string]float64, len(pool))
			for _, it := range pool {
				cid := normID(it.ID)
				if cid == "" || it.Trials <= 0 {
					continue
				}
				// Empirical contribution in [-1, 1]: 2*(passes/trials) - 1.
				contrib := 2.0*(float64(it.Passes)/float64(it.Trials)) - 1.0
				if it.Trials >= 3 && contrib <= -0.5 {
					if evicted == nil {
						evicted = make(map[string]bool)
					}
					evicted[cid] = true
					continue
				}
				mult := 1.0 + 0.25*contrib
				if mult < 0.40 {
					mult = 0.40
				} else if mult > 1.30 {
					mult = 1.30
				}
				multipliers[cid] = mult
			}
		}
	}
	return evicted, multipliers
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

func (o SearchOptions) excludes(id string) bool {
	return o.ExcludeCardIDs[id] || o.ExcludeCardIDs["kb:"+id]
}

// TaskName returns the operator that a baseline file implements: its file name, or its directory when
// the file has a generic name.
func TaskName(controlPath string) string {
	base := strings.ToLower(filepath.Base(controlPath))
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	switch stem {
	case "", "baseline", "reference", "kernel", "solution", "model":
		if dir := strings.ToLower(filepath.Base(filepath.Dir(controlPath))); dir != "" && dir != "." && dir != "/" {
			return dir
		}
	}
	return stem
}

var taskWord = regexp.MustCompile(`[a-z0-9]+`)

// UsableTaskName reports whether task is long enough to recognize the cards about it.
func UsableTaskName(task string) bool {
	return len(strings.Join(taskWord.FindAllString(strings.ToLower(task), -1), "")) >= 3
}

// AboutTask returns a check for cards that hold hints for the operator task: they name it, or campaigns
// on it taught them. Hyphens, underscores, and spaces are the same. Without a usable name no card matches.
func AboutTask(task string) func(Card) bool {
	if !UsableTaskName(task) {
		return func(Card) bool { return false }
	}
	name := strings.Join(taskWord.FindAllString(strings.ToLower(task), -1), `[-_\s]+`)
	named := regexp.MustCompile(`(^|[^a-z0-9_])` + name + `($|[^a-z0-9_])`)
	return func(c Card) bool {
		text := slices.Concat([]string{c.ID, c.Title, c.Summary, c.WhenNarrow, c.WhenBroad, c.Content}, c.Tags, c.DerivedFrom)
		return named.MatchString(strings.ToLower(strings.Join(text, "\n\x00\n")))
	}
}

// cardRefKey maps a source reference to the index of the card it names; ok is false when it names no KB card
// (hardware profiles, docs, papers). Only paths inside a kb/ tree and bare card IDs count.
func (s *Store) cardRefKey(ref string) (int, bool) {
	ref = strings.ToLower(strings.TrimSpace(filepath.ToSlash(ref)))
	if ref == "" {
		return 0, false
	}
	if idx, ok := s.byID[ref]; ok {
		return idx, true
	}
	if !strings.HasPrefix(ref, "kb/") && !strings.Contains(ref, "/kb/") {
		return 0, false
	}
	rel := ref[strings.LastIndex(ref, "kb/")+len("kb/"):]
	for i, c := range s.Cards {
		if c.rel == rel {
			return i, true
		}
	}
	return 0, false
}

// HeldOut returns a check for the cards kb_holdout_same_task hides: the cards about task (AboutTask) and,
// transitively, every card written from one of them (SourceRefs). A card rewritten from a held-out card
// carries the same answer under a different name.
func (s *Store) HeldOut(task string) func(Card) bool {
	direct := AboutTask(task)
	if s == nil || !UsableTaskName(task) {
		return direct
	}
	held := make([]bool, len(s.Cards))
	for i, c := range s.Cards {
		held[i] = direct(c)
	}
	for changed := true; changed; {
		changed = false
		for i, c := range s.Cards {
			if held[i] {
				continue
			}
			for _, ref := range c.SourceRefs {
				if j, ok := s.cardRefKey(ref); ok && held[j] {
					held[i], changed = true, true
					break
				}
			}
		}
	}
	return func(c Card) bool {
		if idx, ok := s.byID[strings.ToLower(strings.TrimSpace(c.ID))]; ok && s.Cards[idx].Path == c.Path {
			return held[idx]
		}
		return direct(c)
	}
}

// SameTaskCards returns the IDs of the cards about the operator task, including cards written from them.
// A score reached with their help says less about the search.
func (s *Store) SameTaskCards(task string) []string {
	if s == nil {
		return nil
	}
	about := s.HeldOut(task)
	var out []string
	for _, c := range s.Cards {
		if about(c) {
			out = append(out, c.ID)
		}
	}
	return out
}

// SelectLayeredEcosystemCards selects up to four orthogonal cards across hardware ceilings,
// language/compiler lowering, operator-library/PR levers, and bottleneck methodology while
// enforcing strict arch/wave isolation and ratchet exclusions.
func (s *Store) SelectLayeredEcosystemCards(arch, controlPath, sourceText string, opts SearchOptions) []SearchHit {
	if s == nil || len(s.Cards) == 0 {
		return nil
	}
	backend := verify.InferBackendFromArch(arch)
	ext := strings.ToLower(filepath.Ext(controlPath))
	srcLow := strings.ToLower(sourceText)
	nameLow := strings.ToLower(filepath.Base(controlPath))
	if opts.RequireArch == "" {
		opts.RequireArch = arch
	}
	if opts.RequireWaveMode == "" && arch != "" {
		opts.RequireWaveMode = verify.WaveModeTag(arch)
	}
	var out []SearchHit
	seen := make(map[string]bool)
	heldOut := s.HeldOut(opts.HoldoutTask)
	pickID := func(id string) bool {
		if id == "" || seen[id] || opts.excludes(id) {
			return false
		}
		card, ok := s.Get(id)
		if !ok || heldOut(card) || !cardMatchesStrictScope(card, opts) {
			return false
		}
		seen[card.ID] = true
		out = append(out, SearchHit{
			ID: card.ID, Title: card.Title, Tags: card.Tags, Backend: card.Backend,
			Arch: card.Arch, PortableScope: card.PortableScope, WaveMode: card.WaveMode,
			CardType: card.CardType, Stage: card.Stage, CostVeto: card.CostVeto,
			Boundary: card.Boundary, RequiresSignals: card.RequiresSignals,
			BottleneckTags: card.BottleneckTags, Status: card.Status,
			WhenNarrow: card.WhenNarrow, WhenBroad: card.WhenBroad,
			Summary: card.Summary, FailureCategory: card.FailureCategory,
			Helpful: card.Helpful, Harmful: card.Harmful, Path: card.Path,
			Snippet: card.Summary,
		})
		return true
	}

	// Slot 1: Hardware single-source-of-truth cliff card.
	isNativeCpp := ext == ".cu" || ext == ".hip" || ext == ".maca" || ext == ".cpp" ||
		strings.Contains(srcLow, "__global__") || strings.Contains(srcLow, "__builtin_mxc_")
	if backend == "maca" {
		pickID("karsi::maca.c600.xcore1500.subsystem-cliffs")
	} else if backend == "rocm" && !isNativeCpp && (verify.SameArch("gfx1100", arch) || strings.Contains(strings.ToLower(arch), "rdna3")) {
		pickID("triton-rocm-rdna3-tuning")
	}
	// Slot 2: Language / lowering card.
	isTileLang := strings.Contains(srcLow, "tilelang") || strings.Contains(srcLow, "@t.prim_func") || strings.Contains(nameLow, "tilelang")
	switch {
	case backend == "maca" && isNativeCpp:
		if !pickID("karsi::maca.xcore.mxcc.doublebuf-spill-and-gvmcnt-trap") {
			pickID("karsi::maca.c600.tilelang-and-cpp-lowering")
		}
	case backend == "maca" && isTileLang:
		pickID("karsi::maca.c600.tilelang-and-cpp-lowering")
	case backend == "maca" && ext == ".py":
		if !pickID("karsi::maca.c600.tilelang-and-cpp-lowering") {
			pickID("karsi::generic.triton.high-leverage-structural-laws")
		}
	case ext == ".py":
		pickID("karsi::generic.triton.high-leverage-structural-laws")
	}
	// Slot 3: Operator-library / PR levers card (prefer MoE Resident-A when source/name targets MoE).
	if backend == "maca" {
		if strings.Contains(nameLow, "moe") || strings.Contains(nameLow, "grouped") || strings.Contains(srcLow, "moe") {
			if !pickID("karsi::maca.xcore.softfp8.moe-resident-a-and-tailsplit") {
				pickID("karsi::maca.c600.mcflashinfer-and-pr-levers")
			}
		} else {
			pickID("karsi::maca.c600.mcflashinfer-and-pr-levers")
		}
	}
	// Slot 4: Method / operator-specific BM25 hit filling remaining slot up to 4.
	stem := TaskName(controlPath)
	query := strings.ReplaceAll(strings.ReplaceAll(stem, "_", " "), "-", " ")
	if strings.Contains(srcLow, "sparse_indices") || strings.Contains(query, "dsa") || strings.Contains(query, "sparse") {
		query += " dsa sparse attention topk split kv"
	} else if strings.Contains(srcLow, "g_diff") || strings.Contains(query, "delta") {
		query += " chunk delta linear attention"
	} else if strings.Contains(srcLow, "mla") || strings.Contains(query, "mla") {
		query += " mla split kv"
	} else if strings.Contains(srcLow, "moe") || strings.Contains(query, "moe") || strings.Contains(query, "grouped") {
		query += " moe grouped gemm"
	}
	if strings.TrimSpace(query) == "" {
		query = arch + " optimization"
	}
	sopts := opts
	sopts.Limit = 4
	for _, h := range s.SearchWithOptions(query, sopts) {
		if seen[h.ID] {
			continue
		}
		seen[h.ID] = true
		out = append(out, h)
		if len(out) >= 4 {
			break
		}
	}
	return out
}

func cardMatchesStrictScope(card Card, opts SearchOptions) bool {
	if opts.RequireArch == "" {
		return true
	}
	if len(card.Arch) == 0 {
		cb := strings.ToLower(strings.TrimSpace(card.Backend))
		for _, eb := range opts.ExcludeBackends {
			if strings.EqualFold(strings.TrimSpace(eb), cb) {
				return false
			}
		}
		return card.PortableScope == "generic" || card.PortableScope == "dsl_portable" || cb == "generic" || cb == "triton"
	}
	for _, a := range card.Arch {
		al := strings.ToLower(strings.TrimSpace(a))
		if al == "generic" || al == "any" || verify.SameArch(al, opts.RequireArch) {
			return true
		}
	}
	return false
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
