package kb

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
)

// Card represents one read-only hardware constraint or Kernel Zoo reference card.
type Card struct {
	ID      string   `json:"id"`
	Title   string   `json:"title"`
	Tags    []string `json:"tags,omitempty"`
	Backend string   `json:"backend,omitempty"`
	Path    string   `json:"path"`
	Content string   `json:"content"`
}

// SearchHit returns a ranked KB card with compact snippet for low-entropy prompt injection.
type SearchHit struct {
	ID      string   `json:"id"`
	Title   string   `json:"title"`
	Tags    []string `json:"tags,omitempty"`
	Backend string   `json:"backend,omitempty"`
	Score   float64  `json:"score"`
	Snippet string   `json:"snippet"`
	Path    string   `json:"path"`
}

// Store is an immutable, pure-Go BM25 index over one or more read-only KB directories.
type Store struct {
	Cards []Card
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

// Load reads every .md and .json card from dirs recursively and builds a BM25 index.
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
			ext := strings.ToLower(filepath.Ext(d.Name()))
			if ext != ".md" && ext != ".json" {
				return nil
			}
			raw, rerr := os.ReadFile(p)
			if rerr != nil {
				return rerr
			}
			if ext == ".json" {
				var c Card
				if jerr := json.Unmarshal(raw, &c); jerr == nil && c.Content != "" {
					if c.ID == "" {
						c.ID = strings.TrimSuffix(d.Name(), ext)
					}
					if c.Title == "" {
						c.Title = c.ID
					}
					c.Path = p
					cards = append(cards, c)
					return nil
				}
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
		df:    make(map[string]int),
		tf:    make([]map[string]int, len(cards)),
		dl:    make([]int, len(cards)),
	}
	totalLen := 0
	for i, c := range cards {
		text := c.Title + " " + strings.Join(c.Tags, " ") + " " + c.Backend + " " + c.Content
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
					raw := strings.Trim(strings.TrimSpace(strings.TrimPrefix(line, "tags:")), "[]")
					for _, t := range strings.Split(raw, ",") {
						t = strings.TrimSpace(t)
						if t != "" {
							card.Tags = append(card.Tags, t)
						}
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

// SearchOptions controls BM25 ranking, backend filtering, and snippet extraction.
type SearchOptions struct {
	Limit           int
	MaxSnippetRunes int
	ExcludeBackends []string
	PreferBackends  []string
}

const DefaultSnippetRunes = 1600

// Search ranks KB cards with BM25 (k1=1.2, b=0.75) and returns up to limit hits.
func (s *Store) Search(query string, limit int) []SearchHit {
	return s.SearchWithOptions(query, SearchOptions{Limit: limit, MaxSnippetRunes: DefaultSnippetRunes})
}

func cardMatchesBackend(c Card, backend string) bool {
	b := strings.ToLower(strings.TrimSpace(backend))
	if b == "" {
		return false
	}
	cb := strings.ToLower(strings.TrimSpace(c.Backend))
	id := strings.ToLower(strings.TrimSpace(c.ID))
	return cb == b || strings.HasPrefix(id, b+"-") || strings.HasPrefix(id, b+"_")
}

// SearchWithOptions ranks KB cards with BM25, filters out excluded backends (unless explicitly
// named in the query), boosts preferred backends, and extracts query-relevant paragraphs.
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
		excluded := false
		for _, eb := range opts.ExcludeBackends {
			ebl := strings.ToLower(strings.TrimSpace(eb))
			if ebl != "" && !qset[ebl] && cardMatchesBackend(c, ebl) {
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
			for _, pb := range opts.PreferBackends {
				if cardMatchesBackend(c, pb) {
					score *= 1.35
					break
				}
			}
			hits = append(hits, SearchHit{
				ID:      c.ID,
				Title:   c.Title,
				Tags:    c.Tags,
				Backend: c.Backend,
				Score:   score,
				Snippet: extractRelevantSnippet(c.Content, qtoks, maxRunes),
				Path:    c.Path,
			})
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

// List returns metadata for all loaded KB cards.
func (s *Store) List() []SearchHit {
	if s == nil {
		return nil
	}
	out := make([]SearchHit, 0, len(s.Cards))
	for _, c := range s.Cards {
		out = append(out, SearchHit{
			ID:      c.ID,
			Title:   c.Title,
			Tags:    c.Tags,
			Backend: c.Backend,
			Snippet: compactSnippet(c.Content, 240),
			Path:    c.Path,
		})
	}
	return out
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
	for i, ln := range lines {
		if txt, ok := chosen[i]; ok {
			out = append(out, txt)
			_ = ln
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
