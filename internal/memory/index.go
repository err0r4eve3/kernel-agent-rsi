package memory

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"unicode"
)

type searchIndex interface {
	Backend() string
	Upsert(layer, id, title, text string, sources []string) error
	Search(query string, limit int) ([]RecallHit, error)
	Close() error
}

// bm25Index is a zero-CGO, zero-dependency rebuildable inverted index stored as JSON.
// It supports both ASCII identifiers and CJK bigrams cleanly.
type bm25Index struct {
	mu   sync.RWMutex
	path string
	docs map[string]bm25Doc
}

type bm25Doc struct {
	Layer   string         `json:"layer"`
	ID      string         `json:"id"`
	Title   string         `json:"title"`
	Text    string         `json:"text"`
	Sources []string       `json:"sources,omitempty"`
	Terms   map[string]int `json:"terms"`
	Length  int            `json:"length"`
}

func openSearchIndex(cacheDir string) (searchIndex, error) {
	return openBM25Index(filepath.Join(cacheDir, "bm25-index.json"))
}

func openBM25Index(path string) (*bm25Index, error) {
	idx := &bm25Index{
		path: path,
		docs: make(map[string]bm25Doc),
	}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &idx.docs)
	}
	return idx, nil
}

func (b *bm25Index) Backend() string { return "bm25-pure-go" }

func (b *bm25Index) Close() error { return nil }

func (b *bm25Index) persistLocked() error {
	data, err := json.Marshal(b.docs)
	if err != nil {
		return err
	}
	return atomicWriteFile(b.path, data, 0o644)
}

func (b *bm25Index) Upsert(layer, id, title, text string, sources []string) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	// Cross-process flock + reload prevents concurrent MCP/CLI writers from
	// clobbering each other's inverted index entries.
	if err := os.MkdirAll(filepath.Dir(b.path), 0o755); err != nil {
		return err
	}
	lockFile, err := os.OpenFile(b.path+".lock", os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer lockFile.Close()
	if err := syscall.Flock(int(lockFile.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer func() { _ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN) }()

	if raw, err := os.ReadFile(b.path); err == nil {
		var disk map[string]bm25Doc
		if json.Unmarshal(raw, &disk) == nil && disk != nil {
			b.docs = disk
		}
	}

	toks := tokenize(title + " " + text)
	tf := make(map[string]int, len(toks))
	for _, t := range toks {
		tf[t]++
	}
	key := layer + ":" + id
	b.docs[key] = bm25Doc{
		Layer:   layer,
		ID:      id,
		Title:   title,
		Text:    text,
		Sources: sources,
		Terms:   tf,
		Length:  len(toks),
	}
	return b.persistLocked()
}

func (b *bm25Index) Search(query string, limit int) ([]RecallHit, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if len(b.docs) == 0 {
		return nil, nil
	}
	qtoks := tokenize(query)
	if len(qtoks) == 0 {
		return nil, nil
	}

	nDocs := float64(len(b.docs))
	avgLen := 0.0
	df := make(map[string]int, len(qtoks))
	for _, doc := range b.docs {
		avgLen += float64(doc.Length)
		for _, qt := range qtoks {
			if doc.Terms[qt] > 0 {
				df[qt]++
			}
		}
	}
	avgLen /= nDocs
	if avgLen <= 0 {
		avgLen = 1.0
	}

	const k1 = 1.5
	const bParam = 0.75
	uniqQ := uniqueStrings(qtoks)

	var hits []RecallHit
	for _, doc := range b.docs {
		score := 0.0
		for _, qt := range uniqQ {
			freq := float64(doc.Terms[qt])
			if freq <= 0 {
				continue
			}
			docFreq := float64(df[qt])
			idf := math.Log((nDocs-docFreq+0.5)/(docFreq+0.5) + 1.0)
			denom := freq + k1*(1.0-bParam+bParam*(float64(doc.Length)/avgLen))
			score += idf * (freq * (k1 + 1.0)) / denom
		}
		if score > 0 {
			hits = append(hits, RecallHit{
				Layer:   doc.Layer,
				ID:      doc.ID,
				Title:   doc.Title,
				Score:   score,
				Snippet: buildSnippet(doc.Text, uniqQ, 200),
				Sources: doc.Sources,
			})
		}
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
	return hits, nil
}

func tokenize(s string) []string {
	var out []string
	var buf strings.Builder
	var cjk []rune

	flushWord := func() {
		if buf.Len() > 0 {
			out = append(out, buf.String())
			buf.Reset()
		}
	}
	flushCJK := func() {
		if len(cjk) == 1 {
			out = append(out, string(cjk[0]))
		} else if len(cjk) > 1 {
			for i := 0; i < len(cjk); i++ {
				out = append(out, string(cjk[i]))
				if i+1 < len(cjk) {
					out = append(out, string(cjk[i:i+2]))
				}
			}
		}
		cjk = cjk[:0]
	}

	for _, r := range strings.ToLower(s) {
		switch {
		case unicode.Is(unicode.Han, r):
			flushWord()
			cjk = append(cjk, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-':
			flushCJK()
			buf.WriteRune(r)
		default:
			flushWord()
			flushCJK()
		}
	}
	flushWord()
	flushCJK()
	return out
}

func uniqueStrings(in []string) []string {
	seen := make(map[string]struct{}, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		if _, ok := seen[s]; ok {
			continue
		}
		seen[s] = struct{}{}
		out = append(out, s)
	}
	return out
}

func buildSnippet(text string, qtoks []string, maxRunes int) string {
	flat := strings.Join(strings.Fields(text), " ")
	if len([]rune(flat)) <= maxRunes {
		return flat
	}
	lower := strings.ToLower(flat)
	pos := 0
	for _, q := range qtoks {
		if idx := strings.Index(lower, q); idx >= 0 {
			pos = len([]rune(flat[:idx]))
			break
		}
	}
	runes := []rune(flat)
	start := pos - 40
	if start < 0 {
		start = 0
	}
	end := start + maxRunes
	if end > len(runes) {
		end = len(runes)
	}
	return string(runes[start:end])
}
