package memory

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

type searchIndex interface {
	Backend() string
	Upsert(layer, id, title, text string, sources []string) error
	Delete(layer, id string) error
	Keys(layer string) []string
	Search(query string, limit int) ([]RecallHit, error)
	Close() error
}

// bm25Index is a zero-CGO, zero-dependency rebuildable inverted index stored as JSON.
// It supports both ASCII identifiers and CJK bigrams cleanly.
type bm25Index struct {
	mu   sync.Mutex
	path string
	docs map[string]bm25Doc
	seen os.FileInfo // the index file that docs came from; nil before the first read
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
	idx.reloadLocked()
	return idx, nil
}

// reloadLocked reads the index file again when another process replaced it. Campaign workers write episodes
// while the agent's MCP server is open, and recall must find them.
func (b *bm25Index) reloadLocked() {
	fi, err := os.Stat(b.path)
	if err != nil || b.seen != nil && os.SameFile(b.seen, fi) && b.seen.ModTime().Equal(fi.ModTime()) && b.seen.Size() == fi.Size() {
		return
	}
	raw, err := os.ReadFile(b.path)
	if err != nil {
		return
	}
	var disk map[string]bm25Doc
	if json.Unmarshal(raw, &disk) == nil && disk != nil {
		b.docs, b.seen = disk, fi
	}
}

// lockAndReload takes the cross-process write lock and the entries of other writers, so that no writer
// drops the entries of another.
func (b *bm25Index) lockAndReload() (func(), error) {
	if err := os.MkdirAll(filepath.Dir(b.path), 0o755); err != nil {
		return nil, err
	}
	unlock, err := proc.LockFile(context.Background(), b.path+".lock")
	if err != nil {
		return nil, err
	}
	b.reloadLocked()
	return unlock, nil
}

func (b *bm25Index) Backend() string { return "bm25-pure-go" }

func (b *bm25Index) Close() error { return nil }

func (b *bm25Index) persistLocked() error {
	data, err := json.Marshal(b.docs)
	if err != nil {
		return err
	}
	if err := proc.WriteFileAtomic(b.path, data, 0o644); err != nil {
		return err
	}
	b.seen, _ = os.Stat(b.path)
	return nil
}

// Document is a text that RankDocuments searches. It stays outside the memory store.
type Document struct {
	Layer, ID, Title, Text string
}

func newBM25Doc(layer, id, title, text string, sources []string) bm25Doc {
	toks := tokenize(title + " " + text)
	tf := make(map[string]int, len(toks))
	for _, t := range toks {
		tf[t]++
	}
	return bm25Doc{Layer: layer, ID: id, Title: title, Text: text, Sources: sources, Terms: tf, Length: len(toks)}
}

// RankDocuments searches docs with the rules of memory recall, best first.
func RankDocuments(query string, docs []Document, limit int) []RecallHit {
	idx := &bm25Index{docs: make(map[string]bm25Doc, len(docs))}
	for _, d := range docs {
		idx.docs[d.Layer+":"+d.ID] = newBM25Doc(d.Layer, d.ID, d.Title, d.Text, nil)
	}
	return idx.searchLocked(query, limit)
}

func (b *bm25Index) Upsert(layer, id, title, text string, sources []string) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	unlock, err := b.lockAndReload()
	if err != nil {
		return err
	}
	defer unlock()

	b.docs[layer+":"+id] = newBM25Doc(layer, id, title, text, sources)
	return b.persistLocked()
}

func (b *bm25Index) Delete(layer, id string) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	unlock, err := b.lockAndReload()
	if err != nil {
		return err
	}
	defer unlock()

	key := layer + ":" + id
	if _, ok := b.docs[key]; !ok {
		return nil
	}
	delete(b.docs, key)
	return b.persistLocked()
}

func (b *bm25Index) Keys(layer string) []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.reloadLocked()
	prefix := layer + ":"
	var out []string
	for k, doc := range b.docs {
		if strings.HasPrefix(k, prefix) {
			out = append(out, doc.ID)
		}
	}
	sort.Strings(out)
	return out
}

// cjkStop holds particles and question words (的 什么 怎么 我们). They carry
// no topic, so looseQueryUnits splits long runs (4+ runes) at them and drops them.
const cjkStop = "的了吗呢吧啊么什怎哪这那我你他它们"

type queryUnit struct {
	text  string
	isCJK bool
}

func exactQueryUnits(q string) []queryUnit {
	var out []queryUnit
	seen := make(map[string]struct{})
	add := func(text string, isCJK bool) {
		if text == "" {
			return
		}
		k := "a:" + text
		if isCJK {
			k = "c:" + text
		}
		if _, ok := seen[k]; ok {
			return
		}
		seen[k] = struct{}{}
		out = append(out, queryUnit{text: text, isCJK: isCJK})
	}

	var buf strings.Builder
	var cjk []rune
	flushWord := func() {
		if buf.Len() > 0 {
			add(buf.String(), false)
			buf.Reset()
		}
	}
	flushCJK := func() {
		if len(cjk) > 0 {
			add(string(cjk), true)
			cjk = cjk[:0]
		}
	}
	for _, r := range strings.ToLower(q) {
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

func looseQueryUnits(exact []queryUnit) []queryUnit {
	var out []queryUnit
	seen := make(map[string]struct{})
	add := func(u queryUnit) {
		k := "a:" + u.text
		if u.isCJK {
			k = "c:" + u.text
		}
		if u.text == "" {
			return
		}
		if _, ok := seen[k]; ok {
			return
		}
		seen[k] = struct{}{}
		out = append(out, u)
	}
	addPiece := func(p []rune) {
		switch {
		case len(p) < 2:
		case len(p) <= 3:
			add(queryUnit{text: string(p), isCJK: true})
		default:
			for i := 0; i+1 < len(p); i++ {
				add(queryUnit{text: string(p[i : i+2]), isCJK: true})
			}
		}
	}
	for _, u := range exact {
		if !u.isCJK {
			add(u)
			continue
		}
		rs := []rune(u.text)
		if len(rs) <= 3 {
			add(u)
			continue
		}
		var piece []rune
		for _, r := range rs {
			if strings.ContainsRune(cjkStop, r) {
				addPiece(piece)
				piece = nil
			} else {
				piece = append(piece, r)
			}
		}
		addPiece(piece)
	}
	return out
}

func looseScoreTokens(units []queryUnit) []string {
	var toks []string
	for _, u := range units {
		if !u.isCJK {
			toks = append(toks, u.text)
			continue
		}
		rs := []rune(u.text)
		if len(rs) <= 2 {
			toks = append(toks, u.text)
			continue
		}
		for i := 0; i+1 < len(rs); i++ {
			toks = append(toks, string(rs[i:i+2]))
		}
	}
	return uniqueStrings(toks)
}

func unitTexts(units []queryUnit) []string {
	out := make([]string, 0, len(units))
	for _, u := range units {
		out = append(out, u.text)
	}
	return out
}

func docMatchesUnit(doc bm25Doc, lowerFull string, u queryUnit) bool {
	if !u.isCJK {
		return doc.Terms[u.text] > 0
	}
	return strings.Contains(lowerFull, u.text)
}

func (b *bm25Index) scoreTier(units []queryUnit, requireAll bool, scoreToks, snippetToks []string, avgLen float64, df map[string]int, limit int) []RecallHit {
	if len(units) == 0 || len(scoreToks) == 0 {
		return nil
	}
	nDocs := float64(len(b.docs))
	const k1 = 1.5
	const bParam = 0.75

	var hits []RecallHit
	for _, doc := range b.docs {
		lowerFull := strings.ToLower(doc.Title + " " + doc.Text)
		matched := requireAll
		for _, u := range units {
			ok := docMatchesUnit(doc, lowerFull, u)
			if requireAll && !ok {
				matched = false
				break
			}
			if !requireAll && ok {
				matched = true
				break
			}
		}
		if !matched {
			continue
		}
		score := 0.0
		for _, qt := range scoreToks {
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
				Snippet: buildSnippet(doc.Text, snippetToks, 200),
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
	return hits
}

func topUpHits(base, extra []RecallHit, limit int) []RecallHit {
	seen := make(map[string]struct{}, len(base))
	for _, h := range base {
		seen[h.Layer+":"+h.ID] = struct{}{}
	}
	for _, h := range extra {
		if len(base) >= limit {
			break
		}
		k := h.Layer + ":" + h.ID
		if _, ok := seen[k]; ok {
			continue
		}
		seen[k] = struct{}{}
		base = append(base, h)
	}
	return base
}

func (b *bm25Index) Search(query string, limit int) ([]RecallHit, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.reloadLocked()
	return b.searchLocked(query, limit), nil
}

func (b *bm25Index) searchLocked(query string, limit int) []RecallHit {
	if len(b.docs) == 0 || limit <= 0 {
		return nil
	}
	exact := exactQueryUnits(query)
	if len(exact) == 0 {
		return nil
	}
	exactToks := uniqueStrings(tokenize(query))
	loose := looseQueryUnits(exact)
	looseToks := looseScoreTokens(loose)
	allToks := uniqueStrings(append(append([]string(nil), exactToks...), looseToks...))

	nDocs := float64(len(b.docs))
	avgLen := 0.0
	df := make(map[string]int, len(allToks))
	for _, doc := range b.docs {
		avgLen += float64(doc.Length)
		for _, qt := range allToks {
			if doc.Terms[qt] > 0 {
				df[qt]++
			}
		}
	}
	avgLen /= nDocs
	if avgLen <= 0 {
		avgLen = 1.0
	}

	// Tier 1: exact query units ANDed.
	hits := b.scoreTier(exact, true, exactToks, unitTexts(exact), avgLen, df, limit)
	if len(hits) > 0 {
		return hits
	}

	// Tier 2: loose units ANDed (when a CJK sentence was relaxed), topped up with OR.
	if len(loose) > 0 && !slices.Equal(loose, exact) {
		hits = b.scoreTier(loose, true, looseToks, unitTexts(loose), avgLen, df, limit)
		if len(hits) < limit && len(loose) > 1 {
			more := b.scoreTier(loose, false, looseToks, unitTexts(loose), avgLen, df, limit)
			hits = topUpHits(hits, more, limit)
		}
		return hits
	}

	// Tier 3: loose units ORed when exact terms yield nothing and multiple units exist.
	if len(loose) > 1 {
		return b.scoreTier(loose, false, looseToks, unitTexts(loose), avgLen, df, limit)
	}
	return nil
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
