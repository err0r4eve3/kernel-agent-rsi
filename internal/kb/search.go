package kb

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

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
