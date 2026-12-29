package kb

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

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
