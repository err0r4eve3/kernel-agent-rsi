package brief

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

const DefaultMaxBytes = 12000

// Directive tells the slow LLM the highest-leverage next action.
type Directive struct {
	ParentID    string `json:"parent_id"`
	TargetCases []int  `json:"target_cases,omitempty"`
	Family      string `json:"family"`
	Rationale   string `json:"rationale,omitempty"`
}

// Config configures single-turn compressed context generation for slow/small LLMs.
type Config struct {
	MemoryStore          *memory.Store
	KBStore              *kb.Store
	Directive            *Directive
	ProfileSummary       string
	HardwareSummary      string
	ResourceDiffSummary  string
	NumericalDiagSummary string
	HeadroomLines        []string
	FailureDigests       []string
	Query                string
	MaxBytes             int
	AllowBatch           int
	AllowTuneSpace       bool
	// SkipKB omits dynamic KBStore search when static KB cards are already cached in StaticPrefix.
	SkipKB bool
	// ToolLoopMode switches the brief from rigid JSON single-variable edits to advisory native tool-loop guidance.
	ToolLoopMode bool
	// Optional KB isolation & lazy-loading index options.
	ExcludeBackends   []string
	PreferBackends    []string
	RequireArch       string
	RequireWaveMode   string
	UseKBIndexCatalog bool
}

// Report contains the strictly byte-bounded Markdown pack and section metrics.
type Report struct {
	Markdown        string `json:"markdown"`
	Bytes           int    `json:"bytes"`
	MaxBytes        int    `json:"max_bytes"`
	Truncated       bool   `json:"truncated"`
	ClosedCellCount int    `json:"closed_cell_count"`
	MixedHitCount   int    `json:"mixed_hit_count"`
	MemoryHits      int    `json:"memory_hits"`
	KBHits          int    `json:"kb_hits"`
}

// Build assembles ONE compact, deterministic, strictly byte-capped context pack.
// Priority order (highest kept intact first):
//  1. Directive & compact JSON reply protocol
//  2. Closed/refuted guardrails + mixed-effects clues
//  3. Profile bottleneck & physical headroom
//  4. Feedback-isolated recent failure digests (<= 3 lines)
//  5. Relevant L1/L2 memory excerpts & KB cards (trimmed first when tight)
func Build(cfg Config) (Report, error) {
	maxB := cfg.MaxBytes
	if maxB <= 0 {
		maxB = DefaultMaxBytes
	}
	rep := Report{MaxBytes: maxB}

	// Mandatory high-priority sections.
	var coreSections []string
	if cfg.Directive != nil {
		var sb strings.Builder
		if cfg.ToolLoopMode {
			sb.WriteString("## Suggested Starting Direction (Optional — free to choose any better optimization or rewrite the full kernel)\n")
			sb.WriteString(fmt.Sprintf("- parent: `%s` | suggested_family: `%s`", cfg.Directive.ParentID, cfg.Directive.Family))
			if len(cfg.Directive.TargetCases) > 0 {
				sb.WriteString(fmt.Sprintf(" | suggested_focus_cases: %v", cfg.Directive.TargetCases))
			}
			sb.WriteByte('\n')
		} else {
			sb.WriteString("## Next Action\n")
			sb.WriteString(fmt.Sprintf("- parent: `%s` | family: `%s`", cfg.Directive.ParentID, cfg.Directive.Family))
			if len(cfg.Directive.TargetCases) > 0 {
				sb.WriteString(fmt.Sprintf(" | target_cases: %v", cfg.Directive.TargetCases))
			}
			sb.WriteByte('\n')
		}
		if cfg.Directive.Rationale != "" {
			sb.WriteString("- rationale: " + oneLine(cfg.Directive.Rationale, 360) + "\n")
		}
		coreSections = append(coreSections, sb.String())
	}

	if !cfg.ToolLoopMode {
		var proto strings.Builder
		proto.WriteString("## Reply Format (JSON only, minimal diff)\n")
		proto.WriteString("Emit `{hypothesis, family, target_cases, edits:[{search,replace}], param_overrides:{K:V}}`")
		if cfg.AllowTuneSpace {
			proto.WriteString(" or add `tune_space:{params:{K:[v1,v2]},strategy:\"coordinate\",max_trials:8}` (zero extra LLM turns!)")
		}
		if cfg.AllowBatch > 1 {
			proto.WriteString(fmt.Sprintf(". You may batch up to %d independent proposals via `{proposals:[...]}`, keeping each single-variable.", cfg.AllowBatch))
		}
		proto.WriteByte('\n')
		coreSections = append(coreSections, proto.String())
	}

	if cfg.HardwareSummary != "" {
		var sb strings.Builder
		sb.WriteString("## Hardware Knowledge Base\n")
		for _, ln := range strings.Split(strings.TrimSpace(cfg.HardwareSummary), "\n") {
			if strings.TrimSpace(ln) != "" {
				sb.WriteString(oneLine(ln, 400) + "\n")
			}
		}
		coreSections = append(coreSections, sb.String())
	}

	if cfg.ProfileSummary != "" || len(cfg.HeadroomLines) > 0 {
		var sb strings.Builder
		sb.WriteString("## Bottleneck & Headroom\n")
		if cfg.ProfileSummary != "" {
			// Static profile text plus the last candidate's per-case outcome and profile.
			for _, ln := range strings.Split(cfg.ProfileSummary, "\n") {
				if strings.TrimSpace(ln) != "" {
					sb.WriteString("- " + oneLine(ln, 2000) + "\n")
				}
			}
		}
		for i, hl := range cfg.HeadroomLines {
			if i >= 6 {
				break
			}
			sb.WriteString("- " + oneLine(hl, 320) + "\n")
		}
		coreSections = append(coreSections, sb.String())
	}

	if cfg.ResourceDiffSummary != "" || cfg.NumericalDiagSummary != "" {
		var sb strings.Builder
		sb.WriteString("## Last Eval Diagnostics\n")
		if cfg.ResourceDiffSummary != "" {
			sb.WriteString("- resources: " + oneLine(cfg.ResourceDiffSummary, 600) + "\n")
		}
		if cfg.NumericalDiagSummary != "" {
			sb.WriteString("- numerical: " + oneLine(cfg.NumericalDiagSummary, 600) + "\n")
		}
		coreSections = append(coreSections, sb.String())
	}

	var queryParts []string
	if cfg.Query != "" {
		queryParts = append(queryParts, cfg.Query)
	}
	if cfg.Directive != nil && cfg.Directive.Family != "" {
		queryParts = append(queryParts, cfg.Directive.Family)
	}
	if cfg.ProfileSummary != "" {
		queryParts = append(queryParts, oneLine(cfg.ProfileSummary, 80))
	}
	searchQuery := strings.Join(queryParts, " ")

	var optionalSections []string
	if cfg.ProfileSummary != "" || len(cfg.HeadroomLines) > 0 {
		optionalSections = append(optionalSections, "- diagnostic_guardrail: Treat occupancy, tile padding-fill %, and instruction count as diagnostics rather than objectives; skip sub-kernels already near ceiling/below launch floor unless fusing upstream/downstream work into them.\n")
	}
	if cfg.MemoryStore != nil {
		if cov, err := cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{ClosedOnly: true}); err == nil && len(cov.Entries) > 0 {
			var sb strings.Builder
			sb.WriteString("## Closed / Refuted (Do Not Repeat)\n")
			shown := 0
			for fam, cells := range cov.Matrix {
				for cid, st := range cells {
					if st != "CLOSED_REFUTED" {
						continue
					}
					sb.WriteString(fmt.Sprintf("- `%s` @ case `%s`: CLOSED_REFUTED\n", fam, cid))
					shown++
					if shown >= 8 {
						break
					}
				}
				if shown >= 8 {
					break
				}
			}
			rep.ClosedCellCount = shown
			if shown > 0 {
				coreSections = append(coreSections, sb.String())
			}
		}
		if mixed, err := cfg.MemoryStore.FindMixedEffects(); err == nil && len(mixed) > 0 {
			rep.MixedHitCount = len(mixed)
			var sb strings.Builder
			sb.WriteString("## Mixed-Effects (Shape-Gate Clues)\n")
			for i, mh := range mixed {
				if i >= 3 {
					break
				}
				sb.WriteString(fmt.Sprintf("- `%s` (%s): GAIN=%v REGR=%v\n", mh.EpisodeID, mh.Family, mh.GainCases, mh.RegressionCases))
			}
			coreSections = append(coreSections, sb.String())
		}
	}

	if len(cfg.FailureDigests) > 0 {
		var sb strings.Builder
		sb.WriteString("## Recent Failures (Isolated)\n")
		for i, fd := range cfg.FailureDigests {
			if i >= 5 {
				break
			}
			sb.WriteString("- " + oneLine(fd, 400) + "\n")
		}
		optionalSections = append(optionalSections, sb.String())
	}

	if cfg.MemoryStore != nil && searchQuery != "" {
		if hits, err := cfg.MemoryStore.Recall(searchQuery, 4); err == nil && len(hits) > 0 {
			rep.MemoryHits = len(hits)
			var sb strings.Builder
			sb.WriteString("## Provenance Memory\n")
			for _, h := range hits {
				sb.WriteString(fmt.Sprintf("- [%s] %s: %s\n", h.ID, oneLine(h.Title, 80), oneLine(h.Snippet, 400)))
			}
			optionalSections = append(optionalSections, sb.String())
		}
	}

	if cfg.KBStore != nil && !cfg.SkipKB && searchQuery != "" {
		hits := cfg.KBStore.SearchWithOptions(searchQuery, kb.SearchOptions{
			Limit:           4,
			MaxSnippetRunes: 1400,
			ExcludeBackends: cfg.ExcludeBackends,
			PreferBackends:  cfg.PreferBackends,
			RequireArch:     cfg.RequireArch,
			RequireWaveMode: cfg.RequireWaveMode,
		})
		if len(hits) > 0 {
			rep.KBHits = len(hits)
			var sb strings.Builder
			if cfg.UseKBIndexCatalog {
				sb.WriteString("## Reference Patterns (KB Index — call `kb_get(id)` for full untruncated card)\n")
				sb.WriteString(kb.FormatIndexCatalog(hits, 900) + "\n")
			} else {
				sb.WriteString("## Reference Patterns (KB)\n")
				for _, h := range hits {
					sb.WriteString(fmt.Sprintf("- `%s` (%s): %s\n", h.ID, oneLine(h.Title, 80), oneLine(h.Snippet, 1400)))
				}
			}
			optionalSections = append(optionalSections, sb.String())
		}
	}

	// Assemble core first, then append optional sections only while under maxB.
	var out strings.Builder
	out.WriteString("# Kernel Optimization Brief\n\n")
	for _, sec := range coreSections {
		if out.Len()+len(sec)+1 <= maxB {
			out.WriteString(sec)
			out.WriteByte('\n')
		} else {
			rep.Truncated = true
			rem := maxB - out.Len()
			if rem > 4 {
				out.WriteString(truncateUTF8(sec, rem-4))
				out.WriteString("...\n")
			}
			break
		}
	}
	if !rep.Truncated {
		for _, sec := range optionalSections {
			if out.Len()+len(sec)+1 <= maxB {
				out.WriteString(sec)
				out.WriteByte('\n')
			} else {
				rep.Truncated = true
				rem := maxB - out.Len()
				if rem > 32 {
					out.WriteString(truncateUTF8(sec, rem-4))
					out.WriteString("...\n")
				}
			}
		}
	}

	md := out.String()
	if len(md) > maxB {
		md = truncateUTF8(md, maxB)
		rep.Truncated = true
	}
	rep.Markdown = md
	rep.Bytes = len(md)
	return rep, nil
}

func truncateUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}

func oneLine(s string, maxRunes int) string {
	flat := strings.Join(strings.Fields(s), " ")
	r := []rune(flat)
	if len(r) > maxRunes {
		return string(r[:maxRunes]) + "..."
	}
	return flat
}
