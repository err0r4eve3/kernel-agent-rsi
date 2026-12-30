package memory

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ClosedIndexOptions filters the mechanism_family x case coverage matrix.
type ClosedIndexOptions struct {
	Case       string `json:"case,omitempty"`
	Family     string `json:"family,omitempty"`
	Keyword    string `json:"keyword,omitempty"`
	ClosedOnly bool   `json:"closed_only,omitempty"`
	LedgerTSV  string `json:"ledger_tsv,omitempty"`
	// ParentSHA256 is the source the next change starts from. When set, a refutation measured on another
	// parent, or on an unknown one, no longer closes the family: it becomes StatusRefutedElsewhere
	// (or StatusReopenable when CurrentSource changes a recorded held_fixed constant).
	ParentSHA256   string `json:"parent_sha256,omitempty"`
	CurrentSource  string `json:"current_source,omitempty"`
	Arch           string `json:"arch,omitempty"`
	BaselineSHA256 string `json:"baseline_sha256,omitempty"`
}

// MetaParentSHA256 is the episode metadata key that holds the hash of the source an edit was made to.
const MetaParentSHA256 = "parent_sha256"

// MetaBaselineSHA256 is the episode metadata key that holds the hash of the campaign baseline source.
const MetaBaselineSHA256 = "baseline_sha256"

// StatusRefutedElsewhere marks a family that failed on a different parent. It is a hint, not a closure.
const StatusRefutedElsewhere = "REFUTED_ON_OTHER_PARENT"

// CoverageEntry represents one experiment/ledger row matched by ClosedIndex.
type CoverageEntry struct {
	ID      string   `json:"id"`
	Source  string   `json:"source"` // episode | ledger_tsv
	Parent  string   `json:"parent,omitempty"`
	Cases   []string `json:"cases,omitempty"`
	Family  string   `json:"family"`
	Verdict string   `json:"verdict"`
	Summary string   `json:"summary"`
	// ParentSHA256 is empty for ledger rows and for episodes recorded before the hash was kept.
	ParentSHA256 string `json:"parent_sha256,omitempty"`
	// HeldFixed records structural constants pinned when this episode was measured.
	HeldFixed string `json:"held_fixed,omitempty"`
	// Arch and BaselineSHA256 scope conditional negative reopening to matching hardware and operators.
	Arch           string `json:"arch,omitempty"`
	BaselineSHA256 string `json:"baseline_sha256,omitempty"`
}

// ClosedIndexReport summarizes deduplicated priced coverage across families and cases.
// INCONCLUSIVE rows NEVER close a mechanism family.
type ClosedIndexReport struct {
	TotalMatched int                          `json:"total_matched"`
	Matrix       map[string]map[string]string `json:"matrix"` // family -> case -> status
	ScopeNotes   map[string]string            `json:"scope_notes,omitempty"`
	Entries      []CoverageEntry              `json:"entries"`
}

// MixedEffectHit identifies an experiment showing BOTH GAIN and REGRESSION across cases.
type MixedEffectHit struct {
	EpisodeID       string   `json:"episode_id"`
	Parent          string   `json:"parent,omitempty"`
	Family          string   `json:"family,omitempty"`
	GainCases       []string `json:"gain_cases"`
	RegressionCases []string `json:"regression_cases"`
	Recommendation  string   `json:"recommendation"`
}

func classifyCellStatus(verdict string) string {
	v := strings.ToUpper(strings.TrimSpace(verdict))
	switch {
	case strings.Contains(v, "GAIN") || strings.Contains(v, "KEEP") || strings.Contains(v, "BANKED"):
		return "GAIN"
	case strings.Contains(v, "REGRESSION") || strings.Contains(v, "CLOSED") || strings.Contains(v, "REJECT") || strings.Contains(v, "DISCARD") || strings.Contains(v, "INCORRECT"):
		return "CLOSED_REFUTED"
	default:
		// INCONCLUSIVE / NOISY / CHECK_MEASUREMENT / CONTROL_ONLY never close a family.
		return "INCONCLUSIVE_OPEN"
	}
}

func mergeCellStatus(prev, next string) string {
	if prev == "" {
		return next
	}
	if prev == next {
		return prev
	}
	if (prev == "GAIN" && next == "CLOSED_REFUTED") || (prev == "CLOSED_REFUTED" && next == "GAIN") {
		return "MIXED"
	}
	if prev == "MIXED" || next == "MIXED" {
		return "MIXED"
	}
	if prev == "GAIN" || next == "GAIN" {
		return "GAIN"
	}
	if prev == "CLOSED_REFUTED" || next == "CLOSED_REFUTED" {
		return "CLOSED_REFUTED"
	}
	if prev == StatusReopenable || next == StatusReopenable {
		return StatusReopenable
	}
	if prev == StatusRefutedElsewhere || next == StatusRefutedElsewhere {
		return StatusRefutedElsewhere
	}
	return "INCONCLUSIVE_OPEN"
}

func ParseLedgerClosedIndex(tsvPath string) ([]CoverageEntry, error) {
	b, err := os.ReadFile(tsvPath)
	if err != nil {
		return nil, err
	}
	var out []CoverageEntry
	for idx, raw := range strings.Split(string(b), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		cols := strings.Split(raw, "\t")
		if idx == 0 && strings.EqualFold(strings.TrimSpace(cols[0]), "id") {
			continue
		}
		if len(cols) < 11 {
			continue
		}
		casesRaw := strings.TrimSpace(cols[3])
		var cases []string
		for _, c := range strings.FieldsFunc(casesRaw, func(r rune) bool { return r == ',' || r == ' ' || r == ';' }) {
			c = strings.TrimSpace(c)
			if c != "" {
				cases = append(cases, c)
			}
		}
		fam := strings.TrimSpace(cols[4])
		if fam == "" {
			fam = "unspecified"
		}
		out = append(out, CoverageEntry{
			ID:      strings.TrimSpace(cols[0]),
			Source:  "ledger_tsv",
			Parent:  strings.TrimSpace(cols[2]),
			Cases:   cases,
			Family:  fam,
			Verdict: strings.TrimSpace(cols[9]),
			Summary: strings.TrimSpace(cols[5]) + " | " + strings.TrimSpace(cols[8]),
		})
	}
	return out, nil
}

// ClosedIndex builds a deduplicated mechanism_family x case matrix from L2 episodes
// (and optionally an 11-column EXPERIMENTS.tsv ledger).
func (s *Store) ClosedIndex(opts ClosedIndexOptions) (ClosedIndexReport, error) {
	eps, err := s.ListEpisodes()
	if err != nil {
		return ClosedIndexReport{}, err
	}
	var all []CoverageEntry
	heldByHash := map[string]string{} // the episodes of a campaign share their control source
	for _, ep := range EffectiveEpisodes(eps) {
		if ep.Kind == "profile" {
			continue
		}
		fam := strings.TrimSpace(ep.Family)
		if fam == "" {
			fam = "unspecified"
		}
		heldFixed := strings.TrimSpace(ep.Metadata[MetaHeldFixed])
		if heldFixed == "" && ep.HasPairedJSON {
			hash := ep.BlobHashes[BlobControlSrc]
			known := false
			if hash != "" {
				heldFixed, known = heldByHash[hash]
			}
			if !known {
				if raw, rerr := os.ReadFile(filepath.Join(s.blobsDir(ep.ID), BlobControlSrc)); rerr == nil && len(raw) > 0 {
					heldFixed = FormatHeldFixed(ExtractKernelScopeConstants(string(raw)))
					if hash != "" {
						heldByHash[hash] = heldFixed
					}
				}
			}
		}
		all = append(all, CoverageEntry{
			ID:             ep.ID,
			Source:         "episode",
			Parent:         ep.Parent,
			Cases:          ep.Cases,
			Family:         fam,
			Verdict:        ep.Verdict,
			Summary:        ep.Summary,
			ParentSHA256:   ep.Metadata[MetaParentSHA256],
			HeldFixed:      heldFixed,
			Arch:           ep.Metadata[MetaArch],
			BaselineSHA256: ep.Metadata[MetaBaselineSHA256],
		})
	}
	if opts.LedgerTSV != "" {
		tsvEntries, err := ParseLedgerClosedIndex(opts.LedgerTSV)
		if err != nil {
			return ClosedIndexReport{}, err
		}
		all = append(all, tsvEntries...)
	}

	kw := strings.ToLower(strings.TrimSpace(opts.Keyword))
	famFilter := strings.ToLower(strings.TrimSpace(opts.Family))
	caseFilter := strings.TrimSpace(opts.Case)

	rep := ClosedIndexReport{
		Matrix:     make(map[string]map[string]string),
		ScopeNotes: make(map[string]string),
	}
	scopeNotesByStatus := make(map[string]map[string]string)
	setScopeNote := func(fam, st, note string) {
		if fam == "" || st == "" || note == "" {
			return
		}
		if scopeNotesByStatus[fam] == nil {
			scopeNotesByStatus[fam] = make(map[string]string)
		}
		scopeNotesByStatus[fam][st] = note
	}
	var curConsts map[string]string
	if strings.TrimSpace(opts.CurrentSource) != "" {
		curConsts = ExtractKernelScopeConstants(opts.CurrentSource)
	}
	for _, ent := range all {
		if opts.Arch != "" && ent.Arch != "" && !verify.SameArch(ent.Arch, opts.Arch) {
			continue
		}
		if famFilter != "" && !strings.Contains(strings.ToLower(ent.Family), famFilter) {
			continue
		}
		if kw != "" {
			hay := strings.ToLower(ent.ID + " " + ent.Family + " " + ent.Verdict + " " + ent.Summary)
			if !strings.Contains(hay, kw) {
				continue
			}
		}
		if caseFilter != "" {
			matchedCase := false
			for _, c := range ent.Cases {
				if c == caseFilter {
					matchedCase = true
					break
				}
			}
			if !matchedCase {
				continue
			}
		}

		// Prefer per-case verdicts from archived paired.json BEFORE applying ClosedOnly,
		// so a multi-case episode with summary verdict GAIN never hides a per-case REGRESSION.
		var perCase map[string]string
		if ent.Source == "episode" {
			perCase = s.loadPerCaseVerdicts(ent.ID)
		}

		crossBaseline := opts.BaselineSHA256 != "" && ent.BaselineSHA256 != "" && ent.BaselineSHA256 != opts.BaselineSHA256
		statusOf := func(verdict string) string {
			st := classifyCellStatus(verdict)
			if st == "CLOSED_REFUTED" && crossBaseline {
				return StatusRefutedElsewhere
			}
			if st == "CLOSED_REFUTED" && opts.ParentSHA256 != "" && ent.ParentSHA256 != opts.ParentSHA256 {
				if len(curConsts) > 0 && ent.HeldFixed != "" {
					changed, sameScope := DiffHeldFixed(ParseHeldFixed(ent.HeldFixed), curConsts)
					if len(changed) > 0 {
						setScopeNote(ent.Family, StatusReopenable, "changed "+strings.Join(changed, ", "))
						return StatusReopenable
					}
					if sameScope {
						setScopeNote(ent.Family, "CLOSED_REFUTED", "in_scope ("+ent.HeldFixed+")")
						return "CLOSED_REFUTED"
					}
				}
				return StatusRefutedElsewhere
			}
			return st
		}
		status := statusOf(ent.Verdict)
		if opts.ClosedOnly {
			hasClosed := false
			if len(perCase) > 0 {
				for cid, vstr := range perCase {
					if caseFilter != "" && cid != caseFilter {
						continue
					}
					if statusOf(vstr) == "CLOSED_REFUTED" {
						hasClosed = true
						break
					}
				}
			} else {
				hasClosed = status == "CLOSED_REFUTED"
			}
			if !hasClosed {
				continue
			}
		}

		rep.Entries = append(rep.Entries, ent)
		if _, ok := rep.Matrix[ent.Family]; !ok {
			rep.Matrix[ent.Family] = make(map[string]string)
		}
		if len(perCase) > 0 {
			for cid, vstr := range perCase {
				if caseFilter != "" && cid != caseFilter {
					continue
				}
				cs := statusOf(vstr)
				if opts.ClosedOnly && cs != "CLOSED_REFUTED" {
					continue
				}
				rep.Matrix[ent.Family][cid] = mergeCellStatus(rep.Matrix[ent.Family][cid], cs)
			}
		} else {
			cases := ent.Cases
			if len(cases) == 0 {
				cases = []string{"*"}
			}
			for _, c := range cases {
				if caseFilter != "" && c != caseFilter {
					continue
				}
				rep.Matrix[ent.Family][c] = mergeCellStatus(rep.Matrix[ent.Family][c], status)
			}
		}
	}
	for fam, row := range rep.Matrix {
		notes := scopeNotesByStatus[fam]
		if len(notes) == 0 {
			continue
		}
		bestStatus := ""
		for _, st := range row {
			bestStatus = mergeCellStatus(bestStatus, st)
		}
		switch {
		case bestStatus == "CLOSED_REFUTED" && notes["CLOSED_REFUTED"] != "":
			rep.ScopeNotes[fam] = notes["CLOSED_REFUTED"]
		case bestStatus == StatusReopenable && notes[StatusReopenable] != "":
			rep.ScopeNotes[fam] = notes[StatusReopenable]
		case notes["CLOSED_REFUTED"] != "":
			rep.ScopeNotes[fam] = notes["CLOSED_REFUTED"]
		case notes[StatusReopenable] != "":
			rep.ScopeNotes[fam] = notes[StatusReopenable]
		}
	}
	rep.TotalMatched = len(rep.Entries)
	return rep, nil
}

func (s *Store) loadPerCaseVerdicts(episodeID string) map[string]string {
	s.epMu.RLock()
	if s.pairedCache != nil {
		if cached, ok := s.pairedCache[episodeID]; ok {
			s.epMu.RUnlock()
			return cached
		}
	}
	s.epMu.RUnlock()

	pairedPath := filepath.Join(s.blobsDir(episodeID), "paired.json")
	b, err := os.ReadFile(pairedPath)
	var out map[string]string
	if err == nil {
		var doc struct {
			Verdicts []struct {
				Case    any    `json:"case"`
				Verdict string `json:"verdict"`
			} `json:"verdicts"`
		}
		if jerr := json.Unmarshal(b, &doc); jerr == nil && len(doc.Verdicts) > 0 {
			out = make(map[string]string, len(doc.Verdicts))
			for _, v := range doc.Verdicts {
				cs := strings.TrimSpace(formatAnyCase(v.Case))
				if cs != "" {
					out[cs] = v.Verdict
				}
			}
		}
	}

	s.epMu.Lock()
	if s.pairedCache == nil {
		s.pairedCache = make(map[string]map[string]string)
	}
	s.pairedCache[episodeID] = out
	s.epMu.Unlock()
	return out
}

// FindMixedEffects scans L2 episodes (reusing cached blobs/<id>/paired.json verdicts)
// for candidates that achieved GAIN on some cases and REGRESSION on others.
func (s *Store) FindMixedEffects() ([]MixedEffectHit, error) {
	eps, err := s.ListEpisodes()
	if err != nil {
		return nil, err
	}
	var hits []MixedEffectHit
	for _, ep := range EffectiveEpisodes(eps) {
		perCase := s.loadPerCaseVerdicts(ep.ID)
		if len(perCase) == 0 {
			continue
		}
		var gains, regs []string
		for cs, v := range perCase {
			switch strings.ToUpper(strings.TrimSpace(v)) {
			case "GAIN":
				gains = append(gains, cs)
			case "REGRESSION":
				regs = append(regs, cs)
			}
		}
		if len(gains) > 0 && len(regs) > 0 {
			sort.Strings(gains)
			sort.Strings(regs)
			hits = append(hits, MixedEffectHit{
				EpisodeID:       ep.ID,
				Parent:          ep.Parent,
				Family:          ep.Family,
				GainCases:       gains,
				RegressionCases: regs,
				Recommendation:  "Do not discard whole family; re-test with explicit shape/case gate on gain cases",
			})
		}
	}
	return hits, nil
}

func formatAnyCase(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return strings.Trim(string(b), `"`)
}
