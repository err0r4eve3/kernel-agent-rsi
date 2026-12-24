package rsi

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

// StagedNote represents one candidate L1 note update emitted into staging/ by dream.
type StagedNote struct {
	Slug    string `json:"slug"`
	Content string `json:"content"`
}

// Synthesizer transforms L2 episodes + current L1 notes into candidate staged notes.
// Callers may plug an LLM-backed synthesizer or use DeterministicSynthesizer for zero-API runs.
type Synthesizer func(episodes []memory.Episode, liveNotes map[string]string) ([]StagedNote, error)

// DreamResult points to the non-destructive staging area and its unified diff.
type DreamResult struct {
	RunID       string   `json:"run_id"`
	StagingDir  string   `json:"staging_dir"`
	DiffPath    string   `json:"diff_path"`
	StagedNotes []string `json:"staged_notes"`
}

func oneLineField(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return strings.TrimSpace(s)
}

const maxDreamSectionLines = 8

type dreamGroupKey struct {
	arch string
	fam  string
}

func episodeGroupKey(ep memory.Episode) dreamGroupKey {
	fam := strings.TrimSpace(ep.Family)
	if fam == "" {
		fam = "general"
	}
	arch := ""
	if ep.Metadata != nil {
		arch = strings.ToLower(oneLineField(ep.Metadata["arch"]))
	}
	return dreamGroupKey{arch: arch, fam: fam}
}

func appendBoundedSection(sb *strings.Builder, heading string, lines []string) {
	if len(lines) == 0 {
		return
	}
	sb.WriteString("\n" + heading + "\n")
	shown := lines
	if len(shown) > maxDreamSectionLines {
		shown = shown[:maxDreamSectionLines]
	}
	sb.WriteString(strings.Join(shown, "\n") + "\n")
	if omitted := len(lines) - len(shown); omitted > 0 {
		sb.WriteString(fmt.Sprintf("- ... (%d older episode(s) omitted; inspect L2 sources in frontmatter)\n", omitted))
	}
}

// IsDreamEligibleEpisode enforces Verifier-as-Gatekeeper (VaG, arXiv:2608.05810) pre-commit isolation:
// provisional, staged, rejected, void, or control-only episodes must never enter L1 dream distillation
// where they could contaminate downstream synthesized notes across generations.
func IsDreamEligibleEpisode(ep memory.Episode) bool {
	v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
	switch v {
	case "VOID", "CONTROL_ONLY", "PROVISIONAL", "STAGED", "REJECTED", "REJECTED_GATE", "UNVERIFIED":
		return false
	}
	if ep.Metadata != nil {
		for _, k := range []string{"gate_status", "status", "tier"} {
			st := strings.ToLower(strings.TrimSpace(ep.Metadata[k]))
			switch st {
			case "provisional", "staged", "rejected", "void", "unverified", "control_only":
				return false
			}
		}
	}
	return true
}

// DeterministicSynthesizer groups episodes by (arch, family) into compact,
// newest-first provenance-linked L1 notes split into technique-card and
// anti-strategy sections with explicit YYYY-MM-DD verified dates and L2 scope boundaries.
func DeterministicSynthesizer(episodes []memory.Episode, _ map[string]string) ([]StagedNote, error) {
	groups := make(map[dreamGroupKey][]memory.Episode)
	for _, ep := range episodes {
		if !IsDreamEligibleEpisode(ep) {
			continue
		}
		k := episodeGroupKey(ep)
		groups[k] = append(groups[k], ep)
	}
	today := time.Now().UTC().Format("2006-01-02")
	keys := make([]dreamGroupKey, 0, len(groups))
	for k := range groups {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].fam != keys[j].fam {
			return keys[i].fam < keys[j].fam
		}
		return keys[i].arch < keys[j].arch
	})

	var out []StagedNote
	for _, k := range keys {
		eps := groups[k]
		var srcLines []string
		var gainLines []string
		var antiLines []string
		var otherLines []string
		var gains, fails int
		for i := len(eps) - 1; i >= 0; i-- {
			ep := eps[i]
			srcLines = append(srcLines, "  - "+oneLineField(ep.ID))
			v := ep.Verdict
			if v == "" {
				v = "UNKNOWN"
			}
			prefix := ""
			if k.arch != "" {
				prefix = "[" + k.arch + "] "
			}
			line := fmt.Sprintf("- %s[%s] `%s`: %s", prefix, oneLineField(ep.ID), v, oneLineField(ep.Summary))
			switch v {
			case "GAIN":
				gains++
				gainLines = append(gainLines, line)
			case "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT", "REGRESSION", "REJECTED_T0", "CHECK_MEASUREMENT":
				fails++
				antiLines = append(antiLines, line)
			default:
				otherLines = append(otherLines, line)
			}
		}
		var sb strings.Builder
		sb.WriteString("---\n")
		sb.WriteString("verified: " + today + "\n")
		sb.WriteString("sources:\n")
		sb.WriteString(strings.Join(srcLines, "\n") + "\n")
		sb.WriteString("---\n\n")
		slug := "family-" + memory.SafeID(k.fam)
		if k.arch == "" {
			sb.WriteString(fmt.Sprintf("# Family: %s (gains=%d, fails=%d)\n", k.fam, gains, fails))
		} else {
			slug = "family-" + memory.SafeID(k.arch) + "-" + memory.SafeID(k.fam)
			sb.WriteString(fmt.Sprintf("# Family: %s [arch=%s] (gains=%d, fails=%d)\n", k.fam, k.arch, gains, fails))
		}
		sb.WriteString("\n> Scope: directional summary only; inspect L2 sources in frontmatter for exact per-case timings and diffs.\n")
		appendBoundedSection(&sb, "## Verified Gains (technique-card)", gainLines)
		appendBoundedSection(&sb, "## Deterministic Anti-Strategies (anti-strategy)", antiLines)
		appendBoundedSection(&sb, "## Observations", otherLines)
		out = append(out, StagedNote{
			Slug:    slug,
			Content: sb.String(),
		})
	}
	return out, nil
}

// BuildAutoReplayCases synthesizes up to 6 non-empty recall cases from recent GAIN and
// hard-failure/regression episodes so maybeDream runs a real 3-arm gate (baseline vs candidate vs no_memory).
// When multiple architectures share a family, each case excludes an episode from another architecture
// to catch cross-arch bleed during offline consolidation.
func BuildAutoReplayCases(episodes []memory.Episode) []ReplayCase {
	if len(episodes) == 0 {
		return nil
	}
	latestByFamArch := make(map[string]map[string]string)
	for _, ep := range episodes {
		if !IsDreamEligibleEpisode(ep) {
			continue
		}
		v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
		if v == "" || v == "CONTROL_ONLY" || v == "INCONCLUSIVE" || v == "NOISY" {
			continue
		}
		k := episodeGroupKey(ep)
		if k.arch == "" {
			continue
		}
		if latestByFamArch[k.fam] == nil {
			latestByFamArch[k.fam] = make(map[string]string)
		}
		latestByFamArch[k.fam][k.arch] = ep.ID
	}

	var cases []ReplayCase
	seen := make(map[string]bool)
	for i := len(episodes) - 1; i >= 0 && len(cases) < 6; i-- {
		ep := episodes[i]
		if !IsDreamEligibleEpisode(ep) {
			continue
		}
		v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
		if v == "" || v == "CONTROL_ONLY" || v == "INCONCLUSIVE" || v == "NOISY" {
			continue
		}
		k := episodeGroupKey(ep)
		key := k.arch + "|" + k.fam + "|" + v
		if seen[key] {
			continue
		}
		seen[key] = true
		query := k.fam + " " + v
		excludes := ""
		if k.arch != "" {
			query = k.arch + " " + k.fam + " " + v
			var others []string
			for otherArch := range latestByFamArch[k.fam] {
				if otherArch != k.arch {
					others = append(others, otherArch)
				}
			}
			sort.Strings(others)
			if len(others) > 0 {
				excludes = latestByFamArch[k.fam][others[0]]
			}
		}
		cases = append(cases, ReplayCase{
			ID:       "auto-" + memory.SafeID(ep.ID),
			Kind:     "recall",
			Query:    query,
			Contains: ep.ID,
			Excludes: excludes,
		})
	}
	return cases
}

// Dream writes candidate notes and a unified staging.diff under <store>/staging/<runID>/
// without touching live L1 notes or L2 episodes.
func Dream(store *memory.Store, runID string, synth Synthesizer) (DreamResult, error) {
	if runID == "" {
		runID = fmt.Sprintf("dream-%d", time.Now().UTC().UnixNano())
	}
	if !isSafeRunID(runID) {
		return DreamResult{}, fmt.Errorf("invalid dream runID %q", runID)
	}
	if synth == nil {
		synth = DeterministicSynthesizer
	}
	eps, err := store.ListEpisodes()
	if err != nil {
		return DreamResult{}, err
	}
	_, liveNotes, err := store.ListNotes()
	if err != nil {
		return DreamResult{}, err
	}
	candidates, err := synth(memory.EffectiveEpisodes(eps), liveNotes)
	if err != nil {
		return DreamResult{}, err
	}

	stagingDir := filepath.Join(store.Root, "staging", runID)
	notesDir := filepath.Join(stagingDir, "notes")
	if err := os.MkdirAll(notesDir, 0o755); err != nil {
		return DreamResult{}, err
	}

	var diffParts []string
	var stagedNames []string
	for _, cand := range candidates {
		slug := memory.SafeID(strings.TrimSuffix(cand.Slug, ".md"))
		name := slug + ".md"
		target := filepath.Join(notesDir, name)
		if err := os.WriteFile(target, []byte(cand.Content), 0o644); err != nil {
			return DreamResult{}, err
		}
		prev := liveNotes[name]
		d := memory.UnifiedDiff("live/"+name, "staging/"+name, prev, cand.Content)
		if d != "" {
			diffParts = append(diffParts, d)
		}
		stagedNames = append(stagedNames, name)
	}
	sort.Strings(stagedNames)

	diffPath := filepath.Join(stagingDir, "staging.diff")
	if err := os.WriteFile(diffPath, []byte(strings.Join(diffParts, "\n")), 0o644); err != nil {
		return DreamResult{}, err
	}
	return DreamResult{
		RunID:       runID,
		StagingDir:  stagingDir,
		DiffPath:    diffPath,
		StagedNotes: stagedNames,
	}, nil
}
