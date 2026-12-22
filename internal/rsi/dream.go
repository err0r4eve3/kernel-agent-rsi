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

// DeterministicSynthesizer groups recent GAIN/REGRESSION/INCORRECT episodes by family
// into compact, provenance-linked L1 notes with explicit YYYY-MM-DD verified dates.
func DeterministicSynthesizer(episodes []memory.Episode, _ map[string]string) ([]StagedNote, error) {
	byFamily := make(map[string][]memory.Episode)
	for _, ep := range episodes {
		fam := ep.Family
		if fam == "" {
			fam = "general"
		}
		byFamily[fam] = append(byFamily[fam], ep)
	}
	today := time.Now().UTC().Format("2006-01-02")
	var families []string
	for f := range byFamily {
		families = append(families, f)
	}
	sort.Strings(families)

	var out []StagedNote
	for _, fam := range families {
		eps := byFamily[fam]
		var srcLines []string
		var bodyLines []string
		var gains, fails int
		for _, ep := range eps {
			srcLines = append(srcLines, "  - "+oneLineField(ep.ID))
			v := ep.Verdict
			if v == "" {
				v = "UNKNOWN"
			}
			switch v {
			case "GAIN":
				gains++
			case "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT", "REGRESSION", "REJECTED_T0", "CHECK_MEASUREMENT":
				fails++
			}
			bodyLines = append(bodyLines, fmt.Sprintf("- [%s] `%s`: %s", oneLineField(ep.ID), v, oneLineField(ep.Summary)))
		}
		var sb strings.Builder
		sb.WriteString("---\n")
		sb.WriteString("verified: " + today + "\n")
		sb.WriteString("sources:\n")
		sb.WriteString(strings.Join(srcLines, "\n") + "\n")
		sb.WriteString("---\n\n")
		sb.WriteString(fmt.Sprintf("# Family: %s (gains=%d, fails=%d)\n\n", fam, gains, fails))
		sb.WriteString(strings.Join(bodyLines, "\n") + "\n")
		out = append(out, StagedNote{
			Slug:    "family-" + memory.SafeID(fam),
			Content: sb.String(),
		})
	}
	return out, nil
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
	candidates, err := synth(eps, liveNotes)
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
