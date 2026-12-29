package rsi

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ReplayCase checks whether a given memory bundle lets an agent answer a known fact
// without relying on model priors (enforced via the mandatory no_memory control arm).
type ReplayCase struct {
	ID              string `json:"id"`
	Kind            string `json:"kind,omitempty"` // recall (default) | verdict_eval
	Query           string `json:"query"`
	Contains        string `json:"contains,omitempty"`
	Excludes        string `json:"excludes,omitempty"`
	ExpectedVerdict string `json:"expected_verdict,omitempty"`
}

// CaseOutcome records all 3 arms for a single ReplayCase.
type CaseOutcome struct {
	ID            string `json:"id"`
	BaselinePass  bool   `json:"baseline_pass"`
	CandidatePass bool   `json:"candidate_pass"`
	NoMemoryPass  bool   `json:"no_memory_pass"`
	InvalidNoMem  bool   `json:"invalid_no_memory_pass"`
	Regression    bool   `json:"regression"`
}

type GateConfig struct {
	RunID                  string
	StagingDir             string
	Cases                  []ReplayCase
	RequireNoMemoryFail    bool
	RequireImprovement     bool
	StrictSources          bool
	Ratchet                RatchetConfig
	RatchetItems           []RatchetItem
	JudgeFalsePositiveRate float64
}

type GateReceipt struct {
	Schema          string              `json:"schema"`
	RunID           string              `json:"run_id"`
	Timestamp       string              `json:"timestamp"`
	StagingDir      string              `json:"staging_dir"`
	SandboxDir      string              `json:"sandbox_dir"`
	OutsideHome     bool                `json:"outside_home"`
	Passed          bool                `json:"passed"`
	LintErrors      int                 `json:"lint_errors"`
	LintDetails     []verify.LintReport `json:"lint_details,omitempty"`
	BaselinePassed  int                 `json:"baseline_passed"`
	CandidatePassed int                 `json:"candidate_passed"`
	NoMemoryPassed  int                 `json:"no_memory_passed"`
	Regressions     int                 `json:"regressions"`
	InvalidCases    int                 `json:"invalid_cases"`
	Outcomes        []CaseOutcome       `json:"outcomes"`
	StrictSources   bool                `json:"strict_sources,omitempty"`
	RatchetEvicted  []string            `json:"ratchet_evicted,omitempty"`
	StagedHashes    map[string]string   `json:"staged_hashes,omitempty"`
	Reasons         []string            `json:"reasons,omitempty"`
	RatchetReasons  map[string]string   `json:"ratchet_reasons,omitempty"` // evicted note ID -> why
	RemovedNotes    []string            `json:"removed_notes,omitempty"`
}

// hasUsableReplay reports whether any replay case survived the no_memory control.
func hasUsableReplay(outcomes []CaseOutcome) bool {
	return slices.ContainsFunc(outcomes, func(o CaseOutcome) bool { return !o.InvalidNoMem })
}

// verifiedDate returns the verified: date of a note's frontmatter, or "".
func verifiedDate(note string) string {
	lines := strings.Split(strings.TrimSpace(note), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return ""
	}
	for _, l := range lines[1:] {
		t := strings.TrimSpace(l)
		if t == "---" {
			break
		}
		if v, ok := strings.CutPrefix(t, "verified:"); ok {
			return strings.Trim(v, `"' `)
		}
	}
	return ""
}

// Event is the history record of this gate run; Delta counts regressions, or 1 for any other failure.
func (r GateReceipt) Event() store.RSIEvent {
	ev := store.RSIEvent{Layer: store.RSILayerGate, Kind: "pass", SubjectID: r.RunID,
		Detail: fmt.Sprintf("replay %d/%d", r.CandidatePassed, len(r.Outcomes))}
	if !r.Passed {
		ev.Kind, ev.Delta = "fail", float64(max(1, r.Regressions))
	}
	return ev
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// CreateSandboxOutsideHome ensures gate replay runs outside $HOME so ambient user
// instructions (e.g. ~/.claude/CLAUDE.md) cannot contaminate control arms.
func CreateSandboxOutsideHome() (string, bool, error) {
	home, _ := os.UserHomeDir()
	absHome, _ := filepath.Abs(home)
	base := os.TempDir()
	if absBase, err := filepath.Abs(base); err == nil && absHome != "" && strings.HasPrefix(absBase, absHome) {
		base = "/tmp"
	}
	dir, err := os.MkdirTemp(base, "karsi-rsi-gate-*")
	if err != nil {
		return "", false, err
	}
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return dir, false, err
	}
	outside := absHome == "" || !strings.HasPrefix(absDir, absHome+string(filepath.Separator)) && absDir != absHome
	return absDir, outside, nil
}

func evalCaseAgainstStore(st *memory.Store, c ReplayCase) (bool, error) {
	if c.Kind == "verdict_eval" {
		eps, err := st.ListEpisodes()
		if err != nil {
			return false, err
		}
		q := strings.ToLower(c.Query)
		for _, ep := range eps {
			if q != "" && !strings.Contains(strings.ToLower(ep.ID+" "+ep.Family+" "+ep.Summary), q) {
				continue
			}
			if c.ExpectedVerdict == "" || strings.EqualFold(ep.Verdict, c.ExpectedVerdict) {
				return true, nil
			}
		}
		return false, nil
	}
	hits, err := st.Recall(c.Query, 5)
	if err != nil {
		return false, err
	}
	var sb strings.Builder
	for _, h := range hits {
		sb.WriteString(h.ID)
		sb.WriteByte(' ')
		sb.WriteString(h.Title)
		sb.WriteByte(' ')
		sb.WriteString(h.Snippet)
		sb.WriteByte(' ')
		for _, ex := range h.SourceExcerpts {
			sb.WriteString(ex.EpisodeID)
			sb.WriteByte(' ')
			sb.WriteString(ex.Excerpt)
			sb.WriteByte(' ')
		}
	}
	hay := strings.ToLower(sb.String())
	if c.Contains != "" && !strings.Contains(hay, strings.ToLower(c.Contains)) {
		return false, nil
	}
	if c.Excludes != "" && strings.Contains(hay, strings.ToLower(c.Excludes)) {
		return false, nil
	}
	return len(hits) > 0 || (c.Contains == "" && c.Excludes != ""), nil
}

// RunGate evaluates staged notes in an isolated sandbox outside $HOME across
// 3 arms: baseline (live), candidate (live + staged), and no_memory (empty).
func RunGate(live *memory.Store, cfg GateConfig) (GateReceipt, error) {
	if cfg.RunID == "" {
		return GateReceipt{}, errors.New("gate RunID must be nonempty")
	}
	stagedNotesDir := filepath.Join(cfg.StagingDir, "notes")
	entries, err := os.ReadDir(stagedNotesDir)
	if err != nil {
		return GateReceipt{}, fmt.Errorf("read staging notes: %w", err)
	}

	sandbox, outsideHome, err := CreateSandboxOutsideHome()
	if err != nil {
		return GateReceipt{}, err
	}
	defer os.RemoveAll(sandbox)

	rec := GateReceipt{
		Schema:        "karsi-rsi-gate/v1",
		RunID:         cfg.RunID,
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
		StagingDir:    cfg.StagingDir,
		SandboxDir:    sandbox,
		OutsideHome:   outsideHome,
		Passed:        true,
		StrictSources: cfg.StrictSources,
		StagedHashes:  make(map[string]string),
	}
	if !outsideHome {
		rec.Passed = false
		rec.Reasons = append(rec.Reasons, "sandbox could not be placed outside $HOME")
	}

	// Copy live episodes into sandboxed candidate & baseline stores (no_memory stays empty).
	baseDir := filepath.Join(sandbox, "baseline")
	candDir := filepath.Join(sandbox, "candidate")
	emptyDir := filepath.Join(sandbox, "no_memory")

	baseStore, err := memory.Open(baseDir, live.Verifier)
	if err != nil {
		return rec, err
	}
	defer baseStore.Close()
	candStore, err := memory.Open(candDir, live.Verifier)
	if err != nil {
		return rec, err
	}
	defer candStore.Close()
	emptyStore, err := memory.Open(emptyDir, live.Verifier)
	if err != nil {
		return rec, err
	}
	defer emptyStore.Close()

	// Populate baseline and candidate with live L2 episodes and live L1 notes.
	eps, err := live.ListEpisodes()
	if err != nil {
		return rec, err
	}
	knownIDs := make([]string, 0, len(eps))
	for _, ep := range eps {
		knownIDs = append(knownIDs, ep.ID)
		if _, err := baseStore.AppendEpisode(memory.EpisodeInput{
			ID: ep.ID, Timestamp: ep.Timestamp, Kind: ep.Kind, Parent: ep.Parent,
			Cases: ep.Cases, Family: ep.Family, Verdict: ep.Verdict,
			OracleVersion: ep.OracleVersion, Summary: ep.Summary, Content: ep.Content, Metadata: ep.Metadata,
		}); err != nil {
			return rec, fmt.Errorf("copy episode %s to baseline sandbox: %w", ep.ID, err)
		}
		if _, err := candStore.AppendEpisode(memory.EpisodeInput{
			ID: ep.ID, Timestamp: ep.Timestamp, Kind: ep.Kind, Parent: ep.Parent,
			Cases: ep.Cases, Family: ep.Family, Verdict: ep.Verdict,
			OracleVersion: ep.OracleVersion, Summary: ep.Summary, Content: ep.Content, Metadata: ep.Metadata,
		}); err != nil {
			return rec, fmt.Errorf("copy episode %s to candidate sandbox: %w", ep.ID, err)
		}
	}
	liveNames, liveNotes, err := live.ListNotes()
	if err != nil {
		return rec, err
	}
	for _, name := range liveNames {
		if err := os.WriteFile(filepath.Join(baseDir, "notes", name), []byte(liveNotes[name]), 0o644); err != nil {
			return rec, fmt.Errorf("copy note %s to baseline sandbox: %w", name, err)
		}
		if err := os.WriteFile(filepath.Join(candDir, "notes", name), []byte(liveNotes[name]), 0o644); err != nil {
			return rec, fmt.Errorf("copy note %s to candidate sandbox: %w", name, err)
		}
	}

	// Lint & overlay every staged candidate note via Rust memlint.
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".md") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(stagedNotesDir, ent.Name()))
		if err != nil {
			return rec, err
		}
		rec.StagedHashes[ent.Name()] = sha256Hex(b)
		if string(b) == removeNoteMarker {
			rec.RemovedNotes = append(rec.RemovedNotes, ent.Name())
			if err := os.Remove(filepath.Join(candDir, "notes", ent.Name())); err != nil && !os.IsNotExist(err) {
				return rec, err
			}
			continue
		}
		lrep, err := live.Verifier.LintMemory(string(b), verify.MemoryLintConfig{
			KnownEpisodeIDs:    knownIDs,
			StrictSources:      cfg.StrictSources,
			CheckKnownEpisodes: true,
		})
		if err != nil {
			return rec, err
		}
		rec.LintDetails = append(rec.LintDetails, lrep)
		if !lrep.Passed || lrep.ErrorCount > 0 {
			rec.LintErrors += lrep.ErrorCount
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("memlint failed on %s (%d error(s))", ent.Name(), lrep.ErrorCount))
			continue
		}
		if err := os.WriteFile(filepath.Join(candDir, "notes", ent.Name()), b, 0o644); err != nil {
			return rec, fmt.Errorf("stage candidate note %s into sandbox: %w", ent.Name(), err)
		}
	}

	// Enforce Ratchet non-divergence (active capacity cap C, N_min negative-contribution eviction,
	// and Curator Dead Region judge calibration) on the candidate note pool before evaluation.
	ratchetPool := slices.Clone(cfg.RatchetItems)
	seenRatchet := make(map[string]int, len(ratchetPool))
	for i, it := range ratchetPool {
		seenRatchet[it.ID] = i
	}
	candEntries, rerr := os.ReadDir(filepath.Join(candDir, "notes"))
	if rerr != nil {
		return rec, fmt.Errorf("read candidate sandbox notes: %w", rerr)
	}
	for _, ce := range candEntries {
		if ce.IsDir() || !strings.HasSuffix(ce.Name(), ".md") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(candDir, "notes", ce.Name()))
		if err != nil {
			return rec, err
		}
		id := strings.TrimSuffix(ce.Name(), ".md")
		_, staged := rec.StagedHashes[ce.Name()]
		isFresh := staged && string(b) != liveNotes[ce.Name()]
		if idx, ok := seenRatchet[id]; ok {
			ratchetPool[idx].fresh = ratchetPool[idx].fresh || isFresh
			if ratchetPool[idx].LastUpdated == "" {
				ratchetPool[idx].LastUpdated = verifiedDate(string(b))
			}
		} else {
			seenRatchet[id] = len(ratchetPool)
			ratchetPool = append(ratchetPool, RatchetItem{
				ID:          id,
				LastUpdated: verifiedDate(string(b)),
				fresh:       isFresh,
			})
		}
	}
	if _, evicted, rerr := RatchetEvict(ratchetPool, cfg.Ratchet, cfg.JudgeFalsePositiveRate); rerr != nil {
		rec.Passed = false
		rec.Reasons = append(rec.Reasons, rerr.Error())
	} else {
		for _, ev := range evicted {
			rec.RatchetEvicted = append(rec.RatchetEvicted, ev.ID)
			if rec.RatchetReasons == nil {
				rec.RatchetReasons = make(map[string]string)
			}
			rec.RatchetReasons[ev.ID] = ev.EvictReason
			if err := os.Remove(filepath.Join(candDir, "notes", ev.ID+".md")); err != nil && !os.IsNotExist(err) {
				return rec, fmt.Errorf("evict candidate note %s from sandbox: %w", ev.ID, err)
			}
		}
	}

	if err := baseStore.Reindex(); err != nil {
		return rec, fmt.Errorf("reindex baseline sandbox: %w", err)
	}
	if err := candStore.Reindex(); err != nil {
		return rec, fmt.Errorf("reindex candidate sandbox: %w", err)
	}
	if err := emptyStore.Reindex(); err != nil {
		return rec, fmt.Errorf("reindex no_memory sandbox: %w", err)
	}

	// Evaluate all 3 arms across ReplayCases.
	for _, c := range cfg.Cases {
		bp, err := evalCaseAgainstStore(baseStore, c)
		if err != nil {
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("baseline eval case %q failed: %v", c.ID, err))
			return rec, fmt.Errorf("baseline eval case %q: %w", c.ID, err)
		}
		cp, err := evalCaseAgainstStore(candStore, c)
		if err != nil {
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate eval case %q failed: %v", c.ID, err))
			return rec, fmt.Errorf("candidate eval case %q: %w", c.ID, err)
		}
		np, err := evalCaseAgainstStore(emptyStore, c)
		if err != nil {
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("no_memory eval case %q failed: %v", c.ID, err))
			return rec, fmt.Errorf("no_memory eval case %q: %w", c.ID, err)
		}
		inv := cfg.RequireNoMemoryFail && np
		reg := bp && !cp
		if bp {
			rec.BaselinePassed++
		}
		if cp {
			rec.CandidatePassed++
		}
		if np {
			rec.NoMemoryPassed++
		}
		if inv {
			rec.InvalidCases++
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("case %q passed under no_memory control arm", c.ID))
		}
		if reg {
			rec.Regressions++
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("case %q regressed under candidate", c.ID))
		}
		rec.Outcomes = append(rec.Outcomes, CaseOutcome{
			ID:            c.ID,
			BaselinePass:  bp,
			CandidatePass: cp,
			NoMemoryPass:  np,
			InvalidNoMem:  inv,
			Regression:    reg,
		})
	}

	pureRemoval := len(cfg.Cases) == 0 && len(rec.RemovedNotes) > 0 && len(rec.RemovedNotes) == len(rec.StagedHashes) && len(rec.RatchetEvicted) == 0
	if !pureRemoval && !hasUsableReplay(rec.Outcomes) {
		rec.Passed = false
		rec.Reasons = append(rec.Reasons, "no usable replay case; the notes stay staged only")
	}

	if cfg.RequireImprovement && rec.CandidatePassed <= rec.BaselinePassed {
		rec.Passed = false
		rec.Reasons = append(rec.Reasons, fmt.Sprintf("no net improvement (%d -> %d)", rec.BaselinePassed, rec.CandidatePassed))
	}

	gatesDir := filepath.Join(live.Root, "gates")
	if err := os.MkdirAll(gatesDir, 0o755); err != nil {
		return rec, err
	}
	rb, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return rec, err
	}
	if err := proc.WriteFileAtomic(filepath.Join(gatesDir, cfg.RunID+".json"), append(rb, '\n'), 0o644); err != nil {
		return rec, err
	}
	return rec, nil
}

// isSafeRunID rejects path separators and dot-traversal segments in run IDs and filenames.
func isSafeRunID(id string) bool {
	if id == "" || id == "." || id == ".." {
		return false
	}
	return !strings.ContainsAny(id, `/\`) && !strings.Contains(id, "..")
}

// Apply promotes a gate-PASSED staging run into live L1 notes, taking a backup for Rollback.
func Apply(live *memory.Store, runID string) error {
	unlock, err := acquireDreamLock(live.Root)
	if err != nil {
		return err
	}
	defer unlock()
	return applyLocked(live, runID)
}

func applyLocked(live *memory.Store, runID string) error {
	if !isSafeRunID(runID) {
		return fmt.Errorf("invalid runID %q", runID)
	}
	recPath := filepath.Join(live.Root, "gates", runID+".json")
	b, err := os.ReadFile(recPath)
	if err != nil {
		return fmt.Errorf("missing gate receipt for %q: %w", runID, err)
	}
	var rec GateReceipt
	if err := json.Unmarshal(b, &rec); err != nil {
		return err
	}
	if !rec.Passed {
		return fmt.Errorf("refusing to apply run %q: gate did not pass (%v)", runID, rec.Reasons)
	}

	// Verify staged files once into memory BEFORE taking a backup, eliminating TOCTOU re-reads.
	evictedSet := make(map[string]bool, len(rec.RatchetEvicted))
	for _, id := range rec.RatchetEvicted {
		if !isSafeRunID(id) {
			return fmt.Errorf("unsafe ratchet-evicted note id %q in gate receipt", id)
		}
		evictedSet[id+".md"] = true
	}
	stagedNotesDir := filepath.Join(rec.StagingDir, "notes")
	verifiedNotes := make(map[string][]byte, len(rec.StagedHashes))
	for name, wantHash := range rec.StagedHashes {
		if !isSafeRunID(name) {
			return fmt.Errorf("unsafe staged note name %q in gate receipt", name)
		}
		nb, err := os.ReadFile(filepath.Join(stagedNotesDir, name))
		if err != nil {
			return fmt.Errorf("staged note %q missing after gate: %w", name, err)
		}
		if sha256Hex(nb) != wantHash {
			return fmt.Errorf("staged note %q changed after gate passed; re-run rsi gate", name)
		}
		verifiedNotes[name] = nb
	}
	entries, err := os.ReadDir(stagedNotesDir)
	if err != nil {
		return err
	}
	var stagedNames []string
	allRemovals := len(verifiedNotes) > 0
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".md") {
			continue
		}
		nb, approved := verifiedNotes[ent.Name()]
		if !approved {
			return fmt.Errorf("unapproved note %q added to staging after gate passed", ent.Name())
		}
		if string(nb) != removeNoteMarker {
			allRemovals = false
		}
		stagedNames = append(stagedNames, ent.Name())
	}
	sort.Strings(stagedNames)

	pureRemoval := len(rec.Outcomes) == 0 && len(rec.RemovedNotes) > 0 && len(rec.RemovedNotes) == len(rec.StagedHashes) && allRemovals
	if !pureRemoval && !hasUsableReplay(rec.Outcomes) {
		return fmt.Errorf("refusing to apply run %q: the gate receipt has no usable replay case", runID)
	}

	backupRoot := filepath.Join(live.Root, "backups", runID)
	if _, err := os.Stat(backupRoot); err == nil {
		return fmt.Errorf("backup %q already exists; refusing to overwrite original rollback snapshot", runID)
	}
	backupDir := filepath.Join(backupRoot, "notes")
	if err := os.MkdirAll(backupDir, 0o755); err != nil {
		return err
	}
	// Snapshot existing live notes.
	names, liveNotes, err := live.ListNotes()
	if err != nil {
		_ = os.RemoveAll(backupRoot)
		return err
	}
	existed := make(map[string]bool)
	for _, n := range names {
		existed[n] = true
		if err := proc.WriteFileAtomic(filepath.Join(backupDir, n), []byte(liveNotes[n]), 0o644); err != nil {
			_ = os.RemoveAll(backupRoot)
			return err
		}
	}
	eb, err := json.Marshal(existed)
	if err != nil {
		_ = os.RemoveAll(backupRoot)
		return err
	}
	if err := proc.WriteFileAtomic(filepath.Join(backupRoot, "manifest.json"), eb, 0o644); err != nil {
		_ = os.RemoveAll(backupRoot)
		return err
	}

	failWithRollback := func(cause error) error {
		if rbErr := rollbackLocked(live, runID); rbErr != nil {
			return fmt.Errorf("%w (rollback failed: %v)", cause, rbErr)
		}
		return cause
	}

	// Remove live notes evicted by Ratchet, then apply surviving verified staged notes via mandatory Rust memlint write gate.
	for _, id := range rec.RatchetEvicted {
		if err := os.Remove(filepath.Join(live.Root, "notes", id+".md")); err != nil && !os.IsNotExist(err) {
			return failWithRollback(err)
		}
	}
	var knownEpisodeIDs []string
	if eps, lerr := live.ListEpisodes(); lerr == nil {
		knownEpisodeIDs = make([]string, 0, len(eps))
		for _, ep := range eps {
			if strings.TrimSpace(ep.ID) != "" {
				knownEpisodeIDs = append(knownEpisodeIDs, ep.ID)
			}
		}
	}
	var applied, removed []string
	for _, name := range stagedNames {
		if evictedSet[name] {
			continue
		}
		nb := verifiedNotes[name]
		if string(nb) == removeNoteMarker {
			if err := os.Remove(filepath.Join(live.Root, "notes", name)); err != nil && !os.IsNotExist(err) {
				return failWithRollback(err)
			}
			removed = append(removed, name)
			continue
		}
		if _, err := live.WriteNote(strings.TrimSuffix(name, ".md"), string(nb), verify.MemoryLintConfig{
			StrictSources:   rec.StrictSources,
			KnownEpisodeIDs: knownEpisodeIDs,
		}); err != nil {
			return failWithRollback(err)
		}
		applied = append(applied, name)
	}
	if _, _, err := live.RebuildL0Index(40); err != nil {
		return failWithRollback(fmt.Errorf("rebuild L0 index after apply: %w", err))
	}
	if err := live.Reindex(); err != nil {
		return failWithRollback(fmt.Errorf("reindex live store after apply: %w", err))
	}

	// Append ledger entry.
	ledgerPath := filepath.Join(live.Root, "rsi-ledger.jsonl")
	row, err := json.Marshal(map[string]any{
		"run_id":          runID,
		"action":          "apply",
		"timestamp":       time.Now().UTC().Format(time.RFC3339),
		"applied":         applied,
		"removed":         removed,
		"ratchet_evicted": rec.RatchetEvicted,
	})
	if err != nil {
		return err
	}
	f, err := os.OpenFile(ledgerPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(row, '\n')); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// Rollback restores live L1 notes to their exact pre-Apply state for runID.
func Rollback(live *memory.Store, runID string) error {
	unlock, err := acquireDreamLock(live.Root)
	if err != nil {
		return err
	}
	defer unlock()
	return rollbackLocked(live, runID)
}

func rollbackLocked(live *memory.Store, runID string) error {
	backupRoot := filepath.Join(live.Root, "backups", runID)
	manifestBytes, err := os.ReadFile(filepath.Join(backupRoot, "manifest.json"))
	if err != nil {
		return fmt.Errorf("backup manifest missing for %q: %w", runID, err)
	}
	var existed map[string]bool
	if err := json.Unmarshal(manifestBytes, &existed); err != nil {
		return err
	}

	// Remove notes that did not exist before Apply.
	curNames, _, err := live.ListNotes()
	if err != nil {
		return err
	}
	for _, name := range curNames {
		if !existed[name] {
			if err := os.Remove(filepath.Join(live.Root, "notes", name)); err != nil && !os.IsNotExist(err) {
				return fmt.Errorf("remove post-apply note %q during rollback: %w", name, err)
			}
		}
	}
	// Restore backed-up notes.
	for name := range existed {
		b, err := os.ReadFile(filepath.Join(backupRoot, "notes", name))
		if err != nil {
			return err
		}
		if err := proc.WriteFileAtomic(filepath.Join(live.Root, "notes", name), b, 0o644); err != nil {
			return err
		}
	}
	if _, _, err := live.RebuildL0Index(40); err != nil {
		return fmt.Errorf("rebuild L0 index after rollback: %w", err)
	}
	return live.Reindex()
}
