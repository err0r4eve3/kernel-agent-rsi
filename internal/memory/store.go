package memory

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	EpisodeSchema   = "karsi-episode/v1"
	DefaultL0Lines  = 200
	DefaultL0Bytes  = 25 * 1024
	DefaultRecallK  = 5
	maxExcerptChars = 240

	// Canonical immutable episode blob filenames stored under blobs/<episode_id>/.
	BlobControlSrc   = "control.src"
	BlobCandidateSrc = "candidate.src"
	BlobChangeDiff   = "change.diff"
	BlobTraceLog     = "trace.log"
	BlobPairedJSON   = "paired.json"
	BlobProfileRaw   = "profile.raw"
)

// Episode is an immutable, append-only L2 record storing raw experimental truth.
type Episode struct {
	Schema        string            `json:"schema"`
	ID            string            `json:"id"`
	Timestamp     string            `json:"timestamp"`
	Kind          string            `json:"kind"` // experiment | incident | note_import | benchmark
	Parent        string            `json:"parent,omitempty"`
	Cases         []string          `json:"cases,omitempty"`
	Family        string            `json:"family,omitempty"`
	Verdict       string            `json:"verdict,omitempty"`
	OracleVersion string            `json:"oracle_version,omitempty"`
	PolicySHA256  string            `json:"policy_sha256,omitempty"`
	Summary       string            `json:"summary"`
	Content       string            `json:"content,omitempty"`
	Diff          string            `json:"diff,omitempty"`
	Trace         string            `json:"trace,omitempty"`
	Metadata      map[string]string `json:"metadata,omitempty"`
	RedactedCount int               `json:"redacted_count,omitempty"`
	HasPairedJSON bool              `json:"has_paired_json,omitempty"`
	BlobHashes    map[string]string `json:"blob_hashes,omitempty"`
	SHA256        string            `json:"sha256"`
}

// EpisodeInput holds mutable fields plus optional immutable blob snapshots to archive.
type EpisodeInput struct {
	ID            string
	Timestamp     string
	Kind          string
	Parent        string
	Cases         []string
	Family        string
	Verdict       string
	OracleVersion string
	PolicySHA256  string
	Summary       string
	Content       string
	ControlSrc    string
	CandidateSrc  string
	Diff          string
	Trace         string
	PairedJSON    []byte
	ProfileRaw    []byte
	Metadata      map[string]string
}

// VerifyReport summarizes integrity checks over the L2 append-only ledger.
type VerifyReport struct {
	Passed   bool     `json:"passed"`
	Total    int      `json:"total"`
	Tampered []string `json:"tampered"`
	Errors   []string `json:"errors"`
}

// SourceExcerpt carries verbatim text from an L2 episode referenced by an L1 note.
type SourceExcerpt struct {
	EpisodeID string `json:"episode_id"`
	Verdict   string `json:"verdict,omitempty"`
	Excerpt   string `json:"excerpt"`
}

// RecallHit is returned by Store.Recall with L2 provenance excerpts attached.
type RecallHit struct {
	Layer          string          `json:"layer"` // note | episode
	ID             string          `json:"id"`
	Title          string          `json:"title"`
	Score          float64         `json:"score"`
	Snippet        string          `json:"snippet"`
	Sources        []string        `json:"sources,omitempty"`
	SourceExcerpts []SourceExcerpt `json:"source_excerpts,omitempty"`
}

type noteState struct {
	size        int64
	mtime       int64
	quarantined bool
	tainted     bool
}

// NoteAudit reports the lint and quarantine outcome of one note audited by SyncNotes.
type NoteAudit struct {
	Name        string            `json:"name"`
	Quarantined bool              `json:"quarantined"`
	Tainted     bool              `json:"tainted"`
	Report      verify.LintReport `json:"report"`
}

// Store implements the 3-layer file-truth memory:
//   - L2: episodes/episodes.jsonl + episodes/blobs/<id>/ (immutable, append-only)
//   - L1: notes/<slug>.md (derived OKF notes gated by Rust memlint)
//   - L0: index.md (compact injection index gated by budget & dead links)
//   - cache/: rebuildable FTS5 SQLite index (zero CGO via modernc.org/sqlite)
type Store struct {
	Root     string
	Verifier *verify.Client
	index    searchIndex

	mu             sync.RWMutex
	noteCache      map[string]noteState
	quarantined    map[string][]verify.LintDiagnostic
	tainted        map[string]bool
	lastPolicyHash string
	lastEpCount    int

	// Separate lock for episode & paired.json caches so SyncNotes (holding s.mu) can call ListEpisodes safely.
	epMu         sync.RWMutex
	epCache      []Episode
	epByID       map[string]Episode
	epStatSize   int64
	epStatMtime  int64
	epCacheValid bool
	epDiskReads  atomic.Int64
	pairedCache  map[string]map[string]string

	holding bool
	held    []EpisodeInput
}

// Hold makes AppendEpisode keep new episodes back until the returned function writes them. Episodes that
// an earlier Hold kept back and never released are dropped. It is not safe for concurrent evaluations.
func (s *Store) Hold() (release func() error) {
	s.holding, s.held = true, nil
	return func() error {
		held := s.held
		s.holding, s.held = false, nil
		var errs []error
		for _, in := range held {
			_, err := s.AppendEpisode(in)
			errs = append(errs, err)
		}
		return errors.Join(errs...)
	}
}

// Open initializes directory structure under root and attaches a Rust verifier client.
func Open(root string, verifier *verify.Client) (*Store, error) {
	if strings.TrimSpace(root) == "" {
		return nil, errors.New("memory store root must be nonempty")
	}
	switch strings.ToLower(strings.TrimSpace(root)) {
	case "none", "off", "false", "disabled", "/dev/null":
		return nil, fmt.Errorf("memory store is disabled (%q)", root)
	}
	if verifier == nil {
		var err error
		verifier, err = verify.NewClient("")
		if err != nil {
			return nil, err
		}
	}
	for _, sub := range []string{
		"episodes",
		filepath.Join("episodes", "blobs"),
		"notes",
		"hardware",
		"cache",
		"regrades",
	} {
		if err := os.MkdirAll(filepath.Join(root, sub), 0o755); err != nil {
			return nil, err
		}
	}
	s := &Store{
		Root:        root,
		Verifier:    verifier,
		noteCache:   make(map[string]noteState),
		quarantined: make(map[string][]verify.LintDiagnostic),
		tainted:     make(map[string]bool),
	}
	idx, err := openSearchIndex(filepath.Join(root, "cache"))
	if err != nil {
		return nil, err
	}
	s.index = idx
	// Audit existing notes on open without blocking on bad files written out-of-band.
	_, _ = s.SyncNotes()
	return s, nil
}

// Close closes the underlying search index handle (does not close shared Verifier).
func (s *Store) Close() error {
	if s.index != nil {
		return s.index.Close()
	}
	return nil
}

func (s *Store) episodesPath() string {
	return filepath.Join(s.Root, "episodes", "episodes.jsonl")
}

func (s *Store) blobsDir(id string) string {
	return filepath.Join(s.Root, "episodes", "blobs", safeID(id))
}

func (s *Store) notesDir() string {
	return filepath.Join(s.Root, "notes")
}

func (s *Store) hardwareDir() string {
	return filepath.Join(s.Root, "hardware")
}

func (s *Store) l0Path() string {
	return filepath.Join(s.Root, "index.md")
}

var unsafeIDRe = regexp.MustCompile(`[^a-zA-Z0-9._-]+`)

// SafeID sanitizes an identifier into a safe single path component.
func SafeID(id string) string {
	return safeID(id)
}

func safeID(id string) string {
	clean := unsafeIDRe.ReplaceAllString(strings.TrimSpace(id), "_")
	clean = strings.Trim(clean, "._")
	if clean == "" {
		return "item"
	}
	return clean
}

func episodeIndexText(ep Episode) string {
	return strings.Join([]string{ep.ID, ep.Metadata[MetaSubmissionID], ep.Family, ep.Verdict, ep.Metadata[MetaArch], ep.Summary, ep.Content, ep.Diff, ep.Trace}, "\n")
}

func computeEpisodeHash(ep Episode) string {
	cp := ep
	cp.SHA256 = ""
	raw, _ := json.Marshal(cp)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// AppendEpisode redacts secrets via Rust, computes SHA-256, writes optional blobs,
// and strictly appends a new immutable L2 episode under an exclusive file lock.
func (s *Store) AppendEpisode(in EpisodeInput) (Episode, error) {
	id := strings.TrimSpace(in.ID)
	if id == "" {
		return Episode{}, errors.New("episode ID must be nonempty")
	}
	if s.holding {
		s.held = append(s.held, in)
		return Episode{ID: id}, nil
	}

	lockPath := filepath.Join(s.Root, "episodes", "episodes.lock")
	unlock, err := proc.LockFile(context.Background(), lockPath)
	if err != nil {
		return Episode{}, err
	}
	defer unlock()
	return s.appendEpisodeLocked(in)
}

// appendEpisodeLocked requires episodes.lock and a validated, nonempty ID.
func (s *Store) appendEpisodeLocked(in EpisodeInput) (Episode, error) {
	id := strings.TrimSpace(in.ID)
	existing, err := s.ListEpisodes()
	if err != nil {
		return Episode{}, err
	}
	safe := safeID(id)
	for _, e := range existing {
		if e.ID == id {
			return Episode{}, fmt.Errorf("episode %q already exists (L2 episodes are append-only)", id)
		}
		if safeID(e.ID) == safe {
			return Episode{}, fmt.Errorf("episode %q collides with existing episode %q on sanitized blob path %q", id, e.ID, safe)
		}
	}

	diffText := in.Diff
	if diffText == "" && (in.ControlSrc != "" || in.CandidateSrc != "") {
		diffText = UnifiedDiff("control", "candidate", in.ControlSrc, in.CandidateSrc)
	}

	// Deterministic rule-based secret redaction via Rust (never delegates to LLM).
	summary, c1, err := s.Verifier.RedactSecrets(in.Summary)
	if err != nil {
		return Episode{}, err
	}
	content, c2, err := s.Verifier.RedactSecrets(in.Content)
	if err != nil {
		return Episode{}, err
	}
	diffRedacted, c3, err := s.Verifier.RedactSecrets(diffText)
	if err != nil {
		return Episode{}, err
	}
	traceRedacted, c4, err := s.Verifier.RedactSecrets(in.Trace)
	if err != nil {
		return Episode{}, err
	}
	redactedTotal := c1 + c2 + c3 + c4

	var cleanMeta map[string]string
	if len(in.Metadata) > 0 {
		cleanMeta = make(map[string]string, len(in.Metadata))
		for k, v := range in.Metadata {
			rv, rc, err := s.Verifier.RedactSecrets(v)
			if err != nil {
				return Episode{}, err
			}
			cleanMeta[k] = rv
			redactedTotal += rc
		}
	}

	ts := in.Timestamp
	if ts == "" {
		ts = time.Now().UTC().Format(time.RFC3339)
	}
	kind := in.Kind
	if kind == "" {
		kind = "experiment"
	}

	// Persist optional immutable snapshots and record SHA-256 hashes inside the episode.
	var blobHashes map[string]string
	if in.ControlSrc != "" || in.CandidateSrc != "" || diffRedacted != "" || traceRedacted != "" || len(in.PairedJSON) > 0 || len(in.ProfileRaw) > 0 {
		bdir := s.blobsDir(id)
		if err := os.MkdirAll(bdir, 0o755); err != nil {
			return Episode{}, err
		}
		blobHashes = make(map[string]string)
		writeBlob := func(name string, data []byte) error {
			if err := proc.WriteFileAtomic(filepath.Join(bdir, name), data, 0o644); err != nil {
				return err
			}
			sum := sha256.Sum256(data)
			blobHashes[name] = hex.EncodeToString(sum[:])
			return nil
		}
		if in.ControlSrc != "" {
			red, rc, err := s.Verifier.RedactSecrets(in.ControlSrc)
			if err != nil {
				return Episode{}, err
			}
			redactedTotal += rc
			if err := writeBlob(BlobControlSrc, []byte(red)); err != nil {
				return Episode{}, err
			}
		}
		if in.CandidateSrc != "" {
			red, rc, err := s.Verifier.RedactSecrets(in.CandidateSrc)
			if err != nil {
				return Episode{}, err
			}
			redactedTotal += rc
			if err := writeBlob(BlobCandidateSrc, []byte(red)); err != nil {
				return Episode{}, err
			}
		}
		if diffRedacted != "" {
			if err := writeBlob(BlobChangeDiff, []byte(diffRedacted)); err != nil {
				return Episode{}, err
			}
		}
		if traceRedacted != "" {
			if err := writeBlob(BlobTraceLog, []byte(traceRedacted)); err != nil {
				return Episode{}, err
			}
		}
		if len(in.PairedJSON) > 0 {
			red, rc, err := s.Verifier.RedactSecrets(string(in.PairedJSON))
			if err != nil {
				return Episode{}, err
			}
			redactedTotal += rc
			if err := writeBlob(BlobPairedJSON, []byte(red)); err != nil {
				return Episode{}, err
			}
		}
		if len(in.ProfileRaw) > 0 {
			red, rc, err := s.Verifier.RedactSecrets(string(in.ProfileRaw))
			if err != nil {
				return Episode{}, err
			}
			redactedTotal += rc
			if err := writeBlob(BlobProfileRaw, []byte(red)); err != nil {
				return Episode{}, err
			}
		}
	}

	ep := Episode{
		Schema:        EpisodeSchema,
		ID:            id,
		Timestamp:     ts,
		Kind:          kind,
		Parent:        in.Parent,
		Cases:         in.Cases,
		Family:        in.Family,
		Verdict:       in.Verdict,
		OracleVersion: in.OracleVersion,
		PolicySHA256:  in.PolicySHA256,
		Summary:       summary,
		Content:       content,
		Diff:          diffRedacted,
		Trace:         traceRedacted,
		Metadata:      cleanMeta,
		RedactedCount: redactedTotal,
		HasPairedJSON: len(in.PairedJSON) > 0,
		BlobHashes:    blobHashes,
	}
	ep.SHA256 = computeEpisodeHash(ep)

	line, err := json.Marshal(ep)
	if err != nil {
		return Episode{}, err
	}
	f, err := os.OpenFile(s.episodesPath(), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return Episode{}, err
	}
	if _, err := f.Write(append(line, '\n')); err != nil {
		_ = f.Close()
		return Episode{}, err
	}
	if err := f.Close(); err != nil {
		return Episode{}, err
	}

	// Keep generation cache warm after append without re-parsing episodes.jsonl.
	if fi, serr := os.Stat(s.episodesPath()); serr == nil {
		s.epMu.Lock()
		if s.epCacheValid {
			s.epCache = append(s.epCache, ep)
			if s.epByID == nil {
				s.epByID = make(map[string]Episode, len(s.epCache))
			}
			s.epByID[ep.ID] = ep
			s.epStatSize = fi.Size()
			s.epStatMtime = fi.ModTime().UnixNano()
		} else {
			s.epCacheValid = false
		}
		if s.pairedCache != nil {
			delete(s.pairedCache, ep.ID)
		}
		s.epMu.Unlock()
	} else {
		s.epMu.Lock()
		s.epCacheValid = false
		s.epMu.Unlock()
	}

	if s.index != nil {
		docText := episodeIndexText(ep)
		if err := s.index.Upsert("episode", ep.ID, ep.Summary, docText, nil); err != nil {
			return ep, err
		}
	}
	return ep, nil
}

// ListEpisodes returns all L2 episodes in append order, using a size+mtime generation cache
// to avoid repeated O(N) JSONL scans inside tight search loops.
func (s *Store) ListEpisodes() ([]Episode, error) {
	path := s.episodesPath()
	fi, err := os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		s.epMu.Lock()
		s.epCache = nil
		s.epByID = nil
		s.epStatSize = 0
		s.epStatMtime = 0
		s.epCacheValid = true
		s.epMu.Unlock()
		return nil, nil
	}
	if err != nil {
		return nil, err
	}

	sz := fi.Size()
	mt := fi.ModTime().UnixNano()
	s.epMu.RLock()
	if s.epCacheValid && s.epStatSize == sz && s.epStatMtime == mt {
		cp := make([]Episode, len(s.epCache))
		copy(cp, s.epCache)
		s.epMu.RUnlock()
		return cp, nil
	}
	s.epMu.RUnlock()

	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()

	s.epDiskReads.Add(1)
	var out []Episode
	byID := make(map[string]Episode)
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var ep Episode
		if err := json.Unmarshal([]byte(line), &ep); err != nil {
			return nil, fmt.Errorf("corrupt episode JSONL line: %w", err)
		}
		out = append(out, ep)
		byID[ep.ID] = ep
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}

	s.epMu.Lock()
	s.epCache = out
	s.epByID = byID
	s.epStatSize = sz
	s.epStatMtime = mt
	s.epCacheValid = true
	s.epMu.Unlock()

	cp := make([]Episode, len(out))
	copy(cp, out)
	return cp, nil
}

// GetEpisode looks up a single L2 episode by ID using the generation cache.
func (s *Store) GetEpisode(id string) (Episode, bool, error) {
	if _, err := s.ListEpisodes(); err != nil {
		return Episode{}, false, err
	}
	s.epMu.RLock()
	ep, ok := s.epByID[id]
	s.epMu.RUnlock()
	return ep, ok, nil
}

// KnownEpisodeIDs returns all L2 episode IDs for memlint provenance checks.
func (s *Store) KnownEpisodeIDs() ([]string, error) {
	eps, err := s.ListEpisodes()
	if err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(eps))
	for _, ep := range eps {
		ids = append(ids, ep.ID)
	}
	return ids, nil
}

// VerifyEpisodes validates the SHA-256 hash of every L2 episode record.
func (s *Store) VerifyEpisodes() (VerifyReport, error) {
	f, err := os.Open(s.episodesPath())
	if errors.Is(err, os.ErrNotExist) {
		return VerifyReport{Passed: true}, nil
	}
	if err != nil {
		return VerifyReport{}, err
	}
	defer f.Close()

	rep := VerifyReport{Passed: true}
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		rep.Total++
		var ep Episode
		if err := json.Unmarshal([]byte(line), &ep); err != nil {
			rep.Passed = false
			rep.Errors = append(rep.Errors, fmt.Sprintf("line %d: invalid JSON (%v)", lineNo, err))
			continue
		}
		expected := computeEpisodeHash(ep)
		if ep.SHA256 != expected {
			rep.Passed = false
			rep.Tampered = append(rep.Tampered, ep.ID)
			continue
		}
		// Verify integrity of archived immutable blobs as well.
		for name, wantHash := range ep.BlobHashes {
			b, err := os.ReadFile(filepath.Join(s.blobsDir(ep.ID), name))
			if err != nil {
				rep.Passed = false
				rep.Tampered = append(rep.Tampered, ep.ID+":"+name)
				continue
			}
			sum := sha256.Sum256(b)
			if hex.EncodeToString(sum[:]) != wantHash {
				rep.Passed = false
				rep.Tampered = append(rep.Tampered, ep.ID+":"+name)
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return rep, err
	}
	return rep, nil
}

// DiffEpisodes returns a unified diff between two archived episodes' candidate snapshots (or content).
func (s *Store) DiffEpisodes(idA, idB string) (string, error) {
	readSnap := func(id string) (string, error) {
		candPath := filepath.Join(s.blobsDir(id), BlobCandidateSrc)
		if b, err := os.ReadFile(candPath); err == nil {
			return string(b), nil
		}
		ep, ok, err := s.GetEpisode(id)
		if err != nil {
			return "", err
		}
		if !ok {
			return "", fmt.Errorf("episode %q not found", id)
		}
		if ep.Content != "" {
			return ep.Content, nil
		}
		return ep.Summary, nil
	}
	a, err := readSnap(idA)
	if err != nil {
		return "", err
	}
	b, err := readSnap(idB)
	if err != nil {
		return "", err
	}
	return UnifiedDiff(idA, idB, a, b), nil
}

// WriteNote validates an L1 Markdown note through Rust `memlint` and provenance
// warnings before writing. Any error-level diagnostic blocks the write and
// returns both the LintReport and an error.
func (s *Store) WriteNote(slug, content string, cfg verify.MemoryLintConfig) (verify.LintReport, error) {
	eps, err := s.ListEpisodes()
	if err != nil {
		return verify.LintReport{}, err
	}
	epMap := make(map[string]Episode, len(eps))
	ids := make([]string, 0, len(eps))
	for _, ep := range eps {
		epMap[ep.ID] = ep
		ids = append(ids, ep.ID)
	}
	if len(cfg.KnownEpisodeIDs) == 0 {
		if len(ids) == 0 {
			// Ensure Rust memlint still flags fabricated `sources:` when the L2 store is empty.
			cfg.KnownEpisodeIDs = []string{"__empty_store_no_episodes__"}
		} else {
			cfg.KnownEpisodeIDs = ids
		}
	}
	cfg.IsL0Index = false

	report, err := s.Verifier.LintMemory(content, cfg)
	if err != nil {
		return verify.LintReport{}, err
	}
	name := safeID(strings.TrimSuffix(slug, ".md")) + ".md"
	policy, _ := s.Policy()
	_, peers, _ := s.ListNotes()
	extra := checkNoteProvenance(name, content, epMap, peers, policy)
	mergeDiagnostics(&report, extra)
	if !report.Passed || report.ErrorCount > 0 {
		return report, fmt.Errorf("memlint blocked note %q (%d error(s))", slug, report.ErrorCount)
	}

	unlock, err := proc.LockFile(context.Background(), filepath.Join(s.notesDir(), "notes.lock"))
	if err != nil {
		return report, err
	}
	defer unlock()

	target := filepath.Join(s.notesDir(), name)
	if err := proc.WriteFileAtomic(target, []byte(content), 0o644); err != nil {
		return report, err
	}
	if s.index != nil {
		srcs := parseSourcesFrontmatter(content)
		title := extractNoteTitle(name, content)
		if err := s.index.Upsert("note", name, title, content, srcs); err != nil {
			return report, err
		}
	}
	tainted := hasRule(extra, RuleSourceTaint)
	fi, statErr := os.Stat(target)
	s.mu.Lock()
	if s.noteCache == nil {
		s.noteCache = make(map[string]noteState)
	}
	if s.quarantined == nil {
		s.quarantined = make(map[string][]verify.LintDiagnostic)
	}
	if s.tainted == nil {
		s.tainted = make(map[string]bool)
	}
	delete(s.quarantined, name)
	if tainted {
		s.tainted[name] = true
	} else {
		delete(s.tainted, name)
	}
	if statErr == nil {
		s.noteCache[name] = noteState{
			size:        fi.Size(),
			mtime:       fi.ModTime().UnixNano(),
			quarantined: false,
			tainted:     tainted,
		}
	}
	s.lastPolicyHash = s.policyHash()
	s.lastEpCount = len(eps)
	s.mu.Unlock()
	return report, nil
}

// SyncNotes audits new, changed, previously flagged, or policy/episode-affected
// notes on disk. Invalid notes stay on disk but are quarantined (removed from
// the search index and excluded from index.md) until repaired.
func (s *Store) SyncNotes() ([]NoteAudit, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.noteCache == nil {
		s.noteCache = make(map[string]noteState)
	}
	if s.quarantined == nil {
		s.quarantined = make(map[string][]verify.LintDiagnostic)
	}
	if s.tainted == nil {
		s.tainted = make(map[string]bool)
	}

	eps, err := s.ListEpisodes()
	if err != nil {
		return nil, err
	}
	pHash := s.policyHash()
	policyChanged := pHash != s.lastPolicyHash
	epCountChanged := len(eps) != s.lastEpCount

	entries, err := os.ReadDir(s.notesDir())
	if errors.Is(err, os.ErrNotExist) {
		entries = nil
	} else if err != nil {
		return nil, err
	}

	type diskNote struct {
		name  string
		size  int64
		mtime int64
	}
	present := make(map[string]bool, len(entries))
	var toCheck []diskNote
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".md") {
			continue
		}
		name := ent.Name()
		present[name] = true
		fi, err := ent.Info()
		if err != nil {
			continue
		}
		st, seen := s.noteCache[name]
		changed := !seen || st.size != fi.Size() || st.mtime != fi.ModTime().UnixNano()
		if changed || policyChanged || epCountChanged || st.quarantined || st.tainted {
			toCheck = append(toCheck, diskNote{
				name:  name,
				size:  fi.Size(),
				mtime: fi.ModTime().UnixNano(),
			})
		}
	}

	var audits []NoteAudit
	if len(toCheck) > 0 {
		epMap := make(map[string]Episode, len(eps))
		ids := make([]string, 0, len(eps))
		for _, ep := range eps {
			epMap[ep.ID] = ep
			ids = append(ids, ep.ID)
		}
		knownIDs := ids
		if len(knownIDs) == 0 {
			knownIDs = []string{"__empty_store_no_episodes__"}
		}
		policy, _ := s.Policy()
		_, peers, _ := s.ListNotes()
		for _, dn := range toCheck {
			raw, ok := peers[dn.name]
			if !ok {
				b, rerr := os.ReadFile(filepath.Join(s.notesDir(), dn.name))
				if rerr != nil {
					continue
				}
				raw = string(b)
			}
			rep, lerr := s.Verifier.LintMemory(raw, verify.MemoryLintConfig{
				KnownEpisodeIDs: knownIDs,
				IsL0Index:       false,
			})
			if lerr != nil {
				continue
			}
			extra := checkNoteProvenance(dn.name, raw, epMap, peers, policy)
			mergeDiagnostics(&rep, extra)

			q := !rep.Passed || rep.ErrorCount > 0
			tainted := !q && hasRule(extra, RuleSourceTaint)
			if q {
				s.quarantined[dn.name] = append([]verify.LintDiagnostic(nil), rep.Diagnostics...)
				delete(s.tainted, dn.name)
				if s.index != nil {
					_ = s.index.Delete("note", dn.name)
				}
			} else {
				delete(s.quarantined, dn.name)
				if tainted {
					s.tainted[dn.name] = true
				} else {
					delete(s.tainted, dn.name)
				}
				if s.index != nil {
					srcs := parseSourcesFrontmatter(raw)
					title := extractNoteTitle(dn.name, raw)
					_ = s.index.Upsert("note", dn.name, title, raw, srcs)
				}
			}
			s.noteCache[dn.name] = noteState{
				size:        dn.size,
				mtime:       dn.mtime,
				quarantined: q,
				tainted:     tainted,
			}
			audits = append(audits, NoteAudit{
				Name:        dn.name,
				Quarantined: q,
				Tainted:     tainted,
				Report:      rep,
			})
		}
	}

	// Remove deleted notes from cache and search index.
	for name := range s.noteCache {
		if !present[name] {
			delete(s.noteCache, name)
			delete(s.quarantined, name)
			delete(s.tainted, name)
			if s.index != nil {
				_ = s.index.Delete("note", name)
			}
		}
	}
	if s.index != nil {
		for _, name := range s.index.Keys("note") {
			if !present[name] {
				_ = s.index.Delete("note", name)
			}
		}
	}

	s.lastPolicyHash = pHash
	s.lastEpCount = len(eps)
	return audits, nil
}

// ListNotes returns all L1 note filenames and their contents sorted by name.
func (s *Store) ListNotes() ([]string, map[string]string, error) {
	entries, err := os.ReadDir(s.notesDir())
	if errors.Is(err, os.ErrNotExist) {
		return nil, map[string]string{}, nil
	}
	if err != nil {
		return nil, nil, err
	}
	var names []string
	contents := make(map[string]string)
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".md") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(s.notesDir(), ent.Name()))
		if err != nil {
			return nil, nil, err
		}
		names = append(names, ent.Name())
		contents[ent.Name()] = string(b)
	}
	sort.Strings(names)
	return names, contents, nil
}

// WriteL0Index validates index.md against budget and dead-link rules via Rust memlint.
func (s *Store) WriteL0Index(content string, maxLines, maxBytes int) (verify.LintReport, error) {
	if maxLines <= 0 {
		maxLines = DefaultL0Lines
	}
	if maxBytes <= 0 {
		maxBytes = DefaultL0Bytes
	}
	names, _, err := s.ListNotes()
	if err != nil {
		return verify.LintReport{}, err
	}
	cfg := verify.MemoryLintConfig{
		IsL0Index:         true,
		L0MaxLines:        maxLines,
		L0MaxBytes:        maxBytes,
		ExistingNoteFiles: names,
	}
	report, err := s.Verifier.LintMemory(content, cfg)
	if err != nil {
		return verify.LintReport{}, err
	}
	if !report.Passed || report.ErrorCount > 0 {
		return report, fmt.Errorf("memlint blocked L0 index (%d error(s))", report.ErrorCount)
	}
	if err := proc.WriteFileAtomic(s.l0Path(), []byte(content), 0o644); err != nil {
		return report, err
	}
	return report, nil
}

// RebuildL0Index builds a compact L0 index from active L1 notes (capped to maxLines).
// Deprecated, quarantined, and external-tainted (ML13) notes are excluded.
func (s *Store) RebuildL0Index(maxLines int) (string, verify.LintReport, error) {
	if maxLines <= 0 {
		maxLines = 40
	}
	_, _ = s.SyncNotes()
	names, contents, err := s.ListNotes()
	if err != nil {
		return "", verify.LintReport{}, err
	}
	s.mu.RLock()
	lines := []string{"# Memory Index (L0)", ""}
	for _, name := range names {
		if len(lines) >= maxLines {
			break
		}
		if _, isQ := s.quarantined[name]; isQ {
			continue
		}
		if s.tainted[name] {
			continue
		}
		body := contents[name]
		if strings.Contains(strings.ToLower(body), "status: deprecated") {
			continue
		}
		title := extractNoteTitle(name, body)
		lines = append(lines, fmt.Sprintf("- [%s](%s)", title, name))
	}
	s.mu.RUnlock()
	content := strings.Join(lines, "\n") + "\n"
	rep, err := s.WriteL0Index(content, maxLines, DefaultL0Bytes)
	return content, rep, err
}

// Reindex wipes and rebuilds the search cache purely from file-truth L1/L2 files.
// Notes that fail memlint stay quarantined out of the rebuilt search index.
func (s *Store) Reindex() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.index != nil {
		_ = s.index.Close()
		s.index = nil
	}
	cacheDir := filepath.Join(s.Root, "cache")
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return err
	}
	// Replace only the index payload without unlinking the directory or flock file.
	_ = os.Remove(filepath.Join(cacheDir, "bm25-index.json"))
	idx, err := openSearchIndex(cacheDir)
	if err != nil {
		return err
	}
	s.index = idx

	eps, err := s.ListEpisodes()
	if err != nil {
		return err
	}
	for _, ep := range eps {
		docText := episodeIndexText(ep)
		if err := s.index.Upsert("episode", ep.ID, ep.Summary, docText, nil); err != nil {
			return err
		}
	}
	if hps, herr := s.ListHardwareProfiles(DiscoverPublicHardwareDir("")); herr == nil {
		for _, hp := range hps {
			if err := s.index.Upsert("hardware", hp.ID, hardwareIndexTitle(hp), hardwareIndexText(hp), hardwareEpisodeSources(hp)); err != nil {
				return err
			}
		}
	}

	s.noteCache = make(map[string]noteState)
	s.quarantined = make(map[string][]verify.LintDiagnostic)
	s.tainted = make(map[string]bool)
	s.lastPolicyHash = ""
	s.lastEpCount = -1

	// Unlock before SyncNotes because SyncNotes acquires s.mu internally.
	s.mu.Unlock()
	_, err = s.SyncNotes()
	s.mu.Lock()
	return err
}

// Recall searches L1 notes and L2 episodes, attaching verbatim L2 source excerpts to L1 hits.
func (s *Store) Recall(query string, limit int) ([]RecallHit, error) {
	return s.RecallForArch(query, limit, "")
}

// RecallForArch searches L1 notes, L2 episodes, and hardware profiles scoped to arch (when non-empty).
// Foreign hardware profile documents are filtered out so cross-arch noise never crowds out relevant records.
func (s *Store) RecallForArch(query string, limit int, arch string) ([]RecallHit, error) {
	if limit <= 0 {
		limit = DefaultRecallK
	}
	if s.index == nil {
		if err := s.Reindex(); err != nil {
			return nil, err
		}
	} else {
		_, _ = s.SyncNotes()
	}
	eps, err := s.ListEpisodes()
	if err != nil {
		return nil, err
	}
	old := supersededIDs(eps)
	searchLimit := limit*3 + len(old)
	found, err := s.index.Search(query, searchLimit)
	if err != nil {
		return nil, err
	}
	archTrim := strings.TrimSpace(arch)
	canonArch := ""
	if archTrim != "" {
		canonArch = strings.ToLower(verify.CanonicalArchTag(archTrim))
	}
	hits := found[:0]
	for _, h := range found {
		if len(hits) >= limit {
			break
		}
		if h.Layer == "episode" && old[h.ID] {
			continue
		}
		if archTrim != "" && h.Layer == "hardware" {
			idLow := strings.ToLower(h.ID)
			if !verify.SameArch(h.ID, archTrim) && (canonArch == "" || !strings.Contains(idLow, canonArch)) {
				continue
			}
		}
		hits = append(hits, h)
	}
	epMap := make(map[string]Episode, len(eps))
	for _, ep := range eps {
		epMap[ep.ID] = ep
	}
	for i := range hits {
		if hits[i].Layer == "episode" {
			if ep, ok := epMap[hits[i].ID]; ok {
				hits[i].Snippet = formatEpisodeRecallSnippet(ep, 420)
			}
			continue
		}
		if hits[i].Layer != "note" || len(hits[i].Sources) == 0 {
			continue
		}
		for _, sid := range hits[i].Sources {
			ep, ok := epMap[sid]
			if !ok {
				continue
			}
			raw := ep.Summary
			if ep.Content != "" {
				raw = ep.Summary + " | " + ep.Content
			}
			if len([]rune(raw)) > maxExcerptChars {
				raw = string([]rune(raw)[:maxExcerptChars]) + "…"
			}
			hits[i].SourceExcerpts = append(hits[i].SourceExcerpts, SourceExcerpt{
				EpisodeID: ep.ID,
				Verdict:   ep.Verdict,
				Excerpt:   raw,
			})
		}
	}
	return hits, nil
}

func formatEpisodeRecallSnippet(ep Episode, maxRunes int) string {
	var hdr []string
	if a := strings.TrimSpace(ep.Metadata[MetaArch]); a != "" {
		hdr = append(hdr, "arch="+a)
	}
	if f := strings.TrimSpace(ep.Family); f != "" {
		hdr = append(hdr, "family="+f)
	}
	if v := strings.TrimSpace(ep.Verdict); v != "" {
		hdr = append(hdr, "verdict="+v)
	}
	var sb strings.Builder
	if len(hdr) > 0 {
		sb.WriteString("[")
		sb.WriteString(strings.Join(hdr, " "))
		sb.WriteString("] ")
	}
	sb.WriteString(strings.TrimSpace(ep.Summary))
	if hyp := strings.TrimSpace(ep.Content); hyp != "" {
		flat := strings.Join(strings.Fields(hyp), " ")
		sb.WriteString(" | ")
		sb.WriteString(flat)
	} else if d := strings.TrimSpace(ep.Diff); d != "" {
		flat := strings.Join(strings.Fields(d), " ")
		sb.WriteString(" | ")
		sb.WriteString(flat)
	}
	res := sb.String()
	if maxRunes > 0 && len([]rune(res)) > maxRunes {
		return string([]rune(res)[:maxRunes]) + "…"
	}
	return res
}

// SearchBackend reports the active cache backend name ("sqlite-fts5" or "bm25-memory").
func (s *Store) SearchBackend() string {
	if s.index == nil {
		return "none"
	}
	return s.index.Backend()
}

func parseSourcesFrontmatter(content string) []string {
	lines := strings.Split(content, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return nil
	}
	var out []string
	inSources := false
	for _, line := range lines[1:] {
		t := strings.TrimSpace(line)
		if t == "---" {
			break
		}
		if inSources {
			if strings.HasPrefix(t, "- ") {
				id := strings.Trim(strings.TrimSpace(strings.TrimPrefix(t, "- ")), `"'`)
				if id != "" {
					out = append(out, id)
				}
				continue
			}
			inSources = false
		}
		if strings.HasPrefix(t, "sources:") {
			val := strings.TrimSpace(strings.TrimPrefix(t, "sources:"))
			if val == "" {
				inSources = true
			} else if strings.HasPrefix(val, "[") && strings.HasSuffix(val, "]") {
				for _, part := range strings.Split(val[1:len(val)-1], ",") {
					id := strings.Trim(strings.TrimSpace(part), `"'`)
					if id != "" {
						out = append(out, id)
					}
				}
			} else {
				out = append(out, strings.Trim(val, `"'`))
			}
		}
	}
	return out
}

func extractNoteTitle(filename, content string) string {
	inFM := false
	for i, line := range strings.Split(content, "\n") {
		t := strings.TrimSpace(line)
		if i == 0 && t == "---" {
			inFM = true
			continue
		}
		if inFM {
			if t == "---" {
				inFM = false
			}
			continue
		}
		if strings.HasPrefix(t, "# ") {
			return strings.TrimSpace(strings.TrimPrefix(t, "# "))
		}
		if t != "" {
			if len([]rune(t)) > 60 {
				return string([]rune(t)[:60]) + "…"
			}
			return t
		}
	}
	return strings.TrimSuffix(filename, ".md")
}
