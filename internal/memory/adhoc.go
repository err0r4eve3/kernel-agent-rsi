package memory

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// AdHocNoteInput describes one append-only note submitted by a user or front-stage session.
// Ad-hoc notes are quarantined in ad_hoc/ until Dream consolidates them into live notes/.
type AdHocNoteInput struct {
	Slug       string `json:"slug"`
	Summary    string `json:"summary,omitempty"`
	Content    string `json:"content"`
	Arch       string `json:"arch,omitempty"`
	Task       string `json:"task,omitempty"`
	Family     string `json:"family,omitempty"`
	CampaignID string `json:"campaign_id,omitempty"`
}

// AdHocNote represents a persisted append-only note file paired with an immutable L2 episode.
type AdHocNote struct {
	FileName  string `json:"file_name"`
	EpisodeID string `json:"episode_id"`
	Slug      string `json:"slug"`
	Timestamp string `json:"timestamp"`
	Arch      string `json:"arch,omitempty"`
	Task      string `json:"task,omitempty"`
	Family    string `json:"family,omitempty"`
	Summary   string `json:"summary"`
	Content   string `json:"content"`
}

func (s *Store) adHocDir() string {
	return filepath.Join(s.Root, "ad_hoc")
}

// AppendAdHocNote redacts secrets, rejects security-downgrade content (ML02) via Rust memlint,
// appends a paired immutable L2 note_import episode, and writes an append-only Markdown file
// under ad_hoc/. It is allowed even when note-writer=dream because live notes/ is untouched.
func (s *Store) AppendAdHocNote(in AdHocNoteInput) (AdHocNote, error) {
	body := strings.TrimSpace(in.Content)
	if body == "" {
		return AdHocNote{}, errors.New("ad-hoc note content must be nonempty")
	}
	slug := strings.ToLower(SafeID(in.Slug))
	if slug == "" || slug == "item" {
		slug = "note"
	}
	if len(slug) > 64 {
		// byte-cut: SafeID keeps ASCII only
		slug = strings.Trim(slug[:64], "-._")
	}

	summary := strings.TrimSpace(in.Summary)
	if summary == "" {
		first, _, _ := strings.Cut(body, "\n")
		summary = strings.TrimSpace(strings.TrimLeft(first, "# "))
		if len([]rune(summary)) > 160 {
			summary = string([]rune(summary)[:160])
		}
	}
	summary = strings.ReplaceAll(strings.ReplaceAll(summary, "\r", " "), "\n", " ")

	arch := strings.TrimSpace(in.Arch)
	task := CanonicalTaskName(in.Task)
	family := strings.TrimSpace(in.Family)
	if family == "" {
		family = "general"
	}

	// Secret redaction before linting/persisting.
	cleanSummary, _, err := s.Verifier.RedactSecrets(summary)
	if err != nil {
		return AdHocNote{}, err
	}
	cleanBody, _, err := s.Verifier.RedactSecrets(body)
	if err != nil {
		return AdHocNote{}, err
	}

	// Run Rust memlint to reject ML02 security-downgrade instructions before writing.
	checkDoc := fmt.Sprintf("---\nverified: %s\n---\n\n# %s\n\n%s\n", time.Now().UTC().Format("2006-01-02"), cleanSummary, cleanBody)
	rep, err := s.Verifier.LintMemory(checkDoc, verify.MemoryLintConfig{StrictSources: false})
	if err != nil {
		return AdHocNote{}, err
	}
	for _, d := range rep.Diagnostics {
		if d.RuleID == "ML02" || strings.EqualFold(d.Severity, "error") {
			return AdHocNote{}, fmt.Errorf("memlint blocked ad-hoc note (%s): %s", d.RuleID, d.Message)
		}
	}

	if err := os.MkdirAll(s.adHocDir(), 0o755); err != nil {
		return AdHocNote{}, err
	}
	unlock, err := proc.LockFile(context.Background(), filepath.Join(s.adHocDir(), "ad_hoc.lock"))
	if err != nil {
		return AdHocNote{}, err
	}
	defer unlock()

	now := time.Now().UTC()
	ts := now.Format(time.RFC3339)
	stamp := now.Format("2006-01-02T15-04-05")
	fileName := fmt.Sprintf("%s-%s.md", stamp, slug)
	epID := fmt.Sprintf("adhoc-%s-%s", stamp, slug)
	// Avoid same-second slug collision cleanly.
	for i := 2; ; i++ {
		if _, statErr := os.Stat(filepath.Join(s.adHocDir(), fileName)); errors.Is(statErr, os.ErrNotExist) {
			break
		}
		fileName = fmt.Sprintf("%s-%s-%d.md", stamp, slug, i)
		epID = fmt.Sprintf("adhoc-%s-%s-%d", stamp, slug, i)
	}

	meta := map[string]string{
		MetaNoteOrigin: "ad_hoc",
	}
	if arch != "" {
		meta[MetaArch] = arch
	}
	if task != "" {
		meta[MetaTask] = task
	}
	if cid := strings.TrimSpace(in.CampaignID); cid != "" {
		meta[MetaCampaignID] = cid
	}

	if _, err := s.AppendEpisode(EpisodeInput{
		ID:        epID,
		Timestamp: ts,
		Kind:      "note_import",
		Family:    family,
		Verdict:   "OBSERVATION",
		Summary:   cleanSummary,
		Content:   cleanBody,
		Metadata:  meta,
	}); err != nil {
		return AdHocNote{}, err
	}

	var fm strings.Builder
	fm.WriteString("---\n")
	fm.WriteString("episode_id: " + epID + "\n")
	fm.WriteString("created_at: " + ts + "\n")
	fm.WriteString("slug: " + slug + "\n")
	fm.WriteString("family: " + family + "\n")
	if arch != "" {
		fm.WriteString("arch: " + arch + "\n")
	}
	if task != "" {
		fm.WriteString("task: " + task + "\n")
	}
	fm.WriteString("summary: " + cleanSummary + "\n")
	fm.WriteString("origin: ad_hoc\n")
	fm.WriteString("---\n\n")
	fm.WriteString(cleanBody + "\n")

	if err := proc.WriteFileAtomic(filepath.Join(s.adHocDir(), fileName), []byte(fm.String()), 0o644); err != nil {
		return AdHocNote{}, err
	}

	return AdHocNote{
		FileName:  fileName,
		EpisodeID: epID,
		Slug:      slug,
		Timestamp: ts,
		Arch:      arch,
		Task:      task,
		Family:    family,
		Summary:   cleanSummary,
		Content:   cleanBody,
	}, nil
}

// ListAdHocNotes returns all append-only ad-hoc notes sorted chronologically by filename.
func (s *Store) ListAdHocNotes() ([]AdHocNote, error) {
	entries, err := os.ReadDir(s.adHocDir())
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var names []string
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".md") {
			continue
		}
		names = append(names, ent.Name())
	}
	out := make([]AdHocNote, 0, len(names))
	for _, name := range names {
		raw, err := os.ReadFile(filepath.Join(s.adHocDir(), name))
		if err != nil {
			continue
		}
		out = append(out, parseAdHocNote(name, string(raw)))
	}
	return out, nil
}

func parseAdHocNote(fileName, raw string) AdHocNote {
	note := AdHocNote{FileName: fileName}
	fmFields, body := splitFrontmatterFields(raw)
	note.EpisodeID = fmFields["episode_id"]
	note.Timestamp = fmFields["created_at"]
	note.Slug = fmFields["slug"]
	note.Arch = fmFields["arch"]
	note.Task = fmFields["task"]
	note.Family = fmFields["family"]
	note.Summary = fmFields["summary"]
	note.Content = strings.TrimSpace(body)
	if note.Summary == "" {
		first, _, _ := strings.Cut(note.Content, "\n")
		note.Summary = strings.TrimSpace(first)
	}
	return note
}

func splitFrontmatterFields(content string) (map[string]string, string) {
	fields := make(map[string]string)
	lines := strings.Split(content, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return fields, content
	}
	for i := 1; i < len(lines); i++ {
		t := strings.TrimSpace(lines[i])
		if t == "---" {
			return fields, strings.Join(lines[i+1:], "\n")
		}
		if k, v, ok := strings.Cut(t, ":"); ok {
			key := strings.ToLower(strings.TrimSpace(k))
			val := strings.Trim(strings.TrimSpace(v), `"'`)
			if key != "" && val != "" {
				fields[key] = val
			}
		}
	}
	return fields, content
}
