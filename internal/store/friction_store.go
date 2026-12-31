package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Who saw a friction.
const (
	FrictionEngine = "engine"
	FrictionAgent  = "agent"
)

// FrictionKinds are the categories of the claude-rsi friction log, so both logs can be read together.
var FrictionKinds = []string{"tool-failure", "missing-capability", "wasted-effort", "ambiguous-instruction",
	"rule-conflict", "hook-false-positive", "other"}

var frictionKindAliases = map[string]string{
	"bug":             "tool-failure",
	"tool_bug":        "tool-failure",
	"report_bug":      "tool-failure",
	"report_issue":    "tool-failure",
	"feature":         "missing-capability",
	"request_feature": "missing-capability",
	"capability_gap":  "missing-capability",
	"send_feedback":   "missing-capability",
	"工具故障":            "tool-failure",
	"能力缺口":            "missing-capability",
	"白费功夫":            "wasted-effort",
	"指令歧义":            "ambiguous-instruction",
	"规则冲突":            "rule-conflict",
	"hook误拦":          "hook-false-positive",
	"其他":              "other",
}

// NormalizeFrictionKind implements Never-Reject classification: common aliases map to canonical
// FrictionKinds, while any unknown enum value falls back to "other" and preserves rawKind.
func NormalizeFrictionKind(raw string) (kind, rawKind string) {
	trimmed := strings.TrimSpace(raw)
	lower := strings.ToLower(trimmed)
	if lower == "" {
		return "other", ""
	}
	if slices.Contains(FrictionKinds, lower) {
		return lower, ""
	}
	if mapped, ok := frictionKindAliases[lower]; ok {
		return mapped, ""
	}
	return "other", verify.ClipHead(trimmed, 80)
}

// DefaultFrictionAltitude maps a friction kind/signature to TeamRetro's recommended fix altitude.
func DefaultFrictionAltitude(kind, signature string) string {
	switch {
	case strings.HasPrefix(signature, "t0-repeat") || kind == "hook-false-positive":
		return "hook_guard"
	case kind == "tool-failure" || kind == "missing-capability" || kind == "wasted-effort" ||
		strings.HasPrefix(signature, "slow-failure") || strings.HasPrefix(signature, "quick-score-flip") ||
		strings.HasPrefix(signature, "noisy-timing") || strings.HasPrefix(signature, "infra"):
		return "tool_code"
	case kind == "rule-conflict" || kind == "ambiguous-instruction":
		return "skill_prompt"
	default:
		return "doc"
	}
}

// Friction is one workflow problem of a campaign. Repeats with the same signature share one row.
type Friction struct {
	ID            int64    `json:"id"`
	CampaignID    string   `json:"campaign,omitempty"`
	Source        string   `json:"source"`
	Kind          string   `json:"kind"`
	RawKind       string   `json:"raw_kind,omitempty"`
	PatternKey    string   `json:"pattern_key,omitempty"`
	Signature     string   `json:"signature"`
	Tool          string   `json:"tool,omitempty"`
	Text          string   `json:"text"`
	Evidence      string   `json:"evidence,omitempty"`
	WhatITried    string   `json:"what_i_tried,omitempty"`
	Workaround    string   `json:"workaround,omitempty"`
	AboutID       int64    `json:"about,omitempty"` // the engine friction that this report explains
	Submissions   []string `json:"submissions,omitempty"`
	Hits          int64    `json:"hits"`
	Status        string   `json:"status"`
	Resolution    string   `json:"resolution,omitempty"`
	FirstSeen     string   `json:"first_seen"`
	LastSeen      string   `json:"last_seen"`
	ResolvedAt    string   `json:"resolved_at,omitempty"`
	CrossCampaign bool     `json:"cross_campaign,omitempty"` // derived during cross-campaign recurring aggregation
}

const maxFrictionText = 2000 // bytes of text and of evidence

var (
	frictionQuoted    = regexp.MustCompile("\"[^\"]*\"|'[^']*'|`[^`]*`")
	frictionList      = regexp.MustCompile(`\[[^\[\]]*\]`)
	frictionPath      = regexp.MustCompile(`(?:[A-Za-z]:)?(?:[\w.~-]*[/\\])+[\w.~-]*`)
	frictionNumber    = regexp.MustCompile(`\b[0-9a-fA-F]{8,}\b|\d+(?:\.\d+)?`)
	frictionSpace     = regexp.MustCompile(`\s+`)
	frictionPatternRe = regexp.MustCompile(`^[a-z][a-z0-9-]{0,31}\.[a-z][a-z0-9-]{1,47}$`)
	frictionFileExtRe = regexp.MustCompile(`(?i)\.(?:py|sh|go|rs|md|json|jsonl|yaml|yml|toml|cu|hip|c|h)\b`)
	frictionNonSlugRe = regexp.MustCompile(`[^a-z0-9-]+`)
)

func slugToken(s, fallback string, maxLen int) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = frictionNonSlugRe.ReplaceAllString(s, "-")
	s = strings.Trim(s, "-")
	for strings.Contains(s, "--") {
		s = strings.ReplaceAll(s, "--", "-")
	}
	if len(s) > maxLen {
		// byte-cut: frictionNonSlugRe keeps ASCII only
		s = strings.Trim(s[:maxLen], "-")
	}
	if s == "" {
		return fallback
	}
	return s
}

// DerivePatternKey produces a normalized two-level area.symptom key without file extensions or line numbers.
func DerivePatternKey(kind, tool, signature, text, explicit string) string {
	if exp := strings.ToLower(strings.TrimSpace(explicit)); exp != "" {
		exp = frictionFileExtRe.ReplaceAllString(exp, "")
		if a, b, ok := strings.Cut(exp, "."); ok {
			a = slugToken(frictionNumber.ReplaceAllString(a, ""), "workflow", 28)
			b = slugToken(frictionNumber.ReplaceAllString(b, ""), "symptom", 40)
			if cand := a + "." + b; frictionPatternRe.MatchString(cand) {
				return cand
			}
		}
	}
	// Derive area from signature prefix, tool name, or kind.
	area := kind
	if sigPrefix, sigRest, ok := strings.Cut(signature, ":"); ok && sigPrefix != "" && sigPrefix != kind {
		if sigPrefix == "tool" {
			if tName, _, ok2 := strings.Cut(sigRest, ":"); ok2 && tName != "" {
				area = tName
			}
		} else if sigPrefix == "slow-failure" || sigPrefix == "infra" || sigPrefix == "stuck-loop" {
			area = "eval"
			return area + "." + slugToken(sigPrefix+"-"+frictionNumber.ReplaceAllString(sigRest, ""), sigPrefix, 40)
		}
	} else if signature == "noisy-timing" || signature == "t0-repeat" || signature == "quick-score-flip" || strings.HasPrefix(signature, "stuck-loop") {
		return "eval." + slugToken(signature, "issue", 40)
	}
	if tool != "" {
		area = strings.TrimPrefix(tool, "campaign_")
	}
	areaSlug := slugToken(area, "workflow", 28)

	cleaned := frictionFileExtRe.ReplaceAllString(text, " ")
	cleaned = frictionPath.ReplaceAllString(cleaned, " ")
	cleaned = frictionNumber.ReplaceAllString(cleaned, " ")
	words := strings.Fields(strings.ToLower(cleaned))
	stop := map[string]bool{"the": true, "and": true, "for": true, "with": true, "from": true, "that": true, "this": true, "was": true, "were": true, "not": true}
	var picked []string
	for _, w := range words {
		t := slugToken(w, "", 18)
		if len(t) >= 3 && !stop[t] && t != areaSlug && !slices.Contains(picked, t) {
			picked = append(picked, t)
			if len(picked) == 3 {
				break
			}
		}
	}
	symptom := slugToken(strings.Join(picked, "-"), slugToken(kind, "symptom", 32), 40)
	return areaSlug + "." + symptom
}

// FrictionSignature removes what differs between repeats of one problem: quoted values,
// lists, paths, hashes and numbers.
func FrictionSignature(scope, text string) string {
	s := frictionQuoted.ReplaceAllString(text, "Q")
	s = frictionList.ReplaceAllString(s, "L")
	s = frictionPath.ReplaceAllString(s, "P")
	s = frictionNumber.ReplaceAllString(s, "N")
	s = strings.ToLower(strings.TrimSpace(frictionSpace.ReplaceAllString(s, " ")))
	return scope + ":" + verify.ClipHead(s, 160)
}

const frictionCols = `id, campaign_id, source, kind, raw_kind, pattern_key, signature, tool, text, evidence,
	what_i_tried, workaround, COALESCE(about_id, 0), submissions_json, hits, status, resolution, first_seen, last_seen, COALESCE(resolved_at, '')`

func frictionSelectCols(ctx context.Context, q interface {
	QueryContext(context.Context, string, ...any) (*sql.Rows, error)
}) (string, error) {
	has, err := tableColumns(ctx, q, "campaign_frictions")
	if err != nil {
		return "", err
	}
	colOrEmpty := func(name string) string {
		if has[name] {
			return name
		}
		return "''"
	}
	return fmt.Sprintf(`id, campaign_id, source, kind, %s, %s, signature, tool, text, evidence,
		%s, %s, COALESCE(about_id, 0), submissions_json, hits, status, resolution, first_seen, last_seen, COALESCE(resolved_at, '')`,
		colOrEmpty("raw_kind"), colOrEmpty("pattern_key"), colOrEmpty("what_i_tried"), colOrEmpty("workaround")), nil
}

func scanFriction(row interface{ Scan(dest ...any) error }) (Friction, error) {
	var f Friction
	var subs string
	if err := row.Scan(&f.ID, &f.CampaignID, &f.Source, &f.Kind, &f.RawKind, &f.PatternKey, &f.Signature, &f.Tool, &f.Text, &f.Evidence,
		&f.WhatITried, &f.Workaround, &f.AboutID, &subs, &f.Hits, &f.Status, &f.Resolution, &f.FirstSeen, &f.LastSeen, &f.ResolvedAt); err != nil {
		return f, err
	}
	if f.PatternKey == "" {
		f.PatternKey = DerivePatternKey(f.Kind, f.Tool, f.Signature, f.Text, "")
	}
	return f, json.Unmarshal([]byte(subs), &f.Submissions)
}

// NoteFriction keeps a friction beside work that must go on. It outlives the context of that work, and a friction
// that the ledger refuses goes to stderr, because nobody else reads the error.
func (d *DB) NoteFriction(ctx context.Context, f Friction) {
	if f.Source == "" {
		f.Source = FrictionEngine
	}
	if _, _, err := d.RecordFriction(context.WithoutCancel(ctx), f); err != nil {
		fmt.Fprintf(os.Stderr, "friction %s was not kept: %v\n", f.Signature, err)
	}
}

// RecordFriction stores f, or counts it on the row with the same signature. A submission counts once per
// signature however often its result is read; counted is false for such a repeat. A resolved problem that
// comes back is open again.
func (d *DB) RecordFriction(ctx context.Context, f Friction) (out Friction, counted bool, err error) {
	if f.Source != FrictionEngine && f.Source != FrictionAgent {
		return out, false, fmt.Errorf("friction source %q must be engine or agent", f.Source)
	}
	if !slices.Contains(FrictionKinds, f.Kind) {
		return out, false, fmt.Errorf("friction kind %q must be one of %s", f.Kind, strings.Join(FrictionKinds, ", "))
	}
	f.Text, f.Evidence = strings.TrimSpace(f.Text), strings.TrimSpace(f.Evidence)
	if f.Text == "" || f.Signature == "" {
		return out, false, errors.New("friction needs a text and a signature")
	}
	f.Text, f.Evidence = verify.ClipHead(f.Text, maxFrictionText), verify.ClipHead(f.Evidence, maxFrictionText)
	f.WhatITried = verify.ClipHead(strings.TrimSpace(f.WhatITried), maxFrictionText)
	f.Workaround = verify.ClipHead(strings.TrimSpace(f.Workaround), maxFrictionText)
	f.RawKind = verify.ClipHead(strings.TrimSpace(f.RawKind), 80)
	f.PatternKey = DerivePatternKey(f.Kind, f.Tool, f.Signature, f.Text, f.PatternKey)
	err = d.WithTx(ctx, func(conn *sql.Conn) error {
		now := nowUTC()
		var about any
		if f.AboutID != 0 {
			var campaign string
			err := conn.QueryRowContext(ctx, `SELECT campaign_id FROM campaign_frictions WHERE id = ?`, f.AboutID).Scan(&campaign)
			if errors.Is(err, sql.ErrNoRows) || err == nil && campaign != "" && campaign != f.CampaignID {
				return fmt.Errorf("friction %d does not exist in this campaign", f.AboutID)
			}
			if err != nil {
				return err
			}
			about = f.AboutID
		}
		prev, err := scanFriction(conn.QueryRowContext(ctx, `SELECT `+frictionCols+` FROM campaign_frictions
			WHERE campaign_id = ? AND source = ? AND signature = ?`, f.CampaignID, f.Source, f.Signature))
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			for _, s := range f.Submissions {
				if slices.Contains(prev.Submissions, s) {
					out = prev
					return nil
				}
			}
		}
		// Every ID stays, or the re-scan at the end of a campaign would count the dropped ones again.
		subs, merr := json.Marshal(append(append([]string{}, prev.Submissions...), f.Submissions...))
		if merr != nil {
			return merr
		}
		if errors.Is(err, sql.ErrNoRows) {
			out, err = scanFriction(conn.QueryRowContext(ctx, `
				INSERT INTO campaign_frictions (campaign_id, source, kind, raw_kind, pattern_key, signature, tool, text, evidence, what_i_tried, workaround, about_id, submissions_json, first_seen, last_seen)
				VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING `+frictionCols,
				f.CampaignID, f.Source, f.Kind, f.RawKind, f.PatternKey, f.Signature, f.Tool, f.Text, f.Evidence, f.WhatITried, f.Workaround, about, string(subs), now, now))
		} else {
			tried := f.WhatITried
			if tried == "" {
				tried = prev.WhatITried
			}
			workaround := f.Workaround
			if workaround == "" {
				workaround = prev.Workaround
			}
			rawKind := f.RawKind
			if rawKind == "" {
				rawKind = prev.RawKind
			}
			out, err = scanFriction(conn.QueryRowContext(ctx, `
				UPDATE campaign_frictions SET hits = hits + 1, raw_kind = ?, pattern_key = ?, text = ?, evidence = ?,
					what_i_tried = ?, workaround = ?, about_id = COALESCE(?, about_id),
					submissions_json = ?, last_seen = ?, status = 'open', resolved_at = NULL
				WHERE id = ? RETURNING `+frictionCols, rawKind, f.PatternKey, f.Text, f.Evidence, tried, workaround, about, string(subs), now, prev.ID))
		}
		counted = err == nil
		return err
	})
	return out, counted, err
}

// FindFrictionAssist searches resolved frictions across the ledger matching patternKey or signature
// and returns the latest verified resolution or workaround for immediate Agent Assist guidance.
func (d *DB) FindFrictionAssist(ctx context.Context, patternKey, signature string) string {
	rows, err := d.ListFrictions(ctx, "")
	if err != nil {
		return ""
	}
	for i := len(rows) - 1; i >= 0; i-- {
		r := rows[i]
		if r.Status != "resolved" {
			continue
		}
		if (patternKey != "" && r.PatternKey == patternKey) || (signature != "" && r.Signature == signature) {
			if res := strings.TrimSpace(r.Resolution); res != "" {
				return res
			}
			if w := strings.TrimSpace(r.Workaround); w != "" {
				return w
			}
		}
	}
	return ""
}

// ListFrictions returns the frictions of one campaign, or of the whole ledger when campaignID is empty. A
// ledger from before schema 8 has none: read-only audits never migrate it.
func (d *DB) ListFrictions(ctx context.Context, campaignID string) ([]Friction, error) {
	var n int
	if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'campaign_frictions'`).Scan(&n); err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, nil
	}
	cols, err := frictionSelectCols(ctx, d.sql)
	if err != nil {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `SELECT `+cols+` FROM campaign_frictions
		WHERE ? = '' OR campaign_id = ? ORDER BY id`, campaignID, campaignID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Friction
	for rows.Next() {
		f, err := scanFriction(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, rows.Err()
}

// ListActiveRecurringFrictions aggregates open frictions across all campaigns by pattern_key (or signature)
// so cross-campaign single-hit recurrences surface online with accurate total hits and campaign count.
func (d *DB) ListActiveRecurringFrictions(ctx context.Context, campaignID string, minHits int) ([]Friction, error) {
	if minHits <= 0 {
		minHits = 2
	}
	all, err := d.ListFrictions(ctx, "")
	if err != nil || len(all) == 0 {
		return nil, err
	}
	type bucket struct {
		best      Friction
		totalHits int64
		campaigns map[string]bool
	}
	buckets := make(map[string]*bucket)
	for _, f := range all {
		if f.Status != "open" {
			continue
		}
		key := strings.TrimSpace(f.PatternKey)
		if key == "" {
			key = f.Signature
		}
		b, ok := buckets[key]
		if !ok {
			b = &bucket{best: f, campaigns: make(map[string]bool)}
			buckets[key] = b
		} else {
			preferNew := (f.CampaignID == campaignID && b.best.CampaignID != campaignID) ||
				((f.CampaignID == campaignID) == (b.best.CampaignID == campaignID) && f.LastSeen >= b.best.LastSeen)
			if preferNew {
				wa := b.best.Workaround
				b.best = f
				if strings.TrimSpace(b.best.Workaround) == "" {
					b.best.Workaround = wa
				}
			} else if strings.TrimSpace(b.best.Workaround) == "" && strings.TrimSpace(f.Workaround) != "" {
				b.best.Workaround = f.Workaround
			}
		}
		b.totalHits += f.Hits
		if f.CampaignID != "" {
			b.campaigns[f.CampaignID] = true
		}
	}
	var out []Friction
	for _, b := range buckets {
		if b.totalHits < int64(minHits) {
			continue
		}
		item := b.best
		item.Hits = b.totalHits
		item.CrossCampaign = len(b.campaigns) >= 2
		out = append(out, item)
	}
	slices.SortFunc(out, func(a, b Friction) int {
		if a.CrossCampaign != b.CrossCampaign {
			if a.CrossCampaign {
				return -1
			}
			return 1
		}
		if a.Hits != b.Hits {
			if a.Hits > b.Hits {
				return -1
			}
			return 1
		}
		if a.LastSeen != b.LastSeen {
			if a.LastSeen > b.LastSeen {
				return -1
			}
			return 1
		}
		return strings.Compare(a.Signature, b.Signature)
	})
	return out, nil
}

// ResolveFriction closes a friction. The resolution names the fix or the check that proves it.
func (d *DB) ResolveFriction(ctx context.Context, id int64, resolution string) (Friction, error) {
	resolution = strings.TrimSpace(resolution)
	if resolution == "" {
		return Friction{}, errors.New("a resolution is required: name the fix or the check that proves it")
	}
	f, err := scanFriction(d.sql.QueryRowContext(ctx, `
		UPDATE campaign_frictions SET status = 'resolved', resolution = ?, resolved_at = ? WHERE id = ? RETURNING `+frictionCols,
		verify.ClipHead(resolution, maxFrictionText), nowUTC(), id))
	if errors.Is(err, sql.ErrNoRows) {
		return f, fmt.Errorf("friction %d does not exist", id)
	}
	return f, err
}
