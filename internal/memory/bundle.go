package memory

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const ExperienceBundleSchema = "karsi-experience-bundle/v1"

var homePathScrubRe = regexp.MustCompile(`(?i)(/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|/root\b|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+)`)

// BundleOptions controls cross-machine sanitized experience export.
type BundleOptions struct {
	ArchFilter string
	Scope      string
}

type bundleEpisode struct {
	ID            string            `json:"id"`
	Timestamp     string            `json:"timestamp"`
	Kind          string            `json:"kind"`
	Parent        string            `json:"parent,omitempty"`
	Cases         []string          `json:"cases,omitempty"`
	Family        string            `json:"family,omitempty"`
	Verdict       string            `json:"verdict,omitempty"`
	OracleVersion string            `json:"oracle_version,omitempty"`
	Summary       string            `json:"summary"`
	Content       string            `json:"content,omitempty"`
	Diff          string            `json:"diff,omitempty"`
	Trace         string            `json:"trace,omitempty"`
	Metadata      map[string]string `json:"metadata,omitempty"`
}

type bundleBullet struct {
	ID           string `json:"id"`
	Scope        string `json:"scope"`
	Section      string `json:"section"`
	Content      string `json:"content"`
	HelpfulCount int    `json:"helpful_count"`
	HarmfulCount int    `json:"harmful_count"`
}

type bundlePair struct {
	CampaignID        string  `json:"campaign_id"`
	BottleneckTag     string  `json:"bottleneck_tag"`
	Family            string  `json:"family,omitempty"`
	ArchTag           string  `json:"arch_tag"`
	BeforeSlice       string  `json:"before_slice"`
	AfterSlice        string  `json:"after_slice"`
	DiffHunk          string  `json:"diff_hunk,omitempty"`
	SOLDelta          float64 `json:"sol_delta"`
	SpeedupPct        float64 `json:"speedup_pct"`
	WaveWidth         int     `json:"wave_width,omitempty"`
	LibEffPct         float64 `json:"lib_eff_pct,omitempty"`
	RooflineRho       float64 `json:"roofline_rho,omitempty"`
	MonotoneAllShapes bool    `json:"monotone_all_shapes"`
}

type bundleExperience struct {
	ID            string `json:"id"`
	Title         string `json:"title"`
	Summary       string `json:"summary"`
	Why           string `json:"why,omitempty"`
	EditsJSON     string `json:"edits_json,omitempty"`
	TrajectoryIDs string `json:"trajectory_ids_json,omitempty"`
	Tags          string `json:"tags,omitempty"`
	CreatedAt     string `json:"created_at,omitempty"`
}

// ExperienceBundle packages sanitized L2 effective episodes and SQLite experience tables
// into one integrity-checked portable JSON artifact for cross-environment sharing.
type ExperienceBundle struct {
	Schema          string             `json:"schema"`
	ExportedAt      string             `json:"exported_at"`
	ArchFilter      string             `json:"arch_filter,omitempty"`
	RedactedCount   int                `json:"redacted_count"`
	Episodes        []bundleEpisode    `json:"episodes,omitempty"`
	PlaybookBullets []bundleBullet     `json:"playbook_bullets,omitempty"`
	SlowFastPairs   []bundlePair       `json:"slow_fast_pairs,omitempty"`
	Experiences     []bundleExperience `json:"experiences,omitempty"`
	SHA256          string             `json:"sha256"`
}

// BundleImportReport summarizes idempotent cross-environment merge counts.
type BundleImportReport struct {
	ImportedEpisodes    int `json:"imported_episodes"`
	SkippedEpisodes     int `json:"skipped_episodes"`
	ImportedBullets     int `json:"imported_bullets"`
	ImportedPairs       int `json:"imported_pairs"`
	SkippedPairs        int `json:"skipped_pairs"`
	ImportedExperiences int `json:"imported_experiences"`
}

func scrubPortableText(s string, vc *verify.Client) (string, int, error) {
	if s == "" {
		return "", 0, nil
	}
	if vc == nil {
		return "", 0, errors.New("experience bundle export requires Rust verifier for secret redaction")
	}
	red, count, err := vc.RedactSecrets(s)
	if err != nil {
		return "", 0, err
	}
	s = red
	hits := homePathScrubRe.FindAllStringIndex(s, -1)
	if len(hits) > 0 {
		count += len(hits)
		s = homePathScrubRe.ReplaceAllString(s, "<REDACTED_HOME>")
	}
	return s, count, nil
}

func computeBundleHash(b ExperienceBundle) (string, error) {
	cp := b
	cp.SHA256 = ""
	raw, err := json.Marshal(cp)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

func skipUnverifiedEpisode(ep Episode) bool {
	v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
	if v == "VOID" || v == "CONTROL_ONLY" || v == "INFRA" || v == "CHECK_MEASUREMENT" {
		return true
	}
	if ep.Metadata != nil && strings.EqualFold(strings.TrimSpace(ep.Metadata["provisional"]), "true") {
		return true
	}
	return false
}

// ExportExperienceBundle extracts and scrubs effective L2 episodes and SQLite experience tables.
func ExportExperienceBundle(ctx context.Context, mem *Store, db *store.DB, opts BundleOptions) (ExperienceBundle, error) {
	out := ExperienceBundle{
		Schema:     ExperienceBundleSchema,
		ExportedAt: time.Now().UTC().Format(time.RFC3339),
		ArchFilter: strings.TrimSpace(opts.ArchFilter),
	}
	var vc *verify.Client
	if mem != nil && mem.Verifier != nil {
		vc = mem.Verifier
	} else {
		ownVC, err := verify.NewClient("")
		if err != nil {
			return out, fmt.Errorf("init verifier for secret redaction: %w", err)
		}
		defer ownVC.Close()
		vc = ownVC
	}
	scrub := func(s string) (string, error) {
		clean, n, err := scrubPortableText(s, vc)
		out.RedactedCount += n
		return clean, err
	}
	wantArch := strings.ToLower(strings.TrimSpace(opts.ArchFilter))

	if mem != nil {
		rawEps, err := mem.ListEpisodes()
		if err != nil {
			return out, err
		}
		for _, ep := range EffectiveEpisodes(rawEps) {
			if skipUnverifiedEpisode(ep) {
				continue
			}
			if wantArch != "" {
				if !verify.SameArch(ep.Metadata[MetaArch], wantArch) {
					continue
				}
			}
			sum, err := scrub(ep.Summary)
			if err != nil {
				return out, err
			}
			content, err := scrub(ep.Content)
			if err != nil {
				return out, err
			}
			diff, err := scrub(ep.Diff)
			if err != nil {
				return out, err
			}
			trace, err := scrub(ep.Trace)
			if err != nil {
				return out, err
			}
			var meta map[string]string
			if len(ep.Metadata) > 0 {
				meta = make(map[string]string, len(ep.Metadata))
				for k, v := range ep.Metadata {
					cv, merr := scrub(v)
					if merr != nil {
						return out, merr
					}
					meta[k] = cv
				}
			}
			out.Episodes = append(out.Episodes, bundleEpisode{
				ID:            ep.ID,
				Timestamp:     ep.Timestamp,
				Kind:          ep.Kind,
				Parent:        ep.Parent,
				Cases:         append([]string(nil), ep.Cases...),
				Family:        ep.Family,
				Verdict:       ep.Verdict,
				OracleVersion: ep.OracleVersion,
				Summary:       sum,
				Content:       content,
				Diff:          diff,
				Trace:         trace,
				Metadata:      meta,
			})
		}
	}

	if db != nil {
		scopes := []string{"global"}
		if sc := strings.TrimSpace(opts.Scope); sc != "" && sc != "global" {
			scopes = append(scopes, sc)
		}
		seenBullet := make(map[string]bool)
		for _, sc := range scopes {
			bullets, err := db.ListActivePlaybookBullets(ctx, sc, 200)
			if err != nil {
				return out, err
			}
			for _, b := range bullets {
				if seenBullet[b.ID] {
					continue
				}
				seenBullet[b.ID] = true
				cc, err := scrub(b.Content)
				if err != nil {
					return out, err
				}
				out.PlaybookBullets = append(out.PlaybookBullets, bundleBullet{
					ID:           b.ID,
					Scope:        b.Scope,
					Section:      b.Section,
					Content:      cc,
					HelpfulCount: b.HelpfulCount,
					HarmfulCount: b.HarmfulCount,
				})
			}
		}

		pairs, err := db.QuerySlowFastPairs(ctx, "", "", opts.ArchFilter, 200)
		if err != nil {
			return out, err
		}
		for _, p := range pairs {
			if !p.Verified || !p.Active {
				continue
			}
			bs, err := scrub(p.BeforeSlice)
			if err != nil {
				return out, err
			}
			as, err := scrub(p.AfterSlice)
			if err != nil {
				return out, err
			}
			dh, err := scrub(p.DiffHunk)
			if err != nil {
				return out, err
			}
			cid, err := scrub(p.CampaignID)
			if err != nil {
				return out, err
			}
			out.SlowFastPairs = append(out.SlowFastPairs, bundlePair{
				CampaignID:        cid,
				BottleneckTag:     p.BottleneckTag,
				Family:            p.Family,
				ArchTag:           p.ArchTag,
				BeforeSlice:       bs,
				AfterSlice:        as,
				DiffHunk:          dh,
				SOLDelta:          p.SOLDelta,
				SpeedupPct:        p.SpeedupPct,
				WaveWidth:         p.WaveWidth,
				LibEffPct:         p.LibEffPct,
				RooflineRho:       p.RooflineRho,
				MonotoneAllShapes: p.MonotoneAllShapes,
			})
		}

		rows, err := db.Raw().QueryContext(ctx, `
			SELECT id, title, summary, why, edits_json, trajectory_ids_json, tags, created_at
			FROM experience_entries
			ORDER BY created_at ASC, id ASC
			LIMIT 200`)
		if err != nil {
			return out, err
		}
		defer rows.Close()
		for rows.Next() {
			var e bundleExperience
			if err := rows.Scan(&e.ID, &e.Title, &e.Summary, &e.Why, &e.EditsJSON, &e.TrajectoryIDs, &e.Tags, &e.CreatedAt); err != nil {
				return out, err
			}
			var serr error
			if e.Title, serr = scrub(e.Title); serr != nil {
				return out, serr
			}
			if e.Summary, serr = scrub(e.Summary); serr != nil {
				return out, serr
			}
			if e.Why, serr = scrub(e.Why); serr != nil {
				return out, serr
			}
			if e.EditsJSON, serr = scrub(e.EditsJSON); serr != nil {
				return out, serr
			}
			out.Experiences = append(out.Experiences, e)
		}
		if err := rows.Err(); err != nil {
			return out, err
		}
	}

	sort.Slice(out.PlaybookBullets, func(i, j int) bool { return out.PlaybookBullets[i].ID < out.PlaybookBullets[j].ID })
	h, err := computeBundleHash(out)
	if err != nil {
		return out, err
	}
	out.SHA256 = h
	return out, nil
}

// ImportExperienceBundle verifies bundle integrity and merges episodes and SQLite lessons idempotently.
func ImportExperienceBundle(ctx context.Context, mem *Store, db *store.DB, b ExperienceBundle) (BundleImportReport, error) {
	var rep BundleImportReport
	if b.Schema != ExperienceBundleSchema {
		return rep, fmt.Errorf("unsupported experience bundle schema %q (want %q)", b.Schema, ExperienceBundleSchema)
	}
	wantHash, err := computeBundleHash(b)
	if err != nil {
		return rep, err
	}
	if strings.TrimSpace(b.SHA256) == "" || !strings.EqualFold(strings.TrimSpace(b.SHA256), wantHash) {
		return rep, errors.New("experience bundle sha256 mismatch")
	}

	if mem != nil && len(b.Episodes) > 0 {
		existing, err := mem.ListEpisodes()
		if err != nil {
			return rep, err
		}
		seenID := make(map[string]bool, len(existing))
		seenSafe := make(map[string]bool, len(existing))
		for _, e := range existing {
			seenID[e.ID] = true
			seenSafe[safeID(e.ID)] = true
		}
		for _, ep := range b.Episodes {
			if ep.ID == "" || seenID[ep.ID] || seenSafe[safeID(ep.ID)] {
				rep.SkippedEpisodes++
				continue
			}
			if _, err := mem.AppendEpisode(EpisodeInput{
				ID:            ep.ID,
				Timestamp:     ep.Timestamp,
				Kind:          ep.Kind,
				Parent:        ep.Parent,
				Cases:         ep.Cases,
				Family:        ep.Family,
				Verdict:       ep.Verdict,
				OracleVersion: ep.OracleVersion,
				Summary:       ep.Summary,
				Content:       ep.Content,
				Diff:          ep.Diff,
				Trace:         ep.Trace,
				Metadata:      ep.Metadata,
			}); err != nil {
				return rep, err
			}
			seenID[ep.ID] = true
			seenSafe[safeID(ep.ID)] = true
			rep.ImportedEpisodes++
		}
	}

	if db != nil {
		if len(b.PlaybookBullets) > 0 {
			deltas := make([]store.PlaybookDelta, 0, len(b.PlaybookBullets))
			for _, pb := range b.PlaybookBullets {
				if strings.TrimSpace(pb.Content) == "" {
					continue
				}
				scope := strings.TrimSpace(pb.Scope)
				if scope == "" {
					scope = "global"
				}
				sec := strings.TrimSpace(pb.Section)
				if sec == "" {
					sec = "imported"
				}
				delta := store.PlaybookDelta{Action: "add", ID: pb.ID, Scope: scope, Section: sec, Content: pb.Content}
				if !strings.EqualFold(sec, "win") {
					deltas = append(deltas, delta)
					continue
				}
				campaign := scope
				if campaign == "global" {
					campaign = "imported-bundle"
				}
				sum := sha256.Sum256([]byte(scope + "\x00" + pb.Content))
				res, err := db.PromoteGain(ctx, store.GainPromotion{
					CampaignID: campaign,
					EvidenceID: "bundle:" + hex.EncodeToString(sum[:8]),
					WinsOnly:   true,
					Bullets:    []store.PlaybookDelta{delta},
				})
				if err != nil {
					return rep, err
				}
				rep.ImportedBullets += res.Bullets
			}
			if len(deltas) > 0 {
				if err := db.ApplyPlaybookDeltas(ctx, deltas); err != nil {
					return rep, err
				}
				rep.ImportedBullets += len(deltas)
			}
		}

		if len(b.SlowFastPairs) > 0 {
			curPairs, err := db.QuerySlowFastPairs(ctx, "", "", "", 1000)
			if err != nil {
				return rep, err
			}
			pairKey := func(arch, bneck, before, after string) string {
				return arch + "\x00" + bneck + "\x00" + before + "\x00" + after
			}
			seenPairs := make(map[string]bool, len(curPairs))
			for _, cp := range curPairs {
				seenPairs[pairKey(cp.ArchTag, cp.BottleneckTag, cp.BeforeSlice, cp.AfterSlice)] = true
			}
			for _, sp := range b.SlowFastPairs {
				k := pairKey(sp.ArchTag, sp.BottleneckTag, sp.BeforeSlice, sp.AfterSlice)
				if seenPairs[k] {
					rep.SkippedPairs++
					continue
				}
				cid := sp.CampaignID
				if cid == "" {
					cid = "imported-bundle"
				}
				sum := sha256.Sum256([]byte(k + "\x00" + sp.DiffHunk))
				res, err := db.PromoteGain(ctx, store.GainPromotion{
					CampaignID: cid,
					EvidenceID: "bundle:" + hex.EncodeToString(sum[:8]),
					PairOnly:   true,
					Pair: store.SlowFastPair{
						BottleneckTag:     sp.BottleneckTag,
						Family:            sp.Family,
						ArchTag:           sp.ArchTag,
						BeforeSlice:       sp.BeforeSlice,
						AfterSlice:        sp.AfterSlice,
						DiffHunk:          sp.DiffHunk,
						SOLDelta:          sp.SOLDelta,
						SpeedupPct:        sp.SpeedupPct,
						Verified:          true,
						WaveWidth:         sp.WaveWidth,
						LibEffPct:         sp.LibEffPct,
						RooflineRho:       sp.RooflineRho,
						MonotoneAllShapes: sp.MonotoneAllShapes,
					},
				})
				if err != nil {
					return rep, err
				}
				if !res.PairAdded {
					rep.SkippedPairs++
					continue
				}
				seenPairs[k] = true
				rep.ImportedPairs++
			}
		}

		for _, ex := range b.Experiences {
			if strings.TrimSpace(ex.ID) == "" || strings.TrimSpace(ex.Title) == "" {
				continue
			}
			if err := db.PutExperience(ctx, store.ExperienceEntry{
				ID:            ex.ID,
				Title:         ex.Title,
				Summary:       ex.Summary,
				Why:           ex.Why,
				EditsJSON:     ex.EditsJSON,
				TrajectoryIDs: ex.TrajectoryIDs,
				Tags:          ex.Tags,
				CreatedAt:     ex.CreatedAt,
			}); err != nil {
				return rep, err
			}
			rep.ImportedExperiences++
		}
	}

	return rep, nil
}
