package memory

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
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
	PairedJSON    string            `json:"paired_json,omitempty"`
	Metadata      map[string]string `json:"metadata,omitempty"`
}

type bundleBullet struct {
	Sources      []store.GainSource `json:"sources,omitempty"`
	ID           string             `json:"id"`
	Scope        string             `json:"scope"`
	Section      string             `json:"section"`
	Content      string             `json:"content"`
	HelpfulCount int                `json:"helpful_count"`
	HarmfulCount int                `json:"harmful_count"`
}

type bundlePair struct {
	Sources           []store.GainSource `json:"sources,omitempty"`
	CampaignID        string             `json:"campaign_id"`
	BottleneckTag     string             `json:"bottleneck_tag"`
	Family            string             `json:"family,omitempty"`
	ArchTag           string             `json:"arch_tag"`
	BeforeSlice       string             `json:"before_slice"`
	AfterSlice        string             `json:"after_slice"`
	DiffHunk          string             `json:"diff_hunk,omitempty"`
	SOLDelta          float64            `json:"sol_delta"`
	SpeedupPct        float64            `json:"speedup_pct"`
	WaveWidth         int                `json:"wave_width,omitempty"`
	LibEffPct         float64            `json:"lib_eff_pct,omitempty"`
	RooflineRho       float64            `json:"roofline_rho,omitempty"`
	MonotoneAllShapes bool               `json:"monotone_all_shapes"`
}

type bundleExperience struct {
	ID               string `json:"id"`
	TaskID           string `json:"task_id,omitempty"`
	HarnessVersionID string `json:"harness_version_id,omitempty"`
	Title            string `json:"title"`
	Summary          string `json:"summary"`
	Why              string `json:"why,omitempty"`
	EditsJSON        string `json:"edits_json,omitempty"`
	TrajectoryIDs    string `json:"trajectory_ids_json,omitempty"`
	Tags             string `json:"tags,omitempty"`
	CreatedAt        string `json:"created_at,omitempty"`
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
	SkippedBullets      int `json:"skipped_bullets"`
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
	if v == "CONTROL_ONLY" || v == "INFRA" || v == "CHECK_MEASUREMENT" || verify.OutcomeOf(v, "") == verify.OutcomeVoided {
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
			var paired string
			if raw, rerr := os.ReadFile(filepath.Join(mem.blobsDir(ep.ID), BlobPairedJSON)); rerr == nil && len(raw) > 0 {
				paired, err = scrub(string(raw))
				if err != nil {
					return out, err
				}
			} else if rerr != nil && !errors.Is(rerr, os.ErrNotExist) {
				return out, rerr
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
				PairedJSON:    paired,
				Metadata:      meta,
			})
		}
	}

	if db != nil {
		sourcesFor := func(kind, id string) ([]store.GainSource, error) {
			refs, err := db.GainSources(ctx, kind, id)
			if err != nil {
				return nil, err
			}
			portable := refs[:0]
			for _, ref := range refs {
				cid, err := scrub(ref.CampaignID)
				if err != nil {
					return nil, err
				}
				eid, err := scrub(ref.EvidenceID)
				if err != nil {
					return nil, err
				}
				// A redaction must not turn distinct measurements into one identity.
				if ref.CampaignID == cid && ref.EvidenceID == eid {
					portable = append(portable, ref)
				}
			}
			return portable, nil
		}
		scopes := []string{"global"}
		if sc := strings.TrimSpace(opts.Scope); sc != "" && sc != "global" {
			scopes = append(scopes, sc)
		}
		seenBullet := make(map[string]bool)
		for _, sc := range scopes {
			bullets, err := db.ListActivePlaybookBullets(ctx, sc, math.MaxInt)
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
				var refs []store.GainSource
				if store.IsPositivePlaybookSection(b.Section) {
					refs, err = sourcesFor("bullet", b.ID)
					if err != nil {
						return out, err
					}
					if len(refs) == 0 {
						continue
					}
				}
				out.PlaybookBullets = append(out.PlaybookBullets, bundleBullet{
					Sources:      refs,
					ID:           b.ID,
					Scope:        b.Scope,
					Section:      b.Section,
					Content:      cc,
					HelpfulCount: b.HelpfulCount,
					HarmfulCount: b.HarmfulCount,
				})
			}
		}

		pairs, err := db.QuerySlowFastPairs(ctx, "", "", opts.ArchFilter, math.MaxInt)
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
			refs, err := sourcesFor("pair", strconv.FormatInt(p.ID, 10))
			if err != nil {
				return out, err
			}
			if len(refs) == 0 || cid != p.CampaignID {
				continue
			}
			out.SlowFastPairs = append(out.SlowFastPairs, bundlePair{
				Sources:           refs,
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

		entries, err := db.ListExperienceEntries(ctx, math.MaxInt)
		if err != nil {
			return out, err
		}
		for _, e := range entries {
			var serr error
			if e.TaskID, serr = scrub(e.TaskID); serr != nil {
				return out, serr
			}
			if e.HarnessVersionID, serr = scrub(e.HarnessVersionID); serr != nil {
				return out, serr
			}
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
			out.Experiences = append(out.Experiences, bundleExperience{
				ID:               e.ID,
				TaskID:           e.TaskID,
				HarnessVersionID: e.HarnessVersionID,
				Title:            e.Title,
				Summary:          e.Summary,
				Why:              e.Why,
				EditsJSON:        e.EditsJSON,
				TrajectoryIDs:    e.TrajectoryIDs,
				Tags:             e.Tags,
				CreatedAt:        e.CreatedAt,
			})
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

	var batch bundleEpisodeBatch
	mergeEpisodes := func() error {
		if mem == nil || len(b.Episodes) == 0 {
			return nil
		}
		return batch.append(ctx, mem, b.Episodes, &rep)
	}
	if db == nil {
		err = mergeEpisodes()
	} else {
		err = db.WithBundleTx(ctx, func(tx *store.BundleTx) error {
			if err := mergeBundleLessons(ctx, tx, b, &rep); err != nil {
				return err
			}
			return mergeEpisodes()
		})
	}
	if batch.unlock != nil {
		defer batch.unlock()
		if err != nil {
			err = errors.Join(err, batch.rollback(mem))
		}
	}
	if err != nil {
		return BundleImportReport{}, err
	}
	return rep, nil
}

func mergeBundleLessons(ctx context.Context, tx *store.BundleTx, b ExperienceBundle, rep *BundleImportReport) error {
	for _, pb := range b.PlaybookBullets {
		if strings.TrimSpace(pb.Content) == "" {
			rep.SkippedBullets++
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
		delta := store.PlaybookDelta{ID: pb.ID, Scope: scope, Section: sec, Content: pb.Content}
		added := false
		if store.IsPositivePlaybookSection(sec) {
			// v1 exports without sources cannot vouch for a positive lesson.
			for _, src := range pb.Sources {
				if !src.Portable() {
					continue
				}
				res, err := tx.PromoteGain(ctx, store.GainPromotion{
					CampaignID: src.CampaignID, EvidenceID: src.EvidenceID, WinsOnly: true,
					Bullets: []store.PlaybookDelta{delta},
				})
				if err != nil {
					return err
				}
				added = added || res.Bullets > 0
			}
		} else {
			var err error
			added, err = tx.AddLesson(ctx, delta)
			if err != nil {
				return err
			}
		}
		if added {
			rep.ImportedBullets++
		} else {
			rep.SkippedBullets++
		}
	}
	for _, sp := range b.SlowFastPairs {
		added := false
		for _, src := range sp.Sources {
			if !src.Portable() || src.CampaignID != sp.CampaignID {
				continue
			}
			res, err := tx.PromoteGain(ctx, store.GainPromotion{
				CampaignID: src.CampaignID, EvidenceID: src.EvidenceID, PairOnly: true,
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
				return err
			}
			added = added || res.PairAdded
		}
		if added {
			rep.ImportedPairs++
		} else {
			rep.SkippedPairs++
		}
	}
	for _, ex := range b.Experiences {
		if strings.TrimSpace(ex.ID) == "" || strings.TrimSpace(ex.Title) == "" {
			continue
		}
		added, err := tx.AddExperience(ctx, store.ExperienceEntry{
			ID:               ex.ID,
			TaskID:           ex.TaskID,
			HarnessVersionID: ex.HarnessVersionID,
			Title:            ex.Title,
			Summary:          ex.Summary,
			Why:              ex.Why,
			EditsJSON:        ex.EditsJSON,
			TrajectoryIDs:    ex.TrajectoryIDs,
			Tags:             ex.Tags,
			CreatedAt:        ex.CreatedAt,
		})
		if err != nil {
			return err
		}
		if added {
			rep.ImportedExperiences++
		}
	}
	return nil
}
