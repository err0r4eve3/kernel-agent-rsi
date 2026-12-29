package main

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// memoryOptions holds the flags shared by all `memory` subcommands.
type memoryOptions struct {
	root           string
	dbPath         string
	campaign       string
	bottleneck     string
	archTag        string
	beforeFile     string
	afterFile      string
	speedupPct     float64
	id             string
	idB            string
	family         string
	verdict        string
	summary        string
	slug           string
	file           string
	query          string
	limit          int
	oracleVer      string
	floorPct       float64
	strict         bool
	rewardSchedule string
	noteWriter     string
	importMode     bool
	rebuild        bool
}

func defineMemoryFlags(fs *flag.FlagSet, o *memoryOptions) {
	fs.StringVar(&o.root, "root", store.MemoryDir(""), "memory store root")
	fs.StringVar(&o.dbPath, "db", store.CampaignsDBPath(""), "SQLite store path")
	fs.StringVar(&o.campaign, "campaign", "rewind", "campaign ID (for rewind-import/bundle)")
	fs.StringVar(&o.bottleneck, "bottleneck", "", "bottleneck tag (for rewind-import)")
	fs.StringVar(&o.archTag, "arch", "", "architecture tag (for rewind-import/bundle)")
	fs.StringVar(&o.beforeFile, "before", "", "slow kernel file (for rewind-import)")
	fs.StringVar(&o.afterFile, "after", "", "fast kernel file (for rewind-import)")
	fs.Float64Var(&o.speedupPct, "speedup-pct", 0, "measured speedup pct (for rewind-import)")
	fs.StringVar(&o.id, "id", "", "episode ID")
	fs.StringVar(&o.idB, "id-b", "", "second episode ID for diff")
	fs.StringVar(&o.family, "family", "", "mechanism family")
	fs.StringVar(&o.verdict, "verdict", "", "verdict string")
	fs.StringVar(&o.summary, "summary", "", "episode summary")
	fs.StringVar(&o.slug, "slug", "", "note slug")
	fs.StringVar(&o.file, "file", "", "content/bundle/output file path")
	fs.StringVar(&o.query, "query", "", "recall query")
	fs.IntVar(&o.limit, "limit", 5, "recall limit")
	fs.StringVar(&o.oracleVer, "oracle-version", memory.CurrentOracleVersion, "regrade/RLVR oracle version")
	fs.Float64Var(&o.floorPct, "floor-pct", 0.5, "regrade floor_pct")
	fs.BoolVar(&o.strict, "strict-sources", false, "require sources frontmatter")
	fs.StringVar(&o.rewardSchedule, "reward-schedule", "", "RLVR reward schedule: milestone (default) or linear")
	fs.StringVar(&o.noteWriter, "note-writer", "any", "note authoring policy for set-policy: any|dream")
	fs.BoolVar(&o.importMode, "import", false, "import bundle from --file instead of exporting")
	fs.BoolVar(&o.rebuild, "rebuild", false, "verify: also rebuild the search index and index.md (default: read-only)")
}

// memoryFlags lists the flags that each memory subcommand reads.
var memoryFlags = map[string]string{
	"append":        "root id family verdict summary file",
	"verify":        "root rebuild",
	"note":          "root slug file strict-sources",
	"ad-hoc":        "root slug file summary arch family campaign",
	"recall":        "root query id arch limit",
	"diff":          "root id id-b",
	"regrade":       "root oracle-version floor-pct",
	"export-rlvr":   "root file oracle-version reward-schedule",
	"rewind-import": "db campaign bottleneck arch before after speedup-pct",
	"set-policy":    "root note-writer",
	"bundle":        "root db campaign arch file import",
}

func cmdMemory(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: memory <append|verify|note|ad-hoc|recall|diff|regrade|export-rlvr|rewind-import|set-policy|bundle> [flags]")
	}
	sub := args[0]
	all := flag.NewFlagSet("memory "+sub, flag.ExitOnError)
	o := &memoryOptions{}
	defineMemoryFlags(all, o)
	fs, err := flagsFor(all, sub, memoryFlags)
	if err != nil {
		return err
	}
	_ = fs.Parse(args[1:])
	if sub == "export-rlvr" && !flagWasSet(fs, "oracle-version") {
		// Without a regrade the episodes keep the verdict they were recorded with.
		if _, err := os.Stat(filepath.Join(o.root, "regrades", memory.SafeID(o.oracleVer)+".json")); os.IsNotExist(err) {
			o.oracleVer = ""
		}
	}

	if sub == "rewind-import" {
		return memoryRewindImport(o)
	}
	var cctx cliCampaignCtx
	var hasCamp bool
	if sub == "recall" || sub == "ad-hoc" {
		var err error
		if cctx, hasCamp, err = resolveCLIActiveCampaign(); err != nil {
			return err
		}
		if !hasCamp {
			if err := guardAmbiguousHoldoutCampaign("memory " + sub); err != nil {
				return err
			}
		}
		if !flagWasSet(fs, "root") && hasCamp && cctx.scope.MemoryRoot != "" {
			o.root = cctx.scope.MemoryRoot
		}
	}
	if store.IsDisabledPath(o.root) {
		return errors.New("memory store is disabled")
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(o.root, c)
	if err != nil {
		return err
	}
	defer st.Close()
	switch sub {
	case "set-policy":
		if err := st.SetPolicy(memory.Policy{NoteWriter: o.noteWriter}); err != nil {
			return err
		}
		return printJSON(map[string]any{"note_writer": o.noteWriter, "dream_only_notes": st.DreamOnlyNotes()})
	case "append", "verify", "note", "ad-hoc", "recall", "diff":
		return memoryEpisodeCmd(st, sub, o, cctx, hasCamp, flagWasSet(fs, "limit"))
	default:
		return memoryAnalysisCmd(st, sub, o)
	}
}

func memoryRewindImport(o *memoryOptions) error {
	if o.bottleneck == "" || o.beforeFile == "" || o.afterFile == "" {
		return fmt.Errorf("--bottleneck, --before, and --after are required for memory rewind-import")
	}
	beforeRaw, err := os.ReadFile(o.beforeFile)
	if err != nil {
		return err
	}
	afterRaw, err := os.ReadFile(o.afterFile)
	if err != nil {
		return err
	}
	diffHunk := memory.UnifiedDiff("slow", "fast", string(beforeRaw), string(afterRaw))
	db, err := store.Open(o.dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	sum := sha256.Sum256([]byte(o.bottleneck + "\x00" + o.archTag + "\x00" + diffHunk))
	res, err := db.PromoteGain(context.Background(), store.GainPromotion{
		CampaignID: o.campaign,
		EvidenceID: "rewind:" + hex.EncodeToString(sum[:8]),
		PairOnly:   true,
		Pair: store.SlowFastPair{
			BottleneckTag:     o.bottleneck,
			ArchTag:           o.archTag,
			BeforeSlice:       string(beforeRaw),
			AfterSlice:        string(afterRaw),
			DiffHunk:          diffHunk,
			SOLDelta:          o.speedupPct / 100.0,
			SpeedupPct:        o.speedupPct,
			Verified:          true, // the operator vouches for the contrast
			MonotoneAllShapes: true,
		},
	})
	if err != nil {
		return err
	}
	return printJSON(map[string]any{
		"id":       res.PairID,
		"admitted": res.PairAdded,
		"reason":   cmp.Or(res.Reason, "admitted"),
		"campaign": o.campaign,
	})
}

func memoryEpisodeCmd(st *memory.Store, sub string, o *memoryOptions, cctx cliCampaignCtx, hasCamp, limitSet bool) error {
	switch sub {
	case "append":
		content := ""
		if o.file != "" {
			b, err := os.ReadFile(o.file)
			if err != nil {
				return err
			}
			content = string(b)
		}
		ep, err := st.AppendEpisode(memory.EpisodeInput{
			ID: o.id, Family: o.family, Verdict: o.verdict, Summary: o.summary, Content: content,
		})
		if err != nil {
			return err
		}
		return printJSON(ep)
	case "verify":
		rep, err := st.VerifyEpisodes()
		if err != nil {
			return err
		}
		out := map[string]any{"verify": rep, "backend": st.SearchBackend()}
		if o.rebuild {
			if err := st.Reindex(); err != nil {
				return err
			}
			_, l0Rep, err := st.RebuildL0Index(40)
			out["l0_lint"] = l0Rep
			if err != nil {
				_ = printJSON(out)
				return err
			}
		}
		if err := printJSON(out); err != nil {
			return err
		}
		if !rep.Passed {
			os.Exit(1)
		}
		return nil
	case "note":
		if o.file == "" {
			return errors.New("--file is required for memory note")
		}
		b, err := os.ReadFile(o.file)
		if err != nil {
			return err
		}
		rep, err := st.WriteNote(o.slug, string(b), verify.MemoryLintConfig{StrictSources: o.strict})
		_ = printJSON(rep)
		return err
	case "ad-hoc":
		var content string
		if o.file != "" {
			b, err := os.ReadFile(o.file)
			if err != nil {
				return err
			}
			content = string(b)
		} else {
			content = o.summary
		}
		arch := o.archTag
		camp := ""
		task := ""
		if hasCamp {
			if arch == "" && cctx.scope.ArchSpec != nil {
				arch = cctx.scope.ArchSpec.Name
			}
			camp = cctx.campaignID
			task = cctx.scope.TaskName
		}
		if o.campaign != "" && o.campaign != "rewind" {
			camp = o.campaign
		}
		note, err := st.AppendAdHocNote(memory.AdHocNoteInput{
			Slug:       o.slug,
			Summary:    o.summary,
			Content:    content,
			Arch:       arch,
			Family:     o.family,
			Task:       task,
			CampaignID: camp,
		})
		if err != nil {
			return err
		}
		return printJSON(note)
	case "recall":
		opts := memory.RecallOptions{
			Limit: o.limit,
			Arch:  o.archTag,
		}
		if hasCamp && cctx.svc != nil {
			opts.AllowCampaignID = cctx.campaignID
			if opts.Arch == "" && cctx.scope.ArchSpec != nil {
				opts.Arch = cctx.scope.ArchSpec.Name
			}
			if kbScope, kerr := cctx.svc.ActiveKBScope(context.Background(), cctx.campaignID); kerr == nil {
				opts.HoldoutTask = kbScope.HoldoutTask
				if len(kbScope.ExcludeCardIDs) > 0 {
					opts.ExcludedIDs = make(map[string]bool, len(kbScope.ExcludeCardIDs))
					for k, v := range kbScope.ExcludeCardIDs {
						if v {
							opts.ExcludedIDs[k] = true
						}
					}
				}
			}
		} else {
			if evicted, _ := kb.LoadRatchetFilter(store.RSIDir(defaultCampaignRoot())); len(evicted) > 0 {
				opts.ExcludedIDs = evicted
			}
		}
		if o.id != "" {
			maxLines := o.limit
			if !limitSet {
				maxLines = 80
			}
			item, err := st.ReadItem(o.id, 1, maxLines, opts)
			if err != nil {
				observeCLIError(cctx, hasCamp, "recall", err)
				return err
			}
			if item.Layer == "note" {
				_ = st.RecordLookup("note:" + item.ID)
			} else if item.Layer == "episode" {
				_ = st.RecordLookup("ep:" + item.ID)
			}
			observeCLIRead(cctx, hasCamp, "recall", map[string]any{"id": o.id}, item)
			return printJSON(item)
		}
		hits, err := st.RecallWithOptions(o.query, opts)
		if err != nil {
			observeCLIError(cctx, hasCamp, "recall", err)
			return err
		}
		var exposed []string
		for _, h := range hits {
			if h.Layer == "note" {
				exposed = append(exposed, "note:"+h.ID)
			} else if h.Layer == "episode" {
				exposed = append(exposed, "ep:"+h.ID)
			}
		}
		if len(exposed) > 0 {
			// best-effort: a lost search-hit count changes no rank, and the caller still needs its hits
			_ = st.RecordExposure(exposed...)
		}
		observeCLIRead(cctx, hasCamp, "recall", map[string]any{"query": o.query}, hits)
		return printJSON(hits)
	case "diff":
		d, err := st.DiffEpisodes(o.id, o.idB)
		if err != nil {
			return err
		}
		fmt.Print(d)
		return nil
	}
	return nil
}

func memoryAnalysisCmd(st *memory.Store, sub string, o *memoryOptions) error {
	switch sub {
	case "regrade":
		art, err := st.Regrade(o.oracleVer, verify.VerdictOptions{FloorPct: o.floorPct, MinPairs: 3})
		if err != nil {
			return err
		}
		return printJSON(art)
	case "export-rlvr":
		if o.file == "" {
			return fmt.Errorf("--file <out.jsonl> is required for memory export-rlvr")
		}
		sum, err := st.ExportRLVR(memory.RLVRExportOptions{
			OutPath:        o.file,
			OracleVersion:  o.oracleVer,
			IncludeSources: true,
			RewardSchedule: o.rewardSchedule,
		})
		if err != nil {
			return err
		}
		return printJSON(sum)
	case "bundle":
		if o.importMode {
			if o.file == "" {
				return fmt.Errorf("--file <bundle.json> is required for memory bundle --import")
			}
			raw, err := os.ReadFile(o.file)
			if err != nil {
				return err
			}
			var bundle memory.ExperienceBundle
			if err := json.Unmarshal(raw, &bundle); err != nil {
				return fmt.Errorf("parse experience bundle: %w", err)
			}
			var optDB *store.DB
			if o.dbPath != "" {
				db, derr := store.Open(o.dbPath)
				if derr != nil {
					return derr
				}
				defer db.Close()
				optDB = db
			}
			rep, err := memory.ImportExperienceBundle(context.Background(), st, optDB, bundle)
			if err != nil {
				return err
			}
			return printJSON(rep)
		}
		var optDB *store.DB
		if o.dbPath != "" {
			if _, serr := os.Stat(o.dbPath); serr == nil {
				db, derr := store.OpenReadOnly(o.dbPath)
				if derr != nil {
					return derr
				}
				defer db.Close()
				optDB = db
			}
		}
		bundle, err := memory.ExportExperienceBundle(context.Background(), st, optDB, memory.BundleOptions{
			ArchFilter: o.archTag,
			Scope:      o.campaign,
		})
		if err != nil {
			return err
		}
		if o.file != "" {
			raw, merr := json.MarshalIndent(bundle, "", "  ")
			if merr != nil {
				return merr
			}
			if werr := os.WriteFile(o.file, append(raw, '\n'), 0o644); werr != nil {
				return werr
			}
			return printJSON(map[string]any{
				"out_path":         o.file,
				"sha256":           bundle.SHA256,
				"episodes":         len(bundle.Episodes),
				"playbook_bullets": len(bundle.PlaybookBullets),
				"slow_fast_pairs":  len(bundle.SlowFastPairs),
				"experiences":      len(bundle.Experiences),
				"redacted_count":   bundle.RedactedCount,
			})
		}
		return printJSON(bundle)
	default:
		return fmt.Errorf("unknown memory subcommand %q", sub)
	}
}
