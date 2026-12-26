package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// memoryOptions holds the flags shared by all `memory` subcommands.
type memoryOptions struct {
	root              string
	dbPath            string
	campaign          string
	bottleneck        string
	archTag           string
	waveWidth         int
	beforeFile        string
	afterFile         string
	speedupPct        float64
	libEffPct         float64
	rooflineRho       float64
	id                string
	idB               string
	family            string
	verdict           string
	summary           string
	slug              string
	file              string
	query             string
	limit             int
	oracleVer         string
	floorPct          float64
	strict            bool
	caseFilter        string
	keyword           string
	closedOnly        bool
	ledgerTSV         string
	bestStepOnly      bool
	includeInitialFix bool
	keepAntiHack      bool
	splitLeakageSafe  bool
	valRatio          float64
	rewardSchedule    string
	compileMarginPct  float64
	stepDiscount      float64
	noteWriter        string
}

func defineMemoryFlags(fs *flag.FlagSet, o *memoryOptions) {
	fs.StringVar(&o.root, "root", store.MemoryDir(""), "memory store root")
	fs.StringVar(&o.dbPath, "db", store.CampaignsDBPath(""), "SQLite store path")
	fs.StringVar(&o.campaign, "campaign", "rewind", "campaign ID (for rewind-import)")
	fs.StringVar(&o.bottleneck, "bottleneck", "", "bottleneck tag (for rewind-import)")
	fs.StringVar(&o.archTag, "arch", "", "architecture tag (for rewind-import)")
	fs.IntVar(&o.waveWidth, "wave-width", 0, "wave width 32 or 64 (for rewind-import)")
	fs.StringVar(&o.beforeFile, "before", "", "slow kernel file (for rewind-import)")
	fs.StringVar(&o.afterFile, "after", "", "fast kernel file (for rewind-import)")
	fs.Float64Var(&o.speedupPct, "speedup-pct", 0, "measured speedup pct (for rewind-import)")
	fs.Float64Var(&o.libEffPct, "lib-eff-pct", 0, "relative efficiency pct vs library baseline (for rewind-import)")
	fs.Float64Var(&o.rooflineRho, "roofline-rho", 0, "roofline utilization rho (for rewind-import)")
	fs.StringVar(&o.id, "id", "", "episode ID")
	fs.StringVar(&o.idB, "id-b", "", "second episode ID for diff")
	fs.StringVar(&o.family, "family", "", "mechanism family")
	fs.StringVar(&o.verdict, "verdict", "", "verdict string")
	fs.StringVar(&o.summary, "summary", "", "episode summary")
	fs.StringVar(&o.slug, "slug", "", "note slug")
	fs.StringVar(&o.file, "file", "", "content file path")
	fs.StringVar(&o.query, "query", "", "recall query")
	fs.IntVar(&o.limit, "limit", 5, "recall limit")
	fs.StringVar(&o.oracleVer, "oracle-version", "oracle-v2", "regrade oracle version")
	fs.Float64Var(&o.floorPct, "floor-pct", 0.5, "regrade floor_pct")
	fs.BoolVar(&o.strict, "strict-sources", false, "require sources frontmatter")
	fs.StringVar(&o.caseFilter, "case", "", "filter by case ID (closed-index)")
	fs.StringVar(&o.keyword, "keyword", "", "filter by keyword (closed-index)")
	fs.BoolVar(&o.closedOnly, "closed-only", false, "show only CLOSED_REFUTED entries")
	fs.StringVar(&o.ledgerTSV, "ledger", "", "optional 11-column EXPERIMENTS.tsv to merge")
	fs.BoolVar(&o.bestStepOnly, "best-step-only", false, "export only the best GAIN step per group (anti-shortcut)")
	fs.BoolVar(&o.includeInitialFix, "include-initial-fix", false, "include first runnable non-GAIN fix when group has no GAIN")
	fs.BoolVar(&o.keepAntiHack, "keep-anti-hack", true, "retain anti-hack negatives under --best-step-only")
	fs.BoolVar(&o.splitLeakageSafe, "split-leakage-safe", false, "deterministic parent-hash train/val split")
	fs.Float64Var(&o.valRatio, "val-ratio", 0.2, "validation ratio for --split-leakage-safe")
	fs.StringVar(&o.rewardSchedule, "reward-schedule", "linear", "RLVR reward schedule: linear|milestone")
	fs.Float64Var(&o.compileMarginPct, "compile-margin-pct", 5.0, "GAIN margin % for top milestone reward")
	fs.Float64Var(&o.stepDiscount, "step-discount", 1.0, "optional gamma in (0, 1) discounting positive rewards by lineage depth")
	fs.StringVar(&o.noteWriter, "note-writer", "any", "note authoring policy for set-policy: any|dream")
}

func cmdMemory(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: memory <append|verify|reindex|note|l0|recall|diff|regrade|closed-index|mixed-effects|export-rlvr|rewind-import|set-policy|export-bundle|import-bundle> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("memory "+sub, flag.ExitOnError)
	o := &memoryOptions{}
	defineMemoryFlags(fs, o)
	_ = fs.Parse(args[1:])

	if sub == "rewind-import" {
		return memoryRewindImport(o)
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
	case "append", "verify", "reindex", "note", "l0", "recall", "diff":
		return memoryEpisodeCmd(st, sub, o)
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
	pairID, admitted, reason, err := db.AdmitSlowFastPair(context.Background(), store.SlowFastPair{
		CampaignID:        o.campaign,
		BottleneckTag:     o.bottleneck,
		ArchTag:           o.archTag,
		WaveWidth:         o.waveWidth,
		BeforeSlice:       string(beforeRaw),
		AfterSlice:        string(afterRaw),
		DiffHunk:          diffHunk,
		SOLDelta:          o.speedupPct / 100.0,
		SpeedupPct:        o.speedupPct,
		Verified:          true,
		MonotoneAllShapes: true,
		LibEffPct:         o.libEffPct,
		RooflineRho:       o.rooflineRho,
	})
	if err != nil {
		return err
	}
	return printJSON(map[string]any{
		"id":       pairID,
		"admitted": admitted,
		"reason":   reason,
		"campaign": o.campaign,
	})
}

func memoryEpisodeCmd(st *memory.Store, sub string, o *memoryOptions) error {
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
		if err := printJSON(rep); err != nil {
			return err
		}
		if !rep.Passed {
			os.Exit(1)
		}
		return nil
	case "reindex":
		if err := st.Reindex(); err != nil {
			return err
		}
		return printJSON(map[string]any{"reindexed": true, "backend": st.SearchBackend()})
	case "note":
		b, err := os.ReadFile(o.file)
		if err != nil {
			return err
		}
		rep, err := st.WriteNote(o.slug, string(b), verify.MemoryLintConfig{StrictSources: o.strict})
		_ = printJSON(rep)
		return err
	case "l0":
		content, rep, err := st.RebuildL0Index(40)
		if err != nil {
			_ = printJSON(rep)
			return err
		}
		return printJSON(map[string]any{"index": content, "lint": rep})
	case "recall":
		hits, err := st.Recall(o.query, o.limit)
		if err != nil {
			return err
		}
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
	case "closed-index":
		rep, err := st.ClosedIndex(memory.ClosedIndexOptions{
			Case:       o.caseFilter,
			Family:     o.family,
			Keyword:    o.keyword,
			ClosedOnly: o.closedOnly,
			LedgerTSV:  o.ledgerTSV,
		})
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "mixed-effects":
		hits, err := st.FindMixedEffects()
		if err != nil {
			return err
		}
		return printJSON(hits)
	case "export-rlvr":
		if o.file == "" {
			return fmt.Errorf("--file <out.jsonl> is required for memory export-rlvr")
		}
		sum, err := st.ExportRLVR(memory.RLVRExportOptions{
			OutPath:                   o.file,
			OracleVersion:             o.oracleVer,
			DropZeroVarianceGroup:     o.closedOnly,
			IncludeSources:            true,
			BestStepOnly:              o.bestStepOnly,
			IncludeInitialCorrectness: o.includeInitialFix,
			KeepAntiHackNegatives:     o.keepAntiHack,
			SplitLeakageSafe:          o.splitLeakageSafe,
			ValRatio:                  o.valRatio,
			RewardSchedule:            o.rewardSchedule,
			CompileMarginPct:          o.compileMarginPct,
			StepDiscount:              o.stepDiscount,
		})
		if err != nil {
			return err
		}
		return printJSON(sum)
	case "export-bundle":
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
	case "import-bundle":
		if o.file == "" {
			return fmt.Errorf("--file <bundle.json> is required for memory import-bundle")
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
	default:
		return fmt.Errorf("unknown memory subcommand %q", sub)
	}
}
