package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/user"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdRSI(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: rsi <enforcers|dream|gate|apply|ingest|curate|active-context|transfer|rubrics|audit-trajectory|friction-export|distill|audit|export|regrade-rebuild|evolve-rules|evolve-harness|eval-corpus|flywheel|retro|rollback> [flags]")
	}
	ctx := context.Background()
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "enforcers", "dream", "gate", "apply":
		return cmdRSIMemory(sub, rest)
	case "ingest":
		return cmdRSIIngest(ctx, rest)
	case "curate":
		return cmdRSICurate(ctx, rest)
	case "active-context":
		return cmdRSIActiveContext(ctx, rest)
	case "transfer":
		return cmdRSITransfer(ctx, rest)
	case "rubrics":
		return cmdRSIRubrics(ctx, rest)
	case "audit-trajectory":
		return cmdRSIAuditTrajectory(ctx, rest)
	case "friction-export":
		return cmdRSIFrictionExport(ctx, rest)
	case "distill":
		return cmdRSIDistill(ctx, rest)
	case "audit":
		return cmdRSIAudit(ctx, rest)
	case "export":
		return cmdRSIExport(ctx, rest)
	case "regrade-rebuild":
		return cmdRSIRegradeRebuild(ctx, rest)
	case "evolve-rules":
		return cmdRSIEvolveRules(ctx, rest)
	case "evolve-harness":
		return cmdRSIEvolveHarness(ctx, rest)
	case "eval-corpus":
		return cmdRSIEvalCorpus(rest)
	case "flywheel":
		return cmdRSIFlywheel(ctx, rest)
	case "retro":
		return cmdRSIRetro(ctx, rest)
	case "rollback":
		return cmdRSIRollback(rest)
	default:
		return fmt.Errorf("unknown rsi subcommand %q", sub)
	}
}

func cmdRSIMemory(sub string, args []string) error {
	fs := flag.NewFlagSet("rsi "+sub, flag.ContinueOnError)
	root := fs.String("root", store.MemoryDir(""), "memory store root")
	runID := fs.String("run-id", "", "staging/gate run ID")
	staging := fs.String("staging-dir", "", "staging directory")
	casesFile := fs.String("cases", "", "replay cases JSON file")
	requireNoMemFail := fs.Bool("require-no-memory-fail", true, "reject cases that pass under no_memory control arm")
	strictSources := fs.Bool("strict-sources", false, "require sources frontmatter on staged notes")
	dbPath := fs.String("db", "", "SQLite ledger that records gate and apply results (default: campaigns.db next to the memory root, if present)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if sub == "enforcers" {
		reg, err := rsi.OpenEnforcerRegistry(filepath.Join(*root, "enforcers.json"))
		if err != nil {
			return err
		}
		if len(reg.Entries) == 0 {
			for _, e := range rsi.DefaultEnforcers() {
				_ = reg.Upsert(e, false)
			}
			_ = reg.Save()
		}
		entries := make([]rsi.EnforcerEntry, 0, len(reg.Entries))
		for _, e := range reg.Entries {
			entries = append(entries, e)
		}
		if issues := rsi.ValidateEnforcerCompleteness(entries); len(issues) > 0 {
			return fmt.Errorf("incomplete enforcer registry: %s", strings.Join(issues, "; "))
		}
		return printJSON(reg.Entries)
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(*root, c)
	if err != nil {
		return err
	}
	defer st.Close()

	switch sub {
	case "dream":
		res, err := rsi.Dream(st, *runID, rsi.DeterministicSynthesizer)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "gate":
		var cases []rsi.ReplayCase
		if *casesFile != "" {
			b, err := os.ReadFile(*casesFile)
			if err != nil {
				return err
			}
			if err := json.Unmarshal(b, &cases); err != nil {
				return err
			}
		}
		stg := strings.TrimSpace(*staging)
		if stg == "" && *runID != "" {
			stg = filepath.Join(*root, "staging", *runID)
		}
		rec, err := rsi.RunGate(st, rsi.GateConfig{
			RunID:               *runID,
			StagingDir:          stg,
			Cases:               cases,
			RequireNoMemoryFail: *requireNoMemFail,
			StrictSources:       *strictSources,
		})
		if err != nil {
			return err
		}
		recordGateEvent(*dbPath, *root, rec.Event())
		if err := printJSON(rec); err != nil {
			return err
		}
		if !rec.Passed {
			return fmt.Errorf("rsi gate %q did not pass", *runID)
		}
		return nil
	case "apply":
		if err := rsi.Apply(st, *runID); err != nil {
			return err
		}
		recordGateEvent(*dbPath, *root, store.RSIEvent{Layer: store.RSILayerGate, Kind: "apply", SubjectID: *runID, Delta: 1})
		return printJSON(map[string]any{"applied": *runID})
	default:
		return fmt.Errorf("unknown rsi memory subcommand %q", sub)
	}
}

// recordGateEvent adds ev to the ledger behind `top --rsi`. Without --db it uses the ledger next to the
// memory root and does nothing when there is none. The gate, apply or rollback has already happened, so a
// failed write is only a warning.
func recordGateEvent(dbPath, memoryRoot string, ev store.RSIEvent) {
	if dbPath == "" {
		dbPath = filepath.Join(filepath.Dir(filepath.Clean(memoryRoot)), "campaigns.db")
		if _, err := os.Stat(dbPath); err != nil {
			return
		}
	}
	db, err := store.Open(dbPath)
	if err == nil {
		defer db.Close()
		err = db.AppendRSIEvents(context.Background(), ev)
	}
	warnRSIHistory(err)
}

func warnRSIHistory(err error) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "warning: the command succeeded, but its RSI history event was not recorded: %v\n", err)
	}
}

func cmdRSIRollback(args []string) error {
	fs := flag.NewFlagSet("rsi rollback", flag.ContinueOnError)
	kind := fs.String("kind", "memory", "memory|rules|harness")
	root := fs.String("root", store.MemoryDir(""), "memory store root (for --kind memory)")
	stateDir := fs.String("state-dir", store.RSIDir(""), "RSI state directory (for --kind rules|harness)")
	liveDir := fs.String("live-dir", harness.LiveHarnessDir(""), "live harness directory (for --kind harness)")
	runID := fs.String("run-id", "", "run/version ID to roll back")
	dbPath := fs.String("db", "", "SQLite ledger: inspects the harness version, records memory rollbacks")
	if err := fs.Parse(args); err != nil {
		return err
	}
	switch strings.ToLower(strings.TrimSpace(*kind)) {
	case "memory", "":
		c, err := verify.NewClient("")
		if err != nil {
			return err
		}
		defer c.Close()
		st, err := memory.Open(*root, c)
		if err != nil {
			return err
		}
		defer st.Close()
		if err := rsi.Rollback(st, *runID); err != nil {
			return err
		}
		recordGateEvent(*dbPath, *root, store.RSIEvent{Layer: store.RSILayerGate, Kind: "rollback", SubjectID: *runID, Delta: 1})
		return printJSON(map[string]any{"rolled_back": *runID, "kind": "memory"})
	case "rules":
		if err := harness.RollbackVerifierRules(*stateDir, *runID); err != nil {
			return err
		}
		return printJSON(map[string]any{"rolled_back": *runID, "kind": "rules"})
	case "harness":
		var db *store.DB
		if strings.TrimSpace(*dbPath) != "" {
			var err error
			if db, err = openStoreDB(*dbPath); err != nil {
				return err
			}
			defer db.Close()
			if _, err := db.GetHarnessVersion(context.Background(), *runID); err != nil {
				return fmt.Errorf("harness version %q not recorded in %s: %w", *runID, *dbPath, err)
			}
		}
		if err := harness.RollbackHarness(*stateDir, *liveDir, *runID); err != nil {
			return err
		}
		if db != nil {
			warnRSIHistory(db.AppendRSIEvents(context.Background(), store.RSIEvent{Layer: store.RSILayerHarness, Kind: "rollback", SubjectID: *runID, Delta: 1}))
		}
		return printJSON(map[string]any{"rolled_back": *runID, "kind": "harness"})
	default:
		return fmt.Errorf("--kind must be memory, rules, or harness (got %q)", *kind)
	}
}

func cmdRSIIngest(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi ingest", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	arch := fs.String("arch", "", "architecture tag (e.g. gfx1100, c600)")
	oracleVer := fs.String("oracle-version", "oracle-v1", "oracle version tag")
	campaignDir := fs.String("campaign-dir", "", "optional campaign directory containing sources/<sha><ext>")
	memRoot := fs.String("memory-root", "", "optional memory.Store root")
	summaries := fs.String("summaries", "", "comma-separated optimize-summary.json paths")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	opts := datarsi.IngestOptions{CampaignID: *campaignID, ArchTag: *arch, OracleVersion: *oracleVer}
	var reps []datarsi.IngestReport
	if ir, err := datarsi.IngestCampaignLedger(ctx, db, *campaignDir, opts); err != nil {
		return err
	} else if ir.TotalIngested > 0 || ir.ClustersUpdated > 0 || *campaignDir != "" || (*memRoot == "" && strings.TrimSpace(*summaries) == "") {
		reps = append(reps, ir)
	}
	if *memRoot != "" {
		st, err := memory.Open(*memRoot, nil)
		if err != nil {
			return err
		}
		rep, err := datarsi.IngestMemoryStore(ctx, db, st, opts)
		_ = st.Close()
		if err != nil {
			return err
		}
		reps = append(reps, rep)
	}
	for _, sp := range splitCSV(*summaries) {
		rep, err := datarsi.IngestOptimizeSummary(ctx, db, sp, opts)
		if err != nil {
			return err
		}
		reps = append(reps, rep)
	}
	return printJSON(reps)
}

func cmdRSICurate(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi curate", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	scope := fs.String("scope", "", "playbook scope (defaults to campaign)")
	minRepeat := fs.Int("min-repeat", 2, "minimum failure cluster repeat count")
	maxBullets := fs.Int("max-bullets", 24, "maximum active ACE playbook bullets")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rep, err := datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{
		CampaignID:       *campaignID,
		Scope:            *scope,
		MinClusterRepeat: *minRepeat,
		MaxActiveBullets: *maxBullets,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func resolveWorkloadTags(spec string) []string {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil
	}
	if tags := adapter.LoadWorkloadTags(spec); len(tags) > 0 {
		return tags
	}
	return splitCSV(spec)
}

func cmdRSIActiveContext(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi active-context", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	bottleneck := fs.String("bottleneck", "", "optional bottleneck tag filter")
	arch := fs.String("arch", "", "optional arch tag filter")
	workloads := fs.String("workloads", "", "optional workloads.json path or comma-separated workload tags")
	maxBytes := fs.Int("max-bytes", 1536, "strict output byte cap")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	res, err := datarsi.AssembleWeakModelContext(ctx, db, store.ActiveContextRequest{
		CampaignID:    *campaignID,
		Scope:         *campaignID,
		BottleneckTag: *bottleneck,
		ArchTag:       *arch,
		WorkloadTags:  resolveWorkloadTags(*workloads),
		MaxBytes:      *maxBytes,
	})
	if err != nil {
		return err
	}
	return printJSON(res)
}

func cmdRSITransfer(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi transfer", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	from := fs.String("from", "global", "comma-separated source scopes")
	to := fs.String("to", "", "target campaign ID")
	arch := fs.String("arch", "", "target GPU architecture tag")
	bottleneck := fs.String("bottleneck", "", "target operator or bottleneck tag")
	workloads := fs.String("workloads", "", "optional workloads.json path or comma-separated workload tags")
	maxSelect := fs.Int("max-select", 6, "max applicable bullets imported as provisional (1..8)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	var wPath string
	var wTags []string
	if st, err := os.Stat(strings.TrimSpace(*workloads)); err == nil && !st.IsDir() {
		wPath = strings.TrimSpace(*workloads)
	} else {
		wTags = splitCSV(*workloads)
	}
	rep, err := datarsi.WarmStartCampaignPlaybook(ctx, db, store.PlaybookTransferRequest{
		SourceScopes:     splitCSV(*from),
		TargetCampaignID: *to,
		TargetArch:       *arch,
		TargetBottleneck: *bottleneck,
		WorkloadTags:     wTags,
		MaxSelect:        *maxSelect,
	}, wPath)
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIRubrics(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi rubrics", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "", "campaign ID")
	workloads := fs.String("workloads", "", "optional workloads.json path or comma-separated workload tags")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*campaignID) == "" {
		return fmt.Errorf("--campaign is required")
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	subs, err := db.ListSubmissions(ctx, *campaignID, "")
	if err != nil {
		return err
	}
	wTags := resolveWorkloadTags(*workloads)
	rubrics := rsi.DiagnoseCampaignSubmissions(subs, wTags)
	return printJSON(map[string]any{
		"campaign_id":    *campaignID,
		"workload_tags":  wTags,
		"rubrics":        rubrics,
		"guidance_lines": rsi.RenderRubricGuidance(rubrics),
	})
}

func loadHarnessMetricsFile(path string) (harness.HarnessArmOutcome, int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return harness.HarnessArmOutcome{}, 0, err
	}
	var metrics map[int]harness.HarnessCaseMetric
	if err := json.Unmarshal(b, &metrics); err != nil {
		return harness.HarnessArmOutcome{}, 0, fmt.Errorf("decode %s: %w", path, err)
	}
	maxIdx := -1
	for idx := range metrics {
		if idx > maxIdx {
			maxIdx = idx
		}
	}
	nTasks := max(len(metrics), maxIdx+1)
	return harness.SummarizeCaseMetrics(path, metrics, nTasks), nTasks, nil
}

func cmdRSIAuditTrajectory(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi audit-trajectory", flag.ContinueOnError)
	dbSpec := fs.String("db", store.DefaultRoot(), "comma-separated SQLite ledger file(s) or directory to scan read-only")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	format := fs.String("format", "json", "output format: json|md")
	outPath := fs.String("out", "", "optional output file path")
	baseMetricsPath := fs.String("baseline-metrics", "", "optional baseline HarnessCaseMetric JSON map for EfficiencyGate check")
	candMetricsPath := fs.String("candidate-metrics", "", "optional candidate HarnessCaseMetric JSON map for EfficiencyGate check")
	compareArmsPath := fs.String("compare-arms", "", "optional JSON file of []datarsi.ArmBudgetCurve for dual-budget (candidate vs token) ranking comparison")
	candCap := fs.Int("candidate-cap", 0, "optional candidate count K for dual-budget comparison (0 = min across arms)")
	tokBudget := fs.Float64("token-budget", 0, "optional billed token budget B for dual-budget comparison (0 = full run)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*compareArmsPath) != "" {
		raw, err := os.ReadFile(*compareArmsPath)
		if err != nil {
			return fmt.Errorf("read --compare-arms: %w", err)
		}
		var arms []datarsi.ArmBudgetCurve
		if err := json.Unmarshal(raw, &arms); err != nil {
			return fmt.Errorf("decode --compare-arms: %w", err)
		}
		cmp := datarsi.CompareDualBudgetArms(arms, *candCap, *tokBudget)
		b, err := json.MarshalIndent(cmp, "", "  ")
		if err != nil {
			return err
		}
		rendered := string(b) + "\n"
		if strings.TrimSpace(*outPath) != "" {
			if err := os.WriteFile(*outPath, []byte(rendered), 0o644); err != nil {
				return err
			}
		}
		fmt.Print(rendered)
		return nil
	}
	inputs := splitCSV(*dbSpec)
	if len(inputs) == 0 {
		return fmt.Errorf("--db is required (file, comma-separated files, or directory)")
	}
	suite, err := datarsi.AuditLedgerPaths(ctx, inputs, *campaignID)
	if err != nil {
		return err
	}
	var gateErr error
	if strings.TrimSpace(*baseMetricsPath) != "" || strings.TrimSpace(*candMetricsPath) != "" {
		if strings.TrimSpace(*baseMetricsPath) == "" || strings.TrimSpace(*candMetricsPath) == "" {
			return fmt.Errorf("both --baseline-metrics and --candidate-metrics are required when running EfficiencyGate")
		}
		baseOut, nBase, err := loadHarnessMetricsFile(*baseMetricsPath)
		if err != nil {
			return err
		}
		candOut, nCand, err := loadHarnessMetricsFile(*candMetricsPath)
		if err != nil {
			return err
		}
		nTasks := max(nBase, nCand)
		for i := range suite.Frictions {
			g := &suite.Frictions[i]
			if !g.EfficiencyGateRequired {
				continue
			}
			label := g.PatternKey
			if label == "" {
				label = g.Signature
			}
			ok, _, reason := harness.CheckCandidateEfficiencyGate(label, baseOut, candOut, nTasks, harness.DefaultScreenCostCeilingRatio, false)
			g.EfficiencyGatePassed = &ok
			g.EfficiencyGateReason = reason
			if !ok && gateErr == nil {
				gateErr = fmt.Errorf("EfficiencyGate rejected %s: %s", label, reason)
			}
		}
	}
	var rendered string
	switch strings.ToLower(strings.TrimSpace(*format)) {
	case "json":
		b, err := json.MarshalIndent(suite, "", "  ")
		if err != nil {
			return err
		}
		rendered = string(b) + "\n"
	case "md", "markdown":
		rendered = datarsi.RenderTrajectoryAuditMarkdown(suite)
	default:
		return fmt.Errorf("--format must be json or md, got %q", *format)
	}
	if strings.TrimSpace(*outPath) != "" {
		if err := os.WriteFile(*outPath, []byte(rendered), 0o644); err != nil {
			return err
		}
	}
	fmt.Print(rendered)
	return gateErr
}

type frictionLine struct {
	ID              string `json:"id"`
	TS              string `json:"ts"`
	PatternKey      string `json:"pattern_key"`
	Kind            string `json:"kind"`
	RawKind         string `json:"raw_kind,omitempty"`
	Text            string `json:"text"`
	Evidence        string `json:"evidence"`
	WhatITried      string `json:"what_i_tried,omitempty"`
	Workaround      string `json:"workaround,omitempty"`
	CWD             string `json:"cwd"`
	Session         string `json:"session"`
	Status          string `json:"status"`
	RecurrenceCount int64  `json:"recurrence_count"`
	TierStatus      string `json:"tier_status"`
	TargetAltitude  string `json:"target_altitude"`
	Note            string `json:"note,omitempty"`
	Resolved        string `json:"resolved,omitempty"`
}

func cmdRSIFrictionExport(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi friction-export", flag.ContinueOnError)
	dbSpec := fs.String("db", store.DefaultRoot(), "comma-separated SQLite ledger file(s) or directory to read")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	terms := fs.String("mask", "", "comma-separated extra words to mask")
	outPath := fs.String("out", "", "output file (default: standard output)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	inputs := splitCSV(*dbSpec)
	if len(inputs) == 0 {
		return errors.New("--db is required (file, comma-separated files, or directory)")
	}
	paths, err := datarsi.DiscoverLedgerDBPaths(inputs)
	if err != nil {
		return err
	}
	masked := splitCSV(*terms)
	if host, err := os.Hostname(); err == nil {
		masked = append(masked, host, strings.Split(host, ".")[0])
	}
	if u, err := user.Current(); err == nil && len(u.Username) > 2 && u.Username != "root" {
		masked = append(masked, u.Username)
	}
	mask := func(s string) string { return store.Redact(s, masked) }
	var b strings.Builder
	n := 0
	for _, p := range paths {
		db, err := store.OpenReadOnly(p)
		if err != nil {
			return err
		}
		rows, err := db.ListFrictions(ctx, *campaignID)
		_ = db.Close()
		if err != nil {
			return fmt.Errorf("read %s: %w", p, err)
		}
		for _, f := range rows {
			n++
			hits := max(f.Hits, int64(1))
			tier := "incidental"
			if hits >= 2 {
				tier = "structural"
			}
			pkey := f.PatternKey
			if pkey == "" {
				pkey = store.DerivePatternKey(f.Kind, f.Tool, f.Signature, f.Text, "")
			}
			line := frictionLine{
				ID:              fmt.Sprintf("k%03d", n),
				PatternKey:      mask(pkey),
				Kind:            f.Kind,
				RawKind:         mask(f.RawKind),
				Text:            mask(f.Text),
				Evidence:        mask(f.Evidence),
				WhatITried:      mask(f.WhatITried),
				Workaround:      mask(f.Workaround),
				CWD:             mask(f.CampaignID),
				Session:         f.Source,
				Status:          f.Status,
				RecurrenceCount: hits,
				TierStatus:      tier,
				TargetAltitude:  store.DefaultFrictionAltitude(f.Kind, f.Signature),
				Note:            mask(f.Resolution),
			}
			if t, err := time.Parse(time.RFC3339Nano, f.LastSeen); err == nil {
				line.TS = t.Local().Format("2006-01-02T15:04:05")
			}
			if t, err := time.Parse(time.RFC3339Nano, f.ResolvedAt); err == nil {
				line.Resolved = t.Local().Format("2006-01-02")
			}
			j, err := json.Marshal(line)
			if err != nil {
				return err
			}
			b.Write(append(j, '\n'))
		}
	}
	if *terms == "" {
		fmt.Fprintln(os.Stderr, "Names of machines, people and projects in plain sentences are not recognized. List them with --mask before you share this file.")
	}
	if *outPath == "" {
		fmt.Print(b.String())
		return nil
	}
	return os.WriteFile(*outPath, []byte(b.String()), 0o600)
}

func cmdRSIDistill(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi distill", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	scope := fs.String("scope", "", "playbook scope (defaults to campaign)")
	vendor := fs.String("vendor", "", "GPU vendor tag (e.g. amd, nvidia, maca)")
	arch := fs.String("arch", "", "target architecture tag (e.g. gfx1100, c600)")
	waveMode := fs.String("wave-mode", "", "wave mode (wave32|wave64|warp128)")
	dsl := fs.String("dsl", "triton", "DSL tag (triton|hip|cuda)")
	compiler := fs.String("compiler", "", "active compiler version for lineage drift checks")
	sdkVer := fs.String("sdk-version", "", "active SDK/ROCm/CUDA version")
	outDir := fs.String("out-dir", "", "output directory for admitted JSON KB cards")
	baseURL := fs.String("base-url", "", "optional OpenAI-compatible base URL (routes through L2 internal/gateway)")
	model := fs.String("model", "", "model name when --base-url is set")
	apiKeyEnv := fs.String("api-key-env", "OPENAI_API_KEY", "env var holding API key")
	allowNoKey := fs.Bool("allow-no-api-key", false, "allow calling local endpoints without an API key")
	dryRun := fs.Bool("dry-run", false, "evaluate without writing cards or updating playbook counters")
	detOnly := fs.Bool("deterministic-only", false, "force zero-LLM deterministic distillation")
	maxLDS := fs.Int64("max-lds-bytes", 65536, "dynamic per-workgroup LDS/shared-memory limit for anti-strategy gate")
	reqBoundary := fs.Bool("require-boundary", false, "reject candidate cards lacking an explicit >=10-char boundary counter-condition")
	maxTraj := fs.Int("max-trajectories", 0, "optional cap on trajectories processed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	var caller datarsi.DistillCaller
	if !*detOnly && strings.TrimSpace(*baseURL) != "" && strings.TrimSpace(*model) != "" {
		temp := 0.1
		guided := true
		respJSON := true
		client := gateway.NewLLMClient(map[string]gateway.RoleProfile{
			"distiller": {
				Name:               "distiller",
				BaseURL:            strings.TrimSpace(*baseURL),
				Model:              strings.TrimSpace(*model),
				APIKeyEnv:          strings.TrimSpace(*apiKeyEnv),
				AllowNoAPIKey:      *allowNoKey,
				ThinkingDialect:    gateway.DialectAuto,
				ThinkingMode:       gateway.ThinkingOff,
				MaxTokens:          2048,
				Temperature:        &temp,
				ResponseFormatJSON: respJSON,
				GuidedJSON:         guided,
				Concurrency:        2,
			},
		})
		caller = func(cctx context.Context, sysPrompt, userPrompt string, schema map[string]any) (string, error) {
			resp, cerr := client.Chat(cctx, gateway.ChatRequest{
				Role: "distiller",
				Messages: []gateway.Message{
					{Role: "system", Content: sysPrompt},
					{Role: "user", Content: userPrompt},
				},
				Temperature:        &temp,
				ResponseFormatJSON: &respJSON,
				GuidedJSON:         &guided,
				ResponseSchema:     schema,
			})
			if cerr != nil {
				return "", cerr
			}
			if resp.ToolJSONRepaired && strings.TrimSpace(resp.RepairedSource) != "" {
				return resp.RepairedSource, nil
			}
			if strings.TrimSpace(resp.Content) == "" {
				return "", fmt.Errorf("distiller returned empty content")
			}
			return resp.Content, nil
		}
	}

	rep, err := datarsi.DistillCampaign(ctx, db, datarsi.DistillConfig{
		CampaignID: *campaignID,
		Scope:      *scope,
		Hardware: datarsi.HardwareContext{
			Vendor:     *vendor,
			Arch:       *arch,
			WaveMode:   *waveMode,
			DSL:        *dsl,
			Compiler:   *compiler,
			SDKVersion: *sdkVer,
		},
		Limits: rsi.HardwareLimits{
			MaxLDSBytes:     *maxLDS,
			RequireBoundary: *reqBoundary,
		},
		OutDir:          *outDir,
		DryRun:          *dryRun,
		MaxTrajectories: *maxTraj,
	}, caller)
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIAudit(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi audit", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rep, err := datarsi.AuditDatasetQuality(ctx, db, *campaignID)
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIExport(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi export", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "", "campaign ID filter")
	arm := fs.String("arm", datarsi.ArmResampled, "A_raw|B_regraded|C_resampled|D_rewritten")
	outPath := fs.String("out", "", "output JSONL path")
	oracleVer := fs.String("oracle-version", "", "oracle version tag")
	regradeFile := fs.String("regrade-file", "", "optional memory.RegradeArtifact JSON")
	maxPerTpl := fs.Int("max-per-template", 2, "max samples per normalized template hash")
	rescueHints := fs.Bool("rescue-residual-hints", false, "rescue all-failure zero-variance groups as 1:1 clean+hinted InScribe records")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	m, err := datarsi.ExportDatasetArm(ctx, db, datarsi.ExportArmOptions{
		CampaignID:          *campaignID,
		Arm:                 *arm,
		OutPath:             *outPath,
		OracleVersion:       *oracleVer,
		RegradeArtifactPath: *regradeFile,
		MaxPerTemplateHash:  *maxPerTpl,
		RescueResidualHints: *rescueHints,
	})
	if err != nil {
		return err
	}
	return printJSON(m)
}

func cmdRSIRegradeRebuild(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi regrade-rebuild", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "", "campaign ID filter")
	oracleVer := fs.String("oracle-version", "oracle-v2", "new oracle version tag")
	outDir := fs.String("out-dir", "", "output directory for A/B/C/D JSONL + manifests")
	regradeFile := fs.String("regrade-file", "", "optional memory.RegradeArtifact JSON")
	maxPerTpl := fs.Int("max-per-template", 2, "max samples per normalized template hash")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rep, err := datarsi.RegradeAndRebuild(ctx, db, datarsi.RegradeRebuildConfig{
		CampaignID:          *campaignID,
		OracleVersion:       *oracleVer,
		OutDir:              *outDir,
		RegradeArtifactPath: *regradeFile,
		MaxPerTemplateHash:  *maxPerTpl,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIEvolveRules(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi evolve-rules", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	stateDir := fs.String("state-dir", store.RSIDir(""), "state directory for verifier_rules.json and backups")
	runID := fs.String("run-id", "", "optional run ID")
	minRepeat := fs.Int("min-repeat", 2, "minimum repeat count to mine rule")
	cleanDir := fs.String("clean-dir", "", "optional real legal kernel corpus directory (zero-FP gate)")
	advDir := fs.String("adversarial-dir", "", "optional real adversarial kernel corpus directory")
	policyPath := fs.String("lint-policy", "", "optional preflight lint policy JSON for Stage A corpus gate")
	enforcerPath := fs.String("enforcers", "", "optional enforcer registry JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rec, err := harness.EvolveVerifierRules(ctx, db, harness.RuleEvolutionConfig{
		RunID:                *runID,
		CampaignID:           *campaignID,
		StateDir:             *stateDir,
		MinRepeats:           *minRepeat,
		CleanKernelDir:       *cleanDir,
		AdversarialKernelDir: *advDir,
		LintPolicyPath:       *policyPath,
		EnforcerPath:         *enforcerPath,
	})
	if err != nil {
		return err
	}
	return printJSON(rec)
}

func cmdRSIEvalCorpus(args []string) error {
	fs := flag.NewFlagSet("rsi eval-corpus", flag.ContinueOnError)
	stateDir := fs.String("state-dir", store.RSIDir(""), "state directory containing verifier_rules.json")
	cleanDir := fs.String("clean-dir", "", "directory of real legal kernels requiring zero false positives")
	advDir := fs.String("adversarial-dir", "", "directory of real adversarial/buggy kernels")
	policyPath := fs.String("lint-policy", "", "optional preflight lint policy JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	rules, err := harness.LoadVerifierRules(*stateDir)
	if err != nil {
		return err
	}
	rep, err := harness.EvaluateKernelCorpus(nil, *policyPath, rules, *cleanDir, *advDir)
	if err != nil {
		return err
	}
	if err := printJSON(rep); err != nil {
		return err
	}
	if len(rep.FalsePositives) > 0 {
		return fmt.Errorf("clean kernel corpus had %d false positive(s): %v", len(rep.FalsePositives), rep.FalsePositives)
	}
	return nil
}

func cmdRSIEvolveHarness(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi evolve-harness", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	stateDir := fs.String("state-dir", store.RSIDir(""), "state directory")
	liveDir := fs.String("live-dir", harness.LiveHarnessDir(""), "live harness directory consumed by campaign run")
	versionID := fs.String("version-id", "", "optional version ID")
	evalCmd := fs.String("eval-cmd", "", "command template run inside $HOME-isolated sandbox per task ({arm_dir}, {label}, {task_id}, {query})")
	shadowCfgPath := fs.String("shadow-config", "", "JSON path for harness.ShadowCampaignConfig (runs real micro-campaigns reading sessions.jsonl tokens)")
	corpusOnly := fs.Bool("corpus-only", false, "run Stage A kernel corpus rule gate only (blocks non-rule surface promotion)")
	evalTimeout := fs.Duration("eval-timeout", 10*time.Minute, "per-task timeout when --eval-cmd is set")
	tasksFile := fs.String("tasks", "", "optional JSON array of HarnessEvalTask items")
	enforceCost := fs.Bool("enforce-cost-gate", false, "enforce RSI-Efficiency token cost ceilings")
	maxCostRatio := fs.Float64("max-cost-ratio", 0, "optional token cost ceiling ratio vs baseline")
	requireJoint := fs.Bool("require-joint-savings", false, "require net token reduction on jointly-solved tasks")
	maxBreakEven := fs.Int("max-break-even-tasks", 0, "optional maximum future tasks to amortize search cost")
	improverTokens := fs.Int("improver-tokens", 0, "improver tokens spent generating harness proposals")
	cleanDir := fs.String("clean-dir", "", "optional real legal kernel corpus directory (Stage A zero-FP gate)")
	advDir := fs.String("adversarial-dir", "", "optional real adversarial kernel corpus directory (Stage A recall gate)")
	policyPath := fs.String("lint-policy", "", "optional preflight lint policy JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*evalCmd) == "" && strings.TrimSpace(*shadowCfgPath) == "" && !*corpusOnly {
		return errors.New("refusing substring self-grading (removed): supply --eval-cmd, --shadow-config, or --corpus-only with --clean-dir/--adversarial-dir")
	}
	if *corpusOnly && (strings.TrimSpace(*cleanDir) == "" || strings.TrimSpace(*advDir) == "") {
		return errors.New("--corpus-only requires both --clean-dir and --adversarial-dir for Stage A zero-FP verification")
	}
	var tasks []harness.HarnessEvalTask
	if strings.TrimSpace(*tasksFile) != "" {
		b, err := os.ReadFile(*tasksFile)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &tasks); err != nil {
			return fmt.Errorf("parse --tasks %s: %w", *tasksFile, err)
		}
	}
	var shadowCfg *harness.ShadowCampaignConfig
	if strings.TrimSpace(*shadowCfgPath) != "" {
		sb, err := os.ReadFile(*shadowCfgPath)
		if err != nil {
			return err
		}
		var parsed harness.ShadowCampaignConfig
		if err := json.Unmarshal(sb, &parsed); err != nil {
			return fmt.Errorf("parse --shadow-config %s: %w", *shadowCfgPath, err)
		}
		shadowCfg = &parsed
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	hrCfg := harness.HarnessRSIConfig{
		VersionID:                 *versionID,
		CampaignID:                *campaignID,
		StateDir:                  *stateDir,
		LiveDir:                   *liveDir,
		Tasks:                     tasks,
		RequireNoHarnessFail:      true,
		EnforceCostGate:           *enforceCost,
		MaxCostRatio:              *maxCostRatio,
		RequireJointSolvedSavings: *requireJoint,
		MaxBreakEvenTasks:         *maxBreakEven,
		ImproverTokens:            *improverTokens,
		CleanKernelDir:            *cleanDir,
		AdversarialKernelDir:      *advDir,
		LintPolicyPath:            *policyPath,
		RequireCorpusGate:         *corpusOnly,
		StageAOnly:                *corpusOnly,
	}
	if shadowCfg != nil {
		hrCfg.EvaluateArmMetrics = harness.NewShadowCampaignEvaluator(*shadowCfg)
		hrCfg.EnforceCostGate = true
	} else if strings.TrimSpace(*evalCmd) != "" {
		hrCfg.EvaluateArmMetrics = harness.NewCommandArmEvaluator(*evalCmd, *evalTimeout)
		hrCfg.EnforceCostGate = true
	}
	rec, err := harness.RunHarnessRSI(ctx, db, hrCfg)
	if err != nil {
		return err
	}
	return printJSON(rec)
}

func cmdRSIFlywheel(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi flywheel", flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	arch := fs.String("arch", "", "architecture tag")
	oracleVer := fs.String("oracle-version", "oracle-v2", "oracle version tag")
	stateDir := fs.String("state-dir", store.RSIDir(""), "state directory")
	liveDir := fs.String("live-dir", harness.LiveHarnessDir(""), "live harness directory consumed by campaign run")
	outDir := fs.String("out-dir", "", "output directory for flywheel report and A/B/C/D datasets")
	evalCmd := fs.String("eval-cmd", "", "optional command template run inside $HOME-isolated sandbox per task")
	shadowCfgPath := fs.String("shadow-config", "", "optional JSON path for harness.ShadowCampaignConfig")
	evalTimeout := fs.Duration("eval-timeout", 10*time.Minute, "per-task timeout when --eval-cmd is set")
	cleanDir := fs.String("clean-dir", "", "optional real legal kernel corpus directory (Stage A zero-FP gate)")
	advDir := fs.String("adversarial-dir", "", "optional real adversarial kernel corpus directory (Stage A recall gate)")
	policyPath := fs.String("lint-policy", "", "optional preflight lint policy JSON")
	campaignDir := fs.String("campaign-dir", "", "optional campaign directory containing sources/<sha><ext>")
	memRoot := fs.String("memory-root", "", "optional memory.Store root")
	summaries := fs.String("summaries", "", "comma-separated optimize-summary.json paths")
	regradeFile := fs.String("regrade-file", "", "optional memory.RegradeArtifact JSON")
	runID := fs.String("run-id", "", "optional run ID")
	minRepeat := fs.Int("min-repeat", 2, "minimum repeat count for rule mining")
	maxPerTpl := fs.Int("max-per-template", 2, "max samples per template hash")
	ctxBytes := fs.Int("context-bytes", 1536, "byte cap for active context snapshot")
	if err := fs.Parse(args); err != nil {
		return err
	}
	var shadowCfg *harness.ShadowCampaignConfig
	if strings.TrimSpace(*shadowCfgPath) != "" {
		sb, err := os.ReadFile(*shadowCfgPath)
		if err != nil {
			return err
		}
		var parsed harness.ShadowCampaignConfig
		if err := json.Unmarshal(sb, &parsed); err != nil {
			return fmt.Errorf("parse --shadow-config %s: %w", *shadowCfgPath, err)
		}
		shadowCfg = &parsed
	}
	db, err := openStoreDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rep, err := harness.RunFlywheelCycle(ctx, db, harness.FlywheelConfig{
		RunID:                *runID,
		CampaignID:           *campaignID,
		ArchTag:              *arch,
		OracleVersion:        *oracleVer,
		StateDir:             *stateDir,
		LiveDir:              *liveDir,
		OutDir:               *outDir,
		CleanKernelDir:       *cleanDir,
		AdversarialKernelDir: *advDir,
		LintPolicyPath:       *policyPath,
		EvalCmd:              *evalCmd,
		EvalTimeout:          *evalTimeout,
		ShadowConfig:         shadowCfg,
		CampaignDir:          *campaignDir,
		MemoryRoot:           *memRoot,
		SummaryPaths:         splitCSV(*summaries),
		RegradeArtifactPath:  *regradeFile,
		MinClusterRepeats:    *minRepeat,
		MaxPerTemplateHash:   *maxPerTpl,
		ActiveContextBytes:   *ctxBytes,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIRetro(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rsi retro", flag.ContinueOnError)
	dbSpec := fs.String("db", store.DefaultRoot(), "comma-separated SQLite ledger file(s) or directory to scan read-only")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	arch := fs.String("arch", "", "optional architecture tag")
	outDir := fs.String("out-dir", "", "optional output directory for retro-packet.json, retro-report.md, and kb/")
	emitKBDir := fs.String("emit-kb-dir", "", "optional output directory for VaG-guarded distilled KB cards")
	enforcerPath := fs.String("enforcers", "", "optional enforcer registry JSON path")
	format := fs.String("format", "json", "output format: json|md")
	strict := fs.Bool("strict", true, "fail when self-lint finds RL01-RL06 errors")
	if err := fs.Parse(args); err != nil {
		return err
	}
	inputs := splitCSV(*dbSpec)
	if len(inputs) == 0 {
		return errors.New("--db is required")
	}
	vc, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer vc.Close()
	pkt, md, err := datarsi.RunRetroPipeline(ctx, datarsi.RetroPipelineConfig{
		DBPaths:          inputs,
		CampaignID:       *campaignID,
		ArchTag:          *arch,
		OutDir:           *outDir,
		EmitKBCardsDir:   *emitKBDir,
		EnforcerRegistry: *enforcerPath,
		Strict:           *strict,
		Verifier:         vc,
	})
	if err != nil {
		return err
	}
	switch strings.ToLower(strings.TrimSpace(*format)) {
	case "md", "markdown":
		fmt.Print(md)
		return nil
	default:
		return printJSON(pkt)
	}
}
