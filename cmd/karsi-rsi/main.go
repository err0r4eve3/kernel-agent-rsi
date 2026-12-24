package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		usage()
		return nil
	}
	ctx := context.Background()
	switch args[0] {
	case "ingest":
		return cmdIngest(ctx, args[1:])
	case "curate":
		return cmdCurate(ctx, args[1:])
	case "audit":
		return cmdAudit(ctx, args[1:])
	case "export":
		return cmdExport(ctx, args[1:])
	case "regrade-rebuild":
		return cmdRegradeRebuild(ctx, args[1:])
	case "evolve-rules":
		return cmdEvolveRules(ctx, args[1:])
	case "evolve-harness":
		return cmdEvolveHarness(ctx, args[1:])
	case "flywheel":
		return cmdFlywheel(ctx, args[1:])
	case "rollback":
		return cmdRollback(args[1:])
	case "active-context":
		return cmdActiveContext(ctx, args[1:])
	case "transfer":
		return cmdTransfer(ctx, args[1:])
	case "rubrics":
		return cmdRubrics(ctx, args[1:])
	case "audit-trajectory":
		return cmdAuditTrajectory(ctx, args[1:])
	case "friction-export":
		return cmdFrictionExport(ctx, args[1:])
	case "distill":
		return cmdDistill(ctx, args[1:])
	case "eval-corpus":
		return cmdEvalCorpus(args[1:])
	default:
		return fmt.Errorf("unknown command %q", args[0])
	}
}

func usage() {
	fmt.Println(`karsi-rsi — Harness/Data RSI dual-loop and flywheel CLI (zero-Python, CGO_ENABLED=0)

Commands:
  ingest          Ingest L2 memory store and/or optimize-summary.json into SQLite Data RSI tables
  curate          Idempotently distill slow->fast pairs, experience edges, and ACE playbook bullets
  active-context  Render strictly byte-bounded active context for weak models
  transfer        Screen cross-campaign playbook bullets by arch/workload applicability into provisional state
  rubrics           Diagnose campaign submissions into implementation-agnostic behavioral rubrics + guidance
  audit-trajectory  Read-only framework RSI audit across campaign SQLite ledgers (T0, gate gaps, shapes, confirm)
  friction-export   Export workflow frictions as redacted JSONL in the format of the claude-rsi friction log
  distill           Offline Extract -> Distill -> 4-track gate into individual KB JSON cards (via gateway)
  audit           Run AutoSFT/Meta-Autodata dataset quality audit
  export          Export one redacted A/B/C/D dataset arm with manifest and SHA-256
  regrade-rebuild Apply non-destructive oracle regrade and rebuild chained A/B/C/D datasets
  evolve-rules    Mine failure clusters and gate declarative verifier_rules.json evolution
  evolve-harness  Run $HOME-outside 3-arm GEPA Pareto Harness RSI evolution
  eval-corpus     Evaluate Rust T0 + declarative verifier_rules.json precision/recall on real kernel corpora
  flywheel        Run full 4-stage Data -> Rules -> Harness -> Data rebuild cycle
  rollback        Rollback promoted verifier rules or live harness surface`)
}

func printJSON(v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}

func openDB(path string) (*store.DB, error) {
	if path == "" {
		return nil, fmt.Errorf("--db is required")
	}
	return store.Open(path)
}

func splitCSV(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func cmdIngest(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("ingest", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	arch := fs.String("arch", "", "architecture tag (e.g. gfx1100, c600)")
	oracleVer := fs.String("oracle-version", "oracle-v1", "oracle version tag")
	campaignDir := fs.String("campaign-dir", "", "optional campaign directory containing sources/<sha><ext>")
	memRoot := fs.String("memory-root", "", "optional memory.Store root")
	summaries := fs.String("summaries", "", "comma-separated optimize-summary.json paths")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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

func cmdCurate(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("curate", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	scope := fs.String("scope", "", "playbook scope (defaults to campaign)")
	minRepeat := fs.Int("min-repeat", 2, "minimum failure cluster repeat count")
	maxBullets := fs.Int("max-bullets", 24, "maximum active ACE playbook bullets")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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

func cmdActiveContext(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("active-context", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	bottleneck := fs.String("bottleneck", "", "optional bottleneck tag filter")
	arch := fs.String("arch", "", "optional arch tag filter")
	workloads := fs.String("workloads", "", "optional workloads.json path or comma-separated workload tags")
	maxBytes := fs.Int("max-bytes", 1536, "strict output byte cap")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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

func cmdTransfer(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("transfer", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	from := fs.String("from", "global", "comma-separated source scopes")
	to := fs.String("to", "", "target campaign ID")
	arch := fs.String("arch", "", "target GPU architecture tag")
	bottleneck := fs.String("bottleneck", "", "target operator or bottleneck tag")
	workloads := fs.String("workloads", "", "optional workloads.json path or comma-separated workload tags")
	maxSelect := fs.Int("max-select", 6, "max applicable bullets imported as provisional (1..8)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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

func cmdRubrics(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("rubrics", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "", "campaign ID")
	workloads := fs.String("workloads", "", "optional workloads.json path or comma-separated workload tags")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*campaignID) == "" {
		return fmt.Errorf("--campaign is required")
	}
	db, err := openDB(*dbPath)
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

func cmdAuditTrajectory(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("audit-trajectory", flag.ContinueOnError)
	dbSpec := fs.String("db", "", "comma-separated SQLite ledger file(s) or directory to scan read-only")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	format := fs.String("format", "json", "output format: json|md")
	outPath := fs.String("out", "", "optional output file path")
	baseMetricsPath := fs.String("baseline-metrics", "", "optional baseline HarnessCaseMetric JSON map for EfficiencyGate check")
	candMetricsPath := fs.String("candidate-metrics", "", "optional candidate HarnessCaseMetric JSON map for EfficiencyGate check")
	if err := fs.Parse(args); err != nil {
		return err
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

func cmdAudit(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("audit", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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

func cmdExport(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("export", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "", "campaign ID filter")
	arm := fs.String("arm", datarsi.ArmResampled, "A_raw|B_regraded|C_resampled|D_rewritten")
	outPath := fs.String("out", "", "output JSONL path")
	oracleVer := fs.String("oracle-version", "", "oracle version tag")
	regradeFile := fs.String("regrade-file", "", "optional memory.RegradeArtifact JSON")
	maxPerTpl := fs.Int("max-per-template", 2, "max samples per normalized template hash")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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
	})
	if err != nil {
		return err
	}
	return printJSON(m)
}

func cmdRegradeRebuild(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("regrade-rebuild", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "", "campaign ID filter")
	oracleVer := fs.String("oracle-version", "oracle-v2", "new oracle version tag")
	outDir := fs.String("out-dir", "", "output directory for A/B/C/D JSONL + manifests")
	regradeFile := fs.String("regrade-file", "", "optional memory.RegradeArtifact JSON")
	maxPerTpl := fs.Int("max-per-template", 2, "max samples per normalized template hash")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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

func cmdEvolveRules(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("evolve-rules", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	stateDir := fs.String("state-dir", ".karsi-rsi-state", "state directory for verifier_rules.json and backups")
	runID := fs.String("run-id", "", "optional run ID")
	minRepeat := fs.Int("min-repeat", 2, "minimum repeat count to mine rule")
	cleanDir := fs.String("clean-dir", "", "optional real legal kernel corpus directory (zero-FP gate)")
	advDir := fs.String("adversarial-dir", "", "optional real adversarial kernel corpus directory")
	enforcerPath := fs.String("enforcers", "", "optional enforcer registry JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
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
		EnforcerPath:         *enforcerPath,
	})
	if err != nil {
		return err
	}
	return printJSON(rec)
}

func cmdEvalCorpus(args []string) error {
	fs := flag.NewFlagSet("eval-corpus", flag.ContinueOnError)
	stateDir := fs.String("state-dir", ".karsi-rsi-state", "state directory containing verifier_rules.json")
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

func cmdEvolveHarness(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("evolve-harness", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	stateDir := fs.String("state-dir", ".karsi-rsi-state", "state directory")
	liveDir := fs.String("live-dir", "", "optional live harness directory")
	versionID := fs.String("version-id", "", "optional version ID")
	enforceCost := fs.Bool("enforce-cost-gate", false, "enforce RSI-Efficiency token cost ceilings")
	maxCostRatio := fs.Float64("max-cost-ratio", 0, "optional token cost ceiling ratio vs baseline")
	requireJoint := fs.Bool("require-joint-savings", false, "require net token reduction on jointly-solved tasks")
	maxBreakEven := fs.Int("max-break-even-tasks", 0, "optional maximum future tasks to amortize search cost")
	improverTokens := fs.Int("improver-tokens", 0, "improver tokens spent generating harness proposals")
	cleanDir := fs.String("clean-dir", "", "optional real legal kernel corpus directory (zero-FP gate)")
	advDir := fs.String("adversarial-dir", "", "optional real adversarial kernel corpus directory")
	policyPath := fs.String("lint-policy", "", "optional preflight lint policy JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	db, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rec, err := harness.RunHarnessRSI(ctx, db, harness.HarnessRSIConfig{
		VersionID:                 *versionID,
		CampaignID:                *campaignID,
		StateDir:                  *stateDir,
		LiveDir:                   *liveDir,
		RequireNoHarnessFail:      true,
		EnforceCostGate:           *enforceCost,
		MaxCostRatio:              *maxCostRatio,
		RequireJointSolvedSavings: *requireJoint,
		MaxBreakEvenTasks:         *maxBreakEven,
		ImproverTokens:            *improverTokens,
		CleanKernelDir:            *cleanDir,
		AdversarialKernelDir:      *advDir,
		LintPolicyPath:            *policyPath,
	})
	if err != nil {
		return err
	}
	return printJSON(rec)
}

func cmdFlywheel(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("flywheel", flag.ContinueOnError)
	dbPath := fs.String("db", "", "SQLite database path")
	campaignID := fs.String("campaign", "default", "campaign ID")
	arch := fs.String("arch", "", "architecture tag")
	oracleVer := fs.String("oracle-version", "oracle-v2", "oracle version tag")
	stateDir := fs.String("state-dir", ".karsi-rsi-state", "state directory")
	liveDir := fs.String("live-dir", "", "optional live harness directory")
	outDir := fs.String("out-dir", "", "output directory for flywheel report and A/B/C/D datasets")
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
	db, err := openDB(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	rep, err := harness.RunFlywheelCycle(ctx, db, harness.FlywheelConfig{
		RunID:               *runID,
		CampaignID:          *campaignID,
		ArchTag:             *arch,
		OracleVersion:       *oracleVer,
		StateDir:            *stateDir,
		LiveDir:             *liveDir,
		OutDir:              *outDir,
		CampaignDir:         *campaignDir,
		MemoryRoot:          *memRoot,
		SummaryPaths:        splitCSV(*summaries),
		RegradeArtifactPath: *regradeFile,
		MinClusterRepeats:   *minRepeat,
		MaxPerTemplateHash:  *maxPerTpl,
		ActiveContextBytes:  *ctxBytes,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRollback(args []string) error {
	fs := flag.NewFlagSet("rollback", flag.ContinueOnError)
	kind := fs.String("kind", "", "rules|harness")
	stateDir := fs.String("state-dir", ".karsi-rsi-state", "state directory")
	liveDir := fs.String("live-dir", "", "live harness directory (required for kind=harness)")
	runID := fs.String("run-id", "", "run/version ID to roll back")
	dbPath := fs.String("db", "", "optional SQLite database path to inspect recorded harness version")
	if err := fs.Parse(args); err != nil {
		return err
	}
	switch *kind {
	case "rules":
		return harness.RollbackVerifierRules(*stateDir, *runID)
	case "harness":
		if strings.TrimSpace(*dbPath) != "" {
			db, err := openDB(*dbPath)
			if err != nil {
				return err
			}
			defer db.Close()
			if _, err := db.GetHarnessVersion(context.Background(), *runID); err != nil {
				return fmt.Errorf("harness version %q not recorded in %s: %w", *runID, *dbPath, err)
			}
		}
		return harness.RollbackHarness(*stateDir, *liveDir, *runID)
	default:
		return fmt.Errorf("--kind must be rules or harness")
	}
}
