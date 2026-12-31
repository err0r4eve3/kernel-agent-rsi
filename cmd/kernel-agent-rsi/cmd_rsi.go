package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"os/user"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type rsiOptions struct {
	dbPath           string
	campaignID       string
	arch             string
	stateDir         string
	liveDir          string
	outDir           string
	outPath          string
	root             string
	runID            string
	kind             string
	casesFile        string
	requireNoMemFail bool
	apply            bool
	campaignDir      string
	summaries        string
	curate           bool
	transferFrom     string
	bottleneck       string
	workloads        string
	maxBytes         int
	dataset          bool
	rubrics          bool
	format           string
	mask             string
	vendor           string
	baseURL          string
	model            string
	allowNoKey       bool
	dryRun           bool
	detOnly          bool
	arm              string
	oracleVer        string
	regradeFile      string
	cleanDir         string
	advDir           string
	policyPath       string
	evalOnly         bool
	evalCmd          string
	shadowCfgPath    string
	corpusOnly       bool
	tasksFile        string
	enforcerPath     string
	strict           bool
}

func defineRSIFlags(fs *flag.FlagSet, sub string, o *rsiOptions) {
	defaultDB := store.CampaignsDBPath("")
	switch sub {
	case "audit", "friction-export", "retro":
		defaultDB = store.DefaultRoot()
	case "dream", "rollback", "harvest":
		defaultDB = "" // memory: the ledger next to the memory root, when there is one; harness: the default ledger
	}
	defaultCamp := "default"
	switch sub {
	case "audit", "friction-export", "export", "retro", "harvest":
		defaultCamp = ""
	}
	defaultRoot := store.MemoryDir("")
	if sub == "ingest" || sub == "flywheel" || sub == "harvest" {
		defaultRoot = ""
	}
	fs.StringVar(&o.dbPath, "db", defaultDB, "SQLite database path or directory")
	fs.StringVar(&o.campaignID, "campaign", defaultCamp, "campaign ID")
	fs.StringVar(&o.arch, "arch", "", "architecture tag (e.g. sm_89, gfx1100, c600)")
	fs.StringVar(&o.stateDir, "state-dir", store.RSIDir(""), "RSI state directory")
	fs.StringVar(&o.liveDir, "live-dir", harness.LiveHarnessDir(""), "live harness directory consumed by campaign run")
	fs.StringVar(&o.outDir, "out-dir", "", "optional output directory")
	fs.StringVar(&o.outPath, "out", "", "optional output file path")
	fs.StringVar(&o.root, "root", defaultRoot, "memory store root")
	fs.StringVar(&o.runID, "run-id", "", "staging/gate/harness/rollback run or version ID")
	fs.StringVar(&o.kind, "kind", "memory", "rollback kind: memory|rules|harness")
	fs.StringVar(&o.casesFile, "cases", "", "replay cases JSON file for dream gate")
	fs.BoolVar(&o.requireNoMemFail, "require-no-memory-fail", true, "reject cases that pass under no_memory control arm")
	fs.BoolVar(&o.apply, "apply", false, "run Dream -> Gate -> Apply in one step")
	fs.StringVar(&o.campaignDir, "campaign-dir", "", "optional campaign directory containing sources/<sha><ext>")
	fs.StringVar(&o.summaries, "summaries", "", "comma-separated optimize-summary.json paths")
	fs.BoolVar(&o.curate, "curate", true, "run online ACE playbook curation after ingest")
	fs.StringVar(&o.transferFrom, "transfer-from", "", "comma-separated source scopes to transfer into --campaign")
	fs.StringVar(&o.bottleneck, "bottleneck", "", "optional bottleneck tag filter")
	fs.StringVar(&o.workloads, "workloads", "", "optional workloads.json path or comma-separated workload tags")
	fs.IntVar(&o.maxBytes, "max-bytes", 1536, "strict output byte cap for active context")
	fs.BoolVar(&o.dataset, "dataset", false, "run dataset quality audit instead of trajectory audit")
	fs.BoolVar(&o.rubrics, "rubrics", false, "include campaign rubric diagnosis")
	fs.StringVar(&o.format, "format", "json", "output format: json|md|html")
	fs.StringVar(&o.mask, "mask", "", "comma-separated extra words to mask (friction-export)")
	fs.StringVar(&o.vendor, "vendor", "", "GPU vendor tag (distill)")
	fs.StringVar(&o.baseURL, "base-url", "", "optional OpenAI-compatible base URL (distill via internal/gateway)")
	fs.StringVar(&o.model, "model", "", "model name when --base-url is set")
	fs.BoolVar(&o.allowNoKey, "allow-no-api-key", false, "allow calling local endpoints without an API key")
	fs.BoolVar(&o.dryRun, "dry-run", false, "evaluate without writing cards or updating playbook counters")
	fs.BoolVar(&o.detOnly, "deterministic-only", false, "force zero-LLM deterministic distillation")
	fs.StringVar(&o.arm, "arm", datarsi.ArmResampled, "A_raw|B_regraded|C_resampled|D_rewritten")
	fs.StringVar(&o.oracleVer, "oracle-version", "", "oracle version tag (default: "+memory.CurrentOracleVersion+"; export --out keeps the recorded one)")
	fs.StringVar(&o.regradeFile, "regrade-file", "", "optional memory.RegradeArtifact JSON")
	fs.StringVar(&o.cleanDir, "clean-dir", "", "optional real legal kernel corpus directory (zero-FP gate)")
	fs.StringVar(&o.advDir, "adversarial-dir", "", "optional real adversarial kernel corpus directory")
	fs.StringVar(&o.policyPath, "lint-policy", "", "optional preflight lint policy JSON")
	fs.BoolVar(&o.evalOnly, "eval-only", false, "evaluate verifier_rules.json against corpus without evolving")
	fs.StringVar(&o.evalCmd, "eval-cmd", "", "command template run inside $HOME-isolated sandbox per task")
	fs.StringVar(&o.shadowCfgPath, "shadow-config", "", "JSON path for harness.ShadowCampaignConfig")
	fs.BoolVar(&o.corpusOnly, "corpus-only", false, "run Stage A kernel corpus rule gate only")
	fs.StringVar(&o.tasksFile, "tasks", "", "optional JSON array of HarnessEvalTask items")
	fs.StringVar(&o.enforcerPath, "enforcers", "", "optional enforcer registry JSON path")
	fs.BoolVar(&o.strict, "strict", true, "fail when self-lint finds RL01-RL06 errors")
}

// rsiFlags lists the flags that each rsi subcommand reads.
var rsiFlags = map[string]string{
	"enforcers":       "root state-dir enforcers",
	"dream":           "root run-id apply cases require-no-memory-fail db",
	"ingest":          "db campaign arch oracle-version campaign-dir root summaries curate",
	"playbook":        "db campaign arch bottleneck workloads max-bytes transfer-from state-dir",
	"audit":           "db campaign dataset rubrics workloads format out",
	"friction-export": "db campaign mask out",
	"distill":         "db campaign vendor arch base-url model allow-no-api-key dry-run deterministic-only out-dir",
	"export":          "db campaign arm out out-dir oracle-version regrade-file",
	"harvest":         "root db out-dir out strict",
	"evolve-rules":    "db campaign state-dir run-id clean-dir adversarial-dir lint-policy eval-only enforcers",
	"evolve-harness":  "db campaign state-dir live-dir run-id eval-cmd shadow-config corpus-only tasks clean-dir adversarial-dir lint-policy",
	"flywheel":        "db campaign arch oracle-version regrade-file state-dir live-dir out-dir run-id eval-cmd shadow-config tasks clean-dir adversarial-dir lint-policy campaign-dir root summaries",
	"retro":           "db campaign arch state-dir out-dir enforcers format strict",
	"rollback":        "kind root state-dir live-dir run-id db",
}

func cmdRSI(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: rsi <enforcers|dream|ingest|playbook|audit|friction-export|distill|export|harvest|evolve-rules|evolve-harness|flywheel|retro|rollback> [flags]")
	}
	ctx := context.Background()
	sub := args[0]
	o := &rsiOptions{}
	all := flag.NewFlagSet("rsi "+sub, flag.ContinueOnError)
	defineRSIFlags(all, sub, o)
	fs, err := flagsFor(all, sub, rsiFlags)
	if err != nil {
		return err
	}
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	switch sub {
	case "enforcers":
		return cmdRSIEnforcers(o, flagWasSet(fs, "state-dir"))
	case "dream":
		return cmdRSIDream(o)
	case "ingest":
		return cmdRSIIngest(ctx, o)
	case "playbook":
		return cmdRSIPlaybook(ctx, o)
	case "audit":
		return cmdRSIAudit(ctx, o)
	case "friction-export":
		return cmdRSIFrictionExport(ctx, o)
	case "distill":
		return cmdRSIDistill(ctx, o)
	case "export":
		return cmdRSIExport(ctx, o)
	case "harvest":
		return cmdRSIHarvest(ctx, o)
	case "evolve-rules":
		return cmdRSIEvolveRules(ctx, o)
	case "evolve-harness":
		return cmdRSIEvolveHarness(ctx, o)
	case "flywheel":
		return cmdRSIFlywheel(ctx, o)
	case "retro":
		return cmdRSIRetro(ctx, o)
	case "rollback":
		return cmdRSIRollback(o)
	default:
		return fmt.Errorf("unknown rsi subcommand %q", sub)
	}
}

func cmdRSIEnforcers(o *rsiOptions, stateDirExplicit bool) error {
	path := store.ResolveEnforcersPath(o.root, o.stateDir, o.enforcerPath, stateDirExplicit)
	reg, err := rsi.OpenEnforcerRegistry(path)
	if err != nil {
		return err
	}
	if rsi.SyncDefaultEnforcers(reg) {
		if err := reg.Save(); err != nil {
			return err
		}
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

func cmdRSIDream(o *rsiOptions) error {
	st, _, closeAll, err := openCLIMemory(o.root)
	if err != nil {
		return err
	}
	defer closeAll()
	var cases []rsi.ReplayCase
	if o.casesFile != "" {
		b, err := os.ReadFile(o.casesFile)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &cases); err != nil {
			return err
		}
	}
	if !o.apply {
		res, err := rsi.Dream(st, o.runID, rsi.DeterministicSynthesizer)
		if err != nil {
			return err
		}
		return printJSON(res)
	}
	res, err := rsi.RunDreamGateApply(st, rsi.DreamApplyConfig{
		RunID:               o.runID,
		Cases:               cases,
		RequireNoMemoryFail: o.requireNoMemFail,
		AcquireLock:         true,
	})
	if err != nil {
		return err
	}
	for _, ev := range res.Events {
		recordGateEvent(o.dbPath, o.root, ev)
	}
	if res.Gate == nil {
		if strings.Contains(res.SkipReason, "no usable replay") {
			_ = printJSON(res.Dream)
			return fmt.Errorf("rsi dream --apply: %s", res.SkipReason)
		}
		return printJSON(map[string]any{"dream": res.Dream, "skipped": res.Skipped, "reason": res.SkipReason})
	}
	if !res.Gate.Passed {
		_ = printJSON(*res.Gate)
		return fmt.Errorf("rsi gate %q did not pass, nothing applied: %s", res.Dream.RunID, strings.Join(res.Gate.Reasons, "; "))
	}
	return printJSON(map[string]any{"dream": res.Dream, "gate": *res.Gate, "applied": res.Dream.RunID})
}

func recordGateEvent(dbPath, memoryRoot string, ev store.RSIEvent) {
	if dbPath == "" {
		dbPath = store.CampaignsDBPath(filepath.Dir(filepath.Clean(memoryRoot)))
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

func cmdRSIRollback(o *rsiOptions) error {
	switch strings.ToLower(strings.TrimSpace(o.kind)) {
	case "memory", "":
		st, _, closeAll, err := openCLIMemory(o.root)
		if err != nil {
			return err
		}
		defer closeAll()
		if err := rsi.Rollback(st, o.runID); err != nil {
			return err
		}
		recordGateEvent(o.dbPath, o.root, store.RSIEvent{Layer: store.RSILayerGate, Kind: "rollback", SubjectID: o.runID, Delta: 1})
		return printJSON(map[string]any{"rolled_back": o.runID, "kind": "memory"})
	case "rules":
		if err := harness.RollbackVerifierRules(o.stateDir, o.runID); err != nil {
			return err
		}
		return printJSON(map[string]any{"rolled_back": o.runID, "kind": "rules"})
	case "harness":
		db, err := openStoreDB(o.dbPath) // the default ledger without --db, where evolve-harness records its versions
		if err != nil {
			return err
		}
		defer db.Close()
		hv, err := db.GetHarnessVersion(context.Background(), o.runID)
		if err != nil {
			return fmt.Errorf("harness version %q not recorded in %s: %w", o.runID, db.Path(), err)
		}
		if err := harness.RollbackHarness(o.stateDir, o.liveDir, o.runID); err != nil {
			return err
		}
		hv.Adopted = false // the next version must not take a rolled-back one as its parent
		if err := db.SaveHarnessVersion(context.Background(), hv); err != nil {
			return fmt.Errorf("live files are rolled back, but the record of %s still says adopted: %w", o.runID, err)
		}
		warnRSIHistory(db.AppendRSIEvents(context.Background(), store.RSIEvent{Layer: store.RSILayerHarness, Kind: "rollback", SubjectID: o.runID, Delta: 1}))
		return printJSON(map[string]any{"rolled_back": o.runID, "kind": "harness"})
	default:
		return fmt.Errorf("--kind must be memory, rules, or harness (got %q)", o.kind)
	}
}

func cmdRSIIngest(ctx context.Context, o *rsiOptions) error {
	db, err := openStoreDB(o.dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	opts := datarsi.IngestOptions{CampaignID: o.campaignID, ArchTag: o.arch, OracleVersion: cmp.Or(o.oracleVer, memory.CurrentOracleVersion)}
	var reps []datarsi.IngestReport
	if ir, err := datarsi.IngestCampaignLedger(ctx, db, o.campaignDir, opts); err != nil {
		return err
	} else if ir.TotalIngested > 0 || ir.ClustersUpdated > 0 || o.campaignDir != "" || (o.root == "" && strings.TrimSpace(o.summaries) == "") {
		reps = append(reps, ir)
	}
	if o.root != "" {
		st, err := memory.Open(o.root, nil)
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
	for _, sp := range splitCSV(o.summaries) {
		rep, err := datarsi.IngestOptimizeSummary(ctx, db, sp, opts)
		if err != nil {
			return err
		}
		reps = append(reps, rep)
	}
	if !o.curate {
		return printJSON(reps)
	}
	curRep, err := datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{
		CampaignID:       o.campaignID,
		Scope:            o.campaignID,
		ArchTag:          o.arch,
		MinClusterRepeat: 2,
		MaxActiveBullets: 24,
	})
	if err != nil {
		return err
	}
	return printJSON(map[string]any{"ingested": reps, "curated": curRep})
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

func cmdRSIPlaybook(ctx context.Context, o *rsiOptions) error {
	db, err := openStoreDB(o.dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	if strings.TrimSpace(o.transferFrom) != "" {
		var wPath string
		var wTags []string
		if st, err := os.Stat(strings.TrimSpace(o.workloads)); err == nil && !st.IsDir() {
			wPath = strings.TrimSpace(o.workloads)
		} else {
			wTags = splitCSV(o.workloads)
		}
		rep, err := datarsi.WarmStartCampaignPlaybook(ctx, db, store.PlaybookTransferRequest{
			SourceScopes:     splitCSV(o.transferFrom),
			TargetCampaignID: o.campaignID,
			TargetArch:       o.arch,
			TargetBottleneck: o.bottleneck,
			WorkloadTags:     wTags,
			MaxSelect:        6,
		}, wPath)
		if err != nil {
			return err
		}
		return printJSON(rep)
	}
	req, err := datarsi.NewActiveContextRequest(
		o.stateDir, o.campaignID, o.campaignID, o.arch, o.bottleneck, "", resolveWorkloadTags(o.workloads), o.maxBytes,
	)
	if err != nil {
		return err
	}
	res, err := datarsi.AssembleWeakModelContext(ctx, db, req)
	if err != nil {
		return err
	}
	return printJSON(res)
}

func cmdRSIAudit(ctx context.Context, o *rsiOptions) error {
	if o.dataset {
		db, err := openStoreDB(o.dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		rep, err := datarsi.AuditDatasetQuality(ctx, db, o.campaignID)
		if err != nil {
			return err
		}
		return printJSON(rep)
	}
	if o.rubrics {
		if strings.TrimSpace(o.campaignID) == "" {
			return fmt.Errorf("--campaign is required with --rubrics")
		}
		db, err := openStoreDB(o.dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		subs, err := db.ListSubmissions(ctx, o.campaignID, "")
		if err != nil {
			return err
		}
		wTags := resolveWorkloadTags(o.workloads)
		rub := rsi.DiagnoseCampaignSubmissions(subs, wTags)
		return printJSON(map[string]any{
			"campaign_id":    o.campaignID,
			"workload_tags":  wTags,
			"rubrics":        rub,
			"guidance_lines": rsi.RenderRubricGuidance(rub),
		})
	}
	inputs := splitCSV(o.dbPath)
	if len(inputs) == 0 {
		return fmt.Errorf("--db is required (file, comma-separated files, or directory)")
	}
	suite, err := datarsi.AuditLedgerPaths(ctx, inputs, o.campaignID)
	if err != nil {
		return err
	}
	var rendered string
	switch strings.ToLower(strings.TrimSpace(o.format)) {
	case "json":
		b, err := json.MarshalIndent(suite, "", "  ")
		if err != nil {
			return err
		}
		rendered = string(b) + "\n"
	case "md", "markdown":
		rendered = datarsi.RenderTrajectoryAuditMarkdown(suite)
	case "html":
		rendered = datarsi.RenderTrajectoryAuditHTML(suite)
	default:
		return fmt.Errorf("--format must be json, md, or html, got %q", o.format)
	}
	if strings.TrimSpace(o.outPath) != "" {
		if err := os.WriteFile(o.outPath, []byte(rendered), 0o644); err != nil {
			return err
		}
	}
	fmt.Print(rendered)
	return nil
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

func cmdRSIFrictionExport(ctx context.Context, o *rsiOptions) error {
	inputs := splitCSV(o.dbPath)
	if len(inputs) == 0 {
		return errors.New("--db is required (file, comma-separated files, or directory)")
	}
	paths, err := datarsi.DiscoverLedgerDBPaths(inputs)
	if err != nil {
		return err
	}
	masked := splitCSV(o.mask)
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
		rows, err := db.ListFrictions(ctx, o.campaignID)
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
	if o.mask == "" {
		fmt.Fprintln(os.Stderr, "Names of machines, people and projects in plain sentences are not recognized. List them with --mask before you share this file.")
	}
	if o.outPath == "" {
		fmt.Print(b.String())
		return nil
	}
	return os.WriteFile(o.outPath, []byte(b.String()), 0o600)
}

func cmdRSIDistill(ctx context.Context, o *rsiOptions) error {
	db, err := openStoreDB(o.dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	var caller datarsi.DistillCaller
	if !o.detOnly && strings.TrimSpace(o.baseURL) != "" && strings.TrimSpace(o.model) != "" {
		temp := 0.1
		guided := true
		respJSON := true
		client := gateway.NewLLMClient(map[string]gateway.RoleProfile{
			"distiller": {
				Name:               "distiller",
				BaseURL:            strings.TrimSpace(o.baseURL),
				Model:              strings.TrimSpace(o.model),
				APIKeyEnv:          "OPENAI_API_KEY",
				AllowNoAPIKey:      o.allowNoKey,
				ThinkingDialect:    gateway.DialectAuto,
				ThinkingMode:       gateway.ThinkingHigh,
				MaxTokens:          16384, // thinking and the answer share it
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
		CampaignID: o.campaignID,
		Scope:      o.campaignID,
		Hardware: datarsi.HardwareContext{
			Vendor:   o.vendor,
			Arch:     o.arch,
			WaveMode: verify.WaveModeTag(o.arch),
			DSL:      "triton",
		},
		Limits: rsi.HardwareLimits{MaxLDSBytes: 65536},
		OutDir: o.outDir,
		DryRun: o.dryRun,
	}, caller)
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIExport(ctx context.Context, o *rsiOptions) error {
	db, err := openStoreDB(o.dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	if strings.TrimSpace(o.outDir) != "" && strings.TrimSpace(o.outPath) == "" {
		rep, err := datarsi.RegradeAndRebuild(ctx, db, datarsi.RegradeRebuildConfig{
			CampaignID:          o.campaignID,
			OracleVersion:       o.oracleVer,
			OutDir:              o.outDir,
			RegradeArtifactPath: o.regradeFile,
			MaxPerTemplateHash:  2,
		})
		if err != nil {
			return err
		}
		return printJSON(rep)
	}
	m, err := datarsi.ExportDatasetArm(ctx, db, datarsi.ExportArmOptions{
		CampaignID:          o.campaignID,
		Arm:                 o.arm,
		OutPath:             o.outPath,
		OracleVersion:       o.oracleVer,
		RegradeArtifactPath: o.regradeFile,
		MaxPerTemplateHash:  2,
	})
	if err != nil {
		return err
	}
	return printJSON(m)
}

func cmdRSIEvolveRules(ctx context.Context, o *rsiOptions) error {
	if o.evalOnly {
		rules, err := harness.LoadVerifierRules(o.stateDir)
		if err != nil {
			return err
		}
		rep, err := harness.EvaluateKernelCorpus(nil, o.policyPath, rules, rules, o.cleanDir, o.advDir)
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
	db, err := openStoreDB(o.dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	enfPath := store.ResolveEnforcersPath(o.root, o.stateDir, o.enforcerPath, strings.TrimSpace(o.stateDir) != "")
	rec, err := harness.EvolveVerifierRules(ctx, db, harness.RuleEvolutionConfig{
		RunID:                o.runID,
		CampaignID:           o.campaignID,
		StateDir:             o.stateDir,
		MinRepeats:           2,
		CleanKernelDir:       o.cleanDir,
		AdversarialKernelDir: o.advDir,
		LintPolicyPath:       o.policyPath,
		EnforcerPath:         enfPath,
	})
	if err != nil {
		return err
	}
	return printJSON(rec)
}

func cmdRSIEvolveHarness(ctx context.Context, o *rsiOptions) error {
	if strings.TrimSpace(o.evalCmd) == "" && strings.TrimSpace(o.shadowCfgPath) == "" && !o.corpusOnly {
		return errors.New("refusing substring self-grading (removed): supply --eval-cmd, --shadow-config, or --corpus-only with --clean-dir/--adversarial-dir")
	}
	if o.corpusOnly && (strings.TrimSpace(o.cleanDir) == "" || strings.TrimSpace(o.advDir) == "") {
		return errors.New("--corpus-only requires both --clean-dir and --adversarial-dir for Stage A zero-FP verification")
	}
	tasks, shadowCfg, db, err := openHarnessInputs(o)
	if err != nil {
		return err
	}
	defer db.Close()
	hrCfg := harness.HarnessRSIConfig{
		VersionID:            o.runID,
		CampaignID:           o.campaignID,
		StateDir:             o.stateDir,
		LiveDir:              o.liveDir,
		Tasks:                tasks,
		RequireNoHarnessFail: true,
		CleanKernelDir:       o.cleanDir,
		AdversarialKernelDir: o.advDir,
		LintPolicyPath:       o.policyPath,
		RequireCorpusGate:    o.corpusOnly,
		StageAOnly:           o.corpusOnly,
	}
	if shadowCfg != nil {
		hrCfg.EvaluateArmMetrics = harness.NewShadowCampaignEvaluator(*shadowCfg)
		hrCfg.EnforceCostGate = true
	} else if strings.TrimSpace(o.evalCmd) != "" {
		hrCfg.EvaluateArmMetrics = harness.NewCommandArmEvaluator(o.evalCmd, 10*time.Minute)
		hrCfg.EnforceCostGate = true
	}
	rec, err := harness.RunHarnessRSI(ctx, db, hrCfg)
	if err != nil {
		return err
	}
	return printJSON(rec)
}

// openHarnessInputs reads the files that --tasks and --shadow-config name, and opens the ledger.
func openHarnessInputs(o *rsiOptions) ([]harness.HarnessEvalTask, *harness.ShadowCampaignConfig, *store.DB, error) {
	tasks, err := loadHarnessTasks(o.tasksFile)
	if err != nil {
		return nil, nil, nil, err
	}
	shadowCfg, err := loadShadowCampaignConfig(o.shadowCfgPath)
	if err != nil {
		return nil, nil, nil, err
	}
	db, err := openStoreDB(o.dbPath)
	return tasks, shadowCfg, db, err
}

// loadHarnessTasks reads the --tasks file. An empty path gives no tasks.
func loadHarnessTasks(path string) ([]harness.HarnessEvalTask, error) {
	if strings.TrimSpace(path) == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var tasks []harness.HarnessEvalTask
	if err := json.Unmarshal(b, &tasks); err != nil {
		return nil, fmt.Errorf("parse --tasks %s: %w", path, err)
	}
	return tasks, nil
}

func loadShadowCampaignConfig(path string) (*harness.ShadowCampaignConfig, error) {
	if strings.TrimSpace(path) == "" {
		return nil, nil
	}
	sb, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var parsed harness.ShadowCampaignConfig
	if err := json.Unmarshal(sb, &parsed); err != nil {
		return nil, fmt.Errorf("parse --shadow-config %s: %w", path, err)
	}
	return &parsed, nil
}

func cmdRSIFlywheel(ctx context.Context, o *rsiOptions) error {
	tasks, shadowCfg, db, err := openHarnessInputs(o)
	if err != nil {
		return err
	}
	defer db.Close()
	rep, err := harness.RunFlywheelCycle(ctx, db, harness.FlywheelConfig{
		RunID:                o.runID,
		CampaignID:           o.campaignID,
		ArchTag:              o.arch,
		OracleVersion:        cmp.Or(o.oracleVer, memory.CurrentOracleVersion),
		RegradeArtifactPath:  o.regradeFile,
		StateDir:             o.stateDir,
		LiveDir:              o.liveDir,
		OutDir:               o.outDir,
		CleanKernelDir:       o.cleanDir,
		AdversarialKernelDir: o.advDir,
		LintPolicyPath:       o.policyPath,
		EvalCmd:              o.evalCmd,
		EvalTimeout:          10 * time.Minute,
		ShadowConfig:         shadowCfg,
		HarnessTasks:         tasks,
		CampaignDir:          o.campaignDir,
		MemoryRoot:           o.root,
		SummaryPaths:         splitCSV(o.summaries),
		MinClusterRepeats:    2,
		MaxPerTemplateHash:   2,
		ActiveContextBytes:   1536,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdRSIRetro(ctx context.Context, o *rsiOptions) error {
	inputs := splitCSV(o.dbPath)
	if len(inputs) == 0 {
		return errors.New("--db is required")
	}
	vc, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer vc.Close()
	enfPath := store.ResolveEnforcersPath(o.root, o.stateDir, o.enforcerPath, strings.TrimSpace(o.stateDir) != "")
	pkt, md, err := datarsi.RunRetroPipeline(ctx, datarsi.RetroPipelineConfig{
		DBPaths:          inputs,
		CampaignID:       o.campaignID,
		ArchTag:          o.arch,
		OutDir:           o.outDir,
		EnforcerRegistry: enfPath,
		Strict:           o.strict,
		Verifier:         vc,
	})
	if err != nil {
		return err
	}
	switch strings.ToLower(strings.TrimSpace(o.format)) {
	case "md", "markdown":
		fmt.Print(md)
		return nil
	default:
		return printJSON(pkt)
	}
}

func cmdRSIHarvest(ctx context.Context, o *rsiOptions) error {
	outDir := strings.TrimSpace(o.outDir)
	if outDir == "" {
		outDir = store.DatasetDir(o.root)
	}
	scanRoots := splitCSV(o.dbPath)
	cat, err := datarsi.HarvestCorpus(ctx, datarsi.HarvestOptions{
		RuntimeRoot: o.root,
		DatasetDir:  outDir,
		ScanRoots:   scanRoots,
	})
	if err != nil {
		return err
	}
	if len(cat.UnknownJSON) > 0 {
		folders := slices.SortedFunc(maps.Keys(cat.UnknownJSON), func(a, b string) int {
			return cmp.Or(cmp.Compare(cat.UnknownJSON[b], cat.UnknownJSON[a]), cmp.Compare(a, b))
		})
		fmt.Fprintln(os.Stderr, "note: these folders hold .json files that are not in the dataset, because their layout is not known. Keep the originals that you need:")
		for _, d := range folders {
			fmt.Fprintf(os.Stderr, "%7d  %s\n", cat.UnknownJSON[d], d)
		}
	}
	if n := len(cat.DatasetCopies); n > 0 {
		fmt.Fprintf(os.Stderr, "note: skipped %d tables that are copies of a dataset, such as %s\n", n, cat.DatasetCopies[0])
	}
	if n := len(cat.RunsOnlyInCopies); n > 0 {
		fmt.Fprintf(os.Stderr, "note: %d runs are only in those copies and not in this dataset. Harvest their originals, or keep the copies: %s\n",
			n, strings.Join(cat.RunsOnlyInCopies, ", "))
	}
	unlock, err := datarsi.LockDataset(ctx, outDir)
	if err != nil {
		return err
	}
	defer unlock()
	if err := datarsi.VerifyCorpusIntegrity(outDir); err != nil {
		return fmt.Errorf("corpus integrity failed: %w", err)
	}
	suiteDir := filepath.Join(outDir, "benchmarks")
	suiteManifest, err := bench.BuildBenchmarkSuite(bench.BenchmarkSuiteConfig{
		DatasetDir: outDir,
		OutDir:     suiteDir,
	})
	if err != nil {
		return fmt.Errorf("build benchmark suite: %w", err)
	}
	if strings.TrimSpace(o.outPath) != "" {
		if _, err := bench.ExportPublicCatalogDoc(outDir, suiteDir, o.outPath); err != nil {
			return fmt.Errorf("export public catalog doc: %w", err)
		}
	}
	if o.strict {
		vc, verr := verify.NewClient("")
		if verr != nil {
			return verr
		}
		defer vc.Close()
		for _, target := range []string{filepath.Join(outDir, datarsi.VisibilityPublic), suiteDir, strings.TrimSpace(o.outPath)} {
			if target == "" {
				continue
			}
			rep, lerr := vc.LeakCheck(target, "", false)
			if lerr != nil {
				return fmt.Errorf("leak-check %s: %w", target, lerr)
			}
			if !rep.Passed {
				return fmt.Errorf("leak-check failed on %s (%d hits)", target, rep.HitCount)
			}
		}
	}
	return printJSON(map[string]any{
		"catalog":         cat,
		"benchmark_suite": suiteManifest,
	})
}
