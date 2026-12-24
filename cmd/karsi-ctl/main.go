package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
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
	switch args[0] {
	case "campaign":
		return cmdCampaign(args[1:])
	case "review":
		return cmdReview(args[1:])
	case "harness":
		return cmdHarness(args[1:])
	case "gateway":
		return cmdGateway(args[1:])
	case "task":
		return cmdTask(args[1:])
	case "watch":
		return cmdWatch(args[1:])
	case "top", "board":
		return cmdTop(args[1:])
	case "explain":
		return cmdExplain(args[1:])
	case "gc":
		return cmdGC(args[1:])
	default:
		return fmt.Errorf("unknown command %q", args[0])
	}
}

func usage() {
	fmt.Println(`karsi-ctl — SQLite campaign, critical review, Harness2 surface, and AX gateway CLI

Commands:
  campaign init|seal|verify|round-open|round-close|headroom (legacy protocol rounds; for external-agent campaigns use 'kernel-agent-rsi campaign' & 'karsi-ctl top')
  review   claim|stop|list
  harness  validate|experience-put|experience-search
  gateway  serve
  task     create|resume|suspend|branch|list
  top      low-attention campaign TUI & summary table (--db [--table|--once|--json])
  watch    live terminal monitor (--db/--summary/--queue/--guard-log --once)
  explain  render white-box causal attribution waterfall (--run-dir [--json])
  gc       prune closed-campaign scratch artifacts, stale telemetry rows, and VACUUM SQLite (--root|--db)`)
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

func cmdCampaign(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: karsi-ctl campaign init|seal|verify|round-open|round-close|headroom")
	}
	ctx := context.Background()
	sub := args[0]
	rest := args[1:]

	switch sub {
	case "init":
		fs := flag.NewFlagSet("campaign init", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "campaign ID")
		name := fs.String("name", "", "campaign display name")
		metric := fs.String("metric", "latency_us", "primary metric name")
		dir := fs.String("direction", "minimize", "minimize|maximize")
		minReps := fs.Int("min-reps", 3, "minimum replicates per cell")
		minWin := fs.Float64("min-win-pct", 1.0, "minimum win percentage")
		noise := fs.Float64("noise-floor-pct", 0.5, "noise floor percentage")
		maxRounds := fs.Int("max-rounds", 0, "optional max rounds")
		maxBarren := fs.Int("max-barren", 0, "optional plateau barren streak")
		targetPct := fs.Float64("target-pct", 0, "optional target improvement pct")
		sealRoot := fs.String("seal-root", "", "optional root dir for sealed scripts")
		sealFiles := fs.String("seal-files", "", "comma-separated relative paths to seal")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		proto := store.Protocol{
			Name:          *id + "-proto",
			WorkloadKind:  "microbenchmark",
			PrimaryMetric: *metric,
			Direction:     *dir,
			MinReplicates: *minReps,
			MinWinPct:     *minWin,
			NoiseFloorPct: *noise,
		}
		if *maxRounds > 0 {
			proto.MaxRounds = maxRounds
		}
		if *maxBarren > 0 {
			proto.MaxBarrenRounds = maxBarren
		}
		if *targetPct > 0 {
			proto.TargetImprovementPct = targetPct
		}
		var rels []string
		if strings.TrimSpace(*sealFiles) != "" {
			for _, f := range strings.Split(*sealFiles, ",") {
				if s := strings.TrimSpace(f); s != "" {
					rels = append(rels, s)
				}
			}
		}
		mgr := campaign.NewManager(db)
		c, sealed, err := mgr.OpenCampaign(ctx, *id, *name, proto, []store.ProtocolCell{{CellIndex: 0, Label: "default", Weight: 1.0}}, *sealRoot, rels)
		if err != nil {
			return err
		}
		return printJSON(map[string]any{"campaign": c, "sealed": sealed})

	case "seal":
		fs := flag.NewFlagSet("campaign seal", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "campaign ID")
		root := fs.String("root", "", "root dir containing scripts")
		files := fs.String("files", "", "comma-separated relative paths")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		var rels []string
		for _, f := range strings.Split(*files, ",") {
			if s := strings.TrimSpace(f); s != "" {
				rels = append(rels, s)
			}
		}
		entries, err := db.RecordSealedManifest(ctx, *id, *root, rels)
		if err != nil {
			return err
		}
		return printJSON(entries)

	case "verify":
		fs := flag.NewFlagSet("campaign verify", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "campaign ID")
		root := fs.String("root", "", "root dir containing sealed scripts")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		mismatches, err := db.VerifySealedManifests(ctx, *id, *root)
		if err != nil {
			_ = printJSON(map[string]any{"ok": false, "mismatches": mismatches})
			return err
		}
		return printJSON(map[string]any{"ok": true, "mismatches": []string{}})

	case "round-open":
		fs := flag.NewFlagSet("campaign round-open", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "campaign ID")
		champ := fs.String("champion", "", "current champion node ID")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		rnd, err := campaign.NewManager(db).OpenRound(ctx, *id, *champ)
		if err != nil {
			return err
		}
		return printJSON(rnd)

	case "round-close":
		fs := flag.NewFlagSet("campaign round-close", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "campaign ID")
		win := fs.Bool("win", false, "whether a candidate won this round")
		champ := fs.String("champion", "", "new champion node ID")
		imp := fs.Float64("improvement-pct", 0, "overall improvement pct")
		summary := fs.String("summary", "", "round summary")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		res, err := campaign.NewManager(db).CloseRound(ctx, *id, *win, *champ, *imp, *summary)
		if err != nil {
			return err
		}
		return printJSON(res)

	case "headroom":
		fs := flag.NewFlagSet("campaign headroom", flag.ContinueOnError)
		input := fs.String("file", "", "JSON file containing []campaign.RegimeInput")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		b, err := os.ReadFile(*input)
		if err != nil {
			return err
		}
		var regimes []campaign.RegimeInput
		if err := json.Unmarshal(b, &regimes); err != nil {
			return err
		}
		rep, err := campaign.ComputeHeadroom(regimes, nil)
		if err != nil {
			return err
		}
		return printJSON(rep)

	default:
		return fmt.Errorf("unknown campaign subcommand %q", sub)
	}
}

func cmdReview(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: karsi-ctl review claim|stop|list [--db <sqlite>] [--campaign <id>] [--request <json>]")
	}
	ctx := context.Background()
	sub := args[0]
	fs := flag.NewFlagSet("review "+sub, flag.ContinueOnError)
	dbPath := fs.String("db", "", "optional SQLite database path")
	campID := fs.String("campaign", "", "optional campaign ID filter for review list")
	reqPath := fs.String("request", "", "JSON request path (required for claim|stop)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if sub == "list" {
		db, err := store.OpenReadOnly(*dbPath)
		if err != nil {
			db, err = openDB(*dbPath)
			if err != nil {
				return err
			}
		}
		defer db.Close()
		revs, err := db.ListReviews(ctx, *campID)
		if err != nil {
			return err
		}
		if revs == nil {
			revs = []store.Review{}
		}
		return printJSON(revs)
	}
	b, err := os.ReadFile(*reqPath)
	if err != nil {
		return err
	}
	var db *store.DB
	if *dbPath != "" {
		db, err = store.Open(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
	}

	switch sub {
	case "claim":
		var req campaign.ClaimReviewRequest
		if err := json.Unmarshal(b, &req); err != nil {
			return err
		}
		res, err := campaign.ReviewClaim(ctx, db, req)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "stop":
		var req campaign.StopReviewRequest
		if err := json.Unmarshal(b, &req); err != nil {
			return err
		}
		res, err := campaign.ReviewStop(ctx, db, req)
		if err != nil {
			return err
		}
		return printJSON(res)
	default:
		return fmt.Errorf("unknown review subcommand %q", sub)
	}
}

func cmdHarness(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: karsi-ctl harness validate|experience-put|experience-search")
	}
	ctx := context.Background()
	sub := args[0]
	rest := args[1:]

	switch sub {
	case "validate":
		fs := flag.NewFlagSet("harness validate", flag.ContinueOnError)
		treePath := fs.String("tree", "", "JSON file containing map[string]string harness tree")
		maxBytes := fs.Int("max-always-on-bytes", 6144, "always-on byte budget")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		b, err := os.ReadFile(*treePath)
		if err != nil {
			return err
		}
		var tree harness.Tree
		if err := json.Unmarshal(b, &tree); err != nil {
			return err
		}
		spec := harness.DefaultKernelSurfaceSpec()
		spec.AlwaysOnMaxBytes = *maxBytes
		errs := harness.ValidateSurface(spec, tree)
		_ = printJSON(map[string]any{"valid": len(errs) == 0, "errors": errs, "surface_hash": harness.SurfaceHash(tree)})
		if len(errs) > 0 {
			return fmt.Errorf("harness validation failed (%d error(s))", len(errs))
		}
		return nil

	case "experience-put":
		fs := flag.NewFlagSet("harness experience-put", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "entry ID")
		task := fs.String("task", "", "task ID")
		title := fs.String("title", "", "entry title")
		summary := fs.String("summary", "", "entry summary")
		why := fs.String("why", "", "evidence rationale")
		tags := fs.String("tags", "", "space-separated tags")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		err = db.PutExperience(ctx, store.ExperienceEntry{
			ID:      *id,
			TaskID:  *task,
			Title:   *title,
			Summary: *summary,
			Why:     *why,
			Tags:    *tags,
		})
		if err != nil {
			return err
		}
		return printJSON(map[string]any{"ok": true, "id": *id})

	case "experience-search":
		fs := flag.NewFlagSet("harness experience-search", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		query := fs.String("query", "", "FTS5 query")
		limit := fs.Int("limit", 10, "max results")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		hits, err := harness.RecallExperience(ctx, db, *query, *limit)
		if err != nil {
			return err
		}
		return printJSON(hits)

	default:
		return fmt.Errorf("unknown harness subcommand %q", sub)
	}
}

func cmdGateway(args []string) error {
	if len(args) == 0 || args[0] != "serve" {
		return fmt.Errorf("usage: karsi-ctl gateway serve --rules <json> [--default-upstream <url>]")
	}
	fs := flag.NewFlagSet("gateway serve", flag.ContinueOnError)
	rulesPath := fs.String("rules", "", "JSON file containing []gateway.EgressRule")
	defaultUp := fs.String("default-upstream", "", "default upstream URL")
	placeholder := fs.String("placeholder", "", "placeholder token given to sandboxed clients (random when empty)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	b, err := os.ReadFile(*rulesPath)
	if err != nil {
		return err
	}
	var rules []gateway.EgressRule
	if err := json.Unmarshal(b, &rules); err != nil {
		return err
	}
	for i := range rules {
		for j := range rules[i].ReplaceHeaders {
			envName := rules[i].ReplaceHeaders[j].SecretEnv
			if envName == "" {
				return fmt.Errorf("rule[%d].replace_headers[%d]: secret_env is required", i, j)
			}
			v := os.Getenv(envName)
			if strings.TrimSpace(v) == "" {
				return fmt.Errorf("rule[%d].replace_headers[%d]: environment variable %s is empty; refusing to inject an empty credential", i, j, envName)
			}
			rules[i].ReplaceHeaders[j].SecretValue = v
		}
	}
	gw, err := gateway.Start(gateway.Config{
		Rules:            rules,
		DefaultUpstream:  *defaultUp,
		PlaceholderToken: *placeholder,
	})
	if err != nil {
		return err
	}
	defer gw.Close()
	fmt.Printf("listening=%s placeholder=%s\n", gw.URL(), gw.PlaceholderToken())
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	<-sigCh
	return nil
}

func cmdTask(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: karsi-ctl task create|resume|suspend|branch|list")
	}
	ctx := context.Background()
	sub := args[0]
	rest := args[1:]

	switch sub {
	case "create":
		fs := flag.NewFlagSet("task create", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "task ID")
		session := fs.String("session", "", "optional session ID")
		camp := fs.String("campaign", "", "optional campaign ID")
		gw := fs.String("gateway", "", "optional gateway name")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		t, err := gateway.NewRuntimeManager(db).CreateTask(ctx, gateway.TaskSpec{
			ID:          *id,
			SessionID:   *session,
			CampaignID:  *camp,
			GatewayName: *gw,
		})
		if err != nil {
			return err
		}
		return printJSON(t)

	case "resume":
		fs := flag.NewFlagSet("task resume", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "task ID")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		t, err := gateway.NewRuntimeManager(db).ResumeTask(ctx, *id)
		if err != nil {
			return err
		}
		return printJSON(t)

	case "suspend":
		fs := flag.NewFlagSet("task suspend", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		id := fs.String("id", "", "task ID")
		ckpt := fs.String("checkpoint", "{}", "JSON checkpoint object")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		var cp map[string]any
		if err := json.Unmarshal([]byte(*ckpt), &cp); err != nil {
			return err
		}
		t, err := gateway.NewRuntimeManager(db).SuspendTask(ctx, *id, cp)
		if err != nil {
			return err
		}
		return printJSON(t)

	case "branch":
		fs := flag.NewFlagSet("task branch", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		parent := fs.String("parent", "", "parent task ID")
		fromNode := fs.String("from-node", "", "graph node ID to branch from")
		newID := fs.String("id", "", "new forked task ID")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		t, err := gateway.NewRuntimeManager(db).BranchTask(ctx, *parent, *fromNode, *newID)
		if err != nil {
			return err
		}
		return printJSON(t)

	case "list":
		fs := flag.NewFlagSet("task list", flag.ContinueOnError)
		dbPath := fs.String("db", "", "SQLite database path")
		session := fs.String("session", "", "optional session filter")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		tasks, err := db.ListTasksBySession(ctx, *session)
		if err != nil {
			return err
		}
		return printJSON(tasks)

	default:
		return fmt.Errorf("unknown task subcommand %q", sub)
	}
}
