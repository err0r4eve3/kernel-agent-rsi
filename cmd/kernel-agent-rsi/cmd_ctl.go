package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdReview(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: review <claim|stop|list> [flags]")
	}
	ctx := context.Background()
	sub := args[0]
	fs := flag.NewFlagSet("review "+sub, flag.ContinueOnError)
	dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
	campID := fs.String("campaign", "", "optional campaign ID filter for review list")
	reqPath := fs.String("request", "", "JSON request path (required for claim|stop)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if sub == "list" {
		db, err := store.OpenReadOnly(*dbPath)
		if err != nil {
			db, err = openStoreDB(*dbPath)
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
	if strings.TrimSpace(*dbPath) != "" {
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
		return fmt.Errorf("usage: harness <validate|experience-put|experience-search> [flags]")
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
		dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
		id := fs.String("id", "", "entry ID")
		task := fs.String("task", "", "task ID")
		title := fs.String("title", "", "entry title")
		summary := fs.String("summary", "", "entry summary")
		why := fs.String("why", "", "evidence rationale")
		tags := fs.String("tags", "", "space-separated tags")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openStoreDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		if err := db.PutExperience(ctx, store.ExperienceEntry{
			ID:      *id,
			TaskID:  *task,
			Title:   *title,
			Summary: *summary,
			Why:     *why,
			Tags:    *tags,
		}); err != nil {
			return err
		}
		return printJSON(map[string]any{"ok": true, "id": *id})

	case "experience-search":
		fs := flag.NewFlagSet("harness experience-search", flag.ContinueOnError)
		dbPath := fs.String("db", store.CampaignsDBPath(""), "SQLite database path")
		query := fs.String("query", "", "FTS5 query")
		limit := fs.Int("limit", 10, "max results")
		if err := fs.Parse(rest); err != nil {
			return err
		}
		db, err := openStoreDB(*dbPath)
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
	if len(args) == 0 {
		return fmt.Errorf("usage: gateway <serve> [flags]")
	}
	sub := args[0]
	switch sub {
	case "serve":
		fs := flag.NewFlagSet("gateway serve", flag.ContinueOnError)
		rulesPath := fs.String("rules", "", "JSON file containing []gateway.EgressRule")
		defaultUp := fs.String("default-upstream", "", "default upstream URL")
		placeholder := fs.String("placeholder", "", "placeholder token given to sandboxed clients (random when empty)")
		strongModel := fs.String("strong-model", "", "optional strong model ID for state-driven Model Switch")
		fastModel := fs.String("fast-model", "", "optional cheaper model ID for routine_repair Model Switch")
		routeStateFile := fs.String("route-state-file", "", "optional route_state.json path written by CampaignService")
		auditLog := fs.String("audit-log", "", "optional JSONL path to persist every redacted gateway AuditEvent")
		campID := fs.String("campaign", "", "optional campaign ID tag attached to emitted AuditEvents")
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
			AuditLogPath:     *auditLog,
			CampaignID:       *campID,
			ModelSwitch: gateway.ModelSwitchConfig{
				StrongModel:    *strongModel,
				FastModel:      *fastModel,
				RouteStatePath: *routeStateFile,
			},
		})
		if err != nil {
			return err
		}
		defer gw.Close()
		fmt.Printf("listening=%s placeholder=%s\n", gw.URL(), gw.PlaceholderToken())
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
		<-sigCh
		if strings.TrimSpace(*auditLog) != "" {
			if evs, rerr := gateway.ReadAuditLog(*auditLog); rerr == nil {
				fmt.Fprintf(os.Stderr, "gateway audit events persisted: %d\n", len(evs))
			}
		}
		return nil
	default:
		return fmt.Errorf("unknown gateway subcommand %q", sub)
	}
}

func cmdExplain(args []string) error {
	fs := flag.NewFlagSet("explain", flag.ContinueOnError)
	runDir := fs.String("run-dir", "", "evaluation directory containing attribution.jsonl")
	asJSON := fs.Bool("json", false, "emit structured JSON instead of Markdown")
	if err := fs.Parse(args); err != nil {
		return err
	}
	dir := strings.TrimSpace(*runDir)
	if dir == "" && fs.NArg() > 0 {
		dir = strings.TrimSpace(fs.Arg(0))
	}
	if dir == "" {
		return fmt.Errorf("usage: explain --run-dir <dir> [--json]")
	}
	rep, err := search.ExplainRunDir(dir)
	if err != nil {
		return err
	}
	if *asJSON {
		return printJSON(rep)
	}
	fmt.Print(rep.Markdown())
	return nil
}

type gcCampaignReport struct {
	Campaign       string `json:"campaign"`
	RemovedEntries int    `json:"removed_entries"`
	ReclaimedBytes int64  `json:"reclaimed_bytes"`
}

type ctlGCReport struct {
	Root           string             `json:"root,omitempty"`
	DBPath         string             `json:"db_path"`
	DryRun         bool               `json:"dry_run"`
	IndexRebuilt   bool               `json:"index_rebuilt,omitempty"`
	StoreGC        store.GCReport     `json:"store_gc"`
	Campaigns      []gcCampaignReport `json:"campaigns,omitempty"`
	TotalReclaimed int64              `json:"total_reclaimed_bytes"`
}

func isPreservedEvalArtifact(rel string) bool {
	base := filepath.Base(rel)
	switch base {
	case "recording.jsonl", "attribution.jsonl", "optimize-summary.json", "VERDICT.md", "paired.json":
		return true
	}
	return strings.HasPrefix(base, "claim-") && strings.HasSuffix(base, ".json")
}

func sealedEvalKeepSet(root, cid string, manifests []store.SealedEntry) map[string]bool {
	keep := make(map[string]bool)
	if len(manifests) == 0 {
		return keep
	}
	evalDir := filepath.Clean(filepath.Join(root, cid, "eval"))
	prefix := evalDir + string(os.PathSeparator)
	for _, sm := range manifests {
		rel := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(filepath.FromSlash(sm.RelPath))), "/")
		candidates := []string{
			filepath.Clean(filepath.Join(root, filepath.FromSlash(rel))),
			filepath.Clean("/" + filepath.FromSlash(rel)),
		}
		if cid != "" {
			if strings.HasPrefix(rel, cid+"/") {
				sub := strings.TrimPrefix(rel, cid+"/")
				candidates = append(candidates, filepath.Clean(filepath.Join(root, cid, filepath.FromSlash(sub))))
			}
			marker := "/" + cid + "/"
			if idx := strings.LastIndex(rel, marker); idx >= 0 {
				sub := rel[idx+len(marker):]
				candidates = append(candidates, filepath.Clean(filepath.Join(root, cid, filepath.FromSlash(sub))))
			}
		}
		for _, c := range candidates {
			if strings.HasPrefix(c, prefix) {
				keep[c] = true
			}
		}
	}
	return keep
}

func cleanEvalDirRecursive(dir string, sealedKeep map[string]bool, dryRun bool) (removed int, reclaimed int64, keptAny bool, err error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, 0, false, err
	}
	for _, e := range entries {
		full := filepath.Clean(filepath.Join(dir, e.Name()))
		if e.IsDir() {
			// shared-caches is never sealed and can hold multi-GB scratch tensors.
			if e.Name() == "shared-caches" {
				var sz int64
				_ = filepath.WalkDir(full, func(_ string, d fs.DirEntry, werr error) error {
					if werr == nil && !d.IsDir() {
						if info, ierr := d.Info(); ierr == nil {
							sz += info.Size()
						}
					}
					return nil
				})
				if !dryRun {
					if rerr := os.RemoveAll(full); rerr != nil {
						return removed, reclaimed, keptAny, rerr
					}
				}
				removed++
				reclaimed += sz
				continue
			}
			subRem, subBytes, subKept, serr := cleanEvalDirRecursive(full, sealedKeep, dryRun)
			if serr != nil {
				return removed, reclaimed, keptAny, serr
			}
			removed += subRem
			reclaimed += subBytes
			if subKept {
				keptAny = true
				continue
			}
			if !dryRun {
				if rerr := os.RemoveAll(full); rerr != nil {
					return removed, reclaimed, keptAny, rerr
				}
			}
			if subRem == 0 {
				removed++
			}
			continue
		}
		if sealedKeep[full] || isPreservedEvalArtifact(e.Name()) {
			keptAny = true
			continue
		}
		var sz int64
		if info, ierr := e.Info(); ierr == nil {
			sz = info.Size()
		}
		if !dryRun {
			if rerr := os.Remove(full); rerr != nil {
				return removed, reclaimed, keptAny, rerr
			}
		}
		removed++
		reclaimed += sz
	}
	return removed, reclaimed, keptAny, nil
}

func cleanClosedCampaignEvalDir(evalDir string, sealedKeep map[string]bool, dryRun bool) (int, int64, error) {
	if _, err := os.Stat(evalDir); err != nil {
		if os.IsNotExist(err) {
			return 0, 0, nil
		}
		return 0, 0, err
	}
	removed, reclaimed, _, err := cleanEvalDirRecursive(filepath.Clean(evalDir), sealedKeep, dryRun)
	return removed, reclaimed, err
}

func cmdGC(args []string) error {
	fs := flag.NewFlagSet("gc", flag.ContinueOnError)
	root := fs.String("root", "", "runtime root directory (defaults to .karsi when --db omitted)")
	dbPath := fs.String("db", "", "SQLite database path (defaults to <root>/campaigns.db)")
	retention := fs.Int("retention-days", 7, "days of probe_events and terminal scheduler_jobs to keep (0 ignores the age); the receipts that campaign audit needs always stay")
	dryRun := fs.Bool("dry-run", false, "estimate reclaimable rows and scratch artifacts without deleting")
	if err := fs.Parse(args); err != nil {
		return err
	}

	resolvedRoot := strings.TrimSpace(*root)
	resolvedDB := strings.TrimSpace(*dbPath)
	if resolvedRoot == "" && resolvedDB == "" {
		resolvedRoot = store.DefaultRoot()
	}
	if resolvedDB == "" && resolvedRoot != "" {
		resolvedDB = store.CampaignsDBPath(resolvedRoot)
	}
	if resolvedRoot == "" && resolvedDB != "" && filepath.Base(resolvedDB) == store.CampaignsDBFile {
		resolvedRoot = filepath.Dir(resolvedDB)
	}

	db, err := openStoreDB(resolvedDB)
	if err != nil {
		return err
	}
	defer db.Close()

	ctx := context.Background()
	out := ctlGCReport{
		Root:   resolvedRoot,
		DBPath: resolvedDB,
		DryRun: *dryRun,
	}

	if resolvedRoot != "" {
		if ids, lerr := db.ListCampaignIDs(ctx); lerr == nil {
			for _, cid := range ids {
				c, cerr := db.GetCampaign(ctx, cid)
				if cerr != nil || c.State != "closed" {
					continue
				}
				evalDir := filepath.Join(resolvedRoot, cid, "eval")
				manifests, merr := db.ListSealedManifests(ctx, cid)
				if merr != nil {
					return fmt.Errorf("list sealed manifests for %s: %w", cid, merr)
				}
				sealedKeep := sealedEvalKeepSet(resolvedRoot, cid, manifests)
				cnt, bytesFreed, gerr := cleanClosedCampaignEvalDir(evalDir, sealedKeep, *dryRun)
				if gerr != nil {
					return gerr
				}
				if cnt > 0 {
					out.Campaigns = append(out.Campaigns, gcCampaignReport{
						Campaign:       cid,
						RemovedEntries: cnt,
						ReclaimedBytes: bytesFreed,
					})
					out.TotalReclaimed += bytesFreed
				}
			}
		}
	}

	sgc, err := db.VacuumAndPruneTelemetry(ctx, *retention, *dryRun)
	if err != nil {
		return err
	}
	out.StoreGC = sgc
	out.TotalReclaimed += sgc.ReclaimedBytes
	if resolvedRoot != "" && !*dryRun {
		memDir := store.MemoryDir(resolvedRoot)
		if _, serr := os.Stat(filepath.Join(memDir, "episodes", "episodes.jsonl")); serr == nil {
			if vc, verr := verify.NewClient(""); verr == nil {
				if mst, merr := memory.Open(memDir, vc); merr == nil {
					if mst.Reindex() == nil {
						out.IndexRebuilt = true
					}
					_ = mst.Close()
				}
				_ = vc.Close()
			}
		}
	}
	return printJSON(out)
}

type TopOptions struct {
	DBInput    string
	Campaign   string
	Table      bool
	Once       bool
	Live       bool
	AsJSON     bool
	Interval   time.Duration
	Width      int
	Detail     int
	HideDetail bool
	Steps      int
	ForceCol   bool
	NoColor    bool
	NoMotion   bool
	RSI        bool
	Replay     bool
	ReplayStep time.Duration
	Out        io.Writer
	IsTTYFunc  func() bool
}

func cmdTop(args []string) error {
	fs := flag.NewFlagSet("top", flag.ContinueOnError)
	opts := TopOptions{Out: os.Stdout}
	fs.StringVar(&opts.DBInput, "db", "", "comma-separated SQLite .db file(s) or directory(ies) (defaults to ./.karsi)")
	fs.StringVar(&opts.Campaign, "campaign", "", "optional campaign ID or substring filter")
	fs.BoolVar(&opts.Table, "table", false, "render compact summary table instead of boxed TUI")
	fs.BoolVar(&opts.Once, "once", false, "render one snapshot frame and exit")
	fs.BoolVar(&opts.Live, "live", false, "force live auto-refresh loop even in --table mode")
	fs.BoolVar(&opts.AsJSON, "json", false, "emit BoardSuite JSON and exit")
	fs.DurationVar(&opts.Interval, "interval", 2*time.Second, "refresh interval in live mode")
	fs.IntVar(&opts.Width, "width", 0, "terminal width in columns (0 = auto/112)")
	fs.IntVar(&opts.Detail, "detail", 2, "max focused campaign inspector cards in TUI mode (0 = matrix only)")
	fs.IntVar(&opts.Steps, "steps", 12, "max recent submission bars shown per inspector card")
	fs.BoolVar(&opts.ForceCol, "color", false, "force ANSI color output")
	fs.BoolVar(&opts.NoColor, "no-color", false, "disable ANSI color output")
	fs.BoolVar(&opts.NoMotion, "no-motion", false, "disable live-mode animation (repaint only on refresh)")
	fs.BoolVar(&opts.RSI, "rsi", false, "show how each RSI layer iterates and settles instead of the campaign panels")
	fs.BoolVar(&opts.Replay, "replay", false, "replay the recorded RSI history from its first event (implies --rsi)")
	fs.DurationVar(&opts.ReplayStep, "replay-step", 700*time.Millisecond, "time per history step with --replay")
	if err := fs.Parse(args); err != nil {
		return err
	}
	opts.RSI = opts.RSI || opts.Replay
	if opts.RSI && opts.Table {
		return fmt.Errorf("--table has no RSI layout; drop --table or --rsi")
	}
	if opts.ReplayStep <= 0 {
		return fmt.Errorf("--replay-step must be positive")
	}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "detail" && opts.Detail <= 0 {
			opts.HideDetail = true
			opts.Detail = 0
		}
	})
	if opts.DBInput == "" && fs.NArg() > 0 {
		opts.DBInput = strings.Join(fs.Args(), ",")
	}
	if opts.Detail < 0 {
		opts.HideDetail = true
		opts.Detail = 0
	} else if opts.Detail == 0 && !opts.HideDetail {
		opts.Detail = 2
	}
	return runTop(context.Background(), opts)
}

func runTop(ctx context.Context, opts TopOptions) error {
	if opts.Out == nil {
		opts.Out = os.Stdout
	}
	inputs, err := resolveTopDBInputs(opts.DBInput)
	if err != nil {
		return err
	}
	isTTY := stdoutIsTTY()
	if opts.IsTTYFunc != nil {
		isTTY = opts.IsTTYFunc()
	}
	load := func() (datarsi.BoardSuite, error) {
		suite, err := datarsi.LoadBoardSuite(ctx, inputs, opts.Campaign)
		if err != nil || !opts.RSI {
			return suite, err
		}
		hist, err := datarsi.LoadRSIHistory(ctx, inputs, opts.Campaign, suite)
		board := hist.Board(hist.Steps())
		suite.RSI = &board
		return suite, err
	}
	if opts.AsJSON {
		suite, err := load()
		if err != nil {
			return err
		}
		return printJSONTo(opts.Out, suite)
	}
	useColor := resolveTopColor(opts, isTTY)
	width := resolveTopWidth(opts.Width)
	detail := opts.Detail
	if detail == 0 && !opts.HideDetail {
		detail = 2
	}
	ropts := datarsi.BoardRenderOptions{
		Width:         width,
		Color:         useColor,
		MaxDetail:     detail,
		MaxStepsShown: opts.Steps,
	}
	singleShot := opts.Once || !isTTY || (opts.Table && !opts.Live)
	if singleShot {
		suite, err := load()
		if err != nil {
			return err
		}
		_, err = io.WriteString(opts.Out, renderTopStatic(suite, ropts, opts.Table))
		return err
	}
	if opts.Interval <= 0 {
		opts.Interval = 2 * time.Second
	}
	ropts.RichColor = useColor && terminalHas256Colors()
	live := topLive{
		out: opts.Out, interval: opts.Interval, render: ropts, table: opts.Table,
		motion: !opts.NoMotion, fixedWidth: opts.Width > 0, load: load, size: stdoutSize,
	}
	if opts.Replay {
		if live.load, err = replayLoader(ctx, inputs, opts.Campaign); err != nil {
			return err
		}
		live.interval = opts.ReplayStep
		live.status = fmt.Sprintf("Replay, one step every %s · Ctrl-C to exit", opts.ReplayStep)
	}
	return runTopLiveLoop(ctx, live)
}

// replayLoader reads the ledgers once and returns one more history step per call, then the final state.
func replayLoader(ctx context.Context, inputs []string, campaign string) (func() (datarsi.BoardSuite, error), error) {
	suite, err := datarsi.LoadBoardSuite(ctx, inputs, campaign)
	if err != nil {
		return nil, err
	}
	hist, err := datarsi.LoadRSIHistory(ctx, inputs, campaign, suite)
	if err != nil {
		return nil, err
	}
	step := 0
	return func() (datarsi.BoardSuite, error) {
		next := suite
		board := hist.Board(step)
		board.Replay, board.Running = true, false
		next.RSI = &board
		step = min(step+1, hist.Steps())
		return next, nil
	}, nil
}

func renderTopStatic(suite datarsi.BoardSuite, ropts datarsi.BoardRenderOptions, table bool) string {
	if suite.RSI != nil {
		return datarsi.RenderRSIBoard(*suite.RSI, ropts)
	}
	if table {
		return datarsi.RenderBoardTable(suite, ropts)
	}
	if ropts.MaxDetail == 0 {
		return datarsi.RenderBoardTUIWithDetail(suite, ropts, 0)
	}
	return datarsi.RenderBoardTUI(suite, ropts)
}

func resolveTopDBInputs(raw string) ([]string, error) {
	if out := splitCSV(raw); len(out) > 0 {
		return out, nil
	}
	for _, cand := range []string{store.DefaultRoot(), store.CampaignsDBFile} {
		if _, err := os.Stat(cand); err == nil {
			return []string{cand}, nil
		}
	}
	return nil, fmt.Errorf("usage: top --db <db-or-dir[,...]> [--campaign <id>] [--table|--rsi|--replay] [--once] [--json]")
}

func resolveTopColor(opts TopOptions, isTTY bool) bool {
	if opts.NoColor {
		return false
	}
	if opts.ForceCol {
		return true
	}
	if os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		return false
	}
	return isTTY
}

func resolveTopWidth(explicit int) int {
	if explicit > 0 {
		return explicit
	}
	if colsStr := strings.TrimSpace(os.Getenv("COLUMNS")); colsStr != "" {
		if n, err := strconv.Atoi(colsStr); err == nil && n >= 60 {
			return n
		}
	}
	return 112
}

func stdoutIsTTY() bool {
	fi, err := os.Stdout.Stat()
	if err != nil {
		return false
	}
	return (fi.Mode() & os.ModeCharDevice) != 0
}

func printJSONTo(w io.Writer, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(w, string(b))
	return err
}
