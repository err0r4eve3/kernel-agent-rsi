package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// campaignJudge holds the judge settings that whoever starts the server or the CLI decides. An agent
// that starts a campaign cannot replace them.
type campaignJudge struct {
	adapterSpec    string
	adapterCmdJSON string
	kbDir          string
}

func defaultCampaignRoot() string {
	return store.DefaultRoot()
}

// workerEnv names the parallel agent for the commands that it runs itself. Its MCP server gets --worker as
// well, because some clients do not pass their environment on.
const workerEnv = "KARSI_WORKER"

// newCampaignService wires the campaign engine to this binary.
func newCampaignService(root string, judge campaignJudge) (*search.CampaignService, error) {
	self, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if root, err = filepath.Abs(store.ResolveRoot(root)); err != nil {
		return nil, err
	}
	return &search.CampaignService{
		Root: root,
		Prepare: func(a tools.CampaignStartArgs) (search.CampaignSpec, []string, error) {
			return prepareCampaign(root, judge, a)
		},
		Connect:   connectCampaign,
		WorkerCmd: []string{self, "campaign", "worker", "--root", root},
		WorkerID:  strings.TrimSpace(os.Getenv(workerEnv)),
		MaxWait:   resolveManagedMCPMaxWait(),
	}, nil
}

// prepareCampaign loads typed evaluation settings directly without synthesizing CLI argv flags.
func prepareCampaign(root string, judge campaignJudge, a tools.CampaignStartArgs) (search.CampaignSpec, []string, error) {
	fail := func(err error) (search.CampaignSpec, []string, error) { return search.CampaignSpec{}, nil, err }
	for _, p := range []*string{&a.Baseline, &a.AdapterSpec, &a.Config, &a.ArchSpec, &a.LintPolicy, &judge.adapterSpec, &judge.kbDir} {
		if *p != "" {
			abs, err := filepath.Abs(*p)
			if err != nil {
				return fail(err)
			}
			*p = abs
		}
	}
	if judge.adapterSpec != "" || judge.adapterCmdJSON != "" {
		if a.AdapterSpec != "" && a.AdapterSpec != judge.adapterSpec {
			return fail(errors.New("this server already has an evaluation adapter; omit adapter_spec"))
		}
		a.AdapterSpec = judge.adapterSpec
	}

	cfg, cfgKeys, err := search.LoadOptimizeConfigFile(a.Config)
	if err != nil {
		return fail(err)
	}
	if a.Baseline != "" {
		cfg.ControlPath = a.Baseline
	}
	if len(a.Cases) > 0 {
		cfg.Cases = slices.Clone(a.Cases)
	} else if !cfgKeys["cases"] {
		return fail(errors.New("name the cases to optimize: pass cases, or a config that lists them"))
	}
	slices.Sort(cfg.Cases)
	cfg.Cases = slices.Compact(cfg.Cases)
	if !cfgKeys["objective_mode"] {
		cfg.ObjectiveMode = "geomean"
	}
	if a.LintPolicy != "" {
		pol, perr := loadLintPolicy(a.LintPolicy)
		if perr != nil {
			return fail(perr)
		}
		cfg.LintPolicy = pol
	}

	configDir := "."
	if a.Config != "" {
		configDir = filepath.Dir(a.Config)
	}
	specDir := ""
	if a.AdapterSpec != "" {
		specDir = filepath.Dir(a.AdapterSpec)
	}

	if cfg.ControlPath == "" {
		return fail(errors.New("name the baseline kernel: pass baseline, or a config with control_path"))
	}
	for _, p := range []*string{&cfg.ControlPath, &cfg.VerifierRulesDir, &cfg.HardwareDir, &cfg.IRFilePath, &cfg.MemoryRoot} {
		if *p != "" && !filepath.IsAbs(*p) && !store.IsDisabledPath(*p) {
			*p = filepath.Join(configDir, *p)
		}
	}
	if cfg.MemoryRoot == "" {
		cfg.MemoryRoot = store.MemoryDir(root)
	}
	if cfg.VerifierRulesDir == "" {
		dir, rp, _, err := harness.ResolveVerifierRules(root, "")
		if err != nil {
			return fail(err)
		}
		if rp != "" {
			cfg.VerifierRulesDir = dir
		}
	}
	arch, err := profiler.LoadArchSpec(a.ArchSpec)
	if err != nil {
		return fail(err)
	}
	if arch != nil {
		cfg.ArchSpec = arch
	}
	cfg.ProfileCmd = expandProfileCmdVars(cfg.ProfileCmd, specDir, configDir)
	cfg.ResidentCmd = expandProfileCmdVars(cfg.ResidentCmd, specDir, configDir)

	spec := search.CampaignSpec{Optimize: cfg, AdapterSpec: a.AdapterSpec, KBDir: judge.kbDir}
	var seal, missing []string
	switch {
	case judge.adapterCmdJSON != "":
		if err := json.Unmarshal([]byte(judge.adapterCmdJSON), &spec.AdapterCmd); err != nil {
			return fail(fmt.Errorf("invalid --adapter-cmd JSON array: %w", err))
		}
		seal, missing = adapter.CommandFiles("", spec.AdapterCmd)
	case a.AdapterSpec != "":
		if seal, missing, err = adapter.SealedFiles(a.AdapterSpec); err != nil {
			return fail(err)
		}
	default:
		return fail(errors.New("no evaluation adapter: pass adapter_spec (CLI: --adapter-spec)"))
	}
	others, gone := adapter.CommandFiles("", cfg.ResidentCmd, cfg.ProfileCmd)
	seal, missing = append(seal, others...), append(missing, gone...)
	if dir := cfg.VerifierRulesDir; dir != "" && !store.IsDisabledPath(dir) {
		rules := store.VerifierRulesPathInDir(dir)
		if _, err := os.Stat(rules); err == nil {
			seal = append(seal, rules)
		} else {
			missing = append(missing, rules)
		}
	}
	slices.Sort(missing)
	spec.Unsealed = slices.Compact(missing)
	slices.Sort(seal)
	return spec, slices.Compact(seal), nil
}

// connectCampaign opens what a locked spec names.
func connectCampaign(spec search.CampaignSpec) (search.OptimizeConfig, func(), error) {
	cfg := spec.Optimize
	var closers []func()
	closeAll := func() {
		for _, c := range slices.Backward(closers) {
			c()
		}
	}
	fail := func(err error) (search.OptimizeConfig, func(), error) {
		closeAll()
		return cfg, nil, err
	}
	adapterCmd := ""
	if len(spec.AdapterCmd) > 0 {
		b, err := json.Marshal(spec.AdapterCmd)
		if err != nil {
			return fail(err)
		}
		adapterCmd = string(b)
	}
	var err error
	if cfg.Adapter, err = resolveAdapterRunner(spec.AdapterSpec, adapterCmd); err != nil {
		return fail(err)
	}
	c, err := verify.NewClient("")
	if err != nil {
		return fail(err)
	}
	closers = append(closers, func() { c.Close() })
	cfg.Verifier = c
	if cfg.MemoryRoot != "" && !store.IsDisabledPath(cfg.MemoryRoot) {
		st, err := memory.Open(cfg.MemoryRoot, c)
		if err != nil {
			return fail(err)
		}
		closers = append(closers, func() { st.Close() })
		cfg.MemoryStore = st
	}
	if cfg.KBStore, err = loadOptimizeKB(kb.DiscoverDir(spec.KBDir)); err != nil {
		return fail(fmt.Errorf("load the knowledge base: %w", err))
	}
	if len(cfg.ResidentCmd) > 0 {
		var rwTimeout time.Duration
		if spec.AdapterSpec != "" {
			var cs adapter.CmdAdapterSpec
			if raw, rerr := os.ReadFile(spec.AdapterSpec); rerr == nil && json.Unmarshal(raw, &cs) == nil && cs.TimeoutSec > 0 {
				rwTimeout = time.Duration(cs.TimeoutSec) * time.Second
			}
		}
		rw := &adapter.ResidentWorker{Cmd: cfg.ResidentCmd, Timeout: rwTimeout}
		closers = append(closers, func() { rw.Close() })
		cfg.T1Resident = rw
	}
	return cfg, closeAll, nil
}

// maxCLIWait lets a shell user wait for an evaluation in one command; MCP calls stay below client timeouts.
const maxCLIWait = 30 * time.Minute

func cmdCampaign(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: campaign start|next|submit|restore-parent|sweep|result|finish|friction|export|audit|trace|run|hook|worker|migrate-arch")
	}
	sub := args[0]
	if sub == "run" {
		return cmdCampaignRun(args[1:])
	}
	fs := flag.NewFlagSet("campaign "+sub, flag.ExitOnError)
	root := fs.String("root", defaultCampaignRoot(), "directory of all campaigns (env KARSI_CAMPAIGN_ROOT)")
	id := fs.String("campaign", "", "campaign ID (default: the only active one)")
	var pathFlag, parentFlag, casesFlag, outFlag, submissionFlag string
	var waitFlag bool
	var waitSecFlag int
	if slices.Contains([]string{"submit", "sweep", "restore-parent"}, sub) {
		fs.StringVar(&pathFlag, "path", "", "kernel source file")
		fs.StringVar(&parentFlag, "parent", map[string]string{"restore-parent": "best"}[sub], "parent candidate ID, best, or root")
	}
	if slices.Contains([]string{"start", "submit"}, sub) {
		fs.StringVar(&casesFlag, "cases", "", "comma-separated case IDs")
	}
	if slices.Contains([]string{"sweep", "export", "trace"}, sub) {
		fs.StringVar(&outFlag, "out", "", "optional destination file path")
	}
	if slices.Contains([]string{"submit", "sweep"}, sub) {
		fs.BoolVar(&waitFlag, "wait", false, "wait for the result")
	}
	if slices.Contains([]string{"submit", "result", "finish"}, sub) {
		fs.IntVar(&waitSecFlag, "wait-seconds", map[string]int{"result": 90, "finish": int(maxCLIWait / time.Second)}[sub], "seconds to wait for the result")
	}
	if slices.Contains([]string{"result", "friction"}, sub) {
		fs.StringVar(&submissionFlag, "submission", "", "submission ID")
	}
	ctx, stop := interruptContext()
	defer stop()

	var judge campaignJudge
	var call func(*search.CampaignService) (any, error)
	switch sub {
	case "start":
		var a tools.CampaignStartArgs
		fs.StringVar(&a.Baseline, "baseline", "", "kernel source to beat (default: control_path of --config)")
		fs.StringVar(&judge.adapterSpec, "adapter-spec", "", "adapter spec that compiles, checks and times a kernel")
		fs.StringVar(&judge.adapterCmdJSON, "adapter-cmd", "", "JSON array of a custom adapter command, instead of --adapter-spec")
		fs.StringVar(&judge.kbDir, "kb-dir", "", "read-only knowledge base directory")
		fs.StringVar(&a.Config, "config", "", "evaluation config see examples/flash_mla_playbook/optimize-config.slow-llm.json")
		fs.StringVar(&a.ArchSpec, "arch-spec", "", "hardware spec JSON")
		fs.StringVar(&a.LintPolicy, "lint-policy", "", "lint policy JSON")
		budgets := map[string]*int64{
			"max-submissions":  fs.Int64("max-submissions", 0, "submission budget (default: no limit)"),
			"max-gpu-seconds":  fs.Int64("max-gpu-seconds", 0, "evaluation time budget (default: no limit)"),
			"max-wall-seconds": fs.Int64("max-wall-seconds", 0, "wall-clock budget from the start (default: no limit)"),
		}
		synthetic := fs.Bool("allow-synthetic", false, "accept the built-in fake adapter (tests and demos)")
		call = func(s *search.CampaignService) (any, error) {
			var err error
			if a.Cases, err = parseCaseList(casesFlag); err != nil {
				return nil, fmt.Errorf("invalid --cases: %w", err)
			}
			a.Campaign = *id
			fs.Visit(func(f *flag.Flag) { // an explicit 0 is a real limit
				switch f.Name {
				case "max-submissions":
					a.MaxSubmissions = budgets[f.Name]
				case "max-gpu-seconds":
					a.MaxGPUSeconds = budgets[f.Name]
				case "max-wall-seconds":
					a.MaxWallSeconds = budgets[f.Name]
				}
			})
			s.AllowSynthetic = *synthetic
			return s.Start(ctx, a)
		}
	case "next":
		call = func(s *search.CampaignService) (any, error) {
			return s.Next(ctx, tools.CampaignNextArgs{Campaign: *id})
		}
	case "submit":
		var a tools.CampaignSubmitArgs
		fs.StringVar(&a.Purpose, "purpose", "score", "quick|score|ablate")
		fs.StringVar(&a.Family, "family", "", "direction of the change")
		fs.StringVar(&a.Hypothesis, "hypothesis", "", "what should get faster, and why")
		evidenceCSV := fs.String("evidence-refs", "", "comma-separated IDs that this edit applies: kb:<id>, note:<slug>, ep:<id>, pb-<id>, pair:<n>, exp:<id>")
		fs.StringVar(&a.Friction, "friction", "", "optional workflow friction note encountered while preparing this submission")
		fs.StringVar(&a.Patch, "patch", "", "optional inline SEARCH/REPLACE patch fused into submit before evaluation")
		patchFile := fs.String("patch-file", "", "optional SEARCH/REPLACE patch file fused into submit before evaluation")
		profileCases := fs.String("profile-cases", "", "optional case IDs to profile when --profile is set")
		fs.BoolVar(&a.Profile, "profile", false, "capture on-demand profiler hotspot & lowered-IR diagnosis on the slowest/selected case")
		fs.StringVar(&a.ProfilerBackend, "profiler-backend", "", "optional profiler backend override (auto|ncu|nsys|mcprofiler|mctracer|rocprofv3|resident)")
		fs.BoolVar(&a.AutoPromote, "auto-promote", false, "on purpose=quick, automatically promote a winner to free purpose=score in one call")
		call = func(s *search.CampaignService) (any, error) {
			a.Path = pathFlag
			a.Parent = parentFlag
			if a.Patch == "" && strings.TrimSpace(*patchFile) != "" {
				pb, perr := os.ReadFile(*patchFile)
				if perr != nil {
					return nil, fmt.Errorf("read --patch-file: %w", perr)
				}
				a.Patch = string(pb)
			}
			for _, ref := range strings.Split(*evidenceCSV, ",") {
				if ref = strings.TrimSpace(ref); ref != "" {
					a.EvidenceRefs = append(a.EvidenceRefs, ref)
				}
			}
			var err error
			if a.Cases, err = parseCaseList(casesFlag); err != nil {
				return nil, fmt.Errorf("invalid --cases: %w", err)
			}
			if a.ProfileCases, err = parseCaseList(*profileCases); err != nil {
				return nil, fmt.Errorf("invalid --profile-cases: %w", err)
			}
			fs.Visit(func(f *flag.Flag) {
				if f.Name == "wait-seconds" {
					a.WaitSeconds = &waitSecFlag
				}
			})
			if waitFlag && a.WaitSeconds == nil {
				sec := int(maxCLIWait / time.Second)
				a.WaitSeconds = &sec
			}
			a.Campaign = *id
			out, err := s.Submit(ctx, a)
			if err != nil || !waitFlag {
				return out, err
			}
			rep := out.(search.SubmissionReply)
			if rep.State != store.SubmissionQueued && rep.State != store.SubmissionRunning {
				return rep, nil
			}
			res, err := s.Result(ctx, tools.CampaignResultArgs{Campaign: *id, Submission: rep.ID})
			if err == nil && (rep.AutoPromotedFrom != "" || rep.FusedEdits > 0 || rep.FusedAppliedFrom != "" || rep.PatchEconomy != "" || rep.HotspotProfile != "") {
				if rrep, ok := res.(search.SubmissionReply); ok {
					if rep.AutoPromotedFrom != "" {
						rrep.AutoPromotedFrom = rep.AutoPromotedFrom
					}
					if rep.FusedEdits > 0 {
						rrep.FusedEdits = rep.FusedEdits
					}
					if rep.FusedAppliedFrom != "" && rrep.FusedAppliedFrom == "" {
						rrep.FusedAppliedFrom = rep.FusedAppliedFrom
					}
					if rep.PatchEconomy != "" && rrep.PatchEconomy == "" {
						rrep.PatchEconomy = rep.PatchEconomy
					}
					if rrep.HotspotProfile == "" && rep.HotspotProfile != "" {
						rrep.HotspotProfile = rep.HotspotProfile
					}
					return rrep, nil
				}
			}
			return res, err
		}
	case "sweep":
		var a tools.CampaignSweepArgs
		fs.StringVar(&a.Mode, "mode", "auto", "auto|knobs|synthesize")
		fs.BoolVar(&a.Promote, "promote", false, "submit verified winner for full paired T2 score")
		paramsJSON := fs.String("params", "", "optional JSON object of knob arrays, e.g. '{\"BLOCK\":[\"128\",\"256\"]}'")
		candsCSV := fs.String("candidates", "", "optional comma-separated candidate/submission IDs for synthesis")
		maxTrials := fs.Int("max-trials", 8, "maximum knob trials to evaluate (1..24)")
		call = func(s *search.CampaignService) (any, error) {
			a.Campaign = *id
			a.Path = pathFlag
			a.Parent = parentFlag
			a.OutPath = outFlag
			a.MaxTrials = maxTrials
			if strings.TrimSpace(*paramsJSON) != "" {
				if err := json.Unmarshal([]byte(*paramsJSON), &a.Params); err != nil {
					return nil, fmt.Errorf("invalid --params JSON: %w", err)
				}
			}
			for _, tok := range strings.Split(*candsCSV, ",") {
				if tok = strings.TrimSpace(tok); tok != "" {
					a.Candidates = append(a.Candidates, tok)
				}
			}
			out, err := s.Sweep(ctx, a)
			if err != nil || !waitFlag {
				return out, err
			}
			if srep, ok := out.(search.CampaignSweepReply); ok && srep.PromotedSubmission != nil {
				waited, werr := s.Result(ctx, tools.CampaignResultArgs{Campaign: *id, Submission: srep.PromotedSubmission.ID})
				if werr != nil {
					if perr := printJSON(srep); perr != nil {
						return nil, fmt.Errorf("wait for promoted submission %s: %w (print sweep reply: %v)", srep.PromotedSubmission.ID, werr, perr)
					}
					return nil, fmt.Errorf("wait for promoted submission %s: %w", srep.PromotedSubmission.ID, werr)
				}
				if wrep, wok := waited.(search.SubmissionReply); wok {
					srep.PromotedSubmission = &wrep
					srep.Budget = wrep.Budget
					if wrep.State == store.SubmissionDone {
						var vr struct {
							Verdict string `json:"verdict"`
						}
						_ = json.Unmarshal(wrep.Result, &vr)
						srep.NextStep = fmt.Sprintf("Promoted submission %s finished with verdict=%s (no campaign_result call needed).", wrep.ID, vr.Verdict)
					}
					return srep, nil
				}
			}
			return out, nil
		}
	case "restore-parent":
		call = func(s *search.CampaignService) (any, error) {
			return s.RestoreParent(ctx, tools.CampaignRestoreArgs{Campaign: *id, Path: pathFlag, Parent: parentFlag})
		}
	case "result":
		call = func(s *search.CampaignService) (any, error) {
			return s.Result(ctx, tools.CampaignResultArgs{Campaign: *id, Submission: submissionFlag, WaitSeconds: &waitSecFlag})
		}
	case "finish":
		var a tools.CampaignFinishArgs
		fs.BoolVar(&a.Stop, "stop", false, "cancel waiting and running submissions first")
		fs.BoolVar(&a.Abandon, "abandon", false, "close without the re-test")
		call = func(s *search.CampaignService) (any, error) {
			fs.Visit(func(f *flag.Flag) {
				if f.Name == "wait-seconds" {
					a.WaitSeconds = &waitSecFlag
				}
			})
			a.Campaign = *id
			return s.Finish(ctx, a)
		}
	case "friction":
		var a tools.CampaignFrictionArgs
		fs.StringVar(&a.Kind, "kind", "", strings.Join(store.FrictionKinds, "|")+" (unknown values fall back to other)")
		fs.StringVar(&a.Pattern, "pattern", "", "optional two-level pattern key area.symptom")
		fs.StringVar(&a.Text, "text", "", "observable symptom of the workflow problem, in one sentence")
		fs.StringVar(&a.Evidence, "evidence", "", "log line, file:line, command output or timing")
		fs.StringVar(&a.Tried, "tried", "", "optional exact call or action tried (what_i_tried)")
		fs.StringVar(&a.Workaround, "workaround", "", "optional temporary workaround used")
		fs.Int64Var(&a.About, "about", 0, "number of the friction that this explains")
		list := fs.Bool("list", false, "list the frictions instead of reporting one")
		resolve := fs.Int64("resolve", 0, "close the friction with this number; needs --resolution")
		resolution := fs.String("resolution", "", "the fix, or the check that proves it")
		call = func(s *search.CampaignService) (any, error) {
			a.Campaign = *id
			a.Submission = submissionFlag
			if !*list && *resolve == 0 {
				return s.Friction(ctx, a)
			}
			dbPath := store.CampaignsDBPath(s.Root)
			if _, err := os.Stat(dbPath); err != nil {
				return nil, fmt.Errorf("no campaign in %s", s.Root)
			}
			db, err := store.Open(dbPath)
			if err != nil {
				return nil, err
			}
			defer db.Close()
			if *resolve != 0 {
				return db.ResolveFriction(ctx, *resolve, *resolution)
			}
			rows, err := db.ListFrictions(ctx, *id)
			return map[string]any{"frictions": append([]store.Friction{}, rows...)}, err
		}
	case "export":
		call = func(s *search.CampaignService) (any, error) {
			return s.Export(ctx, *id, outFlag)
		}
	case "audit":
		call = func(s *search.CampaignService) (any, error) {
			rep, aerr := s.Audit(ctx, *id)
			if aerr != nil {
				return nil, aerr
			}
			if perr := printJSON(rep); perr != nil {
				return nil, perr
			}
			if !rep.Passed {
				return nil, fmt.Errorf("campaign %q failed auditability checks", rep.Campaign)
			}
			return nil, nil
		}
	case "trace":
		format := fs.String("format", "otlp", "trace export format (otlp|chrome|summary)")
		call = func(s *search.CampaignService) (any, error) {
			bundle, raw, terr := s.Trace(ctx, *id, *format)
			if terr != nil {
				return nil, terr
			}
			if strings.TrimSpace(outFlag) != "" {
				if err := os.MkdirAll(filepath.Dir(outFlag), 0o755); err != nil {
					return nil, err
				}
				if err := os.WriteFile(outFlag, raw, 0o644); err != nil {
					return nil, err
				}
				return map[string]any{
					"campaign": bundle.CampaignID,
					"trace_id": bundle.TraceID,
					"format":   *format,
					"spans":    bundle.Summary.TotalSpans,
					"out":      outFlag,
				}, nil
			}
			_, err := os.Stdout.Write(append(raw, '\n'))
			return nil, err
		}
	case "worker": // started by the campaign's queue: worker --root DIR CAMPAIGN JOB
		call = func(s *search.CampaignService) (any, error) {
			if fs.NArg() != 2 {
				return nil, errors.New("usage: campaign worker --root DIR CAMPAIGN JOB")
			}
			return nil, s.Worker(ctx, fs.Arg(0), fs.Arg(1))
		}
	case "hook": // installed by the launcher as the agent's Stop hook
		ratio := fs.Float64("cache-write-read-ratio", defaultCacheWriteReadRatio, "cache write/read price ratio for economic session rollover (0 disables)")
		workerID := fs.Int("worker-id", 0, "1-indexed parallel worker slot (0 for single-worker campaign)")
		call = func(s *search.CampaignService) (any, error) {
			return cmdCampaignHookWithOpts(ctx, s, *id, *ratio, *workerID)
		}
	case "migrate-arch":
		targetArch := fs.String("arch", "", "real hardware arch tag to replace unknown-arch (e.g. sm_89)")
		dbPath := fs.String("db", "", "SQLite campaigns.db path (defaults to <root>/campaigns.db)")
		call = func(s *search.CampaignService) (any, error) {
			p := *dbPath
			if p == "" {
				p = store.CampaignsDBPath(s.Root)
			}
			db, err := store.Open(p)
			if err != nil {
				return nil, err
			}
			defer db.Close()
			return db.MigrateUnknownArch(ctx, *targetArch)
		}
	default:
		return fmt.Errorf("unknown campaign subcommand %q (want start|next|submit|restore-parent|sweep|result|finish|friction|export|audit|trace|run|hook|worker|migrate-arch)", sub)
	}
	_ = fs.Parse(normalizeCampaignWaitArgs(sub, args[1:]))
	if sub != "worker" && fs.NArg() > 0 {
		return fmt.Errorf("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	s, err := newCampaignService(*root, judge)
	if err != nil {
		return err
	}
	s.MaxWait = maxCLIWait
	out, err := call(s)
	if err != nil || out == nil {
		return err
	}
	return printCampaignJSON(out)
}

// printCampaignJSON mirrors MCP's tools.HintCarrier delivery for CLI callers by attaching
// clamped out-of-band hints under top-level "hints" without breaking JSON-only stdout parsers.
func printCampaignJSON(out any) error {
	return printCampaignJSONTo(os.Stdout, out)
}

func printCampaignJSONTo(w io.Writer, out any) error {
	hc, ok := out.(tools.HintCarrier)
	if !ok {
		return printJSONTo(w, out)
	}
	hints := tools.ClampHints(hc.ToolHints())
	if len(hints) == 0 {
		return printJSONTo(w, out)
	}
	raw, err := json.Marshal(out)
	if err != nil {
		return err
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return printJSONTo(w, out)
	}
	obj["hints"] = hints
	return printJSONTo(w, obj)
}

func isPositiveDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// normalizeCampaignWaitArgs accepts "--wait 300" / "--wait=300" as a natural alias for
// "--wait-seconds 300" on subcommands that register --wait-seconds (preserving --wait on submit).
// On result/finish (which wait by default), bare "--wait" / "--wait=true" is dropped.
func normalizeCampaignWaitArgs(sub string, argv []string) []string {
	if sub != "submit" && sub != "result" && sub != "finish" {
		return argv
	}
	out := make([]string, 0, len(argv)+2)
	for i := 0; i < len(argv); i++ {
		arg := argv[i]
		if (arg == "--wait" || arg == "-wait") && i+1 < len(argv) && isPositiveDigits(argv[i+1]) {
			if sub == "submit" {
				out = append(out, "--wait", "--wait-seconds", argv[i+1])
			} else {
				out = append(out, "--wait-seconds", argv[i+1])
			}
			i++
			continue
		}
		if sub != "submit" && (arg == "--wait" || arg == "-wait" || arg == "--wait=true" || arg == "-wait=true" || arg == "--wait=false" || arg == "-wait=false") {
			continue
		}
		val, ok := strings.CutPrefix(arg, "--wait=")
		if !ok {
			val, ok = strings.CutPrefix(arg, "-wait=")
		}
		if ok && isPositiveDigits(val) {
			if sub == "submit" {
				out = append(out, "--wait", "--wait-seconds="+val)
			} else {
				out = append(out, "--wait-seconds="+val)
			}
			continue
		}
		out = append(out, arg)
	}
	return out
}
