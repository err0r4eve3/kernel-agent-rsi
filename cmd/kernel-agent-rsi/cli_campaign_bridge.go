package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type cliCampaignCtx struct {
	svc        *search.CampaignService
	campaignID string
	scope      tools.CampaignScope
}

// resolveCLIActiveCampaign resolves KARSI_CAMPAIGN or the sole active campaign under
// store.DefaultRoot() without adding CLI flags. Without KARSI_CAMPAIGN, commands also work when no
// campaign or several are active. A campaign that KARSI_CAMPAIGN names must be readable, because an answer
// under default rules would disagree with its judge.
func resolveCLIActiveCampaign() (cliCampaignCtx, bool, error) {
	root := store.DefaultRoot()
	cid := strings.TrimSpace(os.Getenv("KARSI_CAMPAIGN"))
	if _, err := os.Stat(store.CampaignsDBPath(root)); err != nil && cid == "" {
		return cliCampaignCtx{}, false, nil
	}
	cctx, err := loadCLICampaign(root, cid)
	switch {
	case err == nil:
		return cctx, true, nil
	case cid != "":
		return cliCampaignCtx{}, false, fmt.Errorf("KARSI_CAMPAIGN=%s: %w", cid, err)
	case !errors.Is(err, tools.ErrNoCampaign) && !errors.Is(err, tools.ErrAmbiguousCampaign):
		fmt.Fprintf(os.Stderr, "warning: the active campaign in %s is not used: %v\n", root, err)
	}
	return cliCampaignCtx{}, false, nil
}

func loadCLICampaign(root, cid string) (cliCampaignCtx, error) {
	svc, err := newCampaignService(root, campaignJudge{})
	if err != nil {
		return cliCampaignCtx{}, err
	}
	svc.Campaign = cid
	sc, err := svc.ActiveScope(context.Background(), cid)
	if err != nil {
		return cliCampaignCtx{}, err
	}
	if cid == "" {
		db, err := store.OpenReadOnly(store.CampaignsDBPath(svc.Root))
		if err != nil {
			return cliCampaignCtx{}, err
		}
		active, err := db.ActiveCampaigns(context.Background())
		_ = db.Close()
		if err != nil {
			return cliCampaignCtx{}, err
		}
		if len(active) != 1 {
			return cliCampaignCtx{}, tools.ErrAmbiguousCampaign
		}
		cid = active[0]
		svc.Campaign = cid
	}
	return cliCampaignCtx{svc: svc, campaignID: cid, scope: sc}, nil
}

// guardAmbiguousHoldoutCampaign refuses unscoped KB/memory reads when multiple active campaigns
// share store.DefaultRoot() and at least one enables kb_holdout_same_task, or when an existing
// campaigns.db cannot be inspected to verify holdout isolation.
func guardAmbiguousHoldoutCampaign(cmdLabel string) error {
	if strings.TrimSpace(os.Getenv("KARSI_CAMPAIGN")) != "" {
		return nil
	}
	root := store.DefaultRoot()
	dbPath := store.CampaignsDBPath(root)
	if _, err := os.Stat(dbPath); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("%s: inspect %s: %w", cmdLabel, dbPath, err)
	}
	db, err := store.OpenReadOnly(dbPath)
	if err != nil {
		return fmt.Errorf("%s: open %s: %w", cmdLabel, dbPath, err)
	}
	active, err := db.ActiveCampaigns(context.Background())
	_ = db.Close()
	if err != nil {
		return fmt.Errorf("%s: list active campaigns in %s: %w", cmdLabel, dbPath, err)
	}
	if len(active) <= 1 {
		return nil
	}
	svc, err := newCampaignService(root, campaignJudge{})
	if err != nil {
		return fmt.Errorf("%s: load campaign service for %s: %w", cmdLabel, root, err)
	}
	for _, cid := range active {
		sc, serr := svc.ActiveKBScope(context.Background(), cid)
		if serr != nil {
			return fmt.Errorf("%s: inspect holdout scope for campaign %s: %w", cmdLabel, cid, serr)
		}
		if strings.TrimSpace(sc.HoldoutTask) != "" {
			return fmt.Errorf("%s: %w (%v) with kb_holdout_same_task enabled; set KARSI_CAMPAIGN=<id> to enforce holdout isolation", cmdLabel, tools.ErrAmbiguousCampaign, active)
		}
	}
	return nil
}

// cliLintScope returns the policy, hardware spec and evolved rules for a source that a command screens.
// The settings of the command's own config win over those of the active campaign.
func cliLintScope(cfg search.OptimizeConfig, cfgPath string) (*verify.PreflightPolicy, *verify.ArchSpec, []harness.VerifierRule, error) {
	cctx, ok, err := resolveCLIActiveCampaign()
	if err != nil {
		return nil, nil, nil, err
	}
	rules, err := activeCLIVerifierRules(cctx, ok)
	if err != nil && cfg.VerifierRulesDir == "" {
		return nil, nil, nil, err
	}
	if dir := cfg.VerifierRulesDir; dir != "" {
		rules = nil
		if !store.IsDisabledPath(dir) {
			if !filepath.IsAbs(dir) {
				dir = filepath.Join(filepath.Dir(cfgPath), dir)
			}
			if rules, err = harness.LoadVerifierRules(dir); err != nil {
				return nil, nil, nil, fmt.Errorf("verifier_rules_dir %s: %w", dir, err)
			}
		}
	}
	return cmp.Or(cfg.LintPolicy, cctx.scope.LintPolicy), cmp.Or(cfg.ArchSpec, cctx.scope.ArchSpec), rules, nil
}

func activeCLIVerifierRules(cctx cliCampaignCtx, ok bool) ([]harness.VerifierRule, error) {
	if ok {
		return cctx.scope.EvolvedRules, nil
	}
	_, _, rules, err := harness.ResolveVerifierRules(store.DefaultRoot(), "")
	if err != nil {
		return nil, err
	}
	return rules, nil
}

// cliToolOptions overrides what a tool call uses. A nil verifier starts one for this call, and a nil memory opens
// the store of the scope.
type cliToolOptions struct {
	verifier       *verify.Client
	memory         *memory.Store
	adapter        *adapter.Runner
	kbDir          string
	arch           string // overrides the target architecture of the KB scope
	publicHWDir    string
	screenDefaults func(*funnel.ScreenConfig)
}

func newCLIToolRegistry(cctx cliCampaignCtx, hasCamp bool, opts cliToolOptions) *tools.Registry {
	var campOps tools.CampaignOps
	// Without an active campaign, the attempts of the closed ones can still be recalled.
	var attempts tools.AttemptReader = &search.CampaignService{Root: store.DefaultRoot()}
	if hasCamp && cctx.svc != nil {
		campOps = cctx.svc
		attempts = cctx.svc
	}
	var pubHWDirs []string
	if strings.TrimSpace(opts.publicHWDir) != "" {
		pubHWDirs = []string{memory.DiscoverPublicHardwareDir(opts.publicHWDir)}
	}
	return tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier:           opts.verifier,
		Memory:             opts.memory,
		Adapter:            opts.adapter,
		KBDir:              opts.kbDir,
		PublicHardwareDirs: pubHWDirs,
		Campaigns:          campOps,
		Attempts:           attempts,
		ScreenDefaults:     opts.screenDefaults,
		ScopeResolver: func(string) (tools.CampaignScope, error) {
			if hasCamp {
				sc := cctx.scope
				if opts.kbDir != "" {
					sc.KBDir = opts.kbDir
				}
				if opts.publicHWDir != "" {
					sc.HardwareDir = opts.publicHWDir
				}
				return sc, nil
			}
			rules, err := activeCLIVerifierRules(cctx, false)
			if err != nil {
				return tools.CampaignScope{}, err
			}
			return tools.CampaignScope{
				EvolvedRules: rules,
				KBDir:        opts.kbDir,
				HardwareDir:  opts.publicHWDir,
			}, nil
		},
		KBScopeResolver: func(string) (scope kb.SearchOptions, err error) {
			if hasCamp && cctx.svc != nil {
				scope, err = cctx.svc.ActiveKBScope(context.Background(), cctx.campaignID)
			} else {
				scope, err = kb.RatchetOnlyOptions(store.RSIDir(store.DefaultRoot()))
			}
			scope.RequireArch = cmp.Or(opts.arch, scope.RequireArch)
			return scope, err
		},
		MemoryOpener: func(sc tools.CampaignScope) (*memory.Store, func(), error) {
			if opts.memory != nil {
				return opts.memory, func() {}, nil
			}
			memRoot := strings.TrimSpace(sc.MemoryRoot)
			if store.IsDisabledPath(memRoot) {
				return nil, func() {}, nil
			}
			if memRoot == "" {
				memRoot = store.MemoryDir("")
			}
			if store.IsDisabledPath(memRoot) {
				return nil, func() {}, nil
			}
			st, err := memory.Open(memRoot, opts.verifier)
			if err != nil {
				return nil, func() {}, err
			}
			return st, func() { _ = st.Close() }, nil
		},
	})
}

func runCLITool(ctx context.Context, cctx cliCampaignCtx, hasCamp bool, opts cliToolOptions, toolName string, args map[string]any) (tools.ToolResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if opts.verifier == nil {
		vc, err := verify.NewClient("")
		if err != nil {
			observeCLIError(cctx, hasCamp, toolName, err)
			return tools.ToolResult{}, err
		}
		defer vc.Close()
		opts.verifier = vc
	}
	if args == nil {
		args = map[string]any{}
	}
	if hasCamp && cctx.campaignID != "" {
		if _, exists := args["campaign"]; !exists {
			args["campaign"] = cctx.campaignID
		}
	}
	rawArgs, err := json.Marshal(args)
	if err != nil {
		observeCLIError(cctx, hasCamp, toolName, err)
		return tools.ToolResult{}, err
	}
	tr := newCLIToolRegistry(cctx, hasCamp, opts).Dispatch(ctx, toolName, rawArgs)
	if !tr.OK {
		derr := errors.New(tr.Error)
		observeCLIError(cctx, hasCamp, toolName, derr)
		return tr, derr
	}
	if tr.Failed && toolName == "kb_get" {
		msg := "kb card not found"
		if m, ok := tr.Data.(map[string]any); ok {
			if eText, _ := m["error"].(string); eText != "" {
				msg = eText
			}
		}
		derr := errors.New(msg)
		observeCLIError(cctx, hasCamp, toolName, derr)
		return tr, derr
	}
	if hasCamp && cctx.svc != nil {
		cctx.svc.ObserveContextReadWithResult(ctx, toolName, rawArgs, tr.RawJSON)
	}
	return tr, nil
}

func dispatchCLITool(ctx context.Context, cctx cliCampaignCtx, hasCamp bool, opts cliToolOptions, toolName string, args map[string]any) error {
	tr, err := runCLITool(ctx, cctx, hasCamp, opts, toolName, args)
	if err != nil {
		return err
	}
	return printJSON(json.RawMessage(tr.RawJSON))
}

func observeCLIRead(cctx cliCampaignCtx, ok bool, tool string, args map[string]any, result any) {
	if !ok || cctx.svc == nil {
		return
	}
	if args == nil {
		args = map[string]any{}
	}
	if cctx.campaignID != "" {
		args["campaign"] = cctx.campaignID
	}
	rawArgs, _ := json.Marshal(args)
	resText := ""
	if result != nil {
		if b, err := json.Marshal(result); err == nil {
			resText = string(b)
		}
	}
	cctx.svc.ObserveContextReadWithResult(context.Background(), tool, rawArgs, resText)
}

func observeCLIError(cctx cliCampaignCtx, ok bool, tool string, err error) {
	if !ok || cctx.svc == nil || err == nil {
		return
	}
	_ = cctx.svc.ObserveToolError(context.Background(), cctx.campaignID, tool, err.Error())
}
