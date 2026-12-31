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

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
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

func (cctx cliCampaignCtx) artifactResolver() tools.ArtifactResolver {
	var ops tools.CampaignOps
	if cctx.svc != nil {
		ops = cctx.svc
	}
	return tools.ArtifactResolver{
		Campaigns:  ops,
		CampaignID: cctx.campaignID,
	}
}

// resolveCLIActiveCampaign resolves KARSI_CAMPAIGN or the sole active campaign under
// defaultCampaignRoot() without adding CLI flags. Without KARSI_CAMPAIGN, commands also work when no
// campaign or several are active. A campaign that KARSI_CAMPAIGN names must be readable, because an answer
// under default rules would disagree with its judge.
func resolveCLIActiveCampaign() (cliCampaignCtx, bool, error) {
	root := defaultCampaignRoot()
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
// share defaultCampaignRoot() and at least one enables kb_holdout_same_task, preventing holdout bypass.
func guardAmbiguousHoldoutCampaign(cmdLabel string) error {
	if strings.TrimSpace(os.Getenv("KARSI_CAMPAIGN")) != "" {
		return nil
	}
	root := defaultCampaignRoot()
	dbPath := store.CampaignsDBPath(root)
	if _, err := os.Stat(dbPath); err != nil {
		return nil
	}
	db, err := store.OpenReadOnly(dbPath)
	if err != nil {
		return nil
	}
	active, err := db.ActiveCampaigns(context.Background())
	_ = db.Close()
	if err != nil || len(active) <= 1 {
		return nil
	}
	svc, err := newCampaignService(root, campaignJudge{})
	if err != nil {
		return nil
	}
	for _, cid := range active {
		if sc, serr := svc.ActiveKBScope(context.Background(), cid); serr == nil && strings.TrimSpace(sc.HoldoutTask) != "" {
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
	rules := activeCLIVerifierRules(cctx, ok)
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

func activeCLIVerifierRules(cctx cliCampaignCtx, ok bool) []harness.VerifierRule {
	if ok {
		return cctx.scope.EvolvedRules
	}
	_, _, rules, err := harness.ResolveVerifierRules(defaultCampaignRoot(), "")
	if err != nil {
		return nil
	}
	return rules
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
