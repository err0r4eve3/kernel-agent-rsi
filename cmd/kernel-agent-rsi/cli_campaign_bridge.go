package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

type cliCampaignCtx struct {
	svc        *search.CampaignService
	campaignID string
	scope      tools.CampaignScope
}

// resolveCLIActiveCampaign resolves KARSI_CAMPAIGN or the sole active campaign under
// defaultCampaignRoot() without adding CLI flags, keeping offline CLI calls silent when absent
// or when several campaigns are active without KARSI_CAMPAIGN.
func resolveCLIActiveCampaign() (cliCampaignCtx, bool) {
	root := defaultCampaignRoot()
	if _, err := os.Stat(store.CampaignsDBPath(root)); err != nil {
		return cliCampaignCtx{}, false
	}
	svc, err := newCampaignService(root, campaignJudge{})
	if err != nil {
		return cliCampaignCtx{}, false
	}
	cid := strings.TrimSpace(os.Getenv("KARSI_CAMPAIGN"))
	svc.Campaign = cid
	sc, err := svc.ActiveScope(context.Background(), cid)
	if err != nil {
		return cliCampaignCtx{}, false
	}
	if cid == "" {
		db, derr := store.OpenReadOnly(store.CampaignsDBPath(svc.Root))
		if derr != nil {
			return cliCampaignCtx{}, false
		}
		active, aerr := db.ActiveCampaigns(context.Background())
		_ = db.Close()
		if aerr != nil || len(active) != 1 {
			return cliCampaignCtx{}, false
		}
		cid = active[0]
		svc.Campaign = cid
	}
	return cliCampaignCtx{svc: svc, campaignID: cid, scope: sc}, true
}

func activeCLIVerifierRules(cctx cliCampaignCtx, ok bool) []harness.VerifierRule {
	if ok && len(cctx.scope.EvolvedRules) > 0 {
		return cctx.scope.EvolvedRules
	}
	root := defaultCampaignRoot()
	for _, dir := range []string{store.RSIDir(root), filepath.Join(harness.LiveHarnessDir(root), "kb")} {
		if rules, err := harness.LoadVerifierRules(dir); err == nil && len(rules) > 0 {
			return rules
		}
	}
	return nil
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
