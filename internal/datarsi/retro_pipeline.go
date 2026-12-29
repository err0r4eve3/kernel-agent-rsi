package datarsi

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const RetroStateFile = "retro_state.json"

// RetroEvidenceBoundary records the exact empirical scope and VaG isolation count of a retro run.
type RetroEvidenceBoundary struct {
	Tier               string   `json:"tier"`
	Scope              string   `json:"scope"`
	ConfirmedCampaigns int      `json:"confirmed_campaigns"`
	TotalCampaigns     int      `json:"total_campaigns"`
	VaGIsolatedCount   int      `json:"vag_isolated_count"`
	ProvenanceSources  []string `json:"provenance_sources,omitempty"`
}

// RetroAdverseAndCost ensures adverse baselines, worst cases, and compute/token costs are always reported.
type RetroAdverseAndCost struct {
	AdverseBaseline            string  `json:"adverse_baseline"`
	WorstCaseOrFailureBoundary string  `json:"worst_case_or_failure_boundary"`
	TotalGPUSeconds            float64 `json:"total_gpu_seconds"`
	TotalBilledTokens          float64 `json:"total_billed_tokens"`
	ConfirmFallbackLossNats    float64 `json:"confirm_fallback_loss_nats,omitempty"`
}

// RetroActionItem is one stratified action routed onto guard > lint > gate > kb > prose.
type RetroActionItem struct {
	ID                  string   `json:"id"`
	Layer               string   `json:"layer"`
	Category            string   `json:"category"`
	TargetOwner         string   `json:"target_owner"`
	Summary             string   `json:"summary"`
	EvidenceIDs         []string `json:"evidence_ids"`
	RecurrenceCampaigns int      `json:"recurrence_campaigns"`
	WhyNotHigherLayer   string   `json:"why_not_higher_layer,omitempty"`
}

// RetroPacket is the machine-readable karsi-retro/v1 output checked by `karsi-verify lint retro`.
type RetroPacket struct {
	Schema              string                  `json:"schema"`
	GeneratedAt         string                  `json:"generated_at"`
	CampaignFilter      string                  `json:"campaign_filter,omitempty"`
	EvidenceBoundary    RetroEvidenceBoundary   `json:"evidence_boundary"`
	MetricsSummary      TrajectorySuiteSummary  `json:"metrics_summary"`
	AdverseAndCost      RetroAdverseAndCost     `json:"adverse_and_cost"`
	LayeredActions      []RetroActionItem       `json:"layered_actions"`
	DistilledCards      []string                `json:"distilled_cards,omitempty"`
	EnforcerEscalations []string                `json:"enforcer_escalations,omitempty"`
	DefectClassHealth   *rsi.DefectClassSummary `json:"defect_class_health,omitempty"`
	LintReport          *verify.LintReport      `json:"lint_report,omitempty"`
}

// RetroPipelineConfig configures read-only trajectory stratification and self-lint verification.
type RetroPipelineConfig struct {
	DBPaths          []string
	CampaignID       string
	ArchTag          string
	OutDir           string
	EmitKBCardsDir   string
	EnforcerRegistry string
	Strict           bool
	Verifier         *verify.Client
}

func mapAltitudeToLayer(layerOrAlt string) string {
	switch strings.ToLower(strings.TrimSpace(layerOrAlt)) {
	case "guard", "tool_code", "tool":
		return "guard"
	case "lint", "static_lint":
		return "lint"
	case "gate", "oracle", "eval_gate":
		return "gate"
	case "kb", "wiki", "card":
		return "kb"
	default:
		return "prose"
	}
}

func retroLayerRank(layer string) int {
	switch layer {
	case "guard":
		return 0
	case "lint":
		return 1
	case "gate":
		return 2
	case "kb":
		return 3
	default:
		return 4
	}
}

func defaultWhyNotHigher(category string) string {
	switch category {
	case "unpromoted-quick-winner":
		return "requires campaign-level agent judgment on anchor subset coverage before auto-promoting"
	default:
		return ""
	}
}

// BuildCloseEpochRetroState compiles a lightweight karsi-retro/v1 state packet at campaign close.
func BuildCloseEpochRetroState(ctx context.Context, db *store.DB, campaignID, archTag string) (RetroPacket, error) {
	subs, err := db.ListSubmissions(ctx, campaignID, "")
	if err != nil {
		return RetroPacket{}, err
	}
	state := "closed"
	if c, cerr := db.GetCampaign(ctx, campaignID); cerr == nil && c.State != "" {
		state = c.State
	}
	audit, err := auditSingleCampaign(ctx, db, "", campaignID, state, subs)
	if err != nil {
		return RetroPacket{}, err
	}
	frictions, err := db.ListFrictions(ctx, campaignID)
	if err != nil {
		return RetroPacket{}, err
	}
	groups := make(frictionGroups)
	subIdx := make(map[string]store.Submission, len(subs))
	for _, s := range subs {
		subIdx[s.ID] = s
	}
	groups.add("close-epoch", frictions, subIdx)
	suite := TrajectoryAuditSuite{
		Schema:    "karsi-trajectory-audit/v1",
		Generated: nowUTC(),
		Campaigns: []CampaignTrajectoryAudit{audit},
		Frictions: groups.sorted(),
		Summary:   summarizeTrajectorySuite([]CampaignTrajectoryAudit{audit}),
	}
	pkt := buildRetroPacketFromSuite(suite, campaignID, archTag, nil)
	if cwd, cerr := os.Getwd(); cerr == nil {
		if dch, derr := rsi.LoadDefectClassSummary(cwd); derr == nil {
			pkt.DefectClassHealth = dch
		}
	}
	return pkt, nil
}

// WriteRetroState persists retro_state.json atomically inside dir.
func WriteRetroState(dir string, pkt RetroPacket) error {
	if strings.TrimSpace(dir) == "" {
		return fmt.Errorf("retro state directory must be non-empty")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(pkt, "", "  ")
	if err != nil {
		return err
	}
	target := filepath.Join(dir, RetroStateFile)
	return proc.WriteFileAtomic(target, append(b, '\n'), 0o644)
}

// ReadRetroState loads retro_state.json from dir when present.
func ReadRetroState(dir string) (*RetroPacket, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, os.ErrNotExist
	}
	raw, err := os.ReadFile(filepath.Join(dir, RetroStateFile))
	if err != nil {
		return nil, err
	}
	var pkt RetroPacket
	if err := json.Unmarshal(raw, &pkt); err != nil {
		return nil, fmt.Errorf("parse %s: %w", RetroStateFile, err)
	}
	return &pkt, nil
}

func buildRetroPacketFromSuite(suite TrajectoryAuditSuite, campaignFilter, archTag string, escalations []rsi.EnforcerEntry) RetroPacket {
	vagIsolated := 0
	var totalGPU, totalTokens, maxFallbackLoss float64
	worstBoundary := "no unconfirmed fallback observed"
	actions := []RetroActionItem{}
	idx := 0

	for _, c := range suite.Campaigns {
		totalGPU += c.Funnel.TotalGPUSeconds
		if c.Tokens != nil {
			totalTokens += c.Tokens.BilledEquivalentTokens
		}
		if c.Confirm.Status != "CONFIRMED" {
			vagIsolated++
		}
		if c.Confirm.ConfirmFallbackLossNats > maxFallbackLoss {
			maxFallbackLoss = c.Confirm.ConfirmFallbackLossNats
			worstBoundary = fmt.Sprintf("campaign %s fallback loss %.3f nats (%s)", c.CampaignID, maxFallbackLoss, firstNonEmpty(c.Confirm.PrimaryFailureReason, c.Confirm.Status))
		} else if c.Confirm.Status == "NOT_CONFIRMED" && worstBoundary == "no unconfirmed fallback observed" {
			worstBoundary = fmt.Sprintf("campaign %s ended NOT_CONFIRMED (%s)", c.CampaignID, firstNonEmpty(c.Confirm.PrimaryFailureReason, "fresh-seed failure"))
		}
		for _, a := range c.Actions {
			idx++
			layer := mapAltitudeToLayer(a.Layer)
			ev := slices.Clone(a.EvidenceIDs)
			if len(ev) == 0 {
				ev = []string{c.CampaignID}
			}
			why := ""
			if layer == "prose" {
				why = defaultWhyNotHigher(a.Category)
			}
			actions = append(actions, RetroActionItem{
				ID:                  fmt.Sprintf("ra-%03d", idx),
				Layer:               layer,
				Category:            a.Category,
				TargetOwner:         firstNonEmpty(a.TargetOwner, "internal/search"),
				Summary:             a.Summary,
				EvidenceIDs:         ev,
				RecurrenceCampaigns: 1,
				WhyNotHigherLayer:   why,
			})
		}
	}

	for _, g := range suite.Frictions {
		if !g.TraceVerified {
			vagIsolated++
			continue
		}
		if g.Escalation == nil && !g.Open {
			continue
		}
		idx++
		layer := mapAltitudeToLayer(g.TargetAltitude)
		if len(g.Campaigns) >= recurringCampaigns && layer == "prose" {
			layer = "guard"
		}
		ev := slices.Clone(g.Submissions)
		if len(ev) == 0 {
			ev = slices.Clone(g.Campaigns)
		}
		if len(ev) == 0 {
			ev = []string{g.Signature}
		}
		summary := g.Text
		owner := "framework:" + layer
		if g.Escalation != nil {
			summary = g.Escalation.Summary
			owner = g.Escalation.TargetOwner
		}
		actions = append(actions, RetroActionItem{
			ID:                  fmt.Sprintf("ra-%03d", idx),
			Layer:               layer,
			Category:            "workflow-friction:" + g.Kind,
			TargetOwner:         owner,
			Summary:             summary,
			EvidenceIDs:         ev,
			RecurrenceCampaigns: max(len(g.Campaigns), 1),
		})
	}

	var escIDs []string
	for _, e := range escalations {
		idx++
		escIDs = append(escIDs, e.RuleID)
		ev := slices.Clone(e.EvidenceEpisodes)
		if len(ev) == 0 {
			ev = []string{e.RuleID}
		}
		actions = append(actions, RetroActionItem{
			ID:                  fmt.Sprintf("ra-%03d", idx),
			Layer:               "lint",
			Category:            "enforcer-escalation",
			TargetOwner:         firstNonEmpty(e.Enforcer, "internal/rsi/enforcers.go"),
			Summary:             fmt.Sprintf("Escalate recurring prose rule %q (%s) to guard/lint/gate with regression fixture", e.RuleID, e.Title),
			EvidenceIDs:         ev,
			RecurrenceCampaigns: max(len(e.EvidenceEpisodes), recurringCampaigns),
		})
	}

	slices.SortStableFunc(actions, func(a, b RetroActionItem) int {
		if ra, rb := retroLayerRank(a.Layer), retroLayerRank(b.Layer); ra != rb {
			return ra - rb
		}
		return strings.Compare(a.ID, b.ID)
	})

	tier := "offline_counterfactual"
	if suite.Summary.ConfirmedCampaigns > 0 {
		tier = "verified_real_gpu"
	}
	scope := fmt.Sprintf("read-only ledger audit (%d campaigns, %d submissions", suite.Summary.TotalCampaigns, suite.Summary.TotalSubmissions)
	if strings.TrimSpace(archTag) != "" {
		scope += ", arch=" + strings.TrimSpace(archTag)
	}
	scope += "); unconfirmed/void records VaG-isolated from positive KB promotion"

	provSeen := make(map[string]bool)
	var provSources []string
	for _, c := range suite.Campaigns {
		for _, cand := range []string{filepath.Base(strings.TrimSpace(c.DBPath)), strings.TrimSpace(c.Confirm.ChampionID)} {
			if cand == "" || cand == "." || provSeen[cand] {
				continue
			}
			provSeen[cand] = true
			provSources = append(provSources, cand)
		}
	}
	slices.Sort(provSources)

	return RetroPacket{
		Schema:         "karsi-retro/v1",
		GeneratedAt:    nowUTC(),
		CampaignFilter: strings.TrimSpace(campaignFilter),
		EvidenceBoundary: RetroEvidenceBoundary{
			Tier:               tier,
			Scope:              scope,
			ConfirmedCampaigns: suite.Summary.ConfirmedCampaigns,
			TotalCampaigns:     suite.Summary.TotalCampaigns,
			VaGIsolatedCount:   vagIsolated,
			ProvenanceSources:  provSources,
		},
		MetricsSummary: suite.Summary,
		AdverseAndCost: RetroAdverseAndCost{
			AdverseBaseline:            "NOT_CONFIRMED campaigns fall back to 1.000x baseline; paired comparison against reference/torch.compile",
			WorstCaseOrFailureBoundary: worstBoundary,
			TotalGPUSeconds:            roundAudit(totalGPU),
			TotalBilledTokens:          roundAudit(totalTokens),
			ConfirmFallbackLossNats:    roundAudit(maxFallbackLoss),
		},
		LayeredActions:      actions,
		EnforcerEscalations: escIDs,
	}
}

// RenderRetroMarkdown renders a compact, RL01-RL07 compliant Markdown report from a RetroPacket.
func RenderRetroMarkdown(pkt RetroPacket) string {
	var sb strings.Builder
	eb := pkt.EvidenceBoundary
	ms := pkt.MetricsSummary
	ac := pkt.AdverseAndCost
	cell := func(s string) string {
		return strings.ReplaceAll(strings.ReplaceAll(strings.TrimSpace(s), "|", "\\|"), "\n", " ")
	}

	sb.WriteString("# 分层复盘沉淀报告\n\n")
	sb.WriteString("## 1. 证据边界声明\n\n")
	fmt.Fprintf(&sb, "- 边界层级：`%s`；范围：%s。\n", eb.Tier, eb.Scope)
	fmt.Fprintf(&sb, "- 已验证统计：共 `%d` 场战役（`%d` `CONFIRMED`、`%d` `NOT_CONFIRMED`），`%d` 次提交，VaG 隔离 `%d` 项。\n",
		ms.TotalCampaigns, ms.ConfirmedCampaigns, ms.NotConfirmedCampaigns, ms.TotalSubmissions, eb.VaGIsolatedCount)
	if len(eb.ProvenanceSources) > 0 {
		fmt.Fprintf(&sb, "- 溯源锚点：`%s`。\n", strings.Join(eb.ProvenanceSources, "`, `"))
	}
	sb.WriteString("\n")

	sb.WriteString("## 2. 同口径收益、不利基线与代价指标\n\n")
	fmt.Fprintf(&sb, "- 不利基线：%s。\n", ac.AdverseBaseline)
	fmt.Fprintf(&sb, "- 最差/失灵边界：%s（回退对数损失 `%.3f` nats）。\n", ac.WorstCaseOrFailureBoundary, ac.ConfirmFallbackLossNats)
	fmt.Fprintf(&sb, "- 代价指标：累计 GPU 耗时 `%.1f s`，累计计费等价 Token `%.0f`。\n", ac.TotalGPUSeconds, ac.TotalBilledTokens)
	if pkt.DefectClassHealth != nil {
		dch := pkt.DefectClassHealth
		fmt.Fprintf(&sb, "- 工程缺陷类健康度：%d/%d 类已自动化（`manual`=%d），最新审查 `%s` 复发占比 `%.1f%%`，检查后逃逸 `%d` 项，基线债务 `%d` 条。\n",
			dch.AutomatedClasses, dch.TotalClasses, dch.ManualClasses, dch.LatestReviewID, dch.LatestRepeatSharePct, dch.PostCheckEscapes, dch.BaselineCount)
	}
	sb.WriteString("\n## 3. 五层沉淀路由清单 (`guard > lint > gate > kb > prose`)\n\n")
	if len(pkt.LayeredActions) == 0 {
		sb.WriteString("未检出需要升级沉淀的异常或复发摩擦。\n")
		return sb.String()
	}
	sb.WriteString("| Layer | Owner | Category | Summary | Evidence | Campaigns |\n")
	sb.WriteString("|---|---|---|---|---|---:|\n")
	for _, a := range pkt.LayeredActions {
		sum := a.Summary
		if a.WhyNotHigherLayer != "" {
			sum += " (why_not_higher: " + a.WhyNotHigherLayer + ")"
		}
		fmt.Fprintf(&sb, "| `%s` | `%s` | `%s` | %s | `%s` | %d |\n",
			a.Layer, cell(a.TargetOwner), cell(a.Category), cell(sum), cell(strings.Join(a.EvidenceIDs, ", ")), a.RecurrenceCampaigns)
	}
	return sb.String()
}

// RunRetroPipeline runs read-only audit -> VaG isolation -> 5-layer stratification -> optional KB distill -> self-lint.
func RunRetroPipeline(ctx context.Context, cfg RetroPipelineConfig) (RetroPacket, string, error) {
	if len(cfg.DBPaths) == 0 {
		return RetroPacket{}, "", fmt.Errorf("retro pipeline requires at least one DB path")
	}
	suite, err := AuditLedgerPaths(ctx, cfg.DBPaths, cfg.CampaignID)
	if err != nil {
		return RetroPacket{}, "", err
	}
	var escalations []rsi.EnforcerEntry
	if strings.TrimSpace(cfg.EnforcerRegistry) != "" {
		reg, rerr := rsi.OpenEnforcerRegistry(cfg.EnforcerRegistry)
		if rerr != nil {
			return RetroPacket{}, "", rerr
		}
		if rsi.SyncDefaultEnforcers(reg) {
			if serr := reg.Save(); serr != nil {
				return RetroPacket{}, "", serr
			}
		}
		escalations = reg.FindEscalationCandidates(recurringCampaigns)
	}
	pkt := buildRetroPacketFromSuite(suite, cfg.CampaignID, cfg.ArchTag, escalations)
	if cwd, cerr := os.Getwd(); cerr == nil {
		if dch, derr := rsi.LoadDefectClassSummary(cwd); derr == nil {
			pkt.DefectClassHealth = dch
		}
	}

	// Optional VaG-guarded deterministic KB card emission from CONFIRMED campaigns only.
	if strings.TrimSpace(cfg.EmitKBCardsDir) != "" {
		paths, perr := DiscoverLedgerDBPaths(cfg.DBPaths)
		if perr != nil {
			return pkt, "", perr
		}
		confirmedByDB := make(map[string][]string)
		for _, c := range suite.Campaigns {
			if c.Confirm.Status == "CONFIRMED" {
				if cfg.CampaignID != "" && c.CampaignID != cfg.CampaignID {
					continue
				}
				confirmedByDB[filepath.Clean(c.DBPath)] = append(confirmedByDB[filepath.Clean(c.DBPath)], c.CampaignID)
			}
		}
		cleanupWrittenCards := func() {
			for _, cardPath := range pkt.DistilledCards {
				_ = os.Remove(cardPath)
			}
			pkt.DistilledCards = nil
		}
		var validateCard func(string, []byte) error
		if cfg.Verifier != nil {
			validateCard = func(cardPath string, raw []byte) error {
				lrep, lerr := cfg.Verifier.LintKB(string(raw), verify.KbLintConfig{})
				if lerr != nil {
					return lerr
				}
				if !lrep.Passed {
					return fmt.Errorf("distilled KB card %s failed lint kb: %+v", cardPath, lrep.Diagnostics)
				}
				return nil
			}
		}
		for _, p := range paths {
			cids := confirmedByDB[filepath.Clean(p)]
			if len(cids) == 0 {
				continue
			}
			db, oerr := store.OpenReadOnly(p)
			if oerr != nil {
				cleanupWrittenCards()
				return pkt, "", oerr
			}
			for _, cid := range cids {
				rep, derr := DistillCampaign(ctx, db, DistillConfig{
					CampaignID:       cid,
					Hardware:         HardwareContext{Arch: strings.TrimSpace(cfg.ArchTag)},
					Limits:           rsi.HardwareLimits{RequireBoundary: true},
					OutDir:           cfg.EmitKBCardsDir,
					ReadOnly:         true,
					ValidateCardJSON: validateCard,
				}, nil)
				if derr != nil {
					_ = db.Close()
					cleanupWrittenCards()
					return pkt, "", fmt.Errorf("distill confirmed campaign %s in %s: %w", cid, p, derr)
				}
				pkt.DistilledCards = append(pkt.DistilledCards, rep.WrittenFiles...)
			}
			_ = db.Close()
		}
		if cfg.Verifier != nil {
			for _, cardPath := range pkt.DistilledCards {
				raw, rerr := os.ReadFile(cardPath)
				if rerr != nil {
					cleanupWrittenCards()
					return pkt, "", rerr
				}
				lrep, lerr := cfg.Verifier.LintKB(string(raw), verify.KbLintConfig{})
				if lerr != nil {
					cleanupWrittenCards()
					return pkt, "", lerr
				}
				if !lrep.Passed {
					cleanupWrittenCards()
					return pkt, "", fmt.Errorf("distilled KB card %s failed lint kb: %+v", cardPath, lrep.Diagnostics)
				}
			}
		}
	}

	md := RenderRetroMarkdown(pkt)
	if cfg.Verifier != nil {
		jsonBytes, err := json.MarshalIndent(pkt, "", "  ")
		if err != nil {
			return pkt, md, err
		}
		jsonRep, err := cfg.Verifier.LintRetro(string(jsonBytes), verify.RetroLintConfig{RequireStrictLayers: cfg.Strict})
		if err != nil {
			return pkt, md, err
		}
		mdRep, err := cfg.Verifier.LintRetro(md, verify.RetroLintConfig{RequireStrictLayers: cfg.Strict})
		if err != nil {
			return pkt, md, err
		}
		combined := verify.LintReport{
			Domain:       "retro",
			Passed:       jsonRep.Passed && mdRep.Passed,
			ErrorCount:   jsonRep.ErrorCount + mdRep.ErrorCount,
			WarningCount: jsonRep.WarningCount + mdRep.WarningCount,
			Diagnostics:  append(slices.Clone(jsonRep.Diagnostics), mdRep.Diagnostics...),
		}
		pkt.LintReport = &combined
		if cfg.Strict && (!jsonRep.Passed || !mdRep.Passed) {
			return pkt, md, fmt.Errorf("retro self-lint failed (json_errors=%d %v, md_errors=%d %v)", jsonRep.ErrorCount, jsonRep.Diagnostics, mdRep.ErrorCount, mdRep.Diagnostics)
		}
	}

	if strings.TrimSpace(cfg.OutDir) != "" {
		if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
			return pkt, md, err
		}
		jb, err := json.MarshalIndent(pkt, "", "  ")
		if err != nil {
			return pkt, md, err
		}
		if err := proc.WriteFileAtomic(filepath.Join(cfg.OutDir, "retro-packet.json"), append(jb, '\n'), 0o644); err != nil {
			return pkt, md, err
		}
		if err := proc.WriteFileAtomic(filepath.Join(cfg.OutDir, "retro-report.md"), []byte(md), 0o644); err != nil {
			return pkt, md, err
		}
	}
	return pkt, md, nil
}
