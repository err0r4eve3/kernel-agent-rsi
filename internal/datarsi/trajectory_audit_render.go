package datarsi

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// DiscoverLedgerDBPaths expands comma-separated file or directory inputs into sorted SQLite .db paths.
func DiscoverLedgerDBPaths(inputs []string) ([]string, error) {
	seen := make(map[string]bool)
	var out []string
	for _, raw := range inputs {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		info, err := os.Stat(p)
		if err != nil {
			return nil, fmt.Errorf("stat %q: %w", p, err)
		}
		if !info.IsDir() {
			clean := filepath.Clean(p)
			if !seen[clean] {
				seen[clean] = true
				out = append(out, clean)
			}
			continue
		}
		err = filepath.WalkDir(p, func(walkPath string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				return nil
			}
			ext := strings.ToLower(filepath.Ext(d.Name()))
			if ext == ".db" || ext == ".sqlite" || ext == ".sqlite3" {
				clean := filepath.Clean(walkPath)
				if !seen[clean] {
					seen[clean] = true
					out = append(out, clean)
				}
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	slices.Sort(out)
	if len(out) == 0 {
		return nil, fmt.Errorf("no SQLite ledger files found in %v", inputs)
	}
	return out, nil
}

// AuditLedgerPaths opens one or more SQLite ledgers strictly read-only and compiles a TrajectoryAuditSuite.
func AuditLedgerPaths(ctx context.Context, dbPaths []string, campaignFilter string) (TrajectoryAuditSuite, error) {
	paths, err := DiscoverLedgerDBPaths(dbPaths)
	if err != nil {
		return TrajectoryAuditSuite{}, err
	}
	suite := TrajectoryAuditSuite{
		Schema:    "karsi-trajectory-audit/v1",
		Generated: nowUTC(),
	}
	groups := make(frictionGroups)
	for _, p := range paths {
		db, err := store.OpenReadOnly(p)
		if err != nil {
			return suite, err
		}
		audits, err := AuditCampaignTrajectories(ctx, db, p, campaignFilter)
		if err == nil {
			subIndex := make(map[string]store.Submission)
			if allCIDs, cerr := db.ListCampaignIDs(ctx); cerr == nil {
				for _, cid := range allCIDs {
					if subs, serr := db.ListSubmissions(ctx, cid, ""); serr == nil {
						for _, s := range subs {
							subIndex[s.ID] = s
						}
					}
				}
			}
			var rows []store.Friction
			rows, err = db.ListFrictions(ctx, campaignFilter)
			groups.add(p, rows, subIndex)
		}
		_ = db.Close()
		if err != nil {
			return suite, fmt.Errorf("audit %s: %w", p, err)
		}
		suite.Campaigns = append(suite.Campaigns, audits...)
	}
	suite.Frictions = groups.sorted()
	suite.InjectedAttribution = aggregateSuiteInjectedAttribution(suite.Campaigns)
	suite.Summary = summarizeTrajectorySuite(suite.Campaigns)
	var curves []ArmBudgetCurve
	seenArm := map[string]bool{}
	for _, c := range suite.Campaigns {
		if len(c.BudgetCurve) == 0 {
			continue
		}
		label := c.CampaignID
		if seenArm[label] {
			label = filepath.Base(filepath.Dir(c.DBPath)) + "/" + c.CampaignID
		}
		seenArm[label] = true
		curves = append(curves, ArmBudgetCurve{Arm: label, Points: c.BudgetCurve})
	}
	if len(curves) > 0 {
		mb := CompareDualBudgetArms(curves, 0, 0)
		suite.MultiBudget = &mb
	}
	for _, g := range suite.Frictions {
		if g.Open {
			suite.Summary.OpenFrictions++
		}
		if g.Escalation != nil {
			suite.Summary.RecurringFrictions++
			suite.Summary.TotalRecommendedActions++
		}
	}
	return suite, nil
}

func summarizeTrajectorySuite(camps []CampaignTrajectoryAudit) TrajectorySuiteSummary {
	var sum TrajectorySuiteSummary
	sum.TotalCampaigns = len(camps)
	for _, c := range camps {
		sum.TotalSubmissions += c.Funnel.TotalSubmissions
		switch c.Confirm.Status {
		case "CONFIRMED":
			sum.ConfirmedCampaigns++
		case "NOT_CONFIRMED":
			sum.NotConfirmedCampaigns++
		}
		for _, sig := range c.T0Signals {
			if sig.SuspectFalsePositive {
				sum.T0SuspectFalsePositives++
			}
		}
		sum.QuickToScoreGateGaps += len(c.GateGaps)
		if c.Funnel.AgentStallAlert {
			sum.AgentStallAlerts++
		}
		if c.Shapes.SynthesisHeadroomPct >= synthesisHeadroomMinPct {
			sum.SynthesisReadyCampaigns++
		}
		sum.TotalImprovements += c.Ancestry.ImprovingSubmissions
		sum.OlderArchiveImprovements += c.Ancestry.OlderArchiveParents
		sum.TotalRecommendedActions += len(c.Actions)
		if wb := c.WhiteBox; wb != nil {
			sum.BreakthroughSteps += len(wb.BreakthroughStepIDs)
			sum.SpillCollapseSteps += len(wb.SpillCollapseStepIDs)
			if wb.DeadlineVoidWinnerID != "" {
				sum.DeadlineVoidScoreLosses++
			}
			for _, st := range wb.Steps {
				if st.CausalRole == "kb_guided_breakthrough" {
					sum.KBGuidedGainSteps++
				}
			}
		}
	}
	return sum
}

// RenderTrajectoryAuditMarkdown formats a TrajectoryAuditSuite into compact, self-explanatory Markdown tables.
func RenderTrajectoryAuditMarkdown(suite TrajectoryAuditSuite) string {
	var sb strings.Builder
	s := suite.Summary
	sb.WriteString("# Trajectory RSI Audit\n\n")
	sb.WriteString(fmt.Sprintf("- Campaigns: `%d` (`%d` CONFIRMED, `%d` NOT_CONFIRMED), Submissions: `%d`\n",
		s.TotalCampaigns, s.ConfirmedCampaigns, s.NotConfirmedCampaigns, s.TotalSubmissions))
	sb.WriteString(fmt.Sprintf("- Signals: T0 suspect false positives `%d`, quick->score gate gaps `%d`, agent stall alerts `%d`, synthesis headroom campaigns `%d`, actions `%d`\n",
		s.T0SuspectFalsePositives, s.QuickToScoreGateGaps, s.AgentStallAlerts, s.SynthesisReadyCampaigns, s.TotalRecommendedActions))
	sb.WriteString(fmt.Sprintf("- Ancestry: improvements `%d`, older-archive-parent gains `%d`\n\n",
		s.TotalImprovements, s.OlderArchiveImprovements))

	sb.WriteString("## 1. Campaign Funnel & Confirmation Overview\n\n")
	sb.WriteString("| Campaign | Subs (Q/S/C) | GPU s / Span s (GPU / Slot) | Max Score s | Max Idle Gap s | Champ -> Oracle Geomean (nats) | B0<0.97x Stop (Saved/Killed) | Confirm (Loss nats) |\n")
	sb.WriteString("|---|---:|---:|---:|---:|---:|---:|---|\n")
	for _, c := range suite.Campaigns {
		f := c.Funnel
		sh := c.Shapes
		sb.WriteString(fmt.Sprintf("| `%s` | %d (%d/%d/%d) | %.1f / %.1f (%.1f%% / %.1f%%) | %.1f | %.1f | %.3fx -> %.3fx (+%.2f%% / %.3f) | %.1f%% / %d | `%s` (%.3f) |\n",
			c.CampaignID,
			f.TotalSubmissions, f.QuickCount, f.ScoreCount, f.ConfirmCount,
			f.TotalGPUSeconds, f.CampaignSpanSeconds, f.GPUUtilizationPct, f.EvalSlotOccupancyPct,
			f.MaxScoreWallSec, f.MaxAgentIdleGapSec,
			sh.ChampionGeomeanSpeedup, sh.OracleSynthesizedSpeedup, sh.SynthesisHeadroomPct, sh.SynthesisHeadroomNats,
			f.CounterfactualB0StopSavedPct, f.CounterfactualB0StopKilledGain,
			c.Confirm.Status, c.Confirm.ConfirmFallbackLossNats))
	}

	if mb := suite.MultiBudget; mb != nil && len(mb.ScoreAtCandidates) > 0 {
		sb.WriteString("\n## 1b. Multi-Budget Curve Comparison (Candidate / Token / GPU-s)\n\n")
		sb.WriteString(fmt.Sprintf("- Matched budgets: `K=%d` candidates, `B=%.1f` billed-eq tokens, `T=%.1fs` GPU time\n",
			mb.CommonCandidateCap, mb.TokenBudget, mb.GPUBudgetSeconds))
		sb.WriteString(fmt.Sprintf("- Ranking flips: cand vs tok `%d/%d` (leader flipped: `%v`), cand vs gpu `%d/%d`\n\n",
			mb.FlippedPairs, mb.TotalPairs, mb.LeaderFlipped, mb.CandVsGPUFlippedPairs, mb.TotalPairs))
	}

	sb.WriteString("\n## 2. Prioritized Framework RSI Actions (`guard > lint > gate > prose`)\n\n")
	actionCount := 0
	for _, c := range suite.Campaigns {
		for _, a := range c.Actions {
			if actionCount == 0 {
				sb.WriteString("| Campaign | Layer | Owner | Category | Summary | Evidence |\n")
				sb.WriteString("|---|---|---|---|---|---|\n")
			}
			actionCount++
			sb.WriteString(fmt.Sprintf("| `%s` | `%s` | `%s` | `%s` | %s | `%s` |\n",
				c.CampaignID, a.Layer, a.TargetOwner, a.Category,
				strings.ReplaceAll(a.Summary, "|", "\\|"),
				strings.Join(a.EvidenceIDs, ", ")))
		}
	}
	if actionCount == 0 {
		sb.WriteString("No framework-level anomalies detected.\n")
	}
	renderFrictions(&sb, suite.Frictions)
	renderWhiteBoxMarkdown(&sb, suite)
	return sb.String()
}
