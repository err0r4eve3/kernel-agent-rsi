package search

import (
	"context"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// longHorizonEngine wires the existing L1 evo population/behavior grid/PUCT and
// L0 SQLite SlowFastPair/ExperienceEdge/Playbook primitives into long-horizon RunOptimize loops.
type longHorizonEngine struct {
	pop             *evo.Population
	grid            *evo.BehaviorGrid
	puct            evo.EntropicPUCTPolicy
	storeDB         *store.DB
	campaignID      string
	archTag         string
	lastResets      int
	inPlateauActive bool
	activeHint      string
}

func newLongHorizonEngine(ctx context.Context, db *store.DB, campaignID, archTag string, numIslands int) *longHorizonEngine {
	if numIslands < 2 {
		numIslands = 2
	}
	pop := evo.NewPopulation(evo.PopulationConfig{
		NumIslands:          numIslands,
		ResetInterval:       12,
		CascadePlateauTurns: 4,
		MaxPopulationAge:    40,
		BeamWidth:           3,
	})
	if db != nil && campaignID != "" {
		_ = pop.LoadFromStore(ctx, db, campaignID)
	}
	return &longHorizonEngine{
		pop:        pop,
		grid:       evo.NewBehaviorGrid(),
		puct:       evo.EntropicPUCTPolicy{Beta: 2.0, CPUCT: 1.2},
		storeDB:    db,
		campaignID: campaignID,
		archTag:    archTag,
		lastResets: pop.ResetsCount(),
	}
}

// WarmStartBandit seeds Bandit family priors from historical L2 episodes and cross-campaign
// SQLite experience_edges (capped at 4 pseudo-attempts per family so live feedback dominates).
func WarmStartBandit(ctx context.Context, bandit *Bandit, mem *memory.Store, db *store.DB) int {
	if bandit == nil {
		return 0
	}
	type agg struct {
		cnt   int
		gains int
		sum   float64
	}
	byFam := map[string]*agg{}
	add := func(fam string, reward float64, gained bool) {
		fam = strings.TrimSpace(fam)
		if fam == "" || fam == "baseline" || fam == "unspecified" || fam == "noop" {
			return
		}
		a := byFam[fam]
		if a == nil {
			a = &agg{}
			byFam[fam] = a
		}
		a.cnt++
		a.sum += reward
		if gained {
			a.gains++
		}
	}

	if mem != nil {
		if eps, err := mem.ListEpisodes(); err == nil {
			for _, ep := range eps {
				v := strings.ToUpper(strings.TrimSpace(ep.Verdict))
				switch {
				case strings.Contains(v, "GAIN"):
					add(ep.Family, 5.0, true)
				case strings.Contains(v, "REGRESSION") || strings.Contains(v, "INCORRECT") || strings.Contains(v, "COMPILE"):
					add(ep.Family, -2.0, false)
				}
			}
		}
	}
	if db != nil {
		if edges, err := db.QueryExperienceEdges(ctx, "", "", "", 64); err == nil {
			for _, e := range edges {
				switch e.Outcome {
				case "gain":
					add(e.Strategy, 6.0+e.SOLDelta*10.0, true)
				case "loss", "fail":
					add(e.Strategy, -2.0, false)
				}
			}
		}
	}

	loaded := 0
	for fam, a := range byFam {
		if a.cnt == 0 {
			continue
		}
		if _, exists := bandit.Stats[fam]; exists && bandit.Stats[fam].Attempts > 0 {
			continue
		}
		pseudo := a.cnt
		if pseudo > 4 {
			pseudo = 4
		}
		mean := a.sum / float64(a.cnt)
		bandit.Stats[fam] = &FamilyStats{
			Attempts:    pseudo,
			Gains:       (a.gains * pseudo) / a.cnt,
			TotalReward: mean * float64(pseudo),
		}
		bandit.Steps += pseudo
		loaded++
	}
	return loaded
}

func (lh *longHorizonEngine) Observe(
	ctx context.Context,
	cand Candidate,
	parentSrc, candSrc, failClass string,
	diag *verify.CompilerDiagReport,
	sum *OptimizeSummary,
) {
	if lh == nil {
		return
	}
	node := evo.Node{
		ID:           cand.ID,
		ParentID:     cand.ParentID,
		Island:       cand.Island,
		Family:       cand.Family,
		Strategy:     cand.Family,
		Code:         candSrc,
		CodeLen:      len(candSrc),
		CaseSpeedups: cand.CaseLatenciesUs,
		Objective:    cand.SpeedupPct,
		Valid:        cand.Valid,
	}
	accepted, _ := lh.pop.Record(node)
	if accepted {
		regs := 0
		smem := 0
		if diag != nil {
			if diag.MaxRegistersPerThread != nil {
				regs = int(*diag.MaxRegistersPerThread)
			}
			for _, gr := range diag.GenericResources {
				if int(gr.SmemBytes) > smem {
					smem = int(gr.SmemBytes)
				}
			}
		}
		coords := evo.BucketizeBehavior(regs, smem, cand.Family)
		nCopy := node
		lh.grid.Insert(&nCopy, coords)
	}
	if lh.pop.ResetsCount() > lh.lastResets {
		lh.lastResets = lh.pop.ResetsCount()
		sum.Telemetry.PlateauEscapes++
	}

	if lh.storeDB != nil && lh.campaignID != "" {
		if cand.Valid && cand.SpeedupPct > 0 {
			diffHunk := memory.UnifiedDiff(cand.ParentID, cand.ID, parentSrc, candSrc)
			if len(diffHunk) > 1000 {
				diffHunk = diffHunk[:1000] + "\n...[truncated]"
			}
			if _, err := lh.storeDB.SaveSlowFastPair(ctx, store.SlowFastPair{
				CampaignID:    lh.campaignID,
				BottleneckTag: cand.Family,
				ArchTag:       lh.archTag,
				DiffHunk:      diffHunk,
				SOLDelta:      cand.SpeedupPct / 100.0,
				SpeedupPct:    cand.SpeedupPct,
				Verified:      true,
			}); err == nil {
				sum.Telemetry.SlowFastPairsSaved++
			}
			_, _ = lh.storeDB.AddExperienceEdge(ctx, store.ExperienceEdge{
				CampaignID:     lh.campaignID,
				BottleneckTag:  cand.Family,
				Strategy:       cand.Family,
				Outcome:        "gain",
				SOLDelta:       cand.SpeedupPct / 100.0,
				EvidenceNodeID: cand.ID,
			})
			bullet := "Verified gain via " + cand.Family + " (node " + cand.ID + ")"
			if err := lh.storeDB.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
				Action:  "add",
				Scope:   "global",
				Section: cand.Family,
				Content: bullet,
			}}); err == nil {
				sum.Telemetry.PlaybookBulletsApplied++
			}
		} else if !cand.Valid || cand.SpeedupPct < 0 {
			outcome := "loss"
			if !cand.Valid {
				outcome = "fail"
			}
			_, _ = lh.storeDB.AddExperienceEdge(ctx, store.ExperienceEdge{
				CampaignID:     lh.campaignID,
				BottleneckTag:  cand.Family,
				Strategy:       cand.Family,
				Outcome:        outcome,
				FailClass:      failClass,
				SOLDelta:       cand.SpeedupPct / 100.0,
				EvidenceNodeID: cand.ID,
			})
		}
	}

	if lh.pop.CascadeTier() == "strong" {
		if !lh.inPlateauActive {
			lh.inPlateauActive = true
			sum.Telemetry.PlateauEscapes++
		}
		if lh.storeDB != nil {
			if ctxRes, err := lh.storeDB.AssembleActiveContext(ctx, store.ActiveContextRequest{
				CampaignID:    lh.campaignID,
				BottleneckTag: cand.Family,
				ArchTag:       lh.archTag,
				Scope:         "global",
				MaxBytes:      480,
				MaxPairs:      1,
				MaxPitfalls:   2,
				MaxBullets:    3,
			}); err == nil && strings.TrimSpace(ctxRes.Rendered) != "" {
				lh.activeHint = ctxRes.Rendered
			}
		}
	} else {
		lh.inPlateauActive = false
		lh.activeHint = ""
	}
}

func (lh *longHorizonEngine) SelectEscapeParent(arch *Archive) *Candidate {
	if lh == nil || arch == nil || lh.pop.CascadeTier() != "strong" {
		return nil
	}
	elites := lh.grid.Elites()
	if len(elites) > 0 {
		if picked := lh.puct.SelectParent(elites, nil); picked != nil {
			if c, ok := arch.byID[picked.ID]; ok && c != nil && c.Valid {
				return c
			}
		}
	}
	if b := lh.pop.Best(); b != nil {
		if c, ok := arch.byID[b.ID]; ok && c != nil && c.Valid {
			return c
		}
	}
	return nil
}

func (lh *longHorizonEngine) ActiveHint() string {
	if lh == nil {
		return ""
	}
	return lh.activeHint
}
