package search

import (
	"context"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// longHorizonEngine wires the existing L1 evo population/behavior grid/PUCT and
// L0 SQLite SlowFastPair/ExperienceEdge/Playbook primitives into long-horizon RunOptimize loops.
type longHorizonEngine struct {
	pop                   *evo.Population
	grid                  *evo.BehaviorGrid
	puct                  evo.EntropicPUCTPolicy
	ensemble              *evo.EnsembleBandit
	lastEscapeArm         string
	storeDB               *store.DB
	campaignID            string
	archTag               string
	waveWidth             int
	lastResets            int
	inPlateauActive       bool
	activeHint            string
	lastRecalledPairIDs   []int64
	lastRecalledBulletIDs []string
	baselineUs            map[int]float64 // shared with optimizeRun, guarded by its mu
	deferGains            bool            // gains are stored by storeGain after the champion re-test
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
	lh := &longHorizonEngine{
		pop:        pop,
		grid:       evo.NewBehaviorGrid(),
		puct:       evo.EntropicPUCTPolicy{Beta: 2.0, CPUCT: 1.2},
		ensemble:   evo.NewEnsembleBandit([]string{"entropic_puct", "deep_sweep", "bandit_explore"}, 1.414),
		storeDB:    db,
		campaignID: campaignID,
		archTag:    archTag,
		lastResets: pop.ResetsCount(),
	}
	if db != nil {
		lh.activeHint = lh.RecallForMode(ctx, "", "q2")
	}
	return lh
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
			for _, ep := range memory.EffectiveEpisodes(eps) {
				v := strings.ToUpper(strings.TrimSpace(ep.StepVerdict()))
				switch {
				case strings.Contains(v, "GAIN"):
					add(ep.Family, 5.0, true)
				case strings.Contains(v, "REGRESSION") || strings.Contains(v, "INCORRECT") || (strings.Contains(v, "COMPILE") && v != "COMPILE_ONLY_OK"):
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

// undecided reports whether the candidate was measured without a result. Like an open cell of the
// coverage index, that is neither a success nor a failure of its family or of the recalled advice.
func undecided(c Candidate) bool {
	if c.Valid {
		return false
	}
	switch c.Verdict {
	case "INCONCLUSIVE", "NOISY", "CHECK_MEASUREMENT", "CONTROL_ONLY":
		return true
	}
	return false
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
		CaseSpeedups: caseSpeedups(cand, lh.baselineUs),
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

	open := undecided(cand)
	if open {
		lh.lastEscapeArm, lh.lastRecalledPairIDs, lh.lastRecalledBulletIDs = "", nil, nil
	}
	if lh.lastEscapeArm != "" && lh.ensemble != nil {
		reward := cand.SpeedupPct
		if cand.ParentID != "" && cand.ParentID != "root" {
			reward = cand.ParentDeltaPct
		}
		if !cand.Valid {
			reward = -1.0
		}
		lh.ensemble.Record(lh.lastEscapeArm, reward)
		lh.lastEscapeArm = ""
	}
	if lh.storeDB != nil && lh.campaignID != "" && !open {
		// 1. Feed back retrieval outcome for previously recalled pairs (Q1/Q2 update + 3-fail deactivation).
		if len(lh.lastRecalledPairIDs) > 0 {
			compiledOK := failClass != "compile"
			gained := cand.Valid && cand.SpeedupPct > 0
			for _, pid := range lh.lastRecalledPairIDs {
				_ = lh.storeDB.RecordPairRetrievalOutcome(ctx, pid, compiledOK, gained)
			}
			lh.lastRecalledPairIDs = nil
		}

		// 1b. Feed back retrieval outcome for previously recalled ACE playbook bullets and prune harmful entries.
		// When explicit white-box attribution (agent mode or explicit evidence_refs) is active, only cited bullets
		// are credited or blamed in appendAttribution so unrelated explorations never wipe out valid bullets.
		if len(lh.lastRecalledBulletIDs) > 0 && !cand.HasExplicitRefs && (sum == nil || sum.Telemetry.OrchestratorMode != "agent") {
			action := ""
			if cand.Valid && cand.SpeedupPct > 0 {
				action = "bump_helpful"
			} else if !cand.Valid || cand.SpeedupPct < -2.0 {
				action = "bump_harmful"
			}
			if action != "" {
				deltas := make([]store.PlaybookDelta, 0, len(lh.lastRecalledBulletIDs))
				for _, bid := range lh.lastRecalledBulletIDs {
					deltas = append(deltas, store.PlaybookDelta{Action: action, ID: bid})
				}
				_ = lh.storeDB.ApplyPlaybookDeltas(ctx, deltas)
				_, _ = lh.storeDB.PrunePlaybook(ctx, lh.campaignID, 24, 2)
				_, _ = lh.storeDB.PrunePlaybook(ctx, "global", 24, 2)
			}
		}
		lh.lastRecalledBulletIDs = nil

		// 2. A gain becomes experience now, or after the champion re-test when that is on.
		marginalPct := cand.SpeedupPct
		if cand.ParentID != "" && cand.ParentID != "root" {
			marginalPct = cand.ParentDeltaPct
		}
		if cand.Valid && marginalPct > 0 {
			if !lh.deferGains {
				step := cand
				step.SpeedupPct = marginalPct
				lh.storeGain(ctx, step, parentSrc, candSrc, sum)
			}
		} else if !cand.Valid || marginalPct < 0 {
			outcome := "loss"
			if !cand.Valid && cand.Verdict != "REGRESSION_VS_PARENT" {
				outcome = "fail"
			}
			_, _ = lh.storeDB.AddExperienceEdge(ctx, store.ExperienceEdge{
				CampaignID:     lh.campaignID,
				BottleneckTag:  cand.Family,
				Strategy:       cand.Family,
				Outcome:        outcome,
				FailClass:      failClass,
				SOLDelta:       marginalPct / 100.0,
				EvidenceNodeID: cand.ID,
			})
			isHardFault := failClass == "compile" || failClass == "sanitizer" || failClass == "t0_lint"
			isClearReg := cand.SpeedupPct <= -8.0
			if isHardFault || isClearReg {
				archLabel := lh.archTag
				if archLabel == "" {
					archLabel = "unknown-arch"
				}
				tag := failClass
				if tag == "" {
					tag = cand.Verdict
				}
				anti := "Avoid [" + archLabel + "] " + cand.Family + " (" + tag + ", node " + cand.ID + ")"
				if err := lh.storeDB.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
					Action:  "add",
					Scope:   lh.campaignID,
					Section: "anti-strategy",
					Content: anti,
				}}); err == nil {
					sum.Telemetry.PlaybookBulletsApplied++
				}
			}
		}
	}

	if lh.pop.CascadeTier() == "strong" {
		if !lh.inPlateauActive {
			lh.inPlateauActive = true
			sum.Telemetry.PlateauEscapes++
		}
		mode := "q2"
		if failClass != "" {
			mode = "q1"
		}
		if hint := lh.RecallForMode(ctx, cand.Family, mode); hint != "" {
			lh.activeHint = hint
		}
	} else {
		lh.inPlateauActive = false
		if lh.storeDB != nil {
			if hint := lh.RecallForMode(ctx, cand.Family, "q2"); hint != "" {
				lh.activeHint = hint
			}
		} else {
			lh.activeHint = ""
		}
	}
}

// storeGain writes a verified gain, with SpeedupPct relative to the parent, to the slow-fast pairs (after the anti-poisoning admission check),
// the experience edges, and the playbook.
func (lh *longHorizonEngine) storeGain(ctx context.Context, cand Candidate, parentSrc, candSrc string, sum *OptimizeSummary) {
	if lh == nil || lh.storeDB == nil || lh.campaignID == "" {
		return
	}
	diffHunk := memory.UnifiedDiff(cand.ParentID, cand.ID, parentSrc, candSrc)
	if len(diffHunk) > 1000 {
		diffHunk = diffHunk[:1000] + "\n...[truncated]"
	}
	monotone := true
	for _, v := range cand.CaseVerdicts {
		uv := strings.ToUpper(strings.TrimSpace(v))
		if uv == "REGRESSION" || uv == "INCORRECT" {
			monotone = false
			break
		}
	}
	if _, admitted, _, err := lh.storeDB.AdmitSlowFastPair(ctx, store.SlowFastPair{
		CampaignID:        lh.campaignID,
		BottleneckTag:     cand.Family,
		ArchTag:           lh.archTag,
		WaveWidth:         lh.waveWidth,
		DiffHunk:          diffHunk,
		SOLDelta:          cand.SpeedupPct / 100.0,
		SpeedupPct:        cand.SpeedupPct,
		Verified:          true,
		MonotoneAllShapes: monotone,
		AnomalyAudit:      cand.AnomalyAudit,
		LibEffPct:         cand.LibEffPct,
		RooflineRho:       cand.RooflineRho,
	}); err == nil && admitted {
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
	archLabel := lh.archTag
	if archLabel == "" {
		archLabel = "unknown-arch"
	}
	bullet := "Verified gain [" + archLabel + "] via " + cand.Family + " (" + cand.ID + ")"
	if err := lh.storeDB.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
		Action:  "add",
		Scope:   "global",
		Section: cand.Family,
		Content: bullet,
	}}); err == nil {
		sum.Telemetry.PlaybookBulletsApplied++
	}
}

// caseSpeedups converts latencies to speedup ratios (baseline / candidate, higher is better). A case
// without a measured baseline uses the candidate's overall gain.
func caseSpeedups(cand Candidate, baselineUs map[int]float64) map[int]float64 {
	if len(cand.CaseLatenciesUs) == 0 {
		return nil
	}
	overall := 1.0
	if cand.SpeedupPct < 100 {
		overall = 100 / (100 - cand.SpeedupPct)
	}
	out := make(map[int]float64, len(cand.CaseLatenciesUs))
	for cid, lat := range cand.CaseLatenciesUs {
		if lat <= 0 {
			continue
		}
		if base := baselineUs[cid]; base > 0 {
			out[cid] = base / lat
		} else {
			out[cid] = overall
		}
	}
	return out
}

// RecallForMode fetches hardware/wave-width gated context ranked by Q1 (feasibility/fix)
// or Q2 (latency gain) and tracks recalled pair IDs for outcome feedback decay.
func (lh *longHorizonEngine) RecallForMode(ctx context.Context, bottleneck, mode string) string {
	if lh == nil || lh.storeDB == nil {
		return ""
	}
	if mode == "" {
		mode = "q2"
	}
	ctxRes, err := lh.storeDB.AssembleActiveContext(ctx, store.ActiveContextRequest{
		CampaignID:         lh.campaignID,
		BottleneckTag:      bottleneck,
		ArchTag:            lh.archTag,
		WaveWidth:          lh.waveWidth,
		RetrievalMode:      mode,
		StrictHardwareVeto: lh.archTag != "" || lh.waveWidth > 0,
		Scope:              "global",
		MaxBytes:           2400,
		MaxPairs:           3,
		MaxPitfalls:        4,
		MaxBullets:         5,
	})
	if err != nil {
		return ""
	}
	if strings.TrimSpace(ctxRes.Rendered) == "" && lh.campaignID != "" && lh.archTag != "" {
		if crossRes, cerr := lh.storeDB.AssembleActiveContext(ctx, store.ActiveContextRequest{
			BottleneckTag:      bottleneck,
			ArchTag:            lh.archTag,
			WaveWidth:          lh.waveWidth,
			RetrievalMode:      mode,
			StrictHardwareVeto: true,
			Scope:              "global",
			MaxBytes:           2400,
			MaxPairs:           3,
			MaxPitfalls:        4,
			MaxBullets:         5,
		}); cerr == nil && strings.TrimSpace(crossRes.Rendered) != "" {
			ctxRes = crossRes
		}
	}
	lh.lastRecalledPairIDs = ctxRes.PairIDs
	lh.lastRecalledBulletIDs = ctxRes.BulletIDs
	return strings.TrimSpace(ctxRes.Rendered)
}

func (lh *longHorizonEngine) SelectEscapeParent(arch *Archive) *Candidate {
	if lh == nil || arch == nil || lh.pop.CascadeTier() != "strong" {
		return nil
	}
	elites := lh.grid.Elites()
	if len(elites) > 0 {
		pool := elites
		if front, _ := evo.ParetoFrontByCase(elites); len(front) > 0 {
			pool = front
		}
		arm := "entropic_puct"
		if lh.ensemble != nil {
			arm = lh.ensemble.Select()
		}
		var picked *evo.Node
		switch arm {
		case "deep_sweep":
			picked = (evo.DeepSweepPolicy{}).SelectParent(pool, nil)
		case "bandit_explore":
			picked = (evo.BanditExplorePolicy{C: 1.414}).SelectParent(pool, nil)
		default:
			picked = lh.puct.SelectParent(pool, nil)
		}
		if picked == nil {
			picked = lh.grid.SampleElite(nil)
		}
		if picked != nil {
			if c, ok := arch.byID[picked.ID]; ok && c != nil && c.Valid {
				lh.lastEscapeArm = arm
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

// PlateauTurns returns consecutive evaluations without improving Best (0 when disabled).
func (lh *longHorizonEngine) PlateauTurns() int {
	if lh == nil || lh.pop == nil {
		return 0
	}
	return lh.pop.PlateauTurns()
}

func shouldProfileCandidateByCluster(arch *Archive, candID string, gainPct float64, diag *verify.CompilerDiagReport, k int) bool {
	if arch == nil || len(arch.All) < k {
		return true
	}
	pts := make([]profiler.ClusterBehavior5D, 0, len(arch.All)+1)
	for _, c := range arch.All {
		if c == nil || !c.Valid {
			continue
		}
		pts = append(pts, profiler.ClusterBehavior5D{
			ID:                   c.ID,
			NormLatency:          1.0 - c.SpeedupPct/100.0,
			RegsPerThread:        c.RegsPerThread,
			OnchipSRAMBytes:      c.SMemBytes,
			ThreadsPerBlock:      256,
			TheoreticalOccupancy: 0.5,
		})
	}
	regs, smem := 0, 0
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
	pts = append(pts, profiler.ClusterBehavior5D{
		ID:                   candID,
		NormLatency:          1.0 - gainPct/100.0,
		RegsPerThread:        regs,
		OnchipSRAMBytes:      smem,
		ThreadsPerBlock:      256,
		TheoreticalOccupancy: 0.5,
	})
	if len(pts) <= k {
		return true
	}
	centroids, _ := profiler.SelectProfileCentroids(pts, k)
	for _, cid := range centroids {
		if cid == candID {
			return true
		}
	}
	return false
}
