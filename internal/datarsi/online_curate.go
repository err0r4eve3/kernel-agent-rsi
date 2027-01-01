package datarsi

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OnlineCurateConfig controls idempotent extraction of slow->fast pairs, experience edges,
// and ACE incremental playbook bullets from datarsi tables into internal/store.
type OnlineCurateConfig struct {
	CampaignID       string
	Scope            string
	ArchTag          string  // optional hardware arch tag for global scope promotion
	MinSOLDelta      float64 // default 0.01
	MinSpeedupPct    float64 // default 1.0
	MinClusterRepeat int     // default 2
	MaxActiveBullets int     // default 24
	MinHarmfulPrune  int     // default 2
}

// OnlineCurateReport reports counts written/skipped during one online curation pass.
type OnlineCurateReport struct {
	CampaignID    string `json:"campaign_id"`
	PairsAdded    int    `json:"pairs_added"`
	PairsSkipped  int    `json:"pairs_skipped"`
	EdgesAdded    int    `json:"edges_added"`
	EdgesSkipped  int    `json:"edges_skipped"`
	BulletsDelta  int    `json:"bullets_delta"`
	BulletsPruned int    `json:"bullets_pruned"`
}

// teachesGain reports whether t is a verified gain that may become shared experience: decided, unmasked, without a semantic
// regression (a checklist maturity drop despite the speedup), and, for a campaign submission, on the lineage of the confirmed champion.
func (t Trajectory) teachesGain() bool {
	return t.Verdict == "GAIN" && !t.MaskSample && !t.SemanticRegression && (t.SubmissionID == "" || t.Evidence.Confirmed)
}

// withdrawOverturned takes back what an earlier pass learned from evidence that a regrade or a review has
// overturned.
func withdrawOverturned(ctx context.Context, db *store.DB, trajs []Trajectory) error {
	stale := make(map[string][]store.StaleGain)
	for _, t := range trajs {
		g := stale[t.CampaignID]
		if !t.teachesGain() {
			g = append(g, store.StaleGain{EvidenceID: t.EpisodeID, SubmissionID: t.SubmissionID, BeforeSlice: t.BeforeSlice, AfterSlice: t.AfterSlice, DiffHunk: t.DiffHunk})
		}
		stale[t.CampaignID] = g
	}
	for id, g := range stale {
		if err := db.RevokeGains(ctx, id, g); err != nil {
			return fmt.Errorf("withdraw overturned gains of %s: %w", id, err)
		}
	}
	return nil
}

// CurateOnline idempotently populates AccelOpt slow->fast pairs, KOPE experience edges,
// and ACE incremental delta-bullet playbook entries from datarsi_trajectories and failure clusters.
func CurateOnline(ctx context.Context, db *store.DB, cfg OnlineCurateConfig) (OnlineCurateReport, error) {
	if db == nil {
		return OnlineCurateReport{}, fmt.Errorf("datarsi.CurateOnline: db is nil")
	}
	if cfg.CampaignID == "" {
		cfg.CampaignID = "default"
	}
	if cfg.Scope == "" {
		cfg.Scope = cfg.CampaignID
	}
	if cfg.MinSOLDelta == 0 {
		cfg.MinSOLDelta = 0.01
	}
	if cfg.MinSpeedupPct == 0 {
		cfg.MinSpeedupPct = 1.0
	}
	if cfg.MinClusterRepeat <= 0 {
		cfg.MinClusterRepeat = 2
	}
	if cfg.MaxActiveBullets <= 0 {
		cfg.MaxActiveBullets = 24
	}
	if cfg.MinHarmfulPrune <= 0 {
		cfg.MinHarmfulPrune = 2
	}

	rep := OnlineCurateReport{CampaignID: cfg.CampaignID}

	trajs, err := ListTrajectories(ctx, db, cfg.CampaignID)
	if err != nil {
		return rep, err
	}
	inferredArch := strings.TrimSpace(cfg.ArchTag)
	if !verify.IsConcreteArchTag(inferredArch) {
		inferredArch = ""
		for _, t := range trajs {
			if verify.IsConcreteArchTag(t.ArchTag) {
				inferredArch = strings.TrimSpace(t.ArchTag)
				break
			}
		}
	}

	if err := withdrawOverturned(ctx, db, trajs); err != nil {
		return rep, err
	}

	// Load existing pairs and edges for idempotent deduplication.
	existingPairs, err := db.QuerySlowFastPairs(ctx, cfg.CampaignID, "", "", math.MaxInt)
	if err != nil {
		return rep, err
	}
	seenPair := make(map[string]bool, len(existingPairs))
	for _, p := range existingPairs {
		seenPair[store.PairKey(p.BeforeSlice, p.AfterSlice, p.DiffHunk)] = true
	}

	existingEdges, err := db.QueryExperienceEdges(ctx, cfg.CampaignID, "", "", math.MaxInt)
	if err != nil {
		return rep, err
	}
	seenEdge := make(map[string]bool, len(existingEdges))
	for _, e := range existingEdges {
		if e.EvidenceNodeID != "" {
			seenEdge[e.EvidenceNodeID] = true
		}
	}

	quick := map[string]bool{}
	if cfg.CampaignID != "" {
		subs, serr := db.ListSubmissions(ctx, cfg.CampaignID, "")
		if serr != nil {
			return rep, serr
		}
		for _, s := range subs {
			quick[s.ID] = s.Purpose == campaign.PurposeQuick
		}
	}
	var deltas []store.PlaybookDelta
	for _, t := range trajs {
		if t.MaskSample {
			continue
		}
		v := learningVerdict(t.Verdict, "")
		if memory.IsUndecidedVerdict(v) || memory.IsSourceSlip(v, t.TraceExcerpt) {
			continue
		}

		// 1. Verified GAIN -> PromoteGain: pair (anti-poisoning gate) + positive edge + helpful bullet.
		// ProcEvo semantic regressions (checklist maturity drop despite speedup) are blocked from pair/global promotion.
		if v == "GAIN" {
			if t.SOLDelta < cfg.MinSOLDelta && t.SpeedupPct < cfg.MinSpeedupPct {
				continue // too small to teach, but no failure
			}
			if !t.teachesGain() {
				rep.PairsSkipped++
				continue
			}
			pk := store.PairKey(t.BeforeSlice, t.AfterSlice, t.DiffHunk)
			if seenPair[pk] && seenEdge[t.EpisodeID] {
				rep.PairsSkipped++
				rep.EdgesSkipped++
				continue
			}
			effArch := strings.TrimSpace(t.ArchTag)
			if !verify.IsConcreteArchTag(effArch) {
				effArch = inferredArch
			}
			content := fmt.Sprintf("On %s, %s achieved %+.1f%% (SOL %+.3f)", t.BottleneckTag, firstNonEmpty(t.Family, "strategy"), t.SpeedupPct, t.SOLDelta)
			if verify.IsConcreteArchTag(effArch) {
				content = fmt.Sprintf("On [%s] %s, %s achieved %+.1f%% (SOL %+.3f)", effArch, t.BottleneckTag, firstNonEmpty(t.Family, "strategy"), t.SpeedupPct, t.SOLDelta)
			}
			if t.Evidence.Monotone != nil && !*t.Evidence.Monotone {
				content += "; at least one case got slower"
			}
			bullet := store.PlaybookDelta{Scope: cfg.Scope, Section: "win", Content: content, SubmissionID: t.SubmissionID}
			bullets := []store.PlaybookDelta{bullet}
			if cfg.Scope != "global" && verify.IsConcreteArchTag(effArch) {
				bullet.Scope = "global"
				bullets = append(bullets, bullet)
			}
			for _, ref := range t.Evidence.EvidenceRefs {
				ref = strings.TrimSpace(ref)
				if ref == "" || strings.HasPrefix(ref, "pb-") || strings.HasPrefix(ref, "pair:") { // rows of this ledger, with counters of their own
					continue
				}
				bullets = append(bullets, store.PlaybookDelta{
					Scope:        cfg.Scope,
					Section:      "verified-evidence",
					SubmissionID: firstNonEmpty(t.SubmissionID, t.EpisodeID),
					Content:      fmt.Sprintf("Evidence %s drove %s (%+.2f%% step gain on %s)", ref, firstNonEmpty(t.Family, "strategy"), t.SpeedupPct, firstNonEmpty(t.SubmissionID, t.EpisodeID)),
				})
			}
			res, err := db.PromoteGain(ctx, store.GainPromotion{
				CampaignID: cfg.CampaignID,
				EvidenceID: t.EpisodeID,
				SkipPair:   seenPair[pk] || t.BeforeSlice == "" || t.AfterSlice == "",
				Strategy:   firstNonEmpty(t.Family, "opt"),
				Bullets:    bullets,
				Pair: store.SlowFastPair{
					BottleneckTag:     t.BottleneckTag,
					Family:            t.Family,
					ArchTag:           t.ArchTag,
					BeforeSlice:       t.BeforeSlice,
					AfterSlice:        t.AfterSlice,
					DiffHunk:          t.DiffHunk,
					SOLDelta:          t.SOLDelta,
					SpeedupPct:        t.SpeedupPct,
					Verified:          true,
					MonotoneAllShapes: t.Evidence.Monotone != nil && *t.Evidence.Monotone,
					AnomalyAudit:      t.Evidence.AnomalyAudit,
					LibEffPct:         t.Evidence.LibEffPct,
					RooflineRho:       t.Evidence.RooflineRho,
				},
			})
			if err != nil {
				return rep, err
			}
			rep.BulletsDelta += res.Bullets
			if res.EdgeAdded {
				seenEdge[t.EpisodeID] = true
				rep.EdgesAdded++
			} else {
				rep.EdgesSkipped++
			}
			if res.PairAdded {
				seenPair[pk] = true
				rep.PairsAdded++
			} else {
				rep.PairsSkipped++
			}
			continue
		}

		// 2. Failures & regressions -> negative KOPE experience edge + decoupled anti-strategy bullet.
		outcome := "fail"
		if verify.IsSlowerVerdict(v) || v == "REJECTED_T1" {
			outcome = "loss"
		}
		if !seenEdge[t.EpisodeID] {
			if _, err := db.AddExperienceEdge(ctx, store.ExperienceEdge{
				CampaignID:     cfg.CampaignID,
				BottleneckTag:  t.BottleneckTag,
				Strategy:       firstNonEmpty(t.Family, "opt"),
				Outcome:        outcome,
				FailClass:      t.FailClass,
				SOLDelta:       t.SOLDelta,
				EvidenceNodeID: t.EpisodeID,
			}); err != nil {
				return rep, err
			}
			seenEdge[t.EpisodeID] = true
			rep.EdgesAdded++
		} else {
			rep.EdgesSkipped++
		}
		isHardFault := v == "COMPILE_ERROR" || v == "SANITIZER_ERROR" || (v == "REJECTED_T0" && !strings.Contains(strings.ToLower(t.FailClass), "syntax"))
		isClearRegression := (v == "REGRESSION" || v == "REJECTED_T1") && t.SpeedupPct <= -8.0
		// One failed quick draft is a slip, not evidence against its family. It stays an edge.
		if (isHardFault || isClearRegression) && !quick[t.SubmissionID] {
			subRef := firstNonEmpty(t.SubmissionID, t.EpisodeID)
			effArch := firstNonEmpty(t.ArchTag, inferredArch)
			archLabel := firstNonEmpty(effArch, "unknown-arch")
			antiContent := fmt.Sprintf("Avoid [%s] %s/%s: %s (%+.1f%%)", archLabel, firstNonEmpty(t.Family, "opt"), firstNonEmpty(t.FailClass, v), v, t.SpeedupPct)
			delta := store.PlaybookDelta{
				Action:       "add",
				Scope:        cfg.Scope,
				Section:      "anti-strategy",
				Content:      antiContent,
				CampaignID:   cfg.CampaignID,
				SubmissionID: subRef,
			}
			deltas = append(deltas, delta)
			if cfg.Scope != "global" && verify.IsConcreteArchTag(effArch) {
				delta.Scope = "global"
				deltas = append(deltas, delta)
			}
		}
	}

	// 3. Repeated failure clusters -> ACE pitfall delta bullets.
	clusters, err := ListFailureClusters(ctx, db, cfg.CampaignID, cfg.MinClusterRepeat, false)
	if err != nil {
		return rep, err
	}
	for _, cl := range clusters {
		// Static rejections of quick drafts cost no measurement, and the linter names the rule each time.
		if cl.FailClass == "measurement_invalid" && !slices.ContainsFunc(cl.EpisodeIDs, func(id string) bool { return !quick[id] }) {
			continue
		}
		tried := clusterFamilies(cl, trajs)
		if tried == "" && cl.FailClass == "regression" {
			continue // "avoid slower candidates" tells the next agent nothing
		}
		pitContent := fmt.Sprintf("Avoid %s (%s, seen %dx%s)", cl.FailClass, cl.Signature, cl.Count, tried)
		if verify.IsConcreteArchTag(inferredArch) {
			pitContent = fmt.Sprintf("Avoid [%s] %s (%s, seen %dx%s)", inferredArch, cl.FailClass, cl.Signature, cl.Count, tried)
		}
		delta := store.PlaybookDelta{
			Action:       "add",
			Scope:        cfg.Scope,
			Section:      "pitfall",
			Content:      pitContent,
			CampaignID:   cfg.CampaignID,
			SubmissionID: newestOfCluster(cl, trajs),
		}
		deltas = append(deltas, delta)
		if cfg.Scope != "global" && verify.IsConcreteArchTag(inferredArch) {
			delta.Scope = "global"
			deltas = append(deltas, delta)
		}
	}

	if len(deltas) > 0 {
		if err := db.ApplyPlaybookDeltas(ctx, deltas); err != nil {
			return rep, err
		}
		rep.BulletsDelta += len(deltas)
	}
	pruned, err := db.PrunePlaybook(ctx, cfg.Scope, cfg.MaxActiveBullets, cfg.MinHarmfulPrune)
	if err != nil {
		return rep, err
	}
	if cfg.Scope != "global" {
		gp, err := db.PrunePlaybook(ctx, "global", cfg.MaxActiveBullets, cfg.MinHarmfulPrune)
		if err != nil {
			return rep, err
		}
		pruned += gp
	}
	rep.BulletsPruned = pruned
	return rep, nil
}

// newestOfCluster returns the last submission with the failure, so that a reader can look it up.
func newestOfCluster(cl FailureCluster, trajs []Trajectory) string {
	newest := ""
	for _, t := range trajs {
		if slices.Contains(cl.EpisodeIDs, t.EpisodeID) {
			newest = firstNonEmpty(t.SubmissionID, t.EpisodeID)
		}
	}
	return newest
}

// clusterFamilies names the change families behind a failure cluster, the most frequent first, so that the next agent
// knows what was tried. It returns "" when no attempt named a family.
func clusterFamilies(cl FailureCluster, trajs []Trajectory) string {
	const maxNamed = 4
	count := make(map[string]int)
	for _, t := range trajs {
		if f := strings.TrimSpace(t.Family); f != "" && (slices.Contains(cl.EpisodeIDs, t.EpisodeID) || slices.Contains(cl.EpisodeIDs, t.SubmissionID)) {
			count[f]++
		}
	}
	names := slices.SortedFunc(maps.Keys(count), func(a, b string) int {
		return cmp.Or(cmp.Compare(count[b], count[a]), cmp.Compare(a, b))
	})
	if len(names) == 0 {
		return ""
	}
	more := ""
	if len(names) > maxNamed {
		more = fmt.Sprintf(" and %d more", len(names)-maxNamed)
		names = names[:maxNamed]
	}
	return "; tried: " + strings.Join(names, ", ") + more
}

// NewActiveContextRequest builds the canonical active context query with ratchet-evicted IDs
// and normalized same-task holdout wired automatically across CLI, flywheel, and search callers.
func NewActiveContextRequest(rsiDir, campaignID, scope, arch, bottleneck, holdoutTask string, workloadTags []string, maxBytes int) (store.ActiveContextRequest, error) {
	req := store.ActiveContextRequest{
		CampaignID:    campaignID,
		Scope:         scope,
		ArchTag:       arch,
		BottleneckTag: bottleneck,
		WorkloadTags:  workloadTags,
		HoldoutTask:   verify.CanonicalTaskName(holdoutTask),
		MaxBytes:      maxBytes,
	}
	if strings.TrimSpace(rsiDir) != "" {
		evicted, _, err := kb.LoadRatchetFilter(rsiDir)
		if err != nil {
			return req, err
		}
		if len(evicted) > 0 {
			req.ExcludedExperienceIDs = evicted
		}
	}
	return req, nil
}

// AssembleWeakModelContext renders a strictly byte-bounded active context block
// combining AccelOpt slow->fast pairs, KOPE negative pitfalls, and ACE playbook bullets.
func AssembleWeakModelContext(ctx context.Context, db *store.DB, req store.ActiveContextRequest) (store.ActiveContextResult, error) {
	if req.MaxBytes <= 0 {
		req.MaxBytes = 2048
	}
	res, err := db.AssembleActiveContext(ctx, req)
	if err != nil {
		return res, err
	}
	if len(res.Rendered) > req.MaxBytes {
		res.Rendered = verify.ClipHead(res.Rendered, req.MaxBytes)
		res.BytesUsed = len(res.Rendered)
		res.Truncated = true
	}
	return res, nil
}

// WarmStartCampaignPlaybook enriches PlaybookTransferRequest with workload tags extracted from
// an optional workloads.json file before screening and importing top 6-8 provisional bullets.
func WarmStartCampaignPlaybook(ctx context.Context, db *store.DB, req store.PlaybookTransferRequest, workloadsPath string) (store.PlaybookTransferReport, error) {
	if extra := adapter.LoadWorkloadTags(workloadsPath); len(extra) > 0 {
		seen := make(map[string]bool, len(req.WorkloadTags)+len(extra))
		for _, w := range req.WorkloadTags {
			seen[strings.ToLower(strings.TrimSpace(w))] = true
		}
		for _, w := range extra {
			if !seen[w] {
				seen[w] = true
				req.WorkloadTags = append(req.WorkloadTags, w)
			}
		}
	}
	return db.TransferPlaybookToCampaign(ctx, req)
}
