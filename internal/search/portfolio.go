package search

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func runCmdPGID(ctx context.Context, argv []string, stdinData []byte) ([]byte, error) {
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: argv,
		Stdin:   stdinData,
		// The proposer command calls the LLM itself, so it needs the API key.
		InheritSecrets: true,
		GuardOrphans:   true,
	})
	if err != nil && res.ExitCode == ExitUnusableReply {
		err = fmt.Errorf("%w: %w", ErrUnusableReply, err)
	}
	if err != nil {
		return nil, fmt.Errorf("proposer failed: %w (stderr=%s)", err, string(res.Stderr))
	}
	return bytes.TrimSpace(res.Stdout), nil
}

// PortfolioSummary measures per-case specialist portfolio gains vs baseline and best single kernel.
type PortfolioSummary struct {
	BaselineTotalUs   float64         `json:"baseline_total_us"`
	BestSingleID      string          `json:"best_single_id,omitempty"`
	BestSingleTotalUs float64         `json:"best_single_total_us"`
	PortfolioTotalUs  float64         `json:"portfolio_total_us"`
	PortfolioSpeedup  float64         `json:"portfolio_speedup"`
	PerCaseBestID     map[int]string  `json:"per_case_best_id,omitempty"`
	PerCaseBestUs     map[int]float64 `json:"per_case_best_us,omitempty"`
	LaggingCases      []int           `json:"lagging_cases,omitempty"`
}

// PortfolioSummary computes baseline vs best-single vs per-case specialist portfolio latency.
func (a *Archive) PortfolioSummary(baselineUs map[int]float64) PortfolioSummary {
	sum := PortfolioSummary{
		PerCaseBestID: make(map[int]string),
		PerCaseBestUs: make(map[int]float64),
	}
	caseSet := make(map[int]bool)
	for c := range baselineUs {
		caseSet[c] = true
	}
	for c := range a.PerCaseBest {
		caseSet[c] = true
	}
	if len(caseSet) == 0 {
		return sum
	}
	var cases []int
	for c := range caseSet {
		cases = append(cases, c)
	}
	sort.Ints(cases)

	for _, c := range cases {
		base := baselineUs[c]
		sum.BaselineTotalUs += base
		bestID := "root"
		bestUs := base
		if spec, ok := a.PerCaseBest[c]; ok && spec != nil {
			if lat, lok := spec.CaseLatenciesUs[c]; lok && lat > 0 && (bestUs <= 0 || lat < bestUs) {
				bestUs = lat
				bestID = spec.ID
			}
		}
		sum.PerCaseBestID[c] = bestID
		sum.PerCaseBestUs[c] = bestUs
		sum.PortfolioTotalUs += bestUs
	}

	// Best single candidate that has verified measurements covering all cases.
	bestSingle := math.Inf(1)
	bestSingleID := ""
	for _, cand := range a.All {
		if !cand.Valid || len(cand.CaseLatenciesUs) == 0 {
			continue
		}
		tot := 0.0
		complete := true
		for _, c := range cases {
			lat, ok := cand.CaseLatenciesUs[c]
			if !ok || lat <= 0 {
				complete = false
				break
			}
			tot += lat
		}
		if complete && tot < bestSingle {
			bestSingle = tot
			bestSingleID = cand.ID
		}
	}
	if !math.IsInf(bestSingle, 1) {
		sum.BestSingleTotalUs = bestSingle
		sum.BestSingleID = bestSingleID
	} else {
		sum.BestSingleTotalUs = sum.BaselineTotalUs
	}
	if sum.PortfolioTotalUs > 0 && sum.BaselineTotalUs > 0 {
		sum.PortfolioSpeedup = sum.BaselineTotalUs / sum.PortfolioTotalUs
	} else {
		sum.PortfolioSpeedup = 1.0
	}

	type lagItem struct {
		c   int
		rem float64
	}
	var lags []lagItem
	for _, c := range cases {
		lags = append(lags, lagItem{c: c, rem: sum.PerCaseBestUs[c]})
	}
	sort.Slice(lags, func(i, j int) bool {
		if lags[i].rem != lags[j].rem {
			return lags[i].rem > lags[j].rem
		}
		return lags[i].c < lags[j].c
	})
	for i := 0; i < len(lags) && i < 3; i++ {
		sum.LaggingCases = append(sum.LaggingCases, lags[i].c)
	}
	return sum
}

// FamilyStats records bandit statistics for one optimization mechanism family.
type FamilyStats struct {
	Attempts         int     `json:"attempts"`
	Gains            int     `json:"gains"`
	TotalReward      float64 `json:"total_reward"`
	ConsecutiveFails int     `json:"consecutive_fails"`
	LastUsedStep     int     `json:"last_used_step"`
}

// HardwareSaturation feeds analytical roofline utilization (IOU/MFU) into Masked-UCB.
type HardwareSaturation struct {
	IOU       float64 `json:"iou"`
	MFU       float64 `json:"mfu"`
	Threshold float64 `json:"threshold"`
}

// Bandit schedules (parent, target_cases, mechanism_family) using UCB1 weighted by headroom,
// hard-excluding CLOSED_REFUTED cells, masking saturated hardware arms, and prioritizing open
// MixedEffectHit specialization.
type Bandit struct {
	ExploreC       float64                 `json:"explore_c"`
	Steps          int                     `json:"steps"`
	Stats          map[string]*FamilyStats `json:"stats"`
	AttemptedMixed map[string]bool         `json:"attempted_mixed,omitempty"`
	Saturation     *HardwareSaturation     `json:"saturation,omitempty"`
	ShortBudget    bool                    `json:"short_budget,omitempty"`
}

func (b *Bandit) SetHardwareSaturation(iou, mfu, threshold float64) {
	if b == nil {
		return
	}
	if threshold <= 0 {
		threshold = 0.75
	}
	b.Saturation = &HardwareSaturation{
		IOU:       iou,
		MFU:       mfu,
		Threshold: threshold,
	}
}

func (b *Bandit) IsFamilyMasked(family string) bool {
	if b == nil || b.Saturation == nil {
		return false
	}
	thr := b.Saturation.Threshold
	if thr <= 0 {
		thr = 0.75
	}
	fam := strings.ToLower(strings.TrimSpace(family))
	if b.Saturation.IOU >= thr {
		switch fam {
		case "load-width", "coalesce", "mem-bw", "pipeline-prefetch":
			return true
		}
	}
	if b.Saturation.MFU >= thr {
		switch fam {
		case "compute-mma", "tensor-core":
			return true
		}
	}
	return false
}

func NewBandit() *Bandit {
	return &Bandit{
		ExploreC:       1.25,
		Stats:          make(map[string]*FamilyStats),
		AttemptedMixed: make(map[string]bool),
	}
}

// MarkMixedAttempted records a mixed-effects episode as already scheduled so the bandit never loops on it.
func (b *Bandit) MarkMixedAttempted(episodeID string) {
	if episodeID == "" {
		return
	}
	if b.AttemptedMixed == nil {
		b.AttemptedMixed = make(map[string]bool)
	}
	b.AttemptedMixed[episodeID] = true
}

func (b *Bandit) Observe(family string, rewardPct float64, gained bool) {
	if family == "" {
		family = "general"
	}
	st, ok := b.Stats[family]
	if !ok {
		st = &FamilyStats{}
		b.Stats[family] = st
	}
	b.Steps++
	st.Attempts++
	st.LastUsedStep = b.Steps
	st.TotalReward += rewardPct
	if gained {
		st.Gains++
		st.ConsecutiveFails = 0
	} else {
		st.ConsecutiveFails++
	}
}

// ObserveNeutral records an undecided attempt (such as NOISY or INCONCLUSIVE on unlocked clocks)
// so the arm exits unvisited priority without adding random noise to TotalReward or tripping ConsecutiveFails.
func (b *Bandit) ObserveNeutral(family string) {
	if family == "" {
		family = "general"
	}
	st, ok := b.Stats[family]
	if !ok {
		st = &FamilyStats{}
		b.Stats[family] = st
	}
	b.Steps++
	st.Attempts++
	st.LastUsedStep = b.Steps
}

func (b *Bandit) Save(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(raw, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func LoadBandit(path string) (*Bandit, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var b Bandit
	if err := json.Unmarshal(raw, &b); err != nil {
		return nil, err
	}
	if b.Stats == nil {
		b.Stats = make(map[string]*FamilyStats)
	}
	if b.AttemptedMixed == nil {
		b.AttemptedMixed = make(map[string]bool)
	}
	if b.ExploreC <= 0 {
		b.ExploreC = 1.25
	}
	return &b, nil
}

// ActionRecommendation is emitted by Bandit.RecommendNext and consumed by brief.Build.
type ActionRecommendation struct {
	ParentID       string `json:"parent_id"`
	TargetCases    []int  `json:"target_cases"`
	Family         string `json:"family"`
	Rationale      string `json:"rationale"`
	MixedEpisodeID string `json:"mixed_episode_id,omitempty"`
}

func (b *Bandit) RecommendNext(
	arch *Archive,
	cases []int,
	closed *memory.ClosedIndexReport,
	mixed []memory.MixedEffectHit,
	headroomUs map[int]float64,
	families []string,
) ActionRecommendation {
	parent := arch.SelectParent(b.Steps)
	parentID := "root"
	if parent != nil {
		parentID = parent.ID
	}
	if len(families) == 0 {
		families = []string{"load-width", "tiling-smem", "pipeline-prefetch", "register-pressure", "split-kv", "fusion"}
	}

	// Select target cases by real physical headroom when available; otherwise fall back to
	// measured lagging cases (slowest remaining per-case best or root latency); only when
	// neither exists yet, pick representative spread instead of falsely claiming headroom.
	targetCases := append([]int{}, cases...)
	targetLabel := "representative unmeasured cases"
	if len(headroomUs) > 0 {
		sort.Slice(targetCases, func(i, j int) bool {
			hi := headroomUs[targetCases[i]]
			hj := headroomUs[targetCases[j]]
			if hi != hj {
				return hi > hj
			}
			return targetCases[i] < targetCases[j]
		})
		if len(targetCases) > 2 {
			targetCases = targetCases[:2]
		}
		targetLabel = "high-headroom cases"
	} else if arch != nil && len(targetCases) > 0 {
		remLat := make(map[int]float64, len(targetCases))
		hasMeasured := false
		var rootLats map[int]float64
		if root := arch.byID["root"]; root != nil {
			rootLats = root.CaseLatenciesUs
		}
		for _, cid := range targetCases {
			lat := 0.0
			if spec, ok := arch.PerCaseBest[cid]; ok && spec != nil {
				if l, lok := spec.CaseLatenciesUs[cid]; lok && l > 0 {
					lat = l
				}
			}
			if lat <= 0 && rootLats != nil {
				if l, lok := rootLats[cid]; lok && l > 0 {
					lat = l
				}
			}
			if lat > 0 {
				hasMeasured = true
				remLat[cid] = lat
			}
		}
		if hasMeasured {
			sort.Slice(targetCases, func(i, j int) bool {
				li := remLat[targetCases[i]]
				lj := remLat[targetCases[j]]
				if li != lj {
					return li > lj
				}
				return targetCases[i] < targetCases[j]
			})
			if len(targetCases) > 2 {
				targetCases = targetCases[:2]
			}
			targetLabel = "lagging cases"
		} else if len(targetCases) > 2 {
			targetCases = []int{targetCases[0], targetCases[len(targetCases)-1]}
		}
	} else if len(targetCases) > 2 {
		targetCases = []int{targetCases[0], targetCases[len(targetCases)-1]}
	}

	// Prioritize the first unattempted open mixed-effects shape specialization clue.
	for _, mh := range mixed {
		if b.AttemptedMixed != nil && b.AttemptedMixed[mh.EpisodeID] {
			continue
		}
		var gCases []int
		for _, cs := range mh.GainCases {
			var cid int
			if _, err := fmt.Sscanf(cs, "%d", &cid); err == nil {
				gCases = append(gCases, cid)
			}
		}
		if len(gCases) > 0 {
			fam := mh.Family
			if fam == "" {
				fam = "shape-gate"
			}
			if b.IsFamilyMasked(fam) {
				continue
			}
			return ActionRecommendation{
				ParentID:       parentID,
				TargetCases:    gCases,
				Family:         fam,
				MixedEpisodeID: mh.EpisodeID,
				Rationale:      fmt.Sprintf("mixed-effects clue %s showed GAIN on %v and REGRESSION on %v; specialize with shape gate", mh.EpisodeID, mh.GainCases, mh.RegressionCases),
			}
		}
	}

	isClosedOnAll := func(fam string) bool {
		if closed == nil || len(targetCases) == 0 {
			return false
		}
		row, ok := closed.Matrix[fam]
		if !ok {
			return false
		}
		for _, c := range targetCases {
			if row[fmt.Sprintf("%d", c)] != "CLOSED_REFUTED" {
				return false
			}
		}
		return true
	}

	// Pre-check whether masking leaves at least one open family; if all are masked, fall back
	// to unmasked open families so search never deadlocks.
	hasUnmaskedOpen := false
	for _, fam := range families {
		if !isClosedOnAll(fam) && !b.IsFamilyMasked(fam) {
			hasUnmaskedOpen = true
			break
		}
	}
	maskedAny := false

	// On the very first step from root, prefer "fusion" if available and open so pure-PyTorch
	// baselines immediately fuse into a custom GPU kernel instead of micro-tuning.
	if parentID == "root" && b.Steps == 0 {
		for _, fam := range families {
			if fam == "fusion" && !isClosedOnAll(fam) && !(hasUnmaskedOpen && b.IsFamilyMasked(fam)) {
				return ActionRecommendation{
					ParentID:    parentID,
					TargetCases: targetCases,
					Family:      fam,
					Rationale:   fmt.Sprintf("first step from root prioritizes '%s' targeting cases %v", fam, targetCases),
				}
			}
		}
	}

	logN := math.Log(float64(b.Steps) + 2.0)
	bestFam := families[0]
	bestScore := math.Inf(-1)
	for _, fam := range families {
		if isClosedOnAll(fam) {
			continue
		}
		if hasUnmaskedOpen && b.IsFamilyMasked(fam) {
			maskedAny = true
			continue
		}
		st := b.Stats[fam]
		var score float64
		if b.ShortBudget {
			if st == nil || st.Attempts == 0 {
				score = 1.0 + 0.5*b.ExploreC*math.Sqrt(logN)
			} else if st.ConsecutiveFails >= 2 {
				score = -1e6 - float64(st.ConsecutiveFails)
			} else {
				mean := st.TotalReward / float64(st.Attempts)
				bonus := 0.5 * b.ExploreC * math.Sqrt(logN/float64(st.Attempts))
				penalty := float64(st.ConsecutiveFails) * 1.5
				score = mean + bonus - penalty
			}
		} else if st == nil || st.Attempts == 0 {
			score = 100.0 + b.ExploreC*math.Sqrt(logN)
		} else {
			mean := st.TotalReward / float64(st.Attempts)
			bonus := b.ExploreC * math.Sqrt(logN/float64(st.Attempts))
			penalty := float64(st.ConsecutiveFails) * 0.75
			score = mean + bonus - penalty
		}
		if score > bestScore {
			bestScore = score
			bestFam = fam
		}
	}
	rat := fmt.Sprintf("UCB1 selected open family '%s' targeting %s %v", bestFam, targetLabel, targetCases)
	if b.ShortBudget {
		rat = fmt.Sprintf("Short-budget selected open family '%s' targeting %s %v", bestFam, targetLabel, targetCases)
	}
	if maskedAny && b.Saturation != nil {
		rat = fmt.Sprintf("Masked-UCB (sat thr=%.2f, IOU=%.2f, MFU=%.2f) selected '%s' targeting %s %v", b.Saturation.Threshold, b.Saturation.IOU, b.Saturation.MFU, bestFam, targetLabel, targetCases)
		if b.ShortBudget {
			rat = "Short-budget " + rat
		}
	}
	return ActionRecommendation{
		ParentID:    parentID,
		TargetCases: targetCases,
		Family:      bestFam,
		Rationale:   rat,
	}
}

// DispatchArtifact pairs a Rust-fitted ShapeRouterReport with variant names and C++ header output.
type DispatchArtifact struct {
	Router       verify.ShapeRouterReport `json:"router"`
	VariantIDs   []string                 `json:"variant_ids"`
	FeatureNames []string                 `json:"feature_names"`
	HeaderCode   string                   `json:"header_code"`
}

// SynthesizeDispatchRouter builds the (cases x elite_variants) latency matrix from verified archive
// specialists and calls Rust `route_fit` to synthesize a minimal-probe shape dispatcher.
func SynthesizeDispatchRouter(
	verifier *verify.Client,
	arch *Archive,
	cases []int,
	caseFeatures [][]float64,
	baselineUs map[int]float64,
	budget int,
	strategy string,
) (DispatchArtifact, error) {
	if verifier == nil {
		return DispatchArtifact{}, fmt.Errorf("verifier client is required")
	}
	if len(cases) == 0 || len(caseFeatures) != len(cases) {
		return DispatchArtifact{}, fmt.Errorf("cases (%d) and caseFeatures (%d) must be nonempty and equal length", len(cases), len(caseFeatures))
	}
	// Collect unique specialist candidates + root baseline.
	seen := map[string]bool{}
	var variants []*Candidate
	addCand := func(c *Candidate) {
		if c == nil || seen[c.ID] {
			return
		}
		seen[c.ID] = true
		variants = append(variants, c)
	}
	if root, ok := arch.byID["root"]; ok {
		addCand(root)
	}
	for _, c := range cases {
		if sp, ok := arch.PerCaseBest[c]; ok {
			addCand(sp)
		}
	}
	if len(variants) == 0 {
		return DispatchArtifact{}, fmt.Errorf("no valid variants in archive for router synthesis")
	}
	variantIDs := make([]string, len(variants))
	for i, v := range variants {
		variantIDs[i] = v.ID
	}

	latencies := make([][]float64, len(cases))
	for i, cid := range cases {
		row := make([]float64, len(variants))
		base := baselineUs[cid]
		if base <= 0 {
			base = 1.0
		}
		for a, v := range variants {
			l, ok := v.CaseLatenciesUs[cid]
			switch verdict, judged := v.CaseVerdicts[cid]; {
			case !ok || l <= 0:
				row[a] = base
			case judged && verdict != "GAIN" && verdict != "CONTROL_ONLY":
				row[a] = math.Max(l, base) // no verified gain here, so it must not beat the control
			default:
				row[a] = l
			}
		}
		latencies[i] = row
	}
	if budget < len(variants) {
		budget = len(variants)
	}
	if budget < len(variants)*len(cases) && len(cases) <= 12 {
		budget = len(variants) * len(cases)
	}
	if strategy == "" {
		strategy = "interpolate"
	}
	rrep, err := verifier.FitRouterReport(caseFeatures, latencies, budget, 0, strategy)
	if err != nil {
		return DispatchArtifact{}, err
	}
	dim := len(caseFeatures[0])
	fnames := make([]string, dim)
	for i := 0; i < dim; i++ {
		fnames[i] = fmt.Sprintf("f%d", i)
	}
	header := RenderDispatchHeader(rrep, fnames, variantIDs)
	return DispatchArtifact{
		Router:       rrep,
		VariantIDs:   variantIDs,
		FeatureNames: fnames,
		HeaderCode:   header,
	}, nil
}

func sanitizeHeaderComment(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return strings.ReplaceAll(s, "*/", "* /")
}

// RenderDispatchHeader generates a standalone, zero-dependency C/C++ header implementing
// log1p inverse-distance-weighted shape routing with strict out-of-bounds fallback.
func RenderDispatchHeader(r verify.ShapeRouterReport, featureNames, variantIDs []string) string {
	var sb strings.Builder
	sb.WriteString("// Auto-generated by kernel-agent-rsi (do not edit manually).\n")
	sb.WriteString("#pragma once\n#include <math.h>\n#include <stddef.h>\n\n")
	sb.WriteString(fmt.Sprintf("#define KARSI_ROUTER_NUM_SITES %d\n", len(r.Sites)))
	sb.WriteString(fmt.Sprintf("#define KARSI_ROUTER_NUM_ARMS %d\n", len(variantIDs)))
	sb.WriteString(fmt.Sprintf("#define KARSI_ROUTER_DIM %d\n", len(r.Bounds)))
	sb.WriteString(fmt.Sprintf("#define KARSI_ROUTER_FALLBACK %d\n\n", r.Fallback))

	sb.WriteString("// Variant index mapping:\n")
	for i, name := range variantIDs {
		sb.WriteString(fmt.Sprintf("//   %d -> %s\n", i, sanitizeHeaderComment(name)))
	}
	if len(featureNames) > 0 {
		clean := make([]string, len(featureNames))
		for i, fn := range featureNames {
			clean[i] = sanitizeHeaderComment(fn)
		}
		sb.WriteString(fmt.Sprintf("// Input features: [%s]\n", strings.Join(clean, ", ")))
	}
	sb.WriteByte('\n')

	sb.WriteString("static const double karsi_router_bounds[KARSI_ROUTER_DIM][2] = {\n")
	for _, b := range r.Bounds {
		sb.WriteString(fmt.Sprintf("  {%.17g, %.17g},\n", b[0], b[1]))
	}
	sb.WriteString("};\n\n")

	sb.WriteString("static const double karsi_router_sites[KARSI_ROUTER_NUM_SITES][KARSI_ROUTER_DIM] = {\n")
	for _, s := range r.Sites {
		parts := make([]string, len(s))
		for i, v := range s {
			parts[i] = fmt.Sprintf("%.17g", v)
		}
		sb.WriteString("  {" + strings.Join(parts, ", ") + "},\n")
	}
	sb.WriteString("};\n\n")

	sb.WriteString("static const int karsi_router_winners[KARSI_ROUTER_NUM_SITES] = {")
	wParts := make([]string, len(r.Winners))
	for i, w := range r.Winners {
		wParts[i] = fmt.Sprintf("%d", w)
	}
	sb.WriteString(strings.Join(wParts, ", ") + "};\n\n")

	hasScores := len(r.Scores) == len(r.Sites) && len(r.Sites) > 0 && len(r.Scores[0]) == len(variantIDs)
	if hasScores {
		sb.WriteString("static const double karsi_router_scores[KARSI_ROUTER_NUM_SITES][KARSI_ROUTER_NUM_ARMS] = {\n")
		for _, row := range r.Scores {
			parts := make([]string, len(row))
			for i, v := range row {
				parts[i] = fmt.Sprintf("%.12g", v)
			}
			sb.WriteString("  {" + strings.Join(parts, ", ") + "},\n")
		}
		sb.WriteString("};\n\n")
	}

	sb.WriteString("static inline int karsi_select_variant(const double* raw_features, int extrapolate) {\n")
	sb.WriteString("  if (!raw_features) return KARSI_ROUTER_FALLBACK;\n")
	sb.WriteString("  double pt[KARSI_ROUTER_DIM];\n")
	sb.WriteString("  for (int d = 0; d < KARSI_ROUTER_DIM; ++d) {\n")
	sb.WriteString("    if (raw_features[d] < 0.0 || !isfinite(raw_features[d])) return KARSI_ROUTER_FALLBACK;\n")
	sb.WriteString("    pt[d] = log1p(raw_features[d]);\n")
	sb.WriteString("    if (!extrapolate && (pt[d] < karsi_router_bounds[d][0] || pt[d] > karsi_router_bounds[d][1]))\n")
	sb.WriteString("      return KARSI_ROUTER_FALLBACK;\n")
	sb.WriteString("  }\n")
	if hasScores {
		sb.WriteString("  double dist[KARSI_ROUTER_NUM_SITES];\n")
		sb.WriteString("  double min_d = INFINITY;\n")
		sb.WriteString("  for (int s = 0; s < KARSI_ROUTER_NUM_SITES; ++s) {\n")
		sb.WriteString("    double sum2 = 0.0;\n")
		sb.WriteString("    for (int d = 0; d < KARSI_ROUTER_DIM; ++d) {\n")
		sb.WriteString("      double diff = pt[d] - karsi_router_sites[s][d];\n")
		sb.WriteString("      sum2 += diff * diff;\n")
		sb.WriteString("    }\n")
		sb.WriteString("    dist[s] = sqrt(sum2);\n")
		sb.WriteString("    if (dist[s] == 0.0) {\n")
		sb.WriteString("      int best = 0;\n")
		sb.WriteString("      for (int a = 1; a < KARSI_ROUTER_NUM_ARMS; ++a)\n")
		sb.WriteString("        if (karsi_router_scores[s][a] < karsi_router_scores[s][best]) best = a;\n")
		sb.WriteString("      return best;\n")
		sb.WriteString("    }\n")
		sb.WriteString("    if (dist[s] < min_d) min_d = dist[s];\n")
		sb.WriteString("  }\n")
		sb.WriteString("  double wsum = 0.0;\n")
		sb.WriteString("  double blended[KARSI_ROUTER_NUM_ARMS] = {0};\n")
		sb.WriteString("  for (int s = 0; s < KARSI_ROUTER_NUM_SITES; ++s) {\n")
		sb.WriteString("    double r = min_d / dist[s];\n")
		sb.WriteString("    double w = r * r;\n")
		sb.WriteString("    wsum += w;\n")
		sb.WriteString("    for (int a = 0; a < KARSI_ROUTER_NUM_ARMS; ++a) blended[a] += w * karsi_router_scores[s][a];\n")
		sb.WriteString("  }\n")
		sb.WriteString("  int best = KARSI_ROUTER_FALLBACK;\n")
		sb.WriteString("  double best_v = INFINITY;\n")
		sb.WriteString("  for (int a = 0; a < KARSI_ROUTER_NUM_ARMS; ++a) {\n")
		sb.WriteString("    double v = blended[a] / wsum;\n")
		sb.WriteString("    if (v < best_v) { best_v = v; best = a; }\n")
		sb.WriteString("  }\n")
		sb.WriteString("  return best;\n")
	} else {
		sb.WriteString("  int nearest = 0;\n")
		sb.WriteString("  double best_d = INFINITY;\n")
		sb.WriteString("  for (int s = 0; s < KARSI_ROUTER_NUM_SITES; ++s) {\n")
		sb.WriteString("    double sum2 = 0.0;\n")
		sb.WriteString("    for (int d = 0; d < KARSI_ROUTER_DIM; ++d) {\n")
		sb.WriteString("      double diff = pt[d] - karsi_router_sites[s][d];\n")
		sb.WriteString("      sum2 += diff * diff;\n")
		sb.WriteString("    }\n")
		sb.WriteString("    if (sum2 < best_d) { best_d = sum2; nearest = s; }\n")
		sb.WriteString("  }\n")
		sb.WriteString("  return karsi_router_winners[nearest];\n")
	}
	sb.WriteString("}\n\n")
	sb.WriteString("static const char* const karsi_router_variant_names[KARSI_ROUTER_NUM_ARMS] = {\n")
	for _, name := range variantIDs {
		escaped := strings.ReplaceAll(strings.ReplaceAll(name, `\`, `\\`), `"`, `\"`)
		sb.WriteString(fmt.Sprintf("  \"%s\",\n", escaped))
	}
	sb.WriteString("};\n\n")
	sb.WriteString("static inline const char* karsi_select_variant_name(const double* raw_features, int extrapolate) {\n")
	sb.WriteString("  int idx = karsi_select_variant(raw_features, extrapolate);\n")
	sb.WriteString("  if (idx < 0 || idx >= KARSI_ROUTER_NUM_ARMS) idx = KARSI_ROUTER_FALLBACK;\n")
	sb.WriteString("  return karsi_router_variant_names[idx];\n")
	sb.WriteString("}\n")
	return sb.String()
}
