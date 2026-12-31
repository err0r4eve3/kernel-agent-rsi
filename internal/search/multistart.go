package search

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	multiStartPlanFilename = "multi_start_plan.json"
	maxMultiStarts         = 4
	maxStage1DrainSeconds  = 90
)

// MultiStartStanding records one start's Stage-1 result used for successive-halving selection.
type MultiStartStanding struct {
	Campaign         string  `json:"campaign"`
	Structure        string  `json:"structure"`
	BestScoreSpeedup float64 `json:"best_score_speedup"`
	BestQuickSpeedup float64 `json:"best_quick_speedup"`
	EffectiveSpeedup float64 `json:"effective_speedup"`
	BestID           string  `json:"best_id,omitempty"`
	BestSpills       int     `json:"best_spills"`
	Evaluations      int     `json:"evaluations"`
	Winner           bool    `json:"winner,omitempty"`
}

// MultiStartPlan persists the topology, budgets, structure seeds, and Stage-1 winner of a multi-start run.
type MultiStartPlan struct {
	Schema               string               `json:"schema"`
	ParentCampaign       string               `json:"parent_campaign"`
	Campaigns            []string             `json:"campaigns"`
	Structures           []string             `json:"structures"`
	Stage1WallSeconds    int64                `json:"stage1_wall_seconds,omitempty"`
	Stage2WallSeconds    int64                `json:"stage2_wall_seconds,omitempty"`
	Stage1MaxSubmissions *int64               `json:"stage1_max_submissions,omitempty"`
	TotalMaxSubmissions  *int64               `json:"total_max_submissions,omitempty"`
	Stage1MaxGPUSeconds  *int64               `json:"stage1_max_gpu_seconds,omitempty"`
	TotalMaxGPUSeconds   *int64               `json:"total_max_gpu_seconds,omitempty"`
	AutoCloned           bool                 `json:"auto_cloned,omitempty"`
	WinnerCampaign       string               `json:"winner_campaign,omitempty"`
	Standings            []MultiStartStanding `json:"standings,omitempty"`
	UpdatedAt            string               `json:"updated_at"`
}

// DefaultParallelStructureSeeds returns operator- and chip-agnostic orthogonal parallelization strategies.
func DefaultParallelStructureSeeds() []string {
	return []string{
		"[Structure A: Output-Chunk Parallel + Dynamic Reduction Loop] Parallelize across independent output/sequence/head tiles; inside each program accumulate along the reduction/K dimension using a dynamic range loop (for k0 in range(0, K, BLOCK_K): with BLOCK_K=32 or 64, num_stages=1 if registers are tight). Keep a single accumulator live and avoid tl.static_range on K loops.",
		"[Structure B: Split-Reduction / Sequential Two-Phase Decomposition] Split the reduction axis across programs (split-K / split-chunk with lightweight merge) OR separate multi-step matrix/recurrence phases into sequential dynamic loops or two kernels so wide operand tiles and multiple large accumulators are never simultaneously live.",
		"[Structure C: 1D Feature/Head-Sharded or Persistent Tile Layout] Shard work along feature/head slices or persistent 1D task blocks to maximize shared-input reuse across L2/shared memory, dynamically skipping invalid variable-length regions on device while keeping register spills at 0.",
		"[Structure D: High-Occupancy Compact Register-Bounded Tile] Prefer smaller tile dimensions and bounded register count to cross occupancy cliffs (>=2 waves per execution unit) with explicit-stride coalesced memory accesses and dynamic reduction loops.",
	}
}

// ResolveStartStructures returns n structure seeds, overriding defaults wherever custom[i] is non-empty.
func ResolveStartStructures(n int, custom []string) []string {
	if n <= 0 {
		return nil
	}
	defaults := DefaultParallelStructureSeeds()
	out := make([]string, n)
	for i := 0; i < n; i++ {
		if i < len(custom) && strings.TrimSpace(custom[i]) != "" {
			out[i] = strings.TrimSpace(custom[i])
			continue
		}
		out[i] = defaults[i%len(defaults)]
	}
	return out
}

func multiStartPlanPath(root, campaignID string) string {
	return filepath.Join(root, campaignID, multiStartPlanFilename)
}

func saveMultiStartPlan(root string, plan MultiStartPlan) error {
	if strings.TrimSpace(root) == "" || strings.TrimSpace(plan.ParentCampaign) == "" {
		return nil
	}
	plan.Schema = "karsi-multi-start-plan/v1"
	plan.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	b, err := json.MarshalIndent(plan, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(multiStartPlanPath(root, plan.ParentCampaign), append(b, '\n'), 0o644)
}

func saveMultiStartPlanMirrors(root string, plan MultiStartPlan) error {
	if err := saveMultiStartPlan(root, plan); err != nil {
		return err
	}
	if strings.TrimSpace(root) == "" || plan.WinnerCampaign == "" || plan.WinnerCampaign == plan.ParentCampaign {
		return nil
	}
	plan.Schema = "karsi-multi-start-plan/v1"
	plan.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	b, err := json.MarshalIndent(plan, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(multiStartPlanPath(root, plan.WinnerCampaign), append(b, '\n'), 0o644)
}

type salvagedSiblingSpecialist struct {
	ID              string
	Source          string
	SourceSHA256    string
	Path            string
	CaseLatenciesUs map[int]float64
	geomean         float64
}

func normalizedCaseSet(cases []int) []int {
	if len(cases) == 0 {
		return nil
	}
	out := slices.Clone(cases)
	slices.Sort(out)
	return slices.Compact(out)
}

func isSynthesizableSubmissionVerdict(sub store.Submission, numCases int) bool {
	v := resultVerdict(sub)
	okTop := v == "GAIN" || v == "PASS_FASTER" || v == "PASS_SLOWER_ON_TAIL" ||
		v == "PASS_SLOWER_THAN_PARENT" || v == "PASS_SLOWER" || v == "REGRESSION_VS_PARENT" ||
		((v == "REGRESSION" || v == "NOISY" || v == "INCONCLUSIVE") && isCorrectMixedScoreResult(sub.ResultJSON, numCases))
	if !okTop {
		return false
	}
	var doc struct {
		Stage              string `json:"stage"`
		CornerChecksPassed *bool  `json:"corner_checks_passed"`
		Cases              []struct {
			Verdict string `json:"verdict"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(sub.ResultJSON), &doc) == nil {
		if doc.CornerChecksPassed != nil && !*doc.CornerChecksPassed {
			return false
		}
		switch doc.Stage {
		case "T0", "T1_MICRO", "lint", "lock", "compile", "check", "corner_check", "oracle", "post_bench_replay", "sanitizer", "stateful_integrity":
			return false
		}
		for _, c := range doc.Cases {
			switch verify.CanonicalVerdict(c.Verdict, "") {
			case "INCORRECT", "CHECK_MEASUREMENT", "SUSPICIOUS_TOO_FAST", "UNCHANGED_BINARY", "SANITIZER_ERROR":
				return false
			}
		}
	}
	return true
}

// collectMultiStartSiblingSpecialists harvests verified paired-T2 PurposeScore candidates from
// un-tampered sibling starts of the same MultiStart plan so eliminated branches can still
// contribute complementary shape specialists to bucket-router synthesis.
func (s *CampaignService) collectMultiStartSiblingSpecialists(ctx context.Context, o *openCampaign, cases []int, ext string) []salvagedSiblingSpecialist {
	if s == nil || o == nil || o.DB == nil {
		return nil
	}
	plan, ok := LoadMultiStartPlan(s.Root, o.ID)
	if !ok || len(plan.Campaigns) < 2 {
		return nil
	}
	wantBaseSHA := strings.TrimSpace(o.contract.BaselineSHA256)
	wantCases := normalizedCaseSet(cases)
	wantExt := strings.ToLower(strings.TrimSpace(ext))
	if wantBaseSHA == "" || len(wantCases) < 2 || wantExt == "" {
		return nil
	}
	wantArch := verify.CanonicalArchTag(campaignArchName(o.spec.Optimize))

	byCanon := make(map[string]salvagedSiblingSpecialist)
	for _, sibID := range plan.Campaigns {
		if sibID == "" || sibID == o.ID {
			continue
		}
		sibCamp, err := o.DB.GetCampaign(ctx, sibID)
		if err != nil {
			continue
		}
		if sibCamp.CloseReason != nil && strings.Contains(*sibCamp.CloseReason, "seal_tampered") {
			continue
		}
		sibContract, err := o.DB.GetCampaignContract(ctx, sibID)
		if err != nil || strings.TrimSpace(sibContract.BaselineSHA256) != wantBaseSHA {
			continue
		}
		var sibSpec CampaignSpec
		if err := json.Unmarshal([]byte(sibContract.ConfigJSON), &sibSpec); err != nil {
			continue
		}
		sibCases := normalizedCaseSet(sibSpec.Optimize.Cases)
		if !slices.Equal(sibCases, wantCases) {
			continue
		}
		sibArch := verify.CanonicalArchTag(campaignArchName(sibSpec.Optimize))
		if (wantArch != "" || sibArch != "") && !verify.SameArch(wantArch, sibArch) {
			continue
		}
		sibDir := filepath.Join(s.Root, sibID)
		sibLedger, _, lerr := campaign.OpenLedger(ctx, o.DB, sibDir, sibID)
		if lerr != nil || sibLedger.VerifySealed(ctx) != nil {
			continue
		}
		subs, serr := o.DB.ListSubmissions(ctx, sibID, store.SubmissionDone)
		if serr != nil {
			continue
		}
		for _, sub := range subs {
			if sub.ZeroGPUT0 || sub.Purpose != campaign.PurposeScore || sub.Family == "bucket_router_synthesis" {
				continue
			}
			if !strings.EqualFold(strings.TrimSpace(sub.SourceExt), wantExt) {
				continue
			}
			if !submissionPassedCorrectness(sub) || !isSynthesizableSubmissionVerdict(sub, len(wantCases)) {
				continue
			}
			var subCases []int
			if strings.TrimSpace(sub.CasesJSON) != "" {
				if json.Unmarshal([]byte(sub.CasesJSON), &subCases) != nil {
					continue
				}
			}
			if len(subCases) == 0 {
				subCases = sibCases
			}
			if !slices.Equal(normalizedCaseSet(subCases), wantCases) {
				continue
			}
			lats := extractSubmissionCaseLatencies(sub.ResultJSON, wantCases)
			if len(lats) != len(wantCases) {
				continue
			}
			baseMap := extractScoreBaselineUs(sub.ResultJSON, wantCases)
			geo, geoOK := shardGeomean(wantCases, baseMap, lats)
			if !geoOK {
				// Without baseline latencies in ResultJSON, fall back to inverse geometric mean of latencies for dedup tie-breaking.
				var logSum float64
				for _, cid := range wantCases {
					logSum -= math.Log(lats[cid])
				}
				geo = math.Exp(logSum / float64(len(wantCases)))
			}

			srcPath := sibLedger.SourcePath(sub.SourceSHA256, sub.SourceExt)
			srcBytes, rerr := os.ReadFile(srcPath)
			var src string
			if rerr == nil {
				src = string(srcBytes)
			} else {
				srcPath = ""
				if ms, found, merr := o.DB.GetCampaignSource(ctx, sibID, sub.SourceSHA256); merr == nil && found {
					src = ms.Content
				} else {
					continue
				}
			}
			if hashContent(src) != sub.SourceSHA256 {
				continue
			}
			canon := patch.CanonicalCodeHash(src)
			cand := salvagedSiblingSpecialist{
				ID:              sibID + ":" + sub.ID,
				Source:          src,
				SourceSHA256:    sub.SourceSHA256,
				Path:            srcPath,
				CaseLatenciesUs: lats,
				geomean:         geo,
			}
			if prev, exists := byCanon[canon]; !exists || cand.geomean > prev.geomean {
				byCanon[canon] = cand
			}
		}
	}
	if len(byCanon) == 0 {
		return nil
	}
	out := make([]salvagedSiblingSpecialist, 0, len(byCanon))
	for _, v := range byCanon {
		out = append(out, v)
	}
	slices.SortFunc(out, func(a, b salvagedSiblingSpecialist) int {
		return strings.Compare(a.ID, b.ID)
	})
	return out
}

// LoadMultiStartPlan reads multi_start_plan.json from campaignID's directory if present.
func LoadMultiStartPlan(root, campaignID string) (MultiStartPlan, bool) {
	if strings.TrimSpace(root) == "" || strings.TrimSpace(campaignID) == "" {
		return MultiStartPlan{}, false
	}
	b, err := os.ReadFile(multiStartPlanPath(root, campaignID))
	if err != nil || len(b) == 0 {
		return MultiStartPlan{}, false
	}
	var plan MultiStartPlan
	if json.Unmarshal(b, &plan) != nil || len(plan.Campaigns) < 2 {
		return MultiStartPlan{}, false
	}
	return plan, true
}

func (s *CampaignService) tryExtendExistingCampaign(ctx context.Context, a tools.CampaignStartArgs) (any, bool, error) {
	db, err := s.openDBReadOnly()
	if err != nil {
		return nil, false, nil
	}
	c, cerr := db.GetCampaign(ctx, a.Campaign)
	_ = db.Close()
	if cerr != nil {
		return nil, false, nil
	}
	if c.State != "active" {
		return nil, true, fmt.Errorf("cannot extend budget of %s campaign %q", c.State, a.Campaign)
	}
	rw, err := s.openDB()
	if err != nil {
		return nil, true, err
	}
	defer rw.Close()
	secToMs := func(sec *int64) *int64 {
		if sec == nil {
			return nil
		}
		v := *sec * 1000
		return &v
	}
	if _, err := rw.ExtendCampaignBudget(ctx, a.Campaign, a.MaxSubmissions, secToMs(a.MaxGPUSeconds), secToMs(a.MaxWallSeconds)); err != nil {
		return nil, true, err
	}
	next, err := s.Next(ctx, tools.CampaignNextArgs{Campaign: a.Campaign})
	return next, true, err
}

func splitCampaignSpecList(raw string) []string {
	var out []string
	seen := make(map[string]bool)
	for _, tok := range strings.Split(raw, ",") {
		id := strings.TrimSpace(tok)
		if id != "" && !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	return out
}

func (s *CampaignService) cloneStartCampaign(
	ctx context.Context,
	db *store.DB,
	parentID string,
	childID string,
	parentContract store.CampaignContract,
	stage1Subs *int64,
	stage1GPUSec *int64,
	stage1WallSec *int64,
) error {
	rootAbs := s.Root
	if abs, aerr := filepath.Abs(s.Root); aerr == nil {
		rootAbs = abs
	}
	parentDir := filepath.Join(rootAbs, parentID)
	childDir := filepath.Join(rootAbs, childID)
	if err := os.MkdirAll(childDir, 0o755); err != nil {
		return err
	}
	var spec CampaignSpec
	if err := json.Unmarshal([]byte(parentContract.ConfigJSON), &spec); err != nil {
		return fmt.Errorf("parse parent config_json: %w", err)
	}
	spec.MultiStartParent = parentID
	ext := strings.ToLower(filepath.Ext(spec.Optimize.ControlPath))
	if ext == "" {
		ext = ".py"
	}
	baseSrc := filepath.Join(parentDir, "sources", parentContract.BaselineSHA256+ext)
	if _, err := os.Stat(baseSrc); err != nil {
		if ms, ok, merr := db.GetCampaignSource(ctx, parentID, parentContract.BaselineSHA256); merr == nil && ok {
			if err := proc.WriteFileAtomic(baseSrc, []byte(ms.Content), 0o644); err != nil {
				return err
			}
		} else {
			return fmt.Errorf("missing baseline source for parent %s: %w", parentID, err)
		}
	}
	sealedRows, err := db.ListSealedManifests(ctx, parentID)
	if err != nil {
		return err
	}
	var sealFiles []string
	parentBasePrefix := filepath.Clean(filepath.Join(parentDir, "sources")) + string(os.PathSeparator)
	for _, sm := range sealedRows {
		absPath := "/" + strings.TrimPrefix(filepath.Clean(filepath.FromSlash(sm.RelPath)), "/")
		if strings.HasPrefix(absPath, parentBasePrefix) {
			continue
		}
		if filepath.Clean(absPath) == filepath.Clean(store.VerifierRulesPathInDir(parentDir)) {
			dstRules := store.VerifierRulesPathInDir(childDir)
			if rb, rerr := os.ReadFile(absPath); rerr == nil {
				if werr := proc.WriteFileAtomic(dstRules, rb, 0o644); werr != nil {
					return werr
				}
				if absDst, aerr := filepath.Abs(dstRules); aerr == nil {
					spec.Optimize.VerifierRulesDir = childDir
					sealFiles = append(sealFiles, absDst)
				}
				continue
			}
		}
		if filepath.Clean(absPath) == filepath.Clean(filepath.Join(parentDir, "workloads.json")) {
			continue
		}
		if st, serr := os.Stat(absPath); serr == nil && st.Mode().IsRegular() {
			sealFiles = append(sealFiles, absPath)
		}
	}
	// Copy pre-inspected workloads.json if present so child skips redundant GPU inspection.
	parentWL := filepath.Join(parentDir, "workloads.json")
	childWL := filepath.Join(childDir, "workloads.json")
	hasWL := false
	if wb, rerr := os.ReadFile(parentWL); rerr == nil && len(wb) > 0 {
		if werr := proc.WriteFileAtomic(childWL, wb, 0o644); werr != nil {
			return werr
		}
		hasWL = true
		if absWL, aerr := filepath.Abs(childWL); aerr == nil {
			sealFiles = append(sealFiles, absWL)
		}
	}
	if len(sealFiles) == 0 {
		if strings.TrimSpace(spec.AdapterSpec) != "" {
			if absSpec, aerr := filepath.Abs(spec.AdapterSpec); aerr == nil {
				sealFiles = append(sealFiles, absSpec)
			}
		}
	}
	slices.Sort(sealFiles)
	sealFiles = slices.Compact(sealFiles)

	cfgBytes, err := json.Marshal(spec)
	if err != nil {
		return err
	}
	l, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID:                  childID,
		Dir:                 childDir,
		BaselinePath:        baseSrc,
		ConfigJSON:          string(cfgBytes),
		SealFiles:           sealFiles,
		HarnessVersionID:    parentContract.HarnessVersionID,
		SurfaceHash:         parentContract.SurfaceHash,
		VerifierRulesSHA256: parentContract.VerifierRulesSHA256,
		Budget: campaign.Budget{
			MaxSubmissions: stage1Subs,
			MaxGPUSeconds:  stage1GPUSec,
			MaxWallSeconds: stage1WallSec,
		},
	})
	if err != nil {
		return err
	}
	if hasWL {
		if absWL, aerr := filepath.Abs(childWL); aerr == nil {
			if serr := l.SealFiles(ctx, absWL); serr != nil {
				return serr
			}
		}
	}
	// Reuse parent's warmed baseline profile to avoid redundant GPU profiling at start.
	parentProf := filepath.Join(parentDir, "eval", "baseline-profile.txt")
	if pb, rerr := os.ReadFile(parentProf); rerr == nil && len(pb) > 0 {
		childProf := filepath.Join(childDir, "eval", "baseline-profile.txt")
		if werr := proc.WriteFileAtomic(childProf, pb, 0o644); werr != nil {
			return werr
		}
	}
	if werr := gateway.WriteRouteState(childDir, gateway.RouteState{
		Campaign:        childID,
		Phase:           "explore",
		RecommendedTier: "strong",
	}); werr != nil {
		recordEngineRSIFailure(ctx, db, childID, "gateway:write_route_state_failed", werr)
	}
	return nil
}

// PrepareMultiStart detects either an explicit comma-separated campaign list ("c1,c2,c3")
// or a single campaign configured with OptimizeConfig.MultiStart.Starts >= 2, returning the
// Stage-1 plan ready for parallel execution. Returns isMulti=false for ordinary single campaigns.
func (s *CampaignService) PrepareMultiStart(ctx context.Context, campaignSpecArg string) (MultiStartPlan, bool, error) {
	ids := splitCampaignSpecList(campaignSpecArg)
	if len(ids) > 1 {
		if len(ids) > maxMultiStarts {
			return MultiStartPlan{}, true, fmt.Errorf("multi-start supports at most %d parallel starts, got %d", maxMultiStarts, len(ids))
		}
		if existing, ok := LoadMultiStartPlan(s.Root, ids[0]); ok && slices.Equal(existing.Campaigns, ids) {
			return existing, true, nil
		}
		db, err := s.openDBReadOnly()
		if err != nil {
			return MultiStartPlan{}, true, err
		}
		defer db.Close()
		var custom []string
		var maxWallSec int64
		var maxSubs *int64
		var maxGPUSec *int64
		var baseContract store.CampaignContract
		for i, id := range ids {
			c, err := db.GetCampaign(ctx, id)
			if err != nil {
				return MultiStartPlan{}, true, err
			}
			if c.State != "active" {
				return MultiStartPlan{}, true, fmt.Errorf("multi-start campaign %q is %s (must be active)", id, c.State)
			}
			contract, err := db.GetCampaignContract(ctx, id)
			if err != nil {
				return MultiStartPlan{}, true, err
			}
			if i == 0 {
				baseContract = contract
				var spec CampaignSpec
				if json.Unmarshal([]byte(contract.ConfigJSON), &spec) == nil && spec.Optimize.MultiStart != nil {
					custom = spec.Optimize.MultiStart.Structures
				}
			} else if contract.BaselineSHA256 != baseContract.BaselineSHA256 ||
				contract.SurfaceHash != baseContract.SurfaceHash ||
				contract.VerifierRulesSHA256 != baseContract.VerifierRulesSHA256 {
				return MultiStartPlan{}, true, fmt.Errorf("multi-start campaign %q contract does not match %q", id, ids[0])
			}
			if contract.MaxWallMillis != nil {
				w := *contract.MaxWallMillis / 1000
				if w > maxWallSec {
					maxWallSec = w
				}
			}
			if contract.MaxSubmissions != nil {
				v := *contract.MaxSubmissions
				if maxSubs == nil || v > *maxSubs {
					cp := v
					maxSubs = &cp
				}
			}
			if contract.MaxGPUMillis != nil {
				g := *contract.MaxGPUMillis / 1000
				if maxGPUSec == nil || g > *maxGPUSec {
					cp := g
					maxGPUSec = &cp
				}
			}
		}
		plan := MultiStartPlan{
			ParentCampaign:       ids[0],
			Campaigns:            ids,
			Structures:           ResolveStartStructures(len(ids), custom),
			Stage1WallSeconds:    maxWallSec,
			Stage2WallSeconds:    maxWallSec,
			Stage1MaxSubmissions: maxSubs,
			Stage1MaxGPUSeconds:  maxGPUSec,
		}
		if maxSubs != nil {
			tot := (*maxSubs) * 2
			plan.TotalMaxSubmissions = &tot
		}
		if maxGPUSec != nil {
			tot := (*maxGPUSec) * 2
			plan.TotalMaxGPUSeconds = &tot
		}
		if err := saveMultiStartPlan(s.Root, plan); err != nil {
			return MultiStartPlan{}, true, err
		}
		return plan, true, nil
	}

	parentID := ""
	if len(ids) == 1 {
		parentID = ids[0]
	}
	if parentID == "" {
		return MultiStartPlan{}, false, nil
	}
	if existing, ok := LoadMultiStartPlan(s.Root, parentID); ok {
		return existing, true, nil
	}
	db, err := s.openDBReadOnly()
	if err != nil {
		return MultiStartPlan{}, false, nil
	}
	contract, cerr := db.GetCampaignContract(ctx, parentID)
	_ = db.Close()
	if cerr != nil {
		return MultiStartPlan{}, false, nil
	}
	var spec CampaignSpec
	if json.Unmarshal([]byte(contract.ConfigJSON), &spec) != nil || spec.Optimize.MultiStart == nil || spec.Optimize.MultiStart.Starts < 2 {
		return MultiStartPlan{}, false, nil
	}
	starts := min(maxMultiStarts, spec.Optimize.MultiStart.Starts)
	if contract.MaxWallMillis == nil && contract.MaxSubmissions == nil && contract.MaxGPUMillis == nil {
		return MultiStartPlan{}, true, fmt.Errorf("multi-start campaign %q requires max_wall_seconds, max_submissions, or max_gpu_seconds to split stage budgets", parentID)
	}

	var stage1WallSec, stage2WallSec int64
	var stage1WallPtr *int64
	if contract.MaxWallMillis != nil {
		totalWall := max(int64(2), *contract.MaxWallMillis/1000)
		stage1WallSec = totalWall / 2
		stage2WallSec = totalWall - stage1WallSec
		stage1WallPtr = &stage1WallSec
	}
	var stage1SubsPtr, totalSubsPtr *int64
	if contract.MaxSubmissions != nil {
		total := *contract.MaxSubmissions
		cpTotal := total
		totalSubsPtr = &cpTotal
		s1 := max(int64(1), total/2)
		stage1SubsPtr = &s1
	}
	var stage1GPUPtr, totalGPUPtr *int64
	if contract.MaxGPUMillis != nil {
		totalGPU := max(int64(1), *contract.MaxGPUMillis/1000)
		cpTotal := totalGPU
		totalGPUPtr = &cpTotal
		s1 := max(int64(1), totalGPU/2)
		stage1GPUPtr = &s1
	}

	// Warm workload inspection and baseline profile once on the parent before cloning siblings.
	s.WarmBaselineProfile(ctx, parentID)
	rw, err := s.openDB()
	if err != nil {
		return MultiStartPlan{}, true, err
	}
	defer rw.Close()
	if cfg, closeAll, cerr := s.Connect(spec); cerr == nil {
		if ierr := inspectOnce(ctx, rw, parentID, cfg, filepath.Join(s.Root, parentID)); ierr != nil {
			recordEngineRSIFailure(ctx, rw, parentID, "multistart:inspect_once_failed", ierr)
		}
		closeAll()
	}
	// Reload contract after optional inspection and slice parent into Stage 1.
	// Offset parent's Stage-1 wall ceiling by time already spent before Stage-1 starts (gap + warmup)
	// so all starts receive a full, fair Stage1WallSeconds window.
	var s1WallMs, s1GPUMs *int64
	if stage1WallPtr != nil {
		parentElapsedMs := int64(0)
		if u, uerr := rw.GetCampaignUsage(ctx, parentID); uerr == nil && u.WallMillis > 0 {
			parentElapsedMs = u.WallMillis
		}
		ms := parentElapsedMs + *stage1WallPtr*1000
		s1WallMs = &ms
	}
	if stage1GPUPtr != nil {
		ms := *stage1GPUPtr * 1000
		s1GPUMs = &ms
	}
	if _, err := rw.ExtendCampaignBudget(ctx, parentID, stage1SubsPtr, s1GPUMs, s1WallMs); err != nil {
		return MultiStartPlan{}, true, fmt.Errorf("slice parent %s into stage 1: %w", parentID, err)
	}
	contract, err = rw.GetCampaignContract(ctx, parentID)
	if err != nil {
		return MultiStartPlan{}, true, err
	}

	campaigns := make([]string, 0, starts)
	campaigns = append(campaigns, parentID)
	for i := 2; i <= starts; i++ {
		childID := multiStartChildID(parentID, i)
		existingCamp, gerr := rw.GetCampaign(ctx, childID)
		if gerr != nil {
			if !errors.Is(gerr, sql.ErrNoRows) && !strings.Contains(gerr.Error(), "does not exist") {
				return MultiStartPlan{}, true, fmt.Errorf("lookup start %s: %w", childID, gerr)
			}
			if err := s.cloneStartCampaign(ctx, rw, parentID, childID, contract, stage1SubsPtr, stage1GPUPtr, stage1WallPtr); err != nil {
				return MultiStartPlan{}, true, fmt.Errorf("clone start %s: %w", childID, err)
			}
		} else {
			if err := verifyMultiStartMember(ctx, rw, parentID, contract, childID, existingCamp, true); err != nil {
				return MultiStartPlan{}, true, err
			}
		}
		campaigns = append(campaigns, childID)
	}

	plan := MultiStartPlan{
		ParentCampaign:       parentID,
		Campaigns:            campaigns,
		Structures:           ResolveStartStructures(starts, spec.Optimize.MultiStart.Structures),
		Stage1WallSeconds:    stage1WallSec,
		Stage2WallSeconds:    stage2WallSec,
		Stage1MaxSubmissions: stage1SubsPtr,
		TotalMaxSubmissions:  totalSubsPtr,
		Stage1MaxGPUSeconds:  stage1GPUPtr,
		TotalMaxGPUSeconds:   totalGPUPtr,
		AutoCloned:           true,
	}
	if err := saveMultiStartPlan(s.Root, plan); err != nil {
		return MultiStartPlan{}, true, err
	}
	return plan, true, nil
}

func computeMultiStartStanding(ctx context.Context, db *store.DB, campaignID, structure string) (MultiStartStanding, error) {
	st := MultiStartStanding{
		Campaign:         campaignID,
		Structure:        structure,
		BestScoreSpeedup: 1.0,
		BestQuickSpeedup: 1.0,
		EffectiveSpeedup: 1.0,
	}
	subs, err := db.ListSubmissions(ctx, campaignID, "")
	if err != nil {
		return st, err
	}
	var bestScoreID, bestQuickID string
	var bestScoreSpills, bestQuickSpills int
	for _, sub := range subs {
		if !sub.Terminal() || sub.State != store.SubmissionDone || sub.ZeroGPUT0 {
			continue
		}
		if sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
			continue
		}
		st.Evaluations++
		var doc struct {
			Verdict           string  `json:"verdict"`
			Accepted          bool    `json:"accepted"`
			AllCases          bool    `json:"all_cases"`
			GeomeanSpeedup    float64 `json:"geomean_speedup"`
			ObjectiveSpeedup  float64 `json:"objective_speedup"`
			GainVsBaselinePct float64 `json:"gain_vs_baseline_pct"`
			NSpills           int     `json:"n_spills"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &doc) != nil {
			continue
		}
		spd := doc.GeomeanSpeedup
		if spd <= 0 && doc.ObjectiveSpeedup > 0 {
			spd = doc.ObjectiveSpeedup
		}
		if spd <= 0 && doc.GainVsBaselinePct > 0 && doc.GainVsBaselinePct < 100 {
			spd = 100.0 / (100.0 - doc.GainVsBaselinePct)
		}
		verdict := strings.ToUpper(strings.TrimSpace(doc.Verdict))
		if sub.Purpose == campaign.PurposeScore && (doc.Accepted || verdict == "GAIN") && spd > st.BestScoreSpeedup {
			st.BestScoreSpeedup = round3(spd)
			bestScoreID = sub.ID
			bestScoreSpills = doc.NSpills
		}
		if sub.Purpose == campaign.PurposeQuick && doc.AllCases &&
			(verdict == "PASS_FASTER" || (verdict == "PASS_SLOWER_ON_TAIL" && spd >= 1.05)) &&
			spd > st.BestQuickSpeedup {
			st.BestQuickSpeedup = round3(spd)
			bestQuickID = sub.ID
			bestQuickSpills = doc.NSpills
		}
	}
	st.EffectiveSpeedup = st.BestScoreSpeedup
	st.BestID = bestScoreID
	st.BestSpills = bestScoreSpills
	if st.BestQuickSpeedup > 1.02 {
		if qAdj := round3(0.98 * st.BestQuickSpeedup); qAdj > st.EffectiveSpeedup {
			st.EffectiveSpeedup = qAdj
			st.BestID = bestQuickID
			st.BestSpills = bestQuickSpills
		}
	}
	return st, nil
}

// selectMultiStartWinner ranks Stage-1 standings: effective speedup (0.005 tie margin),
// then official score speedup, then fewer register spills (0 preferred), then more evaluations,
// then original start order.
func selectMultiStartWinner(standings []MultiStartStanding) int {
	bestIdx := 0
	for i := 1; i < len(standings); i++ {
		a, b := standings[i], standings[bestIdx]
		diff := a.EffectiveSpeedup - b.EffectiveSpeedup
		switch {
		case diff > 0.005:
			bestIdx = i
		case math.Abs(diff) <= 0.005:
			if a.BestScoreSpeedup > b.BestScoreSpeedup+0.005 {
				bestIdx = i
			} else if math.Abs(a.BestScoreSpeedup-b.BestScoreSpeedup) <= 0.005 {
				if a.BestSpills < b.BestSpills {
					bestIdx = i
				} else if a.BestSpills == b.BestSpills && a.Evaluations > b.Evaluations {
					bestIdx = i
				}
			}
		}
	}
	return bestIdx
}

func multiStartChildID(parentID string, startIdx int) string {
	suffix := fmt.Sprintf("-s%d", startIdx)
	childID := parentID + suffix
	if len(childID) <= 64 {
		return childID
	}
	h := hashContent(parentID)[:8]
	prefixLen := 64 - len(suffix) - 1 - len(h)
	if prefixLen < 1 {
		prefixLen = 1
	}
	return fmt.Sprintf("%s-%s%s", parentID[:min(prefixLen, len(parentID))], h, suffix)
}

func verifyMultiStartMember(
	ctx context.Context,
	db *store.DB,
	parentID string,
	parentContract store.CampaignContract,
	childID string,
	childCamp store.Campaign,
	requireOwned bool,
) error {
	if childCamp.State != "active" {
		return fmt.Errorf("multi-start campaign %q is %s (must be active)", childID, childCamp.State)
	}
	childContract, err := db.GetCampaignContract(ctx, childID)
	if err != nil {
		return fmt.Errorf("multi-start campaign %q contract lookup: %w", childID, err)
	}
	if childContract.BaselineSHA256 != parentContract.BaselineSHA256 ||
		childContract.SurfaceHash != parentContract.SurfaceHash ||
		childContract.VerifierRulesSHA256 != parentContract.VerifierRulesSHA256 {
		return fmt.Errorf("multi-start campaign %q does not share parent %q contract", childID, parentID)
	}
	var childSpec CampaignSpec
	if err := json.Unmarshal([]byte(childContract.ConfigJSON), &childSpec); err != nil {
		return fmt.Errorf("multi-start campaign %q has unreadable config: %w", childID, err)
	}
	if (requireOwned || childSpec.MultiStartParent != "") && childSpec.MultiStartParent != parentID {
		return fmt.Errorf("multi-start campaign %q belongs to parent %q, not %q", childID, childSpec.MultiStartParent, parentID)
	}
	return nil
}

// SettleStage1AndExtendWinner drains in-flight Stage-1 submissions, picks the winning start,
// abandons losers without confirmation re-tests, and extends the winner's ledger budget in place
// for Stage 2.
func (s *CampaignService) SettleStage1AndExtendWinner(ctx context.Context, plan MultiStartPlan) (MultiStartPlan, error) {
	if len(plan.Campaigns) < 2 {
		return plan, errors.New("multi-start plan needs at least 2 campaigns")
	}
	drainCtx := context.WithoutCancel(ctx)
	parentID := strings.TrimSpace(plan.ParentCampaign)
	if parentID == "" {
		parentID = plan.Campaigns[0]
	}
	preDB, err := s.openDBReadOnly()
	if err != nil {
		return plan, err
	}
	parentContract, err := preDB.GetCampaignContract(drainCtx, parentID)
	if err != nil {
		_ = preDB.Close()
		return plan, fmt.Errorf("multi-start parent %q contract: %w", parentID, err)
	}
	for _, cid := range plan.Campaigns {
		c, cerr := preDB.GetCampaign(drainCtx, cid)
		if cerr != nil {
			_ = preDB.Close()
			return plan, fmt.Errorf("multi-start member %q: %w", cid, cerr)
		}
		if cid == parentID {
			if c.State != "active" {
				_ = preDB.Close()
				return plan, fmt.Errorf("multi-start parent %q is %s (must be active)", cid, c.State)
			}
			continue
		}
		if verr := verifyMultiStartMember(drainCtx, preDB, parentID, parentContract, cid, c, plan.AutoCloned); verr != nil {
			_ = preDB.Close()
			return plan, verr
		}
	}
	_ = preDB.Close()
	drainDeadline := time.Now().Add(maxStage1DrainSeconds * time.Second)
	drainErrs := make(map[string]error)
	for _, cid := range plan.Campaigns {
		o, closeDB, err := s.open(drainCtx, cid)
		if err != nil {
			drainErrs[cid] = err
			continue
		}
		_, waiting, err := o.awaitConfirm(drainCtx, max(time.Duration(0), time.Until(drainDeadline)))
		closeDB()
		if err != nil {
			drainErrs[cid] = err
		} else if len(waiting) > 0 {
			fmt.Fprintf(os.Stderr, "warning: multi-start %s is judged without %v, which did not end in %ds\n", cid, waiting, maxStage1DrainSeconds)
		}
	}

	db, err := s.openDB()
	if err != nil {
		return plan, err
	}
	standings := make([]MultiStartStanding, 0, len(plan.Campaigns))
	for i, cid := range plan.Campaigns {
		structure := ""
		if i < len(plan.Structures) {
			structure = plan.Structures[i]
		}
		// Abandoning a start is final, so do not judge one whose results could not be collected.
		if derr := drainErrs[cid]; derr != nil {
			subs, lerr := db.ListSubmissions(drainCtx, cid, "")
			if lerr != nil || slices.ContainsFunc(subs, func(sub store.Submission) bool { return !sub.Terminal() }) {
				_ = db.Close()
				return plan, fmt.Errorf("multi-start %s has unfinished submissions that could not be collected; no start was abandoned: %w", cid, errors.Join(derr, lerr))
			}
		}
		st, serr := computeMultiStartStanding(drainCtx, db, cid, structure)
		if serr != nil {
			_ = db.Close()
			return plan, serr
		}
		standings = append(standings, st)
	}
	winIdx := selectMultiStartWinner(standings)
	standings[winIdx].Winner = true
	winnerID := standings[winIdx].Campaign
	plan.WinnerCampaign = winnerID
	plan.Standings = standings

	// Extend winner in place before abandoning losers.
	contract, err := db.GetCampaignContract(drainCtx, winnerID)
	if err != nil {
		_ = db.Close()
		return plan, err
	}
	usage, err := db.GetCampaignUsage(drainCtx, winnerID)
	if err != nil {
		_ = db.Close()
		return plan, err
	}
	var nextWallMs *int64
	if plan.Stage2WallSeconds > 0 {
		baseWall := usage.WallMillis
		if contract.MaxWallMillis != nil && *contract.MaxWallMillis > baseWall {
			baseWall = *contract.MaxWallMillis
		}
		v := baseWall + plan.Stage2WallSeconds*1000
		nextWallMs = &v
	}
	var nextSubs *int64
	if plan.TotalMaxSubmissions != nil {
		v := *plan.TotalMaxSubmissions
		if usage.Submissions >= v {
			v = usage.Submissions + max(int64(4), *plan.TotalMaxSubmissions/2)
		}
		if contract.MaxSubmissions != nil && *contract.MaxSubmissions > v {
			v = *contract.MaxSubmissions
		}
		nextSubs = &v
	}
	var nextGPUMs *int64
	if plan.TotalMaxGPUSeconds != nil {
		v := *plan.TotalMaxGPUSeconds * 1000
		if usage.GPUMillis >= v {
			v = usage.GPUMillis + (*plan.TotalMaxGPUSeconds/2)*1000
		}
		if contract.MaxGPUMillis != nil && *contract.MaxGPUMillis > v {
			v = *contract.MaxGPUMillis
		}
		nextGPUMs = &v
	}
	if _, err := db.ExtendCampaignBudget(drainCtx, winnerID, nextSubs, nextGPUMs, nextWallMs); err != nil {
		_ = db.Close()
		return plan, fmt.Errorf("extend winner %s budget: %w", winnerID, err)
	}
	_ = db.Close()

	// Abandon losing starts cleanly with zero confirmation GPU cost.
	for i, cid := range plan.Campaigns {
		if i == winIdx {
			continue
		}
		if _, ferr := s.Finish(drainCtx, tools.CampaignFinishArgs{
			Campaign: cid,
			Stop:     true,
			Abandon:  true,
		}); ferr != nil {
			fmt.Fprintf(os.Stderr, "warning: abandon losing start %s: %v\n", cid, ferr)
		}
	}
	if err := saveMultiStartPlanMirrors(s.Root, plan); err != nil {
		return plan, err
	}
	return plan, nil
}
