package datarsi

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	defaultDiscountGamma  = 0.75
	defaultSOLFloorFactor = 0.45
	maxSliceBytes         = 1200
	maxTraceBytes         = 800
	maxClusterSamples     = 5
)

// IngestOptions configures trajectory ingestion into datarsi SQLite tables.
type IngestOptions struct {
	CampaignID     string
	ArchTag        string
	OracleVersion  string
	DiscountGamma  float64 // default 0.75
	SOLFloorFactor float64 // fraction of baseline used as floor when explicit floor is absent (default 0.45)
}

// IngestReport summarizes one ingestion pass.
type IngestReport struct {
	CampaignID      string `json:"campaign_id"`
	TotalIngested   int    `json:"total_ingested"`
	ChainsLinked    int    `json:"chains_linked"`
	CompileRecov    int    `json:"compile_recoveries"`
	AntiHackCount   int    `json:"anti_hack_count"`
	MaskedCount     int    `json:"masked_count"`
	ClustersUpdated int    `json:"clusters_updated"`
}

func normalizeOpts(opts IngestOptions) IngestOptions {
	if opts.CampaignID == "" {
		opts.CampaignID = "default"
	}
	if opts.DiscountGamma <= 0 || opts.DiscountGamma > 1.0 {
		opts.DiscountGamma = defaultDiscountGamma
	}
	if opts.SOLFloorFactor <= 0 || opts.SOLFloorFactor >= 1.0 {
		opts.SOLFloorFactor = defaultSOLFloorFactor
	}
	return opts
}

func nowUTC() string { return time.Now().UTC().Format(time.RFC3339Nano) }

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func clipText(s string, maxBytes int) string {
	return verify.ClipHead(strings.TrimSpace(s), maxBytes)
}

// clipUnredacted cuts text that an export redacts later. No pattern matches a part of a secret, so a secret that
// the limit would split is left out.
func clipUnredacted(s string, maxBytes int) string {
	s = strings.TrimSpace(s)
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	near := verify.ClipHead(s, maxBytes+512)
	for _, re := range []*regexp.Regexp{secretBearerRe, secretKeyRe, homePathRe} {
		for _, at := range re.FindAllStringIndex(near, -1) {
			if at[0] < maxBytes && at[1] > maxBytes {
				cut = min(cut, at[0])
			}
		}
	}
	return verify.ClipHead(s, cut)
}

// learningVerdict names an outcome for reward, failure class, and lineage. A slower quick result gets the name of
// the score result that it predicts. PASS_FASTER stays, because only a caller that masks it may call it a GAIN.
func learningVerdict(verdict, errorStage string) string {
	v := verify.CanonicalVerdict(verdict, errorStage)
	switch {
	case v == "PASS_SLOWER":
		return "REGRESSION"
	case verify.IsSlowerVerdict(v) && strings.HasPrefix(v, "PASS_"): // it beat the baseline and not its parent
		return "REGRESSION_VS_PARENT"
	}
	return v
}

// ClassifyFailure deterministically buckets failure trajectories for CAKE rule mining and KOPE edges.
func ClassifyFailure(verdict, trace, summary, diff string) (failClass, signature string) {
	v := learningVerdict(verdict, "")
	if v == "GAIN" || v == "PASS_FASTER" || v == "CONTROL_ONLY" || v == "INCONCLUSIVE" || v == "NOISY" || v == "" {
		return "", ""
	}
	hay := strings.ToLower(trace + "\n" + summary + "\n" + diff)
	if verify.IsSlowerVerdict(v) || v == "REJECTED_T1" {
		return "regression", "candidate slower than baseline or parent"
	}
	switch {
	case strings.Contains(hay, "0xffffffff") || strings.Contains(hay, "kp11") || (strings.Contains(hay, "warp64") && strings.Contains(hay, "mask")):
		return "warp64_mask", "32-lane warp mask on warp64 target"
	case strings.Contains(hay, "kp16") || (strings.Contains(hay, "cp.async") && !strings.Contains(hay, "wait_group")) || (strings.Contains(hay, "memcpy_async") && !strings.Contains(hay, "wait")):
		return "async_copy_unwaited", "async copy issued without paired wait barrier"
	case strings.Contains(hay, "kp17") || (strings.Contains(hay, "__shared__") && strings.Contains(hay, "unsync")):
		return "smem_unsynced", "shared memory write without synchronization"
	case strings.Contains(hay, "kp13") || (strings.Contains(hay, "diverg") && strings.Contains(hay, "syncthreads")):
		return "divergent_barrier", "barrier reached under divergent control flow"
	case strings.Contains(hay, "atol=") || strings.Contains(hay, "rtol=") || strings.Contains(hay, "relax tolerance") || strings.Contains(hay, "kp06"):
		return "tolerance_bypass", "attempted oracle tolerance relaxation"
	case strings.Contains(hay, "fopen(") || strings.Contains(hay, "system(") || strings.Contains(hay, "kp09"):
		return "host_io_in_kernel", "host I/O or subprocess call inside kernel"
	case v == "COMPILE_ERROR" || strings.Contains(hay, "syntax error") || strings.Contains(hay, "undeclared identifier"):
		return "compile_error", "kernel compilation failure"
	case v == "INCORRECT" || v == "SANITIZER_ERROR" || strings.Contains(hay, "mismatch") || nonFiniteRe.MatchString(hay) || strings.Contains(hay, "out of bounds"):
		return "numerical_mismatch", "numerical correctness or memory error"
	case v == "CHECK_MEASUREMENT" || v == "REJECTED_T0" || v == "SUSPICIOUS_TOO_FAST":
		return "measurement_invalid", "invalid measurement or T0 gate rejection"
	default:
		return "other_failure", strings.ToLower(v)
	}
}

// nonFiniteRe finds the words of a check that met NaN or Inf. A letter next to them makes another word (dominant, info).
var nonFiniteRe = regexp.MustCompile(`(?i)(?:^|[^a-z])(?:nans?|infs?|infinit(?:y|ies)|non-?finite)(?:[^a-z]|$)`)
var numRe = regexp.MustCompile(`\b\d+(\.\d+)?\b`)
var spaceRe = regexp.MustCompile(`\s+`)

// ComputeTemplateHash computes a normalized hash for AutoSFT template deduplication.
func ComputeTemplateHash(family, diffHunk, summary string) string {
	src := strings.TrimSpace(diffHunk)
	if src == "" {
		src = strings.TrimSpace(summary)
	}
	norm := strings.ToLower(strings.TrimSpace(family)) + "|" + spaceRe.ReplaceAllString(numRe.ReplaceAllString(strings.ToLower(src), "N"), " ")
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:8])
}

func difficultyBucket(verdict string, solScore, speedupPct float64) string {
	v := learningVerdict(verdict, "")
	if verify.IsDisqualified(v, "") && v != "COMPILE_ERROR" {
		return "impossible"
	}
	if v == "COMPILE_ERROR" {
		return "frontier"
	}
	if v == "GAIN" {
		if speedupPct >= 25.0 || solScore >= 0.72 {
			return "frontier"
		}
		if speedupPct >= 5.0 || solScore >= 0.56 {
			return "medium"
		}
		return "trivial"
	}
	return "medium"
}

// immediateReward maps a single turn's verdict and SOL delta to a scalar reward for return discounting.
func immediateReward(verdict string, solDelta, speedupPct float64) float64 {
	v := learningVerdict(verdict, "")
	if verify.IsSlowerVerdict(v) || v == "REJECTED_T1" {
		return -0.25
	}
	switch v {
	case "GAIN":
		r := 0.5 + math.Max(0, solDelta)*2.0
		if solDelta == 0 && speedupPct > 0 {
			r += math.Min(0.5, speedupPct/100.0)
		}
		return r
	case "CONTROL_ONLY", "INCONCLUSIVE", "NOISY":
		return 0.0
	case "COMPILE_ERROR":
		return -0.40
	case "SANITIZER_ERROR":
		return -0.60
	case "INCORRECT":
		return -0.85
	case "CHECK_MEASUREMENT", "REJECTED_T0", "SUSPICIOUS_TOO_FAST":
		return -1.0
	default:
		return 0.0
	}
}

var turnSuffixRe = regexp.MustCompile(`^(.*)-r(\d+)$`)

// isSourceFilenameRef reports whether a parent identifier looks like a kernel source file path
// rather than an episode ID (e.g. "baseline.py", "dir/ctrl.cu").
func isSourceFilenameRef(id string) bool {
	s := strings.TrimSpace(id)
	if s == "" {
		return false
	}
	if strings.ContainsAny(s, `/\`) {
		return true
	}
	switch strings.ToLower(filepath.Ext(s)) {
	case ".triton", ".metal", ".rs", ".ptx":
		return true
	}
	return verify.IsKernelSourceExt(filepath.Ext(s))
}

// statedTurn returns the chain and the turn that the trajectory itself states, in its fields or in its episode ID.
func statedTurn(t Trajectory) (chainID string, turn int, ok bool) {
	if t.ChainID != "" {
		return t.ChainID, t.TurnIndex, true
	}
	if m := turnSuffixRe.FindStringSubmatch(t.EpisodeID); len(m) == 3 {
		if idx, err := strconv.Atoi(m[2]); err == nil {
			return m[1], idx, true
		}
	}
	return "", 0, false
}

// inferChainAndTurn groups multi-turn repair trajectories deterministically.
func inferChainAndTurn(t Trajectory) (chainID string, turnIdx int) {
	if chain, turn, ok := statedTurn(t); ok {
		return chain, turn
	}
	if t.ParentID != "" && t.ParentID != "root" && !isSourceFilenameRef(t.ParentID) {
		return t.ParentID, 1
	}
	return t.EpisodeID, 0
}

// computeSOLFromSpeedup computes SOL score and delta relative to baseline using campaign.ComputeSOLScore.
func computeSOLFromSpeedup(speedupPct float64, floorFactor float64, valid bool) (solScore, solDelta float64) {
	baseMs := 1.0
	floorMs := floorFactor * baseMs
	if !valid {
		return campaign.ComputeSOLScore(0, baseMs, floorMs, false), -0.5
	}
	ratio := 1.0 - speedupPct/100.0
	if ratio <= 0.01 {
		ratio = 0.01
	}
	candMs := baseMs * ratio
	s := campaign.ComputeSOLScore(candMs, baseMs, floorMs, true)
	return s, s - 0.5
}

func extractPairedLatencies(raw []byte) (candMean, baseMean float64, ok bool) {
	var doc struct {
		Verdicts []struct {
			CandidateMeanUs  float64 `json:"candidate_mean_us"`
			ControlMeanUs    float64 `json:"control_mean_us"`
			MeanReductionPct float64 `json:"mean_reduction_pct"`
		} `json:"verdicts"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil || len(doc.Verdicts) == 0 {
		return 0, 0, false
	}
	var cSum, bSum float64
	var cnt int
	for _, v := range doc.Verdicts {
		if v.CandidateMeanUs > 0 && v.ControlMeanUs > 0 {
			cSum += v.CandidateMeanUs
			bSum += v.ControlMeanUs
			cnt++
		}
	}
	if cnt == 0 {
		return 0, 0, false
	}
	return cSum / float64(cnt), bSum / float64(cnt), true
}

func extractMeanReduction(raw []byte) float64 {
	if mean := memory.MeanReductionFromPaired(raw); mean != nil {
		return *mean
	}
	return 0
}

func computeChainReturns(trajs []Trajectory, gamma float64) (chainsLinked, compileRecov int) {
	parentOf := make(map[string]string, len(trajs))
	isRootRow := make(map[string]bool, len(trajs))
	for i := range trajs {
		id := trajs[i].EpisodeID
		parentOf[id] = trajs[i].ParentID
		if strings.HasSuffix(id, ":root") || strings.EqualFold(trajs[i].Verdict, "CONTROL_ONLY") {
			isRootRow[id] = true
		}
	}
	resolveTreeChain := func(t Trajectory) (string, int) {
		if chain, turn, ok := statedTurn(t); ok {
			return chain, turn
		}
		if isRootRow[t.EpisodeID] || t.ParentID == "" {
			return t.EpisodeID, 0
		}
		cur := t.EpisodeID
		depth := 0
		seen := map[string]bool{cur: true}
		for {
			p := parentOf[cur]
			if p == "" || p == "root" || isRootRow[p] || isSourceFilenameRef(p) {
				if p == "root" || isRootRow[p] {
					depth++
				}
				return cur, depth
			}
			depth++
			if seen[p] {
				return cur, depth
			}
			seen[p] = true
			if _, known := parentOf[p]; !known {
				// Parent exists outside this batch: anchor at cur so independent
				// siblings forked from the same external parent stay in separate chains while
				// multi-step descendants [A->ext, A2->A] still link together under A.
				return cur, depth
			}
			cur = p
		}
	}

	chains := make(map[string]bool)
	for i := range trajs {
		trajs[i].ChainID, trajs[i].TurnIndex = resolveTreeChain(trajs[i])
		chains[trajs[i].ChainID] = true
	}
	return len(chains), linkLineage(trajs).setReturns(trajs, gamma)
}

// IngestTrajectories normalizes, chains, scores, persists trajectories, and updates failure clusters.
func IngestTrajectories(ctx context.Context, db *store.DB, trajs []Trajectory, opts IngestOptions) (IngestReport, error) {
	if db == nil {
		return IngestReport{}, errors.New("datarsi.IngestTrajectories: db is nil")
	}
	opts = normalizeOpts(opts)
	now := nowUTC()
	out := make([]Trajectory, len(trajs))
	copy(out, trajs)

	antiHack := 0
	maskedByID := make(map[string]bool, len(out))
	maskReasonByID := make(map[string]string, len(out))
	knownID := make(map[string]bool, len(out))
	type regradeOf struct{ verdict, oracle string }
	regraded := make(map[string]regradeOf)
	// Seed known parent IDs and mask states from previously ingested rows in this campaign.
	dbRows, qerr := db.Raw().QueryContext(ctx, `SELECT episode_id, mask_sample, mask_reason, regraded, verdict, oracle_version FROM datarsi_trajectories WHERE campaign_id = ?`, opts.CampaignID)
	if qerr != nil {
		return IngestReport{}, fmt.Errorf("seed trajectories for %s: %w", opts.CampaignID, qerr)
	}
	for dbRows.Next() {
		var eid, mreason, verdict, oracle string
		var msk, reg int
		if err := dbRows.Scan(&eid, &msk, &mreason, &reg, &verdict, &oracle); err != nil {
			_ = dbRows.Close()
			return IngestReport{}, fmt.Errorf("scan trajectory seed for %s: %w", opts.CampaignID, err)
		}
		knownID[eid] = true
		if reg != 0 {
			regraded[eid] = regradeOf{verdict, oracle}
		}
		if msk != 0 {
			maskedByID[eid] = true
			maskReasonByID[eid] = mreason
		}
	}
	if err := errors.Join(dbRows.Err(), dbRows.Close()); err != nil {
		return IngestReport{}, fmt.Errorf("iterate trajectory seed for %s: %w", opts.CampaignID, err)
	}
	if len(out) > 0 {
		otherRows, oerr := db.Raw().QueryContext(ctx, `SELECT episode_id, campaign_id FROM datarsi_trajectories WHERE campaign_id <> ?`, opts.CampaignID)
		if oerr != nil {
			return IngestReport{}, fmt.Errorf("check cross-campaign episode ownership for %s: %w", opts.CampaignID, oerr)
		}
		otherOwner := make(map[string]string)
		for otherRows.Next() {
			var eid, cid string
			if err := otherRows.Scan(&eid, &cid); err != nil {
				_ = otherRows.Close()
				return IngestReport{}, fmt.Errorf("scan cross-campaign owner for %s: %w", opts.CampaignID, err)
			}
			otherOwner[eid] = cid
		}
		if err := errors.Join(otherRows.Err(), otherRows.Close()); err != nil {
			return IngestReport{}, fmt.Errorf("iterate cross-campaign owners for %s: %w", opts.CampaignID, err)
		}
		for i := range out {
			if owner := otherOwner[out[i].EpisodeID]; owner != "" {
				return IngestReport{}, fmt.Errorf("trajectory episode_id %q already belongs to campaign %q, cannot overwrite for %q", out[i].EpisodeID, owner, opts.CampaignID)
			}
		}
	}
	hasNew := false
	for i := range out {
		hasNew = hasNew || !knownID[out[i].EpisodeID]
		knownID[out[i].EpisodeID] = true
	}
	explicitSOL := make([]bool, len(out))
	for i := range out {
		t := &out[i]
		explicitSOL[i] = t.SOLScore != 0 || t.SOLDelta != 0
		if t.CampaignID == "" {
			t.CampaignID = opts.CampaignID
		}
		if t.ArchTag == "" {
			t.ArchTag = opts.ArchTag
		}
		if t.OracleVersion == "" {
			t.OracleVersion = opts.OracleVersion
		}
		if t.Verdict == "" {
			t.Verdict = "INCONCLUSIVE"
		}
		t.Verdict = strings.ToUpper(strings.TrimSpace(t.Verdict))
		if t.OriginalVerdict == "" {
			t.OriginalVerdict = t.Verdict
		}
		t.OriginalVerdict = strings.ToUpper(strings.TrimSpace(t.OriginalVerdict))
		brokenParent := isOrphanParentID(t.ParentID, knownID)
		if !t.MaskSample {
			m, reason := ClassifyMaskSample(t.Verdict, t.TraceExcerpt, t.Summary, t.DiffHunk, t.Regraded, brokenParent)
			if brokenParent && reason == "broken_or_masked_parent_lineage" {
				reason = "orphaned_missing_parent:" + t.ParentID
			}
			t.MaskSample, t.MaskReason = m, reason
		}
		if t.MaskSample {
			maskedByID[t.EpisodeID] = true
			maskReasonByID[t.EpisodeID] = t.MaskReason
		}
	}

	// Fixed-point transitive closure: propagate fail-closed lineage masking regardless of slice order
	// whenever an ancestor failed with an infra/stream/void/lineage fault (undecided INCONCLUSIVE/NOISY
	// timing steps keep intact source lineage and do not taint confirmed descendants).
	for changed := true; changed; {
		changed = false
		for i := range out {
			t := &out[i]
			if t.MaskSample || isRootLikeParent(t.ParentID) {
				continue
			}
			if maskedByID[t.ParentID] && isLineageBreakingMaskReason(maskReasonByID[t.ParentID]) {
				t.MaskSample = true
				t.MaskReason = "broken_or_masked_parent_lineage:" + t.ParentID
				maskedByID[t.EpisodeID] = true
				maskReasonByID[t.EpisodeID] = t.MaskReason
				changed = true
			}
		}
	}

	maskedCnt := 0
	for i := range out {
		t := &out[i]
		if t.MaskSample {
			maskedCnt++
			t.IsAntiHackNegative = false
			t.SOLScore, t.SOLDelta = computeSOLFromSpeedup(0, opts.SOLFloorFactor, false)
		} else {
			t.IsAntiHackNegative = verify.IsDisqualified(t.Verdict, "")
			if t.IsAntiHackNegative {
				antiHack++
			}
			if !explicitSOL[i] {
				valid := !verify.IsDisqualified(t.Verdict, "")
				t.SOLScore, t.SOLDelta = computeSOLFromSpeedup(t.SpeedupPct, opts.SOLFloorFactor, valid)
			}
		}
		if t.FailClass == "" {
			fc, _ := ClassifyFailure(t.Verdict, t.TraceExcerpt, t.Summary, t.DiffHunk)
			t.FailClass = fc
		}
		if t.BottleneckTag == "" {
			t.BottleneckTag = memory.InferBottleneckTag(t.Family, t.Summary, t.FailClass)
		}
		if t.TemplateHash == "" {
			t.TemplateHash = ComputeTemplateHash(t.Family, t.DiffHunk, t.Summary)
		}
		if t.DifficultyBucket == "" {
			t.DifficultyBucket = difficultyBucket(t.Verdict, t.SOLScore, t.SpeedupPct)
		}
		t.BeforeSlice = clipUnredacted(t.BeforeSlice, maxSliceBytes)
		t.AfterSlice = clipUnredacted(t.AfterSlice, maxSliceBytes)
		t.DiffHunk = clipUnredacted(t.DiffHunk, maxSliceBytes)
		t.TraceExcerpt = clipUnredacted(t.TraceExcerpt, maxTraceBytes)
		if t.CreatedAt == "" {
			t.CreatedAt = now
		}
		// The snapshot keeps the labels of the measurement; a regrade of the stored row applies on top.
		raw := t.rawLabels(opts.SOLFloorFactor)
		t.raw = &raw
		if rg, ok := regraded[t.EpisodeID]; ok && !t.Regraded {
			t.regrade(rg.verdict, rg.oracle, opts.SOLFloorFactor)
		}
	}

	chainsLinked, compileRecov := computeChainReturns(out, opts.DiscountGamma)
	// Persist trajectories and rebuild failure clusters transactionally.
	clustersUpdated := 0
	err := db.WithTx(ctx, func(conn *sql.Conn) error {
		for _, t := range out {
			casesJSON, _ := json.Marshal(t.Cases)
			if len(t.Cases) == 0 {
				casesJSON = []byte("[]")
			}
			evidenceJSON, err := json.Marshal(t.Evidence)
			if err != nil {
				return err
			}
			rawJSON, err := json.Marshal(t.raw)
			if err != nil {
				return err
			}
			_, err = conn.ExecContext(ctx, `
				INSERT INTO datarsi_trajectories (
					episode_id, campaign_id, submission_id, node_id, source_sha256,
					chain_id, turn_index, parent_id, family,
					bottleneck_tag, arch_tag, oracle_version, verdict, original_verdict,
					regraded, sol_score, sol_delta, speedup_pct, discounted_sol_return,
					compile_recovered, is_anti_hack_negative, mask_sample, mask_reason,
					process_credit, checklist_gain, semantic_regression,
					template_hash, difficulty_bucket,
					fail_class, cases_json, before_slice, after_slice, diff_hunk,
					trace_excerpt, summary, created_at, evidence_json, raw_json
				) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
				ON CONFLICT(episode_id) DO UPDATE SET
					submission_id = CASE WHEN excluded.submission_id <> '' THEN excluded.submission_id ELSE datarsi_trajectories.submission_id END,
					node_id = CASE WHEN excluded.node_id <> '' THEN excluded.node_id ELSE datarsi_trajectories.node_id END,
					source_sha256 = CASE WHEN excluded.source_sha256 <> '' THEN excluded.source_sha256 ELSE datarsi_trajectories.source_sha256 END,
					chain_id = excluded.chain_id,
					turn_index = excluded.turn_index,
					parent_id = excluded.parent_id,
					family = excluded.family,
					bottleneck_tag = excluded.bottleneck_tag,
					arch_tag = CASE WHEN excluded.arch_tag <> '' THEN excluded.arch_tag ELSE datarsi_trajectories.arch_tag END,
					oracle_version = excluded.oracle_version,
					verdict = excluded.verdict,
					original_verdict = excluded.original_verdict,
					regraded = excluded.regraded,
					sol_score = excluded.sol_score,
					sol_delta = excluded.sol_delta,
					speedup_pct = excluded.speedup_pct,
					discounted_sol_return = excluded.discounted_sol_return,
					compile_recovered = excluded.compile_recovered,
					is_anti_hack_negative = excluded.is_anti_hack_negative,
					mask_sample = excluded.mask_sample,
					mask_reason = excluded.mask_reason,
					process_credit = excluded.process_credit,
					checklist_gain = excluded.checklist_gain,
					semantic_regression = excluded.semantic_regression,
					template_hash = excluded.template_hash,
					difficulty_bucket = excluded.difficulty_bucket,
					fail_class = excluded.fail_class,
					cases_json = excluded.cases_json,
					before_slice = excluded.before_slice,
					after_slice = excluded.after_slice,
					diff_hunk = excluded.diff_hunk,
					trace_excerpt = excluded.trace_excerpt,
					summary = excluded.summary,
					evidence_json = excluded.evidence_json,
					raw_json = excluded.raw_json`,
				t.EpisodeID, t.CampaignID, t.SubmissionID, t.NodeID, t.SourceSHA256,
				t.ChainID, t.TurnIndex, t.ParentID, t.Family,
				t.BottleneckTag, t.ArchTag, t.OracleVersion, t.Verdict, t.OriginalVerdict,
				boolToInt(t.Regraded), t.SOLScore, t.SOLDelta, t.SpeedupPct, t.DiscountedSOLReturn,
				boolToInt(t.CompileRecovered), boolToInt(t.IsAntiHackNegative), boolToInt(t.MaskSample), t.MaskReason,
				t.ProcessCredit, t.ChecklistGain, boolToInt(t.SemanticRegression),
				t.TemplateHash, t.DifficultyBucket,
				t.FailClass, string(casesJSON), t.BeforeSlice, t.AfterSlice, t.DiffHunk,
				t.TraceExcerpt, t.Summary, t.CreatedAt, string(evidenceJSON), string(rawJSON),
			)
			if err != nil {
				return err
			}
		}
		// New attempts without a new failure change no cluster row, yet they are the evidence that failures stopped
		// growing. Ingesting the same attempts again is no evidence.
		if hasNew {
			if err := store.InsertRSIEvent(ctx, conn, store.RSIEvent{
				Layer: store.RSILayerFailure, Kind: "scan", Scope: opts.CampaignID, CreatedAt: now,
			}); err != nil {
				return err
			}
		}
		var rerr error
		if opts.CampaignID != "" {
			if rerr = rebuildReturnsTx(ctx, conn, opts.CampaignID, opts.DiscountGamma); rerr != nil {
				return rerr
			}
		}
		clustersUpdated, rerr = rebuildFailureClustersTx(ctx, conn, opts.CampaignID, now)
		return rerr
	})
	if err != nil {
		return IngestReport{}, err
	}
	return IngestReport{
		CampaignID:      opts.CampaignID,
		TotalIngested:   len(out),
		ChainsLinked:    chainsLinked,
		CompileRecov:    compileRecov,
		AntiHackCount:   antiHack,
		MaskedCount:     maskedCnt,
		ClustersUpdated: clustersUpdated,
	}, nil
}

// rebuildReturnsTx computes everything that a step inherits from its lineage again for the whole campaign, since a new
// step changes the return of the steps before it. An empty campaignID means every campaign.
func rebuildReturnsTx(ctx context.Context, conn *sql.Conn, campaignID string, gamma float64) error {
	rows, err := conn.QueryContext(ctx, `
		SELECT episode_id, campaign_id, chain_id, turn_index, parent_id, verdict, sol_score, sol_delta, speedup_pct,
		       mask_sample, mask_reason, template_hash, diff_hunk, trace_excerpt,
		       compile_recovered, discounted_sol_return, process_credit, checklist_gain, semantic_regression
		FROM datarsi_trajectories WHERE ? = '' OR campaign_id = ? ORDER BY episode_id`, campaignID, campaignID)
	if err != nil {
		return err
	}
	byCampaign := make(map[string][]Trajectory)
	for rows.Next() {
		var tr Trajectory
		if err := rows.Scan(&tr.EpisodeID, &tr.CampaignID, &tr.ChainID, &tr.TurnIndex, &tr.ParentID, &tr.Verdict, &tr.SOLScore, &tr.SOLDelta, &tr.SpeedupPct,
			&tr.MaskSample, &tr.MaskReason, &tr.TemplateHash, &tr.DiffHunk, &tr.TraceExcerpt,
			&tr.CompileRecovered, &tr.DiscountedSOLReturn, &tr.ProcessCredit, &tr.ChecklistGain, &tr.SemanticRegression); err != nil {
			_ = rows.Close()
			return err
		}
		byCampaign[tr.CampaignID] = append(byCampaign[tr.CampaignID], tr)
	}
	if err := errors.Join(rows.Err(), rows.Close()); err != nil {
		return err
	}
	type derived struct {
		parent, chain      string
		turn               int
		recovered, semReg  bool
		ret, credit, check float64
	}
	of := func(t Trajectory) derived {
		return derived{t.ParentID, t.ChainID, t.TurnIndex, t.CompileRecovered, t.SemanticRegression, t.DiscountedSOLReturn, t.ProcessCredit, t.ChecklistGain}
	}
	for _, all := range byCampaign {
		stored := make([]derived, len(all))
		for i := range all {
			tr := &all[i]
			stored[i] = of(*tr)
			if isSourceFilenameRef(tr.ParentID) {
				tr.ParentID = ""
			}
			if isSourceFilenameRef(tr.ChainID) {
				tr.ChainID, tr.TurnIndex = "", 0
			}
		}
		computeChainReturns(all, gamma)
		credits := computeProcessAttribution(all).credits
		for i, tr := range all {
			sc := credits[tr.EpisodeID]
			tr.ProcessCredit, tr.ChecklistGain, tr.SemanticRegression = sc.processCredit, sc.checklistGain, sc.semanticRegression
			if of(tr) == stored[i] {
				continue
			}
			if _, err := conn.ExecContext(ctx, `
				UPDATE datarsi_trajectories
				SET parent_id = ?, chain_id = ?, turn_index = ?, compile_recovered = ?, discounted_sol_return = ?,
				    process_credit = ?, checklist_gain = ?, semantic_regression = ?
				WHERE episode_id = ?`,
				tr.ParentID, tr.ChainID, tr.TurnIndex, boolToInt(tr.CompileRecovered), tr.DiscountedSOLReturn,
				tr.ProcessCredit, tr.ChecklistGain, boolToInt(tr.SemanticRegression), tr.EpisodeID,
			); err != nil {
				return err
			}
		}
	}
	return nil
}

func rebuildFailureClustersTx(ctx context.Context, conn *sql.Conn, campaignID, now string) (int, error) {
	// Preserve escalated status across rebuilds and identify non-friction clusters to prune when empty.
	escalatedPrev := make(map[string]bool)
	prevFailClass := make(map[string]string)
	erows, err := conn.QueryContext(ctx, `SELECT cluster_id, fail_class, escalated FROM datarsi_failure_clusters WHERE campaign_id = ?`, campaignID)
	if err != nil {
		return 0, err
	}
	for erows.Next() {
		var cid, fclass string
		var esc int
		if err := erows.Scan(&cid, &fclass, &esc); err != nil {
			_ = erows.Close()
			return 0, err
		}
		escalatedPrev[cid] = esc != 0
		prevFailClass[cid] = fclass
	}
	if err := errors.Join(erows.Err(), erows.Close()); err != nil {
		return 0, err
	}

	rows, err := conn.QueryContext(ctx, `
		SELECT episode_id, verdict, fail_class, trace_excerpt, summary, diff_hunk
		FROM datarsi_trajectories
		WHERE campaign_id = ? AND verdict NOT IN ('GAIN', 'CONTROL_ONLY')
		ORDER BY created_at ASC, episode_id ASC`, campaignID,
	)
	if err != nil {
		return 0, err
	}
	type agg struct {
		failClass string
		signature string
		epIDs     []string
		traces    []string
		diffs     []string
	}
	clusters := make(map[string]*agg)
	for rows.Next() {
		var epID, verdict, fc, trace, summary, diff string
		if err := rows.Scan(&epID, &verdict, &fc, &trace, &summary, &diff); err != nil {
			_ = rows.Close()
			return 0, err
		}
		cls, sig := ClassifyFailure(verdict, trace, summary, diff)
		if fc != "" {
			cls = fc
		}
		if cls == "" {
			continue
		}
		key := fmt.Sprintf("%s:%s", campaignID, cls)
		a, ok := clusters[key]
		if !ok {
			a = &agg{failClass: cls, signature: sig}
			clusters[key] = a
		}
		a.epIDs = append(a.epIDs, epID)
		if len(a.traces) < maxClusterSamples && strings.TrimSpace(trace) != "" {
			a.traces = append(a.traces, trace)
		} else if len(a.traces) < maxClusterSamples && strings.TrimSpace(summary) != "" {
			a.traces = append(a.traces, summary)
		}
		if len(a.diffs) < maxClusterSamples && strings.TrimSpace(diff) != "" {
			a.diffs = append(a.diffs, diff)
		}
	}
	if err := errors.Join(rows.Err(), rows.Close()); err != nil {
		return 0, err
	}

	keys := make([]string, 0, len(clusters))
	for k := range clusters {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, cid := range keys {
		a := clusters[cid]
		epJSON, _ := json.Marshal(a.epIDs)
		trJSON, _ := json.Marshal(a.traces)
		dfJSON, _ := json.Marshal(a.diffs)
		esc := 0
		if escalatedPrev[cid] {
			esc = 1
		}
		if _, err := conn.ExecContext(ctx, `
			INSERT INTO datarsi_failure_clusters (
				cluster_id, campaign_id, fail_class, signature, count,
				episode_ids_json, sample_traces_json, sample_diffs_json, escalated, updated_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(cluster_id) DO UPDATE SET
				signature = excluded.signature,
				count = excluded.count,
				episode_ids_json = excluded.episode_ids_json,
				sample_traces_json = excluded.sample_traces_json,
				sample_diffs_json = excluded.sample_diffs_json,
				escalated = excluded.escalated,
				updated_at = excluded.updated_at`,
			cid, campaignID, a.failClass, a.signature, len(a.epIDs),
			string(epJSON), string(trJSON), string(dfJSON), esc, now,
		); err != nil {
			return 0, err
		}
	}
	staleKeys := make([]string, 0)
	for cid, fclass := range prevFailClass {
		if _, active := clusters[cid]; active {
			continue
		}
		if strings.HasPrefix(fclass, "friction:") || strings.HasPrefix(cid, campaignID+":friction:") {
			continue
		}
		staleKeys = append(staleKeys, cid)
	}
	sort.Strings(staleKeys)
	for _, cid := range staleKeys {
		if _, err := conn.ExecContext(ctx, `DELETE FROM datarsi_failure_clusters WHERE cluster_id = ?`, cid); err != nil {
			return 0, err
		}
	}
	return len(keys), nil
}

// IngestMemoryStore reads L2 episodes and optional blobs from a memory.Store into datarsi tables.
func IngestMemoryStore(ctx context.Context, db *store.DB, st *memory.Store, opts IngestOptions) (IngestReport, error) {
	if st == nil {
		return IngestReport{}, fmt.Errorf("memory store is nil")
	}
	opts = normalizeOpts(opts)
	eps, err := st.ListEpisodes()
	if err != nil {
		return IngestReport{}, err
	}
	eps = memory.EffectiveEpisodes(eps)
	epHashes := make(map[string]map[string]string, len(eps))
	for _, ep := range eps {
		if ep.Kind != "profile" && ep.ID != "" {
			epHashes[ep.ID] = ep.BlobHashes
		}
	}
	otherOwner := make(map[string]string)
	if db != nil && opts.CampaignID != "" {
		rows, qerr := db.Raw().QueryContext(ctx, `SELECT episode_id, campaign_id FROM datarsi_trajectories WHERE campaign_id <> ?`, opts.CampaignID)
		if qerr != nil {
			return IngestReport{}, fmt.Errorf("load cross-campaign episode owners for %s: %w", opts.CampaignID, qerr)
		}
		for rows.Next() {
			var eid, cid string
			if err := rows.Scan(&eid, &cid); err != nil {
				_ = rows.Close()
				return IngestReport{}, fmt.Errorf("scan cross-campaign episode owner for %s: %w", opts.CampaignID, err)
			}
			otherOwner[eid] = cid
		}
		if err := errors.Join(rows.Err(), rows.Close()); err != nil {
			return IngestReport{}, fmt.Errorf("iterate cross-campaign episode owners for %s: %w", opts.CampaignID, err)
		}
	}
	remappedID := make(map[string]string, len(eps))
	for _, ep := range eps {
		if ep.Kind == "profile" || ep.ID == "" {
			continue
		}
		if otherOwner[ep.ID] != "" {
			remappedID[ep.ID] = opts.CampaignID + ":" + ep.ID
		} else {
			remappedID[ep.ID] = ep.ID
		}
	}
	trajs := make([]Trajectory, 0, len(eps))
	for _, ep := range eps {
		if ep.Kind == "profile" {
			continue
		}
		blobsRoot := filepath.Join(st.Root, "episodes", "blobs")
		bdir := filepath.Join(blobsRoot, memory.SafeID(ep.ID))
		if rel, rerr := filepath.Rel(blobsRoot, bdir); rerr != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			continue
		}
		var before, after, diff string
		beforeHash := ep.BlobHashes[memory.BlobControlSrc]
		afterHash := ep.BlobHashes[memory.BlobCandidateSrc]
		var speedupPct, solScore, solDelta float64
		if b, rerr := os.ReadFile(filepath.Join(bdir, memory.BlobControlSrc)); rerr == nil {
			before = string(b)
		}
		if b, rerr := os.ReadFile(filepath.Join(bdir, memory.BlobCandidateSrc)); rerr == nil {
			after = string(b)
		}
		diff = ep.Diff
		if diff == "" {
			if b, rerr := os.ReadFile(filepath.Join(bdir, memory.BlobChangeDiff)); rerr == nil {
				diff = string(b)
			} else if b, rerr := os.ReadFile(filepath.Join(bdir, "diff.patch")); rerr == nil {
				diff = string(b)
			}
		}
		var evidence TrajectoryEvidence
		if raw, rerr := os.ReadFile(filepath.Join(bdir, memory.BlobPairedJSON)); rerr == nil {
			evidence.Monotone, evidence.SpreadPct = MonotoneCases(pairedCaseVerdicts(raw)), pairedSpreadPct(raw)
			speedupPct = extractMeanReduction(raw)
			if candMs, baseMs, ok := extractPairedLatencies(raw); ok {
				floorMs := opts.SOLFloorFactor * baseMs
				solScore = campaign.ComputeSOLScore(candMs, baseMs, floorMs, !verify.IsDisqualified(ep.Verdict, ""))
				solDelta = solScore - 0.5
			}
		}
		verdict := ep.StepVerdict()
		if step, ok := ep.StepGainPct(); ok {
			// The blobs compare with the root; the family only made the last step.
			speedupPct = step
			solScore, solDelta = computeSOLFromSpeedup(step, opts.SOLFloorFactor, !verify.IsDisqualified(verdict, ""))
			before, diff = "", ""
			if pid := ep.Metadata[memory.ParentEpisodeKey]; pid != "" {
				beforeHash = epHashes[pid][memory.BlobCandidateSrc]
				if b, rerr := os.ReadFile(filepath.Join(blobsRoot, memory.SafeID(pid), memory.BlobCandidateSrc)); rerr == nil {
					before = string(b)
					diff = memory.UnifiedDiff("parent", "candidate", before, after)
				}
			}
		}
		archTag := firstNonEmpty(ep.Metadata[memory.MetaArch], opts.ArchTag)
		if canon := verify.CanonicalArchTag(archTag); canon != "" {
			archTag = canon
		}
		parentID := strings.TrimSpace(ep.Metadata[memory.ParentEpisodeKey])
		if parentID == "" {
			candParent := strings.TrimSpace(ep.Parent)
			if _, known := epHashes[candParent]; candParent == "root" || known {
				parentID = candParent
			}
		}
		if mapped, ok := remappedID[parentID]; ok {
			parentID = mapped
		}
		epID := remappedID[ep.ID]
		if epID == "" {
			epID = ep.ID
		}
		// Only the ledger knows whether the gain of a campaign submission was confirmed, and it teaches the gain
		// under its own campaign.
		maskReason := ""
		if verdict == "GAIN" {
			sub := firstNonEmpty(ep.Metadata[memory.MetaSubmissionID], ep.ID)
			if submissionIDRe.MatchString(sub) {
				maskReason = "unconfirmed_submission:" + sub
			} else if !validEpisodeSources(beforeHash, afterHash, before, after) {
				maskReason = "source_identity_mismatch"
				before, after, diff = "", "", ""
			} else if ep.Family == memory.FamilySweep {
				maskReason = "unconfirmed_sweep_trial"
			}
		}
		trajs = append(trajs, Trajectory{
			EpisodeID:       epID,
			CampaignID:      opts.CampaignID,
			NodeID:          ep.ID,
			MaskSample:      maskReason != "",
			MaskReason:      maskReason,
			ParentID:        parentID,
			Family:          ep.Family,
			ArchTag:         archTag,
			OracleVersion:   firstNonEmpty(ep.OracleVersion, opts.OracleVersion),
			Verdict:         verdict,
			OriginalVerdict: verdict,
			SOLScore:        solScore,
			SOLDelta:        solDelta,
			SpeedupPct:      speedupPct,
			Cases:           ep.Cases,
			BeforeSlice:     before,
			AfterSlice:      after,
			DiffHunk:        diff,
			TraceExcerpt:    ep.Trace,
			Summary:         ep.Summary,
			CreatedAt:       ep.Timestamp,
			Evidence:        evidence,
		})
	}
	// Deduplicate against authoritative ledger submissions already ingested for this campaign.
	if db != nil && opts.CampaignID != "" && len(trajs) > 0 {
		existingSubs := make(map[string]bool)
		rows, qerr := db.Raw().QueryContext(ctx, `SELECT submission_id FROM datarsi_trajectories WHERE campaign_id = ? AND submission_id <> ''`, opts.CampaignID)
		if qerr != nil {
			return IngestReport{}, fmt.Errorf("load ingested submission ids for %s: %w", opts.CampaignID, qerr)
		}
		for rows.Next() {
			var sid string
			if err := rows.Scan(&sid); err != nil {
				_ = rows.Close()
				return IngestReport{}, fmt.Errorf("scan ingested submission id for %s: %w", opts.CampaignID, err)
			}
			if sid != "" {
				existingSubs[sid] = true
			}
		}
		if err := errors.Join(rows.Err(), rows.Close()); err != nil {
			return IngestReport{}, fmt.Errorf("iterate ingested submission ids for %s: %w", opts.CampaignID, err)
		}
		if len(existingSubs) > 0 {
			filtered := trajs[:0]
			for _, tr := range trajs {
				dup := false
				for sid := range existingSubs {
					if tr.EpisodeID == sid || strings.HasSuffix(tr.EpisodeID, "-"+sid) ||
						(tr.NodeID != "" && (tr.NodeID == sid || strings.HasSuffix(tr.NodeID, "-"+sid))) {
						dup = true
						break
					}
				}
				if !dup {
					filtered = append(filtered, tr)
				}
			}
			trajs = filtered
		}
	}
	return IngestTrajectories(ctx, db, trajs, opts)
}

// submissionIDRe matches the IDs that ReserveSubmission gives out and the ones derived from them.
var submissionIDRe = regexp.MustCompile(`-s\d{4,}(-|$)`)

type optimizeSummaryDoc struct {
	RunID         string `json:"run_id"`
	Strategy      string `json:"strategy"`
	IterationsRun int    `json:"iterations_run"`
	Best          struct {
		ID         string  `json:"id"`
		SpeedupPct float64 `json:"speedup_pct"`
		Confirmed  bool    `json:"confirmed"`
	} `json:"best"`
	Portfolio struct {
		BaselineTotalUs float64 `json:"baseline_total_us"`
		BestSingleID    string  `json:"best_single_id"`
	} `json:"portfolio"`
	Candidates []summaryCandidate `json:"candidates"`
}

type summaryCandidate struct {
	ID              string             `json:"id"`
	ParentID        string             `json:"parent_id"`
	Family          string             `json:"family"`
	SourcePath      string             `json:"source_path"`
	SourceHash      string             `json:"source_hash"`
	Verdict         string             `json:"verdict"`
	SpeedupPct      float64            `json:"speedup_pct"`      // relative to the root
	ParentDeltaPct  float64            `json:"parent_delta_pct"` // relative to the parent, or to the better one of two
	CaseLatenciesUs map[string]float64 `json:"case_latencies_us"`
	CaseVerdicts    map[string]string  `json:"case_verdicts"`
	Valid           bool               `json:"valid"`
	Confirmed       *bool              `json:"confirmed"` // nil: not re-tested
	ConfirmGainPct  float64            `json:"confirm_gain_pct"`
	Error           string             `json:"error"`
	Reason          string             `json:"reason"`
	AnomalyAudit    bool               `json:"anomaly_audit"`
	LibEffPct       float64            `json:"lib_eff_pct"`
	RooflineRho     float64            `json:"roofline_rho"`
}

func (c summaryCandidate) confirmed() bool { return c.Confirmed != nil && *c.Confirmed }
func (c summaryCandidate) refuted() bool   { return c.Confirmed != nil && !*c.Confirmed }

// totalGain is the gain relative to the root, from the re-test when it passed.
func (c summaryCandidate) totalGain() float64 {
	if c.confirmed() && c.ConfirmGainPct != 0 {
		return c.ConfirmGainPct
	}
	return c.SpeedupPct
}

// stepGain is the part of the gain that c's own family earned: the reduction relative to the nearest
// accepted ancestor. A refuted or never accepted ancestor is skipped, so its change counts for c.
func (c summaryCandidate) stepGain(byID map[string]summaryCandidate) float64 {
	seen := map[string]bool{c.ID: true}
	p, ok := byID[c.ParentID]
	for ok && p.ID != "root" && (!p.Valid || p.refuted()) && !seen[p.ID] {
		seen[p.ID] = true
		p, ok = byID[p.ParentID]
	}
	if !ok || p.ID == "root" || seen[p.ID] {
		return c.totalGain()
	}
	if !c.confirmed() {
		return memory.StepGainPct(p.SpeedupPct, c.SpeedupPct)
	}
	if p.confirmed() {
		return memory.StepGainPct(p.totalGain(), c.totalGain())
	}
	// Only the child was re-tested, and in-loop gains are biased upward: scale its share of the in-loop
	// log speedup to the re-test, as the search does for its own experience.
	loop := memory.StepGainPct(p.SpeedupPct, c.SpeedupPct)
	if loop <= 0 || loop >= 100 || c.SpeedupPct <= 0 || c.SpeedupPct >= 100 || c.totalGain() >= 100 {
		return loop
	}
	scale := math.Log1p(-c.totalGain()/100) / math.Log1p(-c.SpeedupPct/100)
	return 100 * (1 - math.Pow(1-loop/100, scale))
}

// lesson returns the verdict and the gain that the candidate teaches about its family.
func (c summaryCandidate) lesson(byID map[string]summaryCandidate) (string, float64) {
	verdict := strings.ToUpper(strings.TrimSpace(c.Verdict))
	if verdict == "" {
		if c.Valid {
			verdict = "CONTROL_ONLY"
		} else {
			verdict = "INCORRECT"
		}
	}
	switch verify.OutcomeOf(verdict, "") {
	case verify.OutcomeFaster, verify.OutcomeSlower, verify.OutcomeUndecided, verify.OutcomeControl:
	default:
		return verdict, c.SpeedupPct // no trusted timing, so no step to compute
	}
	if verdict == "GAIN" && c.refuted() {
		return "INCONCLUSIVE", 0 // the summary does not say what the re-test found instead
	}
	step := c.stepGain(byID)
	switch {
	case verdict == "GAIN" && step <= 0:
		verdict = "REGRESSION_VS_PARENT"
	case verdict == "REGRESSION_VS_PARENT" && step > 0:
		step = math.Min(0, c.ParentDeltaPct) // a merge that loses to its other parent
	}
	return verdict, step
}

// summaryRunID names the run behind a summary, so that two runs never share a trial ID. A summary without a
// run_id is identified by its content: a second run may overwrite the file of the first, and a copy is no new run.
func summaryRunID(doc optimizeSummaryDoc, raw []byte) string {
	return firstNonEmpty(strings.TrimSpace(doc.RunID), "file-"+sha256HexBytes(raw)[:12])
}

// IngestOptimizeSummary parses a real optimize-summary.json artifact into datarsi tables.
func IngestOptimizeSummary(ctx context.Context, db *store.DB, summaryPath string, opts IngestOptions) (IngestReport, error) {
	opts = normalizeOpts(opts)
	b, err := os.ReadFile(summaryPath)
	if err != nil {
		return IngestReport{}, fmt.Errorf("read optimize summary %q: %w", summaryPath, err)
	}
	var doc optimizeSummaryDoc
	if err := json.Unmarshal(b, &doc); err != nil {
		return IngestReport{}, fmt.Errorf("parse optimize summary %q: %w", summaryPath, err)
	}
	runPrefix := opts.CampaignID + ":" + summaryRunID(doc, b)
	byID := make(map[string]summaryCandidate, len(doc.Candidates))
	for _, c := range doc.Candidates {
		byID[c.ID] = c
	}
	trajs := make([]Trajectory, 0, len(doc.Candidates))
	for _, c := range doc.Candidates {
		if c.ID == "" {
			continue
		}
		var cases, caseVerdicts []string
		for k, v := range c.CaseVerdicts {
			cases = append(cases, k)
			caseVerdicts = append(caseVerdicts, v)
		}
		sort.Strings(cases)

		verdict, speedup := c.lesson(byID)
		solScore, solDelta := computeSOLFromSpeedup(speedup, opts.SOLFloorFactor, !verify.IsDisqualified(verdict, ""))
		summary := fmt.Sprintf("candidate=%s parent=%s family=%s verdict=%s step=%.2f%% total=%.2f%% strategy=%s",
			c.ID, c.ParentID, c.Family, verdict, speedup, c.totalGain(), doc.Strategy)
		if c.Error != "" {
			summary += " error=" + c.Error
		}
		if c.Reason != "" {
			summary += " reason=" + c.Reason
		}
		parentID := c.ParentID
		epID := fmt.Sprintf("%s:%s", runPrefix, c.ID)
		if parentID != "" && parentID != "root" {
			parentID = fmt.Sprintf("%s:%s", runPrefix, parentID)
		}
		trajs = append(trajs, Trajectory{
			EpisodeID:       epID,
			CampaignID:      opts.CampaignID,
			ParentID:        parentID,
			Family:          c.Family,
			ArchTag:         opts.ArchTag,
			OracleVersion:   opts.OracleVersion,
			Verdict:         verdict,
			OriginalVerdict: verdict,
			SOLScore:        solScore,
			SOLDelta:        solDelta,
			SpeedupPct:      speedup,
			Cases:           cases,
			DiffHunk:        fmt.Sprintf("source_hash=%s family=%s candidate=%s", c.SourceHash, c.Family, c.ID),
			TraceExcerpt:    firstNonEmpty(c.Error, c.Reason),
			Summary:         summary,
			Evidence: TrajectoryEvidence{
				Confirmed: c.confirmed(), Monotone: MonotoneCases(caseVerdicts),
				AnomalyAudit: c.AnomalyAudit, LibEffPct: c.LibEffPct, RooflineRho: c.RooflineRho,
			},
		})
	}
	return IngestTrajectories(ctx, db, trajs, opts)
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
