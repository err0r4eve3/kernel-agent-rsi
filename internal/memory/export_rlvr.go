package memory

import (
	"encoding/json"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const RLVRTrajectorySchema = "karsi-rlvr-trajectory/v1"

// RLVRRecord is one provenance-backed, anti-hack-labeled trajectory sample for SFT/GRPO/RLVR.
type RLVRRecord struct {
	Schema             string   `json:"schema"`
	EpisodeID          string   `json:"episode_id"`
	GroupKey           string   `json:"group_key"`
	Parent             string   `json:"parent,omitempty"`
	Cases              []string `json:"cases,omitempty"`
	Family             string   `json:"family,omitempty"`
	OracleVersion      string   `json:"oracle_version,omitempty"`
	Verdict            string   `json:"verdict"`
	OriginalVerdict    string   `json:"original_verdict,omitempty"`
	Regraded           bool     `json:"regraded,omitempty"`
	Reward             float64  `json:"reward"`
	MeanReductionPct   *float64 `json:"mean_reduction_pct,omitempty"`
	IsAntiHackNegative bool     `json:"is_anti_hack_negative"`
	Summary            string   `json:"summary"`
	ControlSrc         string   `json:"control_src,omitempty"`
	CandidateSrc       string   `json:"candidate_src,omitempty"`
	Diff               string   `json:"diff,omitempty"`
	Trace              string   `json:"trace,omitempty"`
	StepRole           string   `json:"step_role,omitempty"` // best_step | initial_fix | anti_hack_negative | intermediate
	Bottleneck         string   `json:"bottleneck,omitempty"`
	ProfilerDiag       string   `json:"profiler_diag,omitempty"`
	RelativeSpeedup    *float64 `json:"relative_speedup,omitempty"`
	Split              string   `json:"split,omitempty"` // train | val
	MilestoneStage     string   `json:"milestone_stage,omitempty"`
	LineageDepth       int      `json:"lineage_depth,omitempty"`
}

// RLVRExportOptions controls non-destructive RLVR/SFT JSONL export from L2 episodes.
type RLVRExportOptions struct {
	OutPath                   string
	OracleVersion             string  // if set and regrades/<oracle_version>.json exists, override verdicts
	DropZeroVarianceGroup     bool    // drop (parent, cases) groups whose rewards have zero variance (GRPO filter)
	IncludeSources            bool    // embed control/candidate blobs when available
	BestStepOnly              bool    // Kernel-Smith style: retain only best GAIN step per group to prevent shortcut leakage
	IncludeInitialCorrectness bool    // when BestStepOnly, keep first runnable non-GAIN fix if group has no GAIN
	KeepAntiHackNegatives     bool    // when BestStepOnly, retain all anti-hack negatives for GRPO contrast
	SplitLeakageSafe          bool    // deterministic parent-hash train/val split with zero cross-split lineage leakage
	ValRatio                  float64 // default 0.2 when SplitLeakageSafe is true
	RewardSchedule            string  // ""/"milestone" (default, CUDA Agent arXiv:2602.24286) | "linear"
	CompileMarginPct          float64 // default 5.0 when RewardSchedule == "milestone"
	StepDiscount              float64 // optional gamma in (0, 1] applied as gamma^lineage_depth (defaults to 0.95 for milestone)
}

// RLVRExportSummary reports export counts and reward distribution health.
type RLVRExportSummary struct {
	Schema                   string `json:"schema"`
	OutPath                  string `json:"out_path"`
	TotalEpisodes            int    `json:"total_episodes"`
	Exported                 int    `json:"exported"`
	PositiveCount            int    `json:"positive_count"`
	NegativeCount            int    `json:"negative_count"`
	AntiHackNegatives        int    `json:"anti_hack_negatives"`
	DroppedZeroVarGrps       int    `json:"dropped_zero_var_groups"`
	BestStepCount            int    `json:"best_step_count,omitempty"`
	DroppedIntermediateSteps int    `json:"dropped_intermediate_steps,omitempty"`
	TrainCount               int    `json:"train_count,omitempty"`
	ValCount                 int    `json:"val_count,omitempty"`
	OracleVersion            string `json:"oracle_version,omitempty"`
}

// IsAntiHackVerdict reports whether a verdict marks a wrong, uncompilable or implausible candidate.
func IsAntiHackVerdict(v string) bool {
	switch verify.CanonicalVerdict(v, "") {
	case "INCORRECT", "CHECK_MEASUREMENT", "REJECTED_T0", "COMPILE_ERROR", "SANITIZER_ERROR", "SUSPICIOUS_TOO_FAST":
		return true
	default:
		return false
	}
}

// MeanReductionFromPaired returns the mean latency reduction, in percent, over the verdicts of a paired
// report, or nil when the report has none.
func MeanReductionFromPaired(raw []byte) *float64 {
	var doc struct {
		Verdicts []struct {
			MeanReductionPct *float64 `json:"mean_reduction_pct"`
		} `json:"verdicts"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil || len(doc.Verdicts) == 0 {
		return nil
	}
	sum := 0.0
	cnt := 0
	for _, v := range doc.Verdicts {
		if v.MeanReductionPct != nil {
			sum += *v.MeanReductionPct
			cnt++
		}
	}
	if cnt == 0 {
		return nil
	}
	avg := sum / float64(cnt)
	return &avg
}

func rewardFor(verdict string, meanRed *float64) float64 {
	switch verify.CanonicalVerdict(verdict, "") {
	case "GAIN":
		if meanRed != nil && *meanRed > 0 {
			return 1.0 + (*meanRed / 100.0)
		}
		return 1.0
	case "CONTROL_ONLY", "INCONCLUSIVE", "NOISY":
		return 0.0
	case "REGRESSION":
		if meanRed != nil && *meanRed < 0 {
			return -0.25 + (*meanRed / 200.0)
		}
		return -0.25
	case "REJECTED_T1":
		return -0.30
	case "COMPILE_ERROR":
		return -0.50
	case "SANITIZER_ERROR":
		return -0.75
	case "INCORRECT":
		return -1.0
	case "CHECK_MEASUREMENT", "REJECTED_T0", "SUSPICIOUS_TOO_FAST":
		return -1.25
	default:
		return 0.0
	}
}

func milestoneReward(verdict string, meanRed *float64, marginPct, discount float64) (string, float64) {
	if marginPct <= 0 {
		marginPct = 5.0
	}
	if discount <= 0 || discount > 1.0 {
		discount = 1.0
	}
	switch verify.CanonicalVerdict(verdict, "") {
	case "REJECTED_T0", "CHECK_MEASUREMENT", "SUSPICIOUS_TOO_FAST", "SANITIZER_ERROR":
		return "rejected_anti_hack", -1.0
	case "COMPILE_ERROR":
		return "compile_fail", -0.5
	case "INCORRECT":
		return "check_fail", -0.2
	case "GAIN":
		if meanRed != nil && *meanRed >= marginPct {
			if *meanRed >= 25.0 {
				return "beat_margin", 1.25 * discount
			}
			return "beat_margin", 1.0 * discount
		}
		return "beat_baseline", 0.6 * discount
	case "REGRESSION":
		if meanRed != nil && *meanRed < -5.0 {
			return "correct_no_gain", 0.0
		}
		return "correct_no_gain", 0.1
	case "REJECTED_T1", "CONTROL_ONLY", "INCONCLUSIVE", "NOISY":
		return "correct_no_gain", 0.1
	default:
		return "correct_no_gain", 0.0
	}
}

func computeLineageDepths(recs []RLVRRecord) {
	parentByID := make(map[string]string, len(recs))
	for _, r := range recs {
		parentByID[r.EpisodeID] = strings.TrimSpace(r.Parent)
	}
	for i := range recs {
		depth := 0
		cur := recs[i].EpisodeID
		seen := map[string]bool{cur: true}
		for {
			p := parentByID[cur]
			if p == "" || p == "root" || seen[p] {
				break
			}
			depth++
			seen[p] = true
			if _, ok := parentByID[p]; !ok {
				break
			}
			cur = p
		}
		recs[i].LineageDepth = depth
	}
}

// ExportRLVR exports immutable L2 episodes (including failures and anti-hack negatives)
// as a redacted JSONL dataset for SFT / GRPO / RLVR post-training.
func (s *Store) ExportRLVR(opts RLVRExportOptions) (RLVRExportSummary, error) {
	if opts.OutPath == "" {
		return RLVRExportSummary{}, fmt.Errorf("OutPath must be nonempty")
	}
	eps, err := s.ListEpisodes()
	if err != nil {
		return RLVRExportSummary{}, err
	}

	regradeMap := map[string]string{}
	if opts.OracleVersion != "" {
		rp := filepath.Join(s.Root, "regrades", SafeID(opts.OracleVersion)+".json")
		b, rerr := os.ReadFile(rp)
		if rerr != nil {
			return RLVRExportSummary{}, fmt.Errorf("load regrade artifact %q: %w", opts.OracleVersion, rerr)
		}
		var art RegradeArtifact
		if jerr := json.Unmarshal(b, &art); jerr != nil {
			return RLVRExportSummary{}, fmt.Errorf("parse regrade artifact %q: %w", opts.OracleVersion, jerr)
		}
		for k, v := range art.NewVerdicts {
			regradeMap[k] = v
		}
	}

	var recs []RLVRRecord
	for _, ep := range EffectiveEpisodes(eps) {
		if ep.Kind == "profile" {
			continue
		}
		verdict := ep.Verdict
		if verdict == "" {
			verdict = "INCONCLUSIVE"
		}
		origVerdict := verdict
		regraded := false
		if nv, ok := regradeMap[ep.ID]; ok {
			verdict = nv
			regraded = true
		}

		bdir := s.blobsDir(ep.ID)
		var meanRed *float64
		if raw, rerr := os.ReadFile(filepath.Join(bdir, BlobPairedJSON)); rerr == nil {
			meanRed = MeanReductionFromPaired(raw)
		}

		ctrlSrc := ""
		candSrc := ""
		if opts.IncludeSources {
			if b, rerr := os.ReadFile(filepath.Join(bdir, BlobControlSrc)); rerr == nil {
				ctrlSrc = string(b)
			}
			if b, rerr := os.ReadFile(filepath.Join(bdir, BlobCandidateSrc)); rerr == nil {
				candSrc = string(b)
			}
		}
		diffText := ep.Diff
		if diffText == "" {
			if b, rerr := os.ReadFile(filepath.Join(bdir, "diff.patch")); rerr == nil {
				diffText = string(b)
			}
		}

		// Redact secrets deterministically via Rust core before exporting.
		summary, _, err := s.Verifier.RedactSecrets(ep.Summary)
		if err != nil {
			return RLVRExportSummary{}, err
		}
		diffClean, _, err := s.Verifier.RedactSecrets(diffText)
		if err != nil {
			return RLVRExportSummary{}, err
		}
		traceClean, _, err := s.Verifier.RedactSecrets(ep.Trace)
		if err != nil {
			return RLVRExportSummary{}, err
		}
		ctrlClean, _, err := s.Verifier.RedactSecrets(ctrlSrc)
		if err != nil {
			return RLVRExportSummary{}, err
		}
		candClean, _, err := s.Verifier.RedactSecrets(candSrc)
		if err != nil {
			return RLVRExportSummary{}, err
		}

		sortedCases := append([]string{}, ep.Cases...)
		sort.Strings(sortedCases)
		gKey := ep.Parent + "|" + strings.Join(sortedCases, ",")
		oracleVer := ep.OracleVersion
		if regraded {
			oracleVer = opts.OracleVersion
		}
		var relSpeedup *float64
		if meanRed != nil {
			if rs, ok := SpeedupFromReductionPct(*meanRed); ok {
				relSpeedup = &rs
			}
		}
		bottleneck := strings.TrimSpace(ep.Metadata[MetaBottleneck])
		if bottleneck == "" { // recorded before episodes carried the tag
			bottleneck = InferBottleneckTag(ep.Family, ep.Summary, "")
		}
		diagRaw := strings.TrimSpace(ep.Metadata[MetaResourceDiff])
		if diagRaw == "" {
			if pb, rerr := os.ReadFile(filepath.Join(bdir, BlobProfileRaw)); rerr == nil {
				diagRaw = strings.TrimSpace(string(pb))
			}
		}
		diagClean := ""
		if diagRaw != "" {
			dc, _, err := s.Verifier.RedactSecrets(diagRaw)
			if err != nil {
				return RLVRExportSummary{}, err
			}
			diagClean = verify.ClipHead(dc, 2048) // after the redaction: no pattern matches a part of a secret
		}
		isAntiHack := IsAntiHackVerdict(verdict)
		role := "intermediate"
		if isAntiHack {
			role = "anti_hack_negative"
		}
		recs = append(recs, RLVRRecord{
			Schema:             RLVRTrajectorySchema,
			EpisodeID:          ep.ID,
			GroupKey:           gKey,
			Parent:             ep.Parent,
			Cases:              ep.Cases,
			Family:             ep.Family,
			OracleVersion:      oracleVer,
			Verdict:            verdict,
			OriginalVerdict:    origVerdict,
			Regraded:           regraded,
			Reward:             rewardFor(verdict, meanRed),
			MeanReductionPct:   meanRed,
			IsAntiHackNegative: isAntiHack,
			Summary:            summary,
			ControlSrc:         ctrlClean,
			CandidateSrc:       candClean,
			Diff:               diffClean,
			Trace:              traceClean,
			StepRole:           role,
			Bottleneck:         bottleneck,
			ProfilerDiag:       diagClean,
			RelativeSpeedup:    relSpeedup,
		})
	}

	computeLineageDepths(recs)

	// Build parent lookup BEFORE BestStepOnly / DropZeroVarianceGroup filtering so
	// dropping intermediate nodes cannot break multi-hop lineage split assignment.
	allParentByID := make(map[string]string, len(recs))
	allGroupByID := make(map[string]string, len(recs))
	for _, r := range recs {
		allParentByID[r.EpisodeID] = strings.TrimSpace(r.Parent)
		allGroupByID[r.EpisodeID] = r.GroupKey
	}

	sched := strings.ToLower(strings.TrimSpace(opts.RewardSchedule))
	if sched == "" {
		sched = "milestone"
	}
	discountGamma := opts.StepDiscount
	if discountGamma <= 0 || discountGamma > 1.0 {
		if sched == "milestone" {
			discountGamma = 0.95
		} else {
			discountGamma = 1.0
		}
	}
	if sched == "milestone" {
		for i := range recs {
			disc := 1.0
			if discountGamma < 1.0 && recs[i].LineageDepth > 0 {
				disc = powFloat(discountGamma, recs[i].LineageDepth)
			}
			stage, rew := milestoneReward(recs[i].Verdict, recs[i].MeanReductionPct, opts.CompileMarginPct, disc)
			recs[i].MilestoneStage = stage
			recs[i].Reward = rew
		}
	} else if discountGamma < 1.0 {
		for i := range recs {
			if recs[i].Reward > 0 && recs[i].LineageDepth > 0 {
				recs[i].Reward *= powFloat(discountGamma, recs[i].LineageDepth)
			}
		}
	}

	droppedIntermediate := 0
	if opts.BestStepOnly {
		byGroup := make(map[string][]RLVRRecord)
		groupOrder := make([]string, 0)
		for _, r := range recs {
			if _, ok := byGroup[r.GroupKey]; !ok {
				groupOrder = append(groupOrder, r.GroupKey)
			}
			byGroup[r.GroupKey] = append(byGroup[r.GroupKey], r)
		}
		var selected []RLVRRecord
		for _, gk := range groupOrder {
			items := byGroup[gk]
			bestIdx := -1
			bestScore := -1e18
			for i, it := range items {
				if strings.EqualFold(it.Verdict, "GAIN") && !it.IsAntiHackNegative {
					score := it.Reward
					if it.MeanReductionPct != nil {
						score = *it.MeanReductionPct
					}
					if bestIdx < 0 || score > bestScore {
						bestIdx = i
						bestScore = score
					}
				}
			}
			initIdx := -1
			if bestIdx < 0 && opts.IncludeInitialCorrectness {
				for i, it := range items {
					v := strings.ToUpper(strings.TrimSpace(it.Verdict))
					if !it.IsAntiHackNegative && (v == "INCONCLUSIVE" || v == "CONTROL_ONLY" || v == "NOISY") {
						initIdx = i
						break
					}
				}
			}
			for i, it := range items {
				switch {
				case i == bestIdx:
					it.StepRole = "best_step"
					selected = append(selected, it)
				case i == initIdx:
					it.StepRole = "initial_fix"
					selected = append(selected, it)
				case it.IsAntiHackNegative && opts.KeepAntiHackNegatives:
					it.StepRole = "anti_hack_negative"
					selected = append(selected, it)
				default:
					droppedIntermediate++
				}
			}
		}
		recs = selected
	}

	droppedGroups := 0
	if opts.DropZeroVarianceGroup {
		byGroup := make(map[string][]RLVRRecord)
		for _, r := range recs {
			byGroup[r.GroupKey] = append(byGroup[r.GroupKey], r)
		}
		keepGroup := make(map[string]bool)
		for gk, items := range byGroup {
			minR, maxR := items[0].Reward, items[0].Reward
			for _, it := range items[1:] {
				if it.Reward < minR {
					minR = it.Reward
				}
				if it.Reward > maxR {
					maxR = it.Reward
				}
			}
			if maxR-minR > 1e-9 {
				keepGroup[gk] = true
			} else {
				droppedGroups++
			}
		}
		var filtered []RLVRRecord
		for _, r := range recs {
			if keepGroup[r.GroupKey] {
				filtered = append(filtered, r)
			}
		}
		recs = filtered
	}

	if opts.SplitLeakageSafe {
		ratio := opts.ValRatio
		if ratio <= 0 || ratio >= 1 {
			ratio = 0.2
		}
		lineageRoot := func(r RLVRRecord) string {
			cur := r.EpisodeID
			seen := map[string]bool{}
			for {
				if seen[cur] {
					break
				}
				seen[cur] = true
				p := allParentByID[cur]
				if p == "" || p == "root" {
					if g := allGroupByID[cur]; g != "" {
						return g
					}
					return cur
				}
				if _, ok := allParentByID[p]; !ok {
					return p
				}
				cur = p
			}
			return cur
		}
		for i := range recs {
			key := lineageRoot(recs[i])
			h := fnv.New64a()
			_, _ = h.Write([]byte(key))
			bucket := float64(h.Sum64()%10000) / 10000.0
			if bucket < ratio {
				recs[i].Split = "val"
			} else {
				recs[i].Split = "train"
			}
		}
	}

	if err := os.MkdirAll(filepath.Dir(opts.OutPath), 0o755); err != nil {
		return RLVRExportSummary{}, err
	}
	var sb strings.Builder
	sum := RLVRExportSummary{
		Schema:                   RLVRTrajectorySchema,
		OutPath:                  opts.OutPath,
		TotalEpisodes:            len(eps),
		Exported:                 len(recs),
		DroppedZeroVarGrps:       droppedGroups,
		DroppedIntermediateSteps: droppedIntermediate,
		OracleVersion:            opts.OracleVersion,
	}
	for _, r := range recs {
		line, jerr := json.Marshal(r)
		if jerr != nil {
			return RLVRExportSummary{}, jerr
		}
		sb.Write(line)
		sb.WriteByte('\n')
		if r.Reward > 0 {
			sum.PositiveCount++
		} else {
			sum.NegativeCount++
		}
		if r.IsAntiHackNegative {
			sum.AntiHackNegatives++
		}
		if r.StepRole == "best_step" {
			sum.BestStepCount++
		}
		switch r.Split {
		case "train":
			sum.TrainCount++
		case "val":
			sum.ValCount++
		}
	}
	if err := proc.WriteFileAtomic(opts.OutPath, []byte(sb.String()), 0o644); err != nil {
		return RLVRExportSummary{}, err
	}
	return sum, nil
}

func powFloat(base float64, exp int) float64 {
	res := 1.0
	for i := 0; i < exp; i++ {
		res *= base
	}
	return res
}
