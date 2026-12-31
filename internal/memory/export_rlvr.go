package memory

import (
	"encoding/json"
	"fmt"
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
	StepRole           string   `json:"step_role,omitempty"` // anti_hack_negative | intermediate
	Bottleneck         string   `json:"bottleneck,omitempty"`
	ProfilerDiag       string   `json:"profiler_diag,omitempty"`
	RelativeSpeedup    *float64 `json:"relative_speedup,omitempty"`
	MilestoneStage     string   `json:"milestone_stage,omitempty"`
	LineageDepth       int      `json:"lineage_depth,omitempty"`
}

// RLVRExportOptions controls non-destructive RLVR/SFT JSONL export from L2 episodes.
type RLVRExportOptions struct {
	OutPath        string
	OracleVersion  string // if set and regrades/<oracle_version>.json exists, override verdicts
	IncludeSources bool   // embed control/candidate blobs when available
	RewardSchedule string // ""/"milestone" (default, CUDA Agent arXiv:2602.24286) | "linear"
}

// RLVRExportSummary reports export counts and reward distribution health.
type RLVRExportSummary struct {
	Schema            string `json:"schema"`
	OutPath           string `json:"out_path"`
	TotalEpisodes     int    `json:"total_episodes"`
	Exported          int    `json:"exported"`
	PositiveCount     int    `json:"positive_count"`
	NegativeCount     int    `json:"negative_count"`
	AntiHackNegatives int    `json:"anti_hack_negatives"`
	OracleVersion     string `json:"oracle_version,omitempty"`
}

// The milestone schedule needs this mean latency reduction for "beat_margin".
// It multiplies a gain by the step discount once per lineage step.
const (
	milestoneMarginPct    = 5.0
	milestoneStepDiscount = 0.95
)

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

func milestoneReward(verdict string, meanRed *float64, discount float64) (string, float64) {
	switch verify.CanonicalVerdict(verdict, "") {
	case "REJECTED_T0", "CHECK_MEASUREMENT", "SUSPICIOUS_TOO_FAST", "SANITIZER_ERROR":
		return "rejected_anti_hack", -1.0
	case "COMPILE_ERROR":
		return "compile_fail", -0.5
	case "INCORRECT":
		return "check_fail", -0.2
	case "GAIN":
		if meanRed != nil && *meanRed >= milestoneMarginPct {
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
		isAntiHack := verify.IsDisqualified(verdict, "")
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

	sched := strings.ToLower(strings.TrimSpace(opts.RewardSchedule))
	if sched == "" || sched == "milestone" {
		for i := range recs {
			disc := powFloat(milestoneStepDiscount, recs[i].LineageDepth)
			stage, rew := milestoneReward(recs[i].Verdict, recs[i].MeanReductionPct, disc)
			recs[i].MilestoneStage = stage
			recs[i].Reward = rew
		}
	}

	if err := os.MkdirAll(filepath.Dir(opts.OutPath), 0o755); err != nil {
		return RLVRExportSummary{}, err
	}
	var sb strings.Builder
	sum := RLVRExportSummary{
		Schema:        RLVRTrajectorySchema,
		OutPath:       opts.OutPath,
		TotalEpisodes: len(eps),
		Exported:      len(recs),
		OracleVersion: opts.OracleVersion,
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
