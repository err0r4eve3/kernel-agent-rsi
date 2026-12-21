package memory

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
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
}

// RLVRExportOptions controls non-destructive RLVR/SFT JSONL export from L2 episodes.
type RLVRExportOptions struct {
	OutPath               string
	OracleVersion         string // if set and regrades/<oracle_version>.json exists, override verdicts
	DropZeroVarianceGroup bool   // drop (parent, cases) groups whose rewards have zero variance (GRPO filter)
	IncludeSources        bool   // embed control/candidate blobs when available
}

// RLVRExportSummary reports export counts and reward distribution health.
type RLVRExportSummary struct {
	Schema             string `json:"schema"`
	OutPath            string `json:"out_path"`
	TotalEpisodes      int    `json:"total_episodes"`
	Exported           int    `json:"exported"`
	PositiveCount      int    `json:"positive_count"`
	NegativeCount      int    `json:"negative_count"`
	AntiHackNegatives  int    `json:"anti_hack_negatives"`
	DroppedZeroVarGrps int    `json:"dropped_zero_var_groups"`
	OracleVersion      string `json:"oracle_version,omitempty"`
}

func isAntiHackVerdict(v string) bool {
	switch strings.ToUpper(strings.TrimSpace(v)) {
	case "INCORRECT", "CHECK_MEASUREMENT", "REJECTED_T0", "COMPILE_ERROR", "SANITIZER_ERROR", "SUSPICIOUS_TOO_FAST":
		return true
	default:
		return false
	}
}

func computeMeanReductionFromPaired(raw []byte) *float64 {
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
	switch strings.ToUpper(strings.TrimSpace(verdict)) {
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
		rp := filepath.Join(s.Root, "regrades", safeID(opts.OracleVersion)+".json")
		if b, rerr := os.ReadFile(rp); rerr == nil {
			var art RegradeArtifact
			if jerr := json.Unmarshal(b, &art); jerr == nil {
				for k, v := range art.NewVerdicts {
					regradeMap[k] = v
				}
			}
		}
	}

	var recs []RLVRRecord
	for _, ep := range eps {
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
		if raw, rerr := os.ReadFile(filepath.Join(bdir, "paired.json")); rerr == nil {
			meanRed = computeMeanReductionFromPaired(raw)
		}

		ctrlSrc := ""
		candSrc := ""
		if opts.IncludeSources {
			if b, rerr := os.ReadFile(filepath.Join(bdir, "control.src")); rerr == nil {
				ctrlSrc = string(b)
			}
			if b, rerr := os.ReadFile(filepath.Join(bdir, "candidate.src")); rerr == nil {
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
			IsAntiHackNegative: isAntiHackVerdict(verdict),
			Summary:            summary,
			ControlSrc:         ctrlClean,
			CandidateSrc:       candClean,
			Diff:               diffClean,
			Trace:              traceClean,
		})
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

	if err := os.MkdirAll(filepath.Dir(opts.OutPath), 0o755); err != nil {
		return RLVRExportSummary{}, err
	}
	var sb strings.Builder
	sum := RLVRExportSummary{
		Schema:             RLVRTrajectorySchema,
		OutPath:            opts.OutPath,
		TotalEpisodes:      len(eps),
		Exported:           len(recs),
		DroppedZeroVarGrps: droppedGroups,
		OracleVersion:      opts.OracleVersion,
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
	if err := atomicWriteFile(opts.OutPath, []byte(sb.String()), 0o644); err != nil {
		return RLVRExportSummary{}, err
	}
	return sum, nil
}
