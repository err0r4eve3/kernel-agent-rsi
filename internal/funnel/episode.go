package funnel

import (
	"fmt"
	"path/filepath"
	"strconv"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// EpisodeVerdict is the verdict that long-term memory keeps for a finished screen. It is GAIN only for a
// promoted candidate; otherwise it is the worst case verdict, so the order of the cases does not matter.
func EpisodeVerdict(rep ScreenReport) string {
	if len(rep.Verdicts) == 0 {
		switch {
		case rep.StageReached == "COMPILE_ONLY" && rep.Passed:
			return "COMPILE_ONLY_OK"
		case rep.StageReached == "COMPILE_ONLY":
			return "COMPILE_ONLY_FAILED"
		case rep.ErrorStage == "compile":
			return "COMPILE_ERROR"
		case rep.ErrorStage == "sanitizer":
			return "SANITIZER_ERROR"
		case rep.ErrorStage == "check" || rep.ErrorStage == "oracle" || rep.ErrorStage == "post_bench_replay" || rep.ErrorStage == "corner_check" || rep.ErrorStage == StatefulIntegrityStage || rep.ErrorStage == "storage_overlap" || rep.ErrorStage == "output_layout" || rep.ErrorStage == "dtype_mismatch" || rep.ErrorStage == "candidate_oom":
			return "INCORRECT"
		}
		return "REJECTED_" + rep.StageReached
	}
	if rep.Passed {
		return "GAIN"
	}
	agg := AggregateVerdicts(rep.Verdicts, nil)
	switch {
	case agg.HasBad:
		return agg.WorstVerdict
	case agg.HasGain && agg.HasRegression:
		return "MIXED"
	case agg.WorstVerdict == "GAIN" || agg.WorstVerdict == "UNKNOWN":
		return "INCONCLUSIVE" // significant cases, but no net gain on the objective
	}
	return agg.WorstVerdict
}

// EpisodeParent names the source that a screened candidate was edited from.
type EpisodeParent struct {
	SHA256 string // hash of the parent source; a failure only counts against this parent
	// EpisodeID and GainPct are set for an accepted candidate that is not the control.
	EpisodeID string
	GainPct   float64 // relative to the control
}

// episodeMetadata records where the candidate was measured, and how it relates to its parent: the parent's
// source always, the step gain when both were timed.
func episodeMetadata(cfg *ScreenConfig, rep *ScreenReport) map[string]string {
	meta := map[string]string{memory.MetaBottleneck: memory.InferBottleneckTag(cfg.Family, rep.Reason, "")}
	if cfg.ArchSpec != nil && cfg.ArchSpec.Name != "" {
		meta[memory.MetaArch] = cfg.ArchSpec.Name
	}
	if cfg.SubmissionID != "" {
		meta[memory.MetaSubmissionID] = cfg.SubmissionID
	}
	if task := verify.CanonicalTaskName(cfg.Task); task != "" {
		meta[memory.MetaTask] = task
	} else if task := verify.CanonicalTaskName(cfg.ControlPath); task != "" {
		meta[memory.MetaTask] = task
	}
	if cfg.CampaignID != "" {
		meta[memory.MetaCampaignID] = cfg.CampaignID
		if cfg.Confirmed {
			meta[memory.MetaConfirmed] = "true"
		} else {
			meta[memory.MetaConfirmed] = "false"
		}
	} else if !cfg.Confirmed && cfg.Family == memory.FamilySweep {
		meta[memory.MetaConfirmed] = "false"
	}
	if rep.NRegs != nil && *rep.NRegs > 0 {
		meta[memory.MetaNRegs] = strconv.Itoa(*rep.NRegs)
	}
	if rep.NSpills != nil && *rep.NSpills > 0 {
		meta[memory.MetaNSpills] = strconv.Itoa(*rep.NSpills)
	}
	if rep.SharedBytes != nil && *rep.SharedBytes > 0 {
		meta[memory.MetaSharedBytes] = strconv.FormatInt(*rep.SharedBytes, 10)
	}
	if rep.ResourceDiff != nil && rep.ResourceDiff.Summary != "" {
		meta[memory.MetaResourceDiff] = rep.ResourceDiff.Summary
	}
	if cfg.Parent == nil {
		return meta
	}
	if cfg.Parent.SHA256 != "" {
		meta[memory.MetaParentSHA256] = cfg.Parent.SHA256
	}
	if cfg.Parent.EpisodeID == "" && cfg.Parent.SHA256 != "" {
		meta[memory.MetaBaselineSHA256] = cfg.Parent.SHA256
	}
	if cfg.Parent.EpisodeID != "" {
		meta[memory.ParentEpisodeKey] = cfg.Parent.EpisodeID
	}
	if cfg.Parent.GainPct <= 0 || rep.Aggregate == nil || rep.Aggregate.HasBad || rep.Aggregate.CasesTimed == 0 {
		return meta
	}
	step := memory.StepGainPct(cfg.Parent.GainPct, rep.Aggregate.GainPct)
	meta[memory.StepGainKey] = strconv.FormatFloat(step, 'f', 4, 64)
	return meta
}

func recordEpisodeIfEnabled(cfg *ScreenConfig, rep *ScreenReport, ctrlSrc, candSrc string, pairedJSON []byte) {
	if cfg.MemoryStore == nil {
		return
	}
	id := cfg.EpisodeID
	if id == "" {
		id = fmt.Sprintf("scr-%d", time.Now().UTC().UnixNano())
	}
	verdict := EpisodeVerdict(*rep)
	cases := make([]string, 0, len(cfg.Cases))
	for _, c := range cfg.Cases {
		cases = append(cases, strconv.Itoa(c))
	}
	summary := fmt.Sprintf("screen %s stage=%s verdict=%s", filepath.Base(cfg.CandidatePath), rep.StageReached, verdict)
	if rep.Aggregate != nil {
		summary += fmt.Sprintf(" latency=%+.1f%%", -rep.Aggregate.GainPct)
	}
	if rep.Reason != "" {
		summary += " (" + rep.Reason + ")"
	}
	meta := episodeMetadata(cfg, rep)
	if held := memory.FormatHeldFixed(memory.ExtractKernelScopeConstants(ctrlSrc)); held != "" {
		meta[memory.MetaHeldFixed] = held
	}
	ep, err := cfg.MemoryStore.AppendEpisode(memory.EpisodeInput{
		ID:            id,
		Kind:          "experiment",
		Parent:        filepath.Base(cfg.ControlPath),
		Cases:         cases,
		Family:        cfg.Family,
		Verdict:       verdict,
		OracleVersion: cfg.OracleVersion,
		Summary:       summary,
		Content:       cfg.Hypothesis,
		ControlSrc:    ctrlSrc,
		CandidateSrc:  candSrc,
		Trace:         rep.DiagnosticTrace,
		PairedJSON:    pairedJSON,
		Metadata:      meta,
	})
	if err == nil {
		rep.EpisodeRecorded = ep.ID
	} else {
		rep.EpisodeError = err.Error()
	}
}
