package funnel

import (
	"fmt"
	"path/filepath"
	"strconv"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

func recordEpisodeIfEnabled(cfg *ScreenConfig, rep *ScreenReport, ctrlSrc, candSrc string, pairedJSON []byte) {
	if cfg.MemoryStore == nil {
		return
	}
	id := cfg.EpisodeID
	if id == "" {
		id = fmt.Sprintf("scr-%d", time.Now().UTC().UnixNano())
	}
	verdict := "REJECTED_" + rep.StageReached
	if rep.StageReached == "COMPILE_ONLY" {
		if rep.Passed {
			verdict = "COMPILE_ONLY_OK"
		} else {
			verdict = "COMPILE_ONLY_FAILED"
		}
	} else if rep.ErrorStage == "compile" {
		verdict = "COMPILE_ERROR"
	} else if rep.ErrorStage == "sanitizer" {
		verdict = "SANITIZER_ERROR"
	} else if rep.ErrorStage == "check" {
		verdict = "INCORRECT"
	}
	if len(rep.Verdicts) > 0 {
		verdict = rep.Verdicts[0].Verdict
		hasGain := false
		hasReg := false
		for _, v := range rep.Verdicts {
			if v.Verdict == "CHECK_MEASUREMENT" || v.Verdict == "INCORRECT" {
				verdict = v.Verdict
				hasGain, hasReg = false, false
				break
			}
			if v.Verdict == "GAIN" {
				hasGain = true
			}
			if v.Verdict == "REGRESSION" {
				hasReg = true
			}
		}
		if hasGain && hasReg {
			verdict = "MIXED"
		} else if hasReg && verdict != "CHECK_MEASUREMENT" && verdict != "INCORRECT" {
			verdict = "REGRESSION"
		}
	}
	if rep.Passed && rep.Aggregate != nil && rep.Aggregate.Guardrail != nil {
		verdict = "GAIN" // the guardrail judges the total; single cases may stay undecided
	}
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
	ep, err := cfg.MemoryStore.AppendEpisode(memory.EpisodeInput{
		ID:            id,
		Kind:          "experiment",
		Parent:        filepath.Base(cfg.ControlPath),
		Cases:         cases,
		Family:        cfg.Family,
		Verdict:       verdict,
		OracleVersion: cfg.OracleVersion,
		Summary:       summary,
		ControlSrc:    ctrlSrc,
		CandidateSrc:  candSrc,
		Trace:         rep.DiagnosticTrace,
		PairedJSON:    pairedJSON,
	})
	if err == nil {
		rep.EpisodeRecorded = ep.ID
	}
}
