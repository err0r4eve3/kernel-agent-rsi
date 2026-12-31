package datarsi

import (
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func buildCampaignBoard(
	dbPath, cid, state string,
	subs []store.Submission,
	audit CampaignTrajectoryAudit,
	budget BoardBudget,
	openFrictions []store.Friction,
) CampaignBoard {
	cb := CampaignBoard{
		DBPath:        dbPath,
		DBName:        filepath.Base(dbPath),
		CampaignID:    cid,
		CampaignState: state,
		ConfirmStatus: audit.Confirm.Status,
		ChampionID:    firstNonEmpty(audit.Confirm.ChampionID, audit.Shapes.ChampionSubmissionID),
		OracleSpeedup: audit.Shapes.OracleSynthesizedSpeedup,
		HeadroomPct:   audit.Shapes.SynthesisHeadroomPct,
		GPUUtilPct:    audit.Funnel.GPUUtilizationPct,
		SpanSeconds:   audit.Funnel.CampaignSpanSeconds,
		Budget:        budget,
		OpenFrictions: len(openFrictions),
	}

	ratchet := 1.0
	trailingBarren := 0
	hasRunning := false
	champCases := make(map[string][]BoardCaseBar)
	champKernel := make(map[string]BoardKernelStats)

	for _, s := range subs {
		if !s.Terminal() {
			hasRunning = true
		}
		var ex rawBoardExtra
		_ = json.Unmarshal([]byte(s.ResultJSON), &ex)
		ex.Verdict = strings.ToUpper(strings.TrimSpace(ex.Verdict))

		step, promoted := classifyBoardStep(s, ex, ratchet)
		if promoted && step.Speedup > ratchet {
			ratchet = step.Speedup
			trailingBarren = 0
		} else if s.Terminal() && s.Purpose != store.PurposeConfirm && s.Purpose != "ablate" {
			trailingBarren++
		}
		step.RatchetSpeedup = roundAudit(ratchet)
		cb.Steps = append(cb.Steps, step)

		if s.Purpose == "score" && s.State == store.SubmissionDone {
			if bars := extractCaseBars(ex); len(bars) > 0 {
				champCases[s.ID] = bars
			}
			champKernel[s.ID] = BoardKernelStats{
				GPUEventUs:  roundAudit(ex.GPUEventUs),
				NumRegs:     ex.NumRegs,
				NumSpills:   ex.NumSpills,
				SharedBytes: ex.SharedBytes,
			}
		}
	}

	cb.TrailingBarren = trailingBarren
	cb.InLoopSpeedup = resolveInLoopSpeedup(audit, ratchet)
	cb.ConfirmedSpeedup = resolveConfirmedSpeedup(audit, cb.InLoopSpeedup)
	if cb.ConfirmStatus == "CONFIRMED" && cb.ConfirmedSpeedup > 0 {
		cb.DisplaySpeedup = cb.ConfirmedSpeedup
	} else {
		cb.DisplaySpeedup = cb.InLoopSpeedup
	}

	if cb.ChampionID != "" {
		cb.Cases = champCases[cb.ChampionID]
		cb.Kernel = champKernel[cb.ChampionID]
	}
	populateCaseBounds(&cb)
	cb.Alerts = buildBoardAlerts(cb, audit, openFrictions)
	cb.Status = classifyCampaignStatus(cb, audit, len(subs), hasRunning)
	cb.Note = pickPrimaryNote(cb, hasRunning)
	return cb
}

func classifyBoardStep(s store.Submission, ex rawBoardExtra, ratchet float64) (BoardStep, bool) {
	st := BoardStep{
		Seq:        s.Seq,
		ID:         s.ID,
		Purpose:    s.Purpose,
		State:      s.State,
		GPUSeconds: roundAudit(float64(s.GPUMillis) / 1000.0),
		at:         s.FinishedAt,
	}
	if !s.Terminal() {
		st.Kind, st.Glyph, st.Tag = "pending", "○", strings.ToUpper(s.State)
		return st, false
	}
	if s.State == store.SubmissionInfra || s.State == store.SubmissionVoid {
		st.Kind, st.Glyph, st.Tag = "neutral", "◌", strings.ToUpper(s.State)
		return st, false
	}
	if s.ZeroGPUT0 || verify.CanonicalVerdict("", ex.ErrorStage) == "REJECTED_T0" || verify.CanonicalVerdict(ex.Verdict, "") == "REJECTED_T0" || len(ex.LintResult.Errors) > 0 {
		rule := "T0"
		if len(ex.LintResult.Errors) > 0 && ex.LintResult.Errors[0].RuleID != "" {
			rule = "T0:" + ex.LintResult.Errors[0].RuleID
		}
		st.Kind, st.Glyph, st.Tag = "t0", "✖", rule
		return st, false
	}
	switch s.Purpose {
	case store.PurposeConfirm:
		if ex.Verdict == "CONFIRMED" {
			st.Speedup = gainPctToSpeedup(ex.GainVsBaselinePct)
			st.Kind, st.Glyph, st.Tag = "confirm_ok", "✔", "CONFIRMED"
		} else {
			st.Kind, st.Glyph, st.Tag = "confirm_fail", "✖", firstNonEmpty(ex.Verdict, "NOT_CONFIRMED")
		}
		return st, false
	case "score":
		spd := scoreExtraSpeedup(ex)
		st.Speedup = roundAudit(spd)
		if verify.IsDisqualified(ex.Verdict, "") || (ex.CornerPassed != nil && !*ex.CornerPassed) || len(ex.Errors) > 0 {
			st.Kind, st.Glyph, st.Tag = "fail", "✖", compactFailTag(ex, s.Reason)
			return st, false
		}
		if (ex.Accepted || ex.Verdict == "GAIN") && spd > ratchet+1e-6 {
			st.Kind, st.Glyph, st.Tag = "champ", "★", "CHAMP"
			return st, true
		}
		if ex.Accepted || ex.Verdict == "GAIN" {
			st.Kind, st.Glyph, st.Tag = "gain", "▲", "GAIN"
			return st, false
		}
		st.Kind, st.Glyph, st.Tag = "neutral", "·", compactVerdict(ex.Verdict)
		return st, false
	case "ablate":
		st.Speedup = roundAudit(scoreExtraSpeedup(ex))
		st.Kind, st.Glyph, st.Tag = "neutral", "◇", "ABLATE"
		return st, false
	default: // quick
		if (ex.CornerPassed != nil && !*ex.CornerPassed) || len(ex.Errors) > 0 || verify.IsDisqualified(ex.Verdict, "") {
			st.Kind, st.Glyph, st.Tag = "fail", "✖", compactFailTag(ex, s.Reason)
			return st, false
		}
		st.Speedup = roundAudit(quickExtraSpeedup(ex))
		if ex.AllCases || strings.HasPrefix(ex.Verdict, "PASS") || st.Speedup >= 1.02 {
			st.Kind, st.Glyph, st.Tag = "quick_ok", "▲", "QUICK"
			return st, false
		}
		st.Kind, st.Glyph, st.Tag = "neutral", "·", "QUICK"
		return st, false
	}
}

func gainPctToSpeedup(pct float64) float64 {
	if pct > 0 && pct < 99.99 {
		ratio, _ := memory.SpeedupFromReductionPct(pct)
		return roundAudit(ratio)
	}
	return 0
}

func scoreExtraSpeedup(ex rawBoardExtra) float64 {
	if ex.GeomeanSpeedup > 0 {
		return ex.GeomeanSpeedup
	}
	if ex.ObjectiveSpeedup > 0 {
		return ex.ObjectiveSpeedup
	}
	if spd := gainPctToSpeedup(ex.GainVsBaselinePct); spd > 0 {
		return spd
	}
	bars := extractCaseBars(ex)
	if len(bars) == 0 {
		return 0
	}
	var sum float64
	for _, b := range bars {
		sum += math.Log(b.Speedup)
	}
	return math.Exp(sum / float64(len(bars)))
}

func quickExtraSpeedup(ex rawBoardExtra) float64 {
	if spd := scoreExtraSpeedup(ex); spd > 0 {
		return spd
	}
	var sum float64
	var n int
	for _, b := range ex.Buckets {
		if b.SpeedupVsRoot > 0 {
			sum += math.Log(b.SpeedupVsRoot)
			n++
		}
	}
	if n == 0 {
		return 0
	}
	return math.Exp(sum / float64(n))
}

func extractCaseBars(ex rawBoardExtra) []BoardCaseBar {
	var out []BoardCaseBar
	for _, c := range ex.Cases {
		cu := effectiveCaseUs(c.CandidateUs, c.GPUEventUs)
		if c.BaselineUs > 0 && cu > 0 {
			out = append(out, BoardCaseBar{
				Case:    c.Case,
				Speedup: roundAudit(c.BaselineUs / cu),
			})
		}
	}
	slices.SortFunc(out, func(a, b BoardCaseBar) int { return a.Case - b.Case })
	return out
}

func compactFailTag(ex rawBoardExtra, reason string) string {
	raw := strings.ToLower(firstNonEmpty(ex.CornerError, strings.Join(ex.Errors, " "), reason, ex.Verdict))
	switch {
	case strings.Contains(raw, "compilationerror") || strings.Contains(raw, "compile"):
		return "COMPILE"
	case strings.Contains(raw, "near_tie") || strings.Contains(raw, "1ulp") || strings.Contains(raw, "1-ulp"):
		return "1-ULP"
	case strings.Contains(raw, "corner_check"):
		return "CORNER"
	case strings.Contains(raw, "check-multi") || strings.Contains(raw, "incorrect"):
		return "CHECK"
	case strings.Contains(raw, "timeout"):
		return "TIMEOUT"
	default:
		return compactVerdict(firstNonEmpty(ex.Verdict, "FAIL"))
	}
}

func compactVerdict(v string) string {
	switch {
	case v == "NO_GAIN" || v == "NEUTRAL":
		return "FLAT"
	case verify.IsSlowerVerdict(v):
		return "REGR"
	case verify.OutcomeOf(v, "") == verify.OutcomeUndecided:
		return "NOISY"
	case v == "":
		return "—"
	default:
		if len(v) > 10 {
			return v[:10]
		}
		return v
	}
}

func resolveInLoopSpeedup(audit CampaignTrajectoryAudit, ratchet float64) float64 {
	// Prefer ratchet / confirm InLoopGainPct first so IN-LOOP and CONFIRM stay locked to the exact same objective metric.
	if ratchet > 1.0 {
		return roundAudit(ratchet)
	}
	if spd := gainPctToSpeedup(audit.Confirm.InLoopGainPct); spd > 0 {
		return spd
	}
	if audit.Shapes.ChampionGeomeanSpeedup > 0 {
		return audit.Shapes.ChampionGeomeanSpeedup
	}
	return 1.0
}

func resolveConfirmedSpeedup(audit CampaignTrajectoryAudit, inLoop float64) float64 {
	if audit.Confirm.Status != "CONFIRMED" {
		return 1.0
	}
	if spd := gainPctToSpeedup(audit.Confirm.ConfirmedGainPct); spd > 0 {
		return spd
	}
	if inLoop > 0 {
		return inLoop
	}
	return 1.0
}

func populateCaseBounds(cb *CampaignBoard) {
	if len(cb.Cases) == 0 {
		return
	}
	minS, maxS := math.MaxFloat64, 0.0
	regr := 0
	for _, c := range cb.Cases {
		if c.Speedup < minS {
			minS = c.Speedup
		}
		if c.Speedup > maxS {
			maxS = c.Speedup
		}
		if c.Speedup < 0.98 {
			regr++
		}
	}
	cb.MinCaseSpeedup = roundAudit(minS)
	cb.MaxCaseSpeedup = roundAudit(maxS)
	cb.RegressedCases = regr
}

func buildBoardAlerts(cb CampaignBoard, audit CampaignTrajectoryAudit, openFrictions []store.Friction) []string {
	var alerts []string
	add := func(msg string) {
		if msg != "" && len(alerts) < 3 {
			alerts = append(alerts, msg)
		}
	}
	if audit.Confirm.Status == "NOT_CONFIRMED" {
		why := "鲜种复测未通过"
		if audit.Confirm.NearTieSeedFlip {
			why = "鲜种复测 1-ULP 近并列翻转"
		} else if audit.Confirm.PrimaryFailureReason != "" {
			cleaned := audit.Confirm.PrimaryFailureReason
			for _, pfx := range []string{"confirmation failed: ", "T1 correctness failed on ", "T2 performance "} {
				if strings.HasPrefix(strings.ToLower(cleaned), strings.ToLower(pfx)) {
					cleaned = cleaned[len(pfx):]
				}
			}
			why = clipText(cleaned, 56)
		}
		add("终审未确认: " + why)
	}
	if cb.CampaignState == "active" && cb.TrailingBarren >= 4 {
		add(fmt.Sprintf("连续 %d 步未刷新冠军，检查是否陷入局部盲猜", cb.TrailingBarren))
	}
	if audit.Funnel.AgentStallAlert {
		add(fmt.Sprintf("Agent 思考间隔异常 (最长 %.0fs)", audit.Funnel.MaxAgentIdleGapSec))
	}
	for _, sig := range audit.T0Signals {
		if sig.SuspectFalsePositive {
			add(fmt.Sprintf("T0 %s 疑似误杀 (%d 次)", sig.RuleID, sig.SubmissionHits))
		} else if sig.SubmissionHits >= 2 {
			add(fmt.Sprintf("T0 %s 重复拦截 %d 次", sig.RuleID, sig.SubmissionHits))
		}
	}
	if len(audit.GateGaps) > 0 {
		add(fmt.Sprintf("quick 通过但 score 失败 %d 次 (%s)", len(audit.GateGaps), audit.GateGaps[0].ScoreVerdict))
	}
	if cb.Kernel.NumSpills > 0 {
		add(fmt.Sprintf("冠军核存在寄存器溢出 (%d spills)", cb.Kernel.NumSpills))
	}
	for _, f := range openFrictions {
		add(fmt.Sprintf("未解摩擦 [%s x%d]: %s", f.Kind, f.Hits, clipText(f.Text, 44)))
	}
	if cb.HeadroomPct >= 3.0 {
		add(fmt.Sprintf("历史候选具备 +%.1f%% 分桶合成空间 (%.2fx -> %.2fx)", cb.HeadroomPct, cb.InLoopSpeedup, cb.OracleSpeedup))
	}
	return alerts
}

func classifyCampaignStatus(cb CampaignBoard, audit CampaignTrajectoryAudit, totalSubs int, hasRunning bool) string {
	if totalSubs == 0 {
		return BoardStatusIdle
	}
	if cb.ConfirmStatus == "NOT_CONFIRMED" {
		return BoardStatusFlip
	}
	if cb.ConfirmStatus == "CONFIRMED" && cb.CampaignState != "active" {
		return BoardStatusConfirmed
	}
	if cb.CampaignState == "active" {
		if cb.TrailingBarren >= 4 || audit.Funnel.AgentStallAlert || cb.OpenFrictions > 0 {
			return BoardStatusStall
		}
		return BoardStatusRunning
	}
	if hasRunning {
		return BoardStatusRunning
	}
	if audit.Funnel.AgentStallAlert || cb.OpenFrictions > 0 {
		return BoardStatusStall
	}
	return BoardStatusDone
}

func pickPrimaryNote(cb CampaignBoard, hasRunning bool) string {
	if len(cb.Alerts) > 0 {
		return cb.Alerts[0]
	}
	if hasRunning {
		return "评测执行中"
	}
	if cb.ConfirmStatus == "CONFIRMED" {
		if cb.HeadroomPct >= 1.5 {
			return fmt.Sprintf("已确认 (+%.1f%% 合成余量)", cb.HeadroomPct)
		}
		return "鲜种复测通过"
	}
	if len(cb.Steps) > 0 {
		last := cb.Steps[len(cb.Steps)-1]
		return fmt.Sprintf("最新 #%d %s (%s)", last.Seq, last.Purpose, last.Tag)
	}
	return "等待首次提交"
}

func computeBoardRollup(camps []CampaignBoard) BoardRollup {
	r := BoardRollup{TotalCampaigns: len(camps)}
	var logInLoop, logConfirmed float64
	var nGeomean int
	for _, c := range camps {
		r.TotalSubmissions += len(c.Steps)
		r.TotalGPUSeconds += c.Budget.UsedGPUSeconds
		r.AlertCount += len(c.Alerts)
		switch c.Status {
		case BoardStatusRunning:
			r.ActiveCampaigns++
		case BoardStatusConfirmed:
			r.ConfirmedCampaigns++
		case BoardStatusFlip:
			r.FlipCampaigns++
		case BoardStatusStall:
			r.StallCampaigns++
		}
		inSpd := c.InLoopSpeedup
		if inSpd <= 0 {
			inSpd = 1.0
		}
		confSpd := 1.0
		if c.ConfirmStatus == "CONFIRMED" && c.ConfirmedSpeedup > 0 {
			confSpd = c.ConfirmedSpeedup
		}
		if len(c.Steps) > 0 {
			logInLoop += math.Log(inSpd)
			logConfirmed += math.Log(confSpd)
			nGeomean++
		}
	}
	r.TotalGPUSeconds = roundAudit(r.TotalGPUSeconds)
	if nGeomean > 0 {
		r.InLoopGeomean = roundAudit(math.Exp(logInLoop / float64(nGeomean)))
		r.ConfirmedGeomean = roundAudit(math.Exp(logConfirmed / float64(nGeomean)))
	}
	return r
}
