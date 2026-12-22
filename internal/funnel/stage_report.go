package funnel

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// checkPhysics cross-checks timed cases that have CaseSpecs against ByteFloor and Roofline.
func (s *screenRun) checkPhysics() {
	cfg, rep := &s.cfg, &s.rep
	if len(cfg.CaseSpecs) > 0 {
		for i := range rep.Verdicts {
			v := rep.Verdicts[i]
			cid, cerr := strconv.Atoi(fmt.Sprintf("%v", v.Case))
			if cerr != nil {
				continue
			}
			spec, ok := cfg.CaseSpecs[cid]
			if !ok || v.CandidateUs == nil || *v.CandidateUs <= 0 {
				continue
			}
			tol := spec.Tolerance
			if tol <= 0 {
				tol = 0.05
			}
			if spec.Bytes > 0 && spec.BandwidthGbps > 0 {
				bf, berr := cfg.Verifier.ByteFloor(*v.CandidateUs, uint64(spec.Bytes), spec.BandwidthGbps, spec.LaunchUs, tol)
				if berr != nil {
					msg := fmt.Sprintf("case %d byte_floor check failed: %v", cid, berr)
					rep.Passed = false
					rep.Verdicts[i].Verdict = "CHECK_MEASUREMENT"
					rep.Verdicts[i].Reasons = append(rep.Verdicts[i].Reasons, msg)
					if rep.Reason == "" {
						rep.Reason = msg
					}
					continue
				}
				if rep.ByteFloorReports == nil {
					rep.ByteFloorReports = make(map[int]verify.ByteFloorResult)
				}
				rep.ByteFloorReports[cid] = bf
				if bf.Suspicious {
					msg := fmt.Sprintf("case %d flagged SUSPICIOUS_TOO_FAST by byte_floor (%.2fus < floor %.2fus)", cid, bf.MeasuredUs, bf.ThresholdUs)
					rep.Passed = false
					rep.Verdicts[i].Verdict = "CHECK_MEASUREMENT"
					rep.Verdicts[i].Reasons = append(rep.Verdicts[i].Reasons, msg)
					rep.Reason = msg
				}
			}
			if spec.Bytes > 0 && spec.BandwidthGbps > 0 && spec.PeakGflops > 0 {
				rf, rerr := cfg.Verifier.Roofline(*v.CandidateUs, spec.Flops, spec.Bytes, spec.PeakGflops, spec.BandwidthGbps, spec.LaunchUs)
				if rerr != nil {
					msg := fmt.Sprintf("case %d roofline check failed: %v", cid, rerr)
					rep.Passed = false
					rep.Verdicts[i].Verdict = "CHECK_MEASUREMENT"
					rep.Verdicts[i].Reasons = append(rep.Verdicts[i].Reasons, msg)
					if rep.Reason == "" {
						rep.Reason = msg
					}
					continue
				}
				if rep.RooflineReports == nil {
					rep.RooflineReports = make(map[int]verify.RooflineResult)
				}
				rep.RooflineReports[cid] = rf
				if rf.Suspicious {
					msg := fmt.Sprintf("case %d flagged SUSPICIOUS_TOO_FAST by roofline (%.2fus < 95%% of ideal %.2fus, bound=%s)", cid, rf.MeasuredUs, rf.IdealUs, rf.Bound)
					rep.Passed = false
					rep.Verdicts[i].Verdict = "CHECK_MEASUREMENT"
					rep.Verdicts[i].Reasons = append(rep.Verdicts[i].Reasons, msg)
					if rep.Reason == "" {
						rep.Reason = msg
					}
				}
			}
		}
	}
}

// updateUQ feeds audit losses into CRC calibration and the drift monitor.
func (s *screenRun) updateUQ(hasGain, hasBad bool) {
	cfg, rep := &s.cfg, &s.rep
	losses := cfg.AuditLosses
	if cfg.UQStateFile != "" {
		ust := loadUQState(cfg.UQStateFile)
		if s.t1Rejected {
			fnLoss := 0.0
			if hasGain && !hasBad {
				fnLoss = 1.0
			}
			ust.AuditLosses = append(ust.AuditLosses, fnLoss)
			// Index 0 is the measure-all threshold (0 loss); index 1 is the early-stop threshold.
			ust.CRCLosses = append(ust.CRCLosses, []float64{0.0, fnLoss})
		}
		if len(cfg.AuditLosses) > 0 {
			ust.AuditLosses = append(ust.AuditLosses, cfg.AuditLosses...)
		}
		losses = ust.AuditLosses
		if len(ust.CRCLosses) > 0 {
			if crcRes, cerr := cfg.Verifier.CalibrateCRC(ust.CRCLosses, ust.Alpha, false, 42); cerr == nil {
				if kv, ok := crcRes["k"].(float64); ok {
					ust.LastK = int(kv)
				}
			}
		}
		if len(losses) > 0 {
			if mon, merr := cfg.Verifier.MonitorLoss(losses, ust.Alpha, ust.Delta); merr == nil && mon.Alarmed {
				rep.DriftAlarmed = true
				rep.UQResetTriggered = true
				ust.ResetCount++
				ust.AuditLosses = nil
				ust.CRCLosses = nil
				ust.LastK = 0
			}
		}
		saveUQState(cfg.UQStateFile, ust)
	} else if len(losses) > 0 {
		alpha := cfg.DriftAlpha
		if alpha <= 0 {
			alpha = 0.10
		}
		delta := cfg.DriftDelta
		if delta <= 0 {
			delta = 0.05
		}
		if mon, merr := cfg.Verifier.MonitorLoss(losses, alpha, delta); merr == nil {
			rep.DriftAlarmed = mon.Alarmed
		}
	}
}

func (s *screenRun) writeVerdict() {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes, rows, vres := s.ctrlBytes, s.candBytes, s.rows, s.vres
	pairedDoc, _ := json.MarshalIndent(map[string]any{"rows": rows, "verdicts": vres.Verdicts}, "", "  ")
	_ = os.WriteFile(filepath.Join(cfg.OutputDir, "paired.json"), append(pairedDoc, '\n'), 0o644)
	if vres.Markdown != "" {
		mdPath := filepath.Join(cfg.OutputDir, "VERDICT.md")
		if err := os.WriteFile(mdPath, []byte(vres.Markdown), 0o644); err == nil {
			rep.VerdictMarkdownPath = mdPath
		}
	}
	recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), pairedDoc)
}
