package funnel

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// checkPhysics cross-checks timed cases that have CaseSpecs against ByteFloor and Roofline.
// It returns true when any verdict was altered so the caller can recompute aggregate, UQ, and Markdown.
func (s *screenRun) checkPhysics() bool {
	cfg, rep := &s.cfg, &s.rep
	changed := false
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
			readBw := spec.ReadBandwidthGbps
			writeBw := spec.WriteBandwidthGbps
			copyBw := spec.BandwidthGbps
			if cfg.ArchSpec != nil {
				if copyBw <= 0 && cfg.ArchSpec.CopyBandwidthGBPS != nil {
					copyBw = *cfg.ArchSpec.CopyBandwidthGBPS
				}
				if readBw <= 0 && cfg.ArchSpec.PureReadBandwidthGBPS != nil {
					readBw = *cfg.ArchSpec.PureReadBandwidthGBPS
				}
				if writeBw <= 0 && cfg.ArchSpec.PureWriteBandwidthGBPS != nil {
					writeBw = *cfg.ArchSpec.PureWriteBandwidthGBPS
				}
			}
			hasDirBytes := spec.ReadBytes > 0 || spec.WriteBytes > 0
			hasDirBw := readBw > 0 || writeBw > 0
			totalBytes := spec.Bytes
			if hasDirBytes && totalBytes <= 0 {
				totalBytes = spec.ReadBytes + spec.WriteBytes
			}
			if totalBytes > 0 && (copyBw > 0 || hasDirBw) {
				var bf verify.ByteFloorResult
				var berr error
				if hasDirBytes || hasDirBw {
					var rbPtr, wbPtr *uint64
					if hasDirBytes {
						rb := uint64(spec.ReadBytes)
						wb := uint64(spec.WriteBytes)
						rbPtr, wbPtr = &rb, &wb
					}
					bf, berr = cfg.Verifier.ByteFloorDirectional(*v.CandidateUs, uint64(totalBytes), rbPtr, wbPtr, copyBw, readBw, writeBw, spec.LaunchUs, tol)
				} else {
					bf, berr = cfg.Verifier.ByteFloor(*v.CandidateUs, uint64(totalBytes), copyBw, spec.LaunchUs, tol)
				}
				if berr != nil {
					msg := fmt.Sprintf("case %d byte_floor check failed: %v", cid, berr)
					rep.Passed = false
					rep.Verdicts[i].Verdict = "CHECK_MEASUREMENT"
					rep.Verdicts[i].Reasons = append(rep.Verdicts[i].Reasons, msg)
					if rep.Reason == "" {
						rep.Reason = msg
					}
					changed = true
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
					changed = true
				}
			}
			if totalBytes > 0 && (copyBw > 0 || hasDirBw) && spec.PeakGflops > 0 {
				var rf verify.RooflineResult
				var rerr error
				if hasDirBytes || hasDirBw {
					var rbPtr, wbPtr *float64
					if hasDirBytes {
						rb, wb := spec.ReadBytes, spec.WriteBytes
						rbPtr, wbPtr = &rb, &wb
					}
					rf, rerr = cfg.Verifier.RooflineDirectional(*v.CandidateUs, spec.Flops, totalBytes, rbPtr, wbPtr, spec.PeakGflops, copyBw, readBw, writeBw, spec.LaunchUs)
				} else {
					rf, rerr = cfg.Verifier.Roofline(*v.CandidateUs, spec.Flops, totalBytes, spec.PeakGflops, copyBw, spec.LaunchUs)
				}
				if rerr != nil {
					msg := fmt.Sprintf("case %d roofline check failed: %v", cid, rerr)
					rep.Passed = false
					rep.Verdicts[i].Verdict = "CHECK_MEASUREMENT"
					rep.Verdicts[i].Reasons = append(rep.Verdicts[i].Reasons, msg)
					if rep.Reason == "" {
						rep.Reason = msg
					}
					changed = true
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
					changed = true
				}
			}
		}
	}
	return changed
}

// renderVerdictMarkdown mirrors crates/karsi-core/src/verdict.rs:render_verdict_markdown
// so VERDICT.md stays consistent after post-verdict physics overrides.
func renderVerdictMarkdown(results []verify.VerdictResult, title string) string {
	lines := []string{
		"# " + title,
		"",
		"| Case | Verdict | Control (us) | Candidate (us) | Reduction | Margin | Pairs | Reason |",
		"|---|---|---:|---:|---:|---:|---:|---|",
	}
	counts := make(map[string]int)
	for _, r := range results {
		ctrl := "—"
		if r.ControlUs != nil {
			ctrl = fmt.Sprintf("%.3f", *r.ControlUs)
		}
		cand := "—"
		if r.CandidateUs != nil {
			cand = fmt.Sprintf("%.3f", *r.CandidateUs)
		}
		red := "—"
		if r.MeanReductionPct != nil {
			red = fmt.Sprintf("%+.2f%%", *r.MeanReductionPct)
		}
		mrg := "—"
		if r.MarginPct != nil {
			mrg = fmt.Sprintf("±%.2f%%", *r.MarginPct)
		}
		reason := strings.ReplaceAll(strings.Join(r.Reasons, "; "), "|", "\\|")
		caseStr := fmt.Sprintf("%v", r.Case)
		lines = append(lines, fmt.Sprintf("| %s | `%s` | %s | %s | %s | %s | %d | %s |",
			caseStr, r.Verdict, ctrl, cand, red, mrg, r.NPairs, reason))
		counts[r.Verdict]++
	}
	lines = append(lines, "")
	summary := "none"
	if len(counts) > 0 {
		keys := make([]string, 0, len(counts))
		for k := range counts {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, fmt.Sprintf("%s=%d", k, counts[k]))
		}
		summary = strings.Join(parts, ", ")
	}
	lines = append(lines, "Summary: "+summary)
	return strings.Join(lines, "\n") + "\n"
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

func (s *screenRun) writeVerdict() error {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes, rows, vres := s.ctrlBytes, s.candBytes, s.rows, s.vres
	pairedDoc, _ := json.MarshalIndent(map[string]any{"rows": rows, "verdicts": vres.Verdicts}, "", "  ")
	raw := append(pairedDoc, '\n')
	if err := os.WriteFile(filepath.Join(cfg.OutputDir, "paired.json"), raw, 0o644); err != nil && cfg.Confirmation {
		return fmt.Errorf("%w: keep the samples of the re-test: %w", adapter.ErrInfra, err)
	}
	if cfg.Confirmation {
		rep.RetestEvidence = s.freezeRetest(raw)
	}
	if vres.Markdown != "" {
		mdPath := filepath.Join(cfg.OutputDir, "VERDICT.md")
		if err := os.WriteFile(mdPath, []byte(vres.Markdown), 0o644); err == nil {
			rep.VerdictMarkdownPath = mdPath
		}
	}
	recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), pairedDoc)
	return nil
}
