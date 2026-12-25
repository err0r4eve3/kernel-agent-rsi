package funnel

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *screenRun) readSources() (bool, error) {
	cfg := &s.cfg
	ctrlBytes, err := os.ReadFile(cfg.ControlPath)
	if err != nil {
		return false, err
	}
	candBytes, err := os.ReadFile(cfg.CandidatePath)
	if err != nil {
		return false, err
	}
	s.ctrlBytes, s.candBytes = ctrlBytes, candBytes
	return false, nil
}

func (s *screenRun) sources() [2]string {
	return [2]string{s.cfg.ControlPath, s.cfg.CandidatePath}
}

// T0: Rust static preflight.
func (s *screenRun) lintT0() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	if !cfg.SkipT0 {
		lintRep, err := cfg.Verifier.LintKernel(string(candBytes), verify.PolicyWithArch(cfg.Policy, cfg.ArchSpec))
		if err != nil {
			return false, err
		}
		if len(cfg.EvolvedRules) > 0 {
			for _, d := range harness.CheckVerifierRules(string(candBytes), cfg.EvolvedRules) {
				lintRep.Diagnostics = append(lintRep.Diagnostics, d)
				if strings.EqualFold(d.Severity, "error") {
					lintRep.ErrorCount++
					lintRep.Passed = false
				} else {
					lintRep.WarningCount++
				}
			}
		}
		rep.T0Lint = &lintRep
		if !lintRep.Passed {
			rep.StageReached = "T0"
			rep.PromotionStats.T0Rejected = 1
			var details []string
			for _, d := range lintRep.Diagnostics {
				if !strings.EqualFold(d.Severity, "error") {
					continue
				}
				entry := fmt.Sprintf("line %d %s: %s", d.Line, d.RuleID, d.Message)
				if ex := strings.TrimSpace(d.Excerpt); ex != "" {
					entry += " | " + ex
				}
				details = append(details, entry)
				if len(details) >= 6 {
					break
				}
			}
			rep.Reason = fmt.Sprintf("T0 preflight rejected candidate (%d error(s))", lintRep.ErrorCount)
			if len(details) > 0 {
				rep.DiagnosticTrace = strings.Join(details, "; ")
				rep.Reason += ": " + rep.DiagnosticTrace
			}
			recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
			return true, nil
		}
	}
	return false, nil
}

// compileImpact is the optional compile-only impact-radius screen (zero GPU timing).
func (s *screenRun) compileImpact() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	cacheRoot := s.cacheRoot
	if !cfg.CompileOnly {
		return false, nil
	}
	if cfg.T1Resident != nil {
		_ = cfg.T1Resident.Close()
	}
	sources := s.sources()
	mdLines := []string{
		"# COMPILE_IMPACT",
		"",
		"| Case | Status | Control Correct | Candidate Correct | Control Sig | Candidate Sig |",
		"|---:|---|---|---|---|---|",
	}
	allOK := true
	for _, caseID := range cfg.Cases {
		var pre [2]adapter.MeasureResult
		for side := 0; side < 2; side++ {
			rep.AdapterCalls++
			r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
				Ctx:         cfg.Ctx,
				DeviceIndex: cfg.DeviceIndex,
				SourcePath:  sources[side],
				Case:        caseID,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + caseID,
				CacheRoot:   cacheRoot,
			})
			if side == 0 {
				if err = s.controlCall(err); err == nil {
					err = controlFault(caseID, r)
				}
			}
			if err != nil {
				return false, err
			}
			pre[side] = r
		}
		status := "CHANGED"
		switch {
		case !pre[0].Correct || !pre[1].Correct:
			status = "BUILD_OR_CHECK_FAILED"
			allOK = false
		case pre[0].NativeSignature == nil || *pre[0].NativeSignature == "" || pre[1].NativeSignature == nil || *pre[1].NativeSignature == "":
			status = "MISSING_SIGNATURE"
			allOK = false
		case *pre[0].NativeSignature == *pre[1].NativeSignature:
			status = "UNCHANGED"
		}
		rep.CompileImpact = append(rep.CompileImpact, CompileImpactRow{
			Case:               caseID,
			Status:             status,
			ControlNativeSig:   pre[0].NativeSignature,
			CandidateNativeSig: pre[1].NativeSignature,
			ControlCorrect:     pre[0].Correct,
			CandidateCorrect:   pre[1].Correct,
		})
		shortSig := func(p *string) string {
			if p == nil || *p == "" {
				return "MISSING"
			}
			if len(*p) > 12 {
				return (*p)[:12]
			}
			return *p
		}
		mdLines = append(mdLines, fmt.Sprintf("| %d | `%s` | %t | %t | `%s` | `%s` |",
			caseID, status, pre[0].Correct, pre[1].Correct, shortSig(pre[0].NativeSignature), shortSig(pre[1].NativeSignature)))
	}
	impactJSON, _ := json.MarshalIndent(rep.CompileImpact, "", "  ")
	_ = os.WriteFile(filepath.Join(cfg.OutputDir, "compile_impact.json"), append(impactJSON, '\n'), 0o644)
	mdPath := filepath.Join(cfg.OutputDir, "COMPILE_IMPACT.md")
	_ = os.WriteFile(mdPath, []byte(strings.Join(mdLines, "\n")+"\n"), 0o644)
	rep.StageReached = "COMPILE_ONLY"
	rep.Passed = allOK
	rep.VerdictMarkdownPath = mdPath
	recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
	return true, nil
}
