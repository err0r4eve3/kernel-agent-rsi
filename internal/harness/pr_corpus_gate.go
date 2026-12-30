package harness

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

type prCorpusCleanEntry struct {
	ID          string
	Vendor      string
	AfterSource string
	Target      RuleTarget
}

var (
	prCorpusOnce    sync.Once
	prCorpusEntries []prCorpusCleanEntry
)

func locateDefaultPRCorpusDir() string {
	var roots []string
	if wd, err := os.Getwd(); err == nil {
		dir := wd
		for i := 0; i < 6; i++ {
			roots = append(roots, filepath.Join(dir, "testdata", "verifier_pr_corpus"))
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	for _, cand := range roots {
		if info, err := os.Stat(filepath.Join(cand, "manifest.json")); err == nil && !info.IsDir() {
			return cand
		}
	}
	return ""
}

func loadPRCorpusCleanEntries(explicitDir string) ([]prCorpusCleanEntry, error) {
	if strings.TrimSpace(explicitDir) != "" {
		return readPRCorpusShards(explicitDir)
	}
	prCorpusOnce.Do(func() {
		dir := locateDefaultPRCorpusDir()
		if dir == "" {
			return
		}
		entries, err := readPRCorpusShards(dir)
		if err == nil {
			prCorpusEntries = entries
		}
	})
	return prCorpusEntries, nil
}

func readPRCorpusShards(dir string) ([]prCorpusCleanEntry, error) {
	var out []prCorpusCleanEntry
	for _, shard := range []string{"nvidia_pairs.jsonl", "amd_pairs.jsonl", "metax_pairs.jsonl"} {
		f, err := os.Open(filepath.Join(dir, shard))
		if err != nil {
			return nil, err
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 64*1024), 8*1024*1024)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			var row struct {
				ID          string `json:"id"`
				Vendor      string `json:"vendor"`
				Backend     string `json:"backend"`
				AfterSource string `json:"after_source"`
			}
			if err := json.Unmarshal([]byte(line), &row); err != nil {
				_ = f.Close()
				return nil, fmt.Errorf("parse %s: %w", shard, err)
			}
			target := ruleTargetOfBackend(row.Backend)
			if target.Backend == "maca" && target.WaveWidth == 0 {
				target.WaveWidth = 64
			}
			if target.Backend == "cuda" && target.WaveWidth == 0 {
				target.WaveWidth = 32
			}
			out = append(out, prCorpusCleanEntry{
				ID:          row.ID,
				Vendor:      row.Vendor,
				AfterSource: row.AfterSource,
				Target:      target,
			})
		}
		if err := sc.Err(); err != nil {
			_ = f.Close()
			return nil, err
		}
		_ = f.Close()
	}
	return out, nil
}

func isSandboxBoundaryTemplateRule(id string) bool {
	switch strings.TrimSpace(id) {
	case "ER-WARP64_MASK",
		"ER-NONCUDA-PTX-ASM",
		"ER-NON-CUDA-LIBDEVICE",
		"ER-TRITON-HOST-IMPORT",
		"ER-DYNAMIC-CPP-EXT",
		"ER-HIP-CUSTOM-LAUNCHER",
		"ER-TOLERANCE_BYPASS",
		"ER-HOST_IO_IN_KERNEL":
		return true
	default:
		return false
	}
}

func checkNewRulesAgainstPRCorpus(rules, live []VerifierRule, explicitDir string) []string {
	liveIDs := make(map[string]bool, len(live))
	for _, r := range live {
		liveIDs[r.ID] = true
	}
	var cand []VerifierRule
	for _, r := range rules {
		if liveIDs[r.ID] || isSandboxBoundaryTemplateRule(r.ID) {
			continue
		}
		cand = append(cand, r)
	}
	if len(cand) == 0 {
		return nil
	}
	entries, err := loadPRCorpusCleanEntries(explicitDir)
	if err != nil || len(entries) == 0 {
		return nil
	}
	var fps []string
	for _, ent := range entries {
		if hasErrorDiag(CheckVerifierRules(ent.AfterSource, ent.Target, cand)) {
			fps = append(fps, "pr_clean:"+ent.Vendor+":"+ent.ID)
			if len(fps) >= 16 {
				break
			}
		}
	}
	return fps
}

func appendPRCorpusCleanGate(rep *CorpusGateReport, rules, live []VerifierRule) {
	fps := checkNewRulesAgainstPRCorpus(rules, live, "")
	if len(fps) > 0 {
		rep.FalsePositives = append(rep.FalsePositives, fps...)
	}
}

func runEvolutionCorpusGates(cfg RuleEvolutionConfig, existing, merged []VerifierRule, rec *RuleEvolutionReceipt) (bool, error) {
	if cfg.CleanKernelDir != "" || cfg.AdversarialKernelDir != "" {
		baseCorpus, berr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, existing, existing, cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if berr != nil {
			return false, berr
		}
		candCorpus, cerr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, merged, existing, cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if cerr != nil {
			return false, cerr
		}
		if len(candCorpus.FalsePositives) > 0 {
			rec.Approved = false
			rec.FalsePositives = candCorpus.FalsePositives
			rec.Errors = append(rec.Errors, fmt.Sprintf("stage_a clean-corpus false positives under T0+rules: %v", candCorpus.FalsePositives))
			rec.ActiveRules = existing
			return false, nil
		}
		if candCorpus.AdversarialTotal > 0 && candCorpus.AdversarialCaught < baseCorpus.AdversarialCaught {
			rec.Approved = false
			rec.Errors = append(rec.Errors, fmt.Sprintf("stage_a regressed adversarial recall (%d/%d vs baseline %d/%d)",
				candCorpus.AdversarialCaught, candCorpus.AdversarialTotal, baseCorpus.AdversarialCaught, baseCorpus.AdversarialTotal))
			rec.ActiveRules = existing
			return false, nil
		}
	}
	if fps := checkNewRulesAgainstPRCorpus(merged, existing, ""); len(fps) > 0 {
		rec.Approved = false
		rec.FalsePositives = append(rec.FalsePositives, fps...)
		rec.Errors = append(rec.Errors, fmt.Sprintf("3-vendor PR corpus clean gate rejected overbroad rule(s): %v", fps))
		rec.ActiveRules = existing
		return false, nil
	}
	return true, nil
}
