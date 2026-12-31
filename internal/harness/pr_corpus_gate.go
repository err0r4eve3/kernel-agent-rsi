package harness

import (
	"bufio"
	"encoding/json"
	"errors"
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

// errNoPRCorpus says that this host has no corpus, for example because the program runs outside of the repository.
var errNoPRCorpus = errors.New("no 3-vendor PR corpus (testdata/verifier_pr_corpus) on this host")

// loadPRCorpusCleanEntries reads the corpus once for the process.
var loadPRCorpusCleanEntries = sync.OnceValues(func() ([]prCorpusCleanEntry, error) {
	manifest := locateTestdata(filepath.Join("verifier_pr_corpus", "manifest.json"))
	if manifest == "" {
		return nil, errNoPRCorpus
	}
	return readPRCorpusShards(filepath.Dir(manifest))
})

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

// checkNewRulesAgainstPRCorpus returns the fixed kernels that a new rule would reject. An error means that the corpus
// did not check the rules.
func checkNewRulesAgainstPRCorpus(rules, live []VerifierRule) ([]string, error) {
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
		return nil, nil
	}
	entries, err := loadPRCorpusCleanEntries()
	if err != nil {
		return nil, err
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
	return fps, nil
}

// checkNewRules returns the good kernels that a new rule would reject: the fixed kernels of the PR corpus, and the
// kernels that beat their baseline on a GPU. skipped names a corpus that this host does not have.
func checkNewRules(rules, live []VerifierRule) (hits, skipped []string, err error) {
	for _, check := range []func(rules, live []VerifierRule) ([]string, error){checkNewRulesAgainstPRCorpus, checkNewRulesAgainstKnownKernels} {
		found, err := check(rules, live)
		if errors.Is(err, errNoPRCorpus) || errors.Is(err, errNoKnownKernels) {
			skipped = append(skipped, err.Error())
		} else if err != nil {
			return nil, nil, err
		}
		hits = append(hits, found...)
	}
	return hits, skipped, nil
}

func appendNewRuleGate(rep *CorpusGateReport, rules, live []VerifierRule) error {
	hits, skipped, err := checkNewRules(rules, live)
	rep.FalsePositives = append(rep.FalsePositives, hits...)
	rep.SkippedGates = append(rep.SkippedGates, skipped...)
	return err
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
	hits, skipped, err := checkNewRules(merged, existing)
	if err != nil {
		return false, err
	}
	rec.SkippedGates = append(rec.SkippedGates, skipped...)
	if len(hits) > 0 {
		rec.Approved = false
		rec.FalsePositives = append(rec.FalsePositives, hits...)
		rec.Errors = append(rec.Errors, fmt.Sprintf("a new rule rejects kernels that are known to be good: %v", hits))
		rec.ActiveRules = existing
		return false, nil
	}
	return true, nil
}
