package harness

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// CorpusGateReport summarizes real-kernel precision (zero false-positive on clean kernels)
// and recall (interception rate on adversarial/buggy kernels) under Rust T0 + declarative rules.
type CorpusGateReport struct {
	CleanTotal        int      `json:"clean_total"`
	CleanPassed       int      `json:"clean_passed"`
	FalsePositives    []string `json:"false_positives,omitempty"`
	AdversarialTotal  int      `json:"adversarial_total"`
	AdversarialCaught int      `json:"adversarial_caught"`
	MissedAdversarial []string `json:"missed_adversarial,omitempty"`
	Recall            float64  `json:"recall"`
	SkippedGates      []string `json:"skipped_gates,omitempty"` // gates that could not run
}

func listKernelFiles(dir string) ([]string, error) {
	dir = strings.TrimSpace(dir)
	if dir == "" {
		return nil, nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		if ext := filepath.Ext(e.Name()); strings.EqualFold(ext, ".py") || verify.IsCompiledSourceExt(ext) {
			out = append(out, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(out)
	return out, nil
}

func loadPolicyFile(path string) (*verify.PreflightPolicy, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var pol verify.PreflightPolicy
	if err := json.Unmarshal(raw, &pol); err != nil {
		return nil, fmt.Errorf("parse lint policy %s: %w", path, err)
	}
	return &pol, nil
}

func parseRulesFromTree(tree Tree) ([]VerifierRule, error) {
	normTree := make(map[string]string, len(tree))
	for k, v := range tree {
		if nk, err := NormalizeRel(k); err == nil {
			normTree[nk] = v
		}
	}
	for _, key := range []string{"kb/verifier_rules.json", "verifier_rules.json", "rules/verifier_rules.json"} {
		raw, ok := normTree[key]
		if !ok {
			continue
		}
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			return nil, fmt.Errorf("parse %s: empty rules JSON", key)
		}
		var rules []VerifierRule
		if err := json.Unmarshal([]byte(trimmed), &rules); err != nil {
			return nil, fmt.Errorf("parse %s: %w", key, err)
		}
		if _, errs := compileRules(rules, nil); len(errs) > 0 {
			return nil, fmt.Errorf("invalid %s: %s", key, strings.Join(errs, "; "))
		}
		return withKnownScopes(rules), nil
	}
	return nil, nil
}

func hasErrorDiag(diags []verify.LintDiagnostic) bool {
	for _, d := range diags {
		sev := strings.ToLower(strings.TrimSpace(d.Severity))
		if sev == "" || sev == "error" {
			return true
		}
	}
	return false
}

// rejectedByRules says that the rules find an error in the kernel.
func rejectedByRules(src string, policy *verify.PreflightPolicy, rules, live []VerifierRule) bool {
	target := ruleTargetOf(policy, nil)
	return hasErrorDiag(CheckVerifierRules(src, target, newRulesForAnyTarget(target, rules, live)))
}

// kernelRejectedByGate says that the rules or the Rust linter find an error in the kernel.
func kernelRejectedByGate(src string, verifier *verify.Client, policy *verify.PreflightPolicy, rules, live []VerifierRule) (bool, error) {
	if rejectedByRules(src, policy, rules, live) {
		return true, nil
	}
	if verifier == nil {
		return false, fmt.Errorf("rust verifier client is required for T0 kernel corpus evaluation")
	}
	rep, err := verifier.LintKernel(src, policy)
	if err != nil {
		return false, fmt.Errorf("rust LintKernel IPC failed: %w", err)
	}
	return !rep.Passed || rep.ErrorCount > 0, nil
}

func walkKernelCorpus(cleanDir, adversarialDir string, fn func(path string, adversarial bool, src string) error) error {
	cleanFiles, err := listKernelFiles(cleanDir)
	if err != nil {
		return err
	}
	advFiles, err := listKernelFiles(adversarialDir)
	if err != nil {
		return err
	}
	for _, group := range []struct {
		files       []string
		adversarial bool
	}{
		{cleanFiles, false},
		{advFiles, true},
	} {
		for _, p := range group.files {
			raw, err := os.ReadFile(p)
			if err != nil {
				return err
			}
			if err := fn(p, group.adversarial, string(raw)); err != nil {
				return err
			}
		}
	}
	return nil
}

// EvaluateKernelCorpus evaluates Rust T0 + declarative verifier rules against real clean and adversarial kernel files.
// live are the rules in use; on kernels of an unknown target, only a rule outside of live must prove itself.
func EvaluateKernelCorpus(verifier *verify.Client, policyPath string, rules, live []VerifierRule, cleanDir, adversarialDir string) (CorpusGateReport, error) {
	var rep CorpusGateReport
	pol, err := loadPolicyFile(policyPath)
	if err != nil {
		return rep, err
	}
	var owned *verify.Client
	defer func() {
		if owned != nil {
			owned.Close()
		}
	}()
	err = walkKernelCorpus(cleanDir, adversarialDir, func(p string, adversarial bool, src string) error {
		if verifier == nil {
			c, cerr := verify.NewClient("")
			if cerr != nil {
				return fmt.Errorf("init rust verifier for corpus gate: %w", cerr)
			}
			owned, verifier = c, c
		}
		rej, lerr := kernelRejectedByGate(src, verifier, pol, rules, live)
		if lerr != nil {
			return lerr
		}
		if adversarial {
			rep.AdversarialTotal++
			if rej {
				rep.AdversarialCaught++
			} else {
				rep.MissedAdversarial = append(rep.MissedAdversarial, filepath.Base(p))
			}
			return nil
		}
		rep.CleanTotal++
		if rej {
			rep.FalsePositives = append(rep.FalsePositives, filepath.Base(p))
		} else {
			rep.CleanPassed++
		}
		return nil
	})
	if err != nil {
		return rep, err
	}
	if rep.AdversarialTotal > 0 {
		rep.Recall = float64(rep.AdversarialCaught) / float64(rep.AdversarialTotal)
	}
	err = appendPRCorpusCleanGate(&rep, rules, live)
	return rep, err
}

func loadDirectoryReplayCases(target RuleTarget, cleanDir, adversarialDir string) ([]RuleReplayCase, error) {
	var out []RuleReplayCase
	err := walkKernelCorpus(cleanDir, adversarialDir, func(p string, adversarial bool, src string) error {
		prefix := "clean:"
		if adversarial {
			prefix = "adv:"
		}
		out = append(out, RuleReplayCase{
			Name:      prefix + filepath.Base(p),
			Source:    src,
			Target:    target,
			ExpectHit: adversarial,
		})
		return nil
	})
	return out, err
}
