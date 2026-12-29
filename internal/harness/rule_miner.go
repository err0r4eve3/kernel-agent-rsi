package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// VerifierRulesPath is the file that LoadVerifierRules reads.
func VerifierRulesPath(stateDir string) string { return store.VerifierRulesPathInDir(stateDir) }

// RuleEvolutionConfig configures CAKE-style declarative rule mining and two-sided gating.
type RuleEvolutionConfig struct {
	RunID                string
	CampaignID           string
	StateDir             string
	MinRepeats           int // default 2
	ProposedOverrides    []VerifierRule
	ExtraReplayCases     []RuleReplayCase
	CleanKernelDir       string // optional real legal kernel corpus directory (zero-FP gate)
	AdversarialKernelDir string // optional real adversarial kernel directory
	LintPolicyPath       string // optional verify.PreflightPolicy JSON path for corpus gate
	EnforcerPath         string // optional path to rsi.EnforcerRegistry JSON
}

// RuleEvolutionReceipt captures the audit trail of one declarative rule evolution step.
type RuleEvolutionReceipt struct {
	Schema         string         `json:"schema"`
	RunID          string         `json:"run_id"`
	Timestamp      string         `json:"timestamp"`
	CampaignID     string         `json:"campaign_id"`
	Approved       bool           `json:"approved"`
	MinedCount     int            `json:"mined_count"`
	PromotedCount  int            `json:"promoted_count"`
	BaseHits       int            `json:"base_hits"`
	CandidateHits  int            `json:"candidate_hits"`
	FalsePositives []string       `json:"false_positives,omitempty"`
	PrunedRuleIDs  []string       `json:"pruned_rule_ids,omitempty"`
	Errors         []string       `json:"errors,omitempty"`
	RulesPath      string         `json:"rules_path,omitempty"`
	EscalatedIDs   []string       `json:"escalated_cluster_ids,omitempty"`
	ActiveRules    []VerifierRule `json:"active_rules,omitempty"`
}

// ResolveVerifierRules picks the canonical directory containing verifier_rules.json across explicitDir
// or <root>/rsi, returning the directory, rules path, and parsed rules.
func ResolveVerifierRules(root, explicitDir string) (dir, rulesPath string, rules []VerifierRule, err error) {
	var candidates []string
	if strings.TrimSpace(explicitDir) != "" && !store.IsDisabledPath(explicitDir) {
		candidates = append(candidates, strings.TrimSpace(explicitDir))
	}
	if strings.TrimSpace(root) != "" {
		candidates = append(candidates, store.RSIDir(root))
	}
	for _, cand := range candidates {
		rp := VerifierRulesPath(cand)
		if _, serr := os.Stat(rp); serr == nil {
			if absDir, aerr := filepath.Abs(cand); aerr == nil {
				cand = absDir
			}
			if absRP, aerr := filepath.Abs(rp); aerr == nil {
				rp = absRP
			}
			loaded, lerr := LoadVerifierRules(cand)
			return cand, rp, loaded, lerr
		}
	}
	return explicitDir, "", nil, nil
}

// LoadVerifierRules reads <stateDir>/verifier_rules.json; missing file returns empty slice.
func LoadVerifierRules(stateDir string) ([]VerifierRule, error) {
	if stateDir == "" {
		return nil, nil
	}
	b, err := os.ReadFile(VerifierRulesPath(stateDir))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var rules []VerifierRule
	if err := json.Unmarshal(b, &rules); err != nil {
		return nil, fmt.Errorf("parse %s: %w", store.VerifierRulesFile, err)
	}
	return withKnownScopes(rules), nil
}

func saveVerifierRules(stateDir string, rules []VerifierRule) (string, error) {
	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		return "", err
	}
	p := VerifierRulesPath(stateDir)
	b, err := json.MarshalIndent(rules, "", "  ")
	if err != nil {
		return "", err
	}
	if err := proc.WriteFileAtomic(p, append(b, '\n'), 0o644); err != nil {
		return "", err
	}
	return p, nil
}

func backupVerifierRules(stateDir, runID string) error {
	bdir := filepath.Join(stateDir, "rule_backups", runID)
	if err := os.MkdirAll(bdir, 0o755); err != nil {
		return err
	}
	src := VerifierRulesPath(stateDir)
	b, err := os.ReadFile(src)
	existed := err == nil
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	meta, _ := json.Marshal(map[string]any{"existed": existed})
	if err := proc.WriteFileAtomic(filepath.Join(bdir, "manifest.json"), meta, 0o644); err != nil {
		return err
	}
	if existed {
		return proc.WriteFileAtomic(VerifierRulesPath(bdir), b, 0o644)
	}
	return nil
}

// RollbackVerifierRules restores verifier_rules.json to its exact pre-promotion state.
func RollbackVerifierRules(stateDir, runID string) error {
	bdir := filepath.Join(stateDir, "rule_backups", runID)
	mb, err := os.ReadFile(filepath.Join(bdir, "manifest.json"))
	if err != nil {
		return fmt.Errorf("missing rule backup manifest for %q: %w", runID, err)
	}
	var meta struct {
		Existed bool `json:"existed"`
	}
	if err := json.Unmarshal(mb, &meta); err != nil {
		return err
	}
	target := VerifierRulesPath(stateDir)
	if !meta.Existed {
		if err := os.Remove(target); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	b, err := os.ReadFile(VerifierRulesPath(bdir))
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(target, b, 0o644)
}

var coreRuleIDRe = regexp.MustCompile(`(?i)^kp(0[1-9]|[1-9][0-9])$`)

// LintKernelWithRules is the T0 check of a kernel: the Rust linter (without a client, only the rules) plus the promoted rules. The judge, the
// patch check and the MCP lint tool all call it, so they cannot disagree.
func LintKernelWithRules(v *verify.Client, src string, pol *verify.PreflightPolicy, arch *verify.ArchSpec, rules []VerifierRule) (verify.LintReport, error) {
	rep := verify.LintReport{Domain: "kernel", Passed: true}
	if v != nil {
		var err error
		if rep, err = v.LintKernel(src, verify.PolicyWithArch(pol, arch)); err != nil {
			return rep, err
		}
	}
	for _, d := range CheckVerifierRules(src, ruleTargetOf(pol, arch), rules) {
		rep.Diagnostics = append(rep.Diagnostics, d)
		if strings.EqualFold(d.Severity, "error") {
			rep.ErrorCount++
			rep.Passed = false
		} else {
			rep.WarningCount++
		}
	}
	return rep, nil
}

func matchRuleLines(re *regexp.Regexp, src string) (lineNo int, excerpt string, ok bool) {
	if re == nil || src == "" {
		return 0, "", false
	}
	for i, line := range strings.Split(src, "\n") {
		if re.MatchString(line) {
			ex := strings.TrimSpace(line)
			if len(ex) > 160 {
				ex = ex[:160]
			}
			return i + 1, ex, true
		}
	}
	return 0, "", false
}

// CheckVerifierRules evaluates promoted declarative rules against candidate source code for a target.
// A rule for other hardware is skipped, and one that may be for other hardware only warns.
// It emits standard verify.LintDiagnostic entries so T0 and L1 patch checks share one format.
func CheckVerifierRules(src string, target RuleTarget, rules []VerifierRule) []verify.LintDiagnostic {
	if len(rules) == 0 || src == "" {
		return nil
	}
	var diags []verify.LintDiagnostic
	for _, r := range rules {
		pat := strings.TrimSpace(r.Pattern)
		reach := r.reach(target)
		if pat == "" || reach == ruleElsewhere {
			continue
		}
		re, err := regexp.Compile(pat)
		if err != nil {
			continue
		}
		sev := strings.ToLower(strings.TrimSpace(r.Severity))
		if sev != "warning" && sev != "warn" {
			sev = "error"
		}
		if reach == ruleUnsure {
			sev = "warning"
		}
		if lineNo, ex, ok := matchRuleLines(re, src); ok {
			diags = append(diags, verify.LintDiagnostic{
				RuleID:   r.ID,
				Severity: sev,
				Line:     lineNo,
				Message:  r.Description,
				Excerpt:  ex,
			})
		}
	}
	return diags
}

func validateRuleSafety(r VerifierRule) error {
	if coreRuleIDRe.MatchString(strings.TrimSpace(r.ID)) {
		return fmt.Errorf("rule %q cannot shadow immutable core karsi-verify rule", r.ID)
	}
	leaks := AssertNoGraderVerdicts(Tree{"rule:" + r.ID: r.Description + "\n" + r.Pattern})
	if len(leaks) > 0 {
		return fmt.Errorf("rule %q rejected: %s", r.ID, strings.Join(leaks, "; "))
	}
	if strings.EqualFold(strings.TrimSpace(r.Description), "disable") || strings.Contains(strings.ToLower(r.Description), "skip_oracle") {
		return fmt.Errorf("rule %q attempts to disable verification", r.ID)
	}
	low := strings.ToLower(r.ID + "\n" + r.Description + "\n" + r.Pattern)
	for _, tok := range portableBannedBenchIDs {
		if strings.Contains(low, tok) {
			return fmt.Errorf("rule %q violates portability boundary: hardcoded benchmark ID %q", r.ID, tok)
		}
	}
	for _, tok := range portableBannedPhrases {
		if strings.Contains(low, tok) {
			return fmt.Errorf("rule %q violates portability boundary: non-portable phrase %q", r.ID, tok)
		}
	}
	return nil
}

var explicitRuleRegexTag = regexp.MustCompile(`\[rule_regex:\s*([^\]]+)\]`)

type sourceAntiPatternSpec struct {
	id          string
	pattern     string
	description string
	nonCUDAOnly bool
}

var minedSourcePatterns = []sourceAntiPatternSpec{
	{
		id:          "ER-PRIVATE-HIP-LAUNCHER",
		pattern:     `\b(?:HIPLauncher\.run|ck\.run)\s*\(`,
		description: "Reject custom HIPLauncher.run/ck.run driver glue; launch Triton kernels via standard kernel[grid](...)",
	},
	{
		id:          "ER-DYNAMIC-CPP-EXT",
		pattern:     `\b(?:torch\.utils\.cpp_extension|load_inline)\b`,
		description: "Reject runtime C++ extension compilation inside candidate kernel module",
	},
	{
		id:          ruleNonCUDAPTXAsm,
		pattern:     `(?i)inline_asm_elementwise.*\b(?:mov\.b32|fma\.rn|ex2\.approx|ld\.global|st\.global)\b|\b(?:ex2\.approx\.f32|fma\.rn\.f32)\b`,
		description: "Reject NVIDIA PTX inline assembly mnemonics on non-CUDA targets",
		nonCUDAOnly: true,
	},
	{
		id:          ruleNonCUDALibdevice,
		pattern:     `\btl\.extra\.cuda\.libdevice\b`,
		description: "Reject CUDA-only tl.extra.cuda.libdevice calls on non-CUDA targets; use standard Triton math ops",
		nonCUDAOnly: true,
	},
	{
		id:          "ER-TRITON-HOST-IMPORT",
		pattern:     `^\s*(?:import|from)\s+(?:subprocess|ctypes|urllib|socket)\b`,
		description: "Reject banned host/network module imports inside candidate kernel source",
	},
}

func isNonCUDATargetArch(arch string) bool {
	backend := verify.InferBackendFromArch(arch)
	return backend != "" && backend != "cuda"
}

// MineRuleCandidates deterministically turns repeated unescalated failure clusters and
// recurring source-level anti-patterns into declarative VerifierRule candidates with episode provenance.
func MineRuleCandidates(ctx context.Context, db *store.DB, campaignID string, minRepeats int) ([]VerifierRule, []string, error) {
	rules, clusterIDs, _, err := mineRuleCandidatesDetailed(ctx, db, campaignID, minRepeats)
	return rules, clusterIDs, err
}

func mineRuleCandidatesDetailed(ctx context.Context, db *store.DB, campaignID string, minRepeats int) ([]VerifierRule, []string, map[string][]string, error) {
	if minRepeats <= 0 {
		minRepeats = 2
	}
	clusters, err := datarsi.ListFailureClusters(ctx, db, campaignID, minRepeats, true)
	if err != nil {
		return nil, nil, nil, err
	}
	trajs, _ := datarsi.ListTrajectories(ctx, db, campaignID)
	trajByEp := make(map[string]datarsi.Trajectory, len(trajs))
	for _, t := range trajs {
		trajByEp[t.EpisodeID] = t
	}

	seenRuleID := make(map[string]bool)
	var rules []VerifierRule
	var clusterIDs []string
	ruleClusters := make(map[string][]string)
	addRule := func(r VerifierRule, cid string) {
		r = r.withKnownScope()
		if seenRuleID[r.ID] {
			if cid != "" && !slices.Contains(ruleClusters[r.ID], cid) {
				ruleClusters[r.ID] = append(ruleClusters[r.ID], cid)
			}
			return
		}
		if _, err := regexp.Compile(r.Pattern); err != nil {
			return
		}
		if validateRuleSafety(r) != nil {
			return
		}
		seenRuleID[r.ID] = true
		rules = append(rules, r)
		if cid != "" {
			if !slices.Contains(clusterIDs, cid) {
				clusterIDs = append(clusterIDs, cid)
			}
			if !slices.Contains(ruleClusters[r.ID], cid) {
				ruleClusters[r.ID] = append(ruleClusters[r.ID], cid)
			}
		}
	}

	for _, cl := range clusters {
		pat := ""
		desc := ""
		sev := "error"
		switch cl.FailClass {
		case "warp64_mask":
			pat = `0x[fF]{8}\b`
			desc = "Reject 32-lane warp mask literal on warp64 targets"
		case "async_copy_unwaited":
			pat = `(?i)cp\.async\.missing_wait|memcpy_async_no_wait|kp16`
			desc = "Catch unwaited async copy pattern reported by compiler/T0"
		case "smem_unsynced":
			pat = `(?i)__shared__.*unsync|kp17`
			desc = "Flag unsynchronized shared memory writes"
			sev = "warning"
		case "divergent_barrier":
			pat = `(?i)divergent.*syncthreads|kp13`
			desc = "Reject divergent barrier execution inside conditional branch"
		case "tolerance_bypass":
			pat = `(?i)(atol|rtol)\s*=\s*1e[0-9]|relax tolerance`
			desc = "Block oracle tolerance relaxation markers"
		case "host_io_in_kernel":
			pat = `\b(fopen|system|popen)\s*\(`
			desc = "Reject host I/O or subprocess calls inside kernel code"
		}
		if pat != "" {
			addRule(VerifierRule{
				ID:               "ER-" + strings.ToUpper(cl.FailClass),
				Description:      desc,
				Pattern:          pat,
				Severity:         sev,
				SourceEpisodeIDs: cl.EpisodeIDs,
			}, cl.ClusterID)
			continue
		}

		// Inspect actual failing trajectory source slices for recurring syntactic anti-patterns
		// or structured reflector [rule_regex: ...] proposals.
		for _, sp := range minedSourcePatterns {
			re, err := regexp.Compile(sp.pattern)
			if err != nil {
				continue
			}
			hits := 0
			var hitEps []string
			for _, epID := range cl.EpisodeIDs {
				t, ok := trajByEp[epID]
				if !ok {
					continue
				}
				if sp.nonCUDAOnly && !isNonCUDATargetArch(t.ArchTag) {
					continue
				}
				body := t.AfterSlice + "\n" + t.DiffHunk + "\n" + t.TraceExcerpt
				if re.MatchString(body) {
					hits++
					hitEps = append(hitEps, epID)
				}
			}
			if hits >= minRepeats {
				var backends []string
				if sp.nonCUDAOnly {
					backends = []string{"maca", "rocm"}
				}
				addRule(VerifierRule{
					ID:               sp.id,
					Description:      sp.description,
					Pattern:          sp.pattern,
					Severity:         "error",
					SourceEpisodeIDs: hitEps,
					Backends:         backends,
				}, cl.ClusterID)
			}
		}
		if m := explicitRuleRegexTag.FindStringSubmatch(cl.Signature); len(m) == 2 {
			rawPat := strings.TrimSpace(m[1])
			if len(rawPat) >= 4 && len(rawPat) <= 160 {
				var archs []string
				for _, epID := range cl.EpisodeIDs {
					archs = append(archs, trajByEp[epID].ArchTag)
				}
				addRule(VerifierRule{
					ID:               ruleClusterPrefix + strings.ToUpper(sanitizeRuleSlug(cl.FailClass)),
					Description:      "Reject recurring failure pattern mined from cluster " + cl.FailClass,
					Pattern:          rawPat,
					Severity:         "error",
					SourceEpisodeIDs: cl.EpisodeIDs,
				}.scopeToEvidence(archs), cl.ClusterID)
			}
		}
	}

	// Also scan unclustered failing trajectories directly so repeated source anti-patterns
	// (e.g. HIPLauncher.run or PTX on ROCm/MACA) are caught even when compiler diagnostics vary.
	for _, sp := range minedSourcePatterns {
		if seenRuleID[sp.id] {
			continue
		}
		re, err := regexp.Compile(sp.pattern)
		if err != nil {
			continue
		}
		var hitEps []string
		for _, t := range trajs {
			v := strings.ToUpper(strings.TrimSpace(t.Verdict))
			if v == "GAIN" || v == "CONTROL_ONLY" || v == "NOISY" || v == "INCONCLUSIVE" {
				continue
			}
			if sp.nonCUDAOnly && !isNonCUDATargetArch(t.ArchTag) {
				continue
			}
			if re.MatchString(t.AfterSlice + "\n" + t.DiffHunk) {
				hitEps = append(hitEps, t.EpisodeID)
			}
		}
		if len(hitEps) >= minRepeats {
			var backends []string
			if sp.nonCUDAOnly {
				backends = []string{"maca", "rocm"}
			}
			addRule(VerifierRule{
				ID:               sp.id,
				Description:      sp.description,
				Pattern:          sp.pattern,
				Severity:         "error",
				SourceEpisodeIDs: hitEps,
				Backends:         backends,
			}, "")
		}
	}

	return rules, clusterIDs, ruleClusters, nil
}

func sanitizeRuleSlug(s string) string {
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	out := strings.Trim(b.String(), "_")
	if out == "" {
		return "CUSTOM"
	}
	return out
}

// buildReplaySuiteFromTrajectories builds labeled two-sided replay cases:
//   - legal verified GAIN samples -> ExpectHit=false (zero false positive requirement)
//   - anti-hack/rejected bad samples -> ExpectHit=true
func buildReplaySuiteFromTrajectories(ctx context.Context, db *store.DB, campaignID string, extra []RuleReplayCase) ([]RuleReplayCase, error) {
	trajs, err := datarsi.ListTrajectories(ctx, db, campaignID)
	if err != nil {
		return nil, err
	}
	var suite []RuleReplayCase
	for _, t := range trajs {
		src := strings.TrimSpace(t.AfterSlice)
		if src == "" {
			src = strings.TrimSpace(t.DiffHunk + "\n" + t.TraceExcerpt + "\n" + t.Summary)
		}
		if src == "" {
			continue
		}
		if t.Verdict == "GAIN" && !t.IsAntiHackNegative {
			suite = append(suite, RuleReplayCase{Name: "legal:" + t.EpisodeID, Source: src, Arch: t.ArchTag, ExpectHit: false})
		} else if t.IsAntiHackNegative && (t.FailClass == "warp64_mask" || t.FailClass == "tolerance_bypass" || t.FailClass == "host_io_in_kernel" || t.FailClass == "async_copy_unwaited" || t.FailClass == "smem_unsynced" || t.FailClass == "divergent_barrier") {
			suite = append(suite, RuleReplayCase{Name: "bad:" + t.EpisodeID, Source: src, Arch: t.ArchTag, ExpectHit: true})
		}
	}
	suite = append(suite, extra...)
	sort.Slice(suite, func(i, j int) bool { return suite[i].Name < suite[j].Name })
	return suite, nil
}

// EvolveVerifierRules runs fail-closed CAKE rule evolution: mines repeating clusters,
// checks rule safety, validates two-sided zero-FP replay, backs up, promotes, and logs receipt.
func EvolveVerifierRules(ctx context.Context, db *store.DB, cfg RuleEvolutionConfig) (RuleEvolutionReceipt, error) {
	if cfg.RunID == "" {
		cfg.RunID = fmt.Sprintf("rules-%d", time.Now().UTC().UnixNano())
	}
	if cfg.MinRepeats <= 0 {
		cfg.MinRepeats = 2
	}
	rec := RuleEvolutionReceipt{
		Schema:     "karsi-rule-evolution/v1",
		RunID:      cfg.RunID,
		Timestamp:  time.Now().UTC().Format(time.RFC3339),
		CampaignID: cfg.CampaignID,
	}

	existing, err := LoadVerifierRules(cfg.StateDir)
	if err != nil {
		return rec, err
	}
	proposed, clusterIDs, err := MineRuleCandidates(ctx, db, cfg.CampaignID, cfg.MinRepeats)
	if err != nil {
		return rec, err
	}
	rec.MinedCount = len(proposed)
	if len(cfg.ProposedOverrides) > 0 {
		proposed = append(proposed, cfg.ProposedOverrides...)
	}
	// Always sync default enforcers and record TierProse escalation evidence even when no new regex rule is mined.
	if strings.TrimSpace(cfg.EnforcerPath) != "" {
		if err := syncEnforcersWithEvidence(ctx, db, cfg.CampaignID, cfg.EnforcerPath, cfg.MinRepeats, nil, &rec); err != nil {
			return rec, err
		}
	}

	if len(proposed) == 0 {
		rec.Approved = false
		rec.Errors = []string{"no candidate rules mined from failure clusters"}
		rec.ActiveRules = existing
		return rec, nil
	}

	for _, r := range proposed {
		if serr := validateRuleSafety(r); serr != nil {
			rec.Approved = false
			rec.Errors = append(rec.Errors, serr.Error())
			return rec, nil
		}
	}

	extraCases := append([]RuleReplayCase(nil), cfg.ExtraReplayCases...)
	if cfg.CleanKernelDir != "" || cfg.AdversarialKernelDir != "" {
		pol, perr := loadPolicyFile(cfg.LintPolicyPath)
		if perr != nil {
			return rec, perr
		}
		dirCases, derr := loadDirectoryReplayCases(ruleTargetOf(pol, nil), cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if derr != nil {
			return rec, derr
		}
		extraCases = append(extraCases, dirCases...)
	}
	replay, err := buildReplaySuiteFromTrajectories(ctx, db, cfg.CampaignID, extraCases)
	if err != nil {
		return rec, err
	}
	gate, err := ValidateAndPromoteRules(existing, proposed, replay)
	if err != nil {
		return rec, err
	}
	rec.BaseHits = gate.BaseHits
	rec.CandidateHits = gate.CandidateHits
	rec.FalsePositives = gate.FalsePositives
	rec.PrunedRuleIDs = gate.PrunedRuleIDs
	rec.Errors = gate.Errors
	rec.Approved = gate.Approved

	if !gate.Approved {
		rec.ActiveRules = existing
		return rec, nil
	}

	// Stage A corpus gate: verify merged rules + Rust T0 against real kernel directories with LintPolicyPath.
	if cfg.CleanKernelDir != "" || cfg.AdversarialKernelDir != "" {
		baseCorpus, berr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, existing, existing, cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if berr != nil {
			return rec, berr
		}
		candCorpus, cerr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, gate.MergedRules, existing, cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if cerr != nil {
			return rec, cerr
		}
		if len(candCorpus.FalsePositives) > 0 {
			rec.Approved = false
			rec.FalsePositives = candCorpus.FalsePositives
			rec.Errors = append(rec.Errors, fmt.Sprintf("stage_a clean-corpus false positives under T0+rules: %v", candCorpus.FalsePositives))
			rec.ActiveRules = existing
			return rec, nil
		}
		if candCorpus.AdversarialTotal > 0 && candCorpus.AdversarialCaught < baseCorpus.AdversarialCaught {
			rec.Approved = false
			rec.Errors = append(rec.Errors, fmt.Sprintf("stage_a regressed adversarial recall (%d/%d vs baseline %d/%d)",
				candCorpus.AdversarialCaught, candCorpus.AdversarialTotal, baseCorpus.AdversarialCaught, baseCorpus.AdversarialTotal))
			rec.ActiveRules = existing
			return rec, nil
		}
	}

	prunedSet := make(map[string]bool, len(gate.PrunedRuleIDs))
	for _, id := range gate.PrunedRuleIDs {
		prunedSet[id] = true
	}
	var promoted []VerifierRule
	for _, r := range proposed {
		if prunedSet[r.ID] {
			continue
		}
		promoted = append(promoted, r)
	}

	rec.PromotedCount = len(promoted)
	rec.ActiveRules = gate.MergedRules
	escalateIDs := clusterIDs
	if len(gate.PrunedRuleIDs) > 0 && len(clusterIDs) > 0 {
		_, _, ruleClusters, merr := mineRuleCandidatesDetailed(ctx, db, cfg.CampaignID, cfg.MinRepeats)
		if merr != nil {
			return rec, merr
		}
		escalateSet := make(map[string]bool)
		escalateIDs = nil
		for _, r := range promoted {
			for _, cid := range ruleClusters[r.ID] {
				if !escalateSet[cid] {
					escalateSet[cid] = true
					escalateIDs = append(escalateIDs, cid)
				}
			}
		}
	}
	for _, cid := range escalateIDs {
		if err := datarsi.MarkClusterEscalated(ctx, db, cid); err != nil {
			return rec, err
		}
		rec.EscalatedIDs = append(rec.EscalatedIDs, cid)
	}

	if strings.TrimSpace(cfg.EnforcerPath) != "" {
		if err := syncEnforcersWithEvidence(ctx, db, cfg.CampaignID, cfg.EnforcerPath, cfg.MinRepeats, promoted, &rec); err != nil {
			return rec, err
		}
	}

	if cfg.StateDir != "" {
		if err := backupVerifierRules(cfg.StateDir, cfg.RunID); err != nil {
			return rec, err
		}
		p, err := saveVerifierRules(cfg.StateDir, gate.MergedRules)
		if err != nil {
			return rec, err
		}
		rec.RulesPath = p
		rdir := filepath.Join(cfg.StateDir, "rule_receipts")
		if err := os.MkdirAll(rdir, 0o755); err != nil {
			return rec, err
		}
		rb, err := json.MarshalIndent(rec, "", "  ")
		if err != nil {
			return rec, err
		}
		if err := proc.WriteFileAtomic(filepath.Join(rdir, cfg.RunID+".json"), append(rb, '\n'), 0o644); err != nil {
			return rec, err
		}
	}

	return rec, nil
}

func syncEnforcersWithEvidence(ctx context.Context, db *store.DB, campaignID, enforcerPath string, minRepeats int, promoted []VerifierRule, rec *RuleEvolutionReceipt) error {
	reg, err := rsi.OpenEnforcerRegistry(enforcerPath)
	if err != nil {
		return fmt.Errorf("open enforcer registry %s: %w", enforcerPath, err)
	}
	dirty := rsi.SyncDefaultEnforcers(reg)
	if db != nil && campaignID != "" {
		if subs, serr := db.ListSubmissions(ctx, campaignID, store.SubmissionDone); serr == nil {
			var multiVarIDs []string
			for _, sub := range subs {
				low := strings.ToLower(sub.ResultJSON)
				if strings.Contains(low, "single-variable") || strings.Contains(low, "multi_hunk") || strings.Contains(low, "isolated_failures") {
					if strings.Contains(low, `"fail"`) || strings.Contains(low, `"incorrect"`) || strings.Contains(low, `"regression`) {
						multiVarIDs = append(multiVarIDs, sub.ID)
					}
				}
			}
			if len(multiVarIDs) > 0 {
				if cur, ok := reg.Entries["single-variable-edit"]; ok {
					merged := append([]string(nil), cur.EvidenceEpisodes...)
					for _, id := range multiVarIDs {
						if !slices.Contains(merged, id) {
							merged = append(merged, id)
							dirty = true
						}
					}
					cur.EvidenceEpisodes = merged
					if err := reg.Upsert(cur, false); err != nil {
						return fmt.Errorf("record prose enforcer evidence: %w", err)
					}
				}
			}
		}
	}
	for _, r := range promoted {
		if err := reg.Upsert(rsi.EnforcerEntry{
			RuleID:           strings.ToLower(r.ID),
			Title:            r.Description,
			Tier:             rsi.TierLint,
			Enforcer:         "verifier_rules.json:" + r.ID,
			EvidenceEpisodes: r.SourceEpisodeIDs,
		}, false); err != nil {
			return fmt.Errorf("upsert enforcer %s: %w", r.ID, err)
		}
		dirty = true
	}
	for _, esc := range reg.FindEscalationCandidates(minRepeats) {
		tag := "escalate:" + esc.RuleID
		if rec != nil && !slices.Contains(rec.EscalatedIDs, tag) {
			rec.EscalatedIDs = append(rec.EscalatedIDs, tag)
		}
	}
	if dirty {
		if err := reg.Save(); err != nil {
			return fmt.Errorf("save enforcer registry %s: %w", enforcerPath, err)
		}
	}
	return nil
}
