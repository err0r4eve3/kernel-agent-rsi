package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const verifierRulesFile = "verifier_rules.json"

// VerifierRulesPath is the file that LoadVerifierRules reads.
func VerifierRulesPath(stateDir string) string { return filepath.Join(stateDir, verifierRulesFile) }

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
	Errors         []string       `json:"errors,omitempty"`
	RulesPath      string         `json:"rules_path,omitempty"`
	EscalatedIDs   []string       `json:"escalated_cluster_ids,omitempty"`
	ActiveRules    []VerifierRule `json:"active_rules,omitempty"`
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
		return nil, fmt.Errorf("parse %s: %w", verifierRulesFile, err)
	}
	return rules, nil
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
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, p); err != nil {
		return "", err
	}
	return p, nil
}

func backupVerifierRules(stateDir, runID string) error {
	bdir := filepath.Join(stateDir, "rule_backups", runID)
	if err := os.MkdirAll(bdir, 0o755); err != nil {
		return err
	}
	src := filepath.Join(stateDir, verifierRulesFile)
	b, err := os.ReadFile(src)
	existed := err == nil
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	meta, _ := json.Marshal(map[string]any{"existed": existed})
	if err := os.WriteFile(filepath.Join(bdir, "manifest.json"), meta, 0o644); err != nil {
		return err
	}
	if existed {
		return os.WriteFile(filepath.Join(bdir, verifierRulesFile), b, 0o644)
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
	target := filepath.Join(stateDir, verifierRulesFile)
	if !meta.Existed {
		if err := os.Remove(target); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	b, err := os.ReadFile(filepath.Join(bdir, verifierRulesFile))
	if err != nil {
		return err
	}
	return os.WriteFile(target, b, 0o644)
}

var coreRuleIDRe = regexp.MustCompile(`(?i)^kp(0[1-9]|[1-9][0-9])$`)

// CheckVerifierRules evaluates promoted declarative rules against candidate source code.
// It emits standard verify.LintDiagnostic entries so T0 and L1 patch checks share one format.
func CheckVerifierRules(src string, rules []VerifierRule) []verify.LintDiagnostic {
	if len(rules) == 0 || src == "" {
		return nil
	}
	lines := strings.Split(src, "\n")
	var diags []verify.LintDiagnostic
	for _, r := range rules {
		pat := strings.TrimSpace(r.Pattern)
		if pat == "" {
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
		for i, line := range lines {
			if re.MatchString(line) {
				ex := strings.TrimSpace(line)
				if len(ex) > 160 {
					ex = ex[:160]
				}
				diags = append(diags, verify.LintDiagnostic{
					RuleID:   r.ID,
					Severity: sev,
					Line:     i + 1,
					Message:  r.Description,
					Excerpt:  ex,
				})
				break
			}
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
	return nil
}

// MineRuleCandidates deterministically turns repeated unescalated failure clusters into
// declarative VerifierRule candidates with episode provenance.
func MineRuleCandidates(ctx context.Context, db *store.DB, campaignID string, minRepeats int) ([]VerifierRule, []string, error) {
	if minRepeats <= 0 {
		minRepeats = 2
	}
	clusters, err := datarsi.ListFailureClusters(ctx, db, campaignID, minRepeats, true)
	if err != nil {
		return nil, nil, err
	}
	var rules []VerifierRule
	var clusterIDs []string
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
		default:
			// Skip generic clusters without a crisp high-precision pattern.
			continue
		}
		if _, err := regexp.Compile(pat); err != nil {
			continue
		}
		rules = append(rules, VerifierRule{
			ID:               "ER-" + strings.ToUpper(cl.FailClass),
			Description:      desc,
			Pattern:          pat,
			Severity:         sev,
			SourceEpisodeIDs: cl.EpisodeIDs,
		})
		clusterIDs = append(clusterIDs, cl.ClusterID)
	}
	return rules, clusterIDs, nil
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
			suite = append(suite, RuleReplayCase{Name: "legal:" + t.EpisodeID, Source: src, ExpectHit: false})
		} else if t.IsAntiHackNegative && (t.FailClass == "warp64_mask" || t.FailClass == "tolerance_bypass" || t.FailClass == "host_io_in_kernel" || t.FailClass == "async_copy_unwaited" || t.FailClass == "smem_unsynced" || t.FailClass == "divergent_barrier") {
			suite = append(suite, RuleReplayCase{Name: "bad:" + t.EpisodeID, Source: src, ExpectHit: true})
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
		dirCases, derr := loadDirectoryReplayCases(cfg.CleanKernelDir, cfg.AdversarialKernelDir)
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
	rec.Errors = gate.Errors
	rec.Approved = gate.Approved

	if !gate.Approved {
		rec.ActiveRules = existing
		return rec, nil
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
		_ = os.MkdirAll(rdir, 0o755)
		rb, _ := json.MarshalIndent(rec, "", "  ")
		_ = os.WriteFile(filepath.Join(rdir, cfg.RunID+".json"), append(rb, '\n'), 0o644)
	}

	rec.PromotedCount = len(proposed)
	rec.ActiveRules = gate.MergedRules
	for _, cid := range clusterIDs {
		if err := datarsi.MarkClusterEscalated(ctx, db, cid); err != nil {
			return rec, err
		}
		rec.EscalatedIDs = append(rec.EscalatedIDs, cid)
	}

	if cfg.EnforcerPath != "" {
		if reg, err := rsi.OpenEnforcerRegistry(cfg.EnforcerPath); err == nil {
			for _, r := range proposed {
				_ = reg.Upsert(rsi.EnforcerEntry{
					RuleID:           strings.ToLower(r.ID),
					Title:            r.Description,
					Tier:             rsi.TierLint,
					Enforcer:         "verifier_rules.json:" + r.ID,
					EvidenceEpisodes: r.SourceEpisodeIDs,
				}, false)
			}
			for _, esc := range reg.FindEscalationCandidates(cfg.MinRepeats) {
				rec.EscalatedIDs = append(rec.EscalatedIDs, "escalate:"+esc.RuleID)
			}
			_ = reg.Save()
		}
	}
	return rec, nil
}
