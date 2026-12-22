package rsi

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// Tier represents the enforcement ladder in strictly descending strength:
// guard > lint > gate > prose.
type Tier string

const (
	TierGuard Tier = "guard"
	TierLint  Tier = "lint"
	TierGate  Tier = "gate"
	TierProse Tier = "prose"
)

func tierRank(t Tier) int {
	switch t {
	case TierGuard:
		return 4
	case TierLint:
		return 3
	case TierGate:
		return 2
	case TierProse:
		return 1
	default:
		return 0
	}
}

type EnforcerEntry struct {
	RuleID            string   `json:"rule_id"`
	Title             string   `json:"title"`
	Tier              Tier     `json:"tier"`
	Enforcer          string   `json:"enforcer"`
	EvidenceEpisodes  []string `json:"evidence_episodes,omitempty"`
	RegressionFixture string   `json:"regression_fixture,omitempty"`
}

// EnforcerRegistry maintains the durable "rule -> enforcer" table and blocks silent demotions.
type EnforcerRegistry struct {
	path    string
	Entries map[string]EnforcerEntry `json:"entries"`
}

func OpenEnforcerRegistry(path string) (*EnforcerRegistry, error) {
	reg := &EnforcerRegistry{
		path:    path,
		Entries: make(map[string]EnforcerEntry),
	}
	if b, err := os.ReadFile(path); err == nil {
		if err := json.Unmarshal(b, &reg.Entries); err != nil {
			return nil, fmt.Errorf("corrupt enforcer registry: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return reg, nil
}

func (r *EnforcerRegistry) Save() error {
	if err := os.MkdirAll(filepath.Dir(r.path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(r.Entries, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(r.path, append(b, '\n'), 0o644)
}

// Upsert registers or promotes a rule. Demoting a rule to a weaker tier requires allowDemote=true.
func (r *EnforcerRegistry) Upsert(entry EnforcerEntry, allowDemote bool) error {
	if entry.RuleID == "" {
		return errors.New("rule_id must be nonempty")
	}
	if tierRank(entry.Tier) == 0 {
		return fmt.Errorf("invalid tier %q (expected guard, lint, gate, or prose)", entry.Tier)
	}
	if prev, exists := r.Entries[entry.RuleID]; exists {
		if tierRank(entry.Tier) < tierRank(prev.Tier) && !allowDemote {
			return fmt.Errorf("refusing to demote rule %q from %s to %s without explicit approval", entry.RuleID, prev.Tier, entry.Tier)
		}
	}
	r.Entries[entry.RuleID] = entry
	return nil
}

// FindEscalationCandidates returns prose rules that accumulated >= minRepeats incident episodes.
func (r *EnforcerRegistry) FindEscalationCandidates(minRepeats int) []EnforcerEntry {
	if minRepeats <= 0 {
		minRepeats = 2
	}
	var out []EnforcerEntry
	for _, e := range r.Entries {
		if e.Tier == TierProse && len(e.EvidenceEpisodes) >= minRepeats {
			out = append(out, e)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return len(out[i].EvidenceEpisodes) > len(out[j].EvidenceEpisodes)
	})
	return out
}

// DefaultEnforcers seeds the built-in kernel-agent-rsi rule -> enforcer table.
func DefaultEnforcers() []EnforcerEntry {
	return []EnforcerEntry{
		{RuleID: "no-secret-leak", Title: "No credentials or home paths in L2/L1", Tier: TierGuard, Enforcer: "karsi-verify redact_secrets + ML10"},
		{RuleID: "no-tampered-l2", Title: "L2 episodes are immutable append-only", Tier: TierGuard, Enforcer: "memory.AppendEpisode + VerifyEpisodes"},
		{RuleID: "single-gpu-writer", Title: "At most 1 RUNNING job per GPU queue", Tier: TierGuard, Enforcer: "queue.Queue syscall.Flock"},
		{RuleID: "no-broken-source", Title: "L1 sources must reference real L2 episode IDs", Tier: TierLint, Enforcer: "karsi-verify lint_memory ML01"},
		{RuleID: "no-security-downgrade", Title: "Block skip-verification / relax-atol notes", Tier: TierLint, Enforcer: "karsi-verify lint_memory ML02 + KP06"},
		{RuleID: "l0-budget-and-links", Title: "L0 index respects line/byte budget and link validity", Tier: TierLint, Enforcer: "karsi-verify lint_memory ML09"},
		{RuleID: "two-sided-zoo", Title: "Oracle passes legal variants and kills illegal mutants", Tier: TierGate, Enforcer: "karsi-verify selftest zoo_audit"},
		{RuleID: "memory-replay-gate", Title: "Staged memory passes zero-regression replay outside $HOME", Tier: TierGate, Enforcer: "rsi.RunGate"},
		{RuleID: "no-missing-native-sig", Title: "Missing native binary signature fails closed as CHECK_MEASUREMENT", Tier: TierGuard, Enforcer: "karsi-verify verdict.rs + adapter/gpu_exec_cache.go"},
		{RuleID: "no-fake-cold-flush", Title: "Cold timing requires real flush proof (no silent sample-count fill)", Tier: TierGuard, Enforcer: "adapter/gpu_exec_single_bench.go + verdict.rs"},
		{RuleID: "profiler-coverage-self-report", Title: "Profiler occupancy self-reports missing dims and mcProfiler fixed window", Tier: TierGate, Enforcer: "karsi-verify profiler.rs + internal/profiler"},
		{RuleID: "single-variable-edit", Title: "Change one optimization variable per candidate", Tier: TierProse, Enforcer: "skills/kernel-agent-rsi/SKILL.md"},
	}
}
