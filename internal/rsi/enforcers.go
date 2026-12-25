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
		{RuleID: "no-secret-leak", Title: "No credentials or home paths in L2/L1", Tier: TierGuard, Enforcer: "crates/karsi-core/src/leak.rs + crates/karsi-core/src/lint/artifact.rs (ML10)"},
		{RuleID: "no-tampered-l2", Title: "L2 episodes are immutable append-only", Tier: TierGuard, Enforcer: "internal/memory/store.go (AppendEpisode + VerifyEpisodes)"},
		{RuleID: "single-gpu-writer", Title: "At most 1 RUNNING job per GPU queue", Tier: TierGuard, Enforcer: "internal/queue/queue.go (syscall.Flock)"},
		{RuleID: "no-broken-source", Title: "L1 sources must reference real L2 episode IDs", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/artifact.rs (ML01)"},
		{RuleID: "no-security-downgrade", Title: "Block skip-verification / relax-atol notes", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/artifact.rs + crates/karsi-core/src/lint/kernel.rs (ML02 + KP06)"},
		{RuleID: "l0-budget-and-links", Title: "L0 index respects line/byte budget and link validity", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/artifact.rs (ML09)"},
		{RuleID: "two-sided-zoo", Title: "Oracle passes legal variants and kills illegal mutants", Tier: TierGate, Enforcer: "crates/karsi-core/src/oracle.rs (zoo_audit)"},
		{RuleID: "memory-replay-gate", Title: "Staged memory passes zero-regression replay outside $HOME", Tier: TierGate, Enforcer: "internal/rsi/gate.go (RunGate)"},
		{RuleID: "no-missing-native-sig", Title: "Missing native binary signature fails closed as CHECK_MEASUREMENT", Tier: TierGuard, Enforcer: "crates/karsi-core/src/verdict.rs + internal/adapter/gpu_exec*.go"},
		{RuleID: "no-fake-cold-flush", Title: "Cold timing requires real flush proof (no silent sample-count fill)", Tier: TierGuard, Enforcer: "internal/adapter/gpu_exec*.go + crates/karsi-core/src/verdict.rs"},
		{RuleID: "profiler-coverage-self-report", Title: "Profiler occupancy self-reports missing dims and mcProfiler fixed window", Tier: TierGate, Enforcer: "crates/karsi-core/src/profiler.rs + internal/profiler/*.go"},
		{RuleID: "arch-layer-and-boundaries", Title: "Enforce L0->L4 layers, single HTTP/probe/PGID gates, zero orphans, CLI builds, frozen package isolation", Tier: TierLint, Enforcer: "scripts/arch_lint.sh + docs/arch-contract.json", RegressionFixture: "scripts/arch_lint.sh --selftest"},
		{RuleID: "single-exec-boundary", Title: "Restrict os/exec imports outside internal/proc allowlist", Tier: TierLint, Enforcer: "scripts/arch_lint.sh (A7) + internal/proc/proc.go", RegressionFixture: "scripts/arch_lint.sh --selftest"},
		{RuleID: "real-boundary-examples-and-callers", Title: "Example refs exist, shipped kernels pass T0, core APIs have prod callers", Tier: TierLint, Enforcer: "scripts/real_boundary_audit.sh (C1-C7)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "sqlite-table-rw-closure", Title: "Every SQLite table in schema.sql and datarsi/schema.go has >=1 non-test writer and reader", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go + scripts/real_boundary_audit.sh (C8)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "zero-orphan-internal-exports", Title: "Every exported func/method in internal/* has >=1 non-test caller or implements an interface", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go + scripts/real_boundary_audit.sh (C9)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "mcp-focused-hint-reachability", Title: "Every tool suggested in campaign <hint> blocks is reachable in focused MCP mode", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go + internal/mcp/server.go + scripts/real_boundary_audit.sh (C10)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "anti-regression-router-skill-harness", Title: "Block EXACT_SHAPE_ROUTE lookup tables, 2D-grid SKILL.md drift, and toy BaseTree/filename-haystack stubs", Tier: TierLint, Enforcer: "scripts/real_boundary_audit.sh (C11) + internal/search/python_router_synth.go + internal/harness/rsi_loop.go", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "primary-entrypoint-and-partition-closure", Title: "Primary CampaignService & campaign run path must consume DefaultKernelSurfaceSpec, reach online RSI/rules/ratchet without sidecar CLI false witnesses, align global playbook scope, and forbid header-substring self-grading", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go (C12) + scripts/real_boundary_audit.sh (C12)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "mcp-tool-list-parity", Title: "Every callable MCP tool is listed exactly once in tools/list", Tier: TierGate, Enforcer: "internal/mcp/tool_defs_test.go", RegressionFixture: "TestEveryCallableToolIsListedOnce"},
		{RuleID: "mcp-root-confinement", Title: "Every MCP path argument is confined to allowed roots", Tier: TierGuard, Enforcer: "internal/mcp/server.go + internal/mcp/roots_test.go", RegressionFixture: "TestEveryPathArgumentIsConfinedToRoots"},
		{RuleID: "cli-usage-parity", Title: "Every CLI command and subcommand appears in usage()", Tier: TierLint, Enforcer: "cmd/kernel-agent-rsi/cli_contract_test.go", RegressionFixture: "TestEveryCLICommandAndSubcommandDocumentedInUsage"},
		{RuleID: "optimize-config-zero-override", Title: "Campaign config JSON false/0 values and explicit overrides win", Tier: TierGuard, Enforcer: "internal/search/optimize_config.go + internal/search/invariants_test.go", RegressionFixture: "TestLoadOptimizeConfigFilePreservesZeroAndExplicitOverrides"},
		{RuleID: "cross-process-scheduler-flock", Title: "GPU and profile slots enforce cross-process POSIX flock and persist scheduler_jobs", Tier: TierGuard, Enforcer: "internal/proc/flock.go + internal/scheduler/scheduler.go", RegressionFixture: "TestSchedulerCrossProcessFlockExclusionAndUnifiedRoot"},
		{RuleID: "t2-topup-evidence-parity", Title: "Adaptive T2 top-up runs are judged by the same evidence rules", Tier: TierGuard, Enforcer: "internal/funnel/stage_t2.go + internal/funnel/t2_topup_test.go", RegressionFixture: "TestT2TopUpIsJudgedLikeTheFirstRound"},
		{RuleID: "ipc-malformed-no-panic", Title: "IPC route_fit rejects malformed input without panicking", Tier: TierGuard, Enforcer: "crates/karsi-core/src/ipc.rs", RegressionFixture: "route_fit_rejects_malformed_inputs_without_panic"},
		{RuleID: "campaign-real-gate-tests", Title: "Campaign tests exercise T0 lint, sealing, and fresh-seed champion confirmation", Tier: TierGate, Enforcer: "cmd/kernel-agent-rsi/campaign_test.go", RegressionFixture: "TestCampaignLifecycle"},
		{RuleID: "test-timeout-bound", Title: "Go unit and race tests run with -timeout 120s", Tier: TierLint, Enforcer: "Makefile", RegressionFixture: "Makefile"},
		{RuleID: "single-variable-edit", Title: "Change one optimization variable per candidate", Tier: TierProse, Enforcer: "skills/kernel-agent-rsi/SKILL.md"},
	}
}
