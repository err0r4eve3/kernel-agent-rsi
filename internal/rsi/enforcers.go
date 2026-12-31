package rsi

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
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
	return proc.WriteJSON(r.path, r.Entries, 0o644)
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
		{RuleID: "no-secret-leak", Title: "No credentials or home paths in L2/L1", Tier: TierGuard, Enforcer: "crates/karsi-core/src/leak.rs + crates/karsi-core/src/lint/artifact.rs (ML10)", RegressionFixture: "selftest_lint"},
		{RuleID: "no-tampered-l2", Title: "L2 episodes are immutable append-only", Tier: TierGuard, Enforcer: "internal/memory/store.go (AppendEpisode + VerifyEpisodes)", RegressionFixture: "TestL2AppendImmutabilityTamperAndRedaction"},
		{RuleID: "single-gpu-writer", Title: "At most 1 RUNNING job per GPU queue", Tier: TierGuard, Enforcer: "internal/queue/queue.go (proc.LockFile)", RegressionFixture: "TestSingleGPUQueueFIFOExclusiveAndCancel"},
		{RuleID: "no-broken-source", Title: "L1 sources must reference real L2 episode IDs", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/artifact.rs (ML01)", RegressionFixture: "selftest_lint"},
		{RuleID: "no-security-downgrade", Title: "Block skip-verification / relax-atol notes", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/artifact.rs + crates/karsi-core/src/lint/kernel.rs (ML02 + KP06)", RegressionFixture: "selftest_lint"},
		{RuleID: "l0-budget-and-links", Title: "L0 index respects line/byte budget and link validity", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/artifact.rs (ML09)", RegressionFixture: "selftest_lint"},
		{RuleID: "two-sided-zoo", Title: "Oracle passes legal variants and kills illegal mutants", Tier: TierGate, Enforcer: "crates/karsi-core/src/oracle.rs (zoo_audit)", RegressionFixture: "selftest_variant_zoo"},
		{RuleID: "memory-replay-gate", Title: "Staged memory passes zero-regression replay outside $HOME", Tier: TierGate, Enforcer: "internal/rsi/gate.go (RunGate)", RegressionFixture: "TestDreamGateApplyAndRollback"},
		{RuleID: "memory-isolation-and-citation-ratchet", Title: "Memory recall enforces 3-layer arch/same-task/ratchet isolation, VaG dream confirmation gating, and citation feedback", Tier: TierGate, Enforcer: "internal/memory/store.go + internal/rsi/dream.go + internal/search/campaign_rsi_bridge.go", RegressionFixture: "TestMemoryFlywheelArchHoldoutAndCitationRatchet"},
		{RuleID: "no-missing-native-sig", Title: "Missing native binary signature fails closed as CHECK_MEASUREMENT", Tier: TierGuard, Enforcer: "crates/karsi-core/src/verdict.rs + internal/adapter/gpu_exec*.go", RegressionFixture: "test_missing_native_signature_rejected"},
		{RuleID: "no-fake-cold-flush", Title: "Cold timing requires real flush proof (no silent sample-count fill)", Tier: TierGuard, Enforcer: "internal/adapter/gpu_exec*.go + crates/karsi-core/src/verdict.rs", RegressionFixture: "validate_cold_protocol"},
		{RuleID: "profiler-coverage-self-report", Title: "Profiler occupancy self-reports missing dims and mcProfiler fixed window", Tier: TierGate, Enforcer: "crates/karsi-core/src/profiler.rs + internal/profiler/*.go", RegressionFixture: "selftest_profiler"},
		{RuleID: "arch-layer-and-boundaries", Title: "Enforce L0->L4 layers, single HTTP/probe/PGID gates, zero orphans, CLI builds, frozen package isolation", Tier: TierLint, Enforcer: "scripts/arch_lint.sh + docs/arch-contract.json", RegressionFixture: "scripts/arch_lint.sh --selftest"},
		{RuleID: "single-exec-boundary", Title: "Restrict os/exec imports outside internal/proc allowlist", Tier: TierLint, Enforcer: "scripts/arch_lint.sh (A7) + internal/proc/proc.go", RegressionFixture: "scripts/arch_lint.sh --selftest"},
		{RuleID: "real-boundary-examples-and-callers", Title: "Example refs exist, shipped kernels pass T0, core APIs have prod callers", Tier: TierLint, Enforcer: "scripts/real_boundary_audit.sh (C1-C7)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "sqlite-table-rw-closure", Title: "internal/store/schema.sql is the sole SQLite DDL source and every table (including VIRTUAL TABLE) has >=1 non-test writer and reader", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go + scripts/real_boundary_audit.sh (C8)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "zero-orphan-internal-exports", Title: "Whole-program go/types reachability from cmd main/init (zero dead funcs/methods/types/consts/vars and zero unread untagged fields across internal/* and cmd/*)", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go + scripts/real_boundary_audit.sh (C9)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "mcp-focused-hint-reachability", Title: "Every tool suggested in prompts, hints, and SKILL/AGENTS docs is reachable in focused MCP mode and never names removed inner-loop tools", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go + internal/mcp/server.go + scripts/real_boundary_audit.sh (C10)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "anti-regression-router-skill-harness", Title: "Block EXACT_SHAPE_ROUTE lookup tables, 2D-grid SKILL.md drift, and toy BaseTree/filename-haystack stubs", Tier: TierLint, Enforcer: "scripts/real_boundary_audit.sh (C11) + internal/synth/python_router.go + internal/harness/rsi_loop.go", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "primary-entrypoint-and-partition-closure", Title: "Primary CampaignService & campaign run path must consume DefaultKernelSurfaceSpec, reach online RSI/rules/ratchet via go/types-qualified calls, align global playbook scope, and forbid header-substring self-grading", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go (C12) + scripts/real_boundary_audit.sh (C12)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "persistent-json-and-error-closure", Title: "Persistent .json/.jsonl state files written in production have external readers, JSON schemas stay faithful, and core RSI/ledger errors are never silently dropped", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go (C13-C15) + scripts/real_boundary_audit.sh", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "defect-class-loop", Title: "Every review finding is filed by class in docs/defect-classes.json; unwired inputs (D1, D3) and lost state-changing errors (D2) are rejected by property, not by name, and known violations only shrink", Tier: TierLint, Enforcer: "scripts/defect_class_check.go + scripts/defect_ledger.go + scripts/real_boundary_audit.sh (C20)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "reuse-key-completeness", Title: "Every ScreenConfig field changes the T2 reuse key or states why a reused result does not depend on it", Tier: TierGate, Enforcer: "internal/funnel/reuse_key_fields_test.go", RegressionFixture: "TestReuseKeyCoversEveryScreenConfigField"},
		{RuleID: "mcp-builtin-schema-parity", Title: "Every NewBuiltinRegistry tool is delegated by MCP (zero shadowed duplicates) and every handler json arg is declared in inputSchema.properties", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go (C16) + scripts/real_boundary_audit.sh", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "go-rust-ipc-and-archspec-parity", Title: "Go internal/verify Call opcodes match Rust ipc.rs branches bi-directionally and Go/Rust ArchSpec fields match", Tier: TierLint, Enforcer: "scripts/ast_boundary_check.go (C17) + scripts/real_boundary_audit.sh", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "memory-blob-and-router-closure", Title: "Memory blob reads share canonical Blob* constants, positive evidence bullets flow only through PromoteGain (A10), and every bucket router backend populates ExpectedGeomean (C19)", Tier: TierLint, Enforcer: "scripts/arch_lint.sh (A10) + scripts/ast_boundary_check.go (C15, C19)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "kb-card-schema-and-boundary-lint", Title: "Every KB card passes KL01-KL08 schema, arch/portable_scope isolation, boundary, mechanism, and provenance lint", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/kb.rs + scripts/real_boundary_audit.sh (C18)", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "retro-artifact-layered-lint", Title: "Every retro packet/report passes RL01-RL07 evidence boundary, anti-optimism, adverse baseline, cost, and 5-layer routing lint", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/retro.rs + internal/datarsi/retro_pipeline.go", RegressionFixture: "TestRunRetroPipelineStratifiesAndSelfLints"},
		{RuleID: "skill-kb-layer-isolation", Title: "SKILL.md stays <=6144 bytes and free of microarchitecture/ISA literals that belong in kb/", Tier: TierLint, Enforcer: "scripts/real_boundary_audit.sh (C18) + skills/kernel-agent-rsi/SKILL.md", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "mcp-tool-list-parity", Title: "Every callable MCP tool is listed exactly once in tools/list", Tier: TierGate, Enforcer: "internal/mcp/tool_defs_test.go", RegressionFixture: "TestEveryCallableToolIsListedOnce"},
		{RuleID: "mcp-root-confinement", Title: "Every MCP path argument is confined to allowed roots", Tier: TierGuard, Enforcer: "internal/mcp/server.go + internal/mcp/roots_test.go", RegressionFixture: "TestEveryPathArgumentIsConfinedToRoots"},
		{RuleID: "cli-usage-parity", Title: "Every CLI command and subcommand appears in usage()", Tier: TierLint, Enforcer: "cmd/kernel-agent-rsi/cli_contract_test.go", RegressionFixture: "TestEveryCLICommandAndSubcommandDocumentedInUsage"},
		{RuleID: "optimize-config-zero-override", Title: "Campaign config JSON false/0 values and explicit overrides win", Tier: TierGuard, Enforcer: "internal/search/optimize_config.go + internal/search/invariants_test.go", RegressionFixture: "TestLoadOptimizeConfigFilePreservesZeroAndExplicitOverrides"},
		{RuleID: "cross-process-scheduler-flock", Title: "GPU and profile slots enforce cross-process POSIX flock and persist scheduler_jobs", Tier: TierGuard, Enforcer: "internal/proc/flock.go + internal/scheduler/scheduler.go", RegressionFixture: "TestSchedulerCrossProcessFlockExcludesAcrossRuntimeRoots"},
		{RuleID: "t2-topup-evidence-parity", Title: "Adaptive T2 top-up runs are judged by the same evidence rules", Tier: TierGuard, Enforcer: "internal/funnel/stage_t2.go + internal/funnel/t2_topup_test.go", RegressionFixture: "TestT2TopUpIsJudgedLikeTheFirstRound"},
		{RuleID: "ipc-malformed-no-panic", Title: "IPC route_fit rejects malformed input without panicking", Tier: TierGuard, Enforcer: "crates/karsi-core/src/ipc.rs", RegressionFixture: "route_fit_rejects_malformed_inputs_without_panic"},
		{RuleID: "campaign-real-gate-tests", Title: "Campaign tests exercise T0 lint, sealing, and fresh-seed champion confirmation", Tier: TierGate, Enforcer: "cmd/kernel-agent-rsi/campaign_test.go", RegressionFixture: "TestCampaignWithoutAnyLLM"},
		{RuleID: "whitebox-formal-physics-and-process-invariants", Title: "Occupancy total domain, directional byte-floor bounds, 9-stage T2 verdict decision tree, prioritized bottleneck lattice, and net-budget score reserve hold under property checks", Tier: TierGuard, Enforcer: "crates/karsi-core/src/profiler.rs + crates/karsi-core/src/verdict.rs + internal/search/campaign_submit.go", RegressionFixture: "TestWhiteboxFormalInvariantsAndScoreReserve"},
		{RuleID: "storage-topology-and-runtime-isolation", Title: "Five-domain storage paths resolve solely through internal/store/paths.go and .karsi/ remains 100% untracked runtime state", Tier: TierLint, Enforcer: "internal/store/paths.go + scripts/ast_boundary_check.go (C21) + scripts/real_boundary_audit.sh", RegressionFixture: "scripts/real_boundary_audit.sh --selftest"},
		{RuleID: "operator-micro-counterexample-zero-fp-gate", Title: "Operator formal preconditions and micro-counterexamples enforce 0 false positives on control and CONFIRMED champions before T1-micro fast screening", Tier: TierGate, Enforcer: "internal/harness/op_contract.go + internal/funnel/stage_micro.go + internal/search/op_contract_rsi.go", RegressionFixture: "TestOperatorContractGatewayZeroFPGateAndHistoricalReplay"},
		{RuleID: "t0-accepts-gpu-proven-kernels", Title: "Neither T0 nor a new rule rejects a kernel that was correct and faster on a GPU, except for a defect that the corpus records", Tier: TierGate, Enforcer: "internal/harness/t0_evidence.go + testdata/verifier_champions/kernels.jsonl", RegressionFixture: "TestNewRuleMustNotRejectAKnownFasterKernel"},
		{RuleID: "undefined-name-before-gpu", Title: "T0 rejects a Triton source that reads a name which nothing defines", Tier: TierLint, Enforcer: "crates/karsi-core/src/lint/symbolic/name_scope.rs (KP21 undefined-name)", RegressionFixture: "crates/karsi-core/src/lint/symbolic/name_scope_test.rs"},
		{RuleID: "probe-blame-needs-evidence", Title: "A failed operator contract names a precondition only when the failed and the passed probes single it out", Tier: TierGuard, Enforcer: "internal/harness/op_contract.go + examples/_shared/karsi_contract_suite.py", RegressionFixture: "TestMicroFailureBlamesOnlyWhatTheProbesShow"},
		{RuleID: "names-unknown-to-the-backend", Title: "T0 rejects an API name that failed to compile in two campaigns on the backend and that no kernel which built uses", Tier: TierGuard, Enforcer: "internal/harness/name_rules.go", RegressionFixture: "TestOptionsThatFailedToCompileReachTheNextCampaign"},
		{RuleID: "test-timeout-bound", Title: "Go unit and race tests run with -timeout 120s (race 300s across internal and cmd)", Tier: TierLint, Enforcer: "Makefile", RegressionFixture: "Makefile"},
		{RuleID: "single-variable-edit", Title: "Change one optimization variable per candidate", Tier: TierProse, Enforcer: "skills/kernel-agent-rsi/SKILL.md"},
	}
}

// SyncDefaultEnforcers merges built-in DefaultEnforcers into reg, adding missing entries
// and upgrading stronger tiers/enforcers without dropping accumulated EvidenceEpisodes.
func SyncDefaultEnforcers(reg *EnforcerRegistry) bool {
	if reg == nil {
		return false
	}
	if reg.Entries == nil {
		reg.Entries = make(map[string]EnforcerEntry)
	}
	changed := false
	for _, def := range DefaultEnforcers() {
		prev, exists := reg.Entries[def.RuleID]
		if !exists {
			reg.Entries[def.RuleID] = def
			changed = true
			continue
		}
		if tierRank(def.Tier) > tierRank(prev.Tier) ||
			(tierRank(def.Tier) == tierRank(prev.Tier) && (prev.Enforcer != def.Enforcer || prev.RegressionFixture != def.RegressionFixture || prev.Title != def.Title)) {
			def.EvidenceEpisodes = prev.EvidenceEpisodes
			reg.Entries[def.RuleID] = def
			changed = true
		}
	}
	return changed
}

// ValidateEnforcerCompleteness ensures every non-prose rule names both an enforcer and a regression fixture.
func ValidateEnforcerCompleteness(entries []EnforcerEntry) []string {
	var issues []string
	for _, e := range entries {
		if e.Tier == TierProse {
			continue
		}
		if e.Enforcer == "" {
			issues = append(issues, fmt.Sprintf("rule %q (%s) missing enforcer", e.RuleID, e.Tier))
		}
		if e.RegressionFixture == "" {
			issues = append(issues, fmt.Sprintf("rule %q (%s) missing regression_fixture", e.RuleID, e.Tier))
		}
	}
	return issues
}
