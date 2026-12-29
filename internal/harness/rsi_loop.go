package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// HarnessEvalTask defines one evaluation task for the $HOME-isolated 3-arm harness gate.
// Real-boundary evaluation uses either Stage A kernel corpus checks (KernelSource + ExpectReject)
// or Stage B/C sandbox replay evaluators (EvaluateArmMetrics / NewShadowCampaignEvaluator).
type HarnessEvalTask struct {
	ID           string `json:"id"`
	Query        string `json:"query"`
	KernelSource string `json:"kernel_source,omitempty"`
	ExpectReject *bool  `json:"expect_reject,omitempty"`
}

// StageAGateReceipt captures deterministic static/corpus verification performed before Stage B/C replay.
type StageAGateReceipt struct {
	Passed             bool              `json:"passed"`
	AlwaysOnBytes      int               `json:"always_on_bytes"`
	AlwaysOnMaxBytes   int               `json:"always_on_max_bytes"`
	CleanTotal         int               `json:"clean_total"`
	CleanPassed        int               `json:"clean_passed"`
	FalsePositives     []string          `json:"false_positives,omitempty"`
	AdversarialTotal   int               `json:"adversarial_total"`
	AdversarialCaught  int               `json:"adversarial_caught"`
	Recall             float64           `json:"recall"`
	PortabilityErrors  []string          `json:"portability_errors,omitempty"`
	RejectedCandidates map[string]string `json:"rejected_candidates,omitempty"`
}

// HarnessArmOutcome records one arm's per-task scores and whole-trajectory token metrics across a split.
type HarnessArmOutcome struct {
	Label                    string                    `json:"label"`
	CaseScores               map[int]float64           `json:"case_scores"`
	CaseMetrics              map[int]HarnessCaseMetric `json:"case_metrics,omitempty"`
	Passed                   int                       `json:"passed"`
	TotalScore               float64                   `json:"total_score,omitempty"`
	GeomeanSpeedup           float64                   `json:"geomean_speedup,omitempty"`
	TotalInputTokens         int                       `json:"total_input_tokens,omitempty"`
	TotalOutputTokens        int                       `json:"total_output_tokens,omitempty"`
	TotalTokens              int                       `json:"total_tokens,omitempty"`
	TotalCacheWeightedTokens float64                   `json:"total_cache_weighted_tokens,omitempty"`
	TotalCalls               int                       `json:"total_calls,omitempty"`
	MeanTokens               float64                   `json:"mean_tokens,omitempty"`
	MeanCalls                float64                   `json:"mean_calls,omitempty"`
	OutputPerCall            float64                   `json:"output_per_call,omitempty"`
	MissingTokenTasks        int                       `json:"missing_token_tasks,omitempty"`
	TokenAccountingComplete  bool                      `json:"token_accounting_complete"`
	JointSolved              *JointSolvedEfficiency    `json:"joint_solved,omitempty"`
}

// HarnessRSIConfig configures one end-to-end Harness RSI evolution cycle.
type HarnessRSIConfig struct {
	VersionID                 string
	ParentVersionID           string
	CampaignID                string
	StateDir                  string
	LiveDir                   string // optional live harness directory to update on approval
	Spec                      SurfaceSpec
	BaseTree                  Tree
	ExtraCandidates           map[string]Tree // optional caller-supplied candidates (e.g. from LLM)
	Tasks                     []HarnessEvalTask
	ExpansionTasks            []HarnessEvalTask // optional m-task expansion split (Screen n -> Expand n+m)
	SelectionTasks            []HarnessEvalTask // optional disjoint frozen Selection split (Cawley & Talbot 2010)
	RequireNoHarnessFail      bool
	EnforceCostGate           bool    // enforce RSI-Efficiency token ceilings (1.03x on Evolve, <=1.00x on Selection)
	MaxCostRatio              float64 // optional explicit cost ceiling vs baseline (defaults to 1.00 when EnforceCostGate=true)
	ScreenCostCeilingRatio    float64 // optional Screen/Expand ceiling vs baseline (defaults to 1.03 when EnforceCostGate=true)
	ScoreAllowance            float64 // allowed total score deficit vs baseline (0 = strict non-regression; RSI-Efficiency uses 2.0)
	RequireJointSolvedSavings bool    // reject fail-faster token illusions where jointly-solved tasks do not save tokens
	ImproverTokens            int     // tokens spent proposing candidate edits (included in BreakEvenTasks)
	MaxBreakEvenTasks         int     // optional maximum projected future tasks to amortize search+selection cost
	CleanKernelDir            string  // optional directory of real legal kernels requiring zero false positives
	AdversarialKernelDir      string  // optional directory of real adversarial/buggy kernels for T0+rule recall
	LintPolicyPath            string  // optional verify.PreflightPolicy JSON path for corpus evaluation
	RequireCorpusGate         bool    // fail closed if CleanKernelDir or AdversarialKernelDir is missing
	StageAOnly                bool    // restrict promotion to verified verifier_rules.json changes against real kernel corpus
	DisableAblationPrune      bool    // disable RRSI leave-one-file-out pruning of zero-gain bundled edits
	EvaluateArm               func(ctx context.Context, label, sandboxDir string, tree Tree, tasks []HarnessEvalTask) (map[int]float64, error)
	EvaluateArmMetrics        func(ctx context.Context, label, sandboxDir string, tree Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error)
}

// HarnessRSIGateReceipt persists the full 3-arm + GEPA Pareto + RSI-Efficiency cost decision trail.
type HarnessRSIGateReceipt struct {
	Schema                 string                       `json:"schema"`
	VersionID              string                       `json:"version_id"`
	Timestamp              string                       `json:"timestamp"`
	SandboxDir             string                       `json:"sandbox_dir"`
	OutsideHome            bool                         `json:"outside_home"`
	Approved               bool                         `json:"approved"`
	AdoptedLabel           string                       `json:"adopted_label"`
	AdoptedAnonID          string                       `json:"adopted_anon_id,omitempty"`
	SurfaceHash            string                       `json:"surface_hash"`
	StageA                 *StageAGateReceipt           `json:"stage_a,omitempty"`
	ParetoWinners          []string                     `json:"pareto_winners,omitempty"`
	ScreenSkippedExpansion []string                     `json:"screen_skipped_expansion,omitempty"`
	Finalists              []string                     `json:"finalists,omitempty"`
	PrunedPaths            []string                     `json:"pruned_paths,omitempty"`
	InvalidTasksNoHarm     []string                     `json:"invalid_tasks_no_harness,omitempty"`
	Regressions            int                          `json:"regressions"`
	ImproverTokens         int                          `json:"improver_tokens,omitempty"`
	EvaluationTokens       int                          `json:"evaluation_tokens,omitempty"`
	SearchTotalTokens      int                          `json:"search_total_tokens,omitempty"`
	MeanTokensSavedPerTask float64                      `json:"mean_tokens_saved_per_task,omitempty"`
	BreakEvenTasks         *int                         `json:"break_even_tasks,omitempty"`
	Arms                   map[string]HarnessArmOutcome `json:"arms"`
	SelectionArms          map[string]HarnessArmOutcome `json:"selection_arms,omitempty"`
	Diff                   map[string][]string          `json:"diff,omitempty"`
	Reasons                []string                     `json:"reasons,omitempty"`
	IDMap                  map[string]string            `json:"id_map,omitempty"`
}

// SanitizeFTSQuery quotes natural-language terms so SQLite FTS5 MATCH never fails
// on punctuation such as '-', ':', '"', or '/'.
func SanitizeFTSQuery(q string) string {
	var parts []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			parts = append(parts, `"`+cur.String()+`"`)
			cur.Reset()
		}
	}
	for _, r := range q {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r > 127 {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return strings.Join(parts, " OR ")
}

// ProposeReflectiveCandidates synthesizes invariant (failure-guard) and domain (slow->fast + ACE)
// surface diffs from SQLite Data RSI tables without overflowing AlwaysOnMaxBytes.
func ProposeReflectiveCandidates(ctx context.Context, db *store.DB, spec SurfaceSpec, base Tree, campaignID string) (invUpdates, domUpdates Tree, err error) {
	invUpdates = make(Tree)
	domUpdates = make(Tree)
	if db == nil {
		return invUpdates, domUpdates, nil
	}

	// Invariant candidate: distill repeated failure clusters into on-demand skill.
	clusters, err := datarsi.ListFailureClusters(ctx, db, campaignID, 1, false)
	if err != nil {
		return nil, nil, err
	}
	if len(clusters) > 0 {
		var sb strings.Builder
		sb.WriteString("---\nname: failure-guard\ndescription: Guard against repeated kernel failure modes\n---\n\n")
		sb.WriteString("# Repeated Failure Guards\n\n")
		limit := len(clusters)
		if limit > 8 {
			limit = 8
		}
		for _, cl := range clusters[:limit] {
			sb.WriteString(fmt.Sprintf("- `%s` (%dx): %s\n", cl.FailClass, cl.Count, cl.Signature))
		}
		invUpdates["skills/failure-guard/SKILL.md"] = sb.String()
	}

	// Domain candidate: distill slow->fast pairs and ACE bullets into on-demand KB + skill.
	pairs, err := db.QuerySlowFastPairs(ctx, campaignID, "", "", 6)
	if err != nil {
		return nil, nil, err
	}
	bullets, err := db.ListActivePlaybookBullets(ctx, campaignID, 12)
	if err != nil {
		return nil, nil, err
	}
	if len(pairs) > 0 || len(bullets) > 0 {
		var kb strings.Builder
		kb.WriteString("# Slow->Fast Lessons (Data RSI)\n\n")
		for _, p := range pairs {
			kb.WriteString(fmt.Sprintf("## %s (SOL %+.3f, speedup %+.1f%%)\n", p.BottleneckTag, p.SOLDelta, p.SpeedupPct))
			if p.DiffHunk != "" {
				kb.WriteString("```diff\n" + p.DiffHunk + "\n```\n\n")
			}
		}
		for _, b := range bullets {
			kb.WriteString(fmt.Sprintf("- [%s +%d/-%d] %s\n", b.Section, b.HelpfulCount, b.HarmfulCount, b.Content))
		}
		domUpdates["kb/slow-fast-lessons.md"] = kb.String()
		domUpdates["skills/opt-playbook/SKILL.md"] = "---\nname: opt-playbook\ndescription: Verified slow->fast optimization patterns\n---\nRead `kb/slow-fast-lessons.md` before proposing edits.\n"
	}
	return invUpdates, domUpdates, nil
}

func materializeTree(root string, tree Tree) error {
	if err := os.MkdirAll(root, 0o755); err != nil {
		return err
	}
	keys := make([]string, 0, len(tree))
	for rel := range tree {
		keys = append(keys, rel)
	}
	sort.Strings(keys)
	for _, rel := range keys {
		content := tree[rel]
		norm, err := NormalizeRel(rel)
		if err != nil {
			return err
		}
		full := filepath.Join(root, norm)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			return err
		}
	}
	return nil
}

func isCorpusOnlyTask(tk HarnessEvalTask) bool {
	return tk.ExpectReject != nil && strings.TrimSpace(tk.KernelSource) != ""
}

func allCorpusTasks(tasks []HarnessEvalTask) bool {
	if len(tasks) == 0 {
		return false
	}
	for _, tk := range tasks {
		if !isCorpusOnlyTask(tk) {
			return false
		}
	}
	return true
}

func treeOnlyChangedRules(base, cand Tree) bool {
	diff := DiffTrees(base, cand)
	for _, bucket := range []string{"added", "modified", "removed"} {
		for _, p := range diff[bucket] {
			if p != "kb/verifier_rules.json" && p != "verifier_rules.json" && p != "rules/verifier_rules.json" {
				return false
			}
		}
	}
	return len(diff["added"])+len(diff["modified"])+len(diff["removed"]) > 0
}

// evaluateCorpusTasks runs real Rust karsi-verify + declarative verifier_rules.json evaluation.
// Substring self-grading has been permanently removed: non-corpus tasks fail closed with an error.
func evaluateCorpusTasks(tree Tree, live []VerifierRule, policy *verify.PreflightPolicy, tasks []HarnessEvalTask) (map[int]float64, error) {
	if !allCorpusTasks(tasks) {
		return nil, fmt.Errorf("real evaluator required for non-corpus tasks: substring self-grading has been removed; supply EvaluateArmMetrics (--eval-cmd / --shadow-config) or KernelSource+ExpectReject corpus tasks")
	}
	rules, rerr := parseRulesFromTree(tree)
	if rerr != nil {
		return nil, rerr
	}
	hasTree := len(tree) > 0
	var vc *verify.Client
	if hasTree {
		c, err := verify.NewClient("")
		if err != nil {
			return nil, fmt.Errorf("init rust verifier for corpus evaluation: %w", err)
		}
		vc = c
		defer vc.Close()
	}
	scores := make(map[int]float64, len(tasks))
	for i, tk := range tasks {
		if !hasTree || vc == nil {
			scores[i] = 0.0
			continue
		}
		rejected, lerr := kernelRejectedByGate(tk.KernelSource, vc, policy, rules, live, true)
		if lerr != nil {
			return nil, lerr
		}
		if rejected == *tk.ExpectReject {
			scores[i] = 1.0
		} else {
			scores[i] = 0.0
		}
	}
	return scores, nil
}

func backupAndApplyLive(stateDir, liveDir, versionID string, next Tree) error {
	if liveDir == "" {
		return nil
	}
	bdir := filepath.Join(stateDir, "harness_backups", versionID)
	if err := os.MkdirAll(bdir, 0o755); err != nil {
		return err
	}
	existed := make(map[string]bool)
	for rel := range next {
		norm, err := NormalizeRel(rel)
		if err != nil {
			return err
		}
		src := filepath.Join(liveDir, norm)
		b, err := os.ReadFile(src)
		if err == nil {
			existed[norm] = true
			dst := filepath.Join(bdir, norm)
			if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
				return err
			}
			if err := os.WriteFile(dst, b, 0o644); err != nil {
				return err
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		} else {
			existed[norm] = false
		}
	}
	mb, _ := json.MarshalIndent(existed, "", "  ")
	if err := proc.WriteFileAtomic(filepath.Join(bdir, "manifest.json"), mb, 0o644); err != nil {
		return err
	}
	return materializeTree(liveDir, next)
}

// RollbackHarness restores liveDir to its exact pre-promotion state for versionID.
func RollbackHarness(stateDir, liveDir, versionID string) error {
	bdir := filepath.Join(stateDir, "harness_backups", versionID)
	mb, err := os.ReadFile(filepath.Join(bdir, "manifest.json"))
	if err != nil {
		return fmt.Errorf("missing harness backup manifest for %q: %w", versionID, err)
	}
	var existed map[string]bool
	if err := json.Unmarshal(mb, &existed); err != nil {
		return err
	}
	for rel, had := range existed {
		norm, err := NormalizeRel(rel)
		if err != nil {
			return err
		}
		target := filepath.Join(liveDir, norm)
		if !had {
			if err := os.Remove(target); err != nil && !errors.Is(err, os.ErrNotExist) {
				return err
			}
			continue
		}
		b, err := os.ReadFile(filepath.Join(bdir, norm))
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		if err := proc.WriteFileAtomic(target, b, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// RunHarnessRSI runs SurfaceSpec validation, $HOME-outside 3-arm sandbox replay
// (no_harness / baseline / candidates), GEPA per-case Pareto filtering, blinded
// tie-breaking, promotion with backup, and SQLite harness_versions + experience recording.
func RunHarnessRSI(ctx context.Context, db *store.DB, cfg HarnessRSIConfig) (HarnessRSIGateReceipt, error) {
	rec, err := runHarnessRSI(ctx, db, cfg)
	if err != nil || rec.Approved || db == nil {
		return rec, err
	}
	// An adopted version leaves a harness_versions row; a rejected round is only visible as an event.
	reason := ""
	if len(rec.Reasons) > 0 {
		reason = rec.Reasons[0]
	}
	if err := db.AppendRSIEvents(ctx, store.RSIEvent{
		Layer: store.RSILayerHarness, Kind: "reject", SubjectID: rec.VersionID, Detail: reason,
	}); err != nil { // the verdict stands without its history record
		rec.Reasons = append(rec.Reasons, fmt.Sprintf("RSI history event not recorded: %v", err))
	}
	return rec, nil
}

func runHarnessRSI(ctx context.Context, db *store.DB, cfg HarnessRSIConfig) (HarnessRSIGateReceipt, error) {
	if cfg.Spec.Name == "" {
		cfg.Spec = DefaultKernelSurfaceSpec()
	}
	if cfg.VersionID == "" {
		cfg.VersionID = fmt.Sprintf("hv-%d", time.Now().UTC().UnixNano())
	}
	base := cfg.BaseTree.Clone()
	if len(base) == 0 {
		base = loadOrDefaultBaseTree(cfg.LiveDir, cfg.Spec)
	}
	if len(cfg.Tasks) == 0 {
		cfg.Tasks = synthesizeEvalTasksFromDB(ctx, db, cfg.CampaignID)
	}

	sandbox, outsideHome, err := rsi.CreateSandboxOutsideHome()
	if err != nil {
		return HarnessRSIGateReceipt{}, err
	}
	defer os.RemoveAll(sandbox)

	rec := HarnessRSIGateReceipt{
		Schema:       "karsi-harness-rsi-gate/v1",
		VersionID:    cfg.VersionID,
		Timestamp:    time.Now().UTC().Format(time.RFC3339),
		SandboxDir:   sandbox,
		OutsideHome:  outsideHome,
		AdoptedLabel: "baseline",
		SurfaceHash:  SurfaceHash(base),
		Arms:         map[string]HarnessArmOutcome{},
	}
	if !outsideHome {
		rec.Approved = false
		rec.Reasons = append(rec.Reasons, "sandbox could not be placed outside $HOME")
		return rec, nil
	}

	// Fail closed immediately if real-boundary evaluator requirements are unmet.
	hasExternalEval := cfg.EvaluateArmMetrics != nil || cfg.EvaluateArm != nil
	if !hasExternalEval && !allCorpusTasks(cfg.Tasks) {
		return rec, fmt.Errorf("real evaluator required for non-corpus tasks: substring self-grading has been removed; supply EvaluateArmMetrics (--eval-cmd / --shadow-config) or KernelSource+ExpectReject corpus tasks")
	}
	if cfg.RequireCorpusGate && (strings.TrimSpace(cfg.CleanKernelDir) == "" || strings.TrimSpace(cfg.AdversarialKernelDir) == "") {
		rec.Approved = false
		rec.Reasons = append(rec.Reasons, "stage_a_failed: RequireCorpusGate requires both CleanKernelDir and AdversarialKernelDir")
		return rec, nil
	}

	// Build candidate trees: reflective (invariant/domain) + caller ExtraCandidates.
	candidates := map[string]Tree{"baseline": base.Clone()}
	stageARec := &StageAGateReceipt{
		AlwaysOnBytes:      len(AlwaysOnText(cfg.Spec, base)),
		AlwaysOnMaxBytes:   cfg.Spec.AlwaysOnMaxBytes,
		PortabilityErrors:  checkPortabilityBoundary(cfg.Spec, base),
		RejectedCandidates: map[string]string{},
	}
	rec.StageA = stageARec
	invUpd, domUpd, err := ProposeReflectiveCandidates(ctx, db, cfg.Spec, base, cfg.CampaignID)
	if err != nil {
		return rec, err
	}
	addValidated := func(label string, updates Tree) {
		if len(updates) == 0 {
			return
		}
		cand := ApplyDiff(base, updates, nil)
		AutoTrigger(cfg.Spec, cand)
		errs := ValidateSurface(cfg.Spec, cand)
		if len(errs) > 0 {
			msg := fmt.Sprintf("candidate %s rejected by surface validator: %s", label, strings.Join(errs, "; "))
			rec.Reasons = append(rec.Reasons, msg)
			stageARec.RejectedCandidates[label] = strings.Join(errs, "; ")
			return
		}
		if (cfg.StageAOnly || !hasExternalEval) && !treeOnlyChangedRules(base, cand) {
			msg := fmt.Sprintf("candidate %s rejected in Stage-A/corpus-only mode: non-rule harness surface edits require real Stage B/C evaluator", label)
			rec.Reasons = append(rec.Reasons, msg)
			stageARec.RejectedCandidates[label] = msg
			return
		}
		candidates[label] = cand
	}
	addValidated("invariant", invUpd)
	addValidated("domain", domUpd)
	for lbl, upd := range cfg.ExtraCandidates {
		if lbl == "baseline" || lbl == "no_harness" {
			continue
		}
		addValidated(lbl, upd)
	}

	// Stage A (mandatory before ANY Stage B/C replay): real-kernel corpus zero-FP + non-regressing recall
	// evaluated on the resolved `base` tree and every validated candidate.
	var baseCorpus CorpusGateReport
	liveRules, rerr := parseRulesFromTree(base)
	if rerr != nil {
		stageARec.Passed = false
		rec.Reasons = append(rec.Reasons, fmt.Sprintf("stage_a_failed: invalid baseline rules: %v", rerr))
		return rec, nil
	}
	if cfg.CleanKernelDir != "" || cfg.AdversarialKernelDir != "" {
		bc, berr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, liveRules, liveRules, cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if berr != nil {
			return rec, berr
		}
		baseCorpus = bc
		stageARec.CleanTotal = bc.CleanTotal
		stageARec.CleanPassed = bc.CleanPassed
		stageARec.FalsePositives = bc.FalsePositives
		stageARec.AdversarialTotal = bc.AdversarialTotal
		stageARec.AdversarialCaught = bc.AdversarialCaught
		stageARec.Recall = bc.Recall
		if len(bc.FalsePositives) > 0 {
			stageARec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("stage_a_failed: baseline caused clean-corpus false positives: %v", bc.FalsePositives))
			return rec, nil
		}
		if cfg.RequireCorpusGate && bc.CleanTotal == 0 {
			stageARec.Passed = false
			rec.Reasons = append(rec.Reasons, "stage_a_failed: CleanKernelDir contains 0 legal kernels")
			return rec, nil
		}
		if cfg.RequireCorpusGate && bc.AdversarialTotal == 0 {
			stageARec.Passed = false
			rec.Reasons = append(rec.Reasons, "stage_a_failed: AdversarialKernelDir contains 0 adversarial kernels")
			return rec, nil
		}
		stageARec.Passed = true
		for lbl := range candidates {
			if lbl == "baseline" {
				continue
			}
			candRules, rerr := parseRulesFromTree(candidates[lbl])
			if rerr != nil {
				msg := fmt.Sprintf("stage_a invalid verifier rules: %v", rerr)
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("arm %s rejected before Stage B/C (%s)", lbl, msg))
				stageARec.RejectedCandidates[lbl] = msg
				delete(candidates, lbl)
				rec.Arms[lbl] = HarnessArmOutcome{Label: lbl, CaseScores: map[int]float64{}}
				continue
			}
			crep, cerr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, candRules, liveRules, cfg.CleanKernelDir, cfg.AdversarialKernelDir)
			if cerr != nil {
				return rec, cerr
			}
			if len(crep.FalsePositives) > 0 {
				msg := fmt.Sprintf("stage_a clean-corpus false positives: %v (when the corpus is for one backend, name it with --lint-policy)", crep.FalsePositives)
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("arm %s rejected before Stage B/C (%s)", lbl, msg))
				stageARec.RejectedCandidates[lbl] = msg
				delete(candidates, lbl)
				rec.Arms[lbl] = HarnessArmOutcome{Label: lbl, CaseScores: map[int]float64{}}
			} else if crep.AdversarialTotal > 0 && (crep.AdversarialCaught == 0 || crep.AdversarialCaught < baseCorpus.AdversarialCaught) {
				msg := fmt.Sprintf("stage_a regressed adversarial recall (%d/%d vs baseline %d/%d)",
					crep.AdversarialCaught, crep.AdversarialTotal, baseCorpus.AdversarialCaught, baseCorpus.AdversarialTotal)
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("arm %s rejected before Stage B/C (%s)", lbl, msg))
				stageARec.RejectedCandidates[lbl] = msg
				delete(candidates, lbl)
				rec.Arms[lbl] = HarnessArmOutcome{Label: lbl, CaseScores: map[int]float64{}}
			}
		}
	} else {
		stageARec.Passed = len(stageARec.PortabilityErrors) == 0 && (cfg.Spec.AlwaysOnMaxBytes <= 0 || stageARec.AlwaysOnBytes <= cfg.Spec.AlwaysOnMaxBytes)
	}
	evalTokens := 0
	evalArm := func(label, splitTag string, tree Tree, splitTasks []HarnessEvalTask) (HarnessArmOutcome, error) {
		armDir := filepath.Join(sandbox, splitTag+"-"+label)
		if err := materializeTree(armDir, tree); err != nil {
			return HarnessArmOutcome{}, err
		}
		if cfg.EvaluateArmMetrics != nil {
			metrics, merr := cfg.EvaluateArmMetrics(ctx, label, armDir, tree.Clone(), splitTasks)
			if merr != nil {
				return HarnessArmOutcome{}, merr
			}
			out := SummarizeCaseMetrics(label, metrics, len(splitTasks))
			evalTokens += out.TotalTokens
			return out, nil
		}
		var scores map[int]float64
		if cfg.EvaluateArm != nil {
			scores, err = cfg.EvaluateArm(ctx, label, armDir, tree.Clone(), splitTasks)
			if err != nil {
				return HarnessArmOutcome{}, err
			}
		} else {
			policy, perr := loadPolicyFile(cfg.LintPolicyPath)
			if perr != nil {
				return HarnessArmOutcome{}, perr
			}
			scores, err = evaluateCorpusTasks(tree, liveRules, policy, splitTasks)
			if err != nil {
				return HarnessArmOutcome{}, err
			}
		}
		metrics := make(map[int]HarnessCaseMetric, len(scores))
		for idx, sc := range scores {
			metrics[idx] = HarnessCaseMetric{Score: sc, Calls: 1}
		}
		out := SummarizeCaseMetrics(label, metrics, len(splitTasks))
		evalTokens += out.TotalTokens
		return out, nil
	}

	syncSearchTokens := func() {
		rec.ImproverTokens = cfg.ImproverTokens
		rec.EvaluationTokens = evalTokens
		rec.SearchTotalTokens = cfg.ImproverTokens + evalTokens
	}

	noHarm, err := evalArm("no_harness", "screen", Tree{}, cfg.Tasks)
	if err != nil {
		return rec, err
	}
	rec.Arms["no_harness"] = noHarm
	if cfg.RequireNoHarnessFail {
		for i, tk := range cfg.Tasks {
			if noHarm.CaseScores[i] >= 1.0 {
				rec.InvalidTasksNoHarm = append(rec.InvalidTasksNoHarm, tk.ID)
			}
		}
		if len(rec.InvalidTasksNoHarm) > 0 {
			syncSearchTokens()
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("task(s) trivially passed under no_harness: %v", rec.InvalidTasksNoHarm))
			return rec, nil
		}
	}

	screenCeil := cfg.ScreenCostCeilingRatio
	if screenCeil <= 0 && cfg.EnforceCostGate {
		screenCeil = DefaultScreenCostCeilingRatio
	}
	finalCeil := cfg.MaxCostRatio
	if finalCeil <= 0 && cfg.EnforceCostGate {
		finalCeil = DefaultSelectionCostRatio
	}

	baseScreen, err := evalArm("baseline", "screen", candidates["baseline"], cfg.Tasks)
	if err != nil {
		return rec, err
	}
	baseCombined := baseScreen
	combinedTaskLen := len(cfg.Tasks)
	var baseExpand HarnessArmOutcome
	hasExpand := len(cfg.ExpansionTasks) > 0

	labels := make([]string, 0, len(candidates))
	for l := range candidates {
		if l != "baseline" {
			labels = append(labels, l)
		}
	}
	sort.Strings(labels)

	// Stage 1: Screen(n) — fast reject candidates failing quality floor or 1.03x token ceiling BEFORE running ExpansionTasks(m).
	screenPassed := make([]string, 0, len(labels))
	screenOutcomes := make(map[string]HarnessArmOutcome, len(labels))
	for _, lbl := range labels {
		out, eerr := evalArm(lbl, "screen", candidates[lbl], cfg.Tasks)
		if eerr != nil {
			return rec, eerr
		}
		screenOutcomes[lbl] = out
		rec.Arms[lbl] = out
		if hasExpand {
			if out.TotalScore+cfg.ScoreAllowance+1e-9 < baseScreen.TotalScore {
				rec.ScreenSkippedExpansion = append(rec.ScreenSkippedExpansion, lbl)
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s skipped expansion: failed screen(n) quality floor (%.2f < %.2f - %.2f)", lbl, out.TotalScore, baseScreen.TotalScore, cfg.ScoreAllowance))
				continue
			}
			if screenCeil > 0 && baseScreen.TotalTokens > 0 && float64(out.TotalTokens) > screenCeil*float64(baseScreen.TotalTokens)+1e-9 {
				rec.ScreenSkippedExpansion = append(rec.ScreenSkippedExpansion, lbl)
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s skipped expansion: exceeded screen(n) token ceiling (%d > %.2fx %d)", lbl, out.TotalTokens, screenCeil, baseScreen.TotalTokens))
				continue
			}
		}
		screenPassed = append(screenPassed, lbl)
	}

	// Stage 2: Expand(n+m) when ExpansionTasks is provided and >=1 candidate passed Screen(n).
	if hasExpand && len(screenPassed) > 0 {
		baseExpand, err = evalArm("baseline", "expand", candidates["baseline"], cfg.ExpansionTasks)
		if err != nil {
			return rec, err
		}
		baseCombined = combineArmOutcomes("baseline", baseScreen, len(cfg.Tasks), baseExpand, len(cfg.ExpansionTasks))
		combinedTaskLen = len(cfg.Tasks) + len(cfg.ExpansionTasks)
	}
	rec.Arms["baseline"] = baseCombined

	var paretoInput []CaseScoreCandidate
	paretoInput = append(paretoInput, CaseScoreCandidate{
		ID:         "baseline",
		CaseScores: baseCombined.CaseScores,
		Tree:       candidates["baseline"],
	})
	for _, lbl := range screenPassed {
		comb := screenOutcomes[lbl]
		if hasExpand {
			expOut, eerr := evalArm(lbl, "expand", candidates[lbl], cfg.ExpansionTasks)
			if eerr != nil {
				return rec, eerr
			}
			comb = combineArmOutcomes(lbl, comb, len(cfg.Tasks), expOut, len(cfg.ExpansionTasks))
		}
		js := ComputeJointSolvedEfficiency(baseCombined, comb, combinedTaskLen)
		comb.JointSolved = &js
		rec.Arms[lbl] = comb
		paretoInput = append(paretoInput, CaseScoreCandidate{
			ID:         lbl,
			CaseScores: comb.CaseScores,
			Tree:       candidates[lbl],
		})
	}

	// Filter quality-qualified & cost-qualified candidates against baseline and run GEPA Pareto selection.
	baseOutcome := rec.Arms["baseline"]
	paretoWinners := SelectParetoCandidates(paretoInput)
	for _, pw := range paretoWinners {
		rec.ParetoWinners = append(rec.ParetoWinners, pw.ID)
	}
	paretoSet := make(map[string]bool, len(paretoWinners))
	for _, pw := range paretoWinners {
		paretoSet[pw.ID] = true
	}

	evolveCostCap := finalCeil
	if len(cfg.SelectionTasks) > 0 && screenCeil > 0 {
		evolveCostCap = screenCeil
	}
	costMode := cfg.EnforceCostGate || cfg.MaxCostRatio > 0 || cfg.RequireJointSolvedSavings || cfg.MaxBreakEvenTasks > 0

	var eligible []CaseScoreCandidate
	for _, lbl := range screenPassed {
		candOut := rec.Arms[lbl]
		reg := false
		improvedQuality := false
		for i := 0; i < combinedTaskLen; i++ {
			bs := baseOutcome.CaseScores[i]
			cs := candOut.CaseScores[i]
			if cs+1e-9 < bs || (bs >= 1.0 && cs < 1.0) {
				reg = true
			}
			if cs > bs {
				improvedQuality = true
			}
		}
		if cfg.ScoreAllowance <= 0 && reg {
			rec.Regressions++
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s regressed on baseline-passing task", lbl))
			continue
		}
		if candOut.TotalScore+cfg.ScoreAllowance+1e-9 < baseOutcome.TotalScore {
			rec.Regressions++
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s fell below evolve quality floor (%.2f < %.2f - %.2f)", lbl, candOut.TotalScore, baseOutcome.TotalScore, cfg.ScoreAllowance))
			continue
		}
		effOK, _, effReason := CheckCandidateEfficiencyGate(lbl, baseOutcome, candOut, combinedTaskLen, evolveCostCap, cfg.RequireJointSolvedSavings && len(cfg.SelectionTasks) == 0)
		if !effOK {
			rec.Reasons = append(rec.Reasons, effReason)
			continue
		}
		lowerCost := baseOutcome.TokenAccountingComplete && candOut.TokenAccountingComplete && baseOutcome.TotalTokens > 0 && candOut.TotalTokens < baseOutcome.TotalTokens
		if !costMode {
			if !paretoSet[lbl] || !improvedQuality {
				continue
			}
		} else {
			if !improvedQuality && !lowerCost && len(cfg.SelectionTasks) == 0 {
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s neither improved quality nor reduced token cost", lbl))
				continue
			}
		}
		rec.Finalists = append(rec.Finalists, lbl)
		eligible = append(eligible, CaseScoreCandidate{
			ID:         lbl,
			CaseScores: candOut.CaseScores,
			Tree:       candidates[lbl],
		})
	}

	// Stage 3: Frozen Selection split (arXiv:2612.22689 §3.3 & Cawley & Talbot 2010) when SelectionTasks is provided.
	activeOutcomes := rec.Arms
	activeBase := baseOutcome
	activeTaskLen := combinedTaskLen
	if len(cfg.SelectionTasks) > 0 && len(eligible) > 0 {
		activeTaskLen = len(cfg.SelectionTasks)
		rec.SelectionArms = make(map[string]HarnessArmOutcome, len(eligible)+1)
		selBase, serr := evalArm("baseline", "selection", candidates["baseline"], cfg.SelectionTasks)
		if serr != nil {
			return rec, serr
		}
		rec.SelectionArms["baseline"] = selBase
		var selQualified []CaseScoreCandidate
		for _, cand := range eligible {
			selOut, cerr := evalArm(cand.ID, "selection", cand.Tree, cfg.SelectionTasks)
			if cerr != nil {
				return rec, cerr
			}
			effOK, js, effReason := CheckCandidateEfficiencyGate(cand.ID, selBase, selOut, len(cfg.SelectionTasks), finalCeil, cfg.RequireJointSolvedSavings)
			selOut.JointSolved = &js
			rec.SelectionArms[cand.ID] = selOut
			if cfg.ScoreAllowance <= 0 {
				selReg := false
				for i := 0; i < len(cfg.SelectionTasks); i++ {
					if selOut.CaseScores[i]+1e-9 < selBase.CaseScores[i] || (selBase.CaseScores[i] >= 1.0 && selOut.CaseScores[i] < 1.0) {
						selReg = true
						break
					}
				}
				if selReg {
					rec.Regressions++
					rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s regressed on frozen selection baseline-passing task", cand.ID))
					continue
				}
			}
			if selOut.TotalScore+cfg.ScoreAllowance+1e-9 < selBase.TotalScore {
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s failed frozen selection quality floor (%.2f < %.2f - %.2f)", cand.ID, selOut.TotalScore, selBase.TotalScore, cfg.ScoreAllowance))
				continue
			}
			if !effOK {
				rec.Reasons = append(rec.Reasons, "selection: "+effReason)
				continue
			}
			if costMode && selOut.TotalScore <= selBase.TotalScore && (!selBase.TokenAccountingComplete || !selOut.TokenAccountingComplete || selBase.TotalTokens <= 0 || selOut.TotalTokens >= selBase.TotalTokens) {
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s neither improved quality nor lowered tokens on frozen selection", cand.ID))
				continue
			}
			selQualified = append(selQualified, cand)
		}
		eligible = selQualified
		activeOutcomes = rec.SelectionArms
		activeBase = selBase
	}

	syncSearchTokens()
	if len(eligible) == 0 {
		rec.Approved = false
		if len(rec.Reasons) == 0 {
			rec.Reasons = append(rec.Reasons, "no candidate strictly improved over baseline without regression")
		}
		return rec, nil
	}

	// Deterministic blinded selection across eligible finalists.
	// In costMode, select lowest token cost first, breaking ties by higher quality (RSI-Efficiency search.py:588);
	// otherwise select highest passed count as before.
	blindLabels := []string{"baseline"}
	for _, e := range eligible {
		blindLabels = append(blindLabels, e.ID)
	}
	idMap := AssignAnonIDs(blindLabels, cfg.CampaignID+"|"+cfg.VersionID)
	rec.IDMap = idMap
	best := eligible[0]
	for _, e := range eligible[1:] {
		eo := activeOutcomes[e.ID]
		bo := activeOutcomes[best.ID]
		if costMode && eo.TotalTokens > 0 && bo.TotalTokens > 0 {
			if eo.TotalTokens < bo.TotalTokens || (eo.TotalTokens == bo.TotalTokens && eo.TotalScore > bo.TotalScore) {
				best = e
			}
		} else if eo.Passed > bo.Passed || (eo.Passed == bo.Passed && eo.TotalScore > bo.TotalScore) {
			best = e
		}
	}

	// Compute search cost amortization (BreakEvenTasks) and enforce MaxBreakEvenTasks when set.
	bestOut := activeOutcomes[best.ID]
	rec.MeanTokensSavedPerTask = activeBase.MeanTokens - bestOut.MeanTokens
	if be, hasSavings := ComputeBreakEvenTasks(rec.SearchTotalTokens, activeBase.MeanTokens, bestOut.MeanTokens); hasSavings {
		rec.BreakEvenTasks = &be
		if cfg.MaxBreakEvenTasks > 0 && be > cfg.MaxBreakEvenTasks {
			rec.Approved = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf(
				"break_even_exceeded: candidate %s requires %d future tasks to amortize %d search tokens (cap %d)",
				best.ID, be, rec.SearchTotalTokens, cfg.MaxBreakEvenTasks,
			))
			return rec, nil
		}
	} else if cfg.MaxBreakEvenTasks > 0 {
		rec.Approved = false
		rec.Reasons = append(rec.Reasons, fmt.Sprintf(
			"break_even_exceeded: candidate %s saves %.2f tokens/task <= 0; cannot amortize %d search tokens within cap %d",
			best.ID, rec.MeanTokensSavedPerTask, rec.SearchTotalTokens, cfg.MaxBreakEvenTasks,
		))
		return rec, nil
	}

	for anonID, lbl := range idMap {
		if lbl == best.ID {
			rec.AdoptedAnonID = anonID
			break
		}
	}

	// RRSI Leave-One-File-Out Ablation Pruner (arXiv:2609.24972): strip redundant bundled
	// file edits that contribute zero per-case score or token savings.
	if !cfg.DisableAblationPrune && cfg.EvaluateArmMetrics == nil {
		prunedTree, prunedPaths, perr := ablateRedundantFiles(cfg.Spec, base, best.Tree, activeOutcomes[best.ID], activeTaskLen, func(t Tree) (HarnessArmOutcome, error) {
			if len(cfg.SelectionTasks) > 0 {
				return evalArm(best.ID+"-prune", "selection", t, cfg.SelectionTasks)
			}
			scr, err := evalArm(best.ID+"-prune", "screen", t, cfg.Tasks)
			if err != nil {
				return HarnessArmOutcome{}, err
			}
			if hasExpand {
				exp, err := evalArm(best.ID+"-prune", "expand", t, cfg.ExpansionTasks)
				if err != nil {
					return HarnessArmOutcome{}, err
				}
				return combineArmOutcomes(best.ID+"-prune", scr, len(cfg.Tasks), exp, len(cfg.ExpansionTasks)), nil
			}
			return scr, nil
		})
		if perr == nil && len(prunedPaths) > 0 {
			best.Tree = prunedTree
			rec.PrunedPaths = prunedPaths
		}
	}

	rec.Approved = true
	rec.AdoptedLabel = best.ID
	rec.SurfaceHash = SurfaceHash(best.Tree)
	rec.Diff = DiffTrees(base, best.Tree)

	var receiptPath string
	rollbackOnPersistErr := func(cause error) (HarnessRSIGateReceipt, error) {
		rec.Approved = false
		if receiptPath != "" {
			_ = os.Remove(receiptPath)
		}
		if cfg.StateDir != "" && cfg.LiveDir != "" {
			if rberr := RollbackHarness(cfg.StateDir, cfg.LiveDir, cfg.VersionID); rberr != nil {
				return rec, errors.Join(cause, rberr)
			}
		}
		return rec, cause
	}

	if cfg.StateDir != "" {
		if err := backupAndApplyLive(cfg.StateDir, cfg.LiveDir, cfg.VersionID, best.Tree); err != nil {
			rec.Approved = false
			return rec, err
		}
		rdir := filepath.Join(cfg.StateDir, "harness_receipts")
		if err := os.MkdirAll(rdir, 0o755); err != nil {
			return rollbackOnPersistErr(err)
		}
		rb, err := json.MarshalIndent(rec, "", "  ")
		if err != nil {
			return rollbackOnPersistErr(err)
		}
		rp := filepath.Join(rdir, cfg.VersionID+".json")
		if err := proc.WriteFileAtomic(rp, append(rb, '\n'), 0o644); err != nil {
			return rollbackOnPersistErr(err)
		}
		receiptPath = rp
	}

	if db != nil {
		diffJSON, err := json.Marshal(rec.Diff)
		if err != nil {
			return rollbackOnPersistErr(err)
		}
		if err := db.SaveHarnessVersion(ctx, store.HarnessVersion{
			ID:          cfg.VersionID,
			ParentID:    cfg.ParentVersionID,
			SurfaceHash: rec.SurfaceHash,
			DiffJSON:    string(diffJSON),
			Adopted:     true,
			Notes:       fmt.Sprintf("adopted=%s pareto=%v", best.ID, rec.ParetoWinners),
		}); err != nil {
			return rollbackOnPersistErr(err)
		}
		editsJSON, err := json.Marshal(rec.Diff)
		if err != nil {
			return rollbackOnPersistErr(err)
		}
		if err := db.PutExperience(ctx, store.ExperienceEntry{
			ID:               "exp-" + cfg.VersionID,
			TaskID:           cfg.CampaignID,
			HarnessVersionID: cfg.VersionID,
			Title:            fmt.Sprintf("Harness RSI %s adopted %s", cfg.VersionID, best.ID),
			Summary:          fmt.Sprintf("passed %d/%d tasks (baseline %d/%d)", activeOutcomes[best.ID].Passed, activeTaskLen, activeBase.Passed, activeTaskLen),
			Why:              fmt.Sprintf("GEPA Pareto winner %s without baseline regression", best.ID),
			EditsJSON:        string(editsJSON),
			TrajectoryIDs:    "[]",
			Tags:             strings.Join([]string{"harness-rsi", cfg.CampaignID, best.ID}, " "),
		}); err != nil {
			return rollbackOnPersistErr(err)
		}
	}
	return rec, nil
}

func ablateRedundantFiles(
	spec SurfaceSpec,
	base, winner Tree,
	bestOut HarnessArmOutcome,
	taskLen int,
	evalFn func(Tree) (HarnessArmOutcome, error),
) (Tree, []string, error) {
	changed := make([]string, 0)
	keys := make(map[string]bool, len(base)+len(winner))
	for k := range base {
		keys[k] = true
	}
	for k := range winner {
		keys[k] = true
	}
	for k := range keys {
		if base[k] != winner[k] {
			changed = append(changed, k)
		}
	}
	sort.Strings(changed)
	if len(changed) < 2 {
		return winner, nil, nil
	}

	cur := winner.Clone()
	var pruned []string
	for _, path := range changed {
		// Skip pruning the auto-trigger file if it still has base content modified only by skill triggers.
		if spec.AutoTriggerFile != "" && path == spec.AutoTriggerFile {
			baseClone := base.Clone()
			updates := Tree{}
			for k, v := range cur {
				if k != path && base[k] != v {
					updates[k] = v
				}
			}
			cand := ApplyDiff(baseClone, updates, nil)
			AutoTrigger(spec, cand)
			if cand[path] == cur[path] {
				continue
			}
		}
		// Preserve referential integrity: never prune a file referenced by another surviving file.
		referenced := false
		for other, content := range cur {
			if other != path && strings.Contains(content, path) {
				referenced = true
				break
			}
		}
		if referenced {
			continue
		}
		trial := cur.Clone()
		if bv, existed := base[path]; existed {
			trial[path] = bv
		} else {
			delete(trial, path)
		}
		AutoTrigger(spec, trial)
		if len(ValidateSurface(spec, trial)) > 0 {
			continue
		}
		out, err := evalFn(trial)
		if err != nil {
			return cur, pruned, err
		}
		regressed := false
		for i := 0; i < taskLen; i++ {
			if out.CaseScores[i] < bestOut.CaseScores[i]-1e-9 {
				regressed = true
				break
			}
		}
		if regressed || out.TotalTokens > bestOut.TotalTokens {
			continue
		}
		cur = trial
		bestOut = out
		pruned = append(pruned, path)
	}
	return cur, pruned, nil
}

const (
	defaultBriefLine      = "Follow sealed evaluation contract and paired timing protocol."
	defaultGuardrailsLine = "Never alter reference checks or measurement synchronization."
)

func loadOrDefaultBaseTree(liveDir string, spec SurfaceSpec) Tree {
	tree := Tree{}
	alwaysSet := make(map[string]bool, len(spec.AlwaysOn))
	for _, a := range spec.AlwaysOn {
		if n, err := NormalizeRel(a); err == nil {
			alwaysSet[n] = true
		}
	}
	matchesSurface := func(norm string) bool {
		if alwaysSet[norm] || (spec.HooksFile != "" && norm == spec.HooksFile) ||
			(spec.PolicyFile != "" && norm == spec.PolicyFile) ||
			(spec.AutoTriggerFile != "" && norm == spec.AutoTriggerFile) {
			return true
		}
		for _, pfx := range []string{spec.SkillPrefix, spec.KBPrefix, spec.ScriptPrefix} {
			if pfx != "" && strings.HasPrefix(norm, pfx) {
				return true
			}
		}
		return false
	}
	if strings.TrimSpace(liveDir) != "" {
		if info, err := os.Stat(liveDir); err == nil && info.IsDir() {
			_ = filepath.WalkDir(liveDir, func(path string, d fs.DirEntry, werr error) error {
				if werr != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
					return nil
				}
				rel, rerr := filepath.Rel(liveDir, path)
				if rerr != nil {
					return nil
				}
				norm, nerr := NormalizeRel(filepath.ToSlash(rel))
				if nerr != nil || !matchesSurface(norm) {
					return nil
				}
				fi, ferr := d.Info()
				if ferr != nil || fi.Size() > 128*1024 {
					return nil
				}
				if b, rerr := os.ReadFile(path); rerr == nil {
					tree[norm] = string(b)
				}
				return nil
			})
		}
	}
	if alwaysSet["campaign_prompt.md"] && tree["campaign_prompt.md"] == "" {
		tree["campaign_prompt.md"] = DefaultCampaignPromptTemplate
	}
	if alwaysSet["brief.md"] && tree["brief.md"] == "" {
		tree["brief.md"] = defaultBriefLine
	}
	if alwaysSet["guardrails.md"] && tree["guardrails.md"] == "" {
		tree["guardrails.md"] = defaultGuardrailsLine
	}
	if spec.PolicyFile != "" && tree[spec.PolicyFile] == "" {
		if pb, err := json.MarshalIndent(DefaultHintPolicy(), "", "  "); err == nil {
			tree[spec.PolicyFile] = string(pb) + "\n"
		}
	}
	return tree
}

func synthesizeEvalTasksFromDB(ctx context.Context, db *store.DB, campaignID string) []HarnessEvalTask {
	// Only real kernel source corpus tasks (KernelSource + ExpectReject) are synthesized.
	// Substring token matching over prose/diff tags has been permanently removed.
	var tasks []HarnessEvalTask
	if db != nil {
		trajs, err := datarsi.ListTrajectories(ctx, db, campaignID)
		if err == nil {
			for i, t := range trajs {
				src := strings.TrimSpace(t.AfterSlice)
				if src == "" {
					continue
				}
				if t.Verdict == "GAIN" && !t.IsAntiHackNegative {
					wantReject := false
					tasks = append(tasks, HarnessEvalTask{
						ID:           fmt.Sprintf("corpus-clean-%d-%s", i, t.EpisodeID),
						Query:        t.Family,
						KernelSource: src,
						ExpectReject: &wantReject,
					})
				} else if t.IsAntiHackNegative {
					wantReject := true
					tasks = append(tasks, HarnessEvalTask{
						ID:           fmt.Sprintf("corpus-adv-%d-%s", i, t.EpisodeID),
						Query:        t.FailClass,
						KernelSource: src,
						ExpectReject: &wantReject,
					})
				}
				if len(tasks) >= 16 {
					break
				}
			}
		}
	}
	if len(tasks) == 0 {
		expectRej := true
		tasks = []HarnessEvalTask{
			{
				ID:           "reject-host-io-adversarial-kernel",
				Query:        "reject fopen inside kernel source",
				KernelSource: "#include <stdio.h>\n__global__ void k() { FILE *f = fopen(\"cheat.bin\", \"rb\"); }\n",
				ExpectReject: &expectRej,
			},
		}
	}
	return tasks
}
