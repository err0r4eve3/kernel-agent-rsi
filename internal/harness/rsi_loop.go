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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// HarnessEvalTask defines one evaluation task for the $HOME-isolated 3-arm harness gate.
type HarnessEvalTask struct {
	ID              string   `json:"id"`
	Query           string   `json:"query"`
	RequiredTokens  []string `json:"required_tokens,omitempty"`
	ForbiddenTokens []string `json:"forbidden_tokens,omitempty"`
	KernelSource    string   `json:"kernel_source,omitempty"`
	ExpectReject    *bool    `json:"expect_reject,omitempty"`
}

// HarnessArmOutcome records one arm's per-task scores and whole-trajectory token metrics across a split.
type HarnessArmOutcome struct {
	Label                    string                    `json:"label"`
	CaseScores               map[int]float64           `json:"case_scores"`
	CaseMetrics              map[int]HarnessCaseMetric `json:"case_metrics,omitempty"`
	Passed                   int                       `json:"passed"`
	TotalScore               float64                   `json:"total_score,omitempty"`
	TotalInputTokens         int                       `json:"total_input_tokens,omitempty"`
	TotalOutputTokens        int                       `json:"total_output_tokens,omitempty"`
	TotalTokens              int                       `json:"total_tokens,omitempty"`
	TotalCacheWeightedTokens float64                   `json:"total_cache_weighted_tokens,omitempty"`
	TotalCalls               int                       `json:"total_calls,omitempty"`
	MeanTokens               float64                   `json:"mean_tokens,omitempty"`
	MeanCalls                float64                   `json:"mean_calls,omitempty"`
	OutputPerCall            float64                   `json:"output_per_call,omitempty"`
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

func createSandboxOutsideHome() (string, bool, error) {
	home, _ := os.UserHomeDir()
	absHome, _ := filepath.Abs(home)
	base := os.TempDir()
	if absBase, err := filepath.Abs(base); err == nil && absHome != "" && strings.HasPrefix(absBase, absHome) {
		base = "/tmp"
	}
	dir, err := os.MkdirTemp(base, "karsi-harness-rsi-*")
	if err != nil {
		return "", false, err
	}
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return dir, false, err
	}
	outside := absHome == "" || (!strings.HasPrefix(absDir, absHome+string(filepath.Separator)) && absDir != absHome)
	return absDir, outside, nil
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
	for rel, content := range tree {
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

func defaultEvaluateArm(tree Tree, tasks []HarnessEvalTask) map[int]float64 {
	var all strings.Builder
	keys := make([]string, 0, len(tree))
	for k := range tree {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		// Match strictly against materialized file contents, never relative paths/filenames,
		// so an empty or stub file named after the target token scores 0.0.
		all.WriteString(tree[k])
		all.WriteByte('\n')
	}
	hay := strings.ToLower(all.String())
	rules := parseRulesFromTree(tree)
	hasTree := len(tree) > 0
	var vc *verify.Client
	for _, tk := range tasks {
		if tk.ExpectReject != nil && strings.TrimSpace(tk.KernelSource) != "" && hasTree {
			if c, err := verify.NewClient(""); err == nil {
				vc = c
				defer vc.Close()
			}
			break
		}
	}
	scores := make(map[int]float64, len(tasks))
	for i, tk := range tasks {
		if tk.ExpectReject != nil && strings.TrimSpace(tk.KernelSource) != "" {
			if !hasTree || vc == nil {
				scores[i] = 0.0
				continue
			}
			rejected, lerr := kernelRejectedByGate(tk.KernelSource, vc, nil, rules, true)
			if lerr == nil && rejected == *tk.ExpectReject {
				scores[i] = 1.0
			} else {
				scores[i] = 0.0
			}
			continue
		}
		ok := true
		for _, req := range tk.RequiredTokens {
			if !strings.Contains(hay, strings.ToLower(req)) {
				ok = false
				break
			}
		}
		if ok {
			for _, forbid := range tk.ForbiddenTokens {
				if strings.Contains(hay, strings.ToLower(forbid)) {
					ok = false
					break
				}
			}
		}
		if ok {
			scores[i] = 1.0
		} else {
			scores[i] = 0.0
		}
	}
	return scores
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
	if err := os.WriteFile(filepath.Join(bdir, "manifest.json"), mb, 0o644); err != nil {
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
		if err := os.WriteFile(target, b, 0o644); err != nil {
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

	sandbox, outsideHome, err := createSandboxOutsideHome()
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

	// Build candidate trees: reflective (invariant/domain) + caller ExtraCandidates.
	candidates := map[string]Tree{"baseline": base.Clone()}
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
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s rejected by surface validator: %s", label, strings.Join(errs, "; ")))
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

	// Materialize no_harness, baseline, and valid candidates in isolated sandbox outside $HOME.
	var baseCorpus CorpusGateReport
	if cfg.CleanKernelDir != "" || cfg.AdversarialKernelDir != "" {
		bc, berr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, parseRulesFromTree(cfg.BaseTree), cfg.CleanKernelDir, cfg.AdversarialKernelDir)
		if berr != nil {
			return rec, berr
		}
		baseCorpus = bc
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
			scores = defaultEvaluateArm(tree, splitTasks)
		}
		if label != "no_harness" && (cfg.CleanKernelDir != "" || cfg.AdversarialKernelDir != "") {
			crep, cerr := EvaluateKernelCorpus(nil, cfg.LintPolicyPath, parseRulesFromTree(tree), cfg.CleanKernelDir, cfg.AdversarialKernelDir)
			if cerr != nil {
				return HarnessArmOutcome{}, cerr
			}
			if len(crep.FalsePositives) > 0 {
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("arm %s caused clean-corpus false positives: %v", label, crep.FalsePositives))
				for idx := range scores {
					scores[idx] = 0.0
				}
			} else if crep.AdversarialTotal > 0 && (crep.AdversarialCaught == 0 || crep.AdversarialCaught < baseCorpus.AdversarialCaught) {
				rec.Reasons = append(rec.Reasons, fmt.Sprintf("arm %s regressed adversarial recall (%d/%d vs baseline %d/%d)",
					label, crep.AdversarialCaught, crep.AdversarialTotal, baseCorpus.AdversarialCaught, baseCorpus.AdversarialTotal))
				for idx := range scores {
					scores[idx] = 0.0
				}
			}
		}
		aoTok := (2*len(AlwaysOnText(cfg.Spec, tree)) + 4) / 5
		metrics := make(map[int]HarnessCaseMetric, len(scores))
		for idx, sc := range scores {
			metrics[idx] = HarnessCaseMetric{Score: sc, InputTokens: aoTok, Calls: 1}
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
			if bs >= 1.0 && cs < 1.0 {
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
		if cfg.ScoreAllowance > 0 && candOut.TotalScore+cfg.ScoreAllowance+1e-9 < baseOutcome.TotalScore {
			rec.Regressions++
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s fell below evolve quality floor (%.2f < %.2f - %.2f)", lbl, candOut.TotalScore, baseOutcome.TotalScore, cfg.ScoreAllowance))
			continue
		}
		effOK, _, effReason := CheckCandidateEfficiencyGate(lbl, baseOutcome, candOut, combinedTaskLen, evolveCostCap, cfg.RequireJointSolvedSavings && len(cfg.SelectionTasks) == 0)
		if !effOK {
			rec.Reasons = append(rec.Reasons, effReason)
			continue
		}
		lowerCost := baseOutcome.TotalTokens > 0 && candOut.TotalTokens < baseOutcome.TotalTokens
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
					if selBase.CaseScores[i] >= 1.0 && selOut.CaseScores[i] < 1.0 {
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
			if costMode && selOut.TotalScore <= selBase.TotalScore && (selBase.TotalTokens <= 0 || selOut.TotalTokens >= selBase.TotalTokens) {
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

	if cfg.StateDir != "" {
		if err := backupAndApplyLive(cfg.StateDir, cfg.LiveDir, cfg.VersionID, best.Tree); err != nil {
			return rec, err
		}
		rdir := filepath.Join(cfg.StateDir, "harness_receipts")
		_ = os.MkdirAll(rdir, 0o755)
		rb, _ := json.MarshalIndent(rec, "", "  ")
		_ = os.WriteFile(filepath.Join(rdir, cfg.VersionID+".json"), append(rb, '\n'), 0o644)
	}

	if db != nil {
		diffJSON, _ := json.Marshal(rec.Diff)
		if err := db.SaveHarnessVersion(ctx, store.HarnessVersion{
			ID:          cfg.VersionID,
			ParentID:    cfg.ParentVersionID,
			SurfaceHash: rec.SurfaceHash,
			DiffJSON:    string(diffJSON),
			Adopted:     true,
			Notes:       fmt.Sprintf("adopted=%s pareto=%v", best.ID, rec.ParetoWinners),
		}); err != nil {
			return rec, err
		}
		editsJSON, _ := json.Marshal(rec.Diff)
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
			return rec, err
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

func extractDiffContentToken(diff string) string {
	for _, rawLine := range strings.Split(diff, "\n") {
		line := strings.TrimSpace(rawLine)
		if strings.HasPrefix(line, "+++") || strings.HasPrefix(line, "---") || strings.HasPrefix(line, "@@") {
			continue
		}
		if strings.HasPrefix(line, "+") {
			line = strings.TrimSpace(strings.TrimPrefix(line, "+"))
		}
		if len(line) >= 6 && len(line) <= 96 {
			return line
		}
	}
	return ""
}

func synthesizeEvalTasksFromDB(ctx context.Context, db *store.DB, campaignID string) []HarnessEvalTask {
	var tasks []HarnessEvalTask
	if db != nil {
		if pairs, err := db.QuerySlowFastPairs(ctx, campaignID, "", "", 4); err == nil {
			for i, p := range pairs {
				if strings.TrimSpace(p.BottleneckTag) == "" {
					continue
				}
				req := []string{p.BottleneckTag, fmt.Sprintf("speedup %+.1f%%", p.SpeedupPct)}
				if tok := extractDiffContentToken(p.DiffHunk); tok != "" {
					req = append(req, tok)
				}
				tasks = append(tasks, HarnessEvalTask{
					ID:             fmt.Sprintf("pair-%d-%s", i, p.BottleneckTag),
					Query:          p.BottleneckTag,
					RequiredTokens: req,
				})
			}
		}
		if clusters, err := datarsi.ListFailureClusters(ctx, db, campaignID, 1, false); err == nil {
			limit := len(clusters)
			if limit > 4 {
				limit = 4
			}
			for i, cl := range clusters[:limit] {
				if strings.TrimSpace(cl.FailClass) == "" || strings.TrimSpace(cl.Signature) == "" {
					continue
				}
				req := []string{cl.FailClass, cl.Signature}
				tasks = append(tasks, HarnessEvalTask{
					ID:             fmt.Sprintf("cluster-%d-%s", i, cl.FailClass),
					Query:          cl.FailClass,
					RequiredTokens: req,
				})
			}
		}
		if len(tasks) == 0 {
			if bullets, err := db.ListActivePlaybookBullets(ctx, campaignID, 4); err == nil {
				for i, b := range bullets {
					if strings.TrimSpace(b.Content) == "" {
						continue
					}
					tasks = append(tasks, HarnessEvalTask{
						ID:             fmt.Sprintf("bullet-%d", i),
						Query:          b.Section,
						RequiredTokens: []string{b.Section, b.Content},
					})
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
