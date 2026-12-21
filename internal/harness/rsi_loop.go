package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// HarnessEvalTask defines one evaluation task for the $HOME-isolated 3-arm harness gate.
type HarnessEvalTask struct {
	ID              string   `json:"id"`
	Query           string   `json:"query"`
	RequiredTokens  []string `json:"required_tokens,omitempty"`
	ForbiddenTokens []string `json:"forbidden_tokens,omitempty"`
}

// HarnessArmOutcome records one arm's per-task scores across the evaluation suite.
type HarnessArmOutcome struct {
	Label      string          `json:"label"`
	CaseScores map[int]float64 `json:"case_scores"`
	Passed     int             `json:"passed"`
}

// HarnessRSIConfig configures one end-to-end Harness RSI evolution cycle.
type HarnessRSIConfig struct {
	VersionID            string
	ParentVersionID      string
	CampaignID           string
	StateDir             string
	LiveDir              string // optional live harness directory to update on approval
	Spec                 SurfaceSpec
	BaseTree             Tree
	ExtraCandidates      map[string]Tree // optional caller-supplied candidates (e.g. from LLM)
	Tasks                []HarnessEvalTask
	RequireNoHarnessFail bool
	EvaluateArm          func(ctx context.Context, label, sandboxDir string, tree Tree, tasks []HarnessEvalTask) (map[int]float64, error)
}

// HarnessRSIGateReceipt persists the full 3-arm + GEPA Pareto decision trail.
type HarnessRSIGateReceipt struct {
	Schema              string                       `json:"schema"`
	VersionID           string                       `json:"version_id"`
	Timestamp           string                       `json:"timestamp"`
	SandboxDir          string                       `json:"sandbox_dir"`
	OutsideHome         bool                         `json:"outside_home"`
	Approved            bool                         `json:"approved"`
	AdoptedLabel        string                       `json:"adopted_label"`
	AdoptedAnonID       string                       `json:"adopted_anon_id,omitempty"`
	SurfaceHash         string                       `json:"surface_hash"`
	ParetoWinners       []string                     `json:"pareto_winners,omitempty"`
	InvalidTasksNoHarm  []string                     `json:"invalid_tasks_no_harness,omitempty"`
	Regressions         int                          `json:"regressions"`
	Arms                map[string]HarnessArmOutcome `json:"arms"`
	Diff                map[string][]string          `json:"diff,omitempty"`
	Reasons             []string                     `json:"reasons,omitempty"`
	IDMap               map[string]string            `json:"id_map,omitempty"`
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
		all.WriteString(k)
		all.WriteByte('\n')
		all.WriteString(tree[k])
		all.WriteByte('\n')
	}
	hay := strings.ToLower(all.String())
	scores := make(map[int]float64, len(tasks))
	for i, tk := range tasks {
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
	if cfg.Spec.Name == "" {
		cfg.Spec = DefaultKernelSurfaceSpec()
	}
	if cfg.VersionID == "" {
		cfg.VersionID = fmt.Sprintf("hv-%d", time.Now().UTC().UnixNano())
	}
	base := cfg.BaseTree.Clone()
	if base == nil {
		base = Tree{}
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
	evalArm := func(label string, tree Tree) (HarnessArmOutcome, error) {
		armDir := filepath.Join(sandbox, label)
		if err := materializeTree(armDir, tree); err != nil {
			return HarnessArmOutcome{}, err
		}
		var scores map[int]float64
		if cfg.EvaluateArm != nil {
			scores, err = cfg.EvaluateArm(ctx, label, armDir, tree.Clone(), cfg.Tasks)
			if err != nil {
				return HarnessArmOutcome{}, err
			}
		} else {
			scores = defaultEvaluateArm(tree, cfg.Tasks)
		}
		passed := 0
		for _, v := range scores {
			if v >= 1.0 {
				passed++
			}
		}
		return HarnessArmOutcome{Label: label, CaseScores: scores, Passed: passed}, nil
	}

	noHarm, err := evalArm("no_harness", Tree{})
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
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("task(s) trivially passed under no_harness: %v", rec.InvalidTasksNoHarm))
			return rec, nil
		}
	}

	labels := make([]string, 0, len(candidates))
	for l := range candidates {
		labels = append(labels, l)
	}
	sort.Strings(labels)

	var paretoInput []CaseScoreCandidate
	for _, lbl := range labels {
		out, err := evalArm(lbl, candidates[lbl])
		if err != nil {
			return rec, err
		}
		rec.Arms[lbl] = out
		paretoInput = append(paretoInput, CaseScoreCandidate{
			ID:         lbl,
			CaseScores: out.CaseScores,
			Tree:       candidates[lbl],
		})
	}

	// Filter non-regressing candidates against baseline and run GEPA Pareto selection.
	baseOutcome := rec.Arms["baseline"]
	paretoWinners := SelectParetoCandidates(paretoInput)
	var eligible []CaseScoreCandidate
	for _, pw := range paretoWinners {
		rec.ParetoWinners = append(rec.ParetoWinners, pw.ID)
		if pw.ID == "baseline" {
			continue
		}
		reg := false
		improved := false
		for i := range cfg.Tasks {
			bs := baseOutcome.CaseScores[i]
			cs := pw.CaseScores[i]
			if bs >= 1.0 && cs < 1.0 {
				reg = true
			}
			if cs > bs {
				improved = true
			}
		}
		if reg {
			rec.Regressions++
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("candidate %s regressed on baseline-passing task", pw.ID))
			continue
		}
		if improved {
			eligible = append(eligible, pw)
		}
	}

	if len(eligible) == 0 {
		rec.Approved = false
		if len(rec.Reasons) == 0 {
			rec.Reasons = append(rec.Reasons, "no candidate strictly improved over baseline without regression")
		}
		return rec, nil
	}

	// Deterministic blinded selection across eligible Pareto winners (including baseline ID map).
	blindLabels := []string{"baseline"}
	for _, e := range eligible {
		blindLabels = append(blindLabels, e.ID)
	}
	idMap := AssignAnonIDs(blindLabels, cfg.CampaignID+"|"+cfg.VersionID)
	rec.IDMap = idMap
	best := eligible[0]
	for _, e := range eligible[1:] {
		if rec.Arms[e.ID].Passed > rec.Arms[best.ID].Passed {
			best = e
		}
	}
	for anonID, lbl := range idMap {
		if lbl == best.ID {
			rec.AdoptedAnonID = anonID
			break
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
			Summary:          fmt.Sprintf("passed %d/%d tasks (baseline %d/%d)", rec.Arms[best.ID].Passed, len(cfg.Tasks), baseOutcome.Passed, len(cfg.Tasks)),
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
