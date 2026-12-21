package harness

import (
	"context"
	"crypto/sha1"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math/rand"
	"sort"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// AssignAnonIDs maps candidate labels to shuffled anonymous IDs (A..Z, AA..AZ)
// deterministically from seedKey (distilled from Harness2 core/selection.py).
func AssignAnonIDs(labels []string, seedKey string) map[string]string {
	ordered := append([]string(nil), labels...)
	sort.Strings(ordered)
	sum := sha1.Sum([]byte(seedKey))
	seed := int64(binary.BigEndian.Uint64(sum[:8]))
	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(len(ordered), func(i, j int) {
		ordered[i], ordered[j] = ordered[j], ordered[i]
	})
	out := make(map[string]string, len(ordered))
	for i, lbl := range ordered {
		out[anonLabel(i)] = lbl
	}
	return out
}

func anonLabel(index int) string {
	var chars []byte
	n := index + 1
	for n > 0 {
		n--
		chars = append([]byte{byte('A' + (n % 26))}, chars...)
		n /= 26
	}
	return string(chars)
}

// ProbeOutcome holds label-free behavioral evidence from probing a candidate harness.
type ProbeOutcome struct {
	Label        string `json:"label"`
	TrajectoryID string `json:"trajectory_id"`
	Summary      string `json:"summary"`
}

// SelectionChoice picks one anonymous candidate ID from the blinded pool (base included).
type SelectionChoice struct {
	AnonID string
	Why    string
}

// PPCConfig wires one Task-Level Propose–Probe–Compose step.
type PPCConfig struct {
	TaskID           string
	VersionID        string
	ParentVersionID  string
	Spec             SurfaceSpec
	BaseTree         Tree
	ProposeInvariant func(base Tree, priorErr string) (Tree, []string, error)
	ProposeDomain    func(base Tree, priorErr string) (Tree, []string, error)
	Probe            func(label string, tree Tree) (ProbeOutcome, error)
	Select           func(anonPool map[string]ProbeOutcome) (SelectionChoice, error)
	Compose          func(base, chosen Tree, probes map[string]ProbeOutcome) (Tree, []string, error)
}

// PPCResult captures the outcome of one Propose–Probe–Compose recursion step.
type PPCResult struct {
	ChosenLabel  string              `json:"chosen_label"`
	ChosenAnonID string              `json:"chosen_anon_id"`
	ChosenIsBase bool                `json:"chosen_is_base"`
	Adopted      bool                `json:"adopted"`
	Why          string              `json:"why"`
	SurfaceHash  string              `json:"surface_hash"`
	Diff         map[string][]string `json:"diff"`
	IDMap        map[string]string   `json:"id_map"`
	Errors       []string            `json:"errors,omitempty"`
	FinalTree    Tree                `json:"-"`
}

func proposeWithRetry(
	spec SurfaceSpec,
	base Tree,
	fn func(base Tree, priorErr string) (Tree, []string, error),
) (Tree, bool, []string) {
	if fn == nil {
		return base.Clone(), true, nil
	}
	var lastErr string
	for attempt := 0; attempt < 2; attempt++ {
		updates, removals, err := fn(base.Clone(), lastErr)
		if err != nil {
			lastErr = err.Error()
			continue
		}
		cand := ApplyDiff(base, updates, removals)
		AutoTrigger(spec, cand)
		errs := ValidateSurface(spec, cand)
		if len(errs) == 0 {
			return cand, false, nil
		}
		lastErr = fmt.Sprintf("%v", errs)
	}
	// Fallback cleanly to unmodified base after 1 retry.
	return base.Clone(), true, []string{lastErr}
}

// RunPPC executes a contrastive Propose–Probe–Compose step with an anonymized pool
// that always includes the unmodified base harness. Valid non-base winners are saved
// into SQLite harness_versions + experience_entries (FTS5 indexed).
func RunPPC(ctx context.Context, db *store.DB, cfg PPCConfig) (PPCResult, error) {
	res := PPCResult{FinalTree: cfg.BaseTree.Clone(), ChosenLabel: "base", ChosenIsBase: true}
	if cfg.Spec.Name == "" {
		cfg.Spec = DefaultKernelSurfaceSpec()
	}

	trees := map[string]Tree{"base": cfg.BaseTree.Clone()}
	invTree, _, invErrs := proposeWithRetry(cfg.Spec, cfg.BaseTree, cfg.ProposeInvariant)
	if len(invErrs) > 0 {
		res.Errors = append(res.Errors, invErrs...)
	}
	trees["invariant"] = invTree

	domTree, _, domErrs := proposeWithRetry(cfg.Spec, cfg.BaseTree, cfg.ProposeDomain)
	if len(domErrs) > 0 {
		res.Errors = append(res.Errors, domErrs...)
	}
	trees["domain"] = domTree

	// Probe all candidates without ground-truth grader labels.
	labels := []string{"base", "invariant", "domain"}
	probes := make(map[string]ProbeOutcome, len(labels))
	for _, lbl := range labels {
		if cfg.Probe != nil {
			po, err := cfg.Probe(lbl, trees[lbl].Clone())
			if err != nil {
				return res, fmt.Errorf("probe %s: %w", lbl, err)
			}
			po.Label = lbl
			probes[lbl] = po
		} else {
			probes[lbl] = ProbeOutcome{Label: lbl}
		}
	}

	// Build blinded pool with unmodified base included.
	idMap := AssignAnonIDs(labels, cfg.TaskID+"|"+cfg.VersionID)
	res.IDMap = idMap
	anonPool := make(map[string]ProbeOutcome, len(idMap))
	for anonID, lbl := range idMap {
		po := probes[lbl]
		po.Label = anonID
		po.Summary = WrapEvidenceBoundary(anonID, po.Summary)
		anonPool[anonID] = po
	}

	if cfg.Select == nil {
		res.SurfaceHash = SurfaceHash(cfg.BaseTree)
		return res, nil
	}
	choice, err := cfg.Select(anonPool)
	if err != nil {
		return res, err
	}
	chosenLabel, ok := idMap[choice.AnonID]
	if !ok {
		return res, fmt.Errorf("selector returned unknown anonymous id %q", choice.AnonID)
	}
	res.ChosenAnonID = choice.AnonID
	res.ChosenLabel = chosenLabel
	res.ChosenIsBase = chosenLabel == "base"
	res.Why = choice.Why

	finalTree := trees[chosenLabel].Clone()
	if !res.ChosenIsBase && cfg.Compose != nil {
		updates, removals, err := cfg.Compose(cfg.BaseTree.Clone(), finalTree.Clone(), probes)
		if err == nil {
			composed := ApplyDiff(finalTree, updates, removals)
			AutoTrigger(cfg.Spec, composed)
			if len(ValidateSurface(cfg.Spec, composed)) == 0 {
				finalTree = composed
			}
		}
	}

	diff := DiffTrees(cfg.BaseTree, finalTree)
	changed := len(diff["added"])+len(diff["modified"])+len(diff["removed"]) > 0
	res.FinalTree = finalTree
	res.Diff = diff
	res.SurfaceHash = SurfaceHash(finalTree)
	res.Adopted = !res.ChosenIsBase && changed

	if res.Adopted && db != nil {
		vid := cfg.VersionID
		if vid == "" {
			vid = "hv-" + res.SurfaceHash[:12]
		}
		diffJSON, _ := json.Marshal(diff)
		if err := db.SaveHarnessVersion(ctx, store.HarnessVersion{
			ID:          vid,
			ParentID:    cfg.ParentVersionID,
			SurfaceHash: res.SurfaceHash,
			DiffJSON:    string(diffJSON),
			Adopted:     true,
			Notes:       res.Why,
		}); err != nil {
			return res, err
		}
		trajIDs := make([]string, 0, len(probes))
		for _, po := range probes {
			if po.TrajectoryID != "" {
				trajIDs = append(trajIDs, po.TrajectoryID)
			}
		}
		sort.Strings(trajIDs)
		trajJSON, _ := json.Marshal(trajIDs)
		editsJSON, _ := json.Marshal(diff)
		if err := db.PutExperience(ctx, store.ExperienceEntry{
			ID:               "exp-" + vid,
			TaskID:           cfg.TaskID,
			HarnessVersionID: vid,
			Title:            fmt.Sprintf("Harness adopted on %s (%s)", cfg.TaskID, chosenLabel),
			Summary:          res.Why,
			Why:              res.Why,
			EditsJSON:        string(editsJSON),
			TrajectoryIDs:    string(trajJSON),
			Tags:             chosenLabel + " harness ppc " + cfg.TaskID,
		}); err != nil {
			return res, err
		}
	}
	return res, nil
}

// RecallExperience queries SQLite FTS5 experience entries for cross-task Harnessing-Level recursion.
func RecallExperience(ctx context.Context, db *store.DB, query string, limit int) ([]store.ExperienceEntry, error) {
	return db.SearchExperience(ctx, query, limit)
}
