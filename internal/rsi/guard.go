package rsi

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func inferDreamTaskWhenGuard(tasks []string) string {
	if len(tasks) == 0 {
		return ""
	}
	var classes []string
	for _, tk := range tasks {
		cls := verify.ClassifyOperatorClass(tk, "")
		if cls == "" || cls == "other" {
			return ""
		}
		if !slices.Contains(classes, cls) {
			classes = append(classes, cls)
		}
	}
	if len(classes) == 0 {
		return ""
	}
	sort.Strings(classes)
	if len(classes) == 1 {
		return fmt.Sprintf("op_class == '%s'", classes[0])
	}
	quoted := make([]string, len(classes))
	for i, c := range classes {
		quoted[i] = "'" + c + "'"
	}
	return "op_class in [" + strings.Join(quoted, ", ") + "]"
}

func writeDreamTaskFrontmatter(sb *strings.Builder, taskList []string) {
	if len(taskList) == 0 {
		return
	}
	sb.WriteString("derived_from: [" + strings.Join(taskList, ", ") + "]\n")
	if wg := inferDreamTaskWhenGuard(taskList); wg != "" {
		sb.WriteString("when_guard: \"" + wg + "\"\n")
	}
}

func parseNoteFrontmatterMap(note string) map[string]string {
	lines := strings.Split(strings.TrimSpace(note), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return nil
	}
	out := make(map[string]string)
	for _, l := range lines[1:] {
		t := strings.TrimSpace(l)
		if t == "---" {
			break
		}
		if k, v, ok := strings.Cut(t, ":"); ok {
			out[strings.ToLower(strings.TrimSpace(k))] = verify.UnquoteOuter(v)
		}
	}
	return out
}

func extractNoteGuardActionItem(name, raw string) (verify.GuardedActionItem, bool) {
	fm := parseNoteFrontmatterMap(raw)
	if len(fm) == 0 {
		return verify.GuardedActionItem{}, false
	}
	wg := fm["when_guard"]
	bg := fm["boundary_guard"]
	ak := fm["action_key"]
	pol := fm["polarity"]
	if wg == "" && bg == "" && ak == "" {
		return verify.GuardedActionItem{}, false
	}
	if pol == "" && ak != "" {
		if m := noteCountsRe.FindStringSubmatch(raw); m != nil {
			if m[1] != "0" && m[2] == "0" {
				pol = "positive"
			} else if m[2] != "0" && m[1] == "0" {
				pol = "negative"
			}
		}
	}
	return verify.GuardedActionItem{
		ID:            strings.TrimSuffix(name, ".md"),
		WhenGuard:     wg,
		BoundaryGuard: bg,
		ActionKey:     ak,
		Polarity:      pol,
	}, true
}

func checkCandidateNotesFormalGuardsAndReindex(
	live *memory.Store,
	candNotesDir string,
	rec *GateReceipt,
	baseStore, candStore, emptyStore *memory.Store,
) error {
	survEntries, serr := os.ReadDir(candNotesDir)
	if serr != nil {
		return fmt.Errorf("read surviving candidate notes: %w", serr)
	}
	var guardItems []verify.GuardedActionItem
	for _, se := range survEntries {
		if se.IsDir() || !strings.HasSuffix(se.Name(), ".md") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(candNotesDir, se.Name()))
		if err != nil {
			return err
		}
		if item, ok := extractNoteGuardActionItem(se.Name(), string(b)); ok {
			guardItems = append(guardItems, item)
		}
	}
	if len(guardItems) > 0 {
		crep, cerr := evalGuardConflictPool(live, guardItems)
		if cerr != nil {
			rec.Passed = false
			rec.Reasons = append(rec.Reasons, fmt.Sprintf("formal guard check failed: %v", cerr))
		} else if !crep.Passed {
			appendGuardConflictReasons(rec, crep)
		}
	}
	for _, item := range []struct {
		label string
		st    *memory.Store
	}{
		{"baseline", baseStore},
		{"candidate", candStore},
		{"no_memory", emptyStore},
	} {
		if err := item.st.Reindex(); err != nil {
			return fmt.Errorf("reindex %s sandbox: %w", item.label, err)
		}
	}
	return nil
}

func evalGuardConflictPool(live *memory.Store, guardItems []verify.GuardedActionItem) (verify.GuardConflictReport, error) {
	if live.Verifier == nil {
		return verify.CheckGuardConflictsLocal(guardItems)
	}
	crep, cerr := live.Verifier.CheckGuardConflicts(guardItems)
	if cerr == nil && len(crep.ParseErrors) == 0 {
		if evRes, eerr := live.Verifier.EvalGuard(verify.GuardEvalRequest{
			WhenGuard:     guardItems[0].WhenGuard,
			BoundaryGuard: guardItems[0].BoundaryGuard,
		}); eerr == nil && evRes.Vacuous && !slices.Contains(crep.VacuousIDs, guardItems[0].ID) {
			crep.Passed = false
			crep.VacuousIDs = append(crep.VacuousIDs, guardItems[0].ID)
		}
	}
	return crep, cerr
}

func appendGuardConflictReasons(rec *GateReceipt, crep verify.GuardConflictReport) {
	rec.Passed = false
	rec.GuardConflicts = crep.Conflicts
	for id, perr := range crep.ParseErrors {
		rec.Reasons = append(rec.Reasons, fmt.Sprintf("note %s invalid formal guard: %s", id, perr))
	}
	for _, vid := range crep.VacuousIDs {
		rec.Reasons = append(rec.Reasons, fmt.Sprintf("note %s has vacuous (unsatisfiable) guard", vid))
	}
	for _, cf := range crep.Conflicts {
		rec.Reasons = append(rec.Reasons, fmt.Sprintf("formal guard conflict between %s and %s on action_key=%s (witness ints=%v strs=%v)",
			cf.LeftID, cf.RightID, cf.ActionKey, cf.Witness.Ints, cf.Witness.Strs))
	}
}

func validateCandidateCardFormalGuard(card CandidateCard, existing []verify.GuardedActionItem) *TrackGateResult {
	if strings.TrimSpace(card.WhenGuard) != "" || strings.TrimSpace(card.BoundaryGuard) != "" {
		sat, _, gerr := verify.ValidateEffectiveGuardLocal(card.WhenGuard, card.BoundaryGuard)
		if gerr != nil {
			return &TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("invalid formal guard syntax: %v", gerr)}}
		}
		if !sat {
			return &TrackGateResult{Verdict: VerdictReject, Reasons: []string{"vacuous formal guard: when_guard && !boundary_guard is unsatisfiable"}}
		}
	}
	if strings.TrimSpace(card.ActionKey) == "" || len(existing) == 0 {
		return nil
	}
	candID := strings.TrimSpace(card.ID)
	if candID == "" {
		candID = "candidate"
	}
	pool := append(slices.Clone(existing), verify.GuardedActionItem{
		ID:            candID,
		WhenGuard:     card.WhenGuard,
		BoundaryGuard: card.BoundaryGuard,
		ActionKey:     card.ActionKey,
		Polarity:      card.Type,
	})
	crep, cerr := verify.CheckGuardConflictsLocal(pool)
	if cerr != nil {
		return &TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("guard conflict solver error: %v", cerr)}}
	}
	if crep.Passed {
		return nil
	}
	var reasons []string
	for _, cf := range crep.Conflicts {
		if cf.LeftID == candID || cf.RightID == candID {
			other := cf.LeftID
			if other == candID {
				other = cf.RightID
			}
			reasons = append(reasons, fmt.Sprintf("formal guard conflict with %s on action_key=%s (witness ints=%v strs=%v)", other, cf.ActionKey, cf.Witness.Ints, cf.Witness.Strs))
		}
	}
	if len(reasons) == 0 {
		return nil
	}
	return &TrackGateResult{Verdict: VerdictReject, Reasons: reasons}
}

func validateRubricFormalGuard(r BehavioralRubric) error {
	if strings.TrimSpace(r.WhenGuard) == "" && strings.TrimSpace(r.BoundaryGuard) == "" {
		return nil
	}
	sat, _, err := verify.ValidateEffectiveGuardLocal(r.WhenGuard, r.BoundaryGuard)
	if err != nil {
		return fmt.Errorf("invalid rubric guard: %w", err)
	}
	if !sat {
		return errors.New("rubric when_guard && !boundary_guard is vacuous (unsatisfiable)")
	}
	return nil
}

func admitRubricWithFormalGuard(r BehavioralRubric, state verify.GuardState, pool *[]verify.GuardedActionItem) bool {
	if ValidateBehavioralRubric(r) != nil {
		return false
	}
	if r.WhenGuard != "" || r.BoundaryGuard != "" {
		ev, err := verify.EvalGuardLocal(verify.GuardEvalRequest{
			WhenGuard:     r.WhenGuard,
			BoundaryGuard: r.BoundaryGuard,
			State:         state,
		})
		if err != nil || ev.Disposition == verify.GuardRefuted {
			return false
		}
	}
	candItem := verify.GuardedActionItem{
		ID:            r.ID,
		WhenGuard:     r.WhenGuard,
		BoundaryGuard: r.BoundaryGuard,
		ActionKey:     r.ActionKey,
		Polarity:      r.Polarity,
	}
	if r.ActionKey != "" && r.Polarity != "" {
		crep, err := verify.CheckGuardConflictsLocal(append(slices.Clone(*pool), candItem))
		if err != nil || !crep.Passed {
			return false
		}
	}
	*pool = append(*pool, candItem)
	return true
}
