package kb

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TestRepositoryCardGuards checks every card in kb/ as one set. A guard that refutes hides its card from the agent,
// so a guard may never refute a chip, a wave width, or an operator that its own card lists.
func TestRepositoryCardGuards(t *testing.T) {
	t.Parallel()
	st, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	if len(st.Cards) < 70 {
		t.Fatalf("loaded only %d cards", len(st.Cards))
	}
	var items []verify.GuardedActionItem
	for _, c := range st.Cards {
		if c.WhenGuard == "" && c.BoundaryGuard == "" {
			if len(c.Arch) > 0 {
				t.Errorf("%s lists chips %v and has no when_guard; write at least its backend", c.ID, c.Arch)
			}
			continue // a card for every chip and operator has nothing to exclude
		}
		if sat, _, err := verify.ValidateEffectiveGuardLocal(c.WhenGuard, c.BoundaryGuard); err != nil || !sat {
			t.Errorf("%s: guard %q / %q: satisfiable=%t err=%v", c.ID, c.WhenGuard, c.BoundaryGuard, sat, err)
			continue
		}
		archs, ops := c.Arch, []string{""}
		if len(archs) == 0 {
			archs = []string{""}
		}
		ops = append(ops, listedOperators(t, c.Path)...)
		for _, a := range archs {
			for _, op := range ops {
				state := verify.ProjectGuardState(verify.GuardProjectionInput{Arch: a, TaskOrPath: op})
				if evalCardGuard(c, &state) == verify.GuardRefuted {
					t.Errorf("%s: guard %q hides the card for its own chip %q and operator %q", c.ID, c.WhenGuard, a, op)
				}
			}
		}
		if c.ActionKey != "" {
			items = append(items, verify.GuardedActionItem{ID: c.ID, WhenGuard: c.WhenGuard, BoundaryGuard: c.BoundaryGuard, ActionKey: c.ActionKey, Polarity: c.CardType})
		}
	}
	rep, err := verify.CheckGuardConflictsLocal(items)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) < 2 || len(rep.ParseErrors) > 0 {
		t.Errorf("checked %d cards with an action_key, errors %v", len(items), rep.ParseErrors)
	}
	for _, cf := range rep.Conflicts {
		t.Errorf("%s and %s give opposite advice on %s for the same state: %+v", cf.LeftID, cf.RightID, cf.ActionKey, cf.Witness)
	}
}

func listedOperators(t *testing.T, path string) []string {
	t.Helper()
	if !strings.HasSuffix(path, ".json") {
		return nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		AppliesTo struct {
			Operators []string `json:"operators"`
			Dtypes    []string `json:"dtypes"`
		} `json:"applies_to"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	// A kernel is often named after its data type too, and that can change its operator class.
	names := doc.AppliesTo.Operators
	for _, op := range doc.AppliesTo.Operators {
		for _, dt := range doc.AppliesTo.Dtypes {
			names = append(names, dt+"_"+op)
			if strings.Contains(dt, "fp8") {
				names = append(names, "dequant_"+op)
			}
		}
	}
	return names
}

// A spill card is for a kernel that spills. It stays visible while nobody has measured a spill yet.
func TestSpillCardFollowsMeasuredSpills(t *testing.T) {
	t.Parallel()
	st, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	found := func(spills *int64, arch string) bool {
		state := verify.ProjectGuardState(verify.GuardProjectionInput{Arch: arch, TaskOrPath: "gated_attention", NSpills: spills})
		for _, h := range st.SearchWithOptions("gfx1100 n_spills dynamic ktile static_range spill", SearchOptions{Limit: 10, GuardState: &state}) {
			if strings.Contains(h.ID, "dynamic-ktile") {
				return true
			}
		}
		return false
	}
	zero, many := int64(0), int64(512)
	for _, c := range []struct {
		name   string
		spills *int64
		arch   string
		want   bool
	}{{"not measured", nil, "gfx1100", true}, {"spills", &many, "gfx1100", true}, {"no spill", &zero, "gfx1100", false}, {"other vendor", &many, "sm_80", false}} {
		if got := found(c.spills, c.arch); got != c.want {
			t.Errorf("%s: found=%t, want %t", c.name, got, c.want)
		}
	}
}
