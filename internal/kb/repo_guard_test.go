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
	unguarded := 0
	for _, c := range st.Cards {
		if c.WhenGuard == "" && c.BoundaryGuard == "" {
			if len(c.Arch) > 0 || unguardedCards[c.ID] == "" {
				t.Errorf("%s (chips %v) has no when_guard; write one, or state in unguardedCards why it fits every chip and operator class", c.ID, c.Arch)
			}
			unguarded++
			continue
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
	if unguarded != len(unguardedCards) {
		t.Errorf("%d cards have no guard, unguardedCards lists %d; remove the stale entries", unguarded, len(unguardedCards))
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

const (
	technique = "a technique that is not tied to one operator class"
	process   = "a rule for running or judging experiments"
	survey    = "describes operators of several classes"
)

// unguardedCards states why a card without a guard fits every chip and operator class.
var unguardedCards = map[string]string{
	"direct-fragment-and-branchless-guard":                    technique,
	"lds-residency-and-output-reuse":                          technique,
	"memory-coalescing-vec4":                                  technique,
	"register-pressure-occupancy":                             technique,
	"karsi::generic.triton.shape-router-binary-dedup":         technique,
	"shared-memory-swizzling":                                 technique,
	"software-pipelining-double-buffer":                       technique,
	"karsi::generic.native-cpp.triton-ceiling-escalation":     technique,
	"experiment-hygiene-and-stacking":                         process,
	"flash-mla-etap-and-anti-cheat":                           process,
	"mir-ceiling-and-proxy-calibration":                       process,
	"slow-llm-kernel-workflow":                                process,
	"karsi::generic.triton.dual-bf16-residual-mma":            survey,
	"karsi::generic.triton.fused-moe-norm":                    survey,
	"karsi::generic.triton.high-leverage-structural-laws":     survey,
	"karsi::generic.triton.mla-16head-mqa-shared-ckv-prefill": survey,
	"karsi::generic.triton.recurrent-column-slice-deltanet":   survey,
	"zoo-compressed-sparse-attention-v4":                      survey,
	"zoo-fused-rmsnorm-reduction":                             survey,
	"zoo-linear-attention-and-routing":                        survey,
	"zoo-sparse-attention-dsa":                                survey,
	"zoo-tiled-gemm-mma":                                      survey,
	"zoo-triton-fused-ops":                                    survey,
	"karsi::generic.triton.gdn-klast-decode-and-mtp-inreg":    "op_class has no value for gated delta net kernels named gdn",
}
