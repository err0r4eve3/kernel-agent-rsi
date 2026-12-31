package verify

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// The parity test shows that the Go and Rust solvers agree. This test shows that they are right: it compares both
// with truth values that come from evaluating the formula itself on every state that matters.
//
// The enumeration is complete. The truth of an integer atom changes only next to a constant that the formula names,
// so the constants, their neighbours, and the two ends of the domain stand for all integers. An open symbolic
// variable needs the values that the formula names and one value that it does not name.

type truthState struct {
	ints map[string]int64
	strs map[string]string
}

type truthFormula struct {
	text  string
	holds func(truthState) bool
	ints  map[string][]int64
}

const truthFreshSym = "gfx_not_named"

var (
	truthIntVars = []string{"n_spills", "const.a"}
	truthSymVars = map[string][]string{
		"backend":       guardClosedDomains["backend"],
		"stride_regime": guardClosedDomains["stride_regime"],
		"arch":          {"gfx1100", "sm_80", truthFreshSym},
	}
	truthSymNames = []string{"backend", "stride_regime", "arch"}
)

func truthAtom(rng *rand.Rand) truthFormula {
	if rng.IntN(5) < 3 {
		name := truthIntVars[rng.IntN(len(truthIntVars))]
		lo := int64(-2)
		if name == "n_spills" {
			lo = 0
		}
		pick := func() int64 { return lo + rng.Int64N(4-lo) }
		if rng.IntN(3) == 0 {
			set, neg, op := []int64{pick(), pick()}, rng.IntN(2) == 0, "in"
			if neg {
				op = "not in"
			}
			return truthFormula{
				text:  fmt.Sprintf("%s %s [%d, %d]", name, op, set[0], set[1]),
				holds: func(s truthState) bool { return slices.Contains(set, s.ints[name]) != neg },
				ints:  map[string][]int64{name: set},
			}
		}
		c := pick()
		ops := []string{"==", "!=", "<", "<=", ">", ">="}
		cmps := []func(int64) bool{
			func(x int64) bool { return x == c }, func(x int64) bool { return x != c },
			func(x int64) bool { return x < c }, func(x int64) bool { return x <= c },
			func(x int64) bool { return x > c }, func(x int64) bool { return x >= c },
		}
		k := rng.IntN(len(ops))
		return truthFormula{
			text:  fmt.Sprintf("%s %s %d", name, ops[k], c),
			holds: func(s truthState) bool { return cmps[k](s.ints[name]) },
			ints:  map[string][]int64{name: {c}},
		}
	}
	name := truthSymNames[rng.IntN(len(truthSymNames))]
	var set []string
	for _, v := range truthSymVars[name] {
		if v != truthFreshSym && rng.IntN(2) == 0 {
			set = append(set, v)
		}
	}
	if len(set) == 0 {
		set = truthSymVars[name][:1]
	}
	neg, op := rng.IntN(2) == 0, "in"
	if neg {
		op = "not in"
	}
	return truthFormula{
		text:  fmt.Sprintf("%s %s ['%s']", name, op, strings.Join(set, "', '")),
		holds: func(s truthState) bool { return slices.Contains(set, s.strs[name]) != neg },
	}
}

func truthTree(rng *rand.Rand, depth int) truthFormula {
	if depth == 0 || rng.IntN(4) == 0 {
		return truthAtom(rng)
	}
	l := truthTree(rng, depth-1)
	kind := rng.IntN(3)
	if kind == 0 {
		return truthFormula{"!(" + l.text + ")", func(s truthState) bool { return !l.holds(s) }, l.ints}
	}
	r := truthTree(rng, depth-1)
	ints := map[string][]int64{}
	for _, m := range []map[string][]int64{l.ints, r.ints} {
		for k, v := range m {
			ints[k] = append(ints[k], v...)
		}
	}
	if kind == 1 {
		return truthFormula{"(" + l.text + ") && (" + r.text + ")", func(s truthState) bool { return l.holds(s) && r.holds(s) }, ints}
	}
	return truthFormula{"(" + l.text + ") || (" + r.text + ")", func(s truthState) bool { return l.holds(s) || r.holds(s) }, ints}
}

// eachTruthState visits every completion of the known state until visit returns false.
func eachTruthState(known GuardState, visit func(truthState) bool, fs ...truthFormula) {
	s := truthState{map[string]int64{}, map[string]string{}}
	var syms func(i int) bool
	syms = func(i int) bool {
		if i == len(truthSymNames) {
			return visit(s)
		}
		name := truthSymNames[i]
		vals := truthSymVars[name]
		if v, ok := known.Strs[name]; ok {
			vals = []string{v}
		}
		for _, v := range vals {
			if s.strs[name] = v; !syms(i + 1) {
				return false
			}
		}
		return true
	}
	var ints func(i int) bool
	ints = func(i int) bool {
		if i == len(truthIntVars) {
			return syms(0)
		}
		name := truthIntVars[i]
		lo, hi := guardIntBounds(name)
		pts := []int64{lo, hi}
		for _, f := range fs {
			for _, c := range f.ints[name] {
				pts = append(pts, c-1, c, c+1)
			}
		}
		if v, ok := known.Ints[name]; ok {
			pts = []int64{v}
		}
		slices.Sort(pts)
		for _, v := range slices.Compact(pts) {
			if v < lo || v > hi {
				continue
			}
			if s.ints[name] = v; !ints(i + 1) {
				return false
			}
		}
		return true
	}
	ints(0)
}

func TestGuardSolversMatchExhaustiveTruth(t *testing.T) {
	t.Parallel()
	const total, shards = 20_000, 4
	for shard := range shards {
		t.Run(fmt.Sprint(shard), func(t *testing.T) {
			t.Parallel()
			c, err := NewClient("")
			if err != nil {
				t.Fatalf("karsi-verify binary not available: %v", err)
			}
			defer c.Close()
			rng := rand.New(rand.NewPCG(20261231, uint64(shard)))
			seen := map[string]int{}
			for range total / shards {
				when := truthTree(rng, 3)
				bound := truthFormula{holds: func(truthState) bool { return false }}
				if rng.IntN(2) == 0 {
					bound = truthTree(rng, 1)
				}
				eff := func(s truthState) bool { return when.holds(s) && !bound.holds(s) }
				req := GuardEvalRequest{WhenGuard: when.text, BoundaryGuard: bound.text}
				for _, n := range truthIntVars {
					if rng.IntN(5) < 2 {
						if req.State.Ints == nil {
							req.State.Ints = map[string]int64{}
						}
						req.State.Ints[n] = rng.Int64N(4)
					}
				}
				for _, n := range truthSymNames {
					if rng.IntN(5) < 2 {
						if req.State.Strs == nil {
							req.State.Strs = map[string]string{}
						}
						req.State.Strs[n] = truthSymVars[n][rng.IntN(len(truthSymVars[n]))]
					}
				}

				satisfiable, whenAlways, some, all := false, true, false, true
				eachTruthState(GuardState{}, func(s truthState) bool {
					satisfiable = satisfiable || eff(s)
					whenAlways = whenAlways && when.holds(s)
					return !satisfiable || whenAlways
				}, when, bound)
				eachTruthState(req.State, func(s truthState) bool {
					if eff(s) {
						some = true
					} else {
						all = false
					}
					return !some || all
				}, when, bound)
				want := GuardConsistent
				switch {
				case !some:
					want = GuardRefuted
				case all && !whenAlways: // a guard that always holds says nothing, so it is never "entailed"
					want = GuardEntailed
				}
				seen[want]++

				local, errGo := EvalGuardLocal(req)
				remote, errRS := c.EvalGuard(req)
				for _, got := range []struct {
					solver string
					res    GuardEvalResult
					err    error
				}{{"go", local, errGo}, {"rust", remote, errRS}} {
					if got.err != nil || got.res.Disposition != want || got.res.Vacuous != !satisfiable {
						t.Fatalf("%s: %+v: got %+v err=%v, want %s vacuous=%t", got.solver, req, got.res, got.err, want, !satisfiable)
					}
				}
				if sat, w, err := ValidateEffectiveGuardLocal(when.text, bound.text); err != nil || sat != satisfiable {
					t.Fatalf("satisfiable(%s; %s) = %t err=%v, want %t", when.text, bound.text, sat, err, satisfiable)
				} else if sat {
					// The witness leaves out the variables that do not matter, so every completion must satisfy the guard.
					eachTruthState(*w, func(s truthState) bool {
						if !eff(s) {
							t.Fatalf("witness %+v of (%s; %s) does not satisfy it at %+v", *w, when.text, bound.text, s)
						}
						return true
					}, when, bound)
				}

				// Two opposite cards conflict exactly when one state satisfies both.
				other := truthTree(rng, 2)
				overlap := false
				eachTruthState(GuardState{}, func(s truthState) bool {
					overlap = eff(s) && other.holds(s)
					return !overlap
				}, when, bound, other)
				items := []GuardedActionItem{
					{ID: "a", WhenGuard: when.text, BoundaryGuard: bound.text, ActionKey: "k", Polarity: "positive"},
					{ID: "b", WhenGuard: other.text, ActionKey: "k", Polarity: "negative"},
				}
				repGo, errGo := CheckGuardConflictsLocal(items)
				repRS, errRS := c.CheckGuardConflicts(items)
				for _, got := range []struct {
					solver string
					rep    GuardConflictReport
					err    error
				}{{"go", repGo, errGo}, {"rust", repRS, errRS}} {
					if got.err != nil || len(got.rep.ParseErrors) > 0 || (len(got.rep.Conflicts) > 0) != overlap {
						t.Fatalf("%s: conflict of %+v: got %+v err=%v, want overlap=%t", got.solver, items, got.rep, got.err, overlap)
					}
					if overlap {
						eachTruthState(got.rep.Conflicts[0].Witness, func(s truthState) bool {
							if !eff(s) || !other.holds(s) {
								t.Fatalf("%s: conflict witness %+v is wrong for %+v", got.solver, got.rep.Conflicts[0].Witness, items)
							}
							return true
						}, when, bound, other)
					}
				}
			}
			for _, d := range []string{GuardRefuted, GuardConsistent, GuardEntailed} {
				if seen[d] < 100 {
					t.Fatalf("only %d %s samples; the generator no longer covers this result", seen[d], d)
				}
			}
		})
	}
}
