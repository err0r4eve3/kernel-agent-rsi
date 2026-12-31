package verify

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

func guardToNNF(e *guardExpr, neg bool) *guardExpr {
	switch e.kind {
	case gExprBool:
		b := e.boolVal
		if neg {
			b = !b
		}
		return &guardExpr{kind: gExprBool, boolVal: b}
	case gExprAtom:
		if neg {
			return &guardExpr{kind: gExprAtom, atom: e.atom.negate()}
		}
		return &guardExpr{kind: gExprAtom, atom: e.atom}
	case gExprNot:
		return guardToNNF(e.left, !neg)
	case gExprAnd:
		if neg {
			return &guardExpr{kind: gExprOr, left: guardToNNF(e.left, true), right: guardToNNF(e.right, true)}
		}
		return &guardExpr{kind: gExprAnd, left: guardToNNF(e.left, false), right: guardToNNF(e.right, false)}
	default:
		if neg {
			return &guardExpr{kind: gExprAnd, left: guardToNNF(e.left, true), right: guardToNNF(e.right, true)}
		}
		return &guardExpr{kind: gExprOr, left: guardToNNF(e.left, false), right: guardToNNF(e.right, false)}
	}
}

type guardCube struct {
	atoms []guardAtom
}

type guardIntDomain struct {
	lo         int64
	hi         int64
	hasAllowed bool
	allowed    []int64
	excluded   map[int64]bool
}

type guardSymDomain struct {
	hasAllowed bool
	allowed    []string
	excluded   map[string]bool
}

func solveGuardCube(cube guardCube) (*GuardState, bool) {
	ints := make(map[string]*guardIntDomain)
	syms := make(map[string]*guardSymDomain)

	for _, a := range cube.atoms {
		switch a.kind {
		case gAtomIntCmp:
			dom := ints[a.varName]
			if dom == nil {
				lo0, hi0 := guardIntBounds(a.varName)
				dom = &guardIntDomain{lo: lo0, hi: hi0, excluded: make(map[int64]bool)}
				ints[a.varName] = dom
			}
			switch a.intOp {
			case gTokEq:
				dom.lo = max(dom.lo, a.intVal)
				dom.hi = min(dom.hi, a.intVal)
			case gTokNe:
				dom.excluded[a.intVal] = true
			case gTokGe:
				dom.lo = max(dom.lo, a.intVal)
			case gTokGt:
				if a.intVal == math.MaxInt64 {
					return nil, false
				}
				dom.lo = max(dom.lo, a.intVal+1)
			case gTokLe:
				dom.hi = min(dom.hi, a.intVal)
			case gTokLt:
				if a.intVal == math.MinInt64 {
					return nil, false
				}
				dom.hi = min(dom.hi, a.intVal-1)
			}
			if dom.lo > dom.hi {
				return nil, false
			}
		case gAtomIntIn:
			dom := ints[a.varName]
			if dom == nil {
				lo0, hi0 := guardIntBounds(a.varName)
				dom = &guardIntDomain{lo: lo0, hi: hi0, excluded: make(map[int64]bool)}
				ints[a.varName] = dom
			}
			if a.negated {
				for _, v := range a.intSet {
					dom.excluded[v] = true
				}
			} else if !dom.hasAllowed {
				dom.hasAllowed = true
				dom.allowed = slices.Clone(a.intSet)
			} else {
				var inter []int64
				for _, x := range dom.allowed {
					if slices.Contains(a.intSet, x) {
						inter = append(inter, x)
					}
				}
				if len(inter) == 0 {
					return nil, false
				}
				dom.allowed = inter
			}
		case gAtomSymIn:
			dom := syms[a.varName]
			if dom == nil {
				dom = &guardSymDomain{excluded: make(map[string]bool)}
				if univ, closed := guardClosedDomains[a.varName]; closed {
					dom.hasAllowed = true
					dom.allowed = slices.Clone(univ)
				}
				syms[a.varName] = dom
			}
			if a.negated {
				for _, v := range a.symSet {
					dom.excluded[v] = true
				}
			} else if !dom.hasAllowed {
				dom.hasAllowed = true
				dom.allowed = slices.Clone(a.symSet)
			} else {
				var inter []string
				for _, x := range dom.allowed {
					if slices.Contains(a.symSet, x) {
						inter = append(inter, x)
					}
				}
				if len(inter) == 0 {
					return nil, false
				}
				dom.allowed = inter
			}
		}
	}

	witness := GuardState{}
	if len(ints) > 0 {
		witness.Ints = make(map[string]int64, len(ints))
	}
	if len(syms) > 0 {
		witness.Strs = make(map[string]string, len(syms))
	}
	for varName, dom := range ints {
		if dom.hasAllowed {
			found := false
			for _, v := range dom.allowed {
				if v >= dom.lo && v <= dom.hi && !dom.excluded[v] {
					witness.Ints[varName] = v
					found = true
					break
				}
			}
			if !found {
				return nil, false
			}
		} else {
			found := false
			for cur := dom.lo; cur <= dom.hi; cur++ {
				if !dom.excluded[cur] {
					witness.Ints[varName] = cur
					found = true
					break
				}
				if cur == math.MaxInt64 {
					break
				}
			}
			if !found {
				return nil, false
			}
		}
	}
	for varName, dom := range syms {
		if dom.hasAllowed {
			found := false
			for _, v := range dom.allowed {
				if !dom.excluded[v] {
					witness.Strs[varName] = v
					found = true
					break
				}
			}
			if !found {
				return nil, false
			}
		} else {
			for idx := 0; ; idx++ {
				cand := fmt.Sprintf("v%d", idx)
				if !dom.excluded[cand] {
					witness.Strs[varName] = cand
					break
				}
			}
		}
	}
	return &witness, true
}

func guardNNFToDNF(e *guardExpr) ([]guardCube, error) {
	switch e.kind {
	case gExprBool:
		if e.boolVal {
			return []guardCube{{}}, nil
		}
		return nil, nil
	case gExprAtom:
		c := guardCube{atoms: []guardAtom{e.atom}}
		if _, ok := solveGuardCube(c); ok {
			return []guardCube{c}, nil
		}
		return nil, nil
	case gExprNot:
		return guardNNFToDNF(guardToNNF(e.left, true))
	case gExprOr:
		left, err := guardNNFToDNF(e.left)
		if err != nil {
			return nil, err
		}
		right, err := guardNNFToDNF(e.right)
		if err != nil {
			return nil, err
		}
		if len(left)+len(right) > guardMaxDNFCubes {
			return nil, fmt.Errorf("guard DNF expansion exceeds %d cubes", guardMaxDNFCubes)
		}
		return append(left, right...), nil
	default:
		left, err := guardNNFToDNF(e.left)
		if err != nil || len(left) == 0 {
			return nil, err
		}
		right, err := guardNNFToDNF(e.right)
		if err != nil || len(right) == 0 {
			return nil, err
		}
		var out []guardCube
		for _, cl := range left {
			for _, cr := range right {
				atoms := make([]guardAtom, 0, len(cl.atoms)+len(cr.atoms))
				atoms = append(atoms, cl.atoms...)
				atoms = append(atoms, cr.atoms...)
				merged := guardCube{atoms: atoms}
				if _, ok := solveGuardCube(merged); ok {
					if len(out) >= guardMaxDNFCubes {
						return nil, fmt.Errorf("guard DNF expansion exceeds %d cubes", guardMaxDNFCubes)
					}
					out = append(out, merged)
				}
			}
		}
		return out, nil
	}
}

func solveGuardDNF(cubes []guardCube, extra []guardAtom) (*GuardState, bool) {
	for _, c := range cubes {
		atoms := c.atoms
		if len(extra) > 0 {
			atoms = make([]guardAtom, 0, len(c.atoms)+len(extra))
			atoms = append(atoms, c.atoms...)
			atoms = append(atoms, extra...)
		}
		if w, ok := solveGuardCube(guardCube{atoms: atoms}); ok {
			return w, true
		}
	}
	return nil, false
}

func guardStateAtoms(state GuardState) ([]guardAtom, error) {
	var atoms []guardAtom
	for k, v := range state.Ints {
		varName := strings.ToLower(strings.TrimSpace(k))
		if varName == "" {
			continue
		}
		if !isGuardIntVar(varName) {
			return nil, fmt.Errorf("state provides integer for non-integer variable '%s'", varName)
		}
		atoms = append(atoms, guardAtom{kind: gAtomIntCmp, varName: varName, intOp: gTokEq, intVal: v})
	}
	for k, v := range state.Strs {
		varName := strings.ToLower(strings.TrimSpace(k))
		valTrim := strings.TrimSpace(v)
		if varName == "" || valTrim == "" {
			continue
		}
		if isGuardIntVar(varName) {
			return nil, fmt.Errorf("state provides string for integer variable '%s'", varName)
		}
		norm, err := validateGuardSymVal(varName, valTrim)
		if err != nil {
			return nil, err
		}
		atoms = append(atoms, guardAtom{kind: gAtomSymIn, varName: varName, symSet: []string{norm}})
	}
	return atoms, nil
}

func buildEffectiveGuardExpr(whenGuard, boundaryGuard string) (*guardExpr, *guardExpr, error) {
	whenExpr, err := parseGuardExpr(whenGuard, true)
	if err != nil {
		return nil, nil, err
	}
	bndExpr, err := parseGuardExpr(boundaryGuard, false)
	if err != nil {
		return nil, nil, err
	}
	eff := &guardExpr{kind: gExprAnd, left: whenExpr, right: &guardExpr{kind: gExprNot, left: bndExpr}}
	return whenExpr, eff, nil
}

// ValidateEffectiveGuardLocal parses when_guard && !boundary_guard and reports whether it is satisfiable.
func ValidateEffectiveGuardLocal(whenGuard, boundaryGuard string) (satisfiable bool, witness *GuardState, err error) {
	_, eff, err := buildEffectiveGuardExpr(whenGuard, boundaryGuard)
	if err != nil {
		return false, nil, err
	}
	dnf, err := guardNNFToDNF(guardToNNF(eff, false))
	if err != nil {
		return false, nil, err
	}
	w, ok := solveGuardDNF(dnf, nil)
	return ok, w, nil
}

// EvalGuardLocal evaluates effective_guard = when_guard && !boundary_guard in pure Go with zero subprocess overhead.
func EvalGuardLocal(req GuardEvalRequest) (GuardEvalResult, error) {
	whenExpr, eff, err := buildEffectiveGuardExpr(req.WhenGuard, req.BoundaryGuard)
	if err != nil {
		return GuardEvalResult{}, err
	}
	effDNF, err := guardNNFToDNF(guardToNNF(eff, false))
	if err != nil {
		return GuardEvalResult{}, err
	}
	if _, ok := solveGuardDNF(effDNF, nil); !ok {
		return GuardEvalResult{Disposition: GuardRefuted, Vacuous: true}, nil
	}
	stateAtoms, err := guardStateAtoms(req.State)
	if err != nil {
		return GuardEvalResult{}, err
	}
	satWitness, ok := solveGuardDNF(effDNF, stateAtoms)
	if !ok {
		return GuardEvalResult{Disposition: GuardRefuted}, nil
	}
	negWhenDNF, err := guardNNFToDNF(guardToNNF(whenExpr, true))
	if err != nil {
		return GuardEvalResult{}, err
	}
	if _, nonTrivial := solveGuardDNF(negWhenDNF, nil); nonTrivial {
		negEffDNF, err := guardNNFToDNF(guardToNNF(eff, true))
		if err != nil {
			return GuardEvalResult{}, err
		}
		if _, canFalsify := solveGuardDNF(negEffDNF, stateAtoms); !canFalsify {
			return GuardEvalResult{Disposition: GuardEntailed, Witness: satWitness}, nil
		}
	}
	return GuardEvalResult{Disposition: GuardConsistent, Witness: satWitness}, nil
}

func normalizeGuardPolarity(raw string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "positive", "pos", "+1", "recommend", "technique-card", "symptom-card":
		return "positive", true
	case "negative", "neg", "-1", "forbid", "anti-strategy":
		return "negative", true
	default:
		return "", false
	}
}

// CheckGuardConflictsLocal checks vacuity, syntax, and pairwise opposite-polarity guard intersections in pure Go.
func CheckGuardConflictsLocal(items []GuardedActionItem) (GuardConflictReport, error) {
	rep := GuardConflictReport{Passed: true}
	type compiledItem struct {
		id        string
		actionKey string
		polarity  string
		dnf       []guardCube
	}
	compiled := make([]compiledItem, 0, len(items))
	for _, item := range items {
		id := strings.TrimSpace(item.ID)
		_, eff, err := buildEffectiveGuardExpr(item.WhenGuard, item.BoundaryGuard)
		var dnf []guardCube
		if err == nil {
			dnf, err = guardNNFToDNF(guardToNNF(eff, false))
		}
		if err != nil {
			rep.Passed = false
			if rep.ParseErrors == nil {
				rep.ParseErrors = make(map[string]string)
			}
			rep.ParseErrors[id] = err.Error()
			continue
		}
		if _, ok := solveGuardDNF(dnf, nil); !ok {
			rep.Passed = false
			rep.VacuousIDs = append(rep.VacuousIDs, id)
		}
		pol := ""
		if strings.TrimSpace(item.Polarity) != "" {
			normPol, ok := normalizeGuardPolarity(item.Polarity)
			if !ok {
				rep.Passed = false
				if rep.ParseErrors == nil {
					rep.ParseErrors = make(map[string]string)
				}
				rep.ParseErrors[id] = fmt.Sprintf("invalid polarity '%s'", strings.TrimSpace(item.Polarity))
			} else {
				pol = normPol
			}
		}
		compiled = append(compiled, compiledItem{
			id:        id,
			actionKey: strings.ToLower(strings.TrimSpace(item.ActionKey)),
			polarity:  pol,
			dnf:       dnf,
		})
	}
	for i := range compiled {
		a := compiled[i]
		if a.actionKey == "" || a.polarity == "" || len(a.dnf) == 0 {
			continue
		}
		for j := i + 1; j < len(compiled); j++ {
			b := compiled[j]
			if b.actionKey != a.actionKey || b.polarity == "" || b.polarity == a.polarity {
				continue
			}
			var witness *GuardState
			for _, ca := range a.dnf {
				for _, cb := range b.dnf {
					atoms := make([]guardAtom, 0, len(ca.atoms)+len(cb.atoms))
					atoms = append(atoms, ca.atoms...)
					atoms = append(atoms, cb.atoms...)
					if w, ok := solveGuardCube(guardCube{atoms: atoms}); ok {
						witness = w
						break
					}
				}
				if witness != nil {
					break
				}
			}
			if witness != nil {
				rep.Passed = false
				rep.Conflicts = append(rep.Conflicts, GuardConflict{
					LeftID:    a.id,
					RightID:   b.id,
					ActionKey: a.actionKey,
					Witness:   *witness,
				})
			}
		}
	}
	return rep, nil
}
