package datarsi

import (
	"math"
	"strings"
)

// lineage links every step to the step that it changed. Credit moves only along these links, so that
// siblings, which cannot have helped each other, never share it.
type lineage struct {
	parent   []int // index of the parent step, -1 without one
	children [][]int
	order    []int // parents before their children
}

func isBaselineStep(t Trajectory) bool {
	return t.EpisodeID == "root" || strings.HasSuffix(t.EpisodeID, ":root")
}

// linkLineage finds the parent of every step. ChainID and TurnIndex must be set. A repair turn continues the
// turn before it in its chain, and so does a step that names no parent. When several steps share that turn,
// nothing says which one was continued, and the step gets no parent.
func linkLineage(trajs []Trajectory) lineage {
	l := lineage{parent: make([]int, len(trajs)), children: make([][]int, len(trajs))}
	byID := make(map[string]int, len(trajs))
	type turn struct {
		chain string
		idx   int
	}
	byTurn := make(map[turn][]int, len(trajs))
	turns := make(map[string][]int)
	for i, t := range trajs {
		byID[t.EpisodeID] = i
		k := turn{t.ChainID, t.TurnIndex}
		if len(byTurn[k]) == 0 {
			turns[t.ChainID] = append(turns[t.ChainID], t.TurnIndex)
		}
		byTurn[k] = append(byTurn[k], i)
	}
	previousTurn := func(t Trajectory) int {
		best := -1
		for _, idx := range turns[t.ChainID] {
			if idx < t.TurnIndex && idx > best {
				best = idx
			}
		}
		if at := byTurn[turn{t.ChainID, best}]; best >= 0 && len(at) == 1 {
			return at[0]
		}
		return -1
	}
	for i, t := range trajs {
		p := -1
		if m := turnSuffixRe.FindStringSubmatch(t.EpisodeID); len(m) == 3 && m[1] == t.ChainID {
			p = previousTurn(t)
		}
		if at, ok := byID[t.ParentID]; p < 0 && ok {
			p = at
		} else if p < 0 && (t.ParentID == "" || isSourceFilenameRef(t.ParentID)) {
			p = previousTurn(t)
		}
		if p == i || p >= 0 && isBaselineStep(trajs[p]) {
			p = -1
		}
		l.parent[i] = p
	}
	// Broken input can hold a cycle. Its steps have no order, so none of them keeps its parent.
	var inCycle []int
	for i := range trajs {
		for p, n := l.parent[i], 0; p >= 0 && n < len(trajs); p, n = l.parent[p], n+1 {
			if p == i {
				inCycle = append(inCycle, i)
				break
			}
		}
	}
	for _, i := range inCycle {
		l.parent[i] = -1
	}
	for i, p := range l.parent {
		if p >= 0 {
			l.children[p] = append(l.children[p], i)
		} else {
			l.order = append(l.order, i)
		}
	}
	for k := 0; k < len(l.order); k++ {
		l.order = append(l.order, l.children[l.order[k]]...)
	}
	return l
}

// setReturns computes the discounted return of every step, r + gamma*max(children), and marks the gains
// that repaired a failed ancestor. A step with several children is worth what its best child made of it.
// A masked step has no return of its own and passes its children's on undiscounted.
func (l lineage) setReturns(trajs []Trajectory, gamma float64) (recovered int) {
	below := make([]float64, len(trajs)) // what a step passes to its parent; -Inf when it has nothing to say
	for k := len(l.order) - 1; k >= 0; k-- {
		i := l.order[k]
		best := math.Inf(-1)
		for _, c := range l.children[i] {
			best = math.Max(best, below[c])
		}
		t := &trajs[i]
		if t.MaskSample {
			t.DiscountedSOLReturn, below[i] = 0, best
			continue
		}
		below[i] = immediateReward(t.Verdict, t.SOLDelta, t.SpeedupPct)
		if !math.IsInf(best, -1) {
			below[i] += gamma * best
		}
		t.DiscountedSOLReturn = below[i]
	}
	failed := make([]bool, len(trajs)) // the step or one of its ancestors did not compile
	for _, i := range l.order {
		before := l.parent[i] >= 0 && failed[l.parent[i]]
		v := strings.ToUpper(strings.TrimSpace(trajs[i].Verdict))
		failed[i] = before || v == "COMPILE_ERROR" || v == "REJECTED_T0" || v == "SANITIZER_ERROR"
		trajs[i].CompileRecovered = before && v == "GAIN"
		if trajs[i].CompileRecovered {
			recovered++
		}
	}
	return recovered
}
