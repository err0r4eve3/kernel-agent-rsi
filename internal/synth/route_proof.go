package synth

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// routeVar is the routed quantity (numel, a dimension, a remainder) as a variable of the guard language.
const routeVar = "const.route"

// routeBranch is one branch of a router: the condition under which the generated code takes it, and its target.
type routeBranch struct {
	guard  string
	target string
}

// firstMatch rewrites an if-chain into branches that say on their own when they run. An empty condition is the
// final else.
func firstMatch(domain string, conds, targets []string) []routeBranch {
	out := make([]routeBranch, 0, len(conds))
	var earlier []string
	for i, c := range conds {
		parts := []string{domain}
		if c != "" {
			parts = append(parts, c)
		}
		if len(earlier) > 0 {
			parts = append(parts, "!("+strings.Join(earlier, " || ")+")")
		}
		out = append(out, routeBranch{guard: strings.Join(parts, " && "), target: targets[i]})
		if c != "" {
			earlier = append(earlier, c)
		}
	}
	return out
}

func routeWitness(w *verify.GuardState) string {
	if w == nil {
		return "any value"
	}
	if v, ok := w.Ints[routeVar]; ok {
		return strconv.FormatInt(v, 10)
	}
	return "any value"
}

// proveRoute shows with the guard solver that every value in the domain reaches exactly one branch and that every
// branch can run. The error names a value that breaks the property.
func proveRoute(domain string, branches []routeBranch) error {
	guards := make([]string, len(branches))
	for i, b := range branches {
		guards[i] = "(" + b.guard + ")"
		sat, _, err := verify.ValidateEffectiveGuardLocal(b.guard, "")
		if err != nil {
			return fmt.Errorf("route branch %d: %w", i, err)
		}
		if !sat {
			return fmt.Errorf("route branch %d to %s can never run: %s", i, b.target, b.guard)
		}
		for j := range i {
			sat, w, err := verify.ValidateEffectiveGuardLocal(guards[j]+" && "+guards[i], "")
			if err != nil {
				return fmt.Errorf("route branches %d and %d: %w", j, i, err)
			}
			if sat {
				return fmt.Errorf("route branches %d and %d both take %s", j, i, routeWitness(w))
			}
		}
	}
	gap, w, err := verify.ValidateEffectiveGuardLocal(domain, strings.Join(guards, " || "))
	if err != nil {
		return fmt.Errorf("route coverage: %w", err)
	}
	if gap {
		return fmt.Errorf("no route branch takes %s", routeWitness(w))
	}
	return nil
}

func routeTarget(branches []routeBranch, value int64) (string, error) {
	state := verify.GuardState{Ints: map[string]int64{routeVar: value}}
	for _, b := range branches {
		res, err := verify.EvalGuardLocal(verify.GuardEvalRequest{WhenGuard: b.guard, State: state})
		if err != nil {
			return "", err
		}
		if res.Disposition != verify.GuardRefuted {
			return b.target, nil
		}
	}
	return "", fmt.Errorf("no route branch takes %d", value)
}

var (
	pyThresholdRe = regexp.MustCompile(`(?m)^    if (?:numel|d0) <= (-?\d+):\n        return (\d+)$`)
	pyAlignRe     = regexp.MustCompile(`(?m)^        if t\.shape\[(\d+)\] > 0 and t\.shape\[(\d+)\] % (\d+) == 0:\n            return (\d+)$`)
	pyDefaultRe   = regexp.MustCompile(`(?m)^    return (\d+)$`)
	nativeIfRe    = regexp.MustCompile(`(?m)^    if \(.* <= (-?\d+)LL\) \{\n\s+(?:return )?(?:_karsi_ns\d+::)?_karsi_sp(\d+)_`)
	nativeElseRe  = regexp.MustCompile(`(?m)^    (?:return )?(?:_karsi_ns\d+::)?_karsi_sp(\d+)_`)
)

// thresholdBranches turns "value <= limit" matches (limit, slot) and the default slot into branches.
func thresholdBranches(matches [][]string, defaultSlot string) []routeBranch {
	var conds, targets []string
	for _, m := range matches {
		conds, targets = append(conds, routeVar+" <= "+m[1]), append(targets, m[2])
	}
	return firstMatch(routeVar+" >= 0", append(conds, ""), append(targets, defaultSlot))
}

// tensorShapeNumel is what tensor.numel() returns, also for an axis of length 0.
func tensorShapeNumel(t adapter.WorkloadTensor) int64 {
	if t.NumEl > 0 || len(t.Shape) == 0 {
		return max(t.NumEl, 1)
	}
	n := int64(1)
	for _, d := range t.Shape {
		n *= max(d, 0)
	}
	return n
}

// certifiedRoute is generated source whose routing was proved. Only the two certify functions make one, and a router
// result takes nothing else, so no router leaves this package without the proof.
type certifiedRoute struct{ source string }

// certifyPythonRoute reads the router back from the generated source. It proves the branches, and checks that every
// measured case reaches the specialist that the plan gave it, for positional and for keyword calls.
func certifyPythonRoute(src string, plan *physicalRoutePlan, cases []int, wlByCase map[int]adapter.WorkloadCase, wantID map[int]string, slotIDs []string) (certifiedRoute, error) {
	_, body, ok := strings.Cut(src, "def select_bucket_slot(args, kwargs) -> int:\n")
	if !ok {
		return certifiedRoute{}, fmt.Errorf("the generated router has no select_bucket_slot")
	}
	body, _, _ = strings.Cut(body, "\n\n")
	def := pyDefaultRe.FindStringSubmatch(body)
	if def == nil {
		return certifiedRoute{}, fmt.Errorf("the generated router has no default slot")
	}
	domain := routeVar + " >= 0"
	var branches []routeBranch
	tensorIdx := 0
	switch plan.kind {
	case routeByNumel, routeByDim0:
		matches := pyThresholdRe.FindAllStringSubmatch(body, -1)
		if len(matches) != len(plan.thresholds) {
			return certifiedRoute{}, fmt.Errorf("the generated router has %d thresholds, the plan has %d", len(matches), len(plan.thresholds))
		}
		branches = thresholdBranches(matches, def[1])
	case routeByAlign:
		m := pyAlignRe.FindStringSubmatch(body)
		if m == nil || m[1] != m[2] || m[1] != strconv.Itoa(plan.alignAxis) || m[3] != strconv.FormatInt(plan.alignMod, 10) {
			return certifiedRoute{}, fmt.Errorf("the generated router does not test axis %d modulo %d", plan.alignAxis, plan.alignMod)
		}
		tensorIdx = plan.alignTensor
		domain += fmt.Sprintf(" && %s < %d", routeVar, plan.alignMod)
		branches = firstMatch(domain, []string{routeVar + " == 0", ""}, []string{m[4], def[1]})
	}
	if err := proveRoute(domain, branches); err != nil {
		return certifiedRoute{}, err
	}

	var kwOrder []string
	for _, cid := range cases {
		for _, t := range wlByCase[cid].Tensors {
			if t.Name != "" && !slices.Contains(kwOrder, t.Name) {
				kwOrder = append(kwOrder, t.Name)
			}
		}
	}
	oneTensor := strings.Contains(body, "t0 = args[0]")
	for _, cid := range cases {
		tensors := wlByCase[cid].Tensors
		picks := []int{tensorIdx} // the tensor that a positional call routes by
		if tensorIdx < len(kwOrder) {
			picks = append(picks, slices.IndexFunc(tensors, func(t adapter.WorkloadTensor) bool { return t.Name == kwOrder[tensorIdx] }))
		}
		for _, i := range picks {
			slot := def[1] // the generated code takes the default when the tensor is not there
			if i >= 0 && i < len(tensors) {
				t := tensors[i]
				value, usable := int64(0), true
				switch {
				case plan.kind == routeByNumel && oneTensor:
					value = tensorShapeNumel(t)
				case plan.kind == routeByNumel:
					for _, t := range tensors {
						value += tensorShapeNumel(t)
					}
				case plan.kind == routeByDim0:
					if usable = len(t.Shape) > 0; usable {
						value = t.Shape[0]
					}
				default:
					if usable = len(t.Shape) > plan.alignAxis && t.Shape[plan.alignAxis] > 0; usable {
						value = t.Shape[plan.alignAxis] % plan.alignMod
					}
				}
				if usable {
					var err error
					if slot, err = routeTarget(branches, value); err != nil {
						return certifiedRoute{}, fmt.Errorf("case %d: %w", cid, err)
					}
				}
			}
			if n, err := strconv.Atoi(slot); err != nil || n >= len(slotIDs) || slotIDs[n] != wantID[cid] {
				return certifiedRoute{}, fmt.Errorf("case %d reaches slot %s, the plan gives it %s", cid, slot, wantID[cid])
			}
		}
	}
	return certifiedRoute{src}, nil
}

// certifyNativeRoute does the same for the C, CUDA, HIP, and MACA router. src holds the dispatch function from entryStart on.
func certifyNativeRoute(src string, entryStart int, regimes int, cases []int, scales map[int]int64, wantID map[int]string, localIDs []string) (certifiedRoute, error) {
	entry := src[entryStart:]
	matches := nativeIfRe.FindAllStringSubmatch(entry, -1)
	def := nativeElseRe.FindStringSubmatch(entry)
	if len(matches) != regimes-1 || def == nil {
		return certifiedRoute{}, fmt.Errorf("the generated router has %d thresholds and default %v, the plan has %d regimes", len(matches), def, regimes)
	}
	branches := thresholdBranches(matches, def[1])
	if err := proveRoute(routeVar+" >= 0", branches); err != nil {
		return certifiedRoute{}, err
	}
	for _, cid := range cases {
		slot, err := routeTarget(branches, scales[cid])
		if err != nil {
			return certifiedRoute{}, fmt.Errorf("case %d: %w", cid, err)
		}
		if n, err := strconv.Atoi(slot); err != nil || n >= len(localIDs) || localIDs[n] != wantID[cid] {
			return certifiedRoute{}, fmt.Errorf("case %d reaches specialist %s, the plan gives it %s", cid, slot, wantID[cid])
		}
	}
	return certifiedRoute{src}, nil
}
