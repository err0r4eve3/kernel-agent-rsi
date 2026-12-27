package search

import (
	"fmt"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"math"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// PythonSpecialist represents one verified Python kernel candidate with full-shape latencies.
type PythonSpecialist struct {
	ID              string
	Source          string
	NativeSignature string
	CaseLatenciesUs map[int]float64
	GeomeanSpeedup  float64
}

// PythonRouterResult holds a synthesized static multi-kernel Python dispatcher and its expected gain.
type PythonRouterResult struct {
	Source          string         `json:"source"`
	SelectedIDs     []string       `json:"selected_ids"`
	CaseToVariantID map[int]string `json:"case_to_variant_id"`
	DefaultID       string         `json:"default_id"`
	ExpectedGeomean float64        `json:"expected_geomean_speedup"`
	BestSingleID    string         `json:"best_single_id"`
	BestSingleGeo   float64        `json:"best_single_geomean_speedup"`
	GainOverSingle  float64        `json:"gain_over_best_single_pct"`
}

var (
	pyTopDefRe          = regexp.MustCompile(`^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	pyTopClassRe        = regexp.MustCompile(`^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]`)
	pyTopAssignRe       = regexp.MustCompile(`^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*[^=]`)
	pyIndentedLoopRe    = regexp.MustCompile(`^[ \t]+(?:for|while)\b`)
	pyTopNumStagesRe    = regexp.MustCompile(`(?m)^([ \t]*NUM_STAGES\s*(?::[^=\n]+)?=\s*)\d+\b`)
	pyKwNumStagesRe     = regexp.MustCompile(`\bnum_stages\s*=\s*[A-Za-z_][A-Za-z0-9_]*|\bnum_stages\s*=\s*\d+`)
	pyJITDecoratorRe    = regexp.MustCompile(`^\s*@triton\.jit\b`)
	pyAnyDefRe          = regexp.MustCompile(`^(\s*)def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(`)
	pyGraphSyncCallRe   = regexp.MustCompile(`(?:\.(?:item|tolist|numpy|nonzero|synchronize)\s*\(|\btorch\.(?:nonzero|cuda\.synchronize)\s*\()`)
	pyGraphCPUCallRe    = regexp.MustCompile(`\.cpu\s*\(`)
	pyGraphBoolHostIfRe = regexp.MustCompile(`^\s*(?:el)?if\b[^#\n]*(?:\.(?:any|all)\s*\(|\btorch\.(?:any|all)\s*\(|\bbool\s*\([^#\n]*\.(?:item|any|all)\s*\()`)
	pyGraphCPUGuardRe   = regexp.MustCompile(`^\s*(?:el)?if\b[^:]*(?:\.type\s*==\s*["']cpu["']|\bis_cpu\b|not\s+[A-Za-z0-9_.]+\.is_cuda\b)`)
	pyAssertLineStartRe = regexp.MustCompile(`^\s*assert\b`)
)

// isPythonSpecialistGraphCaptureSafe reports whether a Python specialist is free of
// host-side device sync calls outside @triton.jit bodies (mirroring T0 rule KP39),
// so SynthesizePythonBucketRouter never bundles an unsafe root reference as fallback slot 0.
func isPythonSpecialistGraphCaptureSafe(src string) bool {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	pendingJIT := false
	waitingJITSig := false
	jitDefIndent := -1
	cpuGuardIndent := -1
	assertParenDepth := 0
	inAssertCont := false

	for _, raw := range lines {
		noComment, _, _ := strings.Cut(raw, "#")
		trimmed := strings.TrimSpace(noComment)
		if trimmed == "" {
			continue
		}
		indent := len(noComment) - len(strings.TrimLeft(noComment, " \t"))
		if cpuGuardIndent >= 0 && indent <= cpuGuardIndent {
			cpuGuardIndent = -1
		}
		if waitingJITSig {
			if strings.HasSuffix(strings.TrimRight(noComment, " \t"), ":") {
				waitingJITSig = false
			}
			continue
		}
		if jitDefIndent >= 0 {
			if indent <= jitDefIndent &&
				!strings.HasPrefix(trimmed, ")") &&
				!strings.HasPrefix(trimmed, "]") &&
				!strings.HasPrefix(trimmed, "}") {
				jitDefIndent = -1
			} else {
				continue
			}
		}
		if pyJITDecoratorRe.MatchString(noComment) {
			pendingJIT = true
			continue
		}
		if pendingJIT {
			if strings.HasPrefix(trimmed, "@") {
				continue
			}
			if m := pyAnyDefRe.FindStringSubmatch(noComment); len(m) == 2 {
				jitDefIndent = len(m[1])
				waitingJITSig = !strings.HasSuffix(strings.TrimRight(noComment, " \t"), ":")
				pendingJIT = false
				continue
			}
			pendingJIT = false
		}
		if pyGraphCPUGuardRe.MatchString(noComment) {
			cpuGuardIndent = indent
		}
		isAssert := inAssertCont || assertParenDepth > 0 || pyAssertLineStartRe.MatchString(noComment)
		if isAssert {
			for _, ch := range noComment {
				switch ch {
				case '(', '[', '{':
					assertParenDepth++
				case ')', ']', '}':
					if assertParenDepth > 0 {
						assertParenDepth--
					}
				}
			}
			inAssertCont = strings.HasSuffix(strings.TrimRight(noComment, " \t"), "\\")
			continue
		}
		if pyGraphSyncCallRe.MatchString(noComment) {
			return false
		}
		if cpuGuardIndent < 0 && pyGraphCPUCallRe.MatchString(noComment) {
			return false
		}
		if pyGraphBoolHostIfRe.MatchString(noComment) {
			return false
		}
	}
	return true
}

// hasTritonJITWithoutLoops reports whether src defines at least one @triton.jit function
// and none of the @triton.jit function bodies contain a for/while loop (meaning software
// pipelining num_stages is a compile-time no-op producing identical device machine code).
func hasTritonJITWithoutLoops(src string) bool {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	jitCount := 0
	pendingJIT := false
	inJITBody := false

	for _, ln := range lines {
		trimmed := strings.TrimSpace(ln)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		isTop := ln[0] != ' ' && ln[0] != '\t'
		if isTop {
			if strings.HasPrefix(trimmed, "@triton.jit") {
				pendingJIT = true
				inJITBody = false
				continue
			}
			if strings.HasPrefix(trimmed, "@") {
				continue
			}
			if pendingJIT && strings.HasPrefix(trimmed, "def ") {
				jitCount++
				inJITBody = true
				pendingJIT = false
				continue
			}
			pendingJIT = false
			inJITBody = false
			continue
		}
		if inJITBody && pyIndentedLoopRe.MatchString(ln) {
			return false
		}
	}
	return jitCount > 0
}

// CanonicalPythonKernelEquivHash hashes Python kernel code after stripping comments/whitespace
// and normalizing dead num_stages knobs on loop-free @triton.jit kernels.
func CanonicalPythonKernelEquivHash(src string) string {
	norm := src
	if hasTritonJITWithoutLoops(norm) {
		norm = pyTopNumStagesRe.ReplaceAllString(norm, "${1}1")
		norm = pyKwNumStagesRe.ReplaceAllString(norm, "num_stages=1")
	}
	return patch.CanonicalCodeHash(norm)
}

type physicalRouteKind string

const (
	routeByNumel physicalRouteKind = "numel"
	routeByDim0  physicalRouteKind = "dim0"
	routeByAlign physicalRouteKind = "align"
)

type physicalThreshold struct {
	limit int64
	eIdx  int
}

type physicalRoutePlan struct {
	kind         physicalRouteKind
	thresholds   []physicalThreshold // for routeByNumel and routeByDim0 (eIdx in pool)
	alignTensor  int
	alignAxis    int
	alignMod     int64
	alignedEIdx  int
	fallbackEIdx int
	caseToEIdx   map[int]int
	score        float64 // penalized log-speedup sum for model selection
	rawLogSum    float64 // unpenalized log-speedup sum
}

type caseMetricGroup struct {
	val   int64
	cases []int
}

const microKernelSmoothingCeilingUs = 15.0

func median3Float(a, b, c float64) float64 {
	if a > b {
		a, b = b, a
	}
	if b > c {
		b, c = c, b
	}
	if a > b {
		a, b = b, a
	}
	return b
}

// fitMonotonicThresholds finds up to maxSegs contiguous segments over sorted distinct metric values
// maximizing sum(log(base/lat)) minus splitPenalty per extra segment.
func fitMonotonicThresholds(
	kind physicalRouteKind,
	groups []caseMetricGroup,
	pool []PythonSpecialist,
	baselineUs map[int]float64,
	maxSegs int,
	splitPenalty float64,
) (physicalRoutePlan, bool) {
	G := len(groups)
	P := len(pool)
	if G < 2 || P < 2 || maxSegs < 2 {
		return physicalRoutePlan{}, false
	}
	if maxSegs > G {
		maxSegs = G
	}

	// Compute per-group raw log-gain and mean latency; apply a 3-point median smoother ONLY across
	// adjacent <15 us launch-bound micro-kernel groups during DP boundary selection so a single
	// 0.512 us hardware event-timer quantum flip does not fragment a valid 2-bucket monotonic split.
	// Final rawLogSum and win-floor checks below always score exact unsmoothed latencies.
	rawGain := make([][]float64, P)
	groupMicro := make([]bool, G)
	for g := range G {
		allMicro := len(groups[g].cases) > 0
		for _, cid := range groups[g].cases {
			for p := range P {
				if pool[p].CaseLatenciesUs[cid] >= microKernelSmoothingCeilingUs {
					allMicro = false
					break
				}
			}
			if !allMicro {
				break
			}
		}
		groupMicro[g] = allMicro
	}
	for p := range P {
		rawGain[p] = make([]float64, G)
		for g := range G {
			var s float64
			for _, cid := range groups[g].cases {
				lat := pool[p].CaseLatenciesUs[cid]
				base := baselineUs[cid]
				if base <= 0 {
					base = lat
				}
				s += math.Log(base / lat)
			}
			rawGain[p][g] = s
		}
	}

	// Precompute prefix sums of (micro-smoothed) log(base/lat) for each specialist p across groups 0..G-1.
	pref := make([][]float64, P)
	for p := range P {
		pref[p] = make([]float64, G+1)
		for g := range G {
			val := rawGain[p][g]
			if G >= 3 && g > 0 && g+1 < G &&
				len(groups[g-1].cases) == len(groups[g].cases) && len(groups[g].cases) == len(groups[g+1].cases) &&
				groupMicro[g-1] && groupMicro[g] && groupMicro[g+1] {
				val = median3Float(rawGain[p][g-1], rawGain[p][g], rawGain[p][g+1])
			}
			pref[p][g+1] = pref[p][g] + val
		}
	}

	segBest := func(gStart, gEnd int) (bestP int, bestGain float64) {
		bestP = 0
		bestGain = pref[0][gEnd+1] - pref[0][gStart]
		for p := 1; p < P; p++ {
			v := pref[p][gEnd+1] - pref[p][gStart]
			if v > bestGain+1e-12 {
				bestGain = v
				bestP = p
			}
		}
		return bestP, bestGain
	}

	negInf := -1e30
	dp := make([][]float64, maxSegs+1)
	prevG := make([][]int, maxSegs+1)
	pickP := make([][]int, maxSegs+1)
	for k := 0; k <= maxSegs; k++ {
		dp[k] = make([]float64, G+1)
		prevG[k] = make([]int, G+1)
		pickP[k] = make([]int, G+1)
		for g := 0; g <= G; g++ {
			dp[k][g] = negInf
		}
	}
	dp[0][0] = 0

	for k := 1; k <= maxSegs; k++ {
		pen := float64(k-1) * splitPenalty
		for gEnd := k - 1; gEnd < G; gEnd++ {
			for gStart := k - 1; gStart <= gEnd; gStart++ {
				if dp[k-1][gStart] <= negInf/2 {
					continue
				}
				p, segGain := segBest(gStart, gEnd)
				prevPen := float64(max(0, k-2)) * splitPenalty
				candScore := (dp[k-1][gStart] + prevPen) + segGain - pen
				if candScore > dp[k][gEnd+1]+1e-12 {
					dp[k][gEnd+1] = candScore
					prevG[k][gEnd+1] = gStart
					pickP[k][gEnd+1] = p
				}
			}
		}
	}

	bestK := -1
	bestScore := negInf
	for k := 2; k <= maxSegs; k++ {
		if dp[k][G] > bestScore+1e-12 {
			bestScore = dp[k][G]
			bestK = k
		}
	}
	if bestK < 2 {
		return physicalRoutePlan{}, false
	}

	type rawSeg struct {
		gStart int
		gEnd   int
		eIdx   int
	}
	var segs []rawSeg
	cur := G
	for k := bestK; k >= 1; k-- {
		gs := prevG[k][cur]
		p := pickP[k][cur]
		segs = append(segs, rawSeg{gStart: gs, gEnd: cur - 1, eIdx: p})
		cur = gs
	}
	slices.Reverse(segs)

	// Merge adjacent segments that picked the same specialist.
	var merged []rawSeg
	for _, sg := range segs {
		if n := len(merged); n > 0 && merged[n-1].eIdx == sg.eIdx {
			merged[n-1].gEnd = sg.gEnd
		} else {
			merged = append(merged, sg)
		}
	}
	// Post-DP adjacent-segment noise pruning: when 3+ segments remain, merge any adjacent pair
	// whose split beats the better single specialist on the combined span by <1.2%/case.
	const adjacentMergeMinGainPerCase = 0.012
	for len(merged) >= 3 {
		bestMerge := -1
		bestKeep := 0
		bestDelta := 1e30
		for i := 0; i+1 < len(merged); i++ {
			gs, ge := merged[i].gStart, merged[i+1].gEnd
			splitGain := (pref[merged[i].eIdx][merged[i].gEnd+1] - pref[merged[i].eIdx][gs]) +
				(pref[merged[i+1].eIdx][ge+1] - pref[merged[i+1].eIdx][merged[i+1].gStart])
			gainA := pref[merged[i].eIdx][ge+1] - pref[merged[i].eIdx][gs]
			gainB := pref[merged[i+1].eIdx][ge+1] - pref[merged[i+1].eIdx][gs]
			keepIdx := merged[i].eIdx
			singleGain := gainA
			if gainB > gainA+1e-12 {
				keepIdx = merged[i+1].eIdx
				singleGain = gainB
			}
			caseCnt := 0
			for g := gs; g <= ge; g++ {
				caseCnt += len(groups[g].cases)
			}
			delta := splitGain - singleGain
			if caseCnt > 0 && delta < adjacentMergeMinGainPerCase*float64(caseCnt) && delta < bestDelta {
				bestDelta = delta
				bestMerge = i
				bestKeep = keepIdx
			}
		}
		if bestMerge < 0 {
			break
		}
		merged[bestMerge] = rawSeg{
			gStart: merged[bestMerge].gStart,
			gEnd:   merged[bestMerge+1].gEnd,
			eIdx:   bestKeep,
		}
		merged = append(merged[:bestMerge+1], merged[bestMerge+2:]...)
	}
	if len(merged) < 2 {
		return physicalRoutePlan{}, false
	}

	caseToEIdx := make(map[int]int)
	var thresholds []physicalThreshold
	var rawLogSum float64
	for i, sg := range merged {
		for g := sg.gStart; g <= sg.gEnd; g++ {
			for _, cid := range groups[g].cases {
				caseToEIdx[cid] = sg.eIdx
				lat := pool[sg.eIdx].CaseLatenciesUs[cid]
				base := baselineUs[cid]
				if base <= 0 {
					base = lat
				}
				rawLogSum += math.Log(base / lat)
			}
		}
		if i+1 < len(merged) {
			vA := groups[sg.gEnd].val
			vB := groups[merged[i+1].gStart].val
			thresholds = append(thresholds, physicalThreshold{
				limit: vA + (vB-vA)/2,
				eIdx:  sg.eIdx,
			})
		}
	}
	fallbackEIdx := merged[len(merged)-1].eIdx
	return physicalRoutePlan{
		kind:         kind,
		thresholds:   thresholds,
		fallbackEIdx: fallbackEIdx,
		caseToEIdx:   caseToEIdx,
		score:        rawLogSum - float64(len(merged)-1)*splitPenalty,
		rawLogSum:    rawLogSum,
	}, true
}

func workloadTotalNumel(wc adapter.WorkloadCase) int64 {
	var numel int64
	for _, t := range wc.Tensors {
		if t.NumEl > 0 {
			numel += t.NumEl
			continue
		}
		prod := int64(1)
		for _, d := range t.Shape {
			prod *= max(int64(1), d)
		}
		numel += prod
	}
	return numel
}

// SynthesizePythonBucketRouter synthesizes a single standalone T0-compliant, Graph-Capture-safe
// Python module (pure host metadata shape predicates; zero .item()/.cpu()/.tolist() sync) that
// statically dispatches shapes by O(1) monotonic physical thresholds (never memorizing an
// EXACT_SHAPE_ROUTE test-set dictionary) after deduplicating compiled-equivalent specialists.
func SynthesizePythonBucketRouter(
	cases []int,
	baselineUs map[int]float64,
	workloads []adapter.WorkloadCase,
	specialists []PythonSpecialist,
) (PythonRouterResult, bool, error) {
	if len(cases) < 2 || len(specialists) < 2 {
		return PythonRouterResult{}, false, nil
	}
	orderedCases := slices.Clone(cases)
	sort.Ints(orderedCases)

	wlByCase := make(map[int]adapter.WorkloadCase, len(workloads))
	for _, wc := range workloads {
		wlByCase[wc.Case] = wc
	}
	for _, cid := range orderedCases {
		wc, ok := wlByCase[cid]
		if !ok || len(wc.Tensors) == 0 {
			return PythonRouterResult{}, false, nil
		}
	}

	// Keep only specialists that have valid positive latencies across all target cases and define class Model or def run.
	var rawEligible []PythonSpecialist
	useModelClass := true
	for _, sp := range specialists {
		if strings.TrimSpace(sp.Source) == "" {
			continue
		}
		if !isPythonSpecialistGraphCaptureSafe(sp.Source) {
			continue
		}
		hasModel := hasTopLevelClassModel(sp.Source)
		hasRun := hasTopLevelDefRun(sp.Source)
		if !hasModel && !hasRun {
			continue
		}
		if len(rawEligible) == 0 {
			useModelClass = hasModel
		} else if hasModel != useModelClass {
			continue
		}
		complete := true
		var logSum float64
		for _, cid := range orderedCases {
			lat := sp.CaseLatenciesUs[cid]
			if lat <= 0 || math.IsNaN(lat) || math.IsInf(lat, 0) {
				complete = false
				break
			}
			base := baselineUs[cid]
			if base <= 0 {
				base = lat
			}
			logSum += math.Log(base / lat)
		}
		if !complete {
			continue
		}
		sp.GeomeanSpeedup = math.Exp(logSum / float64(len(orderedCases)))
		rawEligible = append(rawEligible, sp)
	}
	if len(rawEligible) < 2 {
		return PythonRouterResult{}, false, nil
	}

	sort.SliceStable(rawEligible, func(i, j int) bool {
		if rawEligible[i].GeomeanSpeedup != rawEligible[j].GeomeanSpeedup {
			return rawEligible[i].GeomeanSpeedup > rawEligible[j].GeomeanSpeedup
		}
		return len(rawEligible[i].Source) < len(rawEligible[j].Source)
	})

	// Deduplicate compiled-equivalent specialists (.text/NativeSignature identity or loop-free dead num_stages).
	seenEquiv := make(map[string]bool, len(rawEligible))
	seenNative := make(map[string]bool, len(rawEligible))
	var eligible []PythonSpecialist
	for _, sp := range rawEligible {
		eq := CanonicalPythonKernelEquivHash(sp.Source)
		ns := strings.TrimSpace(sp.NativeSignature)
		if seenEquiv[eq] || (ns != "" && seenNative[ns]) {
			continue
		}
		seenEquiv[eq] = true
		if ns != "" {
			seenNative[ns] = true
		}
		eligible = append(eligible, sp)
	}
	if len(eligible) < 2 {
		return PythonRouterResult{}, false, nil
	}

	bestSingle := eligible[0]
	pool := eligible[:min(len(eligible), 6)]
	splitPenalty := 0.005 * float64(len(orderedCases)) // ~0.5% geomean penalty per extra split

	var candidates []physicalRoutePlan

	// 1. Monotonic contiguous numel buckets (<= 3 buckets).
	numelMap := make(map[int64][]int)
	for _, cid := range orderedCases {
		n := workloadTotalNumel(wlByCase[cid])
		numelMap[n] = append(numelMap[n], cid)
	}
	if len(numelMap) >= 2 {
		groups := make([]caseMetricGroup, 0, len(numelMap))
		for v, cids := range numelMap {
			groups = append(groups, caseMetricGroup{val: v, cases: cids})
		}
		sort.Slice(groups, func(i, j int) bool { return groups[i].val < groups[j].val })
		if plan, ok := fitMonotonicThresholds(routeByNumel, groups, pool, baselineUs, 3, splitPenalty); ok {
			candidates = append(candidates, plan)
		}
	}

	// 2. Monotonic contiguous primary-dimension (arg0.shape[0]) buckets (<= 3 buckets).
	dim0Map := make(map[int64][]int)
	dim0Valid := true
	for _, cid := range orderedCases {
		t0 := wlByCase[cid].Tensors[0]
		if len(t0.Shape) == 0 {
			dim0Valid = false
			break
		}
		d0 := t0.Shape[0]
		dim0Map[d0] = append(dim0Map[d0], cid)
	}
	if dim0Valid && len(dim0Map) >= 2 {
		groups := make([]caseMetricGroup, 0, len(dim0Map))
		for v, cids := range dim0Map {
			groups = append(groups, caseMetricGroup{val: v, cases: cids})
		}
		sort.Slice(groups, func(i, j int) bool { return groups[i].val < groups[j].val })
		if plan, ok := fitMonotonicThresholds(routeByDim0, groups, pool, baselineUs, 3, splitPenalty); ok {
			candidates = append(candidates, plan)
		}
	}

	// 3. Single-axis power-of-2 alignment split (e.g. tail N % 128 != 0 vs N % 128 == 0).
	minTensors := len(wlByCase[orderedCases[0]].Tensors)
	for _, cid := range orderedCases[1:] {
		minTensors = min(minTensors, len(wlByCase[cid].Tensors))
	}
	for tIdx := 0; tIdx < minTensors; tIdx++ {
		minRank := len(wlByCase[orderedCases[0]].Tensors[tIdx].Shape)
		for _, cid := range orderedCases[1:] {
			minRank = min(minRank, len(wlByCase[cid].Tensors[tIdx].Shape))
		}
		for ax := 0; ax < minRank; ax++ {
			for _, align := range []int64{128, 64, 256} {
				var alignedCases, unalignedCases []int
				for _, cid := range orderedCases {
					d := wlByCase[cid].Tensors[tIdx].Shape[ax]
					if d > 0 && d%align == 0 {
						alignedCases = append(alignedCases, cid)
					} else {
						unalignedCases = append(unalignedCases, cid)
					}
				}
				if len(alignedCases) == 0 || len(unalignedCases) == 0 {
					continue
				}
				bestSubset := func(cids []int) (int, float64) {
					bestP := 0
					bestS := -1e30
					for p := range pool {
						var s float64
						for _, cid := range cids {
							lat := pool[p].CaseLatenciesUs[cid]
							base := baselineUs[cid]
							if base <= 0 {
								base = lat
							}
							s += math.Log(base / lat)
						}
						if s > bestS+1e-12 {
							bestS = s
							bestP = p
						}
					}
					return bestP, bestS
				}
				pAligned, sAligned := bestSubset(alignedCases)
				pUnaligned, sUnaligned := bestSubset(unalignedCases)
				if pAligned == pUnaligned {
					continue
				}
				cMap := make(map[int]int, len(orderedCases))
				for _, cid := range alignedCases {
					cMap[cid] = pAligned
				}
				for _, cid := range unalignedCases {
					cMap[cid] = pUnaligned
				}
				rawSum := sAligned + sUnaligned
				candidates = append(candidates, physicalRoutePlan{
					kind:         routeByAlign,
					alignTensor:  tIdx,
					alignAxis:    ax,
					alignMod:     align,
					alignedEIdx:  pAligned,
					fallbackEIdx: pUnaligned,
					caseToEIdx:   cMap,
					score:        rawSum - splitPenalty,
					rawLogSum:    rawSum,
				})
			}
		}
	}

	if len(candidates) == 0 {
		return PythonRouterResult{}, false, nil
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].score != candidates[j].score {
			return candidates[i].score > candidates[j].score
		}
		return candidates[i].kind == routeByNumel
	})

	const minCaseWinRatio = 0.995 // specialist must beat bestSingle by >= 0.5% on at least one routed case
	var winPlan *physicalRoutePlan
	for i := range candidates {
		pl := &candidates[i]
		used := map[int]bool{}
		winsOnBucket := map[int]bool{0: true}
		for _, cid := range orderedCases {
			eIdx := pl.caseToEIdx[cid]
			used[eIdx] = true
			if eIdx != 0 && pool[eIdx].CaseLatenciesUs[cid] <= bestSingle.CaseLatenciesUs[cid]*minCaseWinRatio {
				winsOnBucket[eIdx] = true
			}
		}
		if len(used) < 2 || len(used) > 4 {
			continue
		}
		allJustified := true
		for eIdx := range used {
			if !winsOnBucket[eIdx] {
				allJustified = false
				break
			}
		}
		if !allJustified {
			continue
		}
		expectedGeo := math.Exp(pl.rawLogSum / float64(len(orderedCases)))
		gainOverSinglePct := 100.0 * (1.0 - bestSingle.GeomeanSpeedup/expectedGeo)
		if gainOverSinglePct < 0.5 {
			continue
		}
		winPlan = pl
		break
	}
	if winPlan == nil {
		return PythonRouterResult{}, false, nil
	}

	// Build compact slot mapping: slot 0 is always winPlan.fallbackEIdx (default branch),
	// followed by the remaining used specialists in deterministic pool order.
	eIdxToSlot := map[int]int{winPlan.fallbackEIdx: 0}
	chosen := []PythonSpecialist{pool[winPlan.fallbackEIdx]}
	for eIdx := range pool {
		if eIdx == winPlan.fallbackEIdx {
			continue
		}
		used := false
		for _, cid := range orderedCases {
			if winPlan.caseToEIdx[cid] == eIdx {
				used = true
				break
			}
		}
		if used {
			eIdxToSlot[eIdx] = len(chosen)
			chosen = append(chosen, pool[eIdx])
		}
	}
	if len(chosen) < 2 {
		return PythonRouterResult{}, false, nil
	}

	caseToID := make(map[int]string, len(orderedCases))
	for _, cid := range orderedCases {
		slot := eIdxToSlot[winPlan.caseToEIdx[cid]]
		caseToID[cid] = chosen[slot].ID
	}

	expectedGeo := math.Exp(winPlan.rawLogSum / float64(len(orderedCases)))

	src, err := renderPythonRouterSource(chosen, winPlan, eIdxToSlot, orderedCases, wlByCase, useModelClass)
	if err != nil {
		return PythonRouterResult{}, false, err
	}
	ids := make([]string, len(chosen))
	for i, sp := range chosen {
		ids[i] = sp.ID
	}
	return newBucketRouterResult(src, ids, caseToID, chosen[0].ID, expectedGeo, bestSingle.GeomeanSpeedup, bestSingle.ID), true, nil
}

func newBucketRouterResult(
	src string,
	selectedIDs []string,
	routing map[int]string,
	defaultID string,
	expectedGeo float64,
	bestSingleGeo float64,
	bestSingleID string,
) PythonRouterResult {
	gainOverSinglePct := 0.0
	if expectedGeo > 0 && bestSingleGeo > 0 {
		gainOverSinglePct = 100.0 * (1.0 - bestSingleGeo/expectedGeo)
	}
	return PythonRouterResult{
		Source:          src,
		SelectedIDs:     selectedIDs,
		CaseToVariantID: routing,
		DefaultID:       defaultID,
		ExpectedGeomean: round3(expectedGeo),
		BestSingleID:    bestSingleID,
		BestSingleGeo:   round3(bestSingleGeo),
		GainOverSingle:  round3(gainOverSinglePct),
	}
}

func hasTopLevelClassModel(src string) bool {
	for _, ln := range strings.Split(src, "\n") {
		if m := pyTopClassRe.FindStringSubmatch(ln); len(m) == 2 && m[1] == "Model" {
			return true
		}
	}
	return false
}

func hasTopLevelDefRun(src string) bool {
	for _, ln := range strings.Split(src, "\n") {
		if m := pyTopDefRe.FindStringSubmatch(ln); len(m) == 2 && m[1] == "run" {
			return true
		}
	}
	return false
}

func extractImportsAndBody(src string) (futureImports, stdImports []string, body string, importedSymbols map[string]bool) {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	var bodyLines []string
	importedSymbols = map[string]bool{
		"torch": true, "nn": true, "F": true, "triton": true, "tl": true, "math": true,
	}
	inParenImport := false
	var curImport []string

	recordImported := func(stmt string) {
		t := strings.TrimSpace(stmt)
		if strings.HasPrefix(t, "import ") {
			rest := strings.TrimPrefix(t, "import ")
			for _, part := range strings.Split(rest, ",") {
				part = strings.TrimSpace(part)
				if idx := strings.Index(part, " as "); idx >= 0 {
					importedSymbols[strings.TrimSpace(part[idx+4:])] = true
				} else if root := strings.Split(part, ".")[0]; root != "" {
					importedSymbols[strings.TrimSpace(root)] = true
				}
			}
		} else if strings.HasPrefix(t, "from ") {
			if idx := strings.Index(t, " import "); idx >= 0 {
				rest := strings.Trim(t[idx+8:], "() ")
				for _, part := range strings.Split(rest, ",") {
					part = strings.TrimSpace(part)
					if part == "" || part == "*" {
						continue
					}
					if aIdx := strings.Index(part, " as "); aIdx >= 0 {
						importedSymbols[strings.TrimSpace(part[aIdx+4:])] = true
					} else {
						importedSymbols[part] = true
					}
				}
			}
		}
	}

	for _, ln := range lines {
		trimmed := strings.TrimSpace(ln)
		if inParenImport {
			curImport = append(curImport, ln)
			if strings.Contains(ln, ")") {
				inParenImport = false
				full := strings.Join(curImport, "\n")
				recordImported(strings.ReplaceAll(full, "\n", " "))
				if strings.HasPrefix(strings.TrimSpace(curImport[0]), "from __future__") {
					futureImports = append(futureImports, full)
				} else {
					stdImports = append(stdImports, full)
				}
				curImport = nil
			}
			continue
		}
		isTopLevel := len(ln) > 0 && ln[0] != ' ' && ln[0] != '\t'
		if isTopLevel && (strings.HasPrefix(trimmed, "import ") || strings.HasPrefix(trimmed, "from ")) {
			if strings.Contains(ln, "(") && !strings.Contains(ln, ")") {
				inParenImport = true
				curImport = []string{ln}
				continue
			}
			recordImported(trimmed)
			if strings.HasPrefix(trimmed, "from __future__") {
				futureImports = append(futureImports, trimmed)
			} else {
				stdImports = append(stdImports, trimmed)
			}
			continue
		}
		bodyLines = append(bodyLines, ln)
	}
	return futureImports, stdImports, strings.Join(bodyLines, "\n"), importedSymbols
}

func namespacePythonVariant(body string, slot int, imported map[string]bool) string {
	rename := map[string]string{}
	lines := strings.Split(body, "\n")
	for _, ln := range lines {
		if len(ln) == 0 || ln[0] == ' ' || ln[0] == '\t' || ln[0] == '#' || ln[0] == '@' {
			continue
		}
		if m := pyTopClassRe.FindStringSubmatch(ln); len(m) == 2 {
			name := m[1]
			if name == "Model" {
				rename[name] = fmt.Sprintf("BucketVariant%dModel", slot)
			} else {
				clean := strings.TrimLeft(name, "_")
				if clean == "" {
					clean = "Cls"
				}
				rename[name] = fmt.Sprintf("BucketV%d_%s", slot, clean)
			}
			continue
		}
		if m := pyTopDefRe.FindStringSubmatch(ln); len(m) == 2 {
			name := m[1]
			if name == "run" {
				rename[name] = fmt.Sprintf("bucket_variant%d_run", slot)
			} else {
				clean := strings.TrimLeft(name, "_")
				if clean == "" {
					clean = "fn"
				}
				rename[name] = fmt.Sprintf("spec_v%d_%s", slot, clean)
			}
			continue
		}
		if m := pyTopAssignRe.FindStringSubmatch(ln); len(m) == 2 {
			name := m[1]
			if strings.HasPrefix(name, "__") || imported[name] {
				continue
			}
			clean := strings.TrimLeft(name, "_")
			if clean == "" {
				continue
			}
			rename[name] = fmt.Sprintf("SPEC_V%d_%s", slot, clean)
		}
	}
	if len(rename) == 0 {
		return body
	}
	return rewritePythonTopIdentifiers(body, rename)
}

func isPyIdentStart(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_'
}

func isPyIdentCont(b byte) bool {
	return isPyIdentStart(b) || (b >= '0' && b <= '9')
}

// rewritePythonTopIdentifiers renames bare identifiers in rename while skipping comments,
// string literals, attribute accesses (.foo), and indented method definitions (def foo).
func rewritePythonTopIdentifiers(src string, rename map[string]string) string {
	var out strings.Builder
	out.Grow(len(src) + 256)
	n := len(src)
	i := 0
	lineStart := 0

	prevNonSpace := func(pos int) byte {
		for j := pos - 1; j >= 0 && src[j] != '\n'; j-- {
			if src[j] != ' ' && src[j] != '\t' {
				return src[j]
			}
		}
		return 0
	}
	prevWordBefore := func(pos int) (string, bool) {
		j := pos - 1
		for j >= lineStart && (src[j] == ' ' || src[j] == '\t') {
			j--
		}
		end := j + 1
		for j >= lineStart && isPyIdentCont(src[j]) {
			j--
		}
		start := j + 1
		if start < end {
			indented := lineStart < n && (src[lineStart] == ' ' || src[lineStart] == '\t')
			return src[start:end], indented
		}
		return "", false
	}

	for i < n {
		c := src[i]
		if c == '\n' {
			out.WriteByte(c)
			i++
			lineStart = i
			continue
		}
		if c == '#' {
			end := strings.IndexByte(src[i:], '\n')
			if end < 0 {
				out.WriteString(src[i:])
				break
			}
			out.WriteString(src[i : i+end])
			i += end
			continue
		}
		if c == '\'' || c == '"' || ((c == 'r' || c == 'R' || c == 'f' || c == 'F' || c == 'b' || c == 'B' || c == 'u' || c == 'U') && i+1 < n && (src[i+1] == '\'' || src[i+1] == '"' || (i+2 < n && (src[i+1] == 'r' || src[i+1] == 'R' || src[i+1] == 'f' || src[i+1] == 'F') && (src[i+2] == '\'' || src[i+2] == '"')))) {
			start := i
			for i < n && src[i] != '\'' && src[i] != '"' {
				i++
			}
			q := src[i]
			triple := i+2 < n && src[i+1] == q && src[i+2] == q
			if triple {
				i += 3
				for i < n {
					if src[i] == '\\' && i+1 < n {
						i += 2
						continue
					}
					if i+2 < n && src[i] == q && src[i+1] == q && src[i+2] == q {
						i += 3
						break
					}
					if src[i] == '\n' {
						lineStart = i + 1
					}
					i++
				}
			} else {
				i++
				for i < n {
					if src[i] == '\\' && i+1 < n {
						i += 2
						continue
					}
					if src[i] == q || src[i] == '\n' {
						if src[i] == q {
							i++
						}
						break
					}
					i++
				}
			}
			out.WriteString(src[start:i])
			continue
		}
		if isPyIdentStart(c) {
			start := i
			i++
			for i < n && isPyIdentCont(src[i]) {
				i++
			}
			tok := src[start:i]
			if repl, ok := rename[tok]; ok {
				if prevNonSpace(start) != '.' {
					pw, indented := prevWordBefore(start)
					if !(indented && pw == "def") {
						out.WriteString(repl)
						continue
					}
				}
			}
			out.WriteString(tok)
			continue
		}
		out.WriteByte(c)
		i++
	}
	return out.String()
}

func renderPythonRouterSource(
	chosen []PythonSpecialist,
	plan *physicalRoutePlan,
	eIdxToSlot map[int]int,
	cases []int,
	wlByCase map[int]adapter.WorkloadCase,
	useModelClass bool,
) (string, error) {
	var allFuture, allImports []string
	seenFuture := map[string]bool{}
	seenImport := map[string]bool{"import torch": true}
	allImports = append(allImports, "import torch")
	if useModelClass {
		seenImport["import torch.nn as nn"] = true
		allImports = append(allImports, "import torch.nn as nn")
	}

	variantBodies := make([]string, len(chosen))
	for slot, sp := range chosen {
		futs, imps, body, impSyms := extractImportsAndBody(sp.Source)
		for _, f := range futs {
			if !seenFuture[f] {
				seenFuture[f] = true
				allFuture = append(allFuture, f)
			}
		}
		for _, imp := range imps {
			if !seenImport[imp] {
				seenImport[imp] = true
				allImports = append(allImports, imp)
			}
		}
		variantBodies[slot] = namespacePythonVariant(body, slot, impSyms)
	}

	var tensorKwOrder []string
	seenTensorKw := map[string]bool{}
	for _, cid := range cases {
		wc, ok := wlByCase[cid]
		if !ok {
			continue
		}
		for _, t := range wc.Tensors {
			if t.Name != "" && !seenTensorKw[t.Name] {
				seenTensorKw[t.Name] = true
				tensorKwOrder = append(tensorKwOrder, t.Name)
			}
		}
	}

	var sb strings.Builder
	for _, f := range allFuture {
		sb.WriteString(f + "\n")
	}
	if len(allFuture) > 0 {
		sb.WriteByte('\n')
	}
	sb.WriteString("# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).\n")
	for _, imp := range allImports {
		sb.WriteString(imp + "\n")
	}
	sb.WriteByte('\n')

	for slot, b := range variantBodies {
		sb.WriteString(fmt.Sprintf("# --- Specialist v%d (%s) ---\n", slot, chosen[slot].ID))
		sb.WriteString(strings.TrimSpace(b) + "\n\n")
	}

	switch plan.kind {
	case routeByNumel:
		sb.WriteString("BUCKET_NUMEL_THRESHOLDS = (\n")
		for _, th := range plan.thresholds {
			sb.WriteString(fmt.Sprintf("    (%d, %d),\n", th.limit, eIdxToSlot[th.eIdx]))
		}
		sb.WriteString(")\n\n")
		if len(tensorKwOrder) == 1 {
			kw0 := strconv.Quote(tensorKwOrder[0])
			sb.WriteString(fmt.Sprintf("def select_bucket_slot(args, kwargs) -> int:\n    t0 = args[0] if args else (kwargs.get(%s) if kwargs else None)\n    if t0 is None or not torch.is_tensor(t0):\n        return 0\n    numel = t0.numel()\n", kw0))
		} else {
			sb.WriteString("def select_bucket_slot(args, kwargs) -> int:\n    numel = 0\n    for a in args:\n        if torch.is_tensor(a):\n            numel += a.numel()\n    if numel == 0 and kwargs:\n        for a in kwargs.values():\n            if torch.is_tensor(a):\n                numel += a.numel()\n")
		}
		for _, th := range plan.thresholds {
			sb.WriteString(fmt.Sprintf("    if numel <= %d:\n        return %d\n", th.limit, eIdxToSlot[th.eIdx]))
		}
		sb.WriteString("    return 0\n")

	case routeByDim0:
		sb.WriteString("BUCKET_DIM0_THRESHOLDS = (\n")
		for _, th := range plan.thresholds {
			sb.WriteString(fmt.Sprintf("    (%d, %d),\n", th.limit, eIdxToSlot[th.eIdx]))
		}
		sb.WriteString(")\n\n")
		kw0 := `""`
		if len(tensorKwOrder) > 0 {
			kw0 = strconv.Quote(tensorKwOrder[0])
		}
		sb.WriteString(fmt.Sprintf("def select_bucket_slot(args, kwargs) -> int:\n    t0 = args[0] if args else (kwargs.get(%s) if kwargs else None)\n    if t0 is None or not torch.is_tensor(t0) or t0.ndim == 0:\n        return 0\n    d0 = t0.shape[0]\n", kw0))
		for _, th := range plan.thresholds {
			sb.WriteString(fmt.Sprintf("    if d0 <= %d:\n        return %d\n", th.limit, eIdxToSlot[th.eIdx]))
		}
		sb.WriteString("    return 0\n")

	case routeByAlign:
		alignedSlot := eIdxToSlot[plan.alignedEIdx]
		sb.WriteString(fmt.Sprintf("BUCKET_ALIGN_RULE = (%d, %d, %d, %d, 0)\n\n", plan.alignTensor, plan.alignAxis, plan.alignMod, alignedSlot))
		kw := `""`
		if plan.alignTensor < len(tensorKwOrder) {
			kw = strconv.Quote(tensorKwOrder[plan.alignTensor])
		}
		sb.WriteString(fmt.Sprintf("def select_bucket_slot(args, kwargs) -> int:\n    t = args[%d] if len(args) > %d else (kwargs.get(%s) if kwargs else None)\n    if t is not None and torch.is_tensor(t) and t.ndim > %d:\n        if t.shape[%d] %% %d == 0:\n            return %d\n    return 0\n",
			plan.alignTensor, plan.alignTensor, kw, plan.alignAxis, plan.alignAxis, plan.alignMod, alignedSlot))
	}
	sb.WriteByte('\n')

	if useModelClass {
		sb.WriteString("class Model(nn.Module):\n")
		sb.WriteString("    def __init__(self, *args, **kwargs) -> None:\n")
		sb.WriteString("        super().__init__()\n")
		for slot := range chosen {
			sb.WriteString(fmt.Sprintf("        self.v%d = BucketVariant%dModel(*args, **kwargs)\n", slot, slot))
		}
		sb.WriteString("\n    def forward(self, *args, **kwargs):\n")
		sb.WriteString("        slot = select_bucket_slot(args, kwargs)\n")
		for slot := len(chosen) - 1; slot >= 1; slot-- {
			sb.WriteString(fmt.Sprintf("        if slot == %d:\n            return self.v%d(*args, **kwargs)\n", slot, slot))
		}
		sb.WriteString("        return self.v0(*args, **kwargs)\n")
	} else {
		sb.WriteString("def run(*args, **kwargs):\n")
		sb.WriteString("    slot = select_bucket_slot(args, kwargs)\n")
		for slot := len(chosen) - 1; slot >= 1; slot-- {
			sb.WriteString(fmt.Sprintf("    if slot == %d:\n        return bucket_variant%d_run(*args, **kwargs)\n", slot, slot))
		}
		sb.WriteString("    return bucket_variant0_run(*args, **kwargs)\n")
	}
	return sb.String(), nil
}
