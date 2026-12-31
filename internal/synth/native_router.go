package synth

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// FallbackNativeWorkloadCases builds physical scale axes from attention specs or feature rows when adapter workloads are absent.
func FallbackNativeWorkloadCases(cases []int, attn []verify.AttentionWorkloadSpec, feats [][]float64) []adapter.WorkloadCase {
	if len(cases) == 0 {
		return nil
	}
	if len(attn) == len(cases) {
		out := make([]adapter.WorkloadCase, 0, len(cases))
		for i, cid := range cases {
			a := attn[i]
			b := max(uint64(1), a.Batch)
			sq := max(uint64(1), a.SeqQ)
			skv := max(uint64(1), a.SeqKV)
			numel := int64(b * sq * skv)
			out = append(out, adapter.WorkloadCase{
				Case: cid,
				Axes: map[string]any{
					"batch":  int64(b),
					"b":      int64(b),
					"seq_q":  int64(sq),
					"m":      int64(b * sq),
					"seq_kv": int64(skv),
					"n":      numel,
				},
				Tensors: []adapter.WorkloadTensor{{Name: "in", Shape: []int64{int64(b * sq), int64(skv)}, NumEl: numel}},
			})
		}
		return out
	}
	if len(feats) == len(cases) {
		out := make([]adapter.WorkloadCase, 0, len(cases))
		for i, cid := range cases {
			if len(feats[i]) == 0 {
				return nil
			}
			prod := 1.0
			axes := make(map[string]any, len(feats[i])+3)
			axes["_feat_cols"] = int64(len(feats[i]))
			for colIdx, f := range feats[i] {
				if f < 0 {
					return nil
				}
				axes[fmt.Sprintf("feat_%d", colIdx)] = int64(math.Round(f))
				if f > 0 {
					prod *= f
				}
			}
			n := int64(math.Round(prod))
			if n <= 0 {
				return nil
			}
			d0 := int64(math.Round(feats[i][0]))
			axes["n"] = n
			axes["m"] = d0
			out = append(out, adapter.WorkloadCase{
				Case:    cid,
				Axes:    axes,
				Tensors: []adapter.WorkloadTensor{{Name: "in", Shape: []int64{d0}, NumEl: n}},
			})
		}
		return out
	}
	return nil
}

// IsSynthesizableExt reports whether ext supports static multi-specialist bucket router synthesis.
func IsSynthesizableExt(ext string) bool {
	return strings.EqualFold(strings.TrimSpace(ext), ".py") || verify.IsCompiledSourceExt(ext)
}

// SanitizeHeaderComment strips line breaks and C block-comment terminators from generated header metadata.
func SanitizeHeaderComment(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return strings.ReplaceAll(s, "*/", "* /")
}

var (
	nativeIncludeRe = regexp.MustCompile(`^\s*#\s*include\s+[<"][^>"]+[>"]`)
	nativeDefineRe  = regexp.MustCompile(`^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b`)
	nativeFnDefRe   = regexp.MustCompile(`(?m)^[ \t]*((?:(?:extern\s+"C"|static|inline|__inline__|__forceinline__|__global__|__device__|__host__)\s+)*[A-Za-z_][A-Za-z0-9_:\s\*&]*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*\{`)
	nativeIntTypeRe = regexp.MustCompile(`\b(size_t|ssize_t|ptrdiff_t|int|long|unsigned|int32_t|uint32_t|int64_t|uint64_t)\b`)
)

type nativeParam struct {
	name   string
	isSize bool
}

type nativeEntrySig struct {
	externC     bool
	retType     string
	name        string
	rawParams   string
	params      []nativeParam
	sizeIndices []int
}

var cControlKeywords = map[string]bool{
	"if": true, "for": true, "while": true, "switch": true, "catch": true,
}

func parseNativeParams(raw string) ([]nativeParam, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || trimmed == "void" {
		return nil, true
	}
	parts := strings.Split(trimmed, ",")
	out := make([]nativeParam, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			return nil, false
		}
		decl := p
		if eq := strings.IndexByte(decl, '='); eq >= 0 {
			decl = strings.TrimSpace(decl[:eq])
		}
		if br := strings.IndexByte(decl, '['); br >= 0 {
			decl = strings.TrimSpace(decl[:br])
		}
		tokRe := regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]*`)
		toks := tokRe.FindAllString(decl, -1)
		if len(toks) < 2 {
			return nil, false
		}
		name := toks[len(toks)-1]
		typePart := strings.TrimSpace(strings.TrimSuffix(decl, name))
		isPtr := strings.Contains(typePart, "*") || strings.Contains(p, "[")
		isSize := !isPtr && nativeIntTypeRe.MatchString(typePart)
		out = append(out, nativeParam{name: name, isSize: isSize})
	}
	return out, true
}

func extractNativeFunctionsAndEntry(src string) (allFns []string, entry nativeEntrySig, ok bool) {
	matches := nativeFnDefRe.FindAllStringSubmatch(src, -1)
	seen := make(map[string]bool)
	var haveEntry bool
	for _, m := range matches {
		prefix := strings.TrimSpace(m[1])
		fnName := strings.TrimSpace(m[2])
		rawParams := strings.Join(strings.Fields(m[3]), " ")
		if cControlKeywords[fnName] || fnName == "main" {
			continue
		}
		if !seen[fnName] {
			seen[fnName] = true
			allFns = append(allFns, fnName)
		}
		// External host entry: non-static, non-__global__, non-__device__, non-inline.
		if strings.Contains(prefix, "static") || strings.Contains(prefix, "__global__") ||
			strings.Contains(prefix, "__device__") || strings.Contains(prefix, "inline") ||
			strings.Contains(prefix, "__inline__") || strings.Contains(prefix, "__forceinline__") {
			continue
		}
		params, pok := parseNativeParams(rawParams)
		if !pok {
			continue
		}
		externC := strings.Contains(prefix, `extern "C"`)
		ret := strings.TrimSpace(strings.ReplaceAll(prefix, `extern "C"`, ""))
		ret = strings.TrimSpace(strings.ReplaceAll(ret, "__host__", ""))
		if ret == "" {
			continue
		}
		var sizeIndices []int
		for idx, p := range params {
			if p.isSize {
				sizeIndices = append(sizeIndices, idx)
			}
		}
		if len(sizeIndices) == 0 {
			continue
		}
		entry = nativeEntrySig{
			externC:     externC,
			retType:     ret,
			name:        fnName,
			rawParams:   rawParams,
			params:      params,
			sizeIndices: sizeIndices,
		}
		haveEntry = true
	}
	return allFns, entry, haveEntry
}

func anyToInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int64:
		return x, true
	case float64:
		return int64(x), true
	case string:
		iv, err := strconv.ParseInt(strings.TrimSpace(x), 10, 64)
		return iv, err == nil
	default:
		return 0, false
	}
}

func extractCaseScaleForParamNamed(cases []int, workloads []adapter.WorkloadCase, paramName string, allowTensorFallback bool) (map[int]int64, bool) {
	byCase := make(map[int]adapter.WorkloadCase, len(workloads))
	for _, w := range workloads {
		byCase[w.Case] = w
	}
	if len(byCase) < len(cases) {
		return nil, false
	}
	pLow := strings.ToLower(paramName)
	scales := make(map[int]int64, len(cases))
	for _, cid := range cases {
		w, ok := byCase[cid]
		if !ok {
			return nil, false
		}
		found := false
		var val int64
		for _, m := range []map[string]any{w.Axes, w.Scalars} {
			for k, rawV := range m {
				exact := strings.EqualFold(k, paramName)
				nAlias := pLow == "n" && (strings.EqualFold(k, "numel") || strings.EqualFold(k, "elements"))
				if exact || nAlias {
					if iv, ok := anyToInt64(rawV); ok && ((exact && iv >= 0) || iv > 0) {
						val = iv
						found = true
						break
					}
				}
			}
			if found {
				break
			}
		}
		if !found && allowTensorFallback && len(w.Tensors) > 0 {
			t0 := w.Tensors[0]
			if (pLow == "m" || pLow == "rows" || pLow == "batch" || pLow == "b") && len(t0.Shape) > 0 && t0.Shape[0] > 0 {
				val = t0.Shape[0]
				found = true
			} else if t0.NumEl > 0 {
				val = t0.NumEl
				found = true
			} else if len(t0.Shape) > 0 {
				prod := int64(1)
				for _, d := range t0.Shape {
					if d <= 0 {
						prod = 0
						break
					}
					prod *= d
				}
				if prod > 0 {
					val = prod
					found = true
				}
			}
		}
		if !found {
			return nil, false
		}
		scales[cid] = val
	}
	return scales, true
}

func rewriteNativeSpecialist(src string, idx int, allFns []string, entryName string, useNamespace bool) (includes []string, body string) {
	var bodyLines []string
	var macros []string
	seenMacro := make(map[string]bool)
	for _, line := range strings.Split(src, "\n") {
		if nativeIncludeRe.MatchString(line) {
			includes = append(includes, strings.TrimSpace(line))
			continue
		}
		if dm := nativeDefineRe.FindStringSubmatch(line); len(dm) == 2 {
			if !seenMacro[dm[1]] {
				seenMacro[dm[1]] = true
				macros = append(macros, dm[1])
			}
		}
		bodyLines = append(bodyLines, line)
	}
	rewritten := strings.Join(bodyLines, "\n")
	pref := fmt.Sprintf("_karsi_sp%d_", idx)

	// Sort function names longest-first so prefixing never partially collides, using identifier boundaries.
	sortedFns := append([]string(nil), allFns...)
	sort.Slice(sortedFns, func(i, j int) bool { return len(sortedFns[i]) > len(sortedFns[j]) })
	for _, fn := range sortedFns {
		idRe := regexp.MustCompile(`\b` + regexp.QuoteMeta(fn) + `\b`)
		rewritten = idRe.ReplaceAllString(rewritten, pref+fn)
	}

	// Mark renamed external entry static (or namespace-internal) so multiple specialists never export duplicate symbols.
	entryDeclRe := regexp.MustCompile(`(?m)^([ \t]*)(?:extern\s+"C"\s+)?([A-Za-z_][A-Za-z0-9_:\s\*&]*?\b` + regexp.QuoteMeta(pref+entryName) + `\s*\()`)
	if useNamespace {
		rewritten = entryDeclRe.ReplaceAllString(rewritten, "${1}${2}")
	} else {
		rewritten = entryDeclRe.ReplaceAllString(rewritten, "${1}static ${2}")
	}

	if len(macros) > 0 {
		var undefs strings.Builder
		undefs.WriteString("\n")
		for _, m := range macros {
			fmt.Fprintf(&undefs, "#ifdef %s\n#undef %s\n#endif\n", m, m)
		}
		rewritten += undefs.String()
	}
	if useNamespace {
		rewritten = fmt.Sprintf("namespace _karsi_ns%d {\n%s\n} // namespace _karsi_ns%d", idx, strings.TrimSpace(rewritten), idx)
	}
	return includes, rewritten
}

type nativeParsedSpec struct {
	sp    PythonSpecialist
	fns   []string
	entry nativeEntrySig
}

type nativeScaleCandidate struct {
	expr   string
	scales map[int]int64
}

type nativeRegime struct {
	specIdx  int
	maxScale int64
	minScale int64
	cases    []int
}

func buildNativeScaleCandidates(cases []int, workloads []adapter.WorkloadCase, common nativeEntrySig, valid []nativeParsedSpec) []nativeScaleCandidate {
	var cands []nativeScaleCandidate
	var namedAxes []nativeScaleCandidate
	multiSize := len(common.sizeIndices) > 1

	for ordIdx, paramPos := range common.sizeIndices {
		canonName := common.params[paramPos].name
		aliases := []string{canonName}
		for _, v := range valid {
			if paramPos < len(v.entry.params) {
				an := v.entry.params[paramPos].name
				if !slices.Contains(aliases, an) {
					aliases = append(aliases, an)
				}
			}
		}
		var matched map[int]int64
		for _, al := range aliases {
			// When there are multiple integer parameters (e.g. n_mats, K, ncols_dst), require exact
			// named axis match first so every parameter does not collapse onto the same tensor NumEl fallback.
			if sc, ok := extractCaseScaleForParamNamed(cases, workloads, al, !multiSize); ok {
				matched = sc
				break
			}
		}
		if matched != nil {
			sc := nativeScaleCandidate{expr: fmt.Sprintf("(long long)(%s)", canonName), scales: matched}
			cands = append(cands, sc)
			namedAxes = append(namedAxes, sc)
			continue
		}
		// Positional feature fallback when case_features columns match integer parameter count.
		if len(workloads) > 0 {
			if cols, ok := anyToInt64(workloads[0].Axes["_feat_cols"]); ok && int(cols) == len(common.sizeIndices) {
				if sc, ok := extractCaseScaleForParamNamed(cases, workloads, fmt.Sprintf("feat_%d", ordIdx), false); ok {
					cands = append(cands, nativeScaleCandidate{expr: fmt.Sprintf("(long long)(%s)", canonName), scales: sc})
				}
			}
		}
	}

	// Pairwise integer product scales (e.g. T * S or n_tokens * top_k) when >=2 named integer axes matched.
	for i := 0; i < len(namedAxes); i++ {
		for j := i + 1; j < len(namedAxes); j++ {
			prod := make(map[int]int64, len(cases))
			okProd := true
			for _, cid := range cases {
				a, b := namedAxes[i].scales[cid], namedAxes[j].scales[cid]
				if a <= 0 || b <= 0 || a > math.MaxInt64/b {
					okProd = false
					break
				}
				prod[cid] = a * b
			}
			if okProd {
				cands = append(cands, nativeScaleCandidate{
					expr:   fmt.Sprintf("(%s * %s)", namedAxes[i].expr, namedAxes[j].expr),
					scales: prod,
				})
			}
		}
	}

	// Final fallback for multi-size signatures whose workloads only carry tensor shapes (no named axes):
	// allow the first integer parameter to fall back to tensor NumEl/dim0 as before.
	if len(cands) == 0 && len(common.sizeIndices) > 0 {
		first := common.params[common.sizeIndices[0]].name
		if sc, ok := extractCaseScaleForParamNamed(cases, workloads, first, true); ok {
			cands = append(cands, nativeScaleCandidate{expr: fmt.Sprintf("(long long)(%s)", first), scales: sc})
		}
	}
	return cands
}

// SynthesizeNativeBucketRouter synthesizes a single standalone T0-compliant C/CUDA/HIP/MACA source
// that embeds complementary verified specialists and dispatches in O(1) via monotonic physical
// scale thresholds (no exact-shape lookup tables).
func SynthesizeNativeBucketRouter(
	ext string,
	cases []int,
	baselineUs map[int]float64,
	workloads []adapter.WorkloadCase,
	specialists []PythonSpecialist,
) (PythonRouterResult, bool, error) {
	if !verify.IsCompiledSourceExt(ext) || len(cases) < 2 || len(specialists) < 2 {
		return PythonRouterResult{}, false, nil
	}

	var valid []nativeParsedSpec
	seenSig := make(map[string]bool)
	var commonEntry nativeEntrySig
	for _, sp := range specialists {
		if len(sp.CaseLatenciesUs) < len(cases) {
			continue
		}
		if sp.NativeSignature != "" && seenSig[sp.NativeSignature] {
			continue
		}
		fns, entry, ok := extractNativeFunctionsAndEntry(sp.Source)
		if !ok {
			continue
		}
		if len(valid) == 0 {
			commonEntry = entry
		} else if entry.name != commonEntry.name || len(entry.params) != len(commonEntry.params) || !slices.Equal(entry.sizeIndices, commonEntry.sizeIndices) {
			continue
		}
		if sp.NativeSignature != "" {
			seenSig[sp.NativeSignature] = true
		}
		valid = append(valid, nativeParsedSpec{sp: sp, fns: fns, entry: entry})
	}
	if len(valid) < 2 {
		return PythonRouterResult{}, false, nil
	}

	bestSingleGeo := 0.0
	bestSingleID := ""
	for _, v := range valid {
		g := CachedGeomean(cases, baselineUs, v.sp.CaseLatenciesUs)
		if g > bestSingleGeo {
			bestSingleGeo = g
			bestSingleID = v.sp.ID
		}
	}

	scaleCands := buildNativeScaleCandidates(cases, workloads, commonEntry, valid)
	if len(scaleCands) == 0 {
		return PythonRouterResult{}, false, nil
	}

	type casePick struct {
		cid     int
		scale   int64
		bestIdx int
		bestUs  float64
	}
	var (
		winExpr    string
		winRegimes []nativeRegime
		winRouting map[int]string
		winGeo     float64
		winScales  map[int]int64
	)

	for _, sc := range scaleCands {
		picks := make([]casePick, 0, len(cases))
		distinctPicked := make(map[int]bool)
		complete := true
		for _, cid := range cases {
			bestIdx := -1
			bestUs := math.MaxFloat64
			for i, v := range valid {
				us := v.sp.CaseLatenciesUs[cid]
				if us > 0 && us < bestUs {
					bestUs = us
					bestIdx = i
				}
			}
			if bestIdx < 0 {
				complete = false
				break
			}
			distinctPicked[bestIdx] = true
			picks = append(picks, casePick{cid: cid, scale: sc.scales[cid], bestIdx: bestIdx, bestUs: bestUs})
		}
		if !complete || len(distinctPicked) < 2 {
			continue
		}
		sort.Slice(picks, func(i, j int) bool {
			if picks[i].scale != picks[j].scale {
				return picks[i].scale < picks[j].scale
			}
			return picks[i].cid < picks[j].cid
		})
		tieConflict := false
		for i := 1; i < len(picks); i++ {
			if picks[i].scale == picks[i-1].scale && picks[i].bestIdx != picks[i-1].bestIdx {
				tieConflict = true
				break
			}
		}
		if tieConflict {
			continue
		}
		var regimes []nativeRegime
		for _, p := range picks {
			if len(regimes) == 0 || regimes[len(regimes)-1].specIdx != p.bestIdx {
				regimes = append(regimes, nativeRegime{specIdx: p.bestIdx, minScale: p.scale, maxScale: p.scale, cases: []int{p.cid}})
			} else {
				last := &regimes[len(regimes)-1]
				if p.scale > last.maxScale {
					last.maxScale = p.scale
				}
				last.cases = append(last.cases, p.cid)
			}
		}
		// Reject saw-tooth >3 regimes (at most 2 physical scale transitions).
		if len(regimes) < 2 || len(regimes) > 3 {
			continue
		}
		compLats := make(map[int]float64, len(cases))
		routing := make(map[int]string, len(cases))
		for _, rg := range regimes {
			vid := valid[rg.specIdx].sp.ID
			for _, cid := range rg.cases {
				compLats[cid] = valid[rg.specIdx].sp.CaseLatenciesUs[cid]
				routing[cid] = vid
			}
		}
		compGeo := CachedGeomean(cases, baselineUs, compLats)
		if bestSingleGeo > 0 && compGeo <= bestSingleGeo*1.015 {
			continue
		}
		if compGeo > winGeo+1e-9 || (math.Abs(compGeo-winGeo) <= 1e-9 && winGeo > 0 && len(regimes) < len(winRegimes)) {
			winExpr = sc.expr
			winRegimes = regimes
			winRouting = routing
			winGeo = compGeo
			winScales = sc.scales
		}
	}

	if winExpr == "" || len(winRegimes) < 2 {
		return PythonRouterResult{}, false, nil
	}

	// Assign compact local indices 0..K-1 to the selected specialists.
	origToLocal := make(map[int]int)
	var selectedOrig []int
	var selectedIDs []string
	for _, rg := range winRegimes {
		if _, exists := origToLocal[rg.specIdx]; !exists {
			origToLocal[rg.specIdx] = len(selectedOrig)
			selectedOrig = append(selectedOrig, rg.specIdx)
			selectedIDs = append(selectedIDs, valid[rg.specIdx].sp.ID)
		}
	}

	useNamespace := !strings.EqualFold(strings.TrimSpace(ext), ".c")
	var allIncludes []string
	seenInc := make(map[string]bool)
	var blocks []string
	for localIdx, origIdx := range selectedOrig {
		v := valid[origIdx]
		incs, body := rewriteNativeSpecialist(v.sp.Source, localIdx, v.fns, commonEntry.name, useNamespace)
		for _, inc := range incs {
			if !seenInc[inc] {
				seenInc[inc] = true
				allIncludes = append(allIncludes, inc)
			}
		}
		blocks = append(blocks, fmt.Sprintf("/* --- Specialist %d (%s) --- */\n%s", localIdx, SanitizeHeaderComment(v.sp.ID), strings.TrimSpace(body)))
	}

	var argNames []string
	for _, p := range commonEntry.params {
		argNames = append(argNames, p.name)
	}
	callArgs := strings.Join(argNames, ", ")
	isVoid := commonEntry.retType == "void"
	callSpec := func(localIdx int) string {
		if useNamespace {
			return fmt.Sprintf("_karsi_ns%d::_karsi_sp%d_%s(%s)", localIdx, localIdx, commonEntry.name, callArgs)
		}
		return fmt.Sprintf("_karsi_sp%d_%s(%s)", localIdx, commonEntry.name, callArgs)
	}

	var sb strings.Builder
	sb.WriteString("/* Auto-synthesized monotonic physical bucket router (kernel-agent-rsi). */\n")
	for _, inc := range allIncludes {
		sb.WriteString(inc)
		sb.WriteByte('\n')
	}
	sb.WriteByte('\n')
	for _, blk := range blocks {
		sb.WriteString(blk)
		sb.WriteString("\n\n")
	}

	entryStart := sb.Len()
	if commonEntry.externC {
		sb.WriteString(`extern "C" `)
	}
	fmt.Fprintf(&sb, "%s %s(%s) {\n", commonEntry.retType, commonEntry.name, commonEntry.rawParams)
	for i := 0; i < len(winRegimes)-1; i++ {
		thresh := winRegimes[i].maxScale + (winRegimes[i+1].minScale-winRegimes[i].maxScale)/2
		localIdx := origToLocal[winRegimes[i].specIdx]
		fmt.Fprintf(&sb, "    if (%s <= %dLL) {\n", winExpr, thresh)
		if isVoid {
			fmt.Fprintf(&sb, "        %s;\n        return;\n", callSpec(localIdx))
		} else {
			fmt.Fprintf(&sb, "        return %s;\n", callSpec(localIdx))
		}
		sb.WriteString("    }\n")
	}
	lastLocal := origToLocal[winRegimes[len(winRegimes)-1].specIdx]
	if isVoid {
		fmt.Fprintf(&sb, "    %s;\n", callSpec(lastLocal))
	} else {
		fmt.Fprintf(&sb, "    return %s;\n", callSpec(lastLocal))
	}
	sb.WriteString("}\n")

	route, err := certifyNativeRoute(sb.String(), entryStart, len(winRegimes), cases, winScales, winRouting, selectedIDs)
	if err != nil {
		return PythonRouterResult{}, false, fmt.Errorf("native bucket router: %w", err)
	}

	defaultID := ""
	if len(selectedIDs) > 0 {
		defaultID = selectedIDs[0]
	}
	return newBucketRouterResult(route, selectedIDs, winRouting, defaultID, winGeo, bestSingleGeo, bestSingleID), true, nil
}
