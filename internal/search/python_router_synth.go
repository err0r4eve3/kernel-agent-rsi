package search

import (
	"fmt"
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
	pyTopDefRe    = regexp.MustCompile(`^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	pyTopClassRe  = regexp.MustCompile(`^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]`)
	pyTopAssignRe = regexp.MustCompile(`^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*[^=]`)
)

// SynthesizePythonBucketRouter synthesizes a single standalone T0-compliant Python module that
// statically dispatches each shape/bucket to the fastest verified Triton kernel specialist.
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

	// Keep only specialists that have valid positive latencies across all target cases and define class Model or def run.
	var eligible []PythonSpecialist
	useModelClass := true
	for i, sp := range specialists {
		if strings.TrimSpace(sp.Source) == "" {
			continue
		}
		hasModel := hasTopLevelClassModel(sp.Source)
		hasRun := hasTopLevelDefRun(sp.Source)
		if !hasModel && !hasRun {
			continue
		}
		if i == 0 {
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
		eligible = append(eligible, sp)
	}
	if len(eligible) < 2 {
		return PythonRouterResult{}, false, nil
	}

	// Best single all-around specialist is the fallback for unseen corner shapes.
	sort.SliceStable(eligible, func(i, j int) bool {
		if eligible[i].GeomeanSpeedup != eligible[j].GeomeanSpeedup {
			return eligible[i].GeomeanSpeedup > eligible[j].GeomeanSpeedup
		}
		return len(eligible[i].Source) < len(eligible[j].Source)
	})
	bestSingle := eligible[0]

	// Pick up to 4 specialists (always including bestSingle) that win at least one case by >= 0.5%.
	const minCaseWinRatio = 0.995 // at least 0.5% faster than bestSingle
	winnerByCase := make(map[int]int, len(orderedCases))
	usedFreq := map[int]int{0: 1}
	for _, cid := range orderedCases {
		bestIdx := 0
		bestLat := bestSingle.CaseLatenciesUs[cid]
		for idx := 1; idx < len(eligible); idx++ {
			lat := eligible[idx].CaseLatenciesUs[cid]
			if lat < bestLat && lat <= bestSingle.CaseLatenciesUs[cid]*minCaseWinRatio {
				bestLat = lat
				bestIdx = idx
			}
		}
		winnerByCase[cid] = bestIdx
		usedFreq[bestIdx]++
	}

	var chosenIndices []int
	for idx := range eligible {
		if usedFreq[idx] > 0 {
			chosenIndices = append(chosenIndices, idx)
		}
	}
	if len(chosenIndices) < 2 {
		return PythonRouterResult{}, false, nil
	}
	if len(chosenIndices) > 4 {
		// Keep index 0 (bestSingle) + top 3 specialists by case-win frequency and geomean.
		rest := chosenIndices[1:]
		sort.SliceStable(rest, func(i, j int) bool {
			if usedFreq[rest[i]] != usedFreq[rest[j]] {
				return usedFreq[rest[i]] > usedFreq[rest[j]]
			}
			return eligible[rest[i]].GeomeanSpeedup > eligible[rest[j]].GeomeanSpeedup
		})
		chosenIndices = append([]int{0}, rest[:3]...)
	}

	chosen := make([]PythonSpecialist, len(chosenIndices))
	for newIdx, oldIdx := range chosenIndices {
		chosen[newIdx] = eligible[oldIdx]
	}

	// Recompute final per-case assignment over chosen[0..K-1] and expected portfolio geomean.
	caseToSlot := make(map[int]int, len(orderedCases))
	caseToID := make(map[int]string, len(orderedCases))
	distinctUsed := make(map[int]bool)
	var portLogSum float64
	for _, cid := range orderedCases {
		bestSlot := 0
		bestLat := chosen[0].CaseLatenciesUs[cid]
		for sIdx := 1; sIdx < len(chosen); sIdx++ {
			lat := chosen[sIdx].CaseLatenciesUs[cid]
			if lat < bestLat && lat <= chosen[0].CaseLatenciesUs[cid]*minCaseWinRatio {
				bestLat = lat
				bestSlot = sIdx
			}
		}
		caseToSlot[cid] = bestSlot
		caseToID[cid] = chosen[bestSlot].ID
		distinctUsed[bestSlot] = true
		base := baselineUs[cid]
		if base <= 0 {
			base = bestLat
		}
		portLogSum += math.Log(base / bestLat)
	}
	if len(distinctUsed) < 2 {
		return PythonRouterResult{}, false, nil
	}
	expectedGeo := math.Exp(portLogSum / float64(len(orderedCases)))
	gainOverSinglePct := 100.0 * (1.0 - bestSingle.GeomeanSpeedup/expectedGeo)
	if gainOverSinglePct < 0.3 {
		return PythonRouterResult{}, false, nil
	}

	// Build workload shape & numel map for static O(1) Python dispatch.
	wlByCase := make(map[int]adapter.WorkloadCase, len(workloads))
	for _, wc := range workloads {
		wlByCase[wc.Case] = wc
	}

	src, err := renderPythonRouterSource(chosen, orderedCases, caseToSlot, wlByCase, useModelClass)
	if err != nil {
		return PythonRouterResult{}, false, err
	}
	ids := make([]string, len(chosen))
	for i, sp := range chosen {
		ids[i] = sp.ID
	}
	return PythonRouterResult{
		Source:          src,
		SelectedIDs:     ids,
		CaseToVariantID: caseToID,
		DefaultID:       chosen[0].ID,
		ExpectedGeomean: round3(expectedGeo),
		BestSingleID:    bestSingle.ID,
		BestSingleGeo:   round3(bestSingle.GeomeanSpeedup),
		GainOverSingle:  round3(gainOverSinglePct),
	}, true, nil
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
		// Line comment.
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
		// String literal (including r/f/b/u prefixes and triple quotes).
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
		// Identifier token.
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

func pyIntTupleLiteral(dims []int64) string {
	if len(dims) == 0 {
		return "()"
	}
	if len(dims) == 1 {
		return fmt.Sprintf("(%d,)", dims[0])
	}
	parts := make([]string, len(dims))
	for i, d := range dims {
		parts[i] = strconv.FormatInt(d, 10)
	}
	return "(" + strings.Join(parts, ", ") + ")"
}

func renderPythonRouterSource(
	chosen []PythonSpecialist,
	cases []int,
	caseToSlot map[int]int,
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

	// Derive canonical tensor argument order and exact shape->slot entries from workloads.json when present.
	var tensorKwOrder []string
	seenTensorKw := map[string]bool{}
	type shapeRoute struct {
		sigLit string
		slot   int
		numel  int64
	}
	var routes []shapeRoute
	seenSig := map[string]bool{}

	for _, cid := range cases {
		wc, ok := wlByCase[cid]
		if !ok || len(wc.Tensors) == 0 {
			continue
		}
		var sigParts []string
		var numel int64
		for _, t := range wc.Tensors {
			if t.Name != "" && !seenTensorKw[t.Name] {
				seenTensorKw[t.Name] = true
				tensorKwOrder = append(tensorKwOrder, t.Name)
			}
			sigParts = append(sigParts, pyIntTupleLiteral(t.Shape))
			if t.NumEl > 0 {
				numel += t.NumEl
			} else {
				prod := int64(1)
				for _, d := range t.Shape {
					prod *= max(int64(1), d)
				}
				numel += prod
			}
		}
		var sigLit string
		if len(sigParts) == 1 {
			sigLit = "(" + sigParts[0] + ",)"
		} else {
			sigLit = "(" + strings.Join(sigParts, ", ") + ")"
		}
		if !seenSig[sigLit] {
			seenSig[sigLit] = true
			routes = append(routes, shapeRoute{sigLit: sigLit, slot: caseToSlot[cid], numel: numel})
		}
	}

	// Build monotonic numel bucket thresholds so unseen intermediate shapes route to the nearest bucket winner.
	sortedByNumel := slices.Clone(routes)
	sort.SliceStable(sortedByNumel, func(i, j int) bool { return sortedByNumel[i].numel < sortedByNumel[j].numel })
	var bucketThresholds [][2]int64
	for i, r := range sortedByNumel {
		maxN := r.numel
		if i+1 < len(sortedByNumel) {
			maxN = (r.numel + sortedByNumel[i+1].numel) / 2
		} else {
			maxN = r.numel * 2
		}
		if n := len(bucketThresholds); n > 0 && bucketThresholds[n-1][1] == int64(r.slot) {
			bucketThresholds[n-1][0] = maxN
		} else {
			bucketThresholds = append(bucketThresholds, [2]int64{maxN, int64(r.slot)})
		}
	}

	var sb strings.Builder
	for _, f := range allFuture {
		sb.WriteString(f + "\n")
	}
	if len(allFuture) > 0 {
		sb.WriteByte('\n')
	}
	sb.WriteString("# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM).\n")
	for _, imp := range allImports {
		sb.WriteString(imp + "\n")
	}
	sb.WriteByte('\n')

	for slot, b := range variantBodies {
		sb.WriteString(fmt.Sprintf("# --- Specialist v%d (%s) ---\n", slot, chosen[slot].ID))
		sb.WriteString(strings.TrimSpace(b) + "\n\n")
	}

	// Render routing constants and O(1) shape signature helper.
	sb.WriteString("ROUTER_TENSOR_KW_ORDER = (")
	for i, kw := range tensorKwOrder {
		if i > 0 {
			sb.WriteString(", ")
		}
		sb.WriteString(strconv.Quote(kw))
		if len(tensorKwOrder) == 1 {
			sb.WriteString(",")
		}
	}
	sb.WriteString(")\n\n")

	sb.WriteString("EXACT_SHAPE_ROUTE = {\n")
	for _, r := range routes {
		sb.WriteString(fmt.Sprintf("    %s: %d,\n", r.sigLit, r.slot))
	}
	sb.WriteString("}\n\n")

	sb.WriteString("BUCKET_NUMEL_THRESHOLDS = (\n")
	for _, bt := range bucketThresholds {
		sb.WriteString(fmt.Sprintf("    (%d, %d),\n", bt[0], bt[1]))
	}
	sb.WriteString(")\n\n")

	sb.WriteString(`def extract_shape_sig(args, kwargs):
    dims = []
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            dims.append(tuple(a.shape))
            numel += a.numel()
    if kwargs:
        for k in ROUTER_TENSOR_KW_ORDER:
            a = kwargs.get(k)
            if torch.is_tensor(a):
                dims.append(tuple(a.shape))
                numel += a.numel()
        if not dims:
            for k in sorted(kwargs.keys()):
                a = kwargs[k]
                if torch.is_tensor(a):
                    dims.append(tuple(a.shape))
                    numel += a.numel()
    return tuple(dims), numel


def select_bucket_slot(args, kwargs) -> int:
    sig, numel = extract_shape_sig(args, kwargs)
    slot = EXACT_SHAPE_ROUTE.get(sig, -1)
    if slot >= 0:
        return slot
    for limit, bslot in BUCKET_NUMEL_THRESHOLDS:
        if numel <= limit:
            return bslot
    return 0
`)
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
