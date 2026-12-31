package synth

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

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
) string {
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
			sb.WriteString("def select_bucket_slot(args, kwargs) -> int:\n    numel = 0\n    for a in args:\n        if torch.is_tensor(a):\n            numel += a.numel()\n    if kwargs:\n        for a in kwargs.values():\n            if torch.is_tensor(a):\n                numel += a.numel()\n")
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
		sb.WriteString(fmt.Sprintf("def select_bucket_slot(args, kwargs) -> int:\n    t = args[%d] if len(args) > %d else (kwargs.get(%s) if kwargs else None)\n    if t is not None and torch.is_tensor(t) and t.ndim > %d:\n        if t.shape[%d] > 0 and t.shape[%d] %% %d == 0:\n            return %d\n    return 0\n",
			plan.alignTensor, plan.alignTensor, kw, plan.alignAxis, plan.alignAxis, plan.alignAxis, plan.alignMod, alignedSlot))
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
	return sb.String()
}
