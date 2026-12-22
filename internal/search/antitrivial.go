package search

import (
	"fmt"
	"strings"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TrivialCheckResult reports whether a candidate diff is a cosmetic/no-op rewrite
// or misaligned with the active hardware bottleneck (inspired by Dr. Kernel PRS).
type TrivialCheckResult struct {
	Trivial bool   `json:"trivial"`
	Reason  string `json:"reason,omitempty"` // COMMENT_OR_WHITESPACE_ONLY | NO_SEMANTIC_TOKEN_CHANGE | BOTTLENECK_MISALIGNED_NOOP
	Detail  string `json:"detail,omitempty"`
}

type lexTok struct {
	kind string // "id" | "num" | "str" | "op"
	val  string
}

var fixedKeywords = map[string]bool{
	// C / C++ / CUDA / HIP / MACA
	"auto": true, "bool": true, "break": true, "case": true, "char": true,
	"const": true, "constexpr": true, "continue": true, "default": true, "do": true,
	"double": true, "else": true, "enum": true, "extern": true, "false": true,
	"float": true, "for": true, "goto": true, "if": true, "inline": true,
	"int": true, "long": true, "namespace": true, "nullptr": true, "operator": true,
	"register": true, "restrict": true, "return": true, "short": true, "signed": true,
	"sizeof": true, "static": true, "struct": true, "switch": true, "template": true,
	"true": true, "typedef": true, "typename": true, "union": true, "unsigned": true,
	"using": true, "void": true, "volatile": true, "while": true,
	"int8_t": true, "uint8_t": true, "int16_t": true, "uint16_t": true,
	"int32_t": true, "uint32_t": true, "int64_t": true, "uint64_t": true, "size_t": true,
	"__global__": true, "__device__": true, "__host__": true, "__shared__": true,
	"__constant__": true, "__restrict__": true, "__forceinline__": true, "__inline__": true,
	"__syncthreads": true, "__syncwarp": true, "__activemask": true, "__threadfence": true,
	"__launch_bounds__": true, "__align__": true,
	"threadIdx": true, "blockIdx": true, "blockDim": true, "gridDim": true, "warpSize": true,
	"float2": true, "float4": true, "int2": true, "int4": true, "uint4": true,
	"half": true, "half2": true, "__half": true, "__half2": true,
	"bfloat16": true, "__nv_bfloat16": true, "__hip_bfloat16": true,
	"wmma": true, "mfma": true, "mma": true, "cp": true, "async": true,
	"pragma": true, "unroll": true, "include": true, "define": true,
	// Python / Triton
	"def": true, "class": true, "import": true, "from": true, "as": true,
	"and": true, "or": true, "not": true, "in": true, "is": true,
	"elif": true, "None": true, "True": true, "False": true, "pass": true,
	"yield": true, "with": true, "try": true, "except": true, "finally": true,
	"tl": true, "triton": true, "constexpr_py": true, "num_warps": true, "num_stages": true,
}

func isHardwarePrimitiveIdent(id string) bool {
	if fixedKeywords[id] {
		return true
	}
	return strings.HasPrefix(id, "__shfl") ||
		strings.HasPrefix(id, "__ballot") ||
		strings.HasPrefix(id, "__builtin_") ||
		strings.HasPrefix(id, "__ldg") ||
		strings.HasPrefix(id, "__fmul") ||
		strings.HasPrefix(id, "__fadd") ||
		strings.HasPrefix(id, "__fma") ||
		strings.HasPrefix(id, "__exp") ||
		strings.HasPrefix(id, "__nv_") ||
		strings.HasPrefix(id, "__hip_") ||
		strings.HasPrefix(id, "__mxc_")
}

func looksLikePythonSource(src string) bool {
	for _, raw := range strings.Split(src, "\n") {
		t := strings.TrimSpace(raw)
		if strings.HasPrefix(t, "def ") ||
			strings.HasPrefix(t, "@triton.jit") ||
			strings.HasPrefix(t, "@T.prim_func") ||
			strings.HasPrefix(t, "import ") ||
			(strings.HasPrefix(t, "from ") && strings.Contains(t, " import ")) {
			return true
		}
	}
	return false
}

// lexCodeWithoutComments strips language-appropriate comments (preserving C preprocessor directives
// and Python `//` floor division).
func lexCodeWithoutComments(src string) []lexTok {
	isPy := looksLikePythonSource(src)
	var toks []lexTok
	n := len(src)
	i := 0
	for i < n {
		c := src[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		// C++ line comment (never strip Python floor division `//`)
		if !isPy && c == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		// C block comment (only in C-like sources)
		if !isPy && c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			if i+1 < n {
				i += 2
			}
			continue
		}
		// Hash: keep C preprocessor directives (#pragma, #define, #include, #if, #ifdef, #ifndef, #endif, #else), strip Python comments.
		if c == '#' {
			j := i + 1
			for j < n && (src[j] == ' ' || src[j] == '\t') {
				j++
			}
			k := j
			for k < n && (unicode.IsLetter(rune(src[k])) || src[k] == '_') {
				k++
			}
			dir := src[j:k]
			switch dir {
			case "pragma", "define", "include", "if", "ifdef", "ifndef", "elif", "else", "endif", "undef":
				toks = append(toks, lexTok{kind: "op", val: "#"})
				i = j
				continue
			default:
				for i < n && src[i] != '\n' {
					i++
				}
				continue
			}
		}
		// String/char literal
		if c == '"' || c == '\'' {
			q := c
			start := i
			i++
			for i < n {
				if src[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if src[i] == q {
					i++
					break
				}
				i++
			}
			toks = append(toks, lexTok{kind: "str", val: src[start:i]})
			continue
		}
		// Number
		if c >= '0' && c <= '9' {
			start := i
			for i < n && (unicode.IsLetter(rune(src[i])) || unicode.IsDigit(rune(src[i])) || src[i] == '_' || src[i] == '.') {
				i++
			}
			toks = append(toks, lexTok{kind: "num", val: src[start:i]})
			continue
		}
		// Identifier
		if unicode.IsLetter(rune(c)) || c == '_' {
			start := i
			for i < n && (unicode.IsLetter(rune(src[i])) || unicode.IsDigit(rune(src[i])) || src[i] == '_') {
				i++
			}
			toks = append(toks, lexTok{kind: "id", val: src[start:i]})
			continue
		}
		// Punctuation / operator
		toks = append(toks, lexTok{kind: "op", val: string(c)})
		i++
	}
	return toks
}

func sameTokens(a, b []lexTok) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func normalizeSkeleton(toks []lexTok) []string {
	out := make([]string, len(toks))
	ren := make(map[string]string)
	nextID := 0
	for i, tk := range toks {
		if tk.kind != "id" {
			out[i] = tk.kind + ":" + tk.val
			continue
		}
		isCall := i+1 < len(toks) && toks[i+1].kind == "op" && toks[i+1].val == "("
		if isCall || isHardwarePrimitiveIdent(tk.val) {
			out[i] = "kw:" + tk.val
			continue
		}
		norm, ok := ren[tk.val]
		if !ok {
			norm = fmt.Sprintf("v%d", nextID)
			nextID++
			ren[tk.val] = norm
		}
		out[i] = norm
	}
	return out
}

func sameStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// CheckTrivialDiff rejects comment/whitespace-only edits and pure local variable renames
// before spending compile or GPU time.
func CheckTrivialDiff(parent, candidate string) TrivialCheckResult {
	pToks := lexCodeWithoutComments(parent)
	cToks := lexCodeWithoutComments(candidate)
	if sameTokens(pToks, cToks) {
		return TrivialCheckResult{
			Trivial: true,
			Reason:  "COMMENT_OR_WHITESPACE_ONLY",
			Detail:  "candidate has identical tokens to parent after stripping comments and whitespace",
		}
	}
	pSkel := normalizeSkeleton(pToks)
	cSkel := normalizeSkeleton(cToks)
	if sameStrings(pSkel, cSkel) {
		return TrivialCheckResult{
			Trivial: true,
			Reason:  "NO_SEMANTIC_TOKEN_CHANGE",
			Detail:  "candidate only renames local identifiers without altering control flow, literals, calls, or GPU primitives",
		}
	}
	return TrivialCheckResult{Trivial: false}
}

func extractHardwareSignature(src string) map[string]int {
	sig := make(map[string]int)
	for _, tk := range lexCodeWithoutComments(src) {
		switch tk.kind {
		case "num":
			sig["num:"+tk.val]++
		case "id":
			if isHardwarePrimitiveIdent(tk.val) {
				sig["hw:"+tk.val]++
			}
		}
	}
	return sig
}

func sameSigMap(a, b map[string]int) bool {
	if len(a) != len(b) {
		return false
	}
	for k, va := range a {
		if b[k] != va {
			return false
		}
	}
	return true
}

// CheckBottleneckAlignment flags candidates that report zero resource change on the active
// LDS/shared-memory or register/spill bottleneck and show no change in numeric/hardware tokens.
func CheckBottleneckAlignment(parent, candidate, bottleneck string, rd *verify.ResourceDiffReport) TrivialCheckResult {
	if rd == nil {
		return TrivialCheckResult{Trivial: false}
	}
	bn := strings.ToLower(strings.TrimSpace(bottleneck))
	isResBN := strings.Contains(bn, "shared") || strings.Contains(bn, "lds") ||
		strings.Contains(bn, "reg") || strings.Contains(bn, "spill") || strings.Contains(bn, "occupancy")
	if !isResBN {
		return TrivialCheckResult{Trivial: false}
	}
	regsUnchanged := rd.DeltaRegs == nil || *rd.DeltaRegs == 0
	if rd.DeltaSmemBytes != 0 || rd.DeltaSpillBytes != 0 || !regsUnchanged {
		return TrivialCheckResult{Trivial: false}
	}
	if sameSigMap(extractHardwareSignature(parent), extractHardwareSignature(candidate)) {
		return TrivialCheckResult{
			Trivial: true,
			Reason:  "BOTTLENECK_MISALIGNED_NOOP",
			Detail:  fmt.Sprintf("bottleneck=%q had zero delta in smem/spill/regs and no hardware/tile token change", bottleneck),
		}
	}
	return TrivialCheckResult{Trivial: false}
}
