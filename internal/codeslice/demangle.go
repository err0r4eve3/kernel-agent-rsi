package codeslice

import (
	"regexp"
	"strings"
)

var (
	kdSuffixRe        = regexp.MustCompile(`(?:\.kd|\s*\[clone\s+\.(?:kd|part\.\d+|cold|constprop\.\d+)\])$`)
	tritonHashSufRe   = regexp.MustCompile(`_+\d+(?:[a-z]+\d*)+$`)
	tritonTrailingNum = regexp.MustCompile(`_+\d+$`)
	nonIdentTailRe    = regexp.MustCompile(`[^0-9A-Za-z_].*$`)
	simpleIdentRe     = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
)

// CanonicalKernelSymbol normalizes a raw profiler GPU kernel symbol into its bare
// function name, enclosing namespaces, and canonical qualified spelling without
// calling CGO or libstdc++.
func CanonicalKernelSymbol(raw string) (baseName string, namespaces []string, canonical string) {
	s := stripKernelSuffix(strings.TrimSpace(raw))
	if s == "" {
		return "", nil, ""
	}
	if strings.HasPrefix(s, "_Z") {
		if b, ns, ok := parseItaniumSymbol(s); ok {
			return b, ns, joinQualified(ns, b)
		}
	}
	// Handle signatures that wrap a mangled symbol (e.g. "void _ZN5flash6kernelEv").
	if idx := strings.Index(s, "_Z"); idx > 0 && !isIdentChar(s[idx-1]) {
		if b, ns, ok := parseItaniumSymbol(s[idx:]); ok {
			return b, ns, joinQualified(ns, b)
		}
	}
	if strings.ContainsAny(s, "():<> ") {
		if b, ns, ok := parseCppSignature(s); ok {
			return b, ns, joinQualified(ns, b)
		}
	}
	if simpleIdentRe.MatchString(s) {
		return s, nil, s
	}
	return s, nil, s
}

func stripKernelSuffix(s string) string {
	for {
		next := strings.TrimSpace(kdSuffixRe.ReplaceAllString(s, ""))
		if next == s {
			return s
		}
		s = next
	}
}

func joinQualified(ns []string, base string) string {
	if len(ns) == 0 {
		return base
	}
	return strings.Join(ns, "::") + "::" + base
}

func parseItaniumSymbol(s string) (base string, ns []string, ok bool) {
	pos := 2 // skip "_Z"
	if pos >= len(s) {
		return "", nil, false
	}
	// Skip optional LLVM/GCC local-encoding prefix "_ZL" / "_ZGV...".
	if s[pos] == 'L' {
		pos++
	}
	if pos < len(s) && s[pos] == 'N' {
		pos++
		return parseItaniumNestedName(s, pos)
	}
	// Non-nested: _Z<len><ident>[I...E]...
	ident, next, ok := parseItaniumLengthIdent(s, pos)
	if !ok {
		return "", nil, false
	}
	// Tolerate trailing template args (I...E) and extended fp16/bf16 type codes (Dh, DF16b).
	_ = next
	return ident, nil, true
}

func parseItaniumNestedName(s string, pos int) (base string, ns []string, ok bool) {
	// Skip CV/ref qualifiers on member functions: K, V, r, R, O.
	for pos < len(s) && strings.IndexByte("KVrRO", s[pos]) >= 0 {
		pos++
	}
	var parts []string
	var lastIdent string
	for pos < len(s) {
		ch := s[pos]
		if ch == 'E' {
			break
		}
		if ch == 'I' {
			next, skipped := skipItaniumBalanced(s, pos)
			if !skipped {
				break
			}
			pos = next
			continue
		}
		// Skip compression back-references S<seq>_ / St / Sa / Sb / Ss / Si / So / Sd.
		if ch == 'S' {
			pos = skipItaniumSubstitution(s, pos)
			continue
		}
		// Constructors / destructors recover the immediately enclosing class name.
		if isItaniumCtorDtor(s, pos) {
			if lastIdent != "" {
				parts = append(parts, lastIdent)
			}
			pos += 2
			continue
		}
		// Skip ABI tags like B5cxx11.
		if ch == 'B' {
			_, next, bok := parseItaniumLengthIdent(s, pos+1)
			if !bok {
				break
			}
			pos = next
			continue
		}
		if ch >= '0' && ch <= '9' {
			ident, next, iok := parseItaniumLengthIdent(s, pos)
			if !iok {
				break
			}
			if ident == "_GLOBAL__N_1" {
				ident = "(anonymous)"
			}
			parts = append(parts, ident)
			lastIdent = ident
			pos = next
			continue
		}
		// Stop cleanly on unknown trailing encodings so already-parsed prefix is kept.
		break
	}
	if len(parts) == 0 {
		return "", nil, false
	}
	// Strip duplicate trailing ctor/dtor placeholder if pushed after class name.
	if len(parts) >= 2 && parts[len(parts)-1] == parts[len(parts)-2] {
		base = parts[len(parts)-1]
		ns = parts[:len(parts)-2]
		return base, ns, true
	}
	return parts[len(parts)-1], parts[:len(parts)-1], true
}

func parseItaniumLengthIdent(s string, pos int) (ident string, next int, ok bool) {
	if pos >= len(s) || s[pos] < '0' || s[pos] > '9' {
		return "", pos, false
	}
	length := 0
	for pos < len(s) && s[pos] >= '0' && s[pos] <= '9' {
		length = length*10 + int(s[pos]-'0')
		if length > len(s) {
			return "", pos, false
		}
		pos++
	}
	if length <= 0 || pos+length > len(s) {
		return "", pos, false
	}
	return s[pos : pos+length], pos + length, true
}

// skipItaniumBalanced skips an Itanium template argument list (I...E) or literal (L...E),
// respecting nested I...E / L...E / N...E groups and length-prefixed identifiers while
// never treating numeric literal values inside L...E as identifier lengths.
func skipItaniumBalanced(s string, pos int) (int, bool) {
	if pos >= len(s) || (s[pos] != 'I' && s[pos] != 'L') {
		return pos, false
	}
	stack := []byte{s[pos]}
	pos++
	for pos < len(s) && len(stack) > 0 {
		ch := s[pos]
		top := stack[len(stack)-1]
		if ch >= '0' && ch <= '9' {
			if top == 'L' {
				pos++
				continue
			}
			if _, next, ok := parseItaniumLengthIdent(s, pos); ok {
				pos = next
				continue
			}
			pos++
			continue
		}
		switch ch {
		case 'I', 'L', 'N', 'X', 'J':
			stack = append(stack, ch)
			pos++
		case 'E':
			stack = stack[:len(stack)-1]
			pos++
		case 'D':
			// Extended builtin types (Dh, DF16b, Di, Ds, Da, Dc).
			pos += 2
			if pos-1 < len(s) && s[pos-1] == 'F' {
				for pos < len(s) && s[pos] >= '0' && s[pos] <= '9' {
					pos++
				}
				if pos < len(s) && s[pos] == 'b' {
					pos++
				}
			}
		case 'S':
			pos = skipItaniumSubstitution(s, pos)
		default:
			pos++
		}
	}
	return pos, len(stack) == 0
}

func skipItaniumSubstitution(s string, pos int) int {
	pos++ // skip 'S'
	if pos >= len(s) {
		return pos
	}
	if s[pos] == '_' {
		return pos + 1
	}
	if strings.IndexByte("tabisod", s[pos]) >= 0 {
		return pos + 1
	}
	for pos < len(s) && s[pos] != '_' && s[pos] != 'E' {
		pos++
	}
	if pos < len(s) && s[pos] == '_' {
		return pos + 1
	}
	return pos
}

func isItaniumCtorDtor(s string, pos int) bool {
	if pos+1 >= len(s) {
		return false
	}
	tag := s[pos : pos+2]
	return tag == "C1" || tag == "C2" || tag == "C3" || tag == "D0" || tag == "D1" || tag == "D2"
}

func parseCppSignature(sig string) (base string, ns []string, ok bool) {
	s := stripTrailingQualifiers(strings.TrimSpace(sig))
	if strings.HasSuffix(s, ")") {
		if idx := findMatchingOpen(s, len(s)-1, '(', ')'); idx >= 0 {
			before := strings.TrimSpace(s[:idx])
			if strings.HasSuffix(before, "operator") {
				s = before + "()"
			} else {
				s = before
			}
		}
	}
	if strings.HasSuffix(s, ">") {
		if idx := findMatchingOpen(s, len(s)-1, '<', '>'); idx >= 0 {
			s = strings.TrimSpace(s[:idx])
		}
	}
	// Strip return type / linkage qualifiers by taking the last qualified identifier token.
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return "", nil, false
	}
	qual := strings.TrimLeft(fields[len(fields)-1], "*&")
	if qual == "" {
		return "", nil, false
	}
	// Strip embedded template args on qualifier segments (e.g. ns::Cls<int>::run).
	parts := splitQualifiedClean(qual)
	if len(parts) == 0 {
		return "", nil, false
	}
	base = parts[len(parts)-1]
	if !simpleIdentRe.MatchString(base) && !strings.HasPrefix(base, "operator") {
		return "", nil, false
	}
	if len(parts) > 1 {
		ns = parts[:len(parts)-1]
	}
	return base, ns, true
}

func stripTrailingQualifiers(s string) string {
	for {
		trimmed := strings.TrimSpace(s)
		changed := false
		for _, suf := range []string{" const", " volatile", " noexcept", " &&", "&&", " &", "&"} {
			if strings.HasSuffix(trimmed, suf) {
				trimmed = strings.TrimSpace(strings.TrimSuffix(trimmed, suf))
				changed = true
				break
			}
		}
		if !changed {
			return trimmed
		}
		s = trimmed
	}
}

func findMatchingOpen(s string, closeIdx int, openCh, closeCh byte) int {
	depth := 0
	for i := closeIdx; i >= 0; i-- {
		if s[i] == closeCh {
			depth++
		} else if s[i] == openCh {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func splitQualifiedClean(qual string) []string {
	var parts []string
	var cur strings.Builder
	angle := 0
	for i := 0; i < len(qual); i++ {
		ch := qual[i]
		if ch == '<' {
			angle++
			continue
		}
		if ch == '>' {
			if angle > 0 {
				angle--
			}
			continue
		}
		if angle > 0 {
			continue
		}
		if ch == ':' && i+1 < len(qual) && qual[i+1] == ':' {
			if p := strings.TrimSpace(cur.String()); p != "" {
				parts = append(parts, p)
			}
			cur.Reset()
			i++
			continue
		}
		cur.WriteByte(ch)
	}
	if p := strings.TrimSpace(cur.String()); p != "" {
		parts = append(parts, p)
	}
	return parts
}

// normalizeTritonCore reduces a Triton/Gluon device kernel symbol to a lower-case
// identifier core for matching against @triton.jit/@gluon.jit defs.
func normalizeTritonCore(sym string) string {
	core := nonIdentTailRe.ReplaceAllString(strings.TrimSpace(sym), "")
	core = strings.TrimPrefix(core, "triton_")
	core = tritonHashSufRe.ReplaceAllString(core, "")
	core = tritonTrailingNum.ReplaceAllString(core, "")
	return strings.Trim(strings.ToLower(core), "_")
}
