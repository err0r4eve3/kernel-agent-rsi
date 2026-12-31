package patch

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
)

// StripSourceComments removes line and block comments (C/C++ //, /* */, and Python #)
// while preserving string literals (including Python triple-quoted strings) and line-start
// C preprocessor directives (#include, #define, etc.).
func StripSourceComments(src string) string {
	var b strings.Builder
	n := len(src)
	isPy := IsPython(src)
	for i := 0; i < n; i++ {
		c := src[i]
		if c == '"' || c == '\'' {
			end := literalEnd(src, i)
			b.WriteString(src[i:end])
			i = end - 1
			continue
		}
		if !isPy && c == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\n' {
				i++
			}
			b.WriteByte('\n')
			continue
		}
		if !isPy && c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			i++
			b.WriteByte(' ')
			continue
		}
		if isPy && c == '#' {
			for i < n && src[i] != '\n' {
				i++
			}
			b.WriteByte('\n')
			continue
		}
		b.WriteByte(c)
	}
	return b.String()
}

// literalEnd returns the index after the string literal that starts at src[i], or len(src) when it has no end. Three
// equal quotes start a Python triple-quoted literal.
func literalEnd(src string, i int) int {
	quote := src[i : i+1]
	if triple := strings.Repeat(quote, 3); strings.HasPrefix(src[i:], triple) {
		quote = triple
	}
	for i += len(quote); i < len(src); i++ {
		if src[i] == '\\' {
			i++
		} else if strings.HasPrefix(src[i:], quote) {
			return i + len(quote)
		}
	}
	return len(src)
}

// normalizeStrippedSource collapses non-literal horizontal whitespace and drops blank lines
// while preserving string literals verbatim (including Python triple-quoted strings) and,
// when keepIndent is true, preserving leading indentation on non-blank lines.
func normalizeStrippedSource(stripped string, keepIndent bool) string {
	n := len(stripped)
	var out strings.Builder
	out.Grow(n)
	var line strings.Builder
	wroteAnyLine := false

	writeLine := func() {
		if line.Len() == 0 {
			return
		}
		if wroteAnyLine {
			out.WriteByte('\n')
		}
		out.WriteString(line.String())
		line.Reset()
		wroteAnyLine = true
	}

	atLineStart := true
	pendingWS := false
	for i := 0; i < n; i++ {
		c := stripped[i]
		// A string literal keeps its spaces and its newlines.
		if c == '"' || c == '\'' {
			if pendingWS {
				line.WriteByte(' ')
				pendingWS = false
			}
			end := literalEnd(stripped, i)
			line.WriteString(stripped[i:end])
			i = end - 1
			atLineStart = false
			continue
		}
		if c == '\n' {
			pendingWS = false
			if !atLineStart {
				writeLine()
			}
			line.Reset()
			atLineStart = true
			continue
		}
		if c == ' ' || c == '\t' || c == '\r' {
			if atLineStart {
				if keepIndent && c != '\r' {
					line.WriteByte(c)
				}
				continue
			}
			pendingWS = true
			continue
		}
		if pendingWS {
			line.WriteByte(' ')
			pendingWS = false
		}
		line.WriteByte(c)
		atLineStart = false
	}
	if !atLineStart {
		writeLine()
	}
	return out.String()
}

// CanonicalCodeHash normalizes Python/C/C++/CUDA source by stripping comments (#, //, /* */)
// while preserving string literals (and Python indentation), trimming trailing whitespace,
// and dropping blank lines, then returns its SHA-256 hex digest.
func CanonicalCodeHash(src string) string {
	isPy := IsPython(src)
	stripped := StripSourceComments(src)
	norm := normalizeStrippedSource(stripped, isPy)
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:])
}
