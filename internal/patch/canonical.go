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
		// Triple-quoted strings in Python preserved as literals.
		if (c == '"' || c == '\'') && i+2 < n && src[i+1] == c && src[i+2] == c {
			q := c
			b.WriteByte(q)
			b.WriteByte(q)
			b.WriteByte(q)
			i += 3
			for i < n {
				ch := src[i]
				b.WriteByte(ch)
				if ch == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
				} else if ch == q && i+2 < n && src[i+1] == q && src[i+2] == q {
					b.WriteByte(q)
					b.WriteByte(q)
					i += 2
					break
				}
				i++
			}
			continue
		}
		if c == '"' || c == '\'' {
			q := c
			b.WriteByte(c)
			i++
			for i < n {
				ch := src[i]
				b.WriteByte(ch)
				if ch == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
				} else if ch == q {
					break
				}
				i++
			}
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
		if c == '#' {
			// Skip Python line comments (unless C preprocessor directive at line start).
			trimmedSoFar := strings.TrimRight(b.String(), " \t")
			isDirective := len(trimmedSoFar) == 0 || trimmedSoFar[len(trimmedSoFar)-1] == '\n'
			if isDirective {
				rest := src[i+1:]
				if strings.HasPrefix(rest, "include") || strings.HasPrefix(rest, "define") ||
					strings.HasPrefix(rest, "ifdef") || strings.HasPrefix(rest, "ifndef") ||
					strings.HasPrefix(rest, "endif") || strings.HasPrefix(rest, "pragma") ||
					strings.HasPrefix(rest, "if ") || strings.HasPrefix(rest, "else") ||
					strings.HasPrefix(rest, "elif") || strings.HasPrefix(rest, "undef") {
					b.WriteByte(c)
					continue
				}
			}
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
		// Python triple-quoted string literal: copy verbatim including internal whitespace and newlines.
		if (c == '"' || c == '\'') && i+2 < n && stripped[i+1] == c && stripped[i+2] == c {
			q := c
			if pendingWS {
				line.WriteByte(' ')
				pendingWS = false
			}
			line.WriteByte(q)
			line.WriteByte(q)
			line.WriteByte(q)
			i += 3
			for i < n {
				ch := stripped[i]
				line.WriteByte(ch)
				if ch == '\\' && i+1 < n {
					i++
					line.WriteByte(stripped[i])
				} else if ch == q && i+2 < n && stripped[i+1] == q && stripped[i+2] == q {
					line.WriteByte(q)
					line.WriteByte(q)
					i += 2
					break
				}
				i++
			}
			atLineStart = false
			continue
		}
		// Single- or double-quoted string literal: copy verbatim including internal spaces.
		if c == '"' || c == '\'' {
			q := c
			if pendingWS {
				line.WriteByte(' ')
				pendingWS = false
			}
			line.WriteByte(q)
			i++
			for i < n {
				ch := stripped[i]
				line.WriteByte(ch)
				if ch == '\\' && i+1 < n {
					i++
					line.WriteByte(stripped[i])
				} else if ch == q {
					break
				}
				i++
			}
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
