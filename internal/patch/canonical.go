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

// CanonicalCodeHash normalizes Python/C/C++/CUDA source by stripping comments (#, //, /* */)
// while preserving string literals, trimming whitespace, and dropping blank lines, then returns
// its SHA-256 hex digest. Detects comment-only or whitespace-only no-op edits before GPU runs.
func CanonicalCodeHash(src string) string {
	stripped := StripSourceComments(src)
	var lines []string
	for _, ln := range strings.Split(stripped, "\n") {
		flat := strings.Join(strings.Fields(ln), " ")
		if flat != "" {
			lines = append(lines, flat)
		}
	}
	sum := sha256.Sum256([]byte(strings.Join(lines, "\n")))
	return hex.EncodeToString(sum[:])
}
