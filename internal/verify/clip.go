package verify

import "unicode/utf8"

// ClipHead returns the longest prefix of s that has at most maxBytes bytes and does not split a character. Where
// s is not UTF-8, as raw tool output can be, there is no character to keep and the cut is at maxBytes.
func ClipHead(s string, maxBytes int) string {
	maxBytes = max(maxBytes, 0)
	if len(s) <= maxBytes {
		return s
	}
	for n := maxBytes; n >= 0 && n > maxBytes-utf8.UTFMax; n-- {
		if utf8.RuneStart(s[n]) {
			return s[:n]
		}
	}
	// byte-cut: no character starts near the limit, so s is not UTF-8
	return s[:maxBytes]
}

// ClipTail returns the longest suffix of s that has at most maxBytes bytes and does not split a character. It
// treats text that is not UTF-8 as ClipHead does.
func ClipTail(s string, maxBytes int) string {
	maxBytes = max(maxBytes, 0)
	if len(s) <= maxBytes {
		return s
	}
	start := len(s) - maxBytes
	for i := start; i < start+utf8.UTFMax; i++ {
		if i >= len(s) || utf8.RuneStart(s[i]) {
			return s[min(i, len(s)):]
		}
	}
	return s[start:]
}
