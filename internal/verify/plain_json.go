package verify

import "bytes"

// PlainJSON replaces the bare words NaN, Infinity and -Infinity, which Python writes for non-finite numbers and
// which JSON does not allow, with null. Text inside strings stays as it is.
func PlainJSON(raw []byte) []byte {
	if !bytes.Contains(raw, []byte("NaN")) && !bytes.Contains(raw, []byte("Infinity")) {
		return raw
	}
	out := make([]byte, 0, len(raw))
	inString := false
scan:
	for i := 0; i < len(raw); i++ {
		if inString {
			out = append(out, raw[i])
			if raw[i] == '\\' && i+1 < len(raw) {
				i++
				out = append(out, raw[i])
			} else if raw[i] == '"' {
				inString = false
			}
			continue
		}
		for _, word := range []string{"-Infinity", "Infinity", "NaN"} {
			if bytes.HasPrefix(raw[i:], []byte(word)) {
				out = append(out, "null"...)
				i += len(word) - 1
				continue scan
			}
		}
		inString = raw[i] == '"'
		out = append(out, raw[i])
	}
	return out
}
