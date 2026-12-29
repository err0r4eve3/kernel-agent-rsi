package store

import (
	"regexp"
	"strings"
)

var redactRules = []struct {
	re   *regexp.Regexp
	with string
}{
	{regexp.MustCompile(`(?i)\bbearer[ \t]+\S+`), "bearer <redacted>"},
	{regexp.MustCompile(`(?i)\b(authorization)["']?[ \t]*[:=][^\n]*`), "$1=<redacted>"},
	{regexp.MustCompile(`(?i)([\w-]*(?:api[_-]?key|token|secret|password|passwd))["']?[ \t]*[:=][ \t]*(?:"[^"\n]*"|'[^'\n]*'|\S+)`), "$1=<redacted>"},
	{regexp.MustCompile(`(?i)(--?[\w-]*(?:api[_-]?key|token|secret|password|passwd))[ \t]+(?:"[^"\n]*"|'[^'\n]*'|\S+)`), "$1 <redacted>"},
	{regexp.MustCompile(`\b(sk|ghp|gho|xox[abp]|AKIA)[-_A-Za-z0-9]{10,}`), "<secret>"},
	{regexp.MustCompile(`[A-Za-z][A-Za-z0-9+.-]*://[^\s)>\]"']+`), "<url>"},
	{regexp.MustCompile(`[\w.+-]+@[\w-]+(\.[\w-]+)+|[\w.+-]{2,}@[\w-]{2,}`), "<email>"},
	{regexp.MustCompile(`\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b`), "<ip>"},
	{regexp.MustCompile(`(?i)\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(internal|local|lan|corp|intra|intranet|cluster)\b`), "<host>"},
	{regexp.MustCompile(`(?i)\b(ssh|mosh|sftp|telnet|ping)((?:[ \t]+-\w+(?:[ \t]+\d+)?)*)[ \t]+[a-z0-9][\w.-]*`), "$1$2 <host>"},
	{regexp.MustCompile(`\b[A-Za-z0-9][\w.-]*:(~?/[\w.])`), "<host>:$1"},
	{regexp.MustCompile(`(?:\b[A-Za-z]:|\\)\\+(?:[^\\\s"']+\\+)+([^\\\s"']+\.[A-Za-z]\w*)`), "<path>/$1"},
	{regexp.MustCompile(`(?:\b[A-Za-z]:|\\)\\+[^\s"']+`), "<path>"},
	{regexp.MustCompile(`(?:~|/)(?:[\w.@+-]+/)+([\w.@+-]+\.[A-Za-z]\w*)`), "<path>/$1"},
	{regexp.MustCompile(`(?:~|/)(?:[\w.@+-]+/)+[\w.@+-]*`), "<path>"},
	{regexp.MustCompile(`(^|[\s"'` + "`" + `=(,:\[])~?/[\w.@+-]+`), "$1<path>"},
	{regexp.MustCompile(`\b[0-9a-fA-F]{32,}\b`), "<hash>"},
}

var blobRe = regexp.MustCompile(`[A-Za-z0-9+/_=-]{32,}`)

func looksLikeBlob(s string) bool {
	var d, u, l int
	for _, r := range s {
		switch {
		case r >= '0' && r <= '9':
			d++
		case r >= 'A' && r <= 'Z':
			u++
		case r >= 'a' && r <= 'z':
			l++
		}
	}
	return d >= 3 && u >= 3 && l >= 3
}

// Redact masks secrets, URLs, emails, IPs, intranet hostnames, absolute paths, long hashes,
// and caller-supplied terms before exporting diagnostic or friction records.
func Redact(s string, terms []string) string {
	for _, r := range redactRules {
		s = r.re.ReplaceAllString(s, r.with)
	}
	s = blobRe.ReplaceAllStringFunc(s, func(m string) string {
		if looksLikeBlob(m) {
			return "<blob>"
		}
		return m
	})
	for _, t := range terms {
		t = strings.TrimSpace(t)
		if t == "" {
			continue
		}
		s = regexp.MustCompile(`(?i)`+regexp.QuoteMeta(t)).ReplaceAllString(s, "<masked>")
	}
	return s
}
