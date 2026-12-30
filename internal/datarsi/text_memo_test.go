package datarsi

import (
	"strings"
	"testing"
)

// The memo must never change what leaves the machine: a repeated text is redacted like a new one.
func TestRememberedTextIsRedactedLikeNewText(t *testing.T) {
	t.Parallel()
	home := "/" + "Users/someone/kernels/a.cu"
	for _, s := range []string{
		"", "latency_us", "built in " + home, "host " + strings.Join([]string{"10", "1", "2", "3"}, "."),
		"key sk-" + strings.Repeat("a1B2", 12), home + strings.Repeat(" pad", textMemoMaxLen),
	} {
		want := redactPublicText(s)
		for range 3 {
			if got := sanitizePublicText(s); got != want {
				t.Fatalf("%.60q became %.60q, want %.60q", s, got, want)
			}
		}
		if s != "" && strings.Contains(sanitizePublicText(s), "someone") {
			t.Errorf("%.60q kept the home directory", s)
		}
	}
	m := textMemo[string]{fn: strings.ToUpper, known: map[string]string{}, bytes: textMemoMaxBytes}
	if m.of("a") != "A" || len(m.known) != 0 {
		t.Error("a full memo must still answer and must not grow")
	}
}
