package verify

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestClipKeepsCharactersWhole(t *testing.T) {
	t.Parallel()
	for _, s := range []string{"", "ascii only", "寄存器溢出，改小 tile", "a寄b存c", "🚀🚀"} {
		for n := -1; n <= len(s)+1; n++ {
			head, tail := ClipHead(s, n), ClipTail(s, n)
			if !strings.HasPrefix(s, head) || !strings.HasSuffix(s, tail) || !utf8.ValidString(head) || !utf8.ValidString(tail) {
				t.Fatalf("%q at %d: head %q tail %q", s, n, head, tail)
			}
			if want := min(max(n, 0), len(s)); len(head) > want || len(tail) > want || len(head) < want-3 || len(tail) < want-3 {
				t.Fatalf("%q at %d: kept %d and %d bytes", s, n, len(head), len(tail))
			}
		}
	}
}

// Raw tool output can be binary or in another encoding. A cut must not throw such a text away.
func TestClipKeepsTextThatIsNotUTF8(t *testing.T) {
	t.Parallel()
	s := strings.Repeat("\x9f", 5000)
	if head, tail := ClipHead(s, 4096), ClipTail(s, 4096); len(head) != 4096 || len(tail) != 4096 {
		t.Fatalf("kept %d and %d bytes, want 4096", len(head), len(tail))
	}
}
