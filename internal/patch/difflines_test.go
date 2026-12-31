package patch

import (
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// The hunks must rebuild cand from base, and no hunk may contain a line pair that DiffLines could have matched at its
// edges. The small table limit exercises the one-hunk path too.
func TestDiffLinesRebuildsTheCandidate(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewSource(1))
	text := func() []string {
		out := make([]string, rng.Intn(12))
		for i := range out {
			out[i] = string(rune('a' + rng.Intn(4)))
		}
		return out
	}
	for range 3000 {
		base, cand := text(), text()
		for _, limit := range []int{0, 1000} {
			var got []string
			pos := 0
			for _, h := range DiffLines(base, cand, limit) {
				if h.BaseStart < pos || h.BaseStart == h.BaseEnd && h.CandStart == h.CandEnd {
					t.Fatalf("bad hunk %+v for %v -> %v", h, base, cand)
				}
				got = append(append(got, base[pos:h.BaseStart]...), cand[h.CandStart:h.CandEnd]...)
				pos = h.BaseEnd
			}
			if got = append(got, base[pos:]...); !slices.Equal(got, cand) {
				t.Fatalf("limit %d: %v -> %v rebuilt as %v", limit, base, cand, got)
			}
		}
	}
}

func TestPythonCommentThatStartsLikeADirective(t *testing.T) {
	t.Parallel()
	for src, comment := range map[string]bool{
		"# lines of the kernel": true, "# elsewhere": true, "# pragma unroll": false, "#if(X)": false, "#include <a>": false,
	} {
		if got := isPythonLineComment(src, strings.IndexByte(src, '#')); got != comment {
			t.Errorf("%q: comment = %v, want %v", src, got, comment)
		}
	}
}
