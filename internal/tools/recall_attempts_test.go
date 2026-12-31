package tools

import (
	"fmt"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

func TestWithAttemptsSharesThePlaces(t *testing.T) {
	t.Parallel()
	list := func(prefix string, n int) []memory.RecallHit {
		out := make([]memory.RecallHit, n)
		for i := range out {
			out[i].ID = fmt.Sprint(prefix, i)
		}
		return out
	}
	for _, c := range []struct {
		notes, attempts, limit int
		want                   string
	}{
		{5, 5, 5, "n0 n1 n2 a0 a1"},
		{5, 1, 5, "n0 n1 n2 n3 a0"},
		{1, 9, 5, "n0 a0 a1 a2 a3"},
		{5, 0, 5, "n0 n1 n2 n3 n4"},
		{3, 3, 1, "n0"},
		{0, 3, 1, "a0"},
	} {
		var got []string
		for _, h := range withAttempts(list("n", c.notes), list("a", c.attempts), c.limit) {
			got = append(got, h.ID)
		}
		if strings.Join(got, " ") != c.want {
			t.Errorf("%d notes, %d attempts, limit %d: got %v, want %s", c.notes, c.attempts, c.limit, got, c.want)
		}
	}
}
