package patch

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

func TestHunkSetAppliesAnySubset(t *testing.T) {
	base := "a\nb\nc\nd\ne\nf\n"
	cand := "a\nB\nc\nd\nx\ne\n"
	h := SplitHunks(base, cand)
	if h.Len() != 3 {
		t.Fatalf("hunks = %d, want 3", h.Len())
	}
	if got := h.Apply(nil); got != base {
		t.Errorf("no hunks = %q", got)
	}
	if got := h.Apply([]int{0, 1, 2}); got != cand {
		t.Errorf("all hunks = %q", got)
	}
	if got := h.Apply([]int{1}); got != "a\nb\nc\nd\nx\ne\nf\n" {
		t.Errorf("middle hunk = %q", got)
	}
	if got := h.Render([]int{0}, 100); got != "@@ parent line 2\n-b\n+B" {
		t.Errorf("render = %q", got)
	}
	if got := h.Render([]int{0, 1, 2}, 25); len(got) > 45 || !strings.HasSuffix(got, "[truncated]") {
		t.Errorf("truncated render = %q", got)
	}
	if SplitHunks(base, base).Len() != 0 {
		t.Error("equal sources have hunks")
	}
}

func TestMinimizeFailure(t *testing.T) {
	needs := func(want ...int) func([]int) (bool, error) {
		return func(s []int) (bool, error) {
			for _, w := range want {
				if !slices.Contains(s, w) {
					return false, nil
				}
			}
			return true, nil
		}
	}
	for _, tc := range []struct {
		n    int
		want []int
	}{{2, []int{1}}, {8, []int{5}}, {8, []int{1, 6}}, {7, []int{0, 3, 6}}, {3, []int{0, 1, 2}}} {
		got, complete, err := MinimizeFailure(tc.n, 200, needs(tc.want...))
		if err != nil || !complete || !slices.Equal(got, tc.want) {
			t.Errorf("n=%d: got %v complete=%t err=%v, want %v", tc.n, got, complete, err, tc.want)
		}
	}
	calls := 0
	got, complete, _ := MinimizeFailure(64, 3, func(s []int) (bool, error) { calls++; return slices.Contains(s, 63), nil })
	if calls != 3 || complete || !slices.Contains(got, 63) {
		t.Errorf("limit: calls=%d complete=%t got=%v", calls, complete, got)
	}
	boom := errors.New("boom")
	if _, _, err := MinimizeFailure(4, 9, func([]int) (bool, error) { return false, boom }); !errors.Is(err, boom) {
		t.Errorf("err = %v", err)
	}
}
