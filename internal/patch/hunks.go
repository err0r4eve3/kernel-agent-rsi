package patch

import (
	"fmt"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// HunkSet is a line diff that can be applied hunk by hunk.
type HunkSet struct {
	base  []string
	cand  []string
	hunks []DiffHunk
}

// SplitHunks splits the change from base to cand into independent line hunks. A very large change
// is one hunk.
func SplitHunks(base, cand string) HunkSet {
	b, c := strings.Split(base, "\n"), strings.Split(cand, "\n")
	return HunkSet{base: b, cand: c, hunks: DiffLines(b, c, 160_000)}
}

// Len returns the number of hunks.
func (h HunkSet) Len() int { return len(h.hunks) }

// Apply returns the base with only the given hunks.
func (h HunkSet) Apply(keep []int) string {
	var out []string
	pos := 0
	for i, hk := range h.hunks {
		if !slices.Contains(keep, i) {
			continue
		}
		out = append(out, h.base[pos:hk.BaseStart]...)
		out = append(out, h.cand[hk.CandStart:hk.CandEnd]...)
		pos = hk.BaseEnd
	}
	return strings.Join(append(out, h.base[pos:]...), "\n")
}

// Render shows the given hunks as a diff of at most maxBytes, with line numbers of the base.
func (h HunkSet) Render(keep []int, maxBytes int) string {
	var sb strings.Builder
	for i, hk := range h.hunks {
		if !slices.Contains(keep, i) {
			continue
		}
		fmt.Fprintf(&sb, "@@ parent line %d\n", hk.BaseStart+1)
		for _, l := range h.base[hk.BaseStart:hk.BaseEnd] {
			sb.WriteString("-" + l + "\n")
		}
		for _, l := range h.cand[hk.CandStart:hk.CandEnd] {
			sb.WriteString("+" + l + "\n")
		}
	}
	out := strings.TrimSuffix(sb.String(), "\n")
	if len(out) > maxBytes {
		out = verify.ClipHead(out, maxBytes)
		if cut := strings.LastIndexByte(out, '\n'); cut >= 0 {
			out = out[:cut]
		}
		out += "\n... [truncated]"
	}
	return out
}

// MinimizeFailure is delta debugging (Zeller's ddmin): it shrinks the set {0..n-1}, which is known to
// fail, to a smaller set that still fails. fails must return false for a subset that passes or that
// cannot be judged. At most maxTests subsets are tried; complete is false when that limit stopped the
// search before the result was shown to be minimal.
func MinimizeFailure(n, maxTests int, fails func(subset []int) (bool, error)) (minimal []int, complete bool, err error) {
	cur := make([]int, n)
	for i := range cur {
		cur[i] = i
	}
	seen := map[string]bool{}
	tests := 0
	for parts := 2; len(cur) >= 2; {
		chunks := splitEven(cur, parts)
		tries := slices.Clone(chunks)
		if parts > 2 { // with two chunks, each complement is the other chunk
			for i := range chunks {
				tries = append(tries, slices.Concat(slices.Concat(chunks[:i]...), slices.Concat(chunks[i+1:]...)))
			}
		}
		var next []int
		for i, sub := range tries {
			key := fmt.Sprint(sub)
			if seen[key] {
				continue
			}
			if tests >= maxTests {
				return cur, false, nil
			}
			tests++
			seen[key] = true
			bad, err := fails(sub)
			if err != nil {
				return cur, false, err
			}
			if bad {
				next = sub
				if i < len(chunks) {
					parts = 2
				} else {
					parts = max(parts-1, 2)
				}
				break
			}
		}
		switch {
		case next != nil:
			cur = next
			parts = min(parts, len(cur))
		case parts >= len(cur):
			return cur, true, nil
		default:
			parts = min(2*parts, len(cur))
		}
	}
	return cur, true, nil
}

func splitEven(items []int, parts int) [][]int {
	out := make([][]int, 0, parts)
	for i := range parts {
		out = append(out, items[i*len(items)/parts:(i+1)*len(items)/parts])
	}
	return out
}
