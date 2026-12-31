package patch

// DiffHunk is one line range where two texts differ. Ends are exclusive, and an empty range means a pure insertion or
// a pure deletion.
type DiffHunk struct {
	BaseStart, BaseEnd int
	CandStart, CandEnd int
}

// DiffLines returns the ranges where cand differs from base, in order. The equal lines at both ends are trimmed first,
// so a small edit in a large file stays cheap. When the rest needs more than maxCells table cells, the whole rest is
// one hunk.
func DiffLines(base, cand []string, maxCells int) []DiffHunk {
	n, m := len(base), len(cand)
	pre := 0
	for pre < n && pre < m && base[pre] == cand[pre] {
		pre++
	}
	for n > pre && m > pre && base[n-1] == cand[m-1] {
		n--
		m--
	}
	if pre == n && pre == m {
		return nil
	}
	b, c := base[pre:n], cand[pre:m]
	if len(b)*len(c) > maxCells {
		return []DiffHunk{{pre, n, pre, m}}
	}

	// lcs[i][j] is the length of the longest common subsequence of b[i:] and c[j:].
	lcs := make([][]int, len(b)+1)
	for i := range lcs {
		lcs[i] = make([]int, len(c)+1)
	}
	for i := len(b) - 1; i >= 0; i-- {
		for j := len(c) - 1; j >= 0; j-- {
			if b[i] == c[j] {
				lcs[i][j] = lcs[i+1][j+1] + 1
			} else {
				lcs[i][j] = max(lcs[i+1][j], lcs[i][j+1])
			}
		}
	}

	var hunks []DiffHunk
	for i, j := 0, 0; i < len(b) || j < len(c); {
		if i < len(b) && j < len(c) && b[i] == c[j] {
			i++
			j++
			continue
		}
		h := DiffHunk{BaseStart: pre + i, CandStart: pre + j}
		for (i < len(b) || j < len(c)) && (i == len(b) || j == len(c) || b[i] != c[j]) {
			if j == len(c) || i < len(b) && lcs[i+1][j] >= lcs[i][j+1] {
				i++
			} else {
				j++
			}
		}
		h.BaseEnd, h.CandEnd = pre+i, pre+j
		hunks = append(hunks, h)
	}
	return hunks
}
