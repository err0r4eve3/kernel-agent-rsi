package patch

var ()

type lineHunk struct {
	start int // 0-indexed inclusive in base
	end   int // 0-indexed exclusive in base (insertion when start == end)
	repl  []string
}

func computeLineHunks(base, cand []string) []lineHunk {
	// Trim common prefix and suffix first for speed and clean boundaries.
	n, m := len(base), len(cand)
	pre := 0
	for pre < n && pre < m && base[pre] == cand[pre] {
		pre++
	}
	suf := 0
	for suf < n-pre && suf < m-pre && base[n-1-suf] == cand[m-1-suf] {
		suf++
	}
	if pre == n && pre == m {
		return nil
	}
	bMid := base[pre : n-suf]
	cMid := cand[pre : m-suf]
	bm, cm := len(bMid), len(cMid)

	// Guard against pathological huge diffs: fall back to one middle hunk.
	if bm*cm > 160_000 {
		return []lineHunk{{start: pre, end: n - suf, repl: append([]string{}, cMid...)}}
	}

	// LCS DP over middle slices to isolate minimal orthogonal hunks.
	dp := make([][]int, bm+1)
	for i := range dp {
		dp[i] = make([]int, cm+1)
	}
	for i := bm - 1; i >= 0; i-- {
		for j := cm - 1; j >= 0; j-- {
			if bMid[i] == cMid[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	type anchor struct{ bi, cj int }
	var anchors []anchor
	i, j := 0, 0
	for i < bm && j < cm {
		if bMid[i] == cMid[j] {
			anchors = append(anchors, anchor{i, j})
			i++
			j++
		} else if dp[i+1][j] >= dp[i][j+1] {
			i++
		} else {
			j++
		}
	}

	var hunks []lineHunk
	bi, cj := 0, 0
	for _, a := range anchors {
		if bi < a.bi || cj < a.cj {
			hunks = append(hunks, lineHunk{
				start: pre + bi,
				end:   pre + a.bi,
				repl:  append([]string{}, cMid[cj:a.cj]...),
			})
		}
		bi = a.bi + 1
		cj = a.cj + 1
	}
	if bi < bm || cj < cm {
		hunks = append(hunks, lineHunk{
			start: pre + bi,
			end:   pre + bm,
			repl:  append([]string{}, cMid[cj:cm]...),
		})
	}
	return hunks
}
