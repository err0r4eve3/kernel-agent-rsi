package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

const clippyBaselinePath = "docs/clippy-baseline.txt"

const clippyBaselineHeader = `# Hits of the ratchet lints in scripts/lint.sh, one line for each lint and file: count lint file.
# A count can only go down. After a fix, run: ./scripts/lint.sh rust --update-baseline
`

// clippyHits counts the warnings in the output of cargo clippy --message-format=json. The build-finished message
// must be there, because output that stops early would look like a repository with fewer hits.
func clippyHits(path string) (map[string]int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	hits, seen, finished := map[string]int{}, map[string]bool{}, false
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 64<<20)
	for sc.Scan() {
		var m struct {
			Reason  string `json:"reason"`
			Success bool   `json:"success"`
			Message struct {
				Code *struct {
					Code string `json:"code"`
				} `json:"code"`
				Spans []struct {
					File    string `json:"file_name"`
					Start   int    `json:"byte_start"`
					End     int    `json:"byte_end"`
					Primary bool   `json:"is_primary"`
				} `json:"spans"`
			} `json:"message"`
		}
		if err := json.Unmarshal(sc.Bytes(), &m); err != nil {
			return nil, fmt.Errorf("clippy output is not JSON: %w", err)
		}
		if m.Reason == "build-finished" {
			finished = m.Success
		}
		if m.Reason != "compiler-message" || m.Message.Code == nil {
			continue
		}
		for _, s := range m.Message.Spans {
			// The library is compiled for the binary target too, so the same hit can come twice.
			id := fmt.Sprint(m.Message.Code.Code, s.File, s.Start, s.End)
			if !s.Primary || seen[id] {
				continue
			}
			seen[id] = true
			hits[strings.TrimPrefix(m.Message.Code.Code, "clippy::")+" "+filepath.ToSlash(s.File)]++
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if !finished {
		return nil, fmt.Errorf("clippy did not finish the build")
	}
	return hits, nil
}

func readClippyBaseline(path string) (map[string]int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	base := map[string]int{}
	for i, line := range strings.Split(string(b), "\n") {
		if line = strings.TrimSpace(line); line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		count, key, _ := strings.Cut(line, " ")
		n, err := strconv.Atoi(count)
		if err != nil || n <= 0 || len(strings.Fields(key)) != 2 || base[key] != 0 {
			return nil, fmt.Errorf("%s:%d: want one line `count lint file`, got %q", path, i+1, line)
		}
		base[key] = n
	}
	return base, nil
}

// compareClippy returns one message for each count that differs from the baseline.
func compareClippy(hits, base map[string]int) []string {
	var bad []string
	for k, n := range hits {
		if n > base[k] {
			bad = append(bad, fmt.Sprintf("%s: %d hit(s), the baseline allows %d; use get(), try_from(), or a checked cut", k, n, base[k]))
		}
	}
	for k, n := range base {
		if hits[k] < n {
			bad = append(bad, fmt.Sprintf("%s: %d hit(s), the baseline lists %d; run: ./scripts/lint.sh rust --update-baseline", k, hits[k], n))
		}
	}
	sort.Strings(bad)
	return bad
}

func runClippyRatchet(root, log string, update bool) int {
	hits, err := clippyHits(log)
	if err != nil {
		fmt.Printf("FAIL [clippy-ratchet] %v\n", err)
		return 1
	}
	path := filepath.Join(root, clippyBaselinePath)
	base, err := readClippyBaseline(path)
	if err != nil && (!update || !os.IsNotExist(err)) {
		fmt.Printf("FAIL [clippy-ratchet] %v\n", err)
		return 1
	}
	bad := compareClippy(hits, base)
	if update {
		// An update records fixes. It never accepts a new hit, except when it writes the first baseline.
		for k, n := range hits {
			if base != nil && n > base[k] {
				fmt.Printf("FAIL [clippy-ratchet] not updated: %s has %d hit(s), the baseline allows %d\n", k, n, base[k])
				return 1
			}
		}
		lines := make([]string, 0, len(hits))
		for k, n := range hits {
			lines = append(lines, fmt.Sprintf("%d %s", n, k))
		}
		sort.Slice(lines, func(i, j int) bool {
			_, a, _ := strings.Cut(lines[i], " ")
			_, b, _ := strings.Cut(lines[j], " ")
			return a < b
		})
		if err := os.WriteFile(path, []byte(clippyBaselineHeader+strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			fmt.Printf("FAIL [clippy-ratchet] %v\n", err)
			return 1
		}
		return 0
	}
	for _, m := range bad {
		fmt.Printf("FAIL [clippy-ratchet] %s\n", m)
	}
	return min(len(bad), 1)
}

func runClippyRatchetSelftest() int {
	tmp, err := os.MkdirTemp("", "clippy-ratchet-*")
	if err != nil {
		fmt.Printf("SELFTEST FAIL: rust: %v\n", err)
		return 1
	}
	defer os.RemoveAll(tmp)
	hit := func(start int) string {
		return fmt.Sprintf(`{"reason":"compiler-message","message":{"code":{"code":"clippy::string_slice"},"spans":[{"file_name":"a.rs","byte_start":%d,"byte_end":%d,"is_primary":true}]}}`+"\n", start, start+1)
	}
	const end = `{"reason":"build-finished","success":true}` + "\n"
	log, baseline := filepath.Join(tmp, "log"), filepath.Join(tmp, clippyBaselinePath)
	if err := os.MkdirAll(filepath.Dir(baseline), 0o755); err != nil {
		fmt.Printf("SELFTEST FAIL: rust: %v\n", err)
		return 1
	}
	fails := 0
	for _, c := range []struct {
		name, log, base string
		update          bool
		want            int
	}{
		{"a listed hit passes, and a repeat of it counts once", hit(1) + hit(1) + end, "1 string_slice a.rs\n", false, 0},
		{"a new hit fails", hit(1) + hit(5) + end, "1 string_slice a.rs\n", false, 1},
		{"a fixed hit must leave the baseline", end, "1 string_slice a.rs\n", false, 1},
		{"an update accepts no new hit", hit(1) + hit(5) + end, "1 string_slice a.rs\n", true, 1},
		{"output that stops early fails", hit(1), "1 string_slice a.rs\n", false, 1},
		{"a damaged baseline fails", hit(1) + end, "one string_slice a.rs\n", false, 1},
	} {
		if os.WriteFile(log, []byte(c.log), 0o644) != nil || os.WriteFile(baseline, []byte(c.base), 0o644) != nil {
			fmt.Println("SELFTEST FAIL: rust: cannot write the fixture")
			return 1
		}
		if got := runClippyRatchet(tmp, log, c.update); got != c.want {
			fmt.Printf("SELFTEST FAIL: rust: %s: got %d, want %d\n", c.name, got, c.want)
			fails = 1
		}
	}
	return fails
}
