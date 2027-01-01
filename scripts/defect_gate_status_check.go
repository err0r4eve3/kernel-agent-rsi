package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var (
	droppedStatusRe = regexp.MustCompile(`\|\|\s*(?:true|:)(?:[\s);]|$)`)
	countRe         = regexp.MustCompile(`\bgrep -c\b[^|]*$`) // it prints 0 and exits with 1 when nothing matches
	shellWaiverRe   = regexp.MustCompile(`# best-effort: \S`)
)

// scanDroppedStatus is D15. After `|| true` a tool that could not run looks like a tool that found nothing, and a gate
// that waits for findings passes.
func (s *classScan) scanDroppedStatus() {
	files, _ := filepath.Glob(filepath.Join(s.rt.root, "scripts", "*.sh")) // the pattern is valid, and Glob reports nothing else
	for _, path := range append(files, filepath.Join(s.rt.root, "Makefile")) {
		raw, err := os.ReadFile(path)
		if os.IsNotExist(err) {
			continue
		}
		name, _ := strings.CutPrefix(filepath.ToSlash(path), filepath.ToSlash(s.rt.root)+"/")
		if err != nil {
			s.hits = append(s.hits, classHit{Check: "D15", Key: name, Pos: name, Text: err.Error()})
			continue
		}
		n, before := 0, ""
		for line := range bytes.Lines(raw) {
			n++
			text := strings.TrimSpace(string(line))
			if !strings.HasPrefix(text, "#") && text != "" {
				s.checked["D15"]++
				at := droppedStatusRe.FindStringIndex(text)
				if at != nil && !countRe.MatchString(text[:at[0]]) && !shellWaiverRe.MatchString(text) && !shellWaiverRe.MatchString(before) {
					s.hits = append(s.hits, classHit{
						Check: "D15", Key: name + " -> " + strings.TrimSpace(text[:at[0]]), Pos: fmt.Sprintf("%s:%d", name, n),
						Text: "a command that could not run looks like one that found nothing",
					})
				}
			}
			before = text
		}
	}
}
