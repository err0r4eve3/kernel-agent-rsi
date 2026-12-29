package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The hypothesis of a confirmed candidate must reach the first screen of a later campaign on another task.
// Mid-campaign gains are unconfirmed, so only a real finish with its fresh-seed re-test exercises this path.
func TestConfirmedHypothesisReachesNextCampaign(t *testing.T) {
	for _, purpose := range []string{"score", "quick"} { // finish promotes a quick winner by itself
		t.Run(purpose, func(t *testing.T) {
			t.Parallel()
			f := newCampaignFixture(t)
			f.start()
			const technique = "split_value_dim_blocks to drop the spill"
			var sub, rep map[string]any
			f.run(&sub, "submit", "--path", f.write("fast.c", kernelSource(40, "")), "--parent", "root", "--purpose", purpose,
				"--family", "vectorize", "--hypothesis", technique, "--wait", "30")
			f.run(&rep, "finish", "--wait", "30")

			// The host's architecture is part of the name.
			names, err := filepath.Glob(filepath.Join(f.root, "memory", "notes", "family-*vectorize.md"))
			if err != nil || len(names) != 1 {
				t.Fatalf("want one vectorize note, got %v %v", names, err)
			}
			raw, err := os.ReadFile(names[0])
			if err != nil {
				t.Fatal(err)
			}
			_, gains, ok := strings.Cut(string(raw), "## Verified Gains")
			gains, _, _ = strings.Cut(gains, "\n## ")
			if !ok || !strings.Contains(gains, technique) {
				t.Fatalf("confirmed technique missing from Verified Gains:\n%s", raw)
			}

			var next map[string]any
			f.run(&next, "start", "--campaign", "c2", "--baseline", f.write("other_op.c", kernelSource(100, "")), "--adapter-spec", f.spec, "--config", f.cfg)
			f.run(&next, "next", "--campaign", "c2")
			routes, _ := next["memory_routes"].([]any)
			found := false
			for _, r := range routes {
				s, _ := r.(string)
				found = found || strings.Contains(s, technique)
			}
			if !found {
				t.Fatalf("technique missing from memory_routes: %v", routes)
			}
			var out any
			f.run(&out, "finish", "--campaign", "c2", "--abandon")
		})
	}
}
