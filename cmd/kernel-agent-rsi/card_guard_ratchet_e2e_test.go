package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// One process submits, a worker process settles and evicts, and later processes search. Each reads only what the one
// before it stored.
func TestEvictionAndCardGuardsHoldAcrossProcesses(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)
	for id, guard := range map[string]string{"guard-fits": "backend == 'cuda'", "guard-excludes": "backend == 'rocm'", "last-try": "backend == 'cuda'"} {
		f.write("mykb/"+id+".md", "---\nid: "+id+"\ntitle: "+id+"\ntags: [tiling]\nbackend: generic\nwhen_guard: \""+guard+"\"\n---\n# "+id+"\nbase tiling kernel fusion.\n")
	}
	searchCards := func() string {
		t.Helper()
		cmd := f.command("kb", "search", "tiling", "--limit", "10")
		cmd.Env = append(cmd.Env, "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN_ROOT="+f.root, "KARSI_CAMPAIGN=c1")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("kb search: %v\n%s", err, out)
		}
		return string(out)
	}
	before := searchCards()
	if !strings.Contains(before, "guard-fits") || !strings.Contains(before, "last-try") || strings.Contains(before, "guard-excludes") {
		t.Fatalf("search on sm_89 before the eviction: %s", before)
	}

	// Nine passes, then ten failures. The next failure is trial 20, the first one at which the rule may evict.
	card := rsi.RatchetItem{ID: "last-try"}
	for i := range rsi.DefaultRatchetMinTrials - 1 {
		card.AddOutcome(i < 9)
	}
	pool, err := json.Marshal([]rsi.RatchetItem{card})
	if err != nil {
		t.Fatal(err)
	}
	rsiDir := store.RSIDir(f.root)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(store.RatchetPoolPath(rsiDir), pool, 0o644); err != nil {
		t.Fatal(err)
	}
	var rep search.SubmissionReply
	f.run(&rep, "submit", "--campaign", "c1", "--path", f.write("cand.c", kernelSource(80, "/* wrong_result */")), "--parent", "root",
		"--family", "tiling", "--evidence-refs", "kb:last-try", "--wait")
	if !strings.Contains(string(rep.Result), "INCORRECT") {
		t.Fatalf("submission: %+v result %s", rep, rep.Result)
	}

	if after := searchCards(); strings.Contains(after, "last-try") || !strings.Contains(after, "guard-fits") {
		t.Errorf("search after the eviction: %s", after)
	}
	db, err := store.Open(store.CampaignsDBPath(f.root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	evs, err := db.ListRSIEvents(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	for _, ev := range evs {
		var detail struct {
			Rule   string             `json:"rule"`
			Shadow *rsi.RatchetShadow `json:"shadow"`
		}
		if ev.Kind == "evict" && strings.Contains(ev.SubjectID, "last-try") {
			if err := json.Unmarshal([]byte(ev.Detail), &detail); err != nil || detail.Rule == "" || detail.Shadow == nil ||
				detail.Shadow.Trials != rsi.DefaultRatchetMinTrials || detail.Shadow.Unavailable != "" {
				t.Errorf("event %s err=%v, want the rule and the shadow verdict", ev.Detail, err)
			}
			return
		}
	}
	t.Errorf("no eviction event in %+v", evs)
}
