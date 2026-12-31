package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// costlyHarness adds 30 us for every line that says costly.
func costlyHarness(f *campaignFixture) {
	f.write("harness.sh", strings.Replace(harnessScript, `  sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.1, \1.2, \1.1]/p' "$src" ;;`,
		`  n=$(sed -n 's/.*latency_us = \([0-9]*\).*/\1/p' "$src"); n=$((n + 30 * $(grep -c costly "$src")))
  echo "[$n.0, $n.1, $n.2, $n.1]" ;;
profile) if grep -q no_profile "$src"; then exit 1; fi; echo "hot loop of $(grep -c costly "$src") costly lines" ;;`, 1))
	f.cfg = f.write("config.json", `{"cases":[1],"timing_mode":"warm","paired_procs":3,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false,`+
		`"profile_cmd":["`+filepath.Join(f.dir, "harness.sh")+`","profile","{source}"]}`)
}

// The budget is spent, and the best kernel holds a change that slows it down. The re-test removes this change,
// confirms the pruned kernel, and the export delivers exactly that source.
func TestFinishRemovesAHarmfulChange(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	costlyHarness(f)
	f.start("--max-submissions", "1")
	var won search.ScoreOutcome
	sub := f.judged(&won, kernelSource(40, "a += 1; /* costly */"), "score", "root", "tiling")
	if !won.Accepted || !sub.Budget.Exhausted {
		t.Fatalf("score: %+v %+v", won, sub.Budget)
	}
	if !strings.Contains(won.Profile, "[profile_cmd] hot loop of 1 costly") || strings.Contains(won.Evidence, "hot loop") {
		t.Errorf("profile of the new best kernel: %q, evidence %q", won.Profile, won.Evidence)
	}
	var next search.CampaignNextView
	f.run(&next, "next")
	if next.Parent.ID != sub.ID || next.Parent.Profile != won.Profile {
		t.Errorf("campaign_next must repeat the profile: %+v", next.Parent)
	}

	var rep search.CampaignReport
	f.run(&rep, "finish")
	c := rep.Champion
	if rep.State != "closed" || c == nil || c.Verdict != "CONFIRMED" || c.PrunedFrom != sub.ID || c.Champion == sub.ID || c.GainPct < 55 {
		t.Fatalf("report: %+v champion %+v", rep, c)
	}
	if a := c.Ablation; a == nil || a.Removed != 1 || a.Hunks != 2 || a.Skipped != "" {
		t.Errorf("ablation: %+v", c.Ablation)
	}
	out := filepath.Join(f.dir, "out.c")
	var exp search.CampaignExportReply
	f.run(&exp, "export", "--campaign", "c1", "--out", out)
	if b, err := os.ReadFile(out); err != nil || strings.Contains(string(b), "costly") || !strings.Contains(string(b), "latency_us = 40") {
		t.Errorf("exported: %v\n%s", err, b)
	}

	// A source that changed after the re-test must not leave the ledger.
	if err := os.Chmod(c.SourcePath, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(c.SourcePath, []byte("forged"), 0o644); err != nil {
		t.Fatal(err)
	}
	bad := filepath.Join(f.dir, "bad.c")
	if err := f.try(&exp, "export", "--campaign", "c1", "--out", bad); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Errorf("exported a changed source: %v", err)
	}
	if _, err := os.Stat(bad); err == nil {
		t.Error("the refused export left a file")
	}
}

func TestFinishSaysWhyItRemovedNothing(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	costlyHarness(f)
	f.start("--max-submissions", "1")
	var won search.ScoreOutcome
	sub := f.judged(&won, strings.Replace(kernelSource(40, ""), "return a", "return /* no_profile */ a", 1), "score", "root", "tiling")
	if !won.Accepted || !strings.Contains(won.Profile, "not available: ") {
		t.Fatalf("a failed profile must not change the verdict: %+v", won)
	}
	var rep search.CampaignReport
	f.run(&rep, "finish")
	if c := rep.Champion; c == nil || c.Verdict != "CONFIRMED" || c.Champion != sub.ID || c.PrunedFrom != "" || c.Ablation == nil || c.Ablation.Removed != 0 {
		t.Fatalf("report: %+v", rep.Champion)
	}

	g := newCampaignFixture(t)
	g.start("--max-submissions", "1")
	sub = g.judged(&won, kernelSource(40, ""), "score", "root", "tiling")
	g.run(&rep, "finish")
	if c := rep.Champion; c == nil || c.Verdict != "CONFIRMED" || c.Champion != sub.ID || c.Ablation == nil || c.Ablation.Skipped != "fewer than 2 separate changes" {
		t.Fatalf("report: %+v", rep.Champion)
	}
}

// The faster kernel fails its timing without the second change. That says nothing about what the change is worth.
func TestAblationReportsAFailedMeasurementAsUnknown(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.write("harness.sh", strings.Replace(harnessScript, "bench)", `bench) if grep -q "latency_us = 40" "$src" && ! grep -q "a += 1" "$src"; then exit 1; fi;`, 1))
	f.start("--max-submissions", "1")
	var won search.ScoreOutcome
	f.judged(&won, kernelSource(40, "a += 1;"), "score", "root", "tiling")
	var rep search.CampaignReport
	f.run(&rep, "finish")
	if rep.Champion == nil || rep.Champion.Ablation == nil {
		t.Fatalf("report: %+v champion %+v", rep, rep.Champion)
	}
	unknown := 0
	for _, h := range rep.Champion.Ablation.Details {
		if (h.MarginalGainPct == nil) != (h.Unmeasured != "") {
			t.Errorf("a hunk needs either a gain or a reason: %+v", h)
		}
		if h.MarginalGainPct == nil {
			unknown++
		}
	}
	if unknown != 1 {
		t.Fatalf("want exactly one unknown gain: %+v", rep.Champion.Ablation)
	}
}

func TestAblationsKeepTheStopHookPatient(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.cfg = f.write("config.json", `{"cases":[1],"timing_mode":"warm","paired_procs":4,"paired_samples":2,"flush_bytes":1024,"adaptive_t2":false}`)
	f.start("--max-submissions", "2")
	if err := os.MkdirAll(filepath.Join(f.root, "c1", "sessions"), 0o755); err != nil {
		t.Fatal(err)
	}
	blocks := func() bool {
		cmd := f.command("campaign", "hook", "--root", f.root, "--campaign", "c1")
		cmd.Stdin = strings.NewReader(`{"hook_event_name":"Stop"}`)
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		return strings.Contains(string(out), `"decision": "block"`)
	}
	for i, want := range []bool{true, true, false} {
		if got := blocks(); got != want {
			t.Fatalf("stop %d: blocked=%t, want %t: an agent without a submission is sent back twice and then released", i+1, got, want)
		}
	}
	var abl search.AblationOutcome
	sub := f.judged(&abl, kernelSource(80, "a += 1;"), "ablate", "root", "")
	if sub.Budget.SubmissionsUsed != 0 || sub.Budget.FreeAblations != 1 || sub.Budget.Progress() != 1 {
		t.Errorf("budget: %+v", sub.Budget)
	}
	if abl.Pairs != 4 || !abl.Resolved {
		t.Errorf("ablation: %+v", abl)
	}
	if !blocks() {
		t.Error("a free ablation is work and must renew the patience of the hook")
	}
}

// A second re-test after a pruned kernel was confirmed must keep the gain with the pruned source, and not credit
// it to the submission that still holds the harmful change.
func TestSecondRetestKeepsThePrunedKernel(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	costlyHarness(f)
	f.start("--max-submissions", "4")
	var won search.ScoreOutcome
	sub := f.judged(&won, kernelSource(40, "a += 1; /* costly */"), "score", "root", "tiling")
	if !won.Accepted {
		t.Fatalf("score: %+v", won)
	}
	var rep search.CampaignReport
	f.run(&rep, "finish")
	if rep.Champion == nil || rep.Champion.PrunedFrom != sub.ID {
		t.Fatalf("first re-test: %+v", rep.Champion)
	}
	first := *rep.Champion
	// Reopen, as if the client had died before it closed the campaign.
	db, err := store.Open(filepath.Join(f.root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`UPDATE campaigns SET state = 'active', close_reason = NULL`); err != nil {
		t.Fatal(err)
	}
	db.Close()
	// This one looks better than the first submission, but not better than its pruned kernel.
	var next search.CampaignNextView
	f.run(&next, "next")
	if next.Parent.ID != first.Champion || next.Parent.SourcePath != first.SourcePath || next.Parent.Profile == "" {
		t.Fatalf("the pruned kernel must be the next parent: %+v", next.Parent)
	}
	f.judged(&won, kernelSource(60, "a += 3;"), "score", "root", "fusion")
	if !won.Accepted {
		t.Fatalf("second score: %+v", won)
	}
	f.run(&rep, "finish")
	if c := rep.Champion; c == nil || c.Champion != first.Champion || c.SourceSHA != first.SourceSHA || c.GainPct != first.GainPct {
		t.Fatalf("second re-test: %+v, want %+v", c, first)
	}
	out := filepath.Join(f.dir, "out.c")
	var exp search.CampaignExportReply
	f.run(&exp, "export", "--campaign", "c1", "--out", out)
	if b, err := os.ReadFile(out); err != nil || strings.Contains(string(b), "costly") {
		t.Errorf("exported the harmful change: %v\n%s", err, b)
	}
}
