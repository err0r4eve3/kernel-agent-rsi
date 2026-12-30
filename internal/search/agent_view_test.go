package search

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func wire(t *testing.T, v tools.AgentViewer) (string, map[string]any) {
	t.Helper()
	b, err := tools.MarshalPlain(v.AgentView())
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return string(b), m
}

const passingQuick = `{"all_cases":true,"subset_only":false,"passed":true,"verdict":"PASS_FASTER","case_us":"1:9us 2:8us","speedups":"1:1.1x 2:1.2x",` +
	`"geomean_speedup":1.15,"objective_speedup":1.15,"weighted_sol":0.5,"weighted_sol_pct":50,"gate":{"all_correct":true},` +
	`"buckets":[{"bucket":"B0","weighted_sol":0.5,"sol_pct":50}],"worst_cases":[{"id":1,"correct":true,"us":9,"gpu_event_us":9,"speedup":1.1}]}`

func TestAgentViewSaysEachFactOnce(t *testing.T) {
	t.Parallel()
	full := SubmissionReply{
		SubmissionView: SubmissionView{ID: "s2", ParentID: "s1", SourceSHA256: "abc", Hypothesis: "mine", Result: json.RawMessage(passingQuick)},
		NextState:      &SubmissionNextState{ParentID: "s1", ParentPath: "/r/sources/a.c", RoutedTier: "fast", ArchivePivot: &ArchivePivotSuggestion{ParentID: "s0", SourcePath: "/r/sources/b.c", Why: "stale line"}},
		NextStep:       "Pivot to parent=s0 (stale line).",
		Budget:         CampaignBudget{WallSecondsUsed: 4, RawWallSeconds: 4},
	}
	before, _ := json.Marshal(full)
	text, m := wire(t, full)
	for _, gone := range []string{"/r/sources/", "abc", "mine", "gate", "worst_cases", "subset_only", "geomean_speedup", `"weighted_sol":`, "raw_wall_seconds"} {
		if strings.Contains(text, gone) {
			t.Errorf("%s is still in %s", gone, text)
		}
	}
	res := m["result"].(map[string]any)
	if res["objective_speedup"] != 1.15 || res["case_us"] == nil || res["speedups"] == nil || res["verdict"] != "PASS_FASTER" {
		t.Errorf("a fact is lost: %v", res)
	}
	if strings.Count(text, "stale line") != 1 {
		t.Errorf("the reason of the pivot must be there once: %s", text)
	}
	if after, _ := json.Marshal(full); string(after) != string(before) {
		t.Error("the view changed the reply that it was made from")
	}
	// The path is news when the campaign moved on to another parent.
	full.NextState.ParentID = "s2"
	if text, _ := wire(t, full); !strings.Contains(text, "/r/sources/a.c") {
		t.Errorf("the path of the new parent is missing: %s", text)
	}
}

// What an agent needs to repair a kernel stays, and so does every row that a hint tells it to read.
func TestAgentViewKeepsFailures(t *testing.T) {
	t.Parallel()
	for _, change := range [][2]string{
		{`"correct":true`, `"correct":false`},
		{`"passed":true`, `"passed":false`},
		{"PASS_FASTER", "PASS_SLOWER_ON_TAIL"},
		{`"id":1`, `"id":1,"n_spills":3`},
	} {
		raw := strings.Replace(passingQuick, change[0], change[1], 1)
		if change[0] == `"correct":true` { // of the row, and the case did not pass then
			raw = strings.Replace(raw, `"passed":true`, `"passed":false`, 1)
		}
		if got := string(agentResult(json.RawMessage(raw))); !strings.Contains(got, `"worst_cases":[{`) {
			t.Errorf("%s: the case row is missing: %s", change[1], got)
		}
	}
	for _, raw := range []string{"", "not json", `{"verdict":"COMPILE_ERROR","diagnostic":"x"}`} {
		if got := string(agentResult(json.RawMessage(raw))); got != raw {
			t.Errorf("%q became %q", raw, got)
		}
	}
}

func TestAgentViewOfNextNamesCasesByID(t *testing.T) {
	t.Parallel()
	row := CampaignCase{Case: 7}
	_, m := wire(t, CampaignNextView{
		Cases: []CampaignCase{row}, LaggingCases: []CampaignCase{row}, Recent: []SubmissionView{{ID: "s1", SourceSHA256: "abc"}},
		BehavioralRubrics: []rsi.BehavioralRubric{{ID: "r", Behavior: "b", Applicability: "a", Boundary: "c", EvidenceIDs: strings.Split("1 2 3 4 5 6", " ")}},
	})
	if !reflect.DeepEqual(m["lagging_cases"], []any{7.0}) {
		t.Errorf("lagging_cases: %v", m["lagging_cases"])
	}
	want := map[string]any{"id": "r", "behavior": "b", "boundary": "c", "evidence_ids": []any{"3", "4", "5", "6"}}
	if got := m["behavioral_rubrics"].([]any)[0]; !reflect.DeepEqual(got, want) {
		t.Errorf("rubric: %v", got)
	}
}

func TestPlainJSONKeepsTheText(t *testing.T) {
	t.Parallel()
	for _, s := range []string{"a < b && c > d", `literal \u003c stays`, `\\u003c`, "tab\t\"q\" é \x01"} {
		raw, err := json.Marshal(map[string]string{"s": s})
		if err != nil {
			t.Fatal(err)
		}
		var back map[string]string
		if err := json.Unmarshal(plainJSON(raw), &back); err != nil || back["s"] != s {
			t.Errorf("%q came back as %q (%v)", s, back["s"], err)
		}
	}
	if got := string(plainJSON(json.RawMessage(`"\u003cstddef.h\u003e"`))); got != `"<stddef.h>"` {
		t.Errorf("got %s", got)
	}
}
