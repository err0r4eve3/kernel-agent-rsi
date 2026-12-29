package datarsi

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestAgentStallComparesTheLongestGapWithTheOthers(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name string
		gaps []float64 // sorted
		want bool
	}{
		{"none", nil, false},
		{"one gap of 381 s (campaign w4-dsa)", []float64{381}, true},
		{"one short gap", []float64{120}, false},
		{"two gaps, one long", []float64{20, 381}, true},
		{"evenly slow", []float64{200, 220, 250}, false},
		{"always above the hard limit", []float64{400, 410, 430}, true},
	} {
		if got := isAgentStallOutlier(tc.gaps); got != tc.want {
			t.Errorf("%s: stall=%v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestSpeedupOverstatement(t *testing.T) {
	t.Parallel()
	pct := func(speedup float64) float64 { return 100 * (1 - 1/speedup) }
	if d := SpeedupOverstatementPct(pct(5.575), pct(4.52)); d < 23 || d > 24 { // campaign w4-dsa
		t.Fatalf("5.575x against 4.52x: overstatement=%.2f%%, want about 23.3%%", d)
	}
	if d := SpeedupOverstatementPct(pct(5.43), pct(5.54)); d >= 0 {
		t.Fatalf("a re-test above the search must be negative, got %.2f%%", d)
	}
}

func TestSessionTokensPreferTheGatewayOnlyWhenTheJournalSaysSo(t *testing.T) {
	t.Parallel()
	log := filepath.Join(t.TempDir(), "001.log")
	if err := os.WriteFile(log, []byte(`{"type":"result","usage":{"input_tokens":10,"output_tokens":1}}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	usage := json.RawMessage(`{"input_tokens":70,"output_tokens":7}`)
	if got := (SessionRecord{Log: log, Usage: usage}).Tokens(); got.UncachedInputTokens != 10 {
		t.Fatalf("without a source the agent log wins: %+v", got)
	}
	got := (SessionRecord{Log: log, Usage: usage, UsageSource: UsageSourceGateway, Requests: 4}).Tokens()
	if got.UncachedInputTokens != 70 || got.APICalls != 4 {
		t.Fatalf("the gateway count must win: %+v", got)
	}
}
