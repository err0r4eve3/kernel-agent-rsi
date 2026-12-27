package harness

import "testing"

func TestSplitOnlyTokensAreCounted(t *testing.T) {
	t.Parallel()
	base := SummarizeCaseMetrics("base", map[int]HarnessCaseMetric{0: {Score: 1, InputTokens: 100}}, 1)
	parsed, err := parseEvalCommandOutput([]byte(`{"score":1,"uncached_input_tokens":900}`))
	if err != nil {
		t.Fatal(err)
	}
	for name, m := range map[string]HarnessCaseMetric{"parsed": parsed, "constructed": {Score: 1, UncachedInputTokens: 900}} {
		cand := SummarizeCaseMetrics("cand", map[int]HarnessCaseMetric{0: m}, 1)
		ok, joint, _ := CheckCandidateEfficiencyGate("cand", base, cand, 1, 1, true)
		if ok || cand.TotalTokens != 900 || cand.TotalInputTokens != 900 || joint.CandidateTokens != 900 || m.TotalTokens() != 900 {
			t.Errorf("%s: allowed=%t total=%d joint=%+v", name, ok, cand.TotalTokens, joint)
		}
	}
}

func TestEvalOutputRejectsBadTokenAccounting(t *testing.T) {
	t.Parallel()
	for name, out := range map[string]string{
		"input disagrees with parts": `{"score":1,"input_tokens":100,"cached_input_tokens":900}`,
		"negative part":              `{"score":1,"input_tokens":100,"cache_creation_tokens":-1}`,
		"negative output":            `{"score":1,"output_tokens":-5}`,
		"verified zero with tokens":  `{"score":1,"zero_tokens_verified":true,"uncached_input_tokens":3}`,
		"multi-line object":          "{\n\"score\":1,\n\"input_tokens\":-1\n}",
	} {
		if m, err := parseEvalCommandOutput([]byte(out)); err == nil {
			t.Errorf("%s: accepted %+v", name, m)
		}
		if name == "multi-line object" {
			continue
		}
		// An earlier good line must not replace a bad final record.
		if m, err := parseEvalCommandOutput([]byte(`{"score":1,"input_tokens":1}` + "\n" + out)); err == nil {
			t.Errorf("%s after a good line: accepted %+v", name, m)
		}
	}
	m, err := parseEvalCommandOutput([]byte(`{"score":1,"input_tokens":6,"uncached_input_tokens":1,"cache_creation_tokens":2,"cached_input_tokens":3}`))
	if err != nil || m.TotalTokens() != 6 || m.Calls != 1 {
		t.Fatalf("consistent split rejected: %+v %v", m, err)
	}
	// Codex and OpenAI usage: the cached part is inside input_tokens and the uncached part is not sent.
	m, err = parseEvalCommandOutput([]byte(`{"score":1,"input_tokens":5000,"cached_input_tokens":4000,"output_tokens":200}`))
	if err != nil || m.TotalTokens() != 5200 || m.UncachedInputTokens != 1000 || m.CacheWeightedTokenUnits() != 1000+400+600 {
		t.Fatalf("codex usage: %+v units=%v err=%v", m, m.CacheWeightedTokenUnits(), err)
	}
	if bad := (HarnessCaseMetric{InputTokens: -1, OutputTokens: 5}); bad.HasTokenAccounting() {
		t.Error("invalid constructed metric counts as accounted")
	}
}
