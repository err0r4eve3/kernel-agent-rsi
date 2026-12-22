package search

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

// Replies recorded from deepseek-v4.1-flash on 2026-12-22: the endpoint accepts json_schema with
// HTTP 200 and returns valid JSON whose keys are corrupted, so no action survives parsing.
const corruptedGuidedReply = `{"hypothesis":"process two tokens","family':'load-width'":"","target_cases':[6,10],"  :"","edits:[{"  :":"  }`

func TestCorruptedGuidedReplyFallsBackAndDisablesSchema(t *testing.T) {
	for _, plan := range []bool{false, true} {
		var constrained, free int
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			content := corruptedGuidedReply
			if body["response_format"] != nil || body["guided_json"] != nil {
				constrained++
			} else {
				free++
				content = `{"hypothesis":"h","edits":[{"search":"a","replace":"b"}],"steps":[{"step_id":"s1","instruction":"do it"}]}`
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{"message": map[string]any{"content": content}, "finish_reason": "stop"}},
				"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
			})
		}))
		p := &OpenAICompatProposer{BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, GuidedJSON: true}
		req := ProposalRequest{Messages: []ChatMessage{{Role: "user", Content: "x"}}}
		for turn := 0; turn < 2; turn++ {
			inputTokens := 0
			var err error
			if plan {
				var out ExecutionPlan
				out, err = p.Plan(context.Background(), req, 3, "", nil)
				inputTokens = out.InputTokens
			} else {
				var out ProposalResponse
				out, err = p.Propose(context.Background(), req)
				inputTokens = out.InputTokens
			}
			if err != nil {
				t.Fatalf("plan=%v turn %d: %v", plan, turn, err)
			}
			if want := 20 - 10*turn; inputTokens != want {
				t.Errorf("plan=%v turn %d: input tokens %d, want %d (both attempts must be charged)", plan, turn, inputTokens, want)
			}
		}
		srv.Close()
		if constrained != 1 || free != 2 {
			t.Fatalf("plan=%v: constrained=%d free=%d, want 1 and 2", plan, constrained, free)
		}
	}
}
