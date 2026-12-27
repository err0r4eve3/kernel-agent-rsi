package mcp

import (
	"context"
	"encoding/json"
)

func (s *Server) toolRecall(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	var args struct {
		Query string `json:"query"`
		Limit int    `json:"limit"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	hits, err := s.Memory.Recall(args.Query, args.Limit)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(map[string]any{"hits": hits}, false)
}

func (s *Server) toolHWGet(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	res := s.sharedToolRegistry("", "").Dispatch(context.Background(), "hw_get", argsRaw)
	if !res.OK {
		return wrapToolResult(map[string]any{"error": res.RawJSON}, true)
	}
	return map[string]any{
		"isError": false,
		"content": []map[string]any{{"type": "text", "text": res.RawJSON}},
	}
}

func (s *Server) toolHWRecord(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	res := s.sharedToolRegistry("", "").Dispatch(context.Background(), "hw_record", argsRaw)
	if !res.OK {
		return wrapToolResult(map[string]any{"error": res.RawJSON}, true)
	}
	return map[string]any{
		"isError": false,
		"content": []map[string]any{{"type": "text", "text": res.RawJSON}},
	}
}
