package mcp

import (
	"encoding/json"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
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
	if hits == nil {
		hits = []memory.RecallHit{}
	}
	return wrapToolResult(map[string]any{"hits": hits}, false)
}
