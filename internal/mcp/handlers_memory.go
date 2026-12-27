package mcp

import (
	"encoding/json"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

func (s *Server) toolRecall(argsRaw json.RawMessage) map[string]any {
	var args struct {
		Query    string `json:"query"`
		Limit    int    `json:"limit"`
		Campaign string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	sc, err := s.scope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	mem, closeMem, err := s.memoryFor(sc)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	defer closeMem()
	if mem == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	archName := ""
	if sc.ArchSpec != nil {
		archName = sc.ArchSpec.Name
	}
	hits, err := mem.RecallForArch(args.Query, args.Limit, archName)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if hits == nil {
		hits = []memory.RecallHit{}
	}
	return wrapToolResult(map[string]any{"hits": hits}, false)
}
