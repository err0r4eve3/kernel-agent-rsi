package mcp

import (
	"cmp"
	"encoding/json"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *Server) toolRecall(argsRaw json.RawMessage) map[string]any {
	var args struct {
		Query      string `json:"query"`
		ID         string `json:"id"`
		LineOffset int    `json:"line_offset"`
		MaxLines   int    `json:"max_lines"`
		Limit      int    `json:"limit"`
		Campaign   string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if strings.TrimSpace(args.ID) == "" && strings.TrimSpace(args.Query) == "" {
		return wrapToolResult(map[string]any{"error": "recall requires query or id"}, true)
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
	holdout := ""
	var excluded map[string]bool
	var guardState *verify.GuardState
	if kbScope, kerr := s.kbScope(args.Campaign); kerr == nil {
		holdout = kbScope.HoldoutTask
		excluded = kbScope.ExcludeCardIDs
		guardState = kbScope.GuardState
	}
	opts := memory.BuildRecallOptions(
		args.Limit,
		archName,
		cmp.Or(strings.TrimSpace(args.Campaign), strings.TrimSpace(sc.CampaignID)),
		holdout,
		excluded,
	)
	opts.GuardState = cmp.Or(guardState, opts.GuardState)
	item, hits, err := mem.ExecuteScopedRecall(args.ID, args.Query, args.LineOffset, args.MaxLines, opts)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if item != nil {
		return wrapToolResult(map[string]any{"item": item}, false)
	}
	return wrapToolResult(map[string]any{"hits": hits}, false)
}
