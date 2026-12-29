package mcp

import (
	"encoding/json"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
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
	opts := memory.RecallOptions{
		Limit:           args.Limit,
		Arch:            archName,
		AllowCampaignID: strings.TrimSpace(args.Campaign),
	}
	if opts.AllowCampaignID == "" {
		opts.AllowCampaignID = strings.TrimSpace(sc.CampaignID)
	}
	if kbScope, kerr := s.kbScope(args.Campaign); kerr == nil {
		opts.HoldoutTask = kbScope.HoldoutTask
		if len(kbScope.ExcludeCardIDs) > 0 {
			opts.ExcludedIDs = make(map[string]bool, len(kbScope.ExcludeCardIDs))
			for k, v := range kbScope.ExcludeCardIDs {
				if v {
					opts.ExcludedIDs[k] = true
				}
			}
		}
	}

	if id := strings.TrimSpace(args.ID); id != "" {
		item, err := mem.ReadItem(id, args.LineOffset, args.MaxLines, opts)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		if item.Layer == "note" {
			_ = mem.RecordLookup("note:" + item.ID)
		} else if item.Layer == "episode" {
			_ = mem.RecordLookup("ep:" + item.ID)
		}
		return wrapToolResult(map[string]any{"item": item}, false)
	}
	if strings.TrimSpace(args.Query) == "" {
		return wrapToolResult(map[string]any{"error": "recall requires query or id"}, true)
	}
	hits, err := mem.RecallWithOptions(args.Query, opts)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if hits == nil {
		hits = []memory.RecallHit{}
	}
	var exposed []string
	for _, h := range hits {
		switch h.Layer {
		case "note":
			exposed = append(exposed, "note:"+h.ID)
		case "episode":
			exposed = append(exposed, "ep:"+h.ID)
		}
	}
	if len(exposed) > 0 {
		// best-effort: a lost search-hit count changes no rank, and the caller still needs its hits
		_ = mem.RecordExposure(exposed...)
	}
	return wrapToolResult(map[string]any{"hits": hits}, false)
}
