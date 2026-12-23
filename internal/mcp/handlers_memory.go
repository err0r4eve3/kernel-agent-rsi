package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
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

func (s *Server) toolNoteWrite(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	if s.Memory.DreamOnlyNotes() {
		return wrapToolResult(map[string]any{
			"error": "note_write is disabled by store policy (note_writer=dream); use episode_append with kind=remember and consolidate via offline dream",
		}, true)
	}
	var args struct {
		Slug          string `json:"slug"`
		Content       string `json:"content"`
		StrictSources bool   `json:"strict_sources"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Memory.WriteNote(args.Slug, args.Content, verify.MemoryLintConfig{StrictSources: args.StrictSources})
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error(), "lint": rep}, true)
	}
	return wrapToolResult(map[string]any{"saved": true, "lint": rep}, false)
}

func (s *Server) toolEpisodeAppend(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	var args struct {
		ID      string `json:"id"`
		Kind    string `json:"kind"`
		Family  string `json:"family"`
		Verdict string `json:"verdict"`
		Summary string `json:"summary"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if args.ID == "" {
		args.ID = fmt.Sprintf("ep-%d", time.Now().UTC().UnixNano())
	}
	if args.Kind == "" {
		args.Kind = "experiment"
	}
	ep, err := s.Memory.AppendEpisode(memory.EpisodeInput{
		ID:      args.ID,
		Kind:    args.Kind,
		Family:  args.Family,
		Verdict: args.Verdict,
		Summary: args.Summary,
		Content: args.Content,
	})
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(map[string]any{
		"saved":          true,
		"id":             ep.ID,
		"sha256":         ep.SHA256,
		"redacted_count": ep.RedactedCount,
	}, false)
}

func (s *Server) toolArchiveDiff(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	var args struct {
		IDA string `json:"id_a"`
		IDB string `json:"id_b"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	d, err := s.Memory.DiffEpisodes(args.IDA, args.IDB)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(map[string]any{"diff": d}, false)
}

func (s *Server) toolClosedIndex(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	var args memory.ClosedIndexOptions
	if len(argsRaw) > 0 {
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
	}
	if err := s.confine(&args.LedgerTSV); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Memory.ClosedIndex(args)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolMixedEffects() map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	hits, err := s.Memory.FindMixedEffects()
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(map[string]any{"mixed_effects": hits}, false)
}

func (s *Server) toolExportRLVR(argsRaw json.RawMessage) map[string]any {
	if s.Memory == nil {
		return wrapToolResult(map[string]any{"error": "memory store not configured"}, true)
	}
	var args struct {
		OutPath               string `json:"out_path"`
		OracleVersion         string `json:"oracle_version"`
		DropZeroVarianceGroup bool   `json:"drop_zero_variance_group"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if err := s.confine(&args.OutPath); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	sum, err := s.Memory.ExportRLVR(memory.RLVRExportOptions{
		OutPath:               args.OutPath,
		OracleVersion:         args.OracleVersion,
		DropZeroVarianceGroup: args.DropZeroVarianceGroup,
		IncludeSources:        true,
	})
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(sum, false)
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
