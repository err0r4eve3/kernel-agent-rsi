package memory

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// BuildRecallOptions constructs scoped RecallOptions from campaign arch, holdout task, and KB/ratchet exclusions.
func BuildRecallOptions(limit int, arch, allowCampaignID, holdoutTask string, excludeIDs map[string]bool) RecallOptions {
	opts := RecallOptions{
		Limit:           limit,
		Arch:            strings.TrimSpace(arch),
		HoldoutTask:     strings.TrimSpace(holdoutTask),
		AllowCampaignID: strings.TrimSpace(allowCampaignID),
		GuardState:      verify.GuardStateForArch(arch),
	}
	if len(excludeIDs) > 0 {
		opts.ExcludedIDs = make(map[string]bool, len(excludeIDs))
		for k, v := range excludeIDs {
			if v {
				opts.ExcludedIDs[k] = true
			}
		}
	}
	return opts
}

// ExecuteScopedRecall performs either a bounded line-range read by ID (recording lookup utility)
// or a scoped search by query (recording search-hit exposure), unifying MCP and CLI recall behavior.
func (s *Store) ExecuteScopedRecall(id, query string, lineOffset, maxLines int, opts RecallOptions) (*MemoryReadResult, []RecallHit, error) {
	if s == nil {
		return nil, nil, errors.New("memory store not configured")
	}
	if cleanID := strings.TrimSpace(id); cleanID != "" {
		item, err := s.ReadItem(cleanID, lineOffset, maxLines, opts)
		if err != nil {
			return nil, nil, err
		}
		switch item.Layer {
		case "note":
			// best-effort: a lost lookup count changes no rank, and the caller still needs its item
			_ = s.RecordLookup("note:" + item.ID)
		case "episode":
			// best-effort: a lost lookup count changes no rank, and the caller still needs its item
			_ = s.RecordLookup("ep:" + item.ID)
		}
		return &item, nil, nil
	}
	hits, err := s.RecallWithOptions(query, opts)
	if err != nil {
		return nil, nil, err
	}
	if hits == nil {
		hits = []RecallHit{}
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
		_ = s.RecordExposure(exposed...)
	}
	return nil, hits, nil
}

// ArchiveHardwareEvidence persists raw benchmark evidence as an L2 episode when episodeID is empty
// and rawEvidence is non-empty, unifying MCP hw_record and CLI hw record provenance storage.
func (s *Store) ArchiveHardwareEvidence(episodeID, rawEvidence, summary string) (string, error) {
	epID := strings.TrimSpace(episodeID)
	if epID != "" || strings.TrimSpace(rawEvidence) == "" {
		return epID, nil
	}
	if s == nil {
		return "", errors.New("memory store not configured")
	}
	sum := strings.TrimSpace(summary)
	if sum == "" {
		sum = "hardware benchmark evidence"
	}
	ep, err := s.AppendEpisode(EpisodeInput{
		ID:      fmt.Sprintf("hw-%d", time.Now().UTC().UnixNano()),
		Kind:    "benchmark",
		Summary: sum,
		Content: rawEvidence,
	})
	if err != nil {
		return "", err
	}
	return ep.ID, nil
}
