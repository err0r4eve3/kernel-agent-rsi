package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Trace synthesizes a cross-layer W3C span bundle (campaign -> submission -> scheduler -> probe/exemplar -> gateway)
// and serializes it as OTLP JSON, Chrome/Perfetto Trace JSON, or a compact summary.
func (s *CampaignService) Trace(ctx context.Context, campaignID, format string) (store.CampaignTraceBundle, []byte, error) {
	db, err := s.openDBReadOnly()
	if err != nil {
		db, err = s.openDB()
		if err != nil {
			return store.CampaignTraceBundle{}, nil, err
		}
	}
	defer db.Close()

	if strings.TrimSpace(campaignID) == "" {
		ids, lerr := db.ListCampaignIDs(ctx)
		if lerr != nil || len(ids) == 0 {
			return store.CampaignTraceBundle{}, nil, fmt.Errorf("no campaigns found in %s", s.Root)
		}
		campaignID = ids[len(ids)-1]
	}

	gwPath := filepath.Join(s.Root, campaignID, "sessions", "gateway_audit.jsonl")
	if _, serr := os.Stat(gwPath); serr != nil {
		alt := filepath.Join(s.Root, campaignID, "gateway_audit.jsonl")
		if _, aerr := os.Stat(alt); aerr == nil {
			gwPath = alt
		}
	}

	bundle, err := db.BuildCampaignTrace(ctx, campaignID, gwPath)
	if err != nil {
		return store.CampaignTraceBundle{}, nil, err
	}

	var raw []byte
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "", "otlp":
		raw, err = bundle.MarshalOTLPJSON()
	case "chrome", "perfetto":
		raw, err = bundle.MarshalChromeTraceJSON()
	case "summary":
		raw, err = json.MarshalIndent(bundle.Summary, "", "  ")
	default:
		return store.CampaignTraceBundle{}, nil, fmt.Errorf("unsupported trace format %q (want otlp|chrome|summary)", format)
	}
	if err != nil {
		return store.CampaignTraceBundle{}, nil, err
	}
	return bundle, raw, nil
}
