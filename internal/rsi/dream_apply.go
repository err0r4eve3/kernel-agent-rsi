package rsi

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// DreamApplyConfig configures the single unified Dream -> Gate -> Apply orchestration path.
type DreamApplyConfig struct {
	RunID                   string
	RSIDir                  string // optional <root>/rsi directory holding ratchet_pool.json
	Cases                   []ReplayCase
	RequireNoMemoryFail     bool
	OnlyIfWatermarkAdvanced bool
	AcquireLock             bool
}

// DreamApplyResult captures every receipt and RSI history event from one DreamGateApply run.
type DreamApplyResult struct {
	Skipped    bool             `json:"Skipped"`
	SkipReason string           `json:"SkipReason"`
	Dream      DreamResult      `json:"Dream"`
	Gate       *GateReceipt     `json:"Gate"`
	Applied    bool             `json:"Applied"`
	Watermark  DreamWatermark   `json:"Watermark"`
	Events     []store.RSIEvent `json:"Events"`
}

// BuildRatchetItemsFromUsage merges note usage stats (real Trials/Passes) with optional
// ratchet_pool.json entries so Dream's Gate enforces empirical negative-contribution eviction.
func BuildRatchetItemsFromUsage(st *memory.Store, rsiDir string) ([]RatchetItem, error) {
	byID := make(map[string]RatchetItem)
	if st != nil {
		stats, err := st.UsageStats()
		if err != nil {
			return nil, err
		}
		for k, us := range stats {
			if !strings.HasPrefix(k, "note:") {
				continue
			}
			id := strings.TrimSuffix(strings.TrimPrefix(k, "note:"), ".md")
			if id == "" {
				continue
			}
			trials := us.HelpfulCount + us.HarmfulCount
			byID[id] = RatchetItem{
				ID:          id,
				Trials:      trials,
				Passes:      us.HelpfulCount,
				LastUpdated: us.LastUsedAt,
			}
		}
	}
	if strings.TrimSpace(rsiDir) != "" {
		b, err := os.ReadFile(store.RatchetPoolPath(rsiDir))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		var pool []RatchetItem
		if len(strings.TrimSpace(string(b))) > 0 {
			if err := json.Unmarshal(b, &pool); err != nil {
				return nil, fmt.Errorf("parse %s: %w", store.RatchetPoolPath(rsiDir), err)
			}
		}
		for _, it := range pool {
			if !strings.HasPrefix(it.ID, "note:") {
				continue
			}
			id := strings.TrimSuffix(strings.TrimPrefix(it.ID, "note:"), ".md")
			if id == "" {
				continue
			}
			prev := byID[id]
			if it.Trials >= prev.Trials {
				it.ID = id
				byID[id] = it
			}
		}
	}
	if len(byID) == 0 {
		return nil, nil
	}
	out := make([]RatchetItem, 0, len(byID))
	for _, it := range byID {
		out = append(out, it)
	}
	return out, nil
}

// RunDreamGateApply is the sole production orchestrator for Dream -> Gate -> Apply.
// It enforces cross-process locking, watermark gating, StrictSources when episodes exist,
// and real RatchetItems built from persisted note attribution stats.
func RunDreamGateApply(st *memory.Store, cfg DreamApplyConfig) (DreamApplyResult, error) {
	var res DreamApplyResult
	if st == nil {
		return res, fmt.Errorf("RunDreamGateApply: memory store is nil")
	}
	var unlock func()
	releaseLock := func() {
		if unlock != nil {
			u := unlock
			unlock = nil
			u()
		}
	}
	defer releaseLock()
	if cfg.AcquireLock {
		u, acquired, err := TryAcquireDreamLock(st.Root)
		if err != nil {
			return res, err
		}
		if !acquired {
			res.Skipped = true
			res.SkipReason = "dream lock held by another process"
			return res, nil
		}
		unlock = u
	} else {
		u, err := acquireDreamLock(st.Root)
		if err != nil {
			return res, err
		}
		unlock = u
	}
	if cfg.OnlyIfWatermarkAdvanced {
		shouldRun, curWM, serr := ShouldAutoDream(st)
		if serr != nil {
			return res, serr
		}
		res.Watermark = curWM
		if !shouldRun {
			res.Skipped = true
			res.SkipReason = "no new eligible episodes since last dream watermark"
			return res, nil
		}
	} else {
		wm, err := CurrentDreamWatermark(st)
		if err != nil {
			return res, err
		}
		res.Watermark = wm
	}
	dr, err := dreamLocked(st, cfg.RunID, nil)
	if err != nil {
		return res, err
	}
	res.Dream = dr
	eps, err := st.ListEpisodes()
	if err != nil {
		return res, err
	}
	cases := cfg.Cases
	if len(cases) == 0 {
		cases = BuildAutoReplayCases(memory.EffectiveEpisodes(eps))
	}
	pureRemoval := len(dr.RemovedNotes) > 0 && len(dr.RemovedNotes) == len(dr.StagedNotes)
	if len(cases) == 0 && !pureRemoval {
		res.Skipped = true
		res.SkipReason = "no usable replay cases; notes remain staged"
		return res, nil
	}
	if dr.StagingDir == "" || len(dr.StagedNotes) == 0 {
		res.Skipped = true
		res.SkipReason = "dream produced no staged notes"
		return res, nil
	}
	rsiDir := strings.TrimSpace(cfg.RSIDir)
	if rsiDir == "" {
		rsiDir = store.RSIDir(filepath.Dir(filepath.Clean(st.Root)))
	}
	ratchet, err := BuildRatchetItemsFromUsage(st, rsiDir)
	if err != nil {
		return res, err
	}
	rec, err := RunGate(st, GateConfig{
		RunID:               dr.RunID,
		StagingDir:          dr.StagingDir,
		Cases:               cases,
		RequireNoMemoryFail: cfg.RequireNoMemoryFail,
		StrictSources:       len(eps) > 0,
		RatchetItems:        ratchet,
	})
	if err != nil {
		return res, err
	}
	res.Gate = &rec
	res.Events = append(res.Events, rec.Event())
	if !rec.Passed {
		return res, nil
	}
	releaseLock()
	if err := Apply(st, dr.RunID); err != nil {
		return res, err
	}
	res.Applied = true
	res.Events = append(res.Events, store.RSIEvent{
		Layer:     store.RSILayerGate,
		Kind:      "apply",
		SubjectID: dr.RunID,
		Delta:     1,
	})
	res.Watermark.LastRunID = dr.RunID
	if err := WriteDreamWatermark(st.Root, res.Watermark); err != nil {
		return res, err
	}
	return res, nil
}

// DefectClassSummary summarizes docs/defect-classes.json and docs/defect-baseline.txt for RSI reporting.
type DefectClassSummary struct {
	LedgerPath           string  `json:"ledger_path"`
	TotalClasses         int     `json:"total_classes"`
	AutomatedClasses     int     `json:"automated_classes"`
	ManualClasses        int     `json:"manual_classes"`
	LatestReviewID       string  `json:"latest_review_id,omitempty"`
	LatestRepeatSharePct float64 `json:"latest_repeat_share_pct"`
	PostCheckEscapes     int     `json:"post_check_escapes"`
	OpenOccurrences      int     `json:"open_occurrences"`
	BaselineCount        int     `json:"baseline_count"`
}

// LoadDefectClassSummary reads the repository defect-class ledger and baseline debt count when present.
func LoadDefectClassSummary(repoRoot string) (*DefectClassSummary, error) {
	if strings.TrimSpace(repoRoot) == "" {
		return nil, os.ErrNotExist
	}
	ledgerPath := filepath.Join(repoRoot, "docs", "defect-classes.json")
	b, err := os.ReadFile(ledgerPath)
	if err != nil {
		return nil, err
	}
	var doc struct {
		Reviews []struct {
			ID       string `json:"id"`
			Date     string `json:"date"`
			Findings int    `json:"findings"`
			Complete bool   `json:"complete"`
		} `json:"reviews"`
		Classes []struct {
			ID          string `json:"id"`
			Layer       string `json:"layer"`
			Since       string `json:"since"`
			Occurrences []struct {
				Review string `json:"review"`
				Status string `json:"status"`
			} `json:"occurrences"`
		} `json:"classes"`
	}
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	reviewByID := make(map[string]string, len(doc.Reviews))
	latestID, latestDate := "", ""
	latestFindings := 0
	for _, r := range doc.Reviews {
		reviewByID[r.ID] = r.Date
		if r.Date > latestDate || (r.Date == latestDate && r.ID > latestID) {
			latestDate, latestID, latestFindings = r.Date, r.ID, r.Findings
		}
	}
	sum := &DefectClassSummary{
		LedgerPath:     filepath.ToSlash(filepath.Join("docs", "defect-classes.json")),
		TotalClasses:   len(doc.Classes),
		LatestReviewID: latestID,
	}
	latestKnown := 0
	for _, c := range doc.Classes {
		if c.Layer == "manual" {
			sum.ManualClasses++
		} else {
			sum.AutomatedClasses++
		}
		for _, occ := range c.Occurrences {
			if occ.Status == "open" {
				sum.OpenOccurrences++
			}
			if occ.Review == latestID {
				latestKnown++
			}
			if c.Layer != "manual" && c.Since != "" && reviewByID[occ.Review] > c.Since {
				sum.PostCheckEscapes++
			}
		}
	}
	if latestFindings > 0 {
		sum.LatestRepeatSharePct = float64(latestKnown*100) / float64(latestFindings)
	}
	basePath := filepath.Join(repoRoot, "docs", "defect-baseline.txt")
	if bb, berr := os.ReadFile(basePath); berr == nil {
		for line := range strings.Lines(string(bb)) {
			t := strings.TrimSpace(line)
			if t != "" && !strings.HasPrefix(t, "#") {
				sum.BaselineCount++
			}
		}
	}
	return sum, nil
}
