package memory

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// CurrentOracleVersion tags every verdict that today's judge gives, unless the caller names another version.
const CurrentOracleVersion = "oracle-v2"

// RegradeArtifact is persisted under regrades/<oracle_version>.json without mutating L2.
type RegradeArtifact struct {
	Schema        string                `json:"schema"`
	OracleVersion string                `json:"oracle_version"`
	Timestamp     string                `json:"timestamp"`
	Options       verify.VerdictOptions `json:"options"`
	OldVerdicts   map[string]string     `json:"old_verdicts"`
	NewVerdicts   map[string]string     `json:"new_verdicts"`
	Diff          verify.RegradeReport  `json:"diff"`
	Skipped       []string              `json:"skipped,omitempty"`
}

// Regrade re-evaluates every L2 episode with an archived paired.json using the
// Rust verdict engine under newOpts, writes a non-destructive 2x2 disagreement
// report to regrades/<newOracleVersion>.json, and never modifies L2 episodes.
func (s *Store) Regrade(newOracleVersion string, newOpts verify.VerdictOptions) (RegradeArtifact, error) {
	eps, err := s.ListEpisodes()
	if err != nil {
		return RegradeArtifact{}, err
	}
	oldMap := make(map[string]string)
	newMap := make(map[string]string)
	var skipped []string

	for _, ep := range eps {
		pairedPath := filepath.Join(s.blobsDir(ep.ID), "paired.json")
		raw, err := os.ReadFile(pairedPath)
		if err != nil {
			continue
		}
		var doc struct {
			Rows []map[string]any `json:"rows"`
		}
		if err := json.Unmarshal(raw, &doc); err != nil || len(doc.Rows) == 0 {
			// Also accept bare array of rows.
			var rows []map[string]any
			if err2 := json.Unmarshal(raw, &rows); err2 != nil || len(rows) == 0 {
				skipped = append(skipped, ep.ID)
				continue
			}
			doc.Rows = rows
		}

		res, err := s.Verifier.Verdict(doc.Rows, newOpts)
		if err != nil {
			return RegradeArtifact{}, fmt.Errorf("regrade %s failed: %w", ep.ID, err)
		}
		// Aggregate episode verdict: worst verdict takes precedence.
		agg := aggregateVerdicts(res.Verdicts)
		oldV := ep.Verdict
		if oldV == "" {
			oldV = "INCONCLUSIVE"
		}
		oldMap[ep.ID] = oldV
		newMap[ep.ID] = agg
	}

	diff, err := s.Verifier.RegradeDiff(oldMap, newMap)
	if err != nil {
		return RegradeArtifact{}, err
	}

	art := RegradeArtifact{
		Schema:        "karsi-regrade/v1",
		OracleVersion: newOracleVersion,
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
		Options:       newOpts,
		OldVerdicts:   oldMap,
		NewVerdicts:   newMap,
		Diff:          diff,
		Skipped:       skipped,
	}
	outPath := filepath.Join(s.Root, "regrades", SafeID(newOracleVersion)+".json")
	data, err := json.MarshalIndent(art, "", "  ")
	if err != nil {
		return RegradeArtifact{}, err
	}
	if err := proc.WriteFileAtomic(outPath, append(data, '\n'), 0o644); err != nil {
		return RegradeArtifact{}, err
	}
	return art, nil
}

func aggregateVerdicts(results []verify.VerdictResult) string {
	if len(results) == 0 {
		return "INCONCLUSIVE"
	}
	priority := map[string]int{
		"CHECK_MEASUREMENT": 7,
		"INCORRECT":         6,
		"NOISY":             5,
		"REGRESSION":        4,
		"INCONCLUSIVE":      3,
		"CONTROL_ONLY":      2,
		"GAIN":              1,
	}
	worst := results[0].Verdict
	for _, r := range results[1:] {
		if priority[r.Verdict] > priority[worst] {
			worst = r.Verdict
		}
	}
	return worst
}
