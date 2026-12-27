package funnel

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const recordingSchema = "karsi-screen-recording/v1"

// ScreenRecord holds everything needed to judge one screen again without a GPU.
type ScreenRecord struct {
	Schema          string                 `json:"schema"`
	Timestamp       string                 `json:"timestamp"`
	ID              string                 `json:"id"`
	Confirmation    bool                   `json:"confirmation,omitempty"`
	ControlSHA256   string                 `json:"control_sha256"`
	CandidateSHA256 string                 `json:"candidate_sha256"`
	Stage           string                 `json:"stage"`
	ErrorStage      string                 `json:"error_stage,omitempty"`
	Reason          string                 `json:"reason,omitempty"`
	ReusedFrom      string                 `json:"reused_from,omitempty"`
	Rule            string                 `json:"rule"`
	GuardrailPct    float64                `json:"guardrail_pct,omitempty"`
	Looks           int                    `json:"looks,omitempty"`
	Options         verify.VerdictOptions  `json:"options"`
	ObjectiveMode   string                 `json:"objective_mode,omitempty"`
	CaseWeights     map[int]float64        `json:"case_weights,omitempty"`
	T1Summary       []T1CaseResult         `json:"t1_summary,omitempty"`
	Rows            []map[string]any       `json:"rows,omitempty"`
	Verdicts        []verify.VerdictResult `json:"verdicts,omitempty"`
	Aggregate       *Aggregate             `json:"aggregate,omitempty"`
	Passed          bool                   `json:"passed"`
}

// record appends the finished screen to the recording. A failed write does not invalidate the
// measurement, but it is reported: a silent gap would make later replays misleading.
func (s *screenRun) record() {
	cfg, rep := &s.cfg, &s.rep
	if cfg.RecordFile == "" || rep.StageReached == "" {
		return
	}
	rec := ScreenRecord{
		Schema:        recordingSchema,
		Timestamp:     time.Now().UTC().Format(time.RFC3339Nano),
		ID:            cfg.EpisodeID,
		Confirmation:  cfg.Confirmation,
		ControlSHA256: s.ctrlSHA,
		Stage:         rep.StageReached,
		ErrorStage:    rep.ErrorStage,
		Reason:        rep.Reason,
		ReusedFrom:    rep.ReusedFrom,
		Rule:          cfg.PromotionRule,
		Options:       s.usedOpts,
		ObjectiveMode: cfg.ObjectiveMode,
		CaseWeights:   cfg.CaseWeights,
		T1Summary:     rep.T1Summary,
		Rows:          rep.T2Rows,
		Verdicts:      rep.Verdicts,
		Aggregate:     rep.Aggregate,
		Passed:        rep.Passed,
	}
	if rec.ID == "" {
		rec.ID = filepath.Join(filepath.Base(filepath.Dir(cfg.CandidatePath)), filepath.Base(cfg.CandidatePath))
	}
	if rep.Aggregate != nil && rep.Aggregate.Guardrail != nil {
		rec.GuardrailPct = rep.Aggregate.Guardrail.GuardPct
		rec.Looks = rep.Aggregate.Guardrail.Looks
	}
	rec.CandidateSHA256, _ = adapter.SHA256File(cfg.CandidatePath)
	if err := appendRecord(cfg.RecordFile, rec); err != nil {
		rep.RecordingError = err.Error()
		fmt.Fprintf(os.Stderr, "screen recording %s failed: %v\n", cfg.RecordFile, err)
	}
}

func appendRecord(path string, rec ScreenRecord) error {
	line, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	unlock, err := proc.LockFile(context.Background(), path)
	if err != nil {
		return err
	}
	defer unlock()
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(line, '\n')); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}
