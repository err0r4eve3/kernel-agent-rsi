package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// pendingState is the search state after one submission, written before the ledger decides about it. It
// becomes the state of the campaign when the ledger accepts the submission, and is dropped otherwise. So a
// refused submission leaves no trace, and an accepted one cannot be lost.
type pendingState struct {
	SubmissionID string          `json:"submission_id"`
	Archive      json.RawMessage `json:"archive"`
	Bandit       json.RawMessage `json:"bandit"`
}

func pendingStatePath(statePath string) string { return statePath + ".pending.json" }

func banditStatePath(statePath string) string { return statePath + ".bandit.json" }

func (r *optimizeRun) writePendingState() error {
	arch, err := r.arch.marshal()
	if err != nil {
		return err
	}
	bandit, err := json.Marshal(r.bandit)
	if err != nil {
		return err
	}
	b, err := json.Marshal(pendingState{SubmissionID: r.activeSubID, Archive: arch, Bandit: bandit})
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(pendingStatePath(r.archPath), b, 0o644)
}

// commitPendingState settles the pending state of the campaign, if there is one, by the ledger's decision.
// Every reader of the state calls it first. It may be repeated after a crash at any point.
func commitPendingState(ctx context.Context, db *store.DB, statePath string) error {
	pending := pendingStatePath(statePath)
	if _, err := os.Stat(pending); errors.Is(err, os.ErrNotExist) {
		return nil
	}
	unlock, err := proc.LockFile(ctx, statePath+".lock")
	if err != nil {
		return err
	}
	defer unlock()
	raw, err := os.ReadFile(pending)
	if errors.Is(err, os.ErrNotExist) {
		return nil // another process settled it
	}
	if err != nil {
		return err
	}
	var p pendingState
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("pending search state %s: %w", pending, err)
	}
	sub, err := db.GetSubmission(ctx, p.SubmissionID)
	if err != nil {
		return fmt.Errorf("pending search state of %s: %w", p.SubmissionID, err)
	}
	if !sub.Terminal() {
		return nil // still being judged
	}
	if sub.State == store.SubmissionDone {
		if err := proc.WriteFileAtomic(banditStatePath(statePath), p.Bandit, 0o644); err != nil {
			return err
		}
		if err := proc.WriteFileAtomic(statePath, p.Archive, 0o644); err != nil {
			return err
		}
	}
	return os.Remove(pending)
}
